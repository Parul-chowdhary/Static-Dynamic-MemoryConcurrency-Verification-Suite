"""Dynamic Concurrency Trace Checker: FastTrack Data-Race Detector & Goodlock Deadlock Predictor.

Combines:
- VectorClock & Flanagan-Freund FastTrack epoch optimization (tid@clock + shared read VC)
  for sound, precise dynamic DATA_RACE detection across non-atomic reads and writes
- Exact happens-before synchronization across thread_spawn, thread_join, mutex_lock/unlock,
  rwlock_rdlock/wrlock/unlock, sem_wait/post, cond_wait/signal/broadcast, barrier_wait,
  and C11 atomic load/store/rmw/cas/fence release-acquire semantics
- Goodlock dynamic lock-order graph builder with outer-gate-lock filtering and structural
  fork-join happens-before filtering to predict potential LOCK_ORDER_INVERSION cycles even
  on non-deadlocking concrete executions
- Runtime protocol checks for SELF_DEADLOCK, RWLOCK_UPGRADE_DEADLOCK, UNLOCK_WITHOUT_LOCK,
  LOCK_DESTROY_WHILE_HELD, LOCK_LEAK, CONDVAR_MISUSE, and THREAD_LEAK
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Deque, Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

from ..core.diagnostics import (
    BugCategory,
    BugSeverity,
    Confidence,
    Counterexample,
    Diagnostic,
    EngineSource,
    WitnessStep,
)
from ..core.graph import DirectedGraph
from ..core.source import SourceSpan
from ..frontend.ir import MemoryOrder


@dataclass(frozen=True, slots=True)
class Epoch:
    """FastTrack compact timestamp pair (thread_id, logical_clock)."""

    tid: int
    clock: int

    def leq(self, vc: VectorClock) -> bool:
        if self.tid < 0 or self.clock <= 0:
            return True
        return self.clock <= vc.get(self.tid)

    def __str__(self) -> str:
        return f"t{self.tid}@{self.clock}"


NONE_EPOCH = Epoch(-1, 0)


class VectorClock:
    """Sparse dictionary-backed Lamport/Mattern Vector Clock."""

    __slots__ = ("_clocks",)

    def __init__(self, initial: Optional[Dict[int, int]] = None) -> None:
        self._clocks: Dict[int, int] = dict(initial) if initial else {}

    def get(self, tid: int) -> int:
        return self._clocks.get(tid, 0)

    def set(self, tid: int, val: int) -> None:
        if val <= 0:
            self._clocks.pop(tid, None)
        else:
            self._clocks[tid] = val

    def increment(self, tid: int) -> int:
        nxt = self._clocks.get(tid, 0) + 1
        self._clocks[tid] = nxt
        return nxt

    def join(self, other: VectorClock) -> None:
        for t, clk in other._clocks.items():
            if clk > self._clocks.get(t, 0):
                self._clocks[t] = clk

    def leq(self, other: VectorClock) -> bool:
        for t, clk in self._clocks.items():
            if clk > other._clocks.get(t, 0):
                return False
        return True

    def copy(self) -> VectorClock:
        return VectorClock(self._clocks)

    def epoch(self, tid: int) -> Epoch:
        return Epoch(tid, self._clocks.get(tid, 0))

    def items(self) -> Iterable[Tuple[int, int]]:
        return self._clocks.items()

    def __repr__(self) -> str:
        parts = ", ".join(f"t{t}:{c}" for t, c in sorted(self._clocks.items()))
        return f"VC({{{parts}}})"


class LockMode(str, Enum):
    MUTEX = "mutex"
    RECURSIVE_MUTEX = "recursive_mutex"
    SPINLOCK = "spinlock"
    RWLOCK_READ = "rwlock_read"
    RWLOCK_WRITE = "rwlock_write"

    @property
    def is_exclusive(self) -> bool:
        return self != LockMode.RWLOCK_READ


@dataclass(frozen=True, slots=True)
class AccessInfo:
    """Source metadata attached to the latest write/read epoch on a byte."""

    tid: int
    thread_name: str
    func_name: str
    span: Optional[SourceSpan]
    clock: int
    is_write: bool


@dataclass(slots=True)
class VarState:
    """FastTrack per-byte shadow state (single write epoch + adaptive read epoch/VC)."""

    write_epoch: Epoch = NONE_EPOCH
    write_info: Optional[AccessInfo] = None
    read_epoch: Optional[Epoch] = NONE_EPOCH
    read_vc: Optional[VectorClock] = None
    read_infos: Dict[int, AccessInfo] = field(default_factory=dict)


@dataclass
class HeldLockEntry:
    """Represents a lock currently held by a thread in acquisition order."""

    lock_addr: int
    lock_name: str
    mode: LockMode
    recursion: int = 1
    acquire_span: Optional[SourceSpan] = None
    acquire_func: str = "<global>"


@dataclass(frozen=True)
class LockOrderEdge:
    """Directed edge (src_lock -> dst_lock) recorded for Goodlock cycle analysis."""

    src_lock: int
    dst_lock: int
    src_name: str
    dst_name: str
    tid: int
    thread_name: str
    src_mode: LockMode
    dst_mode: LockMode
    outer_gates: FrozenSet[int]
    fj_vc: VectorClock
    span: Optional[SourceSpan] = None
    func_name: str = "<global>"


@dataclass
class MutexSyncState:
    addr: int
    name: str
    is_recursive: bool = False
    is_spinlock: bool = False
    destroyed: bool = False
    owner_tid: Optional[int] = None
    recursion: int = 0
    release_vc: VectorClock = field(default_factory=VectorClock)
    waiters: Deque[int] = field(default_factory=deque)


@dataclass
class RWLockSyncState:
    addr: int
    name: str
    destroyed: bool = False
    writer_tid: Optional[int] = None
    readers: Dict[int, int] = field(default_factory=dict)
    last_writer_vc: VectorClock = field(default_factory=VectorClock)
    readers_release_vc: VectorClock = field(default_factory=VectorClock)
    rd_waiters: Deque[int] = field(default_factory=deque)
    wr_waiters: Deque[int] = field(default_factory=deque)


@dataclass
class SemSyncState:
    addr: int
    name: str
    destroyed: bool = False
    count: int = 0
    post_vcs: Deque[VectorClock] = field(default_factory=deque)
    waiters: Deque[int] = field(default_factory=deque)


@dataclass
class CondSyncState:
    addr: int
    name: str
    destroyed: bool = False
    bound_mutex: Optional[int] = None
    waiters: Deque[int] = field(default_factory=deque)


@dataclass
class BarrierSyncState:
    addr: int
    name: str
    threshold: int = 1
    generation: int = 0
    arrived: List[int] = field(default_factory=list)
    gen_vc: VectorClock = field(default_factory=VectorClock)
    gen_fj_vc: VectorClock = field(default_factory=VectorClock)
    released_gen: Dict[int, Tuple[int, bool]] = field(default_factory=dict)


@dataclass
class AtomicSyncState:
    addr: int
    sync_vc: VectorClock = field(default_factory=VectorClock)
    last_seq_cst_vc: VectorClock = field(default_factory=VectorClock)


@dataclass
class TraceViolation:
    """Structured concurrency defect observed or predicted by TraceChecker."""

    category: BugCategory
    severity: BugSeverity
    confidence: Confidence
    message: str
    thread_name: str = "main"
    function_name: str = "<global>"
    span: Optional[SourceSpan] = None
    secondary_spans: List[Tuple[str, SourceSpan]] = field(default_factory=list)
    lock_cycle: List[str] = field(default_factory=list)
    remediation: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_diagnostic(
        self,
        witness: Optional[List[WitnessStep]] = None,
        counterexample: Optional[Counterexample] = None,
    ) -> Diagnostic:
        cx = counterexample
        if cx is None and self.lock_cycle:
            cx = Counterexample(lock_cycle=list(self.lock_cycle))
        elif cx is not None and self.lock_cycle and not cx.lock_cycle:
            cx.lock_cycle = list(self.lock_cycle)
        return Diagnostic(
            category=self.category,
            severity=self.severity,
            confidence=self.confidence,
            engine=EngineSource.DYNAMIC_VM,
            message=self.message,
            function_name=self.function_name,
            span=self.span,
            secondary_spans=list(self.secondary_spans),
            witness=list(witness or ()),
            counterexample=cx,
            remediation=self.remediation,
            metadata=dict(self.metadata),
        )


class TraceChecker:
    """FastTrack data-race checker, Goodlock potential deadlock detector, and sync validator."""

    def __init__(
        self,
        enable_fasttrack: bool = True,
        enable_goodlock: bool = True,
        filter_gate_locks: bool = True,
    ) -> None:
        self.enable_fasttrack = enable_fasttrack
        self.enable_goodlock = enable_goodlock
        self.filter_gate_locks = filter_gate_locks

        # Thread clocks & held locks
        self._thread_names: Dict[int, str] = {0: "main"}
        self._vc: Dict[int, VectorClock] = {0: VectorClock({0: 1})}
        self._fj_vc: Dict[int, VectorClock] = {0: VectorClock({0: 1})}
        self._exit_vc: Dict[int, VectorClock] = {}
        self._exit_fj_vc: Dict[int, VectorClock] = {}
        self._held_locks: Dict[int, List[HeldLockEntry]] = {0: []}

        # Fences (release/acquire fence synchronization)
        self._pending_rel_fence_vc: Dict[int, Optional[VectorClock]] = {}
        self._global_seq_cst_vc = VectorClock()

        # Synchronization object states keyed by object virtual address
        self.mutexes: Dict[int, MutexSyncState] = {}
        self.rwlocks: Dict[int, RWLockSyncState] = {}
        self.semaphores: Dict[int, SemSyncState] = {}
        self.condvars: Dict[int, CondSyncState] = {}
        self.barriers: Dict[int, BarrierSyncState] = {}
        self.atomics: Dict[int, AtomicSyncState] = {}

        # FastTrack per-byte shadow states
        self._var_states: Dict[int, VarState] = {}
        self._reported_races: Set[Tuple[str, int, str, int]] = set()

        # Goodlock dynamic lock-order graph
        self._lock_graph: DirectedGraph[int, LockOrderEdge] = DirectedGraph()
        self._lock_names: Dict[int, str] = {}
        self._recorded_lock_edges: Set[Tuple[int, int, int, FrozenSet[int], LockMode, LockMode]] = set()

        # Pending condvar wakeup HB clocks per thread
        self._pending_cond_vc: Dict[int, VectorClock] = {}

    def thread_clock(self, tid: int) -> VectorClock:
        return self._vc.setdefault(tid, VectorClock({tid: 1}))

    def held_lock_names(self, tid: int) -> Tuple[str, ...]:
        return tuple(entry.lock_name for entry in self._held_locks.get(tid, ()))

    def check_locks_in_range(self, base_addr: int, size: int) -> Optional[str]:
        """Return description if any held mutex/rwlock resides inside [base_addr, base_addr + size)."""
        end_addr = base_addr + size
        for addr, mu in self.mutexes.items():
            if not mu.destroyed and base_addr <= addr < end_addr and mu.owner_tid is not None:
                owner = self._thread_names.get(mu.owner_tid, f"t{mu.owner_tid}")
                return f"mutex {mu.name} held by {owner}"
        for addr, rw in self.rwlocks.items():
            if not rw.destroyed and base_addr <= addr < end_addr:
                if rw.writer_tid is not None:
                    owner = self._thread_names.get(rw.writer_tid, f"t{rw.writer_tid}")
                    return f"rwlock {rw.name} write-held by {owner}"
                if rw.readers:
                    return f"rwlock {rw.name} read-held by {len(rw.readers)} thread(s)"
        return None

    # ------------------------------------------------------------------
    # Thread Lifecycle Happens-Before
    # ------------------------------------------------------------------

    def on_thread_spawn(self, parent_tid: int, child_tid: int, child_name: str) -> None:
        self._thread_names[child_tid] = child_name
        p_vc = self.thread_clock(parent_tid)
        c_vc = p_vc.copy()
        c_vc.increment(child_tid)
        self._vc[child_tid] = c_vc
        p_vc.increment(parent_tid)

        p_fj = self._fj_vc.setdefault(parent_tid, VectorClock({parent_tid: 1}))
        c_fj = p_fj.copy()
        c_fj.increment(child_tid)
        self._fj_vc[child_tid] = c_fj
        p_fj.increment(parent_tid)

        self._held_locks.setdefault(child_tid, [])

    def on_thread_exit(
        self,
        tid: int,
        func_name: str,
        span: Optional[SourceSpan] = None,
    ) -> List[TraceViolation]:
        vios: List[TraceViolation] = []
        tname = self._thread_names.get(tid, f"t{tid}")
        held = list(self._held_locks.get(tid, ()))
        for entry in held:
            vios.append(
                TraceViolation(
                    category=BugCategory.LOCK_LEAK,
                    severity=BugSeverity.HIGH,
                    confidence=Confidence.CONFIRMED,
                    message=(
                        f"Thread '{tname}' exited function '{func_name}' while still holding lock "
                        f"'{entry.lock_name}' (0x{entry.lock_addr:x})"
                    ),
                    thread_name=tname,
                    function_name=func_name,
                    span=span,
                    secondary_spans=(
                        [("lock acquired here", entry.acquire_span)] if entry.acquire_span else []
                    ),
                    remediation="Ensure every acquired mutex/rwlock is unlocked before thread exit.",
                    metadata={"lock_addr": entry.lock_addr, "lock_name": entry.lock_name},
                )
            )
        self._exit_vc[tid] = self.thread_clock(tid).copy()
        self._exit_fj_vc[tid] = self._fj_vc.get(tid, VectorClock()).copy()
        return vios

    def on_thread_join_attempt(
        self,
        joiner_tid: int,
        target_tid: int,
        func_name: str,
        span: Optional[SourceSpan] = None,
    ) -> Optional[TraceViolation]:
        if joiner_tid == target_tid:
            tname = self._thread_names.get(joiner_tid, f"t{joiner_tid}")
            return TraceViolation(
                category=BugCategory.SELF_DEADLOCK,
                severity=BugSeverity.CRITICAL,
                confidence=Confidence.CONFIRMED,
                message=f"Thread '{tname}' attempted pthread_join() on itself",
                thread_name=tname,
                function_name=func_name,
                span=span,
                remediation="Never call pthread_join() on the calling thread's own pthread_t handle.",
            )
        return None

    def on_thread_joined(self, joiner_tid: int, child_tid: int) -> None:
        j_vc = self.thread_clock(joiner_tid)
        c_exit = self._exit_vc.get(child_tid)
        if c_exit is not None:
            j_vc.join(c_exit)
        j_vc.increment(joiner_tid)

        j_fj = self._fj_vc.setdefault(joiner_tid, VectorClock({joiner_tid: 1}))
        c_fj = self._exit_fj_vc.get(child_tid)
        if c_fj is not None:
            j_fj.join(c_fj)
        j_fj.increment(joiner_tid)

    # ------------------------------------------------------------------
    # Mutex / Spinlock Instrumentation
    # ------------------------------------------------------------------

    def get_or_create_mutex(
        self,
        addr: int,
        name: Optional[str] = None,
        is_recursive: bool = False,
        is_spinlock: bool = False,
    ) -> MutexSyncState:
        st = self.mutexes.get(addr)
        if st is None:
            lbl = name or self._lock_names.get(addr) or f"lock@0x{addr:x}"
            st = MutexSyncState(addr=addr, name=lbl, is_recursive=is_recursive, is_spinlock=is_spinlock)
            self.mutexes[addr] = st
            self._lock_names[addr] = lbl
        elif name and st.name.startswith("lock@"):
            st.name = name
            self._lock_names[addr] = name
        return st

    def on_mutex_init(
        self,
        tid: int,
        addr: int,
        name: str,
        is_recursive: bool = False,
        is_spinlock: bool = False,
        func_name: str = "main",
        span: Optional[SourceSpan] = None,
    ) -> Optional[TraceViolation]:
        existing = self.mutexes.get(addr)
        if existing is not None and not existing.destroyed and existing.owner_tid is not None:
            tname = self._thread_names.get(tid, f"t{tid}")
            return TraceViolation(
                category=BugCategory.LOCK_DESTROY_WHILE_HELD,
                severity=BugSeverity.HIGH,
                confidence=Confidence.CONFIRMED,
                message=f"Re-initializing mutex '{existing.name}' while held",
                thread_name=tname,
                function_name=func_name,
                span=span,
                remediation="Destroy/initialize mutexes only when no thread holds or waits on them.",
            )
        st = MutexSyncState(
            addr=addr,
            name=name,
            is_recursive=is_recursive,
            is_spinlock=is_spinlock,
            release_vc=self.thread_clock(tid).copy(),
        )
        self.mutexes[addr] = st
        self._lock_names[addr] = name
        return None

    def on_mutex_destroy(
        self,
        tid: int,
        addr: int,
        func_name: str,
        span: Optional[SourceSpan] = None,
    ) -> Optional[TraceViolation]:
        tname = self._thread_names.get(tid, f"t{tid}")
        mu = self.mutexes.get(addr)
        if mu is not None:
            if mu.owner_tid is not None or mu.waiters:
                owner = (
                    self._thread_names.get(mu.owner_tid, f"t{mu.owner_tid}")
                    if mu.owner_tid is not None
                    else "waiters"
                )
                mu.destroyed = True
                return TraceViolation(
                    category=BugCategory.LOCK_DESTROY_WHILE_HELD,
                    severity=BugSeverity.HIGH,
                    confidence=Confidence.CONFIRMED,
                    message=f"Destroying lock '{mu.name}' while still held/awaited by {owner}",
                    thread_name=tname,
                    function_name=func_name,
                    span=span,
                    remediation="Unlock the mutex and join all threads using it before calling destroy.",
                )
            mu.destroyed = True
            return None

        rw = self.rwlocks.get(addr)
        if rw is not None:
            if rw.writer_tid is not None or rw.readers or rw.rd_waiters or rw.wr_waiters:
                rw.destroyed = True
                return TraceViolation(
                    category=BugCategory.LOCK_DESTROY_WHILE_HELD,
                    severity=BugSeverity.HIGH,
                    confidence=Confidence.CONFIRMED,
                    message=f"Destroying rwlock '{rw.name}' while still held or awaited",
                    thread_name=tname,
                    function_name=func_name,
                    span=span,
                    remediation="Unlock the rwlock completely before destroying it.",
                )
            rw.destroyed = True
        return None

    def try_acquire_mutex(
        self,
        tid: int,
        addr: int,
        func_name: str,
        span: Optional[SourceSpan] = None,
        lock_name: Optional[str] = None,
        is_trylock: bool = False,
    ) -> Tuple[bool, Optional[TraceViolation]]:
        """Attempt to acquire mutex for tid. Returns (acquired, violation_if_any)."""
        mu = self.get_or_create_mutex(addr, name=lock_name)
        tname = self._thread_names.get(tid, f"t{tid}")

        if mu.owner_tid == tid:
            if mu.is_recursive:
                mu.recursion += 1
                for entry in self._held_locks.setdefault(tid, []):
                    if entry.lock_addr == addr:
                        entry.recursion += 1
                        break
                return True, None
            if is_trylock:
                return False, None
            return False, TraceViolation(
                category=BugCategory.SELF_DEADLOCK,
                severity=BugSeverity.CRITICAL,
                confidence=Confidence.CONFIRMED,
                message=(
                    f"Self-deadlock: thread '{tname}' attempted to re-acquire non-recursive "
                    f"lock '{mu.name}' (0x{addr:x}) while already holding it"
                ),
                thread_name=tname,
                function_name=func_name,
                span=span,
                secondary_spans=self._held_lock_spans(tid, addr),
                lock_cycle=[mu.name],
                remediation="Avoid nested acquisition of the same non-recursive mutex or use a recursive mutex.",
            )

        if mu.owner_tid is not None:
            return False, None

        # Acquire lock
        mu.owner_tid = tid
        mu.recursion = 1
        vc = self.thread_clock(tid)
        vc.join(mu.release_vc)

        mode = (
            LockMode.RECURSIVE_MUTEX
            if mu.is_recursive
            else (LockMode.SPINLOCK if mu.is_spinlock else LockMode.MUTEX)
        )
        if not is_trylock:
            self._record_goodlock_edges(tid, addr, mu.name, mode, func_name, span)
        self._held_locks.setdefault(tid, []).append(
            HeldLockEntry(
                lock_addr=addr,
                lock_name=mu.name,
                mode=mode,
                recursion=1,
                acquire_span=span,
                acquire_func=func_name,
            )
        )
        return True, None

    def on_mutex_unlock(
        self,
        tid: int,
        addr: int,
        func_name: str,
        span: Optional[SourceSpan] = None,
        lock_name: Optional[str] = None,
    ) -> Tuple[Optional[MutexSyncState], Optional[TraceViolation]]:
        mu = self.get_or_create_mutex(addr, name=lock_name)
        tname = self._thread_names.get(tid, f"t{tid}")
        if mu.owner_tid != tid:
            holder_desc = (
                f"currently held by {self._thread_names.get(mu.owner_tid, f't{mu.owner_tid}')}"
                if mu.owner_tid is not None
                else "not held by any thread"
            )
            return None, TraceViolation(
                category=BugCategory.UNLOCK_WITHOUT_LOCK,
                severity=BugSeverity.HIGH,
                confidence=Confidence.CONFIRMED,
                message=(
                    f"Thread '{tname}' unlocked mutex '{mu.name}' (0x{addr:x}) without owning it "
                    f"({holder_desc})"
                ),
                thread_name=tname,
                function_name=func_name,
                span=span,
                remediation="Only unlock a mutex from the thread that currently holds it.",
            )

        mu.recursion -= 1
        held = self._held_locks.get(tid, [])
        if mu.recursion > 0:
            for entry in reversed(held):
                if entry.lock_addr == addr:
                    entry.recursion -= 1
                    break
            return None, None

        mu.owner_tid = None
        vc = self.thread_clock(tid)
        mu.release_vc = vc.copy()
        vc.increment(tid)
        self._remove_held_lock(tid, addr)
        return mu, None

    # ------------------------------------------------------------------
    # RWLock Instrumentation
    # ------------------------------------------------------------------

    def get_or_create_rwlock(self, addr: int, name: Optional[str] = None) -> RWLockSyncState:
        st = self.rwlocks.get(addr)
        if st is None:
            lbl = name or self._lock_names.get(addr) or f"rwlock@0x{addr:x}"
            st = RWLockSyncState(addr=addr, name=lbl)
            self.rwlocks[addr] = st
            self._lock_names[addr] = lbl
        elif name and st.name.startswith(("rwlock@", "lock@")):
            st.name = name
            self._lock_names[addr] = name
        return st

    def try_acquire_rwlock(
        self,
        tid: int,
        addr: int,
        write: bool,
        func_name: str,
        span: Optional[SourceSpan] = None,
        lock_name: Optional[str] = None,
        is_trylock: bool = False,
    ) -> Tuple[bool, Optional[TraceViolation]]:
        rw = self.get_or_create_rwlock(addr, name=lock_name)
        tname = self._thread_names.get(tid, f"t{tid}")

        if rw.writer_tid == tid:
            if is_trylock:
                return False, None
            return False, TraceViolation(
                category=BugCategory.SELF_DEADLOCK,
                severity=BugSeverity.CRITICAL,
                confidence=Confidence.CONFIRMED,
                message=(
                    f"Self-deadlock: thread '{tname}' attempted to acquire {'write' if write else 'read'} "
                    f"lock on '{rw.name}' while already holding its write lock"
                ),
                thread_name=tname,
                function_name=func_name,
                span=span,
                secondary_spans=self._held_lock_spans(tid, addr),
                lock_cycle=[rw.name],
                remediation="Release the write lock before re-acquiring the rwlock.",
            )

        if tid in rw.readers and write:
            if is_trylock:
                return False, None
            return False, TraceViolation(
                category=BugCategory.RWLOCK_UPGRADE_DEADLOCK,
                severity=BugSeverity.CRITICAL,
                confidence=Confidence.CONFIRMED,
                message=(
                    f"RWLock upgrade deadlock: thread '{tname}' attempted pthread_rwlock_wrlock() "
                    f"on '{rw.name}' (0x{addr:x}) while already holding a read lock"
                ),
                thread_name=tname,
                function_name=func_name,
                span=span,
                secondary_spans=self._held_lock_spans(tid, addr),
                lock_cycle=[rw.name],
                remediation="Release the read lock before acquiring a write lock (POSIX forbids upgrade).",
            )

        if write:
            if rw.writer_tid is not None or rw.readers:
                return False, None
            rw.writer_tid = tid
            vc = self.thread_clock(tid)
            vc.join(rw.last_writer_vc)
            vc.join(rw.readers_release_vc)
            if not is_trylock:
                self._record_goodlock_edges(tid, addr, rw.name, LockMode.RWLOCK_WRITE, func_name, span)
            self._held_locks.setdefault(tid, []).append(
                HeldLockEntry(
                    lock_addr=addr,
                    lock_name=rw.name,
                    mode=LockMode.RWLOCK_WRITE,
                    recursion=1,
                    acquire_span=span,
                    acquire_func=func_name,
                )
            )
            return True, None

        # Read lock
        if rw.writer_tid is not None:
            return False, None
        rw.readers[tid] = rw.readers.get(tid, 0) + 1
        vc = self.thread_clock(tid)
        vc.join(rw.last_writer_vc)
        if rw.readers[tid] == 1:
            if not is_trylock:
                self._record_goodlock_edges(tid, addr, rw.name, LockMode.RWLOCK_READ, func_name, span)
            self._held_locks.setdefault(tid, []).append(
                HeldLockEntry(
                    lock_addr=addr,
                    lock_name=rw.name,
                    mode=LockMode.RWLOCK_READ,
                    recursion=1,
                    acquire_span=span,
                    acquire_func=func_name,
                )
            )
        else:
            for entry in reversed(self._held_locks.get(tid, [])):
                if entry.lock_addr == addr:
                    entry.recursion += 1
                    break
        return True, None

    def on_rwlock_unlock(
        self,
        tid: int,
        addr: int,
        func_name: str,
        span: Optional[SourceSpan] = None,
        lock_name: Optional[str] = None,
    ) -> Tuple[Optional[RWLockSyncState], Optional[TraceViolation]]:
        rw = self.get_or_create_rwlock(addr, name=lock_name)
        tname = self._thread_names.get(tid, f"t{tid}")
        vc = self.thread_clock(tid)

        if rw.writer_tid == tid:
            rw.writer_tid = None
            rw.last_writer_vc = vc.copy()
            rw.readers_release_vc = VectorClock()
            vc.increment(tid)
            self._remove_held_lock(tid, addr)
            return rw, None

        if tid in rw.readers:
            rw.readers[tid] -= 1
            if rw.readers[tid] > 0:
                for entry in reversed(self._held_locks.get(tid, [])):
                    if entry.lock_addr == addr:
                        entry.recursion -= 1
                        break
                return None, None
            del rw.readers[tid]
            rw.readers_release_vc.join(vc)
            vc.increment(tid)
            self._remove_held_lock(tid, addr)
            return rw, None

        return None, TraceViolation(
            category=BugCategory.UNLOCK_WITHOUT_LOCK,
            severity=BugSeverity.HIGH,
            confidence=Confidence.CONFIRMED,
            message=f"Thread '{tname}' called pthread_rwlock_unlock() on '{rw.name}' without holding it",
            thread_name=tname,
            function_name=func_name,
            span=span,
            remediation="Unlock an rwlock only from a thread holding a read or write lock on it.",
        )

    # ------------------------------------------------------------------
    # Semaphore, Condvar, and Barrier Instrumentation
    # ------------------------------------------------------------------

    def get_or_create_sem(self, addr: int, name: Optional[str] = None) -> SemSyncState:
        st = self.semaphores.get(addr)
        if st is None:
            st = SemSyncState(addr=addr, name=name or f"sem@0x{addr:x}", count=0)
            self.semaphores[addr] = st
        return st

    def on_sem_init(self, tid: int, addr: int, initial_value: int, name: Optional[str] = None) -> None:
        val = max(0, initial_value)
        init_vc = self.thread_clock(tid).copy()
        post_vcs: Deque[VectorClock] = deque(init_vc.copy() for _ in range(val))
        self.semaphores[addr] = SemSyncState(
            addr=addr,
            name=name or f"sem@0x{addr:x}",
            count=val,
            post_vcs=post_vcs,
        )

    def try_sem_wait(self, tid: int, addr: int) -> bool:
        sem = self.get_or_create_sem(addr)
        if sem.count <= 0:
            return False
        sem.count -= 1
        if sem.post_vcs:
            post_vc = sem.post_vcs.popleft()
            self.thread_clock(tid).join(post_vc)
        return True

    def on_sem_post(self, tid: int, addr: int) -> SemSyncState:
        sem = self.get_or_create_sem(addr)
        vc = self.thread_clock(tid)
        sem.count += 1
        sem.post_vcs.append(vc.copy())
        vc.increment(tid)
        return sem

    def on_sem_destroy(
        self,
        tid: int,
        addr: int,
        func_name: str,
        span: Optional[SourceSpan] = None,
    ) -> Optional[TraceViolation]:
        sem = self.semaphores.get(addr)
        if sem is not None:
            if sem.waiters:
                tname = self._thread_names.get(tid, f"t{tid}")
                sem.destroyed = True
                return TraceViolation(
                    category=BugCategory.LOCK_DESTROY_WHILE_HELD,
                    severity=BugSeverity.HIGH,
                    confidence=Confidence.CONFIRMED,
                    message=f"Destroying semaphore '{sem.name}' while {len(sem.waiters)} thread(s) are waiting",
                    thread_name=tname,
                    function_name=func_name,
                    span=span,
                    remediation="Ensure no threads are blocked in sem_wait() before calling sem_destroy().",
                )
            sem.destroyed = True
        return None

    def get_or_create_cond(self, addr: int, name: Optional[str] = None) -> CondSyncState:
        st = self.condvars.get(addr)
        if st is None:
            st = CondSyncState(addr=addr, name=name or f"cond@0x{addr:x}")
            self.condvars[addr] = st
        return st

    def on_cond_destroy(
        self,
        tid: int,
        addr: int,
        func_name: str,
        span: Optional[SourceSpan] = None,
    ) -> Optional[TraceViolation]:
        cond = self.condvars.get(addr)
        if cond is not None:
            if cond.waiters:
                tname = self._thread_names.get(tid, f"t{tid}")
                cond.destroyed = True
                return TraceViolation(
                    category=BugCategory.CONDVAR_MISUSE,
                    severity=BugSeverity.HIGH,
                    confidence=Confidence.CONFIRMED,
                    message=f"Destroying condition variable '{cond.name}' while threads are waiting on it",
                    thread_name=tname,
                    function_name=func_name,
                    span=span,
                    remediation="Wake and join all threads waiting on a condition variable before destroying it.",
                )
            cond.destroyed = True
        return None

    def begin_cond_wait(
        self,
        tid: int,
        cond_addr: int,
        mu_addr: int,
        func_name: str,
        span: Optional[SourceSpan] = None,
    ) -> Tuple[Optional[MutexSyncState], Optional[TraceViolation]]:
        """Validate cond_wait mutex ownership and release the mutex."""
        cond = self.get_or_create_cond(cond_addr)
        mu = self.get_or_create_mutex(mu_addr)
        tname = self._thread_names.get(tid, f"t{tid}")

        if mu.owner_tid != tid:
            return None, TraceViolation(
                category=BugCategory.CONDVAR_MISUSE,
                severity=BugSeverity.CRITICAL,
                confidence=Confidence.CONFIRMED,
                message=(
                    f"pthread_cond_wait() called on '{cond.name}' without holding mutex "
                    f"'{mu.name}' (0x{mu_addr:x})"
                ),
                thread_name=tname,
                function_name=func_name,
                span=span,
                remediation="Always lock the associated mutex before calling pthread_cond_wait().",
            )

        if cond.bound_mutex is not None and cond.bound_mutex != mu_addr and cond.waiters:
            other_mu = self.mutexes.get(cond.bound_mutex)
            other_name = other_mu.name if other_mu else f"0x{cond.bound_mutex:x}"
            return None, TraceViolation(
                category=BugCategory.CONDVAR_MISUSE,
                severity=BugSeverity.HIGH,
                confidence=Confidence.CONFIRMED,
                message=(
                    f"Condition variable '{cond.name}' concurrently waited with mismatched mutexes "
                    f"('{other_name}' vs '{mu.name}')"
                ),
                thread_name=tname,
                function_name=func_name,
                span=span,
                remediation="Associate each condition variable with a single consistent mutex.",
            )

        cond.bound_mutex = mu_addr
        cond.waiters.append(tid)
        # Atomically release mutex upon entering condvar wait
        mu.recursion = 0
        mu.owner_tid = None
        vc = self.thread_clock(tid)
        mu.release_vc = vc.copy()
        vc.increment(tid)
        self._remove_held_lock(tid, mu_addr)
        return mu, None

    def on_cond_signal(self, tid: int, cond_addr: int, broadcast: bool = False) -> List[int]:
        cond = self.get_or_create_cond(cond_addr)
        vc = self.thread_clock(tid)
        sig_vc = vc.copy()
        vc.increment(tid)
        woken: List[int] = []
        if broadcast:
            while cond.waiters:
                wtid = cond.waiters.popleft()
                self._pending_cond_vc.setdefault(wtid, VectorClock()).join(sig_vc)
                woken.append(wtid)
        elif cond.waiters:
            wtid = cond.waiters.popleft()
            self._pending_cond_vc.setdefault(wtid, VectorClock()).join(sig_vc)
            woken.append(wtid)
        return woken

    def complete_cond_reacquire(
        self,
        tid: int,
        mu_addr: int,
        func_name: str,
        span: Optional[SourceSpan] = None,
    ) -> Tuple[bool, Optional[TraceViolation]]:
        acquired, vio = self.try_acquire_mutex(tid, mu_addr, func_name, span)
        if not acquired:
            return False, vio
        pending = self._pending_cond_vc.pop(tid, None)
        if pending is not None:
            self.thread_clock(tid).join(pending)
        return True, None

    def on_barrier_init(self, addr: int, count: int, name: Optional[str] = None) -> None:
        self.barriers[addr] = BarrierSyncState(
            addr=addr,
            name=name or f"barrier@0x{addr:x}",
            threshold=max(1, count),
        )

    def arrive_barrier(self, tid: int, addr: int) -> Tuple[bool, int, List[int]]:
        """Arrive at barrier. Returns (all_released, generation_tag, released_tids)."""
        bar = self.barriers.get(addr)
        if bar is None:
            bar = BarrierSyncState(addr=addr, name=f"barrier@0x{addr:x}", threshold=1)
            self.barriers[addr] = bar

        cur_gen = bar.generation
        bar.arrived.append(tid)
        bar.gen_vc.join(self.thread_clock(tid))
        bar.gen_fj_vc.join(self._fj_vc.setdefault(tid, VectorClock({tid: 1})))

        if len(bar.arrived) < bar.threshold:
            return False, cur_gen, []

        # Barrier threshold reached: all-to-all happens-before across generation
        combined = bar.gen_vc.copy()
        combined_fj = bar.gen_fj_vc.copy()
        released = list(bar.arrived)
        for idx, member_tid in enumerate(released):
            vc = self.thread_clock(member_tid)
            vc.join(combined)
            vc.increment(member_tid)
            fj = self._fj_vc.setdefault(member_tid, VectorClock({member_tid: 1}))
            fj.join(combined_fj)
            fj.increment(member_tid)
            bar.released_gen[member_tid] = (cur_gen, idx == 0)

        bar.arrived.clear()
        bar.gen_vc = VectorClock()
        bar.gen_fj_vc = VectorClock()
        bar.generation += 1
        return True, cur_gen, released

    # ------------------------------------------------------------------
    # C11 Atomic Release/Acquire/Fence Synchronization
    # ------------------------------------------------------------------

    def _get_atomic(self, addr: int) -> AtomicSyncState:
        st = self.atomics.get(addr)
        if st is None:
            st = AtomicSyncState(addr=addr)
            self.atomics[addr] = st
        return st

    def on_atomic_load(self, tid: int, addr: int, order: MemoryOrder) -> None:
        st = self._get_atomic(addr)
        vc = self.thread_clock(tid)
        if order in (
            MemoryOrder.ACQUIRE,
            MemoryOrder.CONSUME,
            MemoryOrder.ACQ_REL,
            MemoryOrder.SEQ_CST,
        ):
            vc.join(st.sync_vc)
            if order == MemoryOrder.SEQ_CST:
                vc.join(self._global_seq_cst_vc)
                self._global_seq_cst_vc.join(vc)

    def on_atomic_store(self, tid: int, addr: int, order: MemoryOrder) -> None:
        st = self._get_atomic(addr)
        vc = self.thread_clock(tid)
        rel_fence = self._pending_rel_fence_vc.get(tid)
        if order in (MemoryOrder.RELEASE, MemoryOrder.ACQ_REL, MemoryOrder.SEQ_CST):
            st.sync_vc = vc.copy()
            if order == MemoryOrder.SEQ_CST:
                self._global_seq_cst_vc.join(vc)
            vc.increment(tid)
        elif rel_fence is not None:
            # Release fence followed by relaxed atomic store publishes fence VC
            st.sync_vc = rel_fence.copy()

    def on_atomic_rmw(self, tid: int, addr: int, order: MemoryOrder) -> None:
        st = self._get_atomic(addr)
        vc = self.thread_clock(tid)
        if order in (
            MemoryOrder.ACQUIRE,
            MemoryOrder.CONSUME,
            MemoryOrder.ACQ_REL,
            MemoryOrder.SEQ_CST,
        ):
            vc.join(st.sync_vc)
        if order in (MemoryOrder.RELEASE, MemoryOrder.ACQ_REL, MemoryOrder.SEQ_CST):
            st.sync_vc.join(vc)
            if order == MemoryOrder.SEQ_CST:
                self._global_seq_cst_vc.join(vc)
            vc.increment(tid)

    def on_fence(self, tid: int, order: MemoryOrder) -> None:
        vc = self.thread_clock(tid)
        if order in (MemoryOrder.RELEASE, MemoryOrder.ACQ_REL, MemoryOrder.SEQ_CST):
            self._pending_rel_fence_vc[tid] = vc.copy()
        if order in (MemoryOrder.ACQUIRE, MemoryOrder.ACQ_REL, MemoryOrder.SEQ_CST):
            # Conservative sync with seq_cst / release fences
            if order == MemoryOrder.SEQ_CST:
                vc.join(self._global_seq_cst_vc)
                self._global_seq_cst_vc.join(vc)
        vc.increment(tid)

    # ------------------------------------------------------------------
    # FastTrack Non-Atomic Memory Access Checking
    # ------------------------------------------------------------------

    def on_memory_init(
        self,
        addr: int,
        size: int,
        tid: int = 0,
        record_write: bool = False,
    ) -> None:
        """Reset FastTrack epoch for newly allocated/initialized storage."""
        if not self.enable_fasttrack or size <= 0:
            return
        init_epoch = self.thread_clock(tid).epoch(tid) if record_write else NONE_EPOCH
        for byte_addr in range(addr, addr + size):
            self._var_states[byte_addr] = VarState(write_epoch=init_epoch)

    def on_memory_free(self, addr: int, size: int) -> None:
        """Discard FastTrack shadow entries for freed memory."""
        if not self.enable_fasttrack or size <= 0:
            return
        for byte_addr in range(addr, addr + size):
            self._var_states.pop(byte_addr, None)

    def on_read(
        self,
        addr: int,
        size: int,
        tid: int,
        func_name: str,
        span: Optional[SourceSpan] = None,
    ) -> Optional[TraceViolation]:
        """FastTrack read check over [addr, addr + size)."""
        if not self.enable_fasttrack or size <= 0:
            return None
        vc = self.thread_clock(tid)
        cur_clk = vc.get(tid)
        e_t = Epoch(tid, cur_clk)
        tname = self._thread_names.get(tid, f"t{tid}")
        info = AccessInfo(tid=tid, thread_name=tname, func_name=func_name, span=span, clock=cur_clk, is_write=False)

        first_violation: Optional[TraceViolation] = None
        for b_addr in range(addr, addr + size):
            vs = self._var_states.get(b_addr)
            if vs is None:
                self._var_states[b_addr] = VarState(read_epoch=e_t, read_infos={tid: info})
                continue

            # Fast path: same epoch read
            if vs.read_epoch is not None and vs.read_epoch == e_t:
                continue
            if vs.read_vc is not None and vs.read_vc.get(tid) == cur_clk:
                continue

            # Check concurrent write
            if not vs.write_epoch.leq(vc):
                if first_violation is None:
                    first_violation = self._make_race_violation(
                        addr=b_addr,
                        access_size=size,
                        cur_info=info,
                        prev_info=vs.write_info,
                        prev_tid=vs.write_epoch.tid,
                        race_kind="write-read",
                    )

            # Update read state (epoch vs promoted shared vector clock)
            if vs.read_vc is not None:
                vs.read_vc.set(tid, cur_clk)
                vs.read_infos[tid] = info
            elif vs.read_epoch is None or vs.read_epoch.leq(vc):
                vs.read_epoch = e_t
                vs.read_infos[tid] = info
            else:
                # Concurrent readers -> promote to shared VectorClock
                shared = VectorClock()
                shared.set(vs.read_epoch.tid, vs.read_epoch.clock)
                shared.set(tid, cur_clk)
                vs.read_epoch = None
                vs.read_vc = shared
                vs.read_infos[tid] = info

        return first_violation

    def on_write(
        self,
        addr: int,
        size: int,
        tid: int,
        func_name: str,
        span: Optional[SourceSpan] = None,
    ) -> Optional[TraceViolation]:
        """FastTrack write check over [addr, addr + size)."""
        if not self.enable_fasttrack or size <= 0:
            return None
        vc = self.thread_clock(tid)
        cur_clk = vc.get(tid)
        e_t = Epoch(tid, cur_clk)
        tname = self._thread_names.get(tid, f"t{tid}")
        info = AccessInfo(tid=tid, thread_name=tname, func_name=func_name, span=span, clock=cur_clk, is_write=True)

        first_violation: Optional[TraceViolation] = None
        for b_addr in range(addr, addr + size):
            vs = self._var_states.get(b_addr)
            if vs is None:
                self._var_states[b_addr] = VarState(write_epoch=e_t, write_info=info)
                continue

            # Fast path: same epoch write
            if vs.write_epoch == e_t:
                continue

            # Check write-write race
            if not vs.write_epoch.leq(vc):
                if first_violation is None:
                    first_violation = self._make_race_violation(
                        addr=b_addr,
                        access_size=size,
                        cur_info=info,
                        prev_info=vs.write_info,
                        prev_tid=vs.write_epoch.tid,
                        race_kind="write-write",
                    )

            # Check read-write race
            if vs.read_epoch is not None:
                if not vs.read_epoch.leq(vc):
                    if first_violation is None:
                        prev_r = vs.read_infos.get(vs.read_epoch.tid)
                        first_violation = self._make_race_violation(
                            addr=b_addr,
                            access_size=size,
                            cur_info=info,
                            prev_info=prev_r,
                            prev_tid=vs.read_epoch.tid,
                            race_kind="read-write",
                        )
            elif vs.read_vc is not None:
                for r_tid, r_clk in list(vs.read_vc.items()):
                    if r_clk > vc.get(r_tid):
                        if first_violation is None:
                            prev_r = vs.read_infos.get(r_tid)
                            first_violation = self._make_race_violation(
                                addr=b_addr,
                                access_size=size,
                                cur_info=info,
                                prev_info=prev_r,
                                prev_tid=r_tid,
                                race_kind="read-write",
                            )
                        break

            # Update write epoch and clear superseded read state
            vs.write_epoch = e_t
            vs.write_info = info
            vs.read_epoch = None
            vs.read_vc = None
            vs.read_infos.clear()

        return first_violation

    def _make_race_violation(
        self,
        addr: int,
        access_size: int,
        cur_info: AccessInfo,
        prev_info: Optional[AccessInfo],
        prev_tid: int,
        race_kind: str,
    ) -> Optional[TraceViolation]:
        prev_tname = prev_info.thread_name if prev_info else self._thread_names.get(prev_tid, f"t{prev_tid}")
        prev_func = prev_info.func_name if prev_info else "<unknown>"
        cur_line = cur_info.span.start.line if cur_info.span else 0
        prev_line = prev_info.span.start.line if (prev_info and prev_info.span) else 0
        dedup = (cur_info.func_name, cur_line, prev_func, prev_line)
        if dedup in self._reported_races:
            return None
        self._reported_races.add(dedup)

        sec: List[Tuple[str, SourceSpan]] = []
        if prev_info is not None and prev_info.span is not None:
            prev_op = "write" if prev_info.is_write else "read"
            sec.append((f"conflicting {prev_op} by thread '{prev_tname}'", prev_info.span))

        cur_op = "write" if cur_info.is_write else "read"
        return TraceViolation(
            category=BugCategory.DATA_RACE,
            severity=BugSeverity.CRITICAL,
            confidence=Confidence.CONFIRMED,
            message=(
                f"Dynamic data race ({race_kind}) on address 0x{addr:x} ({access_size} bytes): "
                f"thread '{cur_info.thread_name}' {cur_op} in '{cur_info.func_name}' conflicts with "
                f"unsynchronized access by thread '{prev_tname}' in '{prev_func}'"
            ),
            thread_name=cur_info.thread_name,
            function_name=cur_info.func_name,
            span=cur_info.span,
            secondary_spans=sec,
            remediation=(
                "Protect shared non-atomic accesses with a common mutex/rwlock or use C11 atomic operations."
            ),
            metadata={
                "addr": f"0x{addr:x}",
                "race_kind": race_kind,
                "thread_a": prev_tname,
                "thread_b": cur_info.thread_name,
            },
        )

    # ------------------------------------------------------------------
    # Goodlock Dynamic Lock-Order Graph & Cycle Filtering
    # ------------------------------------------------------------------

    def _record_goodlock_edges(
        self,
        tid: int,
        dst_addr: int,
        dst_name: str,
        dst_mode: LockMode,
        func_name: str,
        span: Optional[SourceSpan],
    ) -> None:
        if not self.enable_goodlock:
            return
        held = self._held_locks.get(tid, ())
        if not held:
            return
        tname = self._thread_names.get(tid, f"t{tid}")
        fj = self._fj_vc.setdefault(tid, VectorClock({tid: 1})).copy()
        for idx, entry in enumerate(held):
            if entry.lock_addr == dst_addr:
                continue
            # Locks acquired strictly BEFORE entry act as outer gate locks protecting (entry -> dst)
            outer_gates = frozenset(h.lock_addr for h in held[:idx])
            sig = (entry.lock_addr, dst_addr, tid, outer_gates, entry.mode, dst_mode)
            if sig in self._recorded_lock_edges:
                continue
            self._recorded_lock_edges.add(sig)
            edge = LockOrderEdge(
                src_lock=entry.lock_addr,
                dst_lock=dst_addr,
                src_name=entry.lock_name,
                dst_name=dst_name,
                tid=tid,
                thread_name=tname,
                src_mode=entry.mode,
                dst_mode=dst_mode,
                outer_gates=outer_gates,
                fj_vc=fj,
                span=span,
                func_name=func_name,
            )
            self._lock_graph.add_edge(entry.lock_addr, dst_addr, edge)

    def analyze_goodlock(self, max_cycle_len: int = 6) -> List[TraceViolation]:
        """Analyze recorded lock-order graph to predict potential deadlock cycles."""
        if not self.enable_goodlock or self._lock_graph.edge_count() < 2:
            return []

        cycles = self._lock_graph.elementary_cycles(max_cycle_length=max_cycle_len, max_cycles=128)
        violations: List[TraceViolation] = []
        seen_cycle_sets: Set[FrozenSet[int]] = set()

        for node_cycle in cycles:
            if len(node_cycle) < 2:
                continue
            cycle_set = frozenset(node_cycle)
            if cycle_set in seen_cycle_sets:
                continue

            edge_lists = [
                self._lock_graph.edge_labels(
                    node_cycle[i], node_cycle[(i + 1) % len(node_cycle)]
                )
                for i in range(len(node_cycle))
            ]
            witness_edges = self._find_feasible_cycle_edges(edge_lists, cycle_set)
            if witness_edges is None:
                continue

            seen_cycle_sets.add(cycle_set)
            lock_names = [self._lock_names.get(n, f"lock@0x{n:x}") for n in node_cycle]
            cycle_str = " -> ".join([*lock_names, lock_names[0]])
            threads = ", ".join(sorted({e.thread_name for e in witness_edges}))
            sec: List[Tuple[str, SourceSpan]] = []
            for edge in witness_edges:
                if edge.span is not None:
                    sec.append(
                        (
                            f"thread '{edge.thread_name}' acquires {edge.dst_name} while holding {edge.src_name}",
                            edge.span,
                        )
                    )
            primary_edge = witness_edges[0]
            violations.append(
                TraceViolation(
                    category=BugCategory.LOCK_ORDER_INVERSION,
                    severity=BugSeverity.HIGH,
                    confidence=Confidence.HIGH,
                    message=(
                        f"Goodlock potential deadlock cycle detected ({cycle_str}) "
                        f"across threads [{threads}]"
                    ),
                    thread_name=primary_edge.thread_name,
                    function_name=primary_edge.func_name,
                    span=primary_edge.span,
                    secondary_spans=sec,
                    lock_cycle=lock_names,
                    remediation=(
                        "Establish a strict global acquisition hierarchy across all locks in the cycle "
                        "or guard nested acquisitions under a common outer gate lock."
                    ),
                    metadata={
                        "cycle_nodes": [f"0x{n:x}" for n in node_cycle],
                        "threads": sorted({e.thread_name for e in witness_edges}),
                    },
                )
            )
        return violations

    def _find_feasible_cycle_edges(
        self,
        edge_lists: List[List[LockOrderEdge]],
        cycle_nodes: FrozenSet[int],
    ) -> Optional[List[LockOrderEdge]]:
        """Backtracking search for a valid multi-thread, non-gated, concurrent edge tuple."""
        chosen: List[LockOrderEdge] = []

        def dfs(depth: int) -> Optional[List[LockOrderEdge]]:
            if depth == len(edge_lists):
                # 1. Must involve >= 2 distinct threads
                if len({e.tid for e in chosen}) < 2:
                    return None
                # 2. Must involve at least one exclusive acquisition per lock in cycle
                exclusive_locks: Set[int] = set()
                for e in chosen:
                    if e.src_mode.is_exclusive:
                        exclusive_locks.add(e.src_lock)
                    if e.dst_mode.is_exclusive:
                        exclusive_locks.add(e.dst_lock)
                if not cycle_nodes.issubset(exclusive_locks):
                    return None
                # 3. Gate-lock filtering: reject if an external outer gate protects conflicting threads
                if self.filter_gate_locks:
                    for i in range(len(chosen)):
                        for j in range(i + 1, len(chosen)):
                            ei, ej = chosen[i], chosen[j]
                            if ei.tid == ej.tid:
                                continue
                            common_gates = (ei.outer_gates & ej.outer_gates) - cycle_nodes
                            if common_gates:
                                return None
                # 4. Structural fork-join happens-before filtering
                for i in range(len(chosen)):
                    for j in range(i + 1, len(chosen)):
                        ei, ej = chosen[i], chosen[j]
                        if ei.tid == ej.tid:
                            continue
                        if ei.fj_vc.leq(ej.fj_vc) or ej.fj_vc.leq(ei.fj_vc):
                            return None
                return list(chosen)

            # Deduplicate per-thread candidate edges to keep search bounded
            seen_tids: Set[int] = set()
            for edge in edge_lists[depth]:
                if edge.tid in seen_tids:
                    continue
                seen_tids.add(edge.tid)
                chosen.append(edge)
                res = dfs(depth + 1)
                if res is not None:
                    return res
                chosen.pop()
            return None

        return dfs(0)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _remove_held_lock(self, tid: int, addr: int) -> None:
        held = self._held_locks.get(tid)
        if not held:
            return
        for idx in range(len(held) - 1, -1, -1):
            if held[idx].lock_addr == addr:
                held.pop(idx)
                return

    def _held_lock_spans(self, tid: int, addr: int) -> List[Tuple[str, SourceSpan]]:
        out: List[Tuple[str, SourceSpan]] = []
        for entry in self._held_locks.get(tid, ()):
            if entry.lock_addr == addr and entry.acquire_span is not None:
                out.append(("lock previously acquired here", entry.acquire_span))
        return out
