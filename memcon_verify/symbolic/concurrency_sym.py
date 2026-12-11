"""Bounded Multi-Threaded Symbolic Execution with Source-DPOR & Sleep Sets.

Implements:
- Thread vector clocks, lockset tracking, and happens-before ordering
- Source-DPOR conflict analysis, causal backtracking, and sleep-set pruning
- Preemption-bounded interleaving search (`max_context_switches`, `max_thread_steps`)
- Symbolic path conditions checked via `SMTSolver`
- Detection of Data Races, Deadlock Cycles, Self-Deadlocks, RWLock Upgrade Deadlocks,
  Unlock-Without-Lock, Lock-Destroy-While-Held, Thread Leaks, Assertion Failures,
  and Concurrent Memory Safety Defects
- `Counterexample` with concrete `inputs`, `thread_schedule`, and `lock_cycle`
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Set, Tuple, Union

from ..core.config import SymbolicConfig
from ..core.diagnostics import (
    BugCategory,
    BugSeverity,
    Confidence,
    Counterexample,
    Diagnostic,
    EngineSource,
    WitnessStep,
)
from ..core.source import SourceSpan
from ..core.telemetry import AnalysisMetrics
from ..core.types import DataLayout, LockKind, LockType, PointerType, Type
from ..frontend.ir import (
    IRConst,
    IRFunction,
    IRFunctionRef,
    IRInstruction,
    IRModule,
    IROpcode,
)
from ..frontend.points_to_prepass import AndersenPointsToAnalyzer, MemoryRegionKind
from .expr import (
    SymBV,
    SymBool,
    SymExpr,
    bool_const,
    bool_var,
    bv_add,
    bv_and,
    bv_const,
    bv_or,
    bv_sub,
    bv_var,
    bv_xor,
    eq,
    format_expr,
    ite,
    land,
    lnot,
    neq,
    to_signed,
)
from .executor import CallFrame, SymVal, SymbolicExecutor, _is_signed, _type_bitwidth
from .smt_solver import SMTSolver, SatResult
from .sym_memory import SymbolicMemory, SymbolicPointer


class ThreadStatus(str, Enum):
    READY = "ready"
    BLOCKED_MUTEX = "blocked_mutex"
    BLOCKED_RWLOCK_RD = "blocked_rwlock_rd"
    BLOCKED_RWLOCK_WR = "blocked_rwlock_wr"
    BLOCKED_JOIN = "blocked_join"
    BLOCKED_COND = "blocked_cond"
    BLOCKED_SEM = "blocked_sem"
    BLOCKED_BARRIER = "blocked_barrier"
    EXITED = "exited"


@dataclass
class MutexState:
    lock_id: str
    lock_kind: LockKind = LockKind.MUTEX
    owner: Optional[str] = None
    recursion_count: int = 0
    initialized: bool = True
    destroyed: bool = False
    sync_vc: Dict[str, int] = field(default_factory=dict)

    def clone(self) -> MutexState:
        return MutexState(
            lock_id=self.lock_id,
            lock_kind=self.lock_kind,
            owner=self.owner,
            recursion_count=self.recursion_count,
            initialized=self.initialized,
            destroyed=self.destroyed,
            sync_vc=dict(self.sync_vc),
        )


@dataclass
class RWLockState:
    lock_id: str
    readers: Set[str] = field(default_factory=set)
    writer: Optional[str] = None
    sync_vc: Dict[str, int] = field(default_factory=dict)

    def clone(self) -> RWLockState:
        return RWLockState(
            lock_id=self.lock_id,
            readers=set(self.readers),
            writer=self.writer,
            sync_vc=dict(self.sync_vc),
        )


@dataclass
class SemState:
    sem_id: str
    count: int = 0
    sync_vc: Dict[str, int] = field(default_factory=dict)

    def clone(self) -> SemState:
        return SemState(sem_id=self.sem_id, count=self.count, sync_vc=dict(self.sync_vc))


@dataclass
class CondState:
    cond_id: str
    waiters: List[str] = field(default_factory=list)
    sync_vc: Dict[str, int] = field(default_factory=dict)

    def clone(self) -> CondState:
        return CondState(cond_id=self.cond_id, waiters=list(self.waiters), sync_vc=dict(self.sync_vc))


@dataclass
class BarrierState:
    barrier_id: str
    threshold: int = 1
    waiting: List[str] = field(default_factory=list)
    sync_vc: Dict[str, int] = field(default_factory=dict)

    def clone(self) -> BarrierState:
        return BarrierState(
            barrier_id=self.barrier_id,
            threshold=self.threshold,
            waiting=list(self.waiting),
            sync_vc=dict(self.sync_vc),
        )


@dataclass
class ThreadContext:
    tid: str
    status: ThreadStatus = ThreadStatus.READY
    blocked_on: Optional[str] = None
    wait_aux: Optional[str] = None
    call_stack: List[CallFrame] = field(default_factory=list)
    clock: Dict[str, int] = field(default_factory=dict)
    held_mutexes: List[str] = field(default_factory=list)
    held_rdlocks: Set[str] = field(default_factory=set)
    held_wrlocks: Set[str] = field(default_factory=set)
    in_atomic: bool = False
    detached: bool = False
    joined_by: Optional[str] = None

    def clone(self) -> ThreadContext:
        return ThreadContext(
            tid=self.tid,
            status=self.status,
            blocked_on=self.blocked_on,
            wait_aux=self.wait_aux,
            call_stack=[f.clone() for f in self.call_stack],
            clock=dict(self.clock),
            held_mutexes=list(self.held_mutexes),
            held_rdlocks=set(self.held_rdlocks),
            held_wrlocks=set(self.held_wrlocks),
            in_atomic=self.in_atomic,
            detached=self.detached,
            joined_by=self.joined_by,
        )


@dataclass(frozen=True)
class VisibleAccess:
    """Single visible memory or synchronization event performed by a thread macro-step."""

    kind: str  # READ | WRITE | ATOMIC_READ | ATOMIC_WRITE | LOCK_ACQ | LOCK_REL | LOCK_DESTROY | SPAWN | JOIN | EXIT | COND_WAIT | COND_SIG
    target_key: str
    obj_id: Optional[int] = None
    offset_concrete: Optional[int] = None
    offset_expr: Optional[SymBV] = None
    byte_len: int = 1
    is_atomic: bool = False
    lockset: FrozenSet[str] = frozenset()
    excl_lockset: FrozenSet[str] = frozenset()
    span: Optional[SourceSpan] = None
    fn_name: str = ""
    block_name: str = ""


@dataclass
class TraceEvent:
    step_idx: int
    tid: str
    clock: Dict[str, int]
    accesses: List[VisibleAccess] = field(default_factory=list)


@dataclass
class ConcurrentState:
    """Global multi-threaded symbolic execution snapshot."""

    threads: Dict[str, ThreadContext]
    thread_order: List[str]
    memory: SymbolicMemory
    path_constraints: List[SymBool] = field(default_factory=list)
    sym_inputs: List[Tuple[str, SymExpr, bool, int, Optional[SourceSpan]]] = field(default_factory=list)
    escaped_objs: Set[int] = field(default_factory=set)
    mutexes: Dict[str, MutexState] = field(default_factory=dict)
    rwlocks: Dict[str, RWLockState] = field(default_factory=dict)
    semaphores: Dict[str, SemState] = field(default_factory=dict)
    condvars: Dict[str, CondState] = field(default_factory=dict)
    barriers: Dict[str, BarrierState] = field(default_factory=dict)
    thread_handles: Dict[Tuple[int, int], str] = field(default_factory=dict)
    thread_id_nums: Dict[int, str] = field(default_factory=dict)
    next_tid_num: int = 1
    schedule: List[Tuple[str, int]] = field(default_factory=list)
    last_tid: Optional[str] = None
    context_switches: int = 0
    total_steps: int = 0
    witness: List[WitnessStep] = field(default_factory=list)
    trace: List[TraceEvent] = field(default_factory=list)

    def clone(self) -> ConcurrentState:
        return ConcurrentState(
            threads={tid: t.clone() for tid, t in self.threads.items()},
            thread_order=list(self.thread_order),
            memory=self.memory.clone(),
            path_constraints=list(self.path_constraints),
            sym_inputs=list(self.sym_inputs),
            escaped_objs=set(self.escaped_objs),
            mutexes={k: v.clone() for k, v in self.mutexes.items()},
            rwlocks={k: v.clone() for k, v in self.rwlocks.items()},
            semaphores={k: v.clone() for k, v in self.semaphores.items()},
            condvars={k: v.clone() for k, v in self.condvars.items()},
            barriers={k: v.clone() for k, v in self.barriers.items()},
            thread_handles=dict(self.thread_handles),
            thread_id_nums=dict(self.thread_id_nums),
            next_tid_num=self.next_tid_num,
            schedule=list(self.schedule),
            last_tid=self.last_tid,
            context_switches=self.context_switches,
            total_steps=self.total_steps,
            witness=list(self.witness),
            trace=list(self.trace),
        )


@dataclass
class ConcurrentExecResult:
    diagnostics: List[Diagnostic] = field(default_factory=list)
    interleavings_explored: int = 0
    dpor_pruned_branches: int = 0
    solver_queries: int = 0
    metrics: AnalysisMetrics = field(default_factory=AnalysisMetrics)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _vc_merge(dst: Dict[str, int], src: Dict[str, int]) -> None:
    for k, v in src.items():
        if v > dst.get(k, 0):
            dst[k] = v


def _vc_happens_before(ev_a: TraceEvent, ev_b: TraceEvent) -> bool:
    """Return True iff `ev_a` causally happens-before `ev_b`."""
    return ev_a.clock.get(ev_a.tid, 0) <= ev_b.clock.get(ev_a.tid, 0)


def _accesses_conflict(a: VisibleAccess, b: VisibleAccess) -> bool:
    if a.target_key != b.target_key:
        return False
    if a.target_key.startswith("mem:"):
        if a.kind == "READ" and b.kind == "READ":
            return False
        if a.offset_concrete is not None and b.offset_concrete is not None:
            a_end = a.offset_concrete + a.byte_len
            b_end = b.offset_concrete + b.byte_len
            return not (a_end <= b.offset_concrete or b_end <= a.offset_concrete)
        return True
    if a.target_key.startswith("lock:"):
        return True
    if a.target_key.startswith("rwlock:"):
        return "WR" in a.kind or "WR" in b.kind or "DESTROY" in a.kind or "DESTROY" in b.kind
    if a.target_key.startswith("thread:") or a.target_key.startswith("cond:") or a.target_key.startswith("sem:") or a.target_key.startswith("barrier:"):
        return True
    return False


def _events_dependent(ev_a: TraceEvent, ev_b: TraceEvent) -> bool:
    if ev_a.tid == ev_b.tid:
        return False
    for a in ev_a.accesses:
        for b in ev_b.accesses:
            if _accesses_conflict(a, b):
                return True
    return False


# ---------------------------------------------------------------------------
# Concurrent Symbolic Explorer with Source-DPOR & Sleep Sets
# ---------------------------------------------------------------------------


class ConcurrentSymbolicExplorer:
    """Bounded multi-threaded symbolic executor with Source-DPOR & Sleep Sets."""

    def __init__(self, config: Optional[SymbolicConfig] = None) -> None:
        self.config = config or SymbolicConfig()
        self._helper = SymbolicExecutor(self.config)
        self._solver_queries = 0
        self._interleavings = 0
        self._pruned = 0
        self._diags: List[Diagnostic] = []
        self._diag_keys: Set[Tuple[Any, ...]] = set()
        self._sym_seq = 0

    def _next_sym(self, prefix: str) -> str:
        self._sym_seq += 1
        return f"{prefix}_{self._sym_seq}"

    def explore(self, module: IRModule) -> ConcurrentExecResult:
        """Explore thread interleavings + symbolic inputs of `module` using Source-DPOR."""
        self._solver_queries = 0
        self._interleavings = 0
        self._pruned = 0
        self._diags = []
        self._diag_keys = set()
        metrics = AnalysisMetrics()

        with metrics.measure("concurrent_symbolic_dpor") as pm:
            main_fn = module.get_function("main")
            if main_fn is None or main_fn.is_declaration:
                return ConcurrentExecResult(metrics=metrics)

            # Precompute Andersen thread-escaped locations if available
            try:
                pts = AndersenPointsToAnalyzer(module).solve()
                escaped_names = {loc.loc_id for loc in pts.escaped_locations}
            except Exception:
                escaped_names = set()

            init_state = self._create_initial_state(module, main_fn)
            self._dpor_dfs(module, init_state, sleep_set=set(), escaped_names=escaped_names)

            pm.queries = self._solver_queries
            pm.items_analyzed = self._interleavings

        return ConcurrentExecResult(
            diagnostics=list(self._diags),
            interleavings_explored=self._interleavings,
            dpor_pruned_branches=self._pruned,
            solver_queries=self._solver_queries,
            metrics=metrics,
        )

    def _create_initial_state(self, module: IRModule, main_fn: IRFunction) -> ConcurrentState:
        seq_init = self._helper._create_entry_state(module, main_fn)
        t0 = ThreadContext(
            tid="T0",
            status=ThreadStatus.READY,
            call_stack=seq_init.call_stack,
            clock={"T0": 1},
        )
        escaped_objs: Set[int] = set()
        for gname in module.globals:
            gp = seq_init.memory.get_global_ptr(gname)
            if gp is not None and gp.concrete_base is not None:
                escaped_objs.add(gp.concrete_base)

        return ConcurrentState(
            threads={"T0": t0},
            thread_order=["T0"],
            memory=seq_init.memory,
            path_constraints=seq_init.path_constraints,
            sym_inputs=seq_init.sym_inputs,
            escaped_objs=escaped_objs,
        )

    # ------------------------------------------------------------------
    # Enabled Threads, Blocking, and Deadlock Checks
    # ------------------------------------------------------------------

    def _is_thread_runnable(self, state: ConcurrentState, th: ThreadContext) -> bool:
        if th.status != ThreadStatus.READY or not th.call_stack:
            return False
        fr = th.call_stack[-1]
        blk = fr.function.blocks[fr.block_label]
        if fr.instr_index >= len(blk.instructions):
            return False
        ins = blk.instructions[fr.instr_index]
        layout = fr.function.return_type  # only need ins.opcode and operands

        if ins.opcode == IROpcode.MUTEX_LOCK and ins.operands:
            lid = self._peek_sync_id(state, th, fr, ins.operands[0])
            ms = state.mutexes.get(lid)
            if ms is not None and ms.owner is not None and ms.owner != th.tid:
                # Would block unless recursive (handled at execution) or self-deadlock (reportable!)
                if ms.lock_kind != LockKind.RECURSIVE_MUTEX:
                    return False
        elif ins.opcode == IROpcode.RWLOCK_RDLOCK and ins.operands:
            lid = self._peek_sync_id(state, th, fr, ins.operands[0])
            rw = state.rwlocks.get(lid)
            if rw is not None and rw.writer is not None and rw.writer != th.tid:
                return False
        elif ins.opcode == IROpcode.RWLOCK_WRLOCK and ins.operands:
            lid = self._peek_sync_id(state, th, fr, ins.operands[0])
            rw = state.rwlocks.get(lid)
            if rw is not None and (
                (rw.writer is not None and rw.writer != th.tid)
                or (len(rw.readers - {th.tid}) > 0)
            ):
                return False
        elif ins.opcode == IROpcode.THREAD_JOIN and ins.operands:
            target_tid = self._peek_joined_tid(state, fr, ins.operands[0])
            if target_tid is not None and target_tid in state.threads:
                if state.threads[target_tid].status != ThreadStatus.EXITED:
                    return False
        elif ins.opcode == IROpcode.SEM_WAIT and ins.operands:
            sid = self._peek_sync_id(state, th, fr, ins.operands[0])
            sem = state.semaphores.get(sid)
            if sem is not None and sem.count <= 0:
                return False
        return True

    def _peek_sync_id(
        self, state: ConcurrentState, th: ThreadContext, fr: CallFrame, op_val: Any
    ) -> str:
        val = self._helper._eval_val(
            type("_Tmp", (), {"memory": state.memory})(),  # type: ignore[arg-type]
            fr,
            op_val,
            DataLayout(),
        )
        ptr = self._helper._to_ptr(val)
        return f"{ptr.concrete_base}:{ptr.concrete_offset}"

    def _peek_joined_tid(self, state: ConcurrentState, fr: CallFrame, op_val: Any) -> Optional[str]:
        val = self._helper._eval_val(
            type("_Tmp", (), {"memory": state.memory})(),  # type: ignore[arg-type]
            fr,
            op_val,
            DataLayout(),
        )
        if isinstance(val, SymBV) and val.bv_value is not None:
            return state.thread_id_nums.get(val.bv_value)
        if isinstance(val, SymbolicPointer) and val.concrete_base is not None:
            key = (val.concrete_base, val.concrete_offset or 0)
            return state.thread_handles.get(key)
        return None

    def _enabled_threads(self, state: ConcurrentState) -> List[str]:
        # If any thread is inside __VERIFIER_atomic_begin..end, only that thread is runnable
        for tid in state.thread_order:
            th = state.threads[tid]
            if th.in_atomic and th.status == ThreadStatus.READY:
                return [tid]
        return [tid for tid in state.thread_order if self._is_thread_runnable(state, state.threads[tid])]

    def _check_deadlock_at_stall(self, state: ConcurrentState) -> None:
        """Called when enabled_threads == []; checks if non-exited threads are deadlocked."""
        active = [
            tid for tid in state.thread_order if state.threads[tid].status != ThreadStatus.EXITED
        ]
        if not active:
            return

        # Build wait-for graph among active threads
        wait_for: Dict[str, Tuple[str, Optional[str]]] = {}  # tid -> (blocker_tid, lock_id)
        for tid in active:
            th = state.threads[tid]
            if th.status == ThreadStatus.READY and th.call_stack:
                fr = th.call_stack[-1]
                ins = fr.function.blocks[fr.block_label].instructions[fr.instr_index]
                if ins.opcode == IROpcode.MUTEX_LOCK and ins.operands:
                    lid = self._peek_sync_id(state, th, fr, ins.operands[0])
                    ms = state.mutexes.get(lid)
                    if ms and ms.owner and ms.owner != tid:
                        wait_for[tid] = (ms.owner, lid)
                elif ins.opcode in (IROpcode.RWLOCK_RDLOCK, IROpcode.RWLOCK_WRLOCK) and ins.operands:
                    lid = self._peek_sync_id(state, th, fr, ins.operands[0])
                    rw = state.rwlocks.get(lid)
                    if rw and rw.writer and rw.writer != tid:
                        wait_for[tid] = (rw.writer, lid)
                    elif rw and rw.readers:
                        for r_tid in rw.readers:
                            if r_tid != tid:
                                wait_for[tid] = (r_tid, lid)
                                break
                elif ins.opcode == IROpcode.THREAD_JOIN and ins.operands:
                    jtid = self._peek_joined_tid(state, fr, ins.operands[0])
                    if jtid:
                        wait_for[tid] = (jtid, f"join:{jtid}")
            elif th.status == ThreadStatus.BLOCKED_COND:
                wait_for[tid] = (tid, f"cond:{th.blocked_on}")

        # Detect cycle in wait_for
        visited: Set[str] = set()
        for start in active:
            if start in visited or start not in wait_for:
                continue
            path: List[str] = []
            locks: List[str] = []
            cur: Optional[str] = start
            in_path: Dict[str, int] = {}
            while cur is not None and cur in wait_for:
                if cur in in_path:
                    idx = in_path[cur]
                    cycle_locks = locks[idx:]
                    model = self._solve(state.path_constraints)
                    if model is not None:
                        fr = state.threads[cur].call_stack[-1] if state.threads[cur].call_stack else None
                        ins = (
                            fr.function.blocks[fr.block_label].instructions[fr.instr_index]
                            if fr and fr.instr_index < len(fr.function.blocks[fr.block_label].instructions)
                            else None
                        )
                        self._record_diag(
                            state=state,
                            tid=cur,
                            category=BugCategory.DEADLOCK_CYCLE,
                            message=f"Deadlock cycle across threads {path[idx:]} on locks {cycle_locks}",
                            fn_name=fr.function.name if fr else "<thread>",
                            span=ins.span if ins else None,
                            model=model,
                            lock_cycle=cycle_locks,
                        )
                    return
                in_path[cur] = len(path)
                path.append(cur)
                nxt, lid = wait_for[cur]
                if lid:
                    locks.append(lid)
                visited.add(cur)
                cur = nxt

        # Generic stall (e.g. condvar lost wakeup or barrier/sem deadlock)
        first_tid = active[0]
        fr = state.threads[first_tid].call_stack[-1] if state.threads[first_tid].call_stack else None
        model = self._solve(state.path_constraints)
        if model is not None:
            self._record_diag(
                state=state,
                tid=first_tid,
                category=BugCategory.DEADLOCK_CYCLE,
                message=f"Thread stall / deadlock involving {active}",
                fn_name=fr.function.name if fr else "<thread>",
                span=fr.function.blocks[fr.block_label].instructions[fr.instr_index].span
                if fr and fr.instr_index < len(fr.function.blocks[fr.block_label].instructions)
                else None,
                model=model,
                lock_cycle=list(active),
            )

    # ------------------------------------------------------------------
    # Source-DPOR & Sleep-Set Recursive Explorer
    # ------------------------------------------------------------------

    def _dpor_dfs(
        self,
        module: IRModule,
        state: ConcurrentState,
        sleep_set: Set[str],
        escaped_names: Set[str],
    ) -> List[TraceEvent]:
        """Explore interleavings from `state` with `sleep_set`. Returns observed child traces for race check."""
        if self._interleavings >= self.config.max_paths or state.total_steps >= self.config.max_thread_steps:
            self._interleavings += 1
            return []

        enabled = self._enabled_threads(state)
        if not enabled:
            self._check_deadlock_at_stall(state)
            self._interleavings += 1
            return []

        candidates = [t for t in enabled if t not in sleep_set]
        if not candidates:
            self._pruned += 1
            self._interleavings += 1
            return []

        # Order candidates: prefer continuing last_tid first (minimizes context switches)
        if state.last_tid in candidates:
            candidates.remove(state.last_tid)
            candidates.insert(0, state.last_tid)

        backtrack: List[str] = [candidates[0]]
        explored_set: Set[str] = set()
        local_sleep = set(sleep_set)
        all_events: List[TraceEvent] = []
        depth_here = len(state.trace)

        idx = 0
        while idx < len(backtrack):
            tid = backtrack[idx]
            idx += 1
            if tid in explored_set or tid in local_sleep or tid not in enabled:
                continue
            explored_set.add(tid)

            # Enforce preemption bound (`max_context_switches`)
            switches = state.context_switches + (
                1 if (state.last_tid is not None and state.last_tid != tid and state.threads[state.last_tid].status == ThreadStatus.READY) else 0
            )
            if switches > self.config.max_context_switches:
                continue

            next_states, step_events = self._step_thread(module, state, tid, switches, escaped_names)
            for nxt_state, ev in zip(next_states, step_events):
                # Analyze races between `ev` and prior trace events `state.trace[:depth_here]`
                self._analyze_races_and_backtrack(
                    state_at_root=state,
                    prior_trace=state.trace,
                    new_event=ev,
                    nxt_state=nxt_state,
                    future_backtracks=None,
                )
                # Compute child sleep set: keep threads from local_sleep independent with `ev`
                child_sleep = {
                    s_tid
                    for s_tid in local_sleep
                    if not self._thread_next_conflicts_with(module, nxt_state, s_tid, ev)
                }
                sub_events = self._dpor_dfs(module, nxt_state, child_sleep, escaped_names)
                all_events.append(ev)
                all_events.extend(sub_events)

                # Source-DPOR backtracking check against events observed in subtree
                for sub_ev in sub_events:
                    if sub_ev.tid == tid:
                        continue
                    for prior_ev in nxt_state.trace:
                        pass
                    if _events_dependent(ev, sub_ev) and not _vc_happens_before(ev, sub_ev):
                        # Find candidate thread enabled here that led to sub_ev
                        cand_p = self._find_causal_starter(enabled, ev, sub_ev, nxt_state.trace[depth_here:])
                        if cand_p is not None and cand_p not in backtrack and cand_p not in local_sleep:
                            backtrack.append(cand_p)

            local_sleep.add(tid)

        return all_events

    def _find_causal_starter(
        self,
        enabled_here: List[str],
        ev: TraceEvent,
        sub_ev: TraceEvent,
        suffix_trace: List[TraceEvent],
    ) -> Optional[str]:
        if sub_ev.tid in enabled_here:
            return sub_ev.tid
        for mid in suffix_trace:
            if mid.tid in enabled_here and mid.tid != ev.tid and _vc_happens_before(mid, sub_ev):
                return mid.tid
        return None

    def _thread_next_conflicts_with(
        self, module: IRModule, state: ConcurrentState, s_tid: str, ev: TraceEvent
    ) -> bool:
        th = state.threads.get(s_tid)
        if th is None or th.status != ThreadStatus.READY or not th.call_stack:
            return False
        fr = th.call_stack[-1]
        blk = fr.function.blocks[fr.block_label]
        if fr.instr_index >= len(blk.instructions):
            return False
        ins = blk.instructions[fr.instr_index]
        # Conservatively treat lock/sync/mem operations by slept thread as possibly conflicting
        # only if target matches `ev`'s targets
        if ins.opcode in (IROpcode.LOAD, IROpcode.STORE, IROpcode.ATOMIC_LOAD, IROpcode.ATOMIC_STORE, IROpcode.ATOMIC_RMW, IROpcode.ATOMIC_CAS):
            ptr_op = ins.operands[1] if ins.opcode in (IROpcode.STORE, IROpcode.ATOMIC_STORE) else ins.operands[0]
            val = self._helper._eval_val(type("_T", (), {"memory": state.memory})(), fr, ptr_op, module.type_registry.layout)  # type: ignore[arg-type]
            ptr = self._helper._to_ptr(val)
            for acc in ev.accesses:
                if acc.obj_id is not None and ptr.concrete_base == acc.obj_id:
                    return True
            return False
        return True

    def _analyze_races_and_backtrack(
        self,
        state_at_root: ConcurrentState,
        prior_trace: List[TraceEvent],
        new_event: TraceEvent,
        nxt_state: ConcurrentState,
        future_backtracks: Any,
    ) -> None:
        """Detect unsynchronized data races between `new_event` and `prior_trace`."""
        for prev_ev in prior_trace:
            if prev_ev.tid == new_event.tid:
                continue
            if _vc_happens_before(prev_ev, new_event):
                continue
            for a1 in prev_ev.accesses:
                for a2 in new_event.accesses:
                    if not (a1.target_key.startswith("mem:") and a1.target_key == a2.target_key):
                        continue
                    if a1.kind == "READ" and a2.kind == "READ":
                        continue
                    if a1.is_atomic and a2.is_atomic:
                        continue
                    if a1.excl_lockset & a2.excl_lockset:
                        continue
                    # Check byte overlap (or symbolic offset equality feasibility)
                    extra_conds: List[SymBool] = []
                    if a1.offset_concrete is not None and a2.offset_concrete is not None:
                        if a1.offset_concrete + a1.byte_len <= a2.offset_concrete or a2.offset_concrete + a2.byte_len <= a1.offset_concrete:
                            continue
                    elif a1.offset_expr is not None and a2.offset_expr is not None:
                        extra_conds.append(eq(a1.offset_expr, a2.offset_expr))

                    model = self._solve(nxt_state.path_constraints + extra_conds)
                    if model is not None:
                        sec = [("conflicting access by " + prev_ev.tid, a1.span)] if a1.span else []
                        self._record_diag(
                            state=nxt_state,
                            tid=new_event.tid,
                            category=BugCategory.DATA_RACE,
                            message=(
                                f"Data race on {a1.target_key}: "
                                f"{prev_ev.tid} ({a1.kind}) and {new_event.tid} ({a2.kind}) without common lock or happens-before"
                            ),
                            fn_name=a2.fn_name,
                            span=a2.span,
                            model=model,
                            failing_expr=extra_conds[0] if extra_conds else None,
                            secondary_spans=sec,
                        )

    # ------------------------------------------------------------------
    # Single Thread Macro-Step Execution
    # ------------------------------------------------------------------

    def _step_thread(
        self,
        module: IRModule,
        base_state: ConcurrentState,
        tid: str,
        new_switches: int,
        escaped_names: Set[str],
    ) -> Tuple[List[ConcurrentState], List[TraceEvent]]:
        """Run thread `tid` until next visible sync/shared-mem event or branch fork."""
        st = base_state.clone()
        st.context_switches = new_switches
        st.last_tid = tid
        th = st.threads[tid]
        layout = module.type_registry.layout

        step_idx = len(st.schedule)
        st.schedule.append((tid, step_idx))
        th.clock[tid] = th.clock.get(tid, 0) + 1
        ev = TraceEvent(step_idx=step_idx, tid=tid, clock=dict(th.clock))

        max_local_steps = 64
        local_steps = 0

        while local_steps < max_local_steps and th.status == ThreadStatus.READY and th.call_stack:
            local_steps += 1
            st.total_steps += 1
            fr = th.call_stack[-1]
            blk = fr.function.blocks[fr.block_label]
            if fr.instr_index >= len(blk.instructions):
                th.status = ThreadStatus.EXITED
                break

            ins = blk.instructions[fr.instr_index]
            op = ins.opcode

            # Check symbolic branch forks
            if op == IROpcode.COND_BR:
                cond_expr = self._helper._to_bool(self._eval(st, fr, ins.operands[0], layout))
                t_lbl, f_lbl = ins.targets[0], ins.targets[1]
                if cond_expr.is_true:
                    fr.prev_block_label = fr.block_label
                    fr.block_label = t_lbl
                    fr.instr_index = 0
                    continue
                if cond_expr.is_false:
                    fr.prev_block_label = fr.block_label
                    fr.block_label = f_lbl
                    fr.instr_index = 0
                    continue

                t_sat = self._solve(st.path_constraints + [cond_expr]) is not None
                f_sat = self._solve(st.path_constraints + [lnot(cond_expr)]) is not None
                if t_sat and not f_sat:
                    st.path_constraints.append(cond_expr)
                    fr.prev_block_label = fr.block_label
                    fr.block_label = t_lbl
                    fr.instr_index = 0
                    continue
                if f_sat and not t_sat:
                    st.path_constraints.append(lnot(cond_expr))
                    fr.prev_block_label = fr.block_label
                    fr.block_label = f_lbl
                    fr.instr_index = 0
                    continue
                if not t_sat and not f_sat:
                    th.status = ThreadStatus.EXITED
                    break

                # Fork ConcurrentState across both branches!
                st_f = st.clone()
                st_f.path_constraints.append(lnot(cond_expr))
                fr_f = st_f.threads[tid].call_stack[-1]
                fr_f.prev_block_label = fr.block_label
                fr_f.block_label = f_lbl
                fr_f.instr_index = 0

                st.path_constraints.append(cond_expr)
                fr.prev_block_label = fr.block_label
                fr.block_label = t_lbl
                fr.instr_index = 0

                ev_t = TraceEvent(step_idx=step_idx, tid=tid, clock=dict(th.clock), accesses=list(ev.accesses))
                ev_f = TraceEvent(step_idx=step_idx, tid=tid, clock=dict(th.clock), accesses=list(ev.accesses))
                st.trace.append(ev_t)
                st_f.trace.append(ev_f)
                return [st, st_f], [ev_t, ev_f]

            # Execute single instruction; returns True if visible preemption boundary hit
            is_visible = self._exec_concurrent_instr(module, st, th, fr, ins, layout, ev, escaped_names)
            if is_visible or th.status != ThreadStatus.READY:
                break

        st.trace.append(ev)
        return [st], [ev]

    def _eval(self, st: ConcurrentState, fr: CallFrame, val: Any, layout: DataLayout) -> SymVal:
        dummy_state = type("_S", (), {"memory": st.memory})()
        return self._helper._eval_val(dummy_state, fr, val, layout)  # type: ignore[arg-type]

    def _held_lockset(self, th: ThreadContext) -> FrozenSet[str]:
        return frozenset(th.held_mutexes) | frozenset(th.held_rdlocks) | frozenset(th.held_wrlocks)

    def _held_excl_lockset(self, th: ThreadContext) -> FrozenSet[str]:
        return frozenset(th.held_mutexes) | frozenset(th.held_wrlocks)

    def _mark_escaped(self, st: ConcurrentState, val: Any) -> None:
        if isinstance(val, SymbolicPointer):
            for cid in val.candidate_bases():
                if cid > 0 and cid not in st.escaped_objs:
                    st.escaped_objs.add(cid)
                    obj = st.memory.get_obj(cid)
                    if obj is not None:
                        for p in obj.stored_pointers.values():
                            self._mark_escaped(st, p)

    def _exec_concurrent_instr(
        self,
        module: IRModule,
        st: ConcurrentState,
        th: ThreadContext,
        fr: CallFrame,
        ins: IRInstruction,
        layout: DataLayout,
        ev: TraceEvent,
        escaped_names: Set[str],
    ) -> bool:
        """Execute `ins` in thread `th`. Returns True if `ins` is a DPOR visible boundary."""
        op = ins.opcode
        fn = fr.function

        if op == IROpcode.BR:
            fr.prev_block_label = fr.block_label
            fr.block_label = ins.targets[0]
            fr.instr_index = 0
            return False

        if op in (IROpcode.RET, IROpcode.THREAD_EXIT, IROpcode.UNREACHABLE):
            ret_val = self._eval(st, fr, ins.operands[0], layout) if (op == IROpcode.RET and ins.operands) else None
            popped = th.call_stack.pop()
            st.memory.mark_stack_frame_dead(popped.local_allocas)
            if not th.call_stack or op == IROpcode.THREAD_EXIT:
                th.status = ThreadStatus.EXITED
                ev.accesses.append(VisibleAccess("EXIT", f"thread:{th.tid}", span=ins.span, fn_name=fn.name, block_name=fr.block_label))
                # Wake any joiners waiting on th.tid
                for other in st.threads.values():
                    if other.status == ThreadStatus.BLOCKED_JOIN and other.blocked_on == th.tid:
                        other.status = ThreadStatus.READY
                        other.blocked_on = None
                        _vc_merge(other.clock, th.clock)
                # Check thread leaks when main thread (T0) exits
                if th.tid == "T0":
                    for otid, oth in st.threads.items():
                        if otid != "T0" and not oth.detached and oth.joined_by is None:
                            model = self._solve(st.path_constraints)
                            if model is not None:
                                self._record_diag(
                                    state=st,
                                    tid=th.tid,
                                    category=BugCategory.THREAD_LEAK,
                                    message=f"Thread {otid} spawned but never joined or detached before main() exit",
                                    fn_name=fn.name,
                                    span=ins.span,
                                    model=model,
                                )
                    # Check heap memory leaks if all threads have exited
                    if all(o.status == ThreadStatus.EXITED for o in st.threads.values()):
                        surviving = [
                            gp.concrete_base
                            for g in module.globals
                            if (gp := st.memory.get_global_ptr(g)) is not None and gp.concrete_base is not None
                        ]
                        leaks = st.memory.find_unreachable_heap_leaks([], surviving)
                        if leaks:
                            model = self._solve(st.path_constraints)
                            if model is not None:
                                for lobj in leaks:
                                    self._record_diag(
                                        state=st,
                                        tid=th.tid,
                                        category=BugCategory.MEMORY_LEAK,
                                        message=f"Heap memory leak of '{lobj.name}' after thread completion",
                                        fn_name=fn.name,
                                        span=ins.span or lobj.alloc_span,
                                        model=model,
                                    )
                return True
            caller = th.call_stack[-1]
            if popped.return_target_reg is not None and ret_val is not None:
                caller.regs[popped.return_target_reg] = ret_val
            caller.instr_index += 1
            return False

        fr.instr_index += 1

        # Concurrency & Synchronization Opcodes
        if op == IROpcode.ATOMIC_BEGIN:
            th.in_atomic = True
            return False
        if op == IROpcode.ATOMIC_END:
            th.in_atomic = False
            return True

        if op == IROpcode.THREAD_SPAWN:
            th_ptr = self._helper._to_ptr(self._eval(st, fr, ins.operands[0], layout))
            fn_name = ins.callee_name
            if not fn_name and len(ins.operands) >= 3 and isinstance(ins.operands[2], IRFunctionRef):
                fn_name = ins.operands[2].name
            arg_val = self._eval(st, fr, ins.operands[3], layout) if len(ins.operands) >= 4 else SymbolicPointer.null()
            self._mark_escaped(st, arg_val)

            new_tid = f"T{st.next_tid_num}"
            tid_num = st.next_tid_num
            st.next_tid_num += 1
            child_clock = dict(th.clock)
            child_clock[new_tid] = 1
            th.clock[th.tid] = th.clock.get(th.tid, 0) + 1

            if th_ptr.concrete_base is not None:
                st.thread_handles[(th_ptr.concrete_base, th_ptr.concrete_offset or 0)] = new_tid
                st.memory.store_value(th_ptr.concrete_base, th_ptr.offset_expr, bv_const(tid_num, 64), 8)
            st.thread_id_nums[tid_num] = new_tid

            callee = module.get_function(fn_name) if fn_name else None
            if callee is not None and not callee.is_declaration:
                cregs = {}
                if callee.parameters:
                    cregs[callee.parameters[0].register.full_name] = arg_val
                cframe = CallFrame(function=callee, block_label=callee.entry_block, regs=cregs)
                child = ThreadContext(tid=new_tid, status=ThreadStatus.READY, call_stack=[cframe], clock=child_clock)
            else:
                child = ThreadContext(tid=new_tid, status=ThreadStatus.EXITED, clock=child_clock)

            st.threads[new_tid] = child
            st.thread_order.append(new_tid)
            if ins.result is not None:
                fr.regs[ins.result.full_name] = bv_const(0, 32)
            ev.accesses.append(VisibleAccess("SPAWN", f"thread:{new_tid}", span=ins.span, fn_name=fn.name, block_name=fr.block_label))
            st.witness.append(
                WitnessStep(len(st.witness), th.tid, fn.name, f"Spawn thread {new_tid} (@{fn_name})", ins.span, fr.block_label, tuple(th.held_mutexes))
            )
            return True

        if op == IROpcode.THREAD_JOIN:
            target_tid = self._peek_joined_tid(st, fr, ins.operands[0])
            if target_tid is not None and target_tid in st.threads:
                target_th = st.threads[target_tid]
                target_th.joined_by = th.tid
                if target_th.status != ThreadStatus.EXITED:
                    th.status = ThreadStatus.BLOCKED_JOIN
                    th.blocked_on = target_tid
                    fr.instr_index -= 1
                    return True
                _vc_merge(th.clock, target_th.clock)
                ev.accesses.append(VisibleAccess("JOIN", f"thread:{target_tid}", span=ins.span, fn_name=fn.name, block_name=fr.block_label))
            if ins.result is not None:
                fr.regs[ins.result.full_name] = bv_const(0, 32)
            return True

        if op == IROpcode.THREAD_DETACH:
            target_tid = self._peek_joined_tid(st, fr, ins.operands[0])
            if target_tid is not None and target_tid in st.threads:
                st.threads[target_tid].detached = True
            if ins.result is not None:
                fr.regs[ins.result.full_name] = bv_const(0, 32)
            return True

        if op in (IROpcode.MUTEX_INIT, IROpcode.MUTEX_DESTROY, IROpcode.MUTEX_LOCK, IROpcode.MUTEX_TRYLOCK, IROpcode.MUTEX_UNLOCK):
            m_ptr = self._helper._to_ptr(self._eval(st, fr, ins.operands[0], layout))
            lid = f"{m_ptr.concrete_base}:{m_ptr.concrete_offset}"
            lkind = LockKind.MUTEX
            if isinstance(ins.operands[0].ir_type, PointerType) and isinstance(ins.operands[0].ir_type.pointee, LockType):
                lkind = ins.operands[0].ir_type.pointee.lock_kind

            ms = st.mutexes.get(lid)
            if ms is None:
                ms = MutexState(lock_id=lid, lock_kind=lkind)
                st.mutexes[lid] = ms

            if op == IROpcode.MUTEX_INIT:
                ms.owner = None
                ms.recursion_count = 0
                ms.destroyed = False
                ms.initialized = True
            elif op == IROpcode.MUTEX_DESTROY:
                if ms.owner is not None:
                    model = self._solve(st.path_constraints)
                    if model is not None:
                        self._record_diag(st, th.tid, BugCategory.LOCK_DESTROY_WHILE_HELD, f"Destroying mutex {lid} while held by {ms.owner}", fn.name, ins.span, model)
                ms.destroyed = True
                ev.accesses.append(VisibleAccess("LOCK_DESTROY", f"lock:{lid}", span=ins.span, fn_name=fn.name))
            elif op in (IROpcode.MUTEX_LOCK, IROpcode.MUTEX_TRYLOCK):
                if ms.owner == th.tid:
                    if ms.lock_kind == LockKind.RECURSIVE_MUTEX:
                        ms.recursion_count += 1
                    elif op == IROpcode.MUTEX_LOCK:
                        model = self._solve(st.path_constraints)
                        if model is not None:
                            self._record_diag(st, th.tid, BugCategory.SELF_DEADLOCK, f"Self-deadlock acquiring non-recursive mutex {lid} already held by {th.tid}", fn.name, ins.span, model, lock_cycle=[lid])
                        th.status = ThreadStatus.BLOCKED_MUTEX
                        th.blocked_on = lid
                        return True
                    else:
                        if ins.result is not None:
                            fr.regs[ins.result.full_name] = bv_const(1, 32)
                        return True
                elif ms.owner is not None:
                    if op == IROpcode.MUTEX_TRYLOCK:
                        if ins.result is not None:
                            fr.regs[ins.result.full_name] = bv_const(1, 32)
                        return True
                    th.status = ThreadStatus.BLOCKED_MUTEX
                    th.blocked_on = lid
                    fr.instr_index -= 1
                    return True
                else:
                    ms.owner = th.tid
                    ms.recursion_count = 1
                    th.held_mutexes.append(lid)
                    _vc_merge(th.clock, ms.sync_vc)
                    ev.accesses.append(VisibleAccess("LOCK_ACQ", f"lock:{lid}", span=ins.span, fn_name=fn.name))
            elif op == IROpcode.MUTEX_UNLOCK:
                if ms.owner != th.tid:
                    model = self._solve(st.path_constraints)
                    if model is not None:
                        self._record_diag(st, th.tid, BugCategory.UNLOCK_WITHOUT_LOCK, f"Thread {th.tid} unlocks mutex {lid} not held by it", fn.name, ins.span, model)
                else:
                    ms.recursion_count -= 1
                    if ms.recursion_count <= 0:
                        ms.owner = None
                        ms.recursion_count = 0
                        if lid in th.held_mutexes:
                            th.held_mutexes.remove(lid)
                        _vc_merge(ms.sync_vc, th.clock)
                        for other in st.threads.values():
                            if other.status == ThreadStatus.BLOCKED_MUTEX and other.blocked_on == lid:
                                other.status = ThreadStatus.READY
                                other.blocked_on = None
                    ev.accesses.append(VisibleAccess("LOCK_REL", f"lock:{lid}", span=ins.span, fn_name=fn.name))
            if ins.result is not None:
                fr.regs[ins.result.full_name] = bv_const(0, 32)
            st.witness.append(WitnessStep(len(st.witness), th.tid, fn.name, f"{op.value}({lid})", ins.span, fr.block_label, tuple(th.held_mutexes)))
            return True

        if op in (IROpcode.RWLOCK_RDLOCK, IROpcode.RWLOCK_WRLOCK, IROpcode.RWLOCK_TRYRDLOCK, IROpcode.RWLOCK_TRYWRLOCK, IROpcode.RWLOCK_UNLOCK):
            rw_ptr = self._helper._to_ptr(self._eval(st, fr, ins.operands[0], layout))
            lid = f"{rw_ptr.concrete_base}:{rw_ptr.concrete_offset}"
            rw = st.rwlocks.setdefault(lid, RWLockState(lock_id=lid))

            if op in (IROpcode.RWLOCK_RDLOCK, IROpcode.RWLOCK_TRYRDLOCK):
                if rw.writer is not None and rw.writer != th.tid:
                    if op == IROpcode.RWLOCK_TRYRDLOCK:
                        if ins.result is not None:
                            fr.regs[ins.result.full_name] = bv_const(1, 32)
                        return True
                    th.status = ThreadStatus.BLOCKED_RWLOCK_RD
                    th.blocked_on = lid
                    fr.instr_index -= 1
                    return True
                rw.readers.add(th.tid)
                th.held_rdlocks.add(lid)
                _vc_merge(th.clock, rw.sync_vc)
                ev.accesses.append(VisibleAccess("LOCK_RD", f"rwlock:{lid}", span=ins.span, fn_name=fn.name))
            elif op in (IROpcode.RWLOCK_WRLOCK, IROpcode.RWLOCK_TRYWRLOCK):
                if th.tid in rw.readers:
                    model = self._solve(st.path_constraints)
                    if model is not None:
                        self._record_diag(st, th.tid, BugCategory.RWLOCK_UPGRADE_DEADLOCK, f"RWLock upgrade deadlock on {lid}", fn.name, ins.span, model, lock_cycle=[lid])
                    th.status = ThreadStatus.BLOCKED_RWLOCK_WR
                    th.blocked_on = lid
                    return True
                if (rw.writer is not None and rw.writer != th.tid) or rw.readers:
                    if op == IROpcode.RWLOCK_TRYWRLOCK:
                        if ins.result is not None:
                            fr.regs[ins.result.full_name] = bv_const(1, 32)
                        return True
                    th.status = ThreadStatus.BLOCKED_RWLOCK_WR
                    th.blocked_on = lid
                    fr.instr_index -= 1
                    return True
                rw.writer = th.tid
                th.held_wrlocks.add(lid)
                _vc_merge(th.clock, rw.sync_vc)
                ev.accesses.append(VisibleAccess("LOCK_WR", f"rwlock:{lid}", span=ins.span, fn_name=fn.name))
            elif op == IROpcode.RWLOCK_UNLOCK:
                if rw.writer == th.tid:
                    rw.writer = None
                    th.held_wrlocks.discard(lid)
                elif th.tid in rw.readers:
                    rw.readers.discard(th.tid)
                    th.held_rdlocks.discard(lid)
                else:
                    model = self._solve(st.path_constraints)
                    if model is not None:
                        self._record_diag(st, th.tid, BugCategory.UNLOCK_WITHOUT_LOCK, f"Unlock unheld rwlock {lid}", fn.name, ins.span, model)
                _vc_merge(rw.sync_vc, th.clock)
                for other in st.threads.values():
                    if other.status in (ThreadStatus.BLOCKED_RWLOCK_RD, ThreadStatus.BLOCKED_RWLOCK_WR) and other.blocked_on == lid:
                        other.status = ThreadStatus.READY
                        other.blocked_on = None
                ev.accesses.append(VisibleAccess("LOCK_REL", f"rwlock:{lid}", span=ins.span, fn_name=fn.name))
            if ins.result is not None:
                fr.regs[ins.result.full_name] = bv_const(0, 32)
            return True

        if op in (IROpcode.COND_WAIT, IROpcode.COND_SIGNAL, IROpcode.COND_BROADCAST):
            c_ptr = self._helper._to_ptr(self._eval(st, fr, ins.operands[0], layout))
            cid = f"{c_ptr.concrete_base}:{c_ptr.concrete_offset}"
            cs = st.condvars.setdefault(cid, CondState(cond_id=cid))
            if op == IROpcode.COND_WAIT:
                m_ptr = self._helper._to_ptr(self._eval(st, fr, ins.operands[1], layout))
                mid = f"{m_ptr.concrete_base}:{m_ptr.concrete_offset}"
                ms = st.mutexes.get(mid)
                if ms is None or ms.owner != th.tid:
                    model = self._solve(st.path_constraints)
                    if model is not None:
                        self._record_diag(st, th.tid, BugCategory.CONDVAR_MISUSE, f"cond_wait({cid}) without holding mutex {mid}", fn.name, ins.span, model)
                else:
                    ms.owner = None
                    if mid in th.held_mutexes:
                        th.held_mutexes.remove(mid)
                    for other in st.threads.values():
                        if other.status == ThreadStatus.BLOCKED_MUTEX and other.blocked_on == mid:
                            other.status = ThreadStatus.READY
                            other.blocked_on = None
                cs.waiters.append(th.tid)
                th.status = ThreadStatus.BLOCKED_COND
                th.blocked_on = cid
                th.wait_aux = mid
                ev.accesses.append(VisibleAccess("COND_WAIT", f"cond:{cid}", span=ins.span, fn_name=fn.name))
            else:
                _vc_merge(cs.sync_vc, th.clock)
                woke = list(cs.waiters) if op == IROpcode.COND_BROADCAST else (cs.waiters[:1])
                for wtid in woke:
                    cs.waiters.remove(wtid)
                    wth = st.threads[wtid]
                    wth.status = ThreadStatus.READY
                    wth.blocked_on = None
                    _vc_merge(wth.clock, cs.sync_vc)
                    if wth.wait_aux and wth.wait_aux in st.mutexes:
                        ms = st.mutexes[wth.wait_aux]
                        if ms.owner is None:
                            ms.owner = wtid
                            wth.held_mutexes.append(wth.wait_aux)
                            _vc_merge(wth.clock, ms.sync_vc)
                        else:
                            wth.status = ThreadStatus.BLOCKED_MUTEX
                            wth.blocked_on = wth.wait_aux
                        wth.wait_aux = None
                ev.accesses.append(VisibleAccess("COND_SIG", f"cond:{cid}", span=ins.span, fn_name=fn.name))
            if ins.result is not None:
                fr.regs[ins.result.full_name] = bv_const(0, 32)
            return True

        if op in (IROpcode.SEM_INIT, IROpcode.SEM_WAIT, IROpcode.SEM_POST, IROpcode.SEM_DESTROY):
            s_ptr = self._helper._to_ptr(self._eval(st, fr, ins.operands[0], layout))
            sid = f"{s_ptr.concrete_base}:{s_ptr.concrete_offset}"
            sem = st.semaphores.setdefault(sid, SemState(sem_id=sid))
            if op == IROpcode.SEM_INIT and len(ins.operands) >= 3:
                iv = self._helper._to_bv(self._eval(st, fr, ins.operands[2], layout), 32)
                sem.count = iv.bv_value if iv.bv_value is not None else 1
            elif op == IROpcode.SEM_WAIT:
                if sem.count <= 0:
                    th.status = ThreadStatus.BLOCKED_SEM
                    th.blocked_on = sid
                    fr.instr_index -= 1
                    return True
                sem.count -= 1
                _vc_merge(th.clock, sem.sync_vc)
                ev.accesses.append(VisibleAccess("SEM_WAIT", f"sem:{sid}", span=ins.span, fn_name=fn.name))
            elif op == IROpcode.SEM_POST:
                sem.count += 1
                _vc_merge(sem.sync_vc, th.clock)
                for other in st.threads.values():
                    if other.status == ThreadStatus.BLOCKED_SEM and other.blocked_on == sid:
                        other.status = ThreadStatus.READY
                        other.blocked_on = None
                ev.accesses.append(VisibleAccess("SEM_POST", f"sem:{sid}", span=ins.span, fn_name=fn.name))
            if ins.result is not None:
                fr.regs[ins.result.full_name] = bv_const(0, 32)
            return True

        if op in (IROpcode.BARRIER_INIT, IROpcode.BARRIER_WAIT):
            b_ptr = self._helper._to_ptr(self._eval(st, fr, ins.operands[0], layout))
            bid = f"{b_ptr.concrete_base}:{b_ptr.concrete_offset}"
            bar = st.barriers.setdefault(bid, BarrierState(barrier_id=bid))
            if op == IROpcode.BARRIER_INIT and len(ins.operands) >= 3:
                cnt = self._helper._to_bv(self._eval(st, fr, ins.operands[2], layout), 32)
                bar.threshold = max(1, cnt.bv_value or 1)
            elif op == IROpcode.BARRIER_WAIT:
                _vc_merge(bar.sync_vc, th.clock)
                bar.waiting.append(th.tid)
                if len(bar.waiting) >= bar.threshold:
                    for wtid in bar.waiting:
                        wth = st.threads[wtid]
                        wth.status = ThreadStatus.READY
                        wth.blocked_on = None
                        _vc_merge(wth.clock, bar.sync_vc)
                    bar.waiting.clear()
                else:
                    th.status = ThreadStatus.BLOCKED_BARRIER
                    th.blocked_on = bid
                ev.accesses.append(VisibleAccess("BARRIER", f"barrier:{bid}", span=ins.span, fn_name=fn.name))
            if ins.result is not None:
                fr.regs[ins.result.full_name] = bv_const(0, 32)
            return True

        # Shared Memory & Atomic Instructions (track VisibleAccess for DPOR + Race check)
        if op in (IROpcode.LOAD, IROpcode.ATOMIC_LOAD, IROpcode.STORE, IROpcode.ATOMIC_STORE, IROpcode.ATOMIC_RMW, IROpcode.ATOMIC_CAS):
            is_atomic = op in (IROpcode.ATOMIC_LOAD, IROpcode.ATOMIC_STORE, IROpcode.ATOMIC_RMW, IROpcode.ATOMIC_CAS)
            is_write = op in (IROpcode.STORE, IROpcode.ATOMIC_STORE, IROpcode.ATOMIC_RMW, IROpcode.ATOMIC_CAS)
            ptr_op = ins.operands[1] if op in (IROpcode.STORE, IROpcode.ATOMIC_STORE) else ins.operands[0]
            ptr = self._helper._to_ptr(self._eval(st, fr, ptr_op, layout))
            access_bytes = (
                max(1, ins.result.ir_type.size_bytes(layout))
                if ins.result is not None
                else max(1, ins.operands[0].ir_type.size_bytes(layout))
            )

            # Delegate actual memory access + safety checking to sequential helper
            dummy_seq = type("_Seq", (), {
                "memory": st.memory,
                "path_constraints": st.path_constraints,
                "call_stack": th.call_stack,
                "sym_inputs": st.sym_inputs,
                "witness": st.witness,
                "terminated": False,
                "reported_keys": set(),
                "current_frame": fr,
                "depth": st.total_steps,
            })()
            # Perform safety check
            findings, valid_oids = st.memory.check_access(ptr, access_bytes, is_write=is_write, path_constraints=st.path_constraints)
            for f in findings:
                self._record_diag(st, th.tid, f.category, f.message, fn.name, ins.span, f.model, f.failing_condition)

            if op == IROpcode.STORE and isinstance(ins.operands[0].ir_type, PointerType):
                val_eval = self._eval(st, fr, ins.operands[0], layout)
                for oid in valid_oids:
                    if oid in st.escaped_objs:
                        self._mark_escaped(st, val_eval)

            # Perform state update via sequential executor instruction logic (rewinding instr_index by 1 temporarily)
            fr.instr_index -= 1
            step_diags: List[Diagnostic] = []
            self._helper._execute_instruction(module, dummy_seq, fr, ins, layout, step_diags)  # type: ignore[arg-type]
            for d in step_diags:
                self._record_diag(st, th.tid, d.category, d.message, fn.name, ins.span, {}, None)

            # Check if any accessed object is shared
            any_shared = False
            for oid in valid_oids:
                obj = st.memory.get_obj(oid)
                if obj is not None and (
                    oid in st.escaped_objs
                    or obj.region in (MemoryRegionKind.GLOBAL_VAR, MemoryRegionKind.HEAP_ALLOC, MemoryRegionKind.PARAM_EXTERNAL)
                    or obj.name in escaped_names
                ):
                    any_shared = True
                    ev.accesses.append(
                        VisibleAccess(
                            kind=("WRITE" if is_write else "READ"),
                            target_key=f"mem:{oid}",
                            obj_id=oid,
                            offset_concrete=ptr.concrete_offset,
                            offset_expr=ptr.offset_expr if ptr.concrete_offset is None else None,
                            byte_len=access_bytes,
                            is_atomic=is_atomic,
                            lockset=self._held_lockset(th),
                            excl_lockset=self._held_excl_lockset(th),
                            span=ins.span,
                            fn_name=fn.name,
                            block_name=fr.block_label,
                        )
                    )
            if any_shared:
                st.witness.append(
                    WitnessStep(len(st.witness), th.tid, fn.name, f"{op.value} shared {valid_oids}", ins.span, fr.block_label, tuple(th.held_mutexes))
                )
            return any_shared

        if op == IROpcode.ASSERT:
            cond = self._helper._to_bool(self._eval(st, fr, ins.operands[0], layout))
            model = self._solve(st.path_constraints + [lnot(cond)])
            if model is not None:
                self._record_diag(
                    st, th.tid, BugCategory.ASSERTION_FAILURE,
                    f"Concurrent assertion violation in {th.tid}: {format_expr(cond)}",
                    fn.name, ins.span, model, lnot(cond),
                )
            if not cond.is_true:
                st.path_constraints.append(cond)
            return True

        if op == IROpcode.ASSUME:
            cond = self._helper._to_bool(self._eval(st, fr, ins.operands[0], layout))
            if cond.is_false or self._solve(st.path_constraints + [cond]) is None:
                th.status = ThreadStatus.EXITED
                return True
            if not cond.is_true:
                st.path_constraints.append(cond)
            return False

        # Local non-visible SSA/memory/call instruction: execute via sequential helper
        fr.instr_index -= 1
        dummy_seq = type("_Seq", (), {
            "memory": st.memory,
            "path_constraints": st.path_constraints,
            "call_stack": th.call_stack,
            "sym_inputs": st.sym_inputs,
            "witness": st.witness,
            "terminated": False,
            "reported_keys": set(),
            "current_frame": fr,
            "depth": st.total_steps,
            "clone": lambda self=None: None,
        })()
        step_diags2: List[Diagnostic] = []
        self._helper._execute_instruction(module, dummy_seq, fr, ins, layout, step_diags2)  # type: ignore[arg-type]
        for d in step_diags2:
            self._record_diag(st, th.tid, d.category, d.message, fn.name, ins.span, {}, None)
        return False

    # ------------------------------------------------------------------
    # Solver & Diagnostics Helpers
    # ------------------------------------------------------------------

    def _solve(self, constraints: Sequence[SymBool]) -> Optional[Dict[str, Any]]:
        self._solver_queries += 1
        smt = SMTSolver(timeout_ms=self.config.solver_timeout_ms)
        for c in constraints:
            if c.is_false:
                return None
            if not c.is_true:
                smt.add(c)
        if smt.check_sat() == SatResult.SAT:
            return smt.get_model()
        return None

    def _record_diag(
        self,
        state: ConcurrentState,
        tid: str,
        category: BugCategory,
        message: str,
        fn_name: str,
        span: Optional[SourceSpan],
        model: Dict[str, Any],
        failing_expr: Optional[SymBool] = None,
        secondary_spans: Sequence[Tuple[str, SourceSpan]] = (),
        lock_cycle: Sequence[str] = (),
    ) -> None:
        inputs: Dict[str, Any] = {}
        for name, sym_expr, signed, width, _ in state.sym_inputs:
            raw = SMTSolver._eval_with_model(sym_expr, model)
            if isinstance(raw, int) and not isinstance(raw, bool):
                inputs[name] = to_signed(raw, width) if signed else raw
            else:
                inputs[name] = raw

        cex = Counterexample(
            inputs=inputs,
            thread_schedule=list(state.schedule),
            path_condition=" && ".join(format_expr(pc) for pc in state.path_constraints[:10]),
            failing_expression=format_expr(failing_expr) if failing_expr is not None else "",
            lock_cycle=list(lock_cycle),
        )
        witness = list(state.witness)
        witness.append(
            WitnessStep(
                step_index=len(witness),
                thread_id=tid,
                function_name=fn_name,
                description=message,
                span=span,
                lockset=tuple(state.threads[tid].held_mutexes) if tid in state.threads else (),
                state_summary={k: str(v) for k, v in inputs.items()},
            )
        )
        diag = Diagnostic(
            category=category,
            severity=BugSeverity.CRITICAL if category in (BugCategory.DEADLOCK_CYCLE, BugCategory.SELF_DEADLOCK, BugCategory.DATA_RACE, BugCategory.ASSERTION_FAILURE) else BugSeverity.HIGH,
            confidence=Confidence.CONFIRMED,
            engine=EngineSource.SYMBOLIC_EXEC,
            message=message,
            function_name=fn_name,
            span=span,
            secondary_spans=list(secondary_spans),
            witness=witness,
            counterexample=cex,
        )
        if diag.dedup_key not in self._diag_keys:
            self._diag_keys.add(diag.dedup_key)
            self._diags.append(diag)


__all__ = [
    "ConcurrentExecResult",
    "ConcurrentState",
    "ConcurrentSymbolicExplorer",
    "ThreadContext",
    "ThreadStatus",
    "TraceEvent",
    "VisibleAccess",
]
