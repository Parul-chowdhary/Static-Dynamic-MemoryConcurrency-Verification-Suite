"""Multi-Threaded SSA IR Virtual Machine with Pluggable Schedulers (RoundRobin, Random, PCT).

Directly executes MemConVerify Custom SSA IR (`IRModule`):
- Full SSA register frames, simultaneous PHI evaluation, recursion, indirect function calls
- Exact GEP struct/union field offsets and array/pointer arithmetic with pointer provenance
- Byte-addressable memory via `ShadowHeap` (malloc/calloc/realloc/free/alloca/memcpy/memmove/memset)
- Full POSIX/C11 concurrency runtime: pthread_create/join/detach/exit, mutex/spinlock/recursive mutex,
  rwlock (with upgrade deadlock & self-deadlock checks), semaphore, condvar, barrier, atomics, fences
- Verification intrinsics: __VERIFIER_nondet_*, __VERIFIER_assume, __VERIFIER_assert, atomic_begin/end
- Pluggable thread schedulers: RoundRobinScheduler, RandomYieldScheduler, and Burckhardt PCTScheduler
- Dynamic deadlock detector (wait-for cycle analysis when all remaining threads are blocked)
- Concrete `Counterexample` and chronological `WitnessStep` trace generation
"""

from __future__ import annotations

import math
import random
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

from ..core.config import DynamicConfig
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
from ..core.types import (
    ArrayType,
    AtomicType,
    BoolType,
    DataLayout,
    EnumType,
    FloatType,
    FunctionType,
    IntType,
    LockKind,
    LockType,
    PointerType,
    StructType,
    Type,
    TypeKind,
    UnionType,
)
from ..frontend.ir import (
    AtomicRMWOp,
    BasicBlock,
    IRConst,
    IRFunction,
    IRFunctionRef,
    IRGlobalRef,
    IRGlobalVar,
    IRInstruction,
    IRModule,
    IROpcode,
    IRRegister,
    IRUndef,
    IRValue,
    MemoryOrder,
)
from .heap_tracker import (
    BlockKind,
    CallFrameInfo,
    HeapLeakReport,
    HeapSummary,
    MemoryBlock,
    MemoryViolation,
    ShadowHeap,
)
from .trace_checker import TraceChecker, TraceViolation


class _UndefSentinelType:
    """Sentinel representing an uninitialized SSA IRUndef runtime value."""

    def __repr__(self) -> str:
        return "<UNDEF>"


_UNDEF_VAL = _UndefSentinelType()


class ThreadStatus(str, Enum):
    READY = "ready"
    RUNNING = "running"
    BLOCKED_MUTEX = "blocked_mutex"
    BLOCKED_RWLOCK_RD = "blocked_rwlock_rd"
    BLOCKED_RWLOCK_WR = "blocked_rwlock_wr"
    BLOCKED_CONDVAR = "blocked_condvar"
    BLOCKED_COND_REACQUIRE = "blocked_cond_reacquire"
    BLOCKED_SEM = "blocked_sem"
    BLOCKED_BARRIER = "blocked_barrier"
    BLOCKED_JOIN = "blocked_join"
    EXITED = "exited"

    @property
    def is_runnable(self) -> bool:
        return self in (ThreadStatus.READY, ThreadStatus.RUNNING)

    @property
    def is_blocked(self) -> bool:
        return self not in (ThreadStatus.READY, ThreadStatus.RUNNING, ThreadStatus.EXITED)


@dataclass
class CallFrame:
    """Activation frame for a single function invocation on a thread's call stack."""

    func: IRFunction
    cur_block: str
    prev_block: Optional[str] = None
    pc: int = 0
    regs: Dict[IRRegister, Any] = field(default_factory=dict)
    reg_prov: Dict[IRRegister, int] = field(default_factory=dict)
    allocas: List[int] = field(default_factory=list)
    call_site_span: Optional[SourceSpan] = None
    ret_target_reg: Optional[IRRegister] = None


@dataclass
class VMThread:
    """Simulated OS/POSIX thread inside IRVirtualMachine."""

    tid: int
    name: str
    status: ThreadStatus = ThreadStatus.READY
    call_stack: List[CallFrame] = field(default_factory=list)
    blocked_addr: int = 0
    blocked_target_tid: int = -1
    cond_wait_mu_addr: int = 0
    cond_wait_phase: int = 0  # 0=not waiting, 1=signaled/reacquiring mutex
    barrier_wait_gen: int = -1
    atomic_depth: int = 0
    detached: bool = False
    joined_by: Optional[int] = None
    return_value: int = 0
    return_prov: Optional[int] = None
    spawn_span: Optional[SourceSpan] = None
    spawn_func: str = "<init>"


class NondetInputProvider:
    """Supplies concrete deterministic or fuzz-mutated inputs for __VERIFIER_nondet_* intrinsics."""

    def __init__(self, tape: Sequence[int] = (), fallback_seed: int = 0) -> None:
        self._tape: List[int] = list(tape)
        self._cursor = 0
        self._rng = random.Random(fallback_seed)
        self.consumed_values: List[int] = []
        self.named_inputs: Dict[str, int] = {}

    def next_value(self, ir_type: Type, hint_name: str = "") -> int:
        idx = self._cursor
        if idx < len(self._tape):
            raw = int(self._tape[idx])
        else:
            raw = 0 if not self._tape else self._rng.randint(-32, 64)
        self._cursor += 1
        val = self._fit_type(raw, ir_type)
        self.consumed_values.append(val)
        label = hint_name or "nondet"
        self.named_inputs[f"nondet_{idx}_{label}"] = val
        return val

    @staticmethod
    def _fit_type(raw: int, ir_type: Type) -> int:
        if isinstance(ir_type, BoolType) or ir_type.kind == TypeKind.BOOL:
            return 1 if raw != 0 else 0
        if isinstance(ir_type, IntType):
            mask = (1 << ir_type.bit_width) - 1
            u = raw & mask
            if ir_type.signed and (u & (1 << (ir_type.bit_width - 1))):
                return u - (1 << ir_type.bit_width)
            return u
        return raw


# ----------------------------------------------------------------------
# Pluggable Thread Schedulers
# ----------------------------------------------------------------------


class ThreadScheduler(ABC):
    """Base interface for cooperative multi-threaded VM schedulers."""

    policy_name: str = "base"

    @abstractmethod
    def select_next(
        self,
        runnable: List[VMThread],
        current: Optional[VMThread],
        step: int,
        all_threads: Dict[int, VMThread],
    ) -> VMThread:
        """Choose the next runnable thread to execute one instruction."""

    def on_thread_spawn(self, thread: VMThread) -> None:
        pass

    def on_thread_exit(self, thread: VMThread) -> None:
        pass


class RoundRobinScheduler(ThreadScheduler):
    """Deterministic round-robin scheduler with configurable time-slice quantum."""

    policy_name = "round_robin"

    def __init__(self, quantum: int = 1) -> None:
        self.quantum = max(1, quantum)
        self._slice_used = 0
        self._rr_cursor = 0

    def select_next(
        self,
        runnable: List[VMThread],
        current: Optional[VMThread],
        step: int,
        all_threads: Dict[int, VMThread],
    ) -> VMThread:
        if current is not None and current in runnable:
            if current.atomic_depth > 0 or self._slice_used < self.quantum:
                self._slice_used += 1
                return current

        self._slice_used = 1
        ordered = sorted(runnable, key=lambda t: t.tid)
        if current is not None and current in ordered:
            pos = ordered.index(current)
            chosen = ordered[(pos + 1) % len(ordered)]
            self._rr_cursor = chosen.tid
            return chosen
        # Pick next tid >= cursor
        for th in ordered:
            if th.tid > self._rr_cursor:
                self._rr_cursor = th.tid
                return th
        self._rr_cursor = ordered[0].tid
        return ordered[0]


class RandomYieldScheduler(ThreadScheduler):
    """Randomized scheduler inducing fine-grained thread yields on seeded PRNG."""

    policy_name = "random"

    def __init__(self, seed: int = 0, switch_prob: float = 0.35) -> None:
        self.seed = seed
        self.switch_prob = max(0.0, min(1.0, switch_prob))
        self._rng = random.Random(seed)

    def select_next(
        self,
        runnable: List[VMThread],
        current: Optional[VMThread],
        step: int,
        all_threads: Dict[int, VMThread],
    ) -> VMThread:
        if current is not None and current in runnable:
            if current.atomic_depth > 0 or len(runnable) == 1:
                return current
            if self._rng.random() >= self.switch_prob:
                return current
            others = [t for t in runnable if t is not current]
            return self._rng.choice(others)
        return self._rng.choice(runnable)


class PCTScheduler(ThreadScheduler):
    """Probabilistic Concurrency Testing (Burckhardt et al., ASPLOS 2010).

    Assigns random initial priorities to threads and selects `d - 1` randomized
    priority change points across the concurrent execution window to achieve
    provable probabilistic coverage of depth-d concurrency bugs.
    """

    policy_name = "pct"

    def __init__(
        self,
        seed: int = 0,
        max_threads: int = 32,
        depth_bound: int = 3,
        estimated_steps: int = 200,
    ) -> None:
        self.seed = seed
        self.max_threads = max(2, max_threads)
        self.depth_bound = max(1, depth_bound)
        self.estimated_steps = max(self.depth_bound + 1, estimated_steps)
        self._rng = random.Random(seed)

        # Priorities [depth_bound .. depth_bound + max_threads - 1] shuffled randomly
        pool = list(range(self.depth_bound, self.depth_bound + self.max_threads))
        self._rng.shuffle(pool)
        self._priority_pool: Deque[int] = deque(pool)
        self._priorities: Dict[int, int] = {}

        # d - 1 distinct sorted priority change points in [1, estimated_steps]
        num_cp = min(self.depth_bound - 1, self.estimated_steps)
        self._change_points: List[int] = sorted(
            self._rng.sample(range(1, self.estimated_steps + 1), num_cp)
        ) if num_cp > 0 else []
        self._cp_index = 0
        self._concurrent_step_count = 0

    def _ensure_priority(self, tid: int) -> int:
        prio = self._priorities.get(tid)
        if prio is None:
            if self._priority_pool:
                prio = self._priority_pool.popleft()
            else:
                prio = self.depth_bound + self.max_threads + tid
            self._priorities[tid] = prio
        return prio

    def on_thread_spawn(self, thread: VMThread) -> None:
        self._ensure_priority(thread.tid)

    def select_next(
        self,
        runnable: List[VMThread],
        current: Optional[VMThread],
        step: int,
        all_threads: Dict[int, VMThread],
    ) -> VMThread:
        if current is not None and current in runnable and current.atomic_depth > 0:
            return current

        for th in runnable:
            self._ensure_priority(th.tid)

        # Count concurrent steps when more than 1 non-exited thread exists
        active_threads = sum(1 for t in all_threads.values() if t.status != ThreadStatus.EXITED)
        if active_threads > 1:
            self._concurrent_step_count += 1
            if (
                self._cp_index < len(self._change_points)
                and self._concurrent_step_count >= self._change_points[self._cp_index]
            ):
                # Lower highest-priority runnable thread (or current thread) below all prior priorities
                target = (
                    current
                    if (current is not None and current in runnable)
                    else max(runnable, key=lambda t: self._priorities[t.tid])
                )
                self._cp_index += 1
                self._priorities[target.tid] = self.depth_bound - self._cp_index

        return max(runnable, key=lambda t: (self._priorities[t.tid], -t.tid))


# ----------------------------------------------------------------------
# VM Run Result & Core Interpreter
# ----------------------------------------------------------------------


@dataclass
class VMRunResult:
    """Complete outcome of a single dynamic IR VM execution."""

    diagnostics: List[Diagnostic] = field(default_factory=list)
    witness: List[WitnessStep] = field(default_factory=list)
    counterexample: Counterexample = field(default_factory=Counterexample)
    exit_code: int = 0
    steps_executed: int = 0
    concurrent_steps: int = 0
    covered_blocks: Set[Tuple[str, str]] = field(default_factory=set)
    covered_edges: Set[Tuple[str, str, str]] = field(default_factory=set)
    edge_hit_counts: Dict[Tuple[str, str, str], int] = field(default_factory=dict)
    inputs_consumed: List[int] = field(default_factory=list)
    thread_schedule: List[Tuple[str, int]] = field(default_factory=list)
    heap_summary: HeapSummary = field(default_factory=HeapSummary)
    aborted_by_assume: bool = False
    timed_out_steps: bool = False
    deadlocked: bool = False


class IRVirtualMachine:
    """Multi-threaded SSA IR Virtual Machine integrating ShadowHeap and TraceChecker."""

    _MAX_WITNESS_STEPS = 3000

    def __init__(
        self,
        config: Optional[DynamicConfig] = None,
        layout: Optional[DataLayout] = None,
        check_signed_overflow: bool = False,
    ) -> None:
        self.config = config or DynamicConfig()
        self.layout = layout or DataLayout()
        self.check_signed_overflow = check_signed_overflow

        # Per-run mutable state (initialized in run())
        self.module: Optional[IRModule] = None
        self.shadow_heap: ShadowHeap = ShadowHeap()
        self.trace_checker: TraceChecker = TraceChecker()
        self.nondet: NondetInputProvider = NondetInputProvider()
        self.scheduler: ThreadScheduler = RoundRobinScheduler()

        self._threads: Dict[int, VMThread] = {}
        self._next_tid = 1
        self._func_addrs: Dict[str, int] = {}
        self._addr_to_func: Dict[int, str] = {}
        self._global_addrs: Dict[str, int] = {}
        self._global_names_by_addr: Dict[int, str] = {}

        self._step_count = 0
        self._concurrent_steps = 0
        self._schedule_rle: List[Tuple[str, int]] = []
        self._witness: Deque[WitnessStep] = deque(maxlen=self._MAX_WITNESS_STEPS)
        self._diagnostics: List[Diagnostic] = []
        self._covered_blocks: Set[Tuple[str, str]] = set()
        self._covered_edges: Set[Tuple[str, str, str]] = set()
        self._edge_hits: Dict[Tuple[str, str, str], int] = {}

        self._halted = False
        self._exit_code = 0
        self._aborted_by_assume = False
        self._deadlocked = False
        self._timed_out_steps = False
        self._reported_undef_sites: Set[Tuple[str, int]] = set()

    def run(
        self,
        module: IRModule,
        entry: str = "main",
        scheduler: Optional[ThreadScheduler] = None,
        inputs: Sequence[int] = (),
        fallback_seed: int = 0,
    ) -> VMRunResult:
        """Execute `module` starting at `entry` and return full diagnostics & coverage."""
        self.module = module
        self.shadow_heap = ShadowHeap(
            redzone_bytes=self.config.redzone_bytes,
            quarantine_size=self.config.quarantine_size,
            pointer_size=self.layout.pointer_size,
        )
        self.trace_checker = TraceChecker(
            enable_fasttrack=self.config.enable_fasttrack,
            enable_goodlock=self.config.enable_goodlock,
        )
        self.shadow_heap.active_lock_checker = self.trace_checker.check_locks_in_range
        self.nondet = NondetInputProvider(tape=inputs, fallback_seed=fallback_seed)
        self.scheduler = scheduler or self._build_default_scheduler()

        self._threads.clear()
        self._next_tid = 1
        self._func_addrs.clear()
        self._addr_to_func.clear()
        self._global_addrs.clear()
        self._global_names_by_addr.clear()
        self._step_count = 0
        self._concurrent_steps = 0
        self._schedule_rle.clear()
        self._witness.clear()
        self._diagnostics.clear()
        self._covered_blocks.clear()
        self._covered_edges.clear()
        self._edge_hits.clear()
        self._halted = False
        self._exit_code = 0
        self._aborted_by_assume = False
        self._deadlocked = False
        self._timed_out_steps = False
        self._reported_undef_sites.clear()

        self._init_module_symbols(module)

        entry_fn = module.get_function(entry)
        if entry_fn is None or entry_fn.is_declaration:
            raise ValueError(f"Entry function '{entry}' not defined in IRModule '{module.name}'")

        # Spawn main thread (tid=0)
        entry_frame = self._create_frame(entry_fn, [0] * len(entry_fn.parameters))
        main_thread = VMThread(tid=0, name="main", status=ThreadStatus.READY, call_stack=[entry_frame])
        self._threads[0] = main_thread
        self.scheduler.on_thread_spawn(main_thread)
        self._covered_blocks.add((entry_fn.name, entry_fn.entry_block))
        self._apply_entry_phis(entry_frame, entry_fn.entry_block)

        # Cooperative multi-threaded step loop
        current: Optional[VMThread] = None
        while not self._halted and self._step_count < self.config.max_steps:
            runnable = [t for t in self._threads.values() if t.status.is_runnable]
            if not runnable:
                non_exited = [t for t in self._threads.values() if t.status != ThreadStatus.EXITED]
                if non_exited:
                    self._handle_runtime_deadlock(non_exited)
                break

            active_count = sum(1 for t in self._threads.values() if t.status != ThreadStatus.EXITED)
            if active_count > 1:
                self._concurrent_steps += 1

            chosen = self.scheduler.select_next(runnable, current, self._step_count, self._threads)
            chosen.status = ThreadStatus.RUNNING
            current = chosen

            if self._schedule_rle and self._schedule_rle[-1][0] == chosen.name:
                prev_n, cnt = self._schedule_rle[-1]
                self._schedule_rle[-1] = (prev_n, cnt + 1)
            else:
                self._schedule_rle.append((chosen.name, 1))

            self._step_count += 1
            self._execute_thread_step(chosen)

            if chosen.status == ThreadStatus.RUNNING:
                chosen.status = ThreadStatus.READY

        if not self._halted and not self._deadlocked and self._step_count >= self.config.max_steps:
            # Check if runnable threads still remain -> step limit hit
            if any(t.status != ThreadStatus.EXITED for t in self._threads.values()):
                self._timed_out_steps = True

        # End-of-execution checks (unless path was pruned by __VERIFIER_assume(0))
        if not self._aborted_by_assume:
            self._finalize_checks()

        heap_report = self._finalize_heap_report()
        return VMRunResult(
            diagnostics=list(self._diagnostics),
            witness=list(self._witness),
            counterexample=self._build_counterexample(),
            exit_code=self._exit_code,
            steps_executed=self._step_count,
            concurrent_steps=self._concurrent_steps,
            covered_blocks=set(self._covered_blocks),
            covered_edges=set(self._covered_edges),
            edge_hit_counts=dict(self._edge_hits),
            inputs_consumed=list(self.nondet.consumed_values),
            thread_schedule=list(self._schedule_rle),
            heap_summary=heap_report.summary,
            aborted_by_assume=self._aborted_by_assume,
            timed_out_steps=self._timed_out_steps,
            deadlocked=self._deadlocked,
        )

    def _build_default_scheduler(self) -> ThreadScheduler:
        policy = self.config.scheduler_policy
        if policy == "random":
            return RandomYieldScheduler(seed=self.config.fuzz_seed)
        if policy == "pct":
            return PCTScheduler(
                seed=self.config.fuzz_seed,
                max_threads=self.config.max_threads,
                depth_bound=self.config.pct_depth_bound,
            )
        return RoundRobinScheduler()

    # ------------------------------------------------------------------
    # Module Global & Symbol Initialization
    # ------------------------------------------------------------------

    def _init_module_symbols(self, module: IRModule) -> None:
        for fn_name in module.function_order:
            blk = self.shadow_heap.alloc_function_handle(fn_name)
            self._func_addrs[fn_name] = blk.base_addr
            self._addr_to_func[blk.base_addr] = fn_name

        for gname, gvar in module.globals.items():
            self._alloc_and_init_global(gvar)

    def _alloc_and_init_global(self, gvar: IRGlobalVar) -> None:
        init = gvar.initializer
        if isinstance(init, IRConst) and isinstance(init.value, str):
            raw = init.value.encode("utf-8") + b"\x00"
            declared_sz = gvar.value_type.size_bytes(self.layout)
            sz = max(len(raw), declared_sz)
            blk = self.shadow_heap.alloc_global(
                name=gvar.name,
                size=sz,
                span=gvar.span,
                is_const=gvar.is_const,
                is_string=True,
            )
            self.shadow_heap.write_bytes(blk.base_addr, raw, mark_initialized=True)
            self._global_addrs[gvar.name] = blk.base_addr
            self._global_names_by_addr[blk.base_addr] = gvar.name
            self.trace_checker.on_memory_init(blk.base_addr, sz, tid=0, record_write=True)
            return

        sz = gvar.value_type.size_bytes(self.layout)
        if sz <= 0 and isinstance(gvar.value_type, ArrayType) and isinstance(init, list):
            elem_sz = max(1, gvar.value_type.element.size_bytes(self.layout))
            sz = len(init) * elem_sz
        sz = max(1, sz)

        blk = self.shadow_heap.alloc_global(
            name=gvar.name,
            size=sz,
            span=gvar.span,
            is_const=gvar.is_const,
            is_string=False,
        )
        self._global_addrs[gvar.name] = blk.base_addr
        self._global_names_by_addr[blk.base_addr] = gvar.name
        if init is not None:
            self._write_global_init(blk.base_addr, gvar.value_type, init)
        self.trace_checker.on_memory_init(blk.base_addr, sz, tid=0, record_write=True)

    def _write_global_init(self, addr: int, val_type: Type, init: Any) -> None:
        if isinstance(init, IRConst):
            if init.is_null or isinstance(val_type, PointerType):
                val = 0 if init.is_null else int(init.value or 0)
                self.shadow_heap.write_int(
                    addr, val, self.layout.pointer_size, signed=False, is_pointer_write=(val != 0)
                )
            elif isinstance(val_type, FloatType):
                self.shadow_heap.write_float(addr, float(init.value), val_type.size_bytes(self.layout))
            elif isinstance(val_type, BoolType):
                self.shadow_heap.write_int(addr, 1 if init.value else 0, 1, signed=False)
            else:
                sz = max(1, val_type.size_bytes(self.layout))
                signed = val_type.is_signed() if isinstance(val_type, IntType) else True
                val_int = int(init.value) if isinstance(init.value, (int, bool)) else 0
                self.shadow_heap.write_int(addr, val_int, sz, signed=signed)
            return

        if isinstance(init, list):
            if isinstance(val_type, ArrayType):
                elem_sz = max(1, val_type.element.size_bytes(self.layout))
                for idx, el in enumerate(init):
                    if el is not None:
                        self._write_global_init(addr + idx * elem_sz, val_type.element, el)
            elif isinstance(val_type, StructType):
                val_type.size_bytes(self.layout)
                for idx, el in enumerate(init):
                    if el is not None and idx < len(val_type.fields):
                        fld = val_type.fields[idx]
                        self._write_global_init(addr + fld.offset_bytes, fld.field_type, el)

    # ------------------------------------------------------------------
    # Frame / Value / Witness Helpers
    # ------------------------------------------------------------------

    def _create_frame(
        self,
        func: IRFunction,
        args: Sequence[Any],
        arg_provs: Sequence[Optional[int]] = (),
        call_site_span: Optional[SourceSpan] = None,
        ret_target_reg: Optional[IRRegister] = None,
    ) -> CallFrame:
        frame = CallFrame(
            func=func,
            cur_block=func.entry_block,
            prev_block=None,
            pc=0,
            call_site_span=call_site_span,
            ret_target_reg=ret_target_reg,
        )
        for idx, param in enumerate(func.parameters):
            val = args[idx] if idx < len(args) else 0
            frame.regs[param.register] = val
            if idx < len(arg_provs) and arg_provs[idx] is not None:
                frame.reg_prov[param.register] = arg_provs[idx]  # type: ignore[assignment]
        return frame

    def _call_stack_snapshot(self, thread: VMThread, cur_span: Optional[SourceSpan]) -> Tuple[CallFrameInfo, ...]:
        frames: List[CallFrameInfo] = []
        for idx, fr in enumerate(thread.call_stack):
            sp = cur_span if idx == len(thread.call_stack) - 1 else fr.call_site_span
            frames.append(CallFrameInfo(func_name=fr.func.name, span=sp))
        return tuple(frames)

    def _build_counterexample(self, lock_cycle: Optional[List[str]] = None) -> Counterexample:
        return Counterexample(
            inputs=dict(self.nondet.named_inputs),
            thread_schedule=list(self._schedule_rle),
            lock_cycle=list(lock_cycle or ()),
        )

    def _record_witness(
        self,
        thread: VMThread,
        frame: CallFrame,
        description: str,
        span: Optional[SourceSpan] = None,
        state_summary: Optional[Dict[str, str]] = None,
    ) -> None:
        self._witness.append(
            WitnessStep(
                step_index=self._step_count,
                thread_id=thread.name,
                function_name=frame.func.name,
                description=description,
                span=span,
                block_name=frame.cur_block,
                lockset=self.trace_checker.held_lock_names(thread.tid),
                state_summary=dict(state_summary or ()),
            )
        )

    def _emit_memory_violations(
        self,
        vios: Sequence[MemoryViolation],
        thread: VMThread,
        frame: CallFrame,
        ins: IRInstruction,
    ) -> bool:
        """Record diagnostics for memory violations. Returns True if a fatal violation occurred."""
        fatal = False
        for v in vios:
            self._record_witness(thread, frame, f"ERROR: {v.message}", ins.span)
            self._diagnostics.append(
                v.to_diagnostic(witness=list(self._witness), counterexample=self._build_counterexample())
            )
            if v.category != BugCategory.UNINITIALIZED_READ:
                fatal = True
        return fatal

    def _emit_trace_violation(
        self,
        vio: Optional[TraceViolation],
        thread: VMThread,
        frame: CallFrame,
        ins: IRInstruction,
    ) -> None:
        if vio is None:
            return
        self._record_witness(thread, frame, f"CONCURRENCY ERROR: {vio.message}", ins.span)
        self._diagnostics.append(
            vio.to_diagnostic(witness=list(self._witness), counterexample=self._build_counterexample(vio.lock_cycle))
        )

    def _eval_value(
        self,
        frame: CallFrame,
        val: IRValue,
        thread: VMThread,
        ins: IRInstruction,
        allow_undef: bool = False,
    ) -> Tuple[Any, Optional[int]]:
        if isinstance(val, IRConst):
            if val.is_null:
                return 0, None
            return val.value, None
        if isinstance(val, IRGlobalRef):
            addr = self._global_addrs.get(val.name, 0)
            if addr == 0:
                addr = self._func_addrs.get(val.name, 0)
            blk = self.shadow_heap.lookup_block(addr)
            return addr, (blk.block_id if blk is not None else None)
        if isinstance(val, IRFunctionRef):
            addr = self._func_addrs.get(val.name, 0)
            blk = self.shadow_heap.lookup_block(addr)
            return addr, (blk.block_id if blk is not None else None)
        if isinstance(val, IRUndef):
            if not allow_undef:
                self._report_undef_read(thread, frame, ins)
                return 0, None
            return _UNDEF_VAL, None
        if isinstance(val, IRRegister):
            rv = frame.regs.get(val, _UNDEF_VAL)
            if rv is _UNDEF_VAL:
                if not allow_undef:
                    self._report_undef_read(thread, frame, ins)
                    return 0, None
                return _UNDEF_VAL, None
            return rv, frame.reg_prov.get(val)
        return 0, None

    def _report_undef_read(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        key = (frame.func.name, ins.instr_id)
        if key in self._reported_undef_sites:
            return
        self._reported_undef_sites.add(key)
        msg = f"Read of uninitialized SSA value in '{frame.func.name}'"
        self._record_witness(thread, frame, f"ERROR: {msg}", ins.span)
        self._diagnostics.append(
            Diagnostic(
                category=BugCategory.UNINITIALIZED_READ,
                severity=BugSeverity.HIGH,
                confidence=Confidence.CONFIRMED,
                engine=EngineSource.DYNAMIC_VM,
                message=msg,
                function_name=frame.func.name,
                span=ins.span,
                witness=list(self._witness),
                counterexample=self._build_counterexample(),
                remediation="Initialize local variables along all paths before reading them.",
            )
        )

    def _set_reg(
        self,
        frame: CallFrame,
        reg: Optional[IRRegister],
        value: Any,
        prov: Optional[int] = None,
    ) -> None:
        if reg is None:
            return
        frame.regs[reg] = value
        if prov is not None:
            frame.reg_prov[reg] = prov
        else:
            frame.reg_prov.pop(reg, None)

    def _apply_entry_phis(self, frame: CallFrame, block_label: str) -> None:
        """Evaluate all PHI instructions at block entry simultaneously using prev_block."""
        blk = frame.func.blocks[block_label]
        phis = blk.phis
        if not phis:
            frame.pc = 0
            return
        updates: List[Tuple[IRRegister, Any, Optional[int]]] = []
        for phi in phis:
            chosen_val: Optional[IRValue] = None
            for inc_blk, inc_v in phi.phi_incoming:
                if inc_blk == frame.prev_block:
                    chosen_val = inc_v
                    break
            if chosen_val is None and phi.phi_incoming:
                chosen_val = phi.phi_incoming[0][1]
            if chosen_val is not None and phi.result is not None:
                # Snapshot using current regs before committing any PHI in this block
                if isinstance(chosen_val, IRUndef):
                    updates.append((phi.result, _UNDEF_VAL, None))
                elif isinstance(chosen_val, IRRegister):
                    v = frame.regs.get(chosen_val, _UNDEF_VAL)
                    p = frame.reg_prov.get(chosen_val)
                    updates.append((phi.result, v, p))
                elif isinstance(chosen_val, IRConst):
                    updates.append((phi.result, 0 if chosen_val.is_null else chosen_val.value, None))
                elif isinstance(chosen_val, IRGlobalRef):
                    addr = self._global_addrs.get(chosen_val.name, self._func_addrs.get(chosen_val.name, 0))
                    b = self.shadow_heap.lookup_block(addr)
                    updates.append((phi.result, addr, b.block_id if b else None))
                elif isinstance(chosen_val, IRFunctionRef):
                    addr = self._func_addrs.get(chosen_val.name, 0)
                    b = self.shadow_heap.lookup_block(addr)
                    updates.append((phi.result, addr, b.block_id if b else None))
        for reg, val, prov in updates:
            self._set_reg(frame, reg, val, prov)
        frame.pc = len(phis)

    def _jump_to_block(self, frame: CallFrame, target_label: str) -> None:
        src = frame.cur_block
        edge = (frame.func.name, src, target_label)
        self._covered_blocks.add((frame.func.name, target_label))
        self._covered_edges.add(edge)
        self._edge_hits[edge] = self._edge_hits.get(edge, 0) + 1
        frame.prev_block = src
        frame.cur_block = target_label
        self._apply_entry_phis(frame, target_label)

    # ------------------------------------------------------------------
    # Single-Instruction Dispatch
    # ------------------------------------------------------------------

    def _execute_thread_step(self, thread: VMThread) -> None:
        if not thread.call_stack:
            self._finish_thread(thread, 0, None, None)
            return

        frame = thread.call_stack[-1]
        blk: Optional[BasicBlock] = frame.func.blocks.get(frame.cur_block)
        if blk is None or frame.pc >= len(blk.instructions):
            # Implicit void return fallback
            self._perform_return(thread, frame, 0, None, None)
            return

        ins = blk.instructions[frame.pc]
        op = ins.opcode

        # Fast dispatch for pure arithmetic, logic, comparisons, and SSA conversions
        if op in self._ARITH_LOGIC_OPS:
            self._exec_arith_logic(thread, frame, ins)
            frame.pc += 1
            return
        if op in self._CMP_OPS:
            self._exec_cmp(thread, frame, ins)
            frame.pc += 1
            return

        if op == IROpcode.CAST:
            self._exec_cast(thread, frame, ins)
            frame.pc += 1
            return
        if op == IROpcode.COPY:
            val, prov = self._eval_value(frame, ins.operands[0], thread, ins, allow_undef=True)
            self._set_reg(frame, ins.result, val, prov)
            frame.pc += 1
            return
        if op == IROpcode.SELECT:
            cond, _ = self._eval_value(frame, ins.operands[0], thread, ins)
            chosen_idx = 1 if bool(cond) else 2
            val, prov = self._eval_value(frame, ins.operands[chosen_idx], thread, ins)
            self._set_reg(frame, ins.result, val, prov)
            frame.pc += 1
            return
        if op == IROpcode.PHI:
            # Handled on block entry; advance safely if encountered directly
            frame.pc += 1
            return

        # Memory & Pointers
        if op == IROpcode.ALLOCA:
            self._exec_alloca(thread, frame, ins)
            frame.pc += 1
            return
        if op == IROpcode.LOAD:
            self._exec_load(thread, frame, ins)
            frame.pc += 1
            return
        if op == IROpcode.STORE:
            self._exec_store(thread, frame, ins)
            frame.pc += 1
            return
        if op == IROpcode.GEP:
            addr, prov = self._eval_gep(thread, frame, ins)
            self._set_reg(frame, ins.result, addr, prov)
            frame.pc += 1
            return
        if op == IROpcode.PTR_DIFF:
            self._exec_ptr_diff(thread, frame, ins)
            frame.pc += 1
            return
        if op == IROpcode.MALLOC:
            self._exec_malloc(thread, frame, ins)
            frame.pc += 1
            return
        if op == IROpcode.CALLOC:
            self._exec_calloc(thread, frame, ins)
            frame.pc += 1
            return
        if op == IROpcode.REALLOC:
            self._exec_realloc(thread, frame, ins)
            frame.pc += 1
            return
        if op == IROpcode.FREE:
            self._exec_free(thread, frame, ins)
            frame.pc += 1
            return
        if op in (IROpcode.MEMCPY, IROpcode.MEMMOVE):
            self._exec_memcpy(thread, frame, ins, allow_overlap=(op == IROpcode.MEMMOVE))
            frame.pc += 1
            return
        if op == IROpcode.MEMSET:
            self._exec_memset(thread, frame, ins)
            frame.pc += 1
            return

        # Control Flow & Calls
        if op == IROpcode.BR:
            if ins.targets:
                self._jump_to_block(frame, ins.targets[0])
            else:
                frame.pc += 1
            return
        if op == IROpcode.COND_BR:
            cond, _ = self._eval_value(frame, ins.operands[0], thread, ins)
            tgt = ins.targets[0] if bool(cond) else ins.targets[1]
            self._jump_to_block(frame, tgt)
            return
        if op == IROpcode.SWITCH:
            cond, _ = self._eval_value(frame, ins.operands[0], thread, ins)
            c_int = int(cond)
            tgt = ins.targets[0]
            for case_v, case_lbl in ins.switch_cases:
                if case_v == c_int:
                    tgt = case_lbl
                    break
            self._jump_to_block(frame, tgt)
            return
        if op in (IROpcode.CALL, IROpcode.INDIRECT_CALL):
            self._exec_call(thread, frame, ins)
            return
        if op == IROpcode.RET:
            ret_val: Any = 0
            ret_prov: Optional[int] = None
            if ins.operands:
                ret_val, ret_prov = self._eval_value(frame, ins.operands[0], thread, ins)
            self._perform_return(thread, frame, ret_val, ret_prov, ins.span)
            return
        if op == IROpcode.UNREACHABLE:
            self._report_assertion_failure(
                thread, frame, ins, "Reached UNREACHABLE instruction during execution"
            )
            self._halted = True
            return

        # Concurrency & Synchronization
        if op == IROpcode.THREAD_SPAWN:
            self._exec_thread_spawn(thread, frame, ins)
            frame.pc += 1
            return
        if op == IROpcode.THREAD_JOIN:
            self._exec_thread_join(thread, frame, ins)
            return
        if op == IROpcode.THREAD_DETACH:
            self._exec_thread_detach(thread, frame, ins)
            frame.pc += 1
            return
        if op == IROpcode.THREAD_EXIT:
            ret_val = 0
            ret_prov = None
            if ins.operands:
                ret_val, ret_prov = self._eval_value(frame, ins.operands[0], thread, ins)
            self._unwind_all_frames(thread, ins.span)
            self._finish_thread(thread, ret_val, ret_prov, ins.span)
            return
        if op == IROpcode.MUTEX_INIT:
            self._exec_mutex_init(thread, frame, ins)
            frame.pc += 1
            return
        if op == IROpcode.MUTEX_DESTROY:
            self._exec_mutex_destroy(thread, frame, ins)
            frame.pc += 1
            return
        if op == IROpcode.MUTEX_LOCK:
            self._exec_mutex_lock(thread, frame, ins, is_trylock=False)
            return
        if op == IROpcode.MUTEX_TRYLOCK:
            self._exec_mutex_lock(thread, frame, ins, is_trylock=True)
            return
        if op == IROpcode.MUTEX_UNLOCK:
            self._exec_mutex_unlock(thread, frame, ins)
            frame.pc += 1
            return
        if op in (IROpcode.RWLOCK_RDLOCK, IROpcode.RWLOCK_WRLOCK, IROpcode.RWLOCK_TRYRDLOCK, IROpcode.RWLOCK_TRYWRLOCK):
            self._exec_rwlock_lock(thread, frame, ins)
            return
        if op == IROpcode.RWLOCK_UNLOCK:
            self._exec_rwlock_unlock(thread, frame, ins)
            frame.pc += 1
            return
        if op == IROpcode.SEM_INIT:
            self._exec_sem_init(thread, frame, ins)
            frame.pc += 1
            return
        if op == IROpcode.SEM_WAIT:
            self._exec_sem_wait(thread, frame, ins)
            return
        if op == IROpcode.SEM_POST:
            self._exec_sem_post(thread, frame, ins)
            frame.pc += 1
            return
        if op == IROpcode.SEM_DESTROY:
            self._exec_sem_destroy(thread, frame, ins)
            frame.pc += 1
            return
        if op == IROpcode.COND_WAIT:
            self._exec_cond_wait(thread, frame, ins)
            return
        if op in (IROpcode.COND_SIGNAL, IROpcode.COND_BROADCAST):
            self._exec_cond_signal(thread, frame, ins, broadcast=(op == IROpcode.COND_BROADCAST))
            frame.pc += 1
            return
        if op == IROpcode.BARRIER_INIT:
            self._exec_barrier_init(thread, frame, ins)
            frame.pc += 1
            return
        if op == IROpcode.BARRIER_WAIT:
            self._exec_barrier_wait(thread, frame, ins)
            return
        if op in (
            IROpcode.ATOMIC_LOAD,
            IROpcode.ATOMIC_STORE,
            IROpcode.ATOMIC_RMW,
            IROpcode.ATOMIC_CAS,
            IROpcode.FENCE,
        ):
            self._exec_atomic(thread, frame, ins)
            frame.pc += 1
            return
        if op == IROpcode.ATOMIC_BEGIN:
            thread.atomic_depth += 1
            frame.pc += 1
            return
        if op == IROpcode.ATOMIC_END:
            thread.atomic_depth = max(0, thread.atomic_depth - 1)
            frame.pc += 1
            return

        # Verification Intrinsics
        if op == IROpcode.NONDET:
            res_t = ins.result.ir_type if ins.result is not None else self._default_i32()
            val = self.nondet.next_value(res_t, hint_name=ins.callee_name or "nondet")
            self._set_reg(frame, ins.result, val)
            self._record_witness(thread, frame, f"{ins.callee_name or 'nondet'}() -> {val}", ins.span)
            frame.pc += 1
            return
        if op == IROpcode.ASSUME:
            cond, _ = self._eval_value(frame, ins.operands[0], thread, ins)
            if not bool(cond):
                self._record_witness(thread, frame, "__VERIFIER_assume(false) -> path pruned", ins.span)
                self._aborted_by_assume = True
                self._halted = True
                return
            frame.pc += 1
            return
        if op == IROpcode.ASSERT:
            cond, _ = self._eval_value(frame, ins.operands[0], thread, ins)
            if not bool(cond):
                self._report_assertion_failure(
                    thread, frame, ins, f"Assertion failed in '{frame.func.name}'"
                )
            frame.pc += 1
            return

        frame.pc += 1

    # ------------------------------------------------------------------
    # Arithmetic, Logic, Comparisons, and Casts
    # ------------------------------------------------------------------

    _ARITH_LOGIC_OPS = frozenset(
        {
            IROpcode.ADD,
            IROpcode.SUB,
            IROpcode.MUL,
            IROpcode.SDIV,
            IROpcode.UDIV,
            IROpcode.SREM,
            IROpcode.UREM,
            IROpcode.AND,
            IROpcode.OR,
            IROpcode.XOR,
            IROpcode.SHL,
            IROpcode.LSHR,
            IROpcode.ASHR,
            IROpcode.NEG,
            IROpcode.NOT,
            IROpcode.LNOT,
        }
    )

    _CMP_OPS = frozenset(
        {
            IROpcode.CMP_EQ,
            IROpcode.CMP_NE,
            IROpcode.CMP_SLT,
            IROpcode.CMP_SLE,
            IROpcode.CMP_SGT,
            IROpcode.CMP_SGE,
            IROpcode.CMP_ULT,
            IROpcode.CMP_ULE,
            IROpcode.CMP_UGT,
            IROpcode.CMP_UGE,
        }
    )

    def _default_i32(self) -> IntType:
        return self.module.type_registry.i32_t if self.module else IntType(32, True, "int")

    @staticmethod
    def _truncate_type(val: Any, target_type: Optional[Type]) -> Any:
        if isinstance(target_type, BoolType) or (target_type is not None and target_type.kind == TypeKind.BOOL):
            return bool(val)
        if isinstance(target_type, FloatType):
            return float(val)
        if isinstance(target_type, PointerType):
            return int(val) & 0xFFFFFFFFFFFFFFFF
        if isinstance(target_type, IntType):
            ival = int(val)
            mask = (1 << target_type.bit_width) - 1
            u = ival & mask
            if target_type.signed and (u & (1 << (target_type.bit_width - 1))):
                return u - (1 << target_type.bit_width)
            return u
        if isinstance(target_type, EnumType):
            u = int(val) & 0xFFFFFFFF
            return u - 0x100000000 if (u & 0x80000000) else u
        return int(val) if isinstance(val, bool) else val

    def _exec_arith_logic(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        op = ins.opcode
        res_t = ins.result.ir_type if ins.result is not None else self._default_i32()

        if op in (IROpcode.NEG, IROpcode.NOT, IROpcode.LNOT):
            a, a_prov = self._eval_value(frame, ins.operands[0], thread, ins)
            if op == IROpcode.LNOT:
                self._set_reg(frame, ins.result, not bool(a))
                return
            if isinstance(a, float) or isinstance(res_t, FloatType):
                self._set_reg(frame, ins.result, -float(a) if op == IROpcode.NEG else 0.0)
                return
            ia = int(a)
            if op == IROpcode.NEG:
                raw = -ia
                self._maybe_check_signed_overflow(thread, frame, ins, raw, res_t)
                self._set_reg(frame, ins.result, self._truncate_type(raw, res_t))
            else:
                self._set_reg(frame, ins.result, self._truncate_type(~ia, res_t))
            return

        a, a_prov = self._eval_value(frame, ins.operands[0], thread, ins)
        b, b_prov = self._eval_value(frame, ins.operands[1], thread, ins)

        if isinstance(res_t, FloatType) or isinstance(a, float) or isinstance(b, float):
            fa, fb = float(a), float(b)
            if op == IROpcode.ADD:
                res = fa + fb
            elif op == IROpcode.SUB:
                res = fa - fb
            elif op == IROpcode.MUL:
                res = fa * fb
            elif op in (IROpcode.SDIV, IROpcode.UDIV):
                if fb == 0.0:
                    self._report_div_zero(thread, frame, ins)
                    res = 0.0
                else:
                    res = fa / fb
            else:
                res = 0.0
            self._set_reg(frame, ins.result, res)
            return

        ia, ib = int(a), int(b)
        prov = a_prov if a_prov is not None else b_prov
        raw_res: int
        if op == IROpcode.ADD:
            raw_res = ia + ib
            self._maybe_check_signed_overflow(thread, frame, ins, raw_res, res_t)
        elif op == IROpcode.SUB:
            raw_res = ia - ib
            self._maybe_check_signed_overflow(thread, frame, ins, raw_res, res_t)
        elif op == IROpcode.MUL:
            raw_res = ia * ib
            self._maybe_check_signed_overflow(thread, frame, ins, raw_res, res_t)
        elif op in (IROpcode.SDIV, IROpcode.UDIV):
            if ib == 0:
                self._report_div_zero(thread, frame, ins)
                raw_res = 0
            elif op == IROpcode.SDIV:
                # C integer division truncates toward zero
                sign = -1 if ((ia < 0) ^ (ib < 0)) else 1
                raw_res = sign * (abs(ia) // abs(ib))
            else:
                width = res_t.bit_width if isinstance(res_t, IntType) else 64
                mask = (1 << width) - 1
                raw_res = (ia & mask) // (ib & mask)
        elif op in (IROpcode.SREM, IROpcode.UREM):
            if ib == 0:
                self._report_div_zero(thread, frame, ins)
                raw_res = 0
            elif op == IROpcode.SREM:
                sign = -1 if ((ia < 0) ^ (ib < 0)) else 1
                q = sign * (abs(ia) // abs(ib))
                raw_res = ia - q * ib
            else:
                width = res_t.bit_width if isinstance(res_t, IntType) else 64
                mask = (1 << width) - 1
                raw_res = (ia & mask) % (ib & mask)
        elif op == IROpcode.AND:
            raw_res = ia & ib
        elif op == IROpcode.OR:
            raw_res = ia | ib
        elif op == IROpcode.XOR:
            raw_res = ia ^ ib
        elif op == IROpcode.SHL:
            shift = ib & 0x3F
            raw_res = ia << shift
        elif op == IROpcode.LSHR:
            width = res_t.bit_width if isinstance(res_t, IntType) else 64
            mask = (1 << width) - 1
            raw_res = (ia & mask) >> (ib & 0x3F)
        elif op == IROpcode.ASHR:
            raw_res = ia >> (ib & 0x3F)
        else:
            raw_res = 0

        keep_prov = prov if isinstance(res_t, PointerType) else None
        self._set_reg(frame, ins.result, self._truncate_type(raw_res, res_t), keep_prov)

    def _maybe_check_signed_overflow(
        self,
        thread: VMThread,
        frame: CallFrame,
        ins: IRInstruction,
        raw_val: int,
        res_t: Type,
    ) -> None:
        if not self.check_signed_overflow:
            return
        if isinstance(res_t, IntType) and res_t.signed:
            if raw_val < res_t.min_value or raw_val > res_t.max_value:
                msg = f"Signed integer overflow ({raw_val}) for {res_t.format_c()} in '{frame.func.name}'"
                self._record_witness(thread, frame, f"ERROR: {msg}", ins.span)
                self._diagnostics.append(
                    Diagnostic(
                        category=BugCategory.SIGNED_OVERFLOW,
                        severity=BugSeverity.MEDIUM,
                        confidence=Confidence.CONFIRMED,
                        engine=EngineSource.DYNAMIC_VM,
                        message=msg,
                        function_name=frame.func.name,
                        span=ins.span,
                        witness=list(self._witness),
                        counterexample=self._build_counterexample(),
                        remediation="Use wider integer types or check arithmetic bounds before operation.",
                    )
                )

    def _report_div_zero(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        msg = f"Division or modulo by zero in '{frame.func.name}'"
        self._record_witness(thread, frame, f"ERROR: {msg}", ins.span)
        self._diagnostics.append(
            Diagnostic(
                category=BugCategory.DIVISION_BY_ZERO,
                severity=BugSeverity.HIGH,
                confidence=Confidence.CONFIRMED,
                engine=EngineSource.DYNAMIC_VM,
                message=msg,
                function_name=frame.func.name,
                span=ins.span,
                witness=list(self._witness),
                counterexample=self._build_counterexample(),
                remediation="Ensure divisors are non-zero before performing / or %.",
            )
        )

    def _report_assertion_failure(
        self, thread: VMThread, frame: CallFrame, ins: IRInstruction, msg: str
    ) -> None:
        self._record_witness(thread, frame, f"ASSERTION FAILED: {msg}", ins.span)
        self._diagnostics.append(
            Diagnostic(
                category=BugCategory.ASSERTION_FAILURE,
                severity=BugSeverity.CRITICAL,
                confidence=Confidence.CONFIRMED,
                engine=EngineSource.DYNAMIC_VM,
                message=msg,
                function_name=frame.func.name,
                span=ins.span,
                witness=list(self._witness),
                counterexample=self._build_counterexample(),
                remediation="Fix the violated invariant or input validation reaching the assertion.",
            )
        )

    def _exec_cmp(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        a, _ = self._eval_value(frame, ins.operands[0], thread, ins)
        b, _ = self._eval_value(frame, ins.operands[1], thread, ins)
        op = ins.opcode

        if isinstance(a, float) or isinstance(b, float):
            fa, fb = float(a), float(b)
            res = {
                IROpcode.CMP_EQ: fa == fb,
                IROpcode.CMP_NE: fa != fb,
                IROpcode.CMP_SLT: fa < fb,
                IROpcode.CMP_SLE: fa <= fb,
                IROpcode.CMP_SGT: fa > fb,
                IROpcode.CMP_SGE: fa >= fb,
                IROpcode.CMP_ULT: fa < fb,
                IROpcode.CMP_ULE: fa <= fb,
                IROpcode.CMP_UGT: fa > fb,
                IROpcode.CMP_UGE: fa >= fb,
            }[op]
            self._set_reg(frame, ins.result, res)
            return

        ia, ib = int(a), int(b)
        op_t = ins.operands[0].ir_type
        width = op_t.bit_width if isinstance(op_t, IntType) else 64
        mask = (1 << width) - 1
        ua, ub = ia & mask, ib & mask

        res = {
            IROpcode.CMP_EQ: ia == ib,
            IROpcode.CMP_NE: ia != ib,
            IROpcode.CMP_SLT: ia < ib,
            IROpcode.CMP_SLE: ia <= ib,
            IROpcode.CMP_SGT: ia > ib,
            IROpcode.CMP_SGE: ia >= ib,
            IROpcode.CMP_ULT: ua < ub,
            IROpcode.CMP_ULE: ua <= ub,
            IROpcode.CMP_UGT: ua > ub,
            IROpcode.CMP_UGE: ua >= ub,
        }[op]
        self._set_reg(frame, ins.result, res)

    def _exec_cast(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        val, prov = self._eval_value(frame, ins.operands[0], thread, ins)
        target_t = ins.target_type or (ins.result.ir_type if ins.result else self._default_i32())
        if isinstance(target_t, PointerType) or isinstance(target_t, IntType) and target_t.bit_width >= 64:
            keep_prov = prov
        else:
            keep_prov = None
        if isinstance(target_t, BoolType) or target_t.kind == TypeKind.BOOL:
            self._set_reg(frame, ins.result, bool(val))
        elif isinstance(target_t, FloatType):
            self._set_reg(frame, ins.result, float(val))
        else:
            self._set_reg(frame, ins.result, self._truncate_type(val, target_t), keep_prov)

    # ------------------------------------------------------------------
    # Memory & Pointer Instructions
    # ------------------------------------------------------------------

    def _type_byte_size(self, ty: Type) -> int:
        if isinstance(ty, BoolType) or ty.kind == TypeKind.BOOL:
            return 1
        if isinstance(ty, PointerType):
            return self.layout.pointer_size
        sz = ty.size_bytes(self.layout)
        return max(1, sz)

    def _exec_alloca(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        alloc_sz = ins.alloc_size_bytes
        if alloc_sz is None or alloc_sz <= 0:
            if ins.target_type is not None:
                alloc_sz = max(1, ins.target_type.size_bytes(self.layout))
            else:
                alloc_sz = self.layout.pointer_size

        name = ins.result.source_name if ins.result else ""
        # Sync objects / atomics declared as locals are treated as zero-initialized ready storage
        is_sync = ins.target_type is not None and ins.target_type.is_sync_object()
        blk = self.shadow_heap.alloc_stack(
            size=alloc_sz,
            name=name,
            thread_name=thread.name,
            func_name=frame.func.name,
            span=ins.span,
            call_stack=self._call_stack_snapshot(thread, ins.span),
            initialized=is_sync,
        )
        frame.allocas.append(blk.block_id)
        self.trace_checker.on_memory_init(blk.base_addr, alloc_sz, tid=thread.tid)
        self._set_reg(frame, ins.result, blk.base_addr, blk.block_id)

    def _exec_load(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        addr, prov = self._eval_value(frame, ins.operands[0], thread, ins)
        addr_int = int(addr)
        res_t = ins.result.ir_type if ins.result is not None else self._default_i32()

        if isinstance(res_t, (StructType, UnionType, ArrayType)):
            sz = max(1, res_t.size_bytes(self.layout))
            raw, vios = self.shadow_heap.read_bytes(
                addr_int, sz, thread.name, frame.func.name, ins.span, prov, check_init=False
            )
            self._emit_memory_violations(vios, thread, frame, ins)
            if not vios and res_t.kind != TypeKind.ATOMIC:
                tv = self.trace_checker.on_read(addr_int, sz, thread.tid, frame.func.name, ins.span)
                self._emit_trace_violation(tv, thread, frame, ins)
            self._set_reg(frame, ins.result, raw)
            return

        if isinstance(res_t, FunctionType):
            _, vios = self.shadow_heap.validate_access(
                addr_int,
                self.layout.pointer_size,
                is_write=False,
                thread_name=thread.name,
                function_name=frame.func.name,
                span=ins.span,
                provenance_block_id=prov,
                check_init=False,
            )
            self._emit_memory_violations(vios, thread, frame, ins)
            self._set_reg(frame, ins.result, addr_int, prov)
            return

        sz = self._type_byte_size(res_t)
        if isinstance(res_t, FloatType):
            val, vios = self.shadow_heap.read_float(
                addr_int, sz, thread.name, frame.func.name, ins.span, prov
            )
            self._emit_memory_violations(vios, thread, frame, ins)
            if not [v for v in vios if v.category != BugCategory.UNINITIALIZED_READ]:
                tv = self.trace_checker.on_read(addr_int, sz, thread.tid, frame.func.name, ins.span)
                self._emit_trace_violation(tv, thread, frame, ins)
            self._set_reg(frame, ins.result, val)
            return

        signed = res_t.is_signed() if isinstance(res_t, IntType) else (isinstance(res_t, EnumType))
        val_int, vios = self.shadow_heap.read_int(
            addr_int, sz, signed, thread.name, frame.func.name, ins.span, prov
        )
        self._emit_memory_violations(vios, thread, frame, ins)
        is_atomic_ptr = (
            isinstance(ins.operands[0].ir_type, PointerType)
            and ins.operands[0].ir_type.pointee.kind == TypeKind.ATOMIC
        )
        if not [v for v in vios if v.category != BugCategory.UNINITIALIZED_READ]:
            if res_t.kind != TypeKind.ATOMIC and not is_atomic_ptr:
                tv = self.trace_checker.on_read(addr_int, sz, thread.tid, frame.func.name, ins.span)
                self._emit_trace_violation(tv, thread, frame, ins)

        out_val: Any = bool(val_int) if (isinstance(res_t, BoolType) or res_t.kind == TypeKind.BOOL) else val_int
        out_prov: Optional[int] = None
        if isinstance(res_t, PointerType) and val_int != 0:
            lblk = self.shadow_heap.lookup_block(val_int)
            if lblk is not None:
                out_prov = lblk.block_id
        self._set_reg(frame, ins.result, out_val, out_prov)

    def _exec_store(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        val, val_prov = self._eval_value(frame, ins.operands[0], thread, ins)
        addr, addr_prov = self._eval_value(frame, ins.operands[1], thread, ins)
        addr_int = int(addr)
        val_t = ins.operands[0].ir_type

        if isinstance(val, bytes):
            vios = self.shadow_heap.write_bytes(
                addr_int, val, thread.name, frame.func.name, ins.span, addr_prov
            )
            self._emit_memory_violations(vios, thread, frame, ins)
            if not vios:
                tv = self.trace_checker.on_write(addr_int, len(val), thread.tid, frame.func.name, ins.span)
                self._emit_trace_violation(tv, thread, frame, ins)
            return

        sz = self._type_byte_size(val_t)
        if isinstance(val_t, FloatType):
            vios = self.shadow_heap.write_float(
                addr_int, float(val), sz, thread.name, frame.func.name, ins.span, addr_prov
            )
            self._emit_memory_violations(vios, thread, frame, ins)
            if not vios:
                tv = self.trace_checker.on_write(addr_int, sz, thread.tid, frame.func.name, ins.span)
                self._emit_trace_violation(tv, thread, frame, ins)
            return

        is_ptr = isinstance(val_t, PointerType) or val_prov is not None
        signed = val_t.is_signed() if isinstance(val_t, IntType) else False
        vios = self.shadow_heap.write_int(
            addr_int,
            int(val),
            sz,
            signed=signed,
            thread_name=thread.name,
            function_name=frame.func.name,
            span=ins.span,
            provenance_block_id=addr_prov,
            is_pointer_write=is_ptr,
        )
        self._emit_memory_violations(vios, thread, frame, ins)
        is_atomic_ptr = (
            isinstance(ins.operands[1].ir_type, PointerType)
            and ins.operands[1].ir_type.pointee.kind == TypeKind.ATOMIC
        )
        if not vios and val_t.kind != TypeKind.ATOMIC and not is_atomic_ptr:
            tv = self.trace_checker.on_write(addr_int, sz, thread.tid, frame.func.name, ins.span)
            self._emit_trace_violation(tv, thread, frame, ins)

    def _eval_gep(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> Tuple[int, Optional[int]]:
        base_op = ins.operands[0]
        base_addr, base_prov = self._eval_value(frame, base_op, thread, ins)
        cur_addr = int(base_addr)

        if len(ins.operands) == 2:
            idx_raw, _ = self._eval_value(frame, ins.operands[1], thread, ins)
            idx = int(idx_raw)
            base_ty = base_op.ir_type
            if (
                isinstance(base_ty, PointerType)
                and isinstance(base_ty.pointee, (StructType, UnionType))
                and (ins.field_name is not None or ins.field_index is not None)
            ):
                agg_t = base_ty.pointee
                agg_t.size_bytes(self.layout)
                if isinstance(agg_t, StructType):
                    fi = ins.field_index
                    if fi is None and ins.field_name is not None:
                        fi = agg_t.field_index(ins.field_name)
                    if fi is not None and 0 <= fi < len(agg_t.fields):
                        return cur_addr + agg_t.fields[fi].offset_bytes, base_prov
                return cur_addr, base_prov

            # Pointer / Array stride
            if isinstance(base_ty, PointerType) and isinstance(base_ty.pointee, ArrayType):
                elem_sz = max(1, base_ty.pointee.element.size_bytes(self.layout))
            elif ins.result is not None and isinstance(ins.result.ir_type, PointerType):
                elem_sz = max(1, ins.result.ir_type.pointee.size_bytes(self.layout))
            elif isinstance(base_ty, PointerType):
                elem_sz = max(1, base_ty.pointee.size_bytes(self.layout))
            else:
                elem_sz = 1
            return cur_addr + idx * elem_sz, base_prov

        # Multi-index GEP chain
        cur_ty: Type = base_op.ir_type
        for step_idx, op_val in enumerate(ins.operands[1:]):
            idx_raw, _ = self._eval_value(frame, op_val, thread, ins)
            idx = int(idx_raw)
            if step_idx == 0 and isinstance(cur_ty, PointerType):
                elem_sz = max(1, cur_ty.pointee.size_bytes(self.layout))
                cur_addr += idx * elem_sz
                cur_ty = cur_ty.pointee
            elif isinstance(cur_ty, ArrayType):
                elem_sz = max(1, cur_ty.element.size_bytes(self.layout))
                cur_addr += idx * elem_sz
                cur_ty = cur_ty.element
            elif isinstance(cur_ty, StructType):
                cur_ty.size_bytes(self.layout)
                if 0 <= idx < len(cur_ty.fields):
                    fld = cur_ty.fields[idx]
                    cur_addr += fld.offset_bytes
                    cur_ty = fld.field_type
            elif isinstance(cur_ty, UnionType):
                cur_ty.size_bytes(self.layout)
                if 0 <= idx < len(cur_ty.fields):
                    cur_ty = cur_ty.fields[idx].field_type
        return cur_addr, base_prov

    def _exec_ptr_diff(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        lhs, _ = self._eval_value(frame, ins.operands[0], thread, ins)
        rhs, _ = self._eval_value(frame, ins.operands[1], thread, ins)
        lhs_t = ins.operands[0].ir_type
        elem_sz = 1
        if isinstance(lhs_t, PointerType):
            elem_sz = max(1, lhs_t.pointee.size_bytes(self.layout))
        diff_bytes = int(lhs) - int(rhs)
        sign = -1 if diff_bytes < 0 else 1
        elem_diff = sign * (abs(diff_bytes) // elem_sz)
        res_t = ins.result.ir_type if ins.result else self._default_i32()
        self._set_reg(frame, ins.result, self._truncate_type(elem_diff, res_t))

    def _exec_malloc(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        sz_raw, _ = self._eval_value(frame, ins.operands[0], thread, ins)
        sz = int(sz_raw)
        call_stack = self._call_stack_snapshot(thread, ins.span)
        addr, vio = self.shadow_heap.malloc(sz, thread.name, frame.func.name, ins.span, call_stack)
        if vio is not None:
            self._emit_memory_violations([vio], thread, frame, ins)
            self._set_reg(frame, ins.result, 0)
            return
        blk = self.shadow_heap.lookup_block(addr)
        if sz > 0:
            self.trace_checker.on_memory_init(addr, sz, tid=thread.tid)
        self._record_witness(thread, frame, f"malloc({sz}) -> 0x{addr:x}", ins.span)
        self._set_reg(frame, ins.result, addr, blk.block_id if blk else None)

    def _exec_calloc(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        nm_raw, _ = self._eval_value(frame, ins.operands[0], thread, ins)
        es_raw, _ = self._eval_value(frame, ins.operands[1], thread, ins)
        nmemb, elem_sz = int(nm_raw), int(es_raw)
        call_stack = self._call_stack_snapshot(thread, ins.span)
        addr, vio = self.shadow_heap.calloc(nmemb, elem_sz, thread.name, frame.func.name, ins.span, call_stack)
        if vio is not None:
            self._emit_memory_violations([vio], thread, frame, ins)
            self._set_reg(frame, ins.result, 0)
            return
        blk = self.shadow_heap.lookup_block(addr)
        total = nmemb * elem_sz
        if total > 0:
            self.trace_checker.on_memory_init(addr, total, tid=thread.tid, record_write=True)
        self._record_witness(thread, frame, f"calloc({nmemb}, {elem_sz}) -> 0x{addr:x}", ins.span)
        self._set_reg(frame, ins.result, addr, blk.block_id if blk else None)

    def _exec_realloc(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        ptr_raw, _ = self._eval_value(frame, ins.operands[0], thread, ins)
        sz_raw, _ = self._eval_value(frame, ins.operands[1], thread, ins)
        ptr_addr, new_sz = int(ptr_raw), int(sz_raw)
        old_blk = self.shadow_heap.lookup_block(ptr_addr)
        call_stack = self._call_stack_snapshot(thread, ins.span)
        new_addr, vios = self.shadow_heap.realloc(
            ptr_addr, new_sz, thread.name, frame.func.name, ins.span, call_stack
        )
        if vios:
            self._emit_memory_violations(vios, thread, frame, ins)
        if old_blk is not None and old_blk.size > 0 and ptr_addr == old_blk.base_addr:
            self.trace_checker.on_memory_free(old_blk.base_addr, old_blk.size)
        if new_addr != 0 and new_sz > 0:
            self.trace_checker.on_memory_init(new_addr, new_sz, tid=thread.tid)
        new_blk = self.shadow_heap.lookup_block(new_addr) if new_addr else None
        self._record_witness(thread, frame, f"realloc(0x{ptr_addr:x}, {new_sz}) -> 0x{new_addr:x}", ins.span)
        self._set_reg(frame, ins.result, new_addr, new_blk.block_id if new_blk else None)

    def _exec_free(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        ptr_raw, _ = self._eval_value(frame, ins.operands[0], thread, ins)
        ptr_addr = int(ptr_raw)
        blk = self.shadow_heap.lookup_block(ptr_addr) if ptr_addr else None
        vio = self.shadow_heap.free(ptr_addr, thread.name, frame.func.name, ins.span)
        if vio is not None:
            self._emit_memory_violations([vio], thread, frame, ins)
        elif blk is not None and blk.size > 0:
            self.trace_checker.on_memory_free(blk.base_addr, blk.size)
        self._record_witness(thread, frame, f"free(0x{ptr_addr:x})", ins.span)

    def _exec_memcpy(
        self, thread: VMThread, frame: CallFrame, ins: IRInstruction, allow_overlap: bool
    ) -> None:
        dst_raw, dst_prov = self._eval_value(frame, ins.operands[0], thread, ins)
        src_raw, src_prov = self._eval_value(frame, ins.operands[1], thread, ins)
        n_raw, _ = self._eval_value(frame, ins.operands[2], thread, ins)
        dst_addr, src_addr, n = int(dst_raw), int(src_raw), int(n_raw)
        vios = self.shadow_heap.memcpy(
            dst_addr, src_addr, n, allow_overlap, thread.name, frame.func.name, ins.span, dst_prov, src_prov
        )
        self._emit_memory_violations(vios, thread, frame, ins)
        if not vios and n > 0:
            r_tv = self.trace_checker.on_read(src_addr, n, thread.tid, frame.func.name, ins.span)
            self._emit_trace_violation(r_tv, thread, frame, ins)
            w_tv = self.trace_checker.on_write(dst_addr, n, thread.tid, frame.func.name, ins.span)
            self._emit_trace_violation(w_tv, thread, frame, ins)
        self._set_reg(frame, ins.result, dst_addr, dst_prov)

    def _exec_memset(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        dst_raw, dst_prov = self._eval_value(frame, ins.operands[0], thread, ins)
        val_raw, _ = self._eval_value(frame, ins.operands[1], thread, ins)
        n_raw, _ = self._eval_value(frame, ins.operands[2], thread, ins)
        dst_addr, byte_val, n = int(dst_raw), int(val_raw), int(n_raw)
        vios = self.shadow_heap.memset(
            dst_addr, byte_val, n, thread.name, frame.func.name, ins.span, dst_prov
        )
        self._emit_memory_violations(vios, thread, frame, ins)
        if not vios and n > 0:
            tv = self.trace_checker.on_write(dst_addr, n, thread.tid, frame.func.name, ins.span)
            self._emit_trace_violation(tv, thread, frame, ins)
        self._set_reg(frame, ins.result, dst_addr, dst_prov)

    # ------------------------------------------------------------------
    # Calls & Returns
    # ------------------------------------------------------------------

    def _exec_call(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        if ins.opcode == IROpcode.INDIRECT_CALL:
            fn_ptr_raw, _ = self._eval_value(frame, ins.operands[0], thread, ins)
            fn_addr = int(fn_ptr_raw)
            if fn_addr == 0:
                self._emit_memory_violations(
                    [
                        MemoryViolation(
                            category=BugCategory.NULL_DEREFERENCE,
                            severity=BugSeverity.CRITICAL,
                            message=f"Indirect call through NULL function pointer in '{frame.func.name}'",
                            addr=0,
                            thread_name=thread.name,
                            function_name=frame.func.name,
                            span=ins.span,
                            remediation="Check function pointer against NULL before calling.",
                        )
                    ],
                    thread,
                    frame,
                    ins,
                )
                frame.pc += 1
                return
            callee_name = self._addr_to_func.get(fn_addr)
            if callee_name is None:
                self._report_assertion_failure(
                    thread, frame, ins, f"Invalid indirect call target 0x{fn_addr:x}"
                )
                frame.pc += 1
                return
            arg_operands = ins.operands[1:]
        else:
            callee_name = ins.callee_name or ""
            arg_operands = ins.operands

        eval_args: List[Any] = []
        eval_provs: List[Optional[int]] = []
        for aop in arg_operands:
            av, ap = self._eval_value(frame, aop, thread, ins)
            eval_args.append(av)
            eval_provs.append(ap)

        # Builtin C / Pthread calls lowered as CALL
        if self._try_builtin_call(thread, frame, ins, callee_name, eval_args, eval_provs):
            return

        assert self.module is not None
        callee_fn = self.module.get_function(callee_name)
        if callee_fn is None or callee_fn.is_declaration:
            # Unmodeled external declaration: return 0 safely
            self._set_reg(frame, ins.result, 0)
            frame.pc += 1
            return

        new_frame = self._create_frame(
            func=callee_fn,
            args=eval_args,
            arg_provs=eval_provs,
            call_site_span=ins.span,
            ret_target_reg=ins.result,
        )
        thread.call_stack.append(new_frame)
        self._covered_blocks.add((callee_fn.name, callee_fn.entry_block))
        self._apply_entry_phis(new_frame, callee_fn.entry_block)
        self._record_witness(thread, frame, f"call @{callee_name}(...)", ins.span)

    def _try_builtin_call(
        self,
        thread: VMThread,
        frame: CallFrame,
        ins: IRInstruction,
        name: str,
        args: List[Any],
        provs: List[Optional[int]],
    ) -> bool:
        if name == "abort":
            self._record_witness(thread, frame, "abort() called", ins.span)
            self._halted = True
            self._exit_code = 134
            return True

        if name == "exit":
            code = int(args[0]) if args else 0
            self._record_witness(thread, frame, f"exit({code}) called", ins.span)
            self._halted = True
            self._exit_code = code
            return True

        if name in ("printf", "fprintf"):
            self._set_reg(frame, ins.result, 0)
            frame.pc += 1
            return True

        if name == "strlen" and args:
            s_addr = int(args[0])
            s_prov = provs[0] if provs else None
            _, slen, vios = self.shadow_heap.read_c_string(
                s_addr, thread.name, frame.func.name, ins.span, s_prov
            )
            self._emit_memory_violations(vios, thread, frame, ins)
            if not vios and slen >= 0:
                tv = self.trace_checker.on_read(s_addr, slen + 1, thread.tid, frame.func.name, ins.span)
                self._emit_trace_violation(tv, thread, frame, ins)
            self._set_reg(frame, ins.result, slen)
            frame.pc += 1
            return True

        if name == "memcmp" and len(args) >= 3:
            a1, a2, n = int(args[0]), int(args[1]), int(args[2])
            p1 = provs[0] if len(provs) > 0 else None
            p2 = provs[1] if len(provs) > 1 else None
            b1, v1 = self.shadow_heap.read_bytes(a1, n, thread.name, frame.func.name, ins.span, p1)
            b2, v2 = self.shadow_heap.read_bytes(a2, n, thread.name, frame.func.name, ins.span, p2)
            self._emit_memory_violations([*v1, *v2], thread, frame, ins)
            cmp_res = 0 if b1 == b2 else (-1 if b1 < b2 else 1)
            self._set_reg(frame, ins.result, cmp_res)
            frame.pc += 1
            return True

        if name == "pthread_cond_init" and args:
            c_addr = int(args[0])
            cname = self._sync_label(c_addr, "cond")
            self.trace_checker.condvars[c_addr] = self.trace_checker.get_or_create_cond(c_addr, cname)
            self._set_reg(frame, ins.result, 0)
            frame.pc += 1
            return True

        if name == "pthread_cond_destroy" and args:
            c_addr = int(args[0])
            vio = self.trace_checker.on_cond_destroy(thread.tid, c_addr, frame.func.name, ins.span)
            self._emit_trace_violation(vio, thread, frame, ins)
            self._set_reg(frame, ins.result, 0)
            frame.pc += 1
            return True

        if name == "sem_trywait" and args:
            s_addr = int(args[0])
            ok = self.trace_checker.try_sem_wait(thread.tid, s_addr)
            self._set_reg(frame, ins.result, 0 if ok else -1)
            frame.pc += 1
            return True

        if name in ("__VERIFIER_error", "reach_error"):
            self._report_assertion_failure(thread, frame, ins, f"{name}() reached")
            frame.pc += 1
            return True

        return False

    def _perform_return(
        self,
        thread: VMThread,
        frame: CallFrame,
        ret_val: Any,
        ret_prov: Optional[int],
        ret_span: Optional[SourceSpan],
    ) -> None:
        # Check for returning address of local stack frame (CWE-562)
        if ret_prov is not None and ret_prov in frame.allocas:
            msg = (
                f"Function '{frame.func.name}' returns pointer to local stack variable "
                f"(dangling stack return)"
            )
            self._record_witness(thread, frame, f"ERROR: {msg}", ret_span)
            self._diagnostics.append(
                Diagnostic(
                    category=BugCategory.DANGLING_STACK_RETURN,
                    severity=BugSeverity.CRITICAL,
                    confidence=Confidence.CONFIRMED,
                    engine=EngineSource.DYNAMIC_VM,
                    message=msg,
                    function_name=frame.func.name,
                    span=ret_span,
                    witness=list(self._witness),
                    counterexample=self._build_counterexample(),
                    remediation="Allocate returned buffers on the heap or pass an output pointer from caller.",
                )
            )

        # Pop stack frame allocations & check lock-destroy-while-held
        for bid in frame.allocas:
            blk = self.shadow_heap.get_block(bid)
            if blk is not None and blk.size > 0:
                self.trace_checker.on_memory_free(blk.base_addr, blk.size)
        stack_vios = self.shadow_heap.pop_stack_frame(
            frame.allocas, thread.name, frame.func.name, ret_span
        )
        for sv in stack_vios:
            self._diagnostics.append(
                sv.to_diagnostic(witness=list(self._witness), counterexample=self._build_counterexample())
            )

        thread.call_stack.pop()
        if thread.call_stack:
            caller = thread.call_stack[-1]
            self._set_reg(caller, frame.ret_target_reg, ret_val, ret_prov)
            caller.pc += 1
            return

        # Top-level function of this thread returned
        self._finish_thread(thread, ret_val, ret_prov, ret_span, returned_from_main=(thread.tid == 0))

    def _unwind_all_frames(self, thread: VMThread, span: Optional[SourceSpan]) -> None:
        while thread.call_stack:
            fr = thread.call_stack.pop()
            for bid in fr.allocas:
                blk = self.shadow_heap.get_block(bid)
                if blk is not None and blk.size > 0:
                    self.trace_checker.on_memory_free(blk.base_addr, blk.size)
            vios = self.shadow_heap.pop_stack_frame(fr.allocas, thread.name, fr.func.name, span)
            for v in vios:
                self._diagnostics.append(
                    v.to_diagnostic(witness=list(self._witness), counterexample=self._build_counterexample())
                )

    def _finish_thread(
        self,
        thread: VMThread,
        ret_val: Any,
        ret_prov: Optional[int],
        span: Optional[SourceSpan],
        returned_from_main: bool = False,
    ) -> None:
        thread.return_value = int(ret_val) if isinstance(ret_val, (int, bool)) else 0
        thread.return_prov = ret_prov
        thread.status = ThreadStatus.EXITED
        self.scheduler.on_thread_exit(thread)

        func_name = thread.spawn_func if thread.tid > 0 else "main"
        exit_vios = self.trace_checker.on_thread_exit(thread.tid, func_name, span)
        for tv in exit_vios:
            self._diagnostics.append(
                tv.to_diagnostic(witness=list(self._witness), counterexample=self._build_counterexample())
            )

        # Wake any threads waiting to pthread_join(thread.tid)
        for other in self._threads.values():
            if other.status == ThreadStatus.BLOCKED_JOIN and other.blocked_target_tid == thread.tid:
                other.status = ThreadStatus.READY

        if returned_from_main:
            # Returning from main() terminates the process
            self._exit_code = thread.return_value
            self._halted = True

    # ------------------------------------------------------------------
    # Concurrency & Synchronization Instructions
    # ------------------------------------------------------------------

    def _sync_label(self, addr: int, prefix: str) -> str:
        gname = self._global_names_by_addr.get(addr)
        if gname:
            return gname
        blk = self.shadow_heap.lookup_block(addr)
        if blk is not None and blk.name:
            off = addr - blk.base_addr
            return f"{blk.name}+0x{off:x}" if off else blk.name
        return f"{prefix}@0x{addr:x}"

    def _exec_thread_spawn(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        if len(self._threads) >= self.config.max_threads:
            self._set_reg(frame, ins.result, -1)
            return

        th_ptr_raw, th_ptr_prov = self._eval_value(frame, ins.operands[0], thread, ins)
        th_ptr = int(th_ptr_raw)

        start_fn_name = ins.callee_name
        if len(ins.operands) >= 3:
            fn_val, _ = self._eval_value(frame, ins.operands[2], thread, ins)
            if isinstance(fn_val, int) and fn_val in self._addr_to_func:
                start_fn_name = self._addr_to_func[fn_val]

        arg_val: Any = 0
        arg_prov: Optional[int] = None
        if len(ins.operands) >= 4:
            arg_val, arg_prov = self._eval_value(frame, ins.operands[3], thread, ins)

        assert self.module is not None
        start_fn = self.module.get_function(start_fn_name or "")
        if start_fn is None or start_fn.is_declaration:
            self._set_reg(frame, ins.result, -1)
            return

        child_tid = self._next_tid
        self._next_tid += 1
        child_name = f"t{child_tid}({start_fn.name})"

        # Store child_tid handle into *th_ptr
        vios = self.shadow_heap.write_int(
            th_ptr,
            child_tid,
            self.layout.thread_handle_size,
            signed=False,
            thread_name=thread.name,
            function_name=frame.func.name,
            span=ins.span,
            provenance_block_id=th_ptr_prov,
        )
        self._emit_memory_violations(vios, thread, frame, ins)

        # Propagate happens-before before child executes
        self.trace_checker.on_thread_spawn(thread.tid, child_tid, child_name)

        child_frame = self._create_frame(start_fn, [arg_val], [arg_prov], call_site_span=ins.span)
        child = VMThread(
            tid=child_tid,
            name=child_name,
            status=ThreadStatus.READY,
            call_stack=[child_frame],
            spawn_span=ins.span,
            spawn_func=start_fn.name,
        )
        self._threads[child_tid] = child
        self.scheduler.on_thread_spawn(child)
        self._covered_blocks.add((start_fn.name, start_fn.entry_block))
        self._apply_entry_phis(child_frame, start_fn.entry_block)
        self._record_witness(
            thread, frame, f"pthread_create -> spawned {child_name}", ins.span
        )
        self._set_reg(frame, ins.result, 0)

    def _exec_thread_join(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        tid_raw, _ = self._eval_value(frame, ins.operands[0], thread, ins)
        target_tid = int(tid_raw)
        self_vio = self.trace_checker.on_thread_join_attempt(
            thread.tid, target_tid, frame.func.name, ins.span
        )
        if self_vio is not None:
            self._emit_trace_violation(self_vio, thread, frame, ins)
            self._set_reg(frame, ins.result, -1)
            frame.pc += 1
            return

        target = self._threads.get(target_tid)
        if target is None:
            self._set_reg(frame, ins.result, -1)
            frame.pc += 1
            return

        if target.status != ThreadStatus.EXITED:
            thread.status = ThreadStatus.BLOCKED_JOIN
            thread.blocked_target_tid = target_tid
            return

        # Target exited -> complete join & transfer exit VC
        thread.blocked_target_tid = -1
        target.joined_by = thread.tid
        self.trace_checker.on_thread_joined(thread.tid, target_tid)

        if len(ins.operands) >= 2:
            ret_ptr_raw, ret_ptr_prov = self._eval_value(frame, ins.operands[1], thread, ins)
            ret_ptr = int(ret_ptr_raw)
            if ret_ptr != 0:
                vios = self.shadow_heap.write_int(
                    ret_ptr,
                    target.return_value,
                    self.layout.pointer_size,
                    signed=False,
                    thread_name=thread.name,
                    function_name=frame.func.name,
                    span=ins.span,
                    provenance_block_id=ret_ptr_prov,
                    is_pointer_write=(target.return_prov is not None),
                )
                self._emit_memory_violations(vios, thread, frame, ins)

        self._record_witness(thread, frame, f"pthread_join({target.name}) completed", ins.span)
        self._set_reg(frame, ins.result, 0)
        frame.pc += 1

    def _exec_thread_detach(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        tid_raw, _ = self._eval_value(frame, ins.operands[0], thread, ins)
        target = self._threads.get(int(tid_raw))
        if target is not None:
            target.detached = True
            self._set_reg(frame, ins.result, 0)
        else:
            self._set_reg(frame, ins.result, -1)

    def _is_rwlock_ptr(self, op: IRValue) -> bool:
        if isinstance(op.ir_type, PointerType) and isinstance(op.ir_type.pointee, LockType):
            return op.ir_type.pointee.lock_kind == LockKind.RWLOCK
        return False

    def _is_recursive_mutex_ptr(self, op: IRValue) -> bool:
        if isinstance(op.ir_type, PointerType) and isinstance(op.ir_type.pointee, LockType):
            return op.ir_type.pointee.lock_kind == LockKind.RECURSIVE_MUTEX
        return False

    def _is_spinlock_ptr(self, op: IRValue) -> bool:
        if isinstance(op.ir_type, PointerType) and isinstance(op.ir_type.pointee, LockType):
            return op.ir_type.pointee.lock_kind == LockKind.SPINLOCK
        return False

    def _exec_mutex_init(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        addr_raw, addr_prov = self._eval_value(frame, ins.operands[0], thread, ins)
        addr = int(addr_raw)
        _, vios = self.shadow_heap.validate_access(
            addr, 1, is_write=True, thread_name=thread.name, function_name=frame.func.name,
            span=ins.span, provenance_block_id=addr_prov, check_init=False,
        )
        self._emit_memory_violations(vios, thread, frame, ins)
        if not vios:
            if self._is_rwlock_ptr(ins.operands[0]):
                lbl = self._sync_label(addr, "rwlock")
                self.trace_checker.rwlocks[addr] = self.trace_checker.get_or_create_rwlock(addr, lbl)
            else:
                lbl = self._sync_label(addr, "mutex")
                vio = self.trace_checker.on_mutex_init(
                    thread.tid,
                    addr,
                    lbl,
                    is_recursive=self._is_recursive_mutex_ptr(ins.operands[0]),
                    is_spinlock=self._is_spinlock_ptr(ins.operands[0]),
                    func_name=frame.func.name,
                    span=ins.span,
                )
                self._emit_trace_violation(vio, thread, frame, ins)
        self._set_reg(frame, ins.result, 0)

    def _exec_mutex_destroy(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        addr_raw, _ = self._eval_value(frame, ins.operands[0], thread, ins)
        addr = int(addr_raw)
        vio = self.trace_checker.on_mutex_destroy(thread.tid, addr, frame.func.name, ins.span)
        self._emit_trace_violation(vio, thread, frame, ins)
        self._set_reg(frame, ins.result, 0)

    def _exec_mutex_lock(
        self, thread: VMThread, frame: CallFrame, ins: IRInstruction, is_trylock: bool
    ) -> None:
        addr_raw, addr_prov = self._eval_value(frame, ins.operands[0], thread, ins)
        addr = int(addr_raw)
        _, vios = self.shadow_heap.validate_access(
            addr, 1, is_write=True, thread_name=thread.name, function_name=frame.func.name,
            span=ins.span, provenance_block_id=addr_prov, check_init=False,
        )
        if self._emit_memory_violations(vios, thread, frame, ins):
            self._set_reg(frame, ins.result, -1)
            frame.pc += 1
            return

        lbl = self._sync_label(addr, "mutex")
        # Ensure lock flags reflect type if lazily initialized
        if addr not in self.trace_checker.mutexes:
            self.trace_checker.get_or_create_mutex(
                addr,
                name=lbl,
                is_recursive=self._is_recursive_mutex_ptr(ins.operands[0]),
                is_spinlock=self._is_spinlock_ptr(ins.operands[0]),
            )

        acquired, vio = self.trace_checker.try_acquire_mutex(
            thread.tid, addr, frame.func.name, ins.span, lock_name=lbl, is_trylock=is_trylock
        )
        if vio is not None:
            self._emit_trace_violation(vio, thread, frame, ins)
            if vio.category == BugCategory.SELF_DEADLOCK:
                thread.status = ThreadStatus.BLOCKED_MUTEX
                thread.blocked_addr = addr
                mu = self.trace_checker.get_or_create_mutex(addr)
                if thread.tid not in mu.waiters:
                    mu.waiters.append(thread.tid)
                return

        if acquired:
            thread.blocked_addr = 0
            self._record_witness(thread, frame, f"{'trylock' if is_trylock else 'lock'}({lbl})", ins.span)
            self._set_reg(frame, ins.result, 0)
            frame.pc += 1
            return

        if is_trylock:
            self._set_reg(frame, ins.result, 16)  # EBUSY
            frame.pc += 1
            return

        # Block waiting on mutex
        mu = self.trace_checker.get_or_create_mutex(addr)
        if thread.tid not in mu.waiters:
            mu.waiters.append(thread.tid)
        thread.status = ThreadStatus.BLOCKED_MUTEX
        thread.blocked_addr = addr

    def _wake_mutex_waiters(self, mu_addr: int) -> None:
        mu = self.trace_checker.mutexes.get(mu_addr)
        if mu is None:
            return
        while mu.waiters:
            wtid = mu.waiters.popleft()
            wth = self._threads.get(wtid)
            if wth is not None and wth.status in (
                ThreadStatus.BLOCKED_MUTEX,
                ThreadStatus.BLOCKED_COND_REACQUIRE,
            ):
                wth.status = ThreadStatus.READY

    def _exec_mutex_unlock(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        addr_raw, _ = self._eval_value(frame, ins.operands[0], thread, ins)
        addr = int(addr_raw)
        lbl = self._sync_label(addr, "mutex")
        mu, vio = self.trace_checker.on_mutex_unlock(
            thread.tid, addr, frame.func.name, ins.span, lock_name=lbl
        )
        self._emit_trace_violation(vio, thread, frame, ins)
        if mu is not None:
            self._wake_mutex_waiters(addr)
        self._record_witness(thread, frame, f"unlock({lbl})", ins.span)
        self._set_reg(frame, ins.result, 0 if vio is None else -1)

    def _exec_rwlock_lock(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        addr_raw, addr_prov = self._eval_value(frame, ins.operands[0], thread, ins)
        addr = int(addr_raw)
        _, vios = self.shadow_heap.validate_access(
            addr, 1, is_write=True, thread_name=thread.name, function_name=frame.func.name,
            span=ins.span, provenance_block_id=addr_prov, check_init=False,
        )
        if self._emit_memory_violations(vios, thread, frame, ins):
            self._set_reg(frame, ins.result, -1)
            frame.pc += 1
            return

        is_write = ins.opcode in (IROpcode.RWLOCK_WRLOCK, IROpcode.RWLOCK_TRYWRLOCK)
        is_trylock = ins.opcode in (IROpcode.RWLOCK_TRYRDLOCK, IROpcode.RWLOCK_TRYWRLOCK)
        lbl = self._sync_label(addr, "rwlock")

        acquired, vio = self.trace_checker.try_acquire_rwlock(
            thread.tid, addr, is_write, frame.func.name, ins.span, lock_name=lbl, is_trylock=is_trylock
        )
        if vio is not None:
            self._emit_trace_violation(vio, thread, frame, ins)
            if vio.category in (BugCategory.SELF_DEADLOCK, BugCategory.RWLOCK_UPGRADE_DEADLOCK):
                thread.status = (
                    ThreadStatus.BLOCKED_RWLOCK_WR if is_write else ThreadStatus.BLOCKED_RWLOCK_RD
                )
                thread.blocked_addr = addr
                return

        if acquired:
            thread.blocked_addr = 0
            kind = "wrlock" if is_write else "rdlock"
            self._record_witness(thread, frame, f"rwlock_{kind}({lbl})", ins.span)
            self._set_reg(frame, ins.result, 0)
            frame.pc += 1
            return

        if is_trylock:
            self._set_reg(frame, ins.result, 16)
            frame.pc += 1
            return

        rw = self.trace_checker.get_or_create_rwlock(addr, lbl)
        if is_write:
            if thread.tid not in rw.wr_waiters:
                rw.wr_waiters.append(thread.tid)
            thread.status = ThreadStatus.BLOCKED_RWLOCK_WR
        else:
            if thread.tid not in rw.rd_waiters:
                rw.rd_waiters.append(thread.tid)
            thread.status = ThreadStatus.BLOCKED_RWLOCK_RD
        thread.blocked_addr = addr

    def _exec_rwlock_unlock(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        addr_raw, _ = self._eval_value(frame, ins.operands[0], thread, ins)
        addr = int(addr_raw)
        lbl = self._sync_label(addr, "rwlock")
        rw, vio = self.trace_checker.on_rwlock_unlock(
            thread.tid, addr, frame.func.name, ins.span, lock_name=lbl
        )
        self._emit_trace_violation(vio, thread, frame, ins)
        if rw is not None:
            while rw.wr_waiters:
                wtid = rw.wr_waiters.popleft()
                wth = self._threads.get(wtid)
                if wth is not None and wth.status == ThreadStatus.BLOCKED_RWLOCK_WR:
                    wth.status = ThreadStatus.READY
            while rw.rd_waiters:
                rtid = rw.rd_waiters.popleft()
                rth = self._threads.get(rtid)
                if rth is not None and rth.status == ThreadStatus.BLOCKED_RWLOCK_RD:
                    rth.status = ThreadStatus.READY
        self._record_witness(thread, frame, f"rwlock_unlock({lbl})", ins.span)
        self._set_reg(frame, ins.result, 0 if vio is None else -1)

    def _exec_sem_init(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        addr_raw, _ = self._eval_value(frame, ins.operands[0], thread, ins)
        val_raw, _ = self._eval_value(frame, ins.operands[2], thread, ins)
        addr = int(addr_raw)
        self.trace_checker.on_sem_init(thread.tid, addr, int(val_raw), self._sync_label(addr, "sem"))
        self._set_reg(frame, ins.result, 0)

    def _exec_sem_wait(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        addr_raw, _ = self._eval_value(frame, ins.operands[0], thread, ins)
        addr = int(addr_raw)
        if self.trace_checker.try_sem_wait(thread.tid, addr):
            thread.blocked_addr = 0
            self._record_witness(thread, frame, f"sem_wait({self._sync_label(addr, 'sem')})", ins.span)
            self._set_reg(frame, ins.result, 0)
            frame.pc += 1
            return
        sem = self.trace_checker.get_or_create_sem(addr)
        if thread.tid not in sem.waiters:
            sem.waiters.append(thread.tid)
        thread.status = ThreadStatus.BLOCKED_SEM
        thread.blocked_addr = addr

    def _exec_sem_post(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        addr_raw, _ = self._eval_value(frame, ins.operands[0], thread, ins)
        addr = int(addr_raw)
        sem = self.trace_checker.on_sem_post(thread.tid, addr)
        if sem.waiters:
            wtid = sem.waiters.popleft()
            wth = self._threads.get(wtid)
            if wth is not None and wth.status == ThreadStatus.BLOCKED_SEM:
                wth.status = ThreadStatus.READY
        self._record_witness(thread, frame, f"sem_post({sem.name})", ins.span)
        self._set_reg(frame, ins.result, 0)

    def _exec_sem_destroy(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        addr_raw, _ = self._eval_value(frame, ins.operands[0], thread, ins)
        vio = self.trace_checker.on_sem_destroy(thread.tid, int(addr_raw), frame.func.name, ins.span)
        self._emit_trace_violation(vio, thread, frame, ins)
        self._set_reg(frame, ins.result, 0)

    def _exec_cond_wait(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        cond_raw, _ = self._eval_value(frame, ins.operands[0], thread, ins)
        mu_raw, _ = self._eval_value(frame, ins.operands[1], thread, ins)
        cond_addr, mu_addr = int(cond_raw), int(mu_raw)

        if thread.cond_wait_phase == 0:
            mu, vio = self.trace_checker.begin_cond_wait(
                thread.tid, cond_addr, mu_addr, frame.func.name, ins.span
            )
            if vio is not None:
                self._emit_trace_violation(vio, thread, frame, ins)
                self._set_reg(frame, ins.result, -1)
                frame.pc += 1
                return
            if mu is not None:
                self._wake_mutex_waiters(mu_addr)
            thread.cond_wait_phase = 1
            thread.cond_wait_mu_addr = mu_addr
            thread.status = ThreadStatus.BLOCKED_CONDVAR
            thread.blocked_addr = cond_addr
            self._record_witness(
                thread, frame, f"pthread_cond_wait({self._sync_label(cond_addr, 'cond')}) sleeping", ins.span
            )
            return

        # Phase 1: Woken by signal/broadcast -> must re-acquire associated mutex
        acquired, vio = self.trace_checker.complete_cond_reacquire(
            thread.tid, thread.cond_wait_mu_addr, frame.func.name, ins.span
        )
        if vio is not None:
            self._emit_trace_violation(vio, thread, frame, ins)
        if acquired:
            thread.cond_wait_phase = 0
            thread.cond_wait_mu_addr = 0
            thread.blocked_addr = 0
            self._record_witness(
                thread, frame, f"pthread_cond_wait({self._sync_label(cond_addr, 'cond')}) resumed", ins.span
            )
            self._set_reg(frame, ins.result, 0)
            frame.pc += 1
            return

        mu_obj = self.trace_checker.get_or_create_mutex(thread.cond_wait_mu_addr)
        if thread.tid not in mu_obj.waiters:
            mu_obj.waiters.append(thread.tid)
        thread.status = ThreadStatus.BLOCKED_COND_REACQUIRE
        thread.blocked_addr = thread.cond_wait_mu_addr

    def _exec_cond_signal(
        self, thread: VMThread, frame: CallFrame, ins: IRInstruction, broadcast: bool
    ) -> None:
        cond_raw, _ = self._eval_value(frame, ins.operands[0], thread, ins)
        cond_addr = int(cond_raw)
        woken = self.trace_checker.on_cond_signal(thread.tid, cond_addr, broadcast=broadcast)
        for wtid in woken:
            wth = self._threads.get(wtid)
            if wth is not None and wth.status == ThreadStatus.BLOCKED_CONDVAR:
                wth.status = ThreadStatus.READY
        op_name = "pthread_cond_broadcast" if broadcast else "pthread_cond_signal"
        self._record_witness(
            thread, frame, f"{op_name}({self._sync_label(cond_addr, 'cond')}) woke {len(woken)}", ins.span
        )
        self._set_reg(frame, ins.result, 0)

    def _exec_barrier_init(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        addr_raw, _ = self._eval_value(frame, ins.operands[0], thread, ins)
        cnt_raw, _ = self._eval_value(frame, ins.operands[2], thread, ins)
        addr = int(addr_raw)
        self.trace_checker.on_barrier_init(addr, int(cnt_raw), self._sync_label(addr, "barrier"))
        self._set_reg(frame, ins.result, 0)

    def _exec_barrier_wait(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        addr_raw, _ = self._eval_value(frame, ins.operands[0], thread, ins)
        addr = int(addr_raw)
        bar = self.trace_checker.barriers.get(addr)
        if bar is not None and thread.tid in bar.released_gen:
            rel_gen, is_serial = bar.released_gen.pop(thread.tid)
            if rel_gen == thread.barrier_wait_gen:
                thread.barrier_wait_gen = -1
                thread.blocked_addr = 0
                self._set_reg(frame, ins.result, -1 if is_serial else 0)
                frame.pc += 1
                return

        released_all, gen_tag, released_tids = self.trace_checker.arrive_barrier(thread.tid, addr)
        if not released_all:
            thread.barrier_wait_gen = gen_tag
            thread.status = ThreadStatus.BLOCKED_BARRIER
            thread.blocked_addr = addr
            return

        bar = self.trace_checker.barriers[addr]
        # Wake all waiting peers (other than self)
        for rtid in released_tids:
            if rtid != thread.tid:
                rth = self._threads.get(rtid)
                if rth is not None and rth.status == ThreadStatus.BLOCKED_BARRIER:
                    rth.status = ThreadStatus.READY
        _, is_serial = bar.released_gen.pop(thread.tid, (gen_tag, False))
        thread.barrier_wait_gen = -1
        thread.blocked_addr = 0
        self._record_witness(thread, frame, f"pthread_barrier_wait({bar.name}) passed", ins.span)
        self._set_reg(frame, ins.result, -1 if is_serial else 0)
        frame.pc += 1

    def _atomic_pointee_spec(self, ptr_op: IRValue) -> Tuple[int, bool]:
        if isinstance(ptr_op.ir_type, PointerType):
            pt = ptr_op.ir_type.pointee
            if isinstance(pt, AtomicType):
                pt = pt.value_type
            sz = self._type_byte_size(pt)
            signed = pt.is_signed() if isinstance(pt, IntType) else True
            return sz, signed
        return self.layout.int_size, True

    def _exec_atomic(self, thread: VMThread, frame: CallFrame, ins: IRInstruction) -> None:
        op = ins.opcode
        mo = ins.memory_order
        if op == IROpcode.FENCE:
            self.trace_checker.on_fence(thread.tid, mo)
            return

        obj_raw, obj_prov = self._eval_value(frame, ins.operands[0], thread, ins)
        obj_addr = int(obj_raw)
        sz, signed = self._atomic_pointee_spec(ins.operands[0])

        if op == IROpcode.ATOMIC_LOAD:
            val, vios = self.shadow_heap.read_int(
                obj_addr, sz, signed, thread.name, frame.func.name, ins.span, obj_prov
            )
            self._emit_memory_violations(vios, thread, frame, ins)
            self.trace_checker.on_atomic_load(thread.tid, obj_addr, mo)
            self._set_reg(frame, ins.result, val)
            return

        if op == IROpcode.ATOMIC_STORE:
            desired_raw, _ = self._eval_value(frame, ins.operands[1], thread, ins)
            vios = self.shadow_heap.write_int(
                obj_addr, int(desired_raw), sz, signed, thread.name, frame.func.name, ins.span, obj_prov
            )
            self._emit_memory_violations(vios, thread, frame, ins)
            self.trace_checker.on_atomic_store(thread.tid, obj_addr, mo)
            return

        if op == IROpcode.ATOMIC_RMW:
            arg_raw, _ = self._eval_value(frame, ins.operands[1], thread, ins)
            arg = int(arg_raw)
            old_val, vios = self.shadow_heap.read_int(
                obj_addr, sz, signed, thread.name, frame.func.name, ins.span, obj_prov
            )
            self._emit_memory_violations(vios, thread, frame, ins)
            rmw = ins.rmw_op or AtomicRMWOp.ADD
            if rmw == AtomicRMWOp.ADD:
                new_val = old_val + arg
            elif rmw == AtomicRMWOp.SUB:
                new_val = old_val - arg
            elif rmw == AtomicRMWOp.AND:
                new_val = old_val & arg
            elif rmw == AtomicRMWOp.OR:
                new_val = old_val | arg
            elif rmw == AtomicRMWOp.XOR:
                new_val = old_val ^ arg
            else:
                new_val = arg
            w_vios = self.shadow_heap.write_int(
                obj_addr, new_val, sz, signed, thread.name, frame.func.name, ins.span, obj_prov
            )
            self._emit_memory_violations(w_vios, thread, frame, ins)
            self.trace_checker.on_atomic_rmw(thread.tid, obj_addr, mo)
            self._set_reg(frame, ins.result, old_val)
            return

        if op == IROpcode.ATOMIC_CAS:
            exp_raw, exp_prov = self._eval_value(frame, ins.operands[1], thread, ins)
            des_raw, _ = self._eval_value(frame, ins.operands[2], thread, ins)
            exp_addr, desired = int(exp_raw), int(des_raw)
            cur_val, v1 = self.shadow_heap.read_int(
                obj_addr, sz, signed, thread.name, frame.func.name, ins.span, obj_prov
            )
            exp_val, v2 = self.shadow_heap.read_int(
                exp_addr, sz, signed, thread.name, frame.func.name, ins.span, exp_prov
            )
            self._emit_memory_violations([*v1, *v2], thread, frame, ins)
            r_tv = self.trace_checker.on_read(exp_addr, sz, thread.tid, frame.func.name, ins.span)
            self._emit_trace_violation(r_tv, thread, frame, ins)
            if cur_val == exp_val:
                w_vios = self.shadow_heap.write_int(
                    obj_addr, desired, sz, signed, thread.name, frame.func.name, ins.span, obj_prov
                )
                self._emit_memory_violations(w_vios, thread, frame, ins)
                self.trace_checker.on_atomic_rmw(thread.tid, obj_addr, mo)
                self._set_reg(frame, ins.result, True)
            else:
                w_vios = self.shadow_heap.write_int(
                    exp_addr, cur_val, sz, signed, thread.name, frame.func.name, ins.span, exp_prov
                )
                self._emit_memory_violations(w_vios, thread, frame, ins)
                w_tv = self.trace_checker.on_write(exp_addr, sz, thread.tid, frame.func.name, ins.span)
                self._emit_trace_violation(w_tv, thread, frame, ins)
                self.trace_checker.on_atomic_load(thread.tid, obj_addr, mo)
                self._set_reg(frame, ins.result, False)

    # ------------------------------------------------------------------
    # Deadlock & End-of-Run Finalization
    # ------------------------------------------------------------------

    def _handle_runtime_deadlock(self, blocked_threads: List[VMThread]) -> None:
        self._deadlocked = True
        wait_descriptions: List[str] = []
        lock_cycle: List[str] = []
        sec_spans: List[Tuple[str, SourceSpan]] = []
        primary_thread = blocked_threads[0]
        primary_frame = primary_thread.call_stack[-1] if primary_thread.call_stack else None
        primary_span = (
            primary_frame.func.blocks[primary_frame.cur_block].instructions[primary_frame.pc].span
            if (primary_frame and primary_frame.pc < len(primary_frame.func.blocks[primary_frame.cur_block].instructions))
            else None
        )

        for th in blocked_threads:
            span: Optional[SourceSpan] = None
            if th.call_stack:
                fr = th.call_stack[-1]
                blk = fr.func.blocks.get(fr.cur_block)
                if blk and fr.pc < len(blk.instructions):
                    span = blk.instructions[fr.pc].span
            if th.status in (ThreadStatus.BLOCKED_MUTEX, ThreadStatus.BLOCKED_COND_REACQUIRE):
                lname = self._sync_label(th.blocked_addr, "mutex")
                lock_cycle.append(lname)
                mu = self.trace_checker.mutexes.get(th.blocked_addr)
                owner = (
                    self._threads[mu.owner_tid].name
                    if (mu and mu.owner_tid is not None and mu.owner_tid in self._threads)
                    else "?"
                )
                desc = f"{th.name} waiting for mutex '{lname}' held by {owner}"
            elif th.status in (ThreadStatus.BLOCKED_RWLOCK_RD, ThreadStatus.BLOCKED_RWLOCK_WR):
                lname = self._sync_label(th.blocked_addr, "rwlock")
                lock_cycle.append(lname)
                desc = f"{th.name} waiting for rwlock '{lname}'"
            elif th.status == ThreadStatus.BLOCKED_JOIN:
                tgt = self._threads.get(th.blocked_target_tid)
                tname = tgt.name if tgt else f"t{th.blocked_target_tid}"
                desc = f"{th.name} waiting to join {tname}"
            elif th.status == ThreadStatus.BLOCKED_CONDVAR:
                cname = self._sync_label(th.blocked_addr, "cond")
                desc = f"{th.name} waiting on condvar '{cname}'"
            elif th.status == ThreadStatus.BLOCKED_SEM:
                sname = self._sync_label(th.blocked_addr, "sem")
                desc = f"{th.name} waiting on semaphore '{sname}'"
            else:
                bname = self._sync_label(th.blocked_addr, "barrier")
                desc = f"{th.name} waiting on barrier '{bname}'"

            wait_descriptions.append(desc)
            if span is not None:
                sec_spans.append((desc, span))

        # Avoid duplicate DEADLOCK_CYCLE if a SELF_DEADLOCK or RWLOCK_UPGRADE_DEADLOCK already explains a single-thread stall
        already_explained = any(
            d.category in (BugCategory.SELF_DEADLOCK, BugCategory.RWLOCK_UPGRADE_DEADLOCK)
            for d in self._diagnostics
        )
        if already_explained and len(blocked_threads) == 1:
            return

        msg = "Runtime deadlock detected across blocked threads: " + "; ".join(wait_descriptions)
        self._record_witness(
            primary_thread,
            primary_frame or CallFrame(self.module.defined_functions()[0], "entry"),  # type: ignore[union-attr]
            f"DEADLOCK: {msg}",
            primary_span,
        )
        self._diagnostics.append(
            Diagnostic(
                category=BugCategory.DEADLOCK_CYCLE,
                severity=BugSeverity.CRITICAL,
                confidence=Confidence.CONFIRMED,
                engine=EngineSource.DYNAMIC_VM,
                message=msg,
                function_name=primary_frame.func.name if primary_frame else "main",
                span=primary_span,
                secondary_spans=sec_spans,
                witness=list(self._witness),
                counterexample=self._build_counterexample(lock_cycle=lock_cycle),
                remediation="Enforce a consistent global lock order and ensure every wait condition has a live signaler.",
                metadata={"blocked_threads": wait_descriptions},
            )
        )

    def _finalize_checks(self) -> None:
        # 1. Check leaked (unjoined & non-detached) threads
        for tid, th in sorted(self._threads.items()):
            if tid == 0:
                continue
            if not th.detached and th.joined_by is None:
                msg = (
                    f"Thread '{th.name}' spawned in '{th.spawn_func}' was neither joined "
                    f"with pthread_join() nor detached with pthread_detach()"
                )
                self._diagnostics.append(
                    Diagnostic(
                        category=BugCategory.THREAD_LEAK,
                        severity=BugSeverity.MEDIUM,
                        confidence=Confidence.CONFIRMED,
                        engine=EngineSource.DYNAMIC_VM,
                        message=msg,
                        function_name=th.spawn_func,
                        span=th.spawn_span,
                        witness=list(self._witness),
                        counterexample=self._build_counterexample(),
                        remediation="Call pthread_join() or pthread_detach() for every spawned thread.",
                    )
                )

        # 2. Check locks still held by threads that never exited cleanly (e.g. main returned early)
        if self._halted:
            for tid, th in sorted(self._threads.items()):
                if th.status != ThreadStatus.EXITED:
                    exit_vios = self.trace_checker.on_thread_exit(tid, th.spawn_func if tid > 0 else "main", None)
                    for tv in exit_vios:
                        self._diagnostics.append(
                            tv.to_diagnostic(
                                witness=list(self._witness),
                                counterexample=self._build_counterexample(),
                            )
                        )

        # 3. Goodlock potential lock-order inversion cycles
        if self.config.enable_goodlock and not self._deadlocked:
            for gv in self.trace_checker.analyze_goodlock():
                self._diagnostics.append(
                    gv.to_diagnostic(
                        witness=list(self._witness),
                        counterexample=self._build_counterexample(lock_cycle=gv.lock_cycle),
                    )
                )

    def _finalize_heap_report(self) -> HeapLeakReport:
        active_roots: List[int] = []
        if not self._aborted_by_assume:
            # If deadlocked or aborted early while threads remain live, preserve active register roots
            for th in self._threads.values():
                if th.status != ThreadStatus.EXITED:
                    for fr in th.call_stack:
                        for rv in fr.regs.values():
                            if isinstance(rv, int) and rv >= 0x6000_0000_0000:
                                active_roots.append(rv)
        report = self.shadow_heap.analyze_leaks(active_root_values=active_roots)
        if not self._aborted_by_assume and not self._timed_out_steps:
            for leak_diag in report.diagnostics:
                leak_diag.counterexample = self._build_counterexample()
                if leak_diag.counterexample.leaked_bytes is None:
                    leak_diag.counterexample.leaked_bytes = leak_diag.metadata.get("leaked_bytes")
                self._diagnostics.append(leak_diag)
        return report
