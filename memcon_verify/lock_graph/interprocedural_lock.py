"""Context-sensitive and flow-sensitive interprocedural lock-state analyzer.

Computes a ``FunctionLockSummary`` for every defined function in an ``IRModule``
via bottom-up SCC traversal over the call graph with fixed-point iteration for
recursive call chains.  Handles:

- Lock wrapper functions (``lock_pair``, ``unlock_pair``, multi-level wrappers)
- Path-sensitive ``pthread_mutex_trylock`` / ``pthread_rwlock_try*`` branch polarity
- Interprocedural lock-acquisition epochs for atomicity-violation detection
- Early-return lock leaks, thread-exit lock leaks, unlock-without-lock,
  self-deadlocks, rwlock-upgrade deadlocks, destroy-while-held, and
  blocking-under-lock hazards
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

from ..core.source import SourceSpan
from ..core.types import LockKind
from ..frontend.ir import (
    IRConst,
    IRFunction,
    IRInstruction,
    IRModule,
    IROpcode,
    IRRegister,
    IRValue,
)
from ..frontend.ir_passes import LoopInfoPass, NaturalLoop
from ..frontend.points_to_prepass import PointsToResult
from .lock_model import (
    LockAcquisitionMode,
    PointerTargetResolver,
    ProgramPoint,
    SymbolicTarget,
    TargetOriginKind,
    TrylockPolarity,
    resolve_trylock_condition,
)


def _target_key(target: SymbolicTarget) -> str:
    """Stable symbolic key distinguishing dynamic array index expressions."""
    base = target.format_canonical(include_fn_in_param=True)
    if target.ssa_expr_tag:
        return f"{base}@{target.ssa_expr_tag}"
    return base


def _is_blocking_opcode(op: IROpcode) -> bool:
    return op in {
        IROpcode.THREAD_JOIN,
        IROpcode.SEM_WAIT,
        IROpcode.BARRIER_WAIT,
        IROpcode.COND_WAIT,
        IROpcode.MUTEX_LOCK,
        IROpcode.RWLOCK_RDLOCK,
        IROpcode.RWLOCK_WRLOCK,
        IROpcode.MALLOC,
        IROpcode.CALLOC,
        IROpcode.REALLOC,
        IROpcode.FREE,
    }


def _is_heavy_blocking_opcode(op: IROpcode) -> bool:
    return op in {IROpcode.THREAD_JOIN, IROpcode.SEM_WAIT, IROpcode.BARRIER_WAIT}


@dataclass(frozen=True)
class HeldLockEntry:
    """Tracks a currently held lock, its acquisition mode, and acquisition epoch."""

    target: SymbolicTarget
    mode: LockAcquisitionMode
    epoch: int
    acquire_span: Optional[SourceSpan] = None
    acquire_point: Optional[ProgramPoint] = None
    acquire_call_stack: Tuple[str, ...] = ()
    is_trylock: bool = False
    guard_hint: str = "unconditional"

    def with_mode(self, mode: LockAcquisitionMode) -> HeldLockEntry:
        if mode == self.mode:
            return self
        return HeldLockEntry(
            target=self.target,
            mode=mode,
            epoch=self.epoch,
            acquire_span=self.acquire_span,
            acquire_point=self.acquire_point,
            acquire_call_stack=self.acquire_call_stack,
            is_trylock=self.is_trylock,
            guard_hint=self.guard_hint,
        )

    def bind(
        self,
        callee_name: str,
        bindings: Dict[int, Tuple[SymbolicTarget, ...]],
        caller_fn: str,
        epoch_offset: int,
    ) -> List[HeldLockEntry]:
        bound_targets = self.target.substitute_params(callee_name, bindings)
        out: List[HeldLockEntry] = []
        for bt in bound_targets:
            out.append(
                HeldLockEntry(
                    target=bt,
                    mode=self.mode,
                    epoch=self.epoch + epoch_offset,
                    acquire_span=self.acquire_span,
                    acquire_point=self.acquire_point,
                    acquire_call_stack=(caller_fn,) + self.acquire_call_stack,
                    is_trylock=self.is_trylock,
                    guard_hint=self.guard_hint,
                )
            )
        return out


@dataclass(frozen=True)
class SymbolicLockRequirement:
    """Precondition or postcondition lock requirement on a function boundary."""

    target: SymbolicTarget
    mode: LockAcquisitionMode = LockAcquisitionMode.EXCLUSIVE
    span: Optional[SourceSpan] = None
    point: Optional[ProgramPoint] = None
    reason: str = ""
    is_trylock: bool = False
    inner_held: Tuple[SymbolicTarget, ...] = ()

    def bind(
        self,
        callee_name: str,
        bindings: Dict[int, Tuple[SymbolicTarget, ...]],
    ) -> List[SymbolicLockRequirement]:
        bound_inner: List[SymbolicTarget] = []
        for ih in self.inner_held:
            bound_inner.extend(ih.substitute_params(callee_name, bindings))
        return [
            SymbolicLockRequirement(
                target=bt,
                mode=self.mode,
                span=self.span,
                point=self.point,
                reason=self.reason,
                is_trylock=self.is_trylock,
                inner_held=tuple(bound_inner),
            )
            for bt in self.target.substitute_params(callee_name, bindings)
        ]


@dataclass(frozen=True)
class SymbolicLockEdge:
    """Intra- or inter-procedural lock-order dependency ``src -> dst``."""

    src: SymbolicTarget
    dst: SymbolicTarget
    held_mode: LockAcquisitionMode
    acquire_mode: LockAcquisitionMode
    gate_locks: Tuple[SymbolicTarget, ...] = ()
    source_span: Optional[SourceSpan] = None
    held_span: Optional[SourceSpan] = None
    call_stack: Tuple[str, ...] = ()
    is_trylock: bool = False
    guard_hint: str = "unconditional"
    held_point: Optional[ProgramPoint] = None
    acquire_point: Optional[ProgramPoint] = None
    root_point: Optional[ProgramPoint] = None


@dataclass(frozen=True)
class CondVarOpRecord:
    """Captured condition-variable operation together with enclosing lock/loop context."""

    op_kind: str  # "wait" | "signal" | "broadcast"
    condvar: SymbolicTarget
    mutex: Optional[SymbolicTarget]
    held_locks: Tuple[Tuple[SymbolicTarget, LockAcquisitionMode], ...]
    may_held_keys: FrozenSet[str]
    in_loop: bool
    span: Optional[SourceSpan]
    point: ProgramPoint
    call_stack: Tuple[str, ...] = ()


@dataclass(frozen=True)
class TrylockReturnRule:
    """Summarizes a helper function that returns a trylock status code."""

    lock_targets: Tuple[SymbolicTarget, ...]
    mode: LockAcquisitionMode
    succeeds_when_true: bool
    span: Optional[SourceSpan] = None


@dataclass(frozen=True)
class UnlockWithoutLockSite:
    target: SymbolicTarget
    span: Optional[SourceSpan]
    point: ProgramPoint
    call_stack: Tuple[str, ...] = ()
    is_double_unlock: bool = False
    is_partial_path: bool = False
    call_span: Optional[SourceSpan] = None


@dataclass(frozen=True)
class LockLeakSite:
    target: SymbolicTarget
    mode: LockAcquisitionMode
    acquire_span: Optional[SourceSpan]
    return_span: Optional[SourceSpan]
    return_point: ProgramPoint
    call_stack: Tuple[str, ...] = ()
    reason: str = "early_return"  # "early_return" | "thread_exit" | "main_return"


@dataclass(frozen=True)
class SelfDeadlockSite:
    target: SymbolicTarget
    held_mode: LockAcquisitionMode
    acquire_mode: LockAcquisitionMode
    held_span: Optional[SourceSpan]
    acquire_span: Optional[SourceSpan]
    point: ProgramPoint
    call_stack: Tuple[str, ...] = ()
    is_may_only: bool = False


@dataclass(frozen=True)
class RwlockUpgradeSite:
    target: SymbolicTarget
    held_span: Optional[SourceSpan]
    acquire_span: Optional[SourceSpan]
    point: ProgramPoint
    call_stack: Tuple[str, ...] = ()
    is_may_only: bool = False


@dataclass(frozen=True)
class DestroyWhileHeldSite:
    target: SymbolicTarget
    held_lock: SymbolicTarget
    destroy_kind: str  # "destroy" | "free"
    held_span: Optional[SourceSpan]
    destroy_span: Optional[SourceSpan]
    point: ProgramPoint
    call_stack: Tuple[str, ...] = ()


@dataclass(frozen=True)
class BlockingWithLockHeldSite:
    held_lock: SymbolicTarget
    held_mode: LockAcquisitionMode
    blocking_op: str
    held_span: Optional[SourceSpan]
    blocking_span: Optional[SourceSpan]
    point: ProgramPoint
    call_stack: Tuple[str, ...] = ()


@dataclass
class BlockLockState:
    """Flow-sensitive abstract state at a CFG point."""

    must_held: Dict[str, HeldLockEntry] = field(default_factory=dict)
    may_held: Dict[str, Set[LockAcquisitionMode]] = field(default_factory=dict)
    may_held_entries: Dict[str, HeldLockEntry] = field(default_factory=dict)
    internally_acquired: Set[str] = field(default_factory=set)
    internally_released: Set[str] = field(default_factory=set)
    released_before_acquire: List[SymbolicLockRequirement] = field(default_factory=list)
    acquired_order: List[HeldLockEntry] = field(default_factory=list)
    atomic_depth: int = 0

    def clone(self) -> BlockLockState:
        return BlockLockState(
            must_held=dict(self.must_held),
            may_held={k: set(v) for k, v in self.may_held.items()},
            may_held_entries=dict(self.may_held_entries),
            internally_acquired=set(self.internally_acquired),
            internally_released=set(self.internally_released),
            released_before_acquire=list(self.released_before_acquire),
            acquired_order=list(self.acquired_order),
            atomic_depth=self.atomic_depth,
        )

    def copy_key_signature(self) -> Tuple[Any, ...]:
        must_sig = tuple(
            sorted((k, v.mode.value, v.is_trylock) for k, v in self.must_held.items())
        )
        may_sig = tuple(
            sorted((k, tuple(sorted(m.value for m in v))) for k, v in self.may_held.items())
        )
        rel_sig = tuple(sorted(_target_key(r.target) for r in self.released_before_acquire))
        return (must_sig, may_sig, rel_sig, self.atomic_depth)


@dataclass
class FunctionLockSummary:
    """Complete interprocedural concurrency and lock-behavior summary for one function."""

    function_name: str
    is_entry_or_thread: bool = False
    required_held: Tuple[SymbolicLockRequirement, ...] = ()
    required_unheld: Tuple[SymbolicLockRequirement, ...] = ()
    acquired_and_kept: Tuple[SymbolicLockRequirement, ...] = ()
    released: Tuple[SymbolicLockRequirement, ...] = ()
    internal_lock_edges: Tuple[SymbolicLockEdge, ...] = ()
    net_lock_delta: Dict[str, int] = field(default_factory=dict)
    condvar_ops: Tuple[CondVarOpRecord, ...] = ()
    unlock_without_lock_sites: Tuple[UnlockWithoutLockSite, ...] = ()
    lock_leaks_on_return: Tuple[LockLeakSite, ...] = ()
    self_deadlock_sites: Tuple[SelfDeadlockSite, ...] = ()
    rwlock_upgrade_sites: Tuple[RwlockUpgradeSite, ...] = ()
    destroy_while_held_sites: Tuple[DestroyWhileHeldSite, ...] = ()
    blocking_with_lock_held_sites: Tuple[BlockingWithLockHeldSite, ...] = ()
    trylock_return_rules: Tuple[TrylockReturnRule, ...] = ()
    has_blocking_calls: bool = False
    blocking_call_ops: Tuple[Tuple[str, Optional[SourceSpan]], ...] = ()
    # Maps (block_label, instr_index) -> (must_held_map, may_held_keys, atomic_depth, entry_released_keys)
    point_locksets: Dict[
        Tuple[str, int],
        Tuple[Dict[str, HeldLockEntry], FrozenSet[str], int, FrozenSet[str]],
    ] = field(default_factory=dict)

    def summary_signature(self) -> Tuple[Any, ...]:
        return (
            tuple(sorted(_target_key(r.target) for r in self.required_held)),
            tuple(sorted(_target_key(r.target) for r in self.required_unheld)),
            tuple(sorted(_target_key(r.target) for r in self.acquired_and_kept)),
            tuple(sorted(_target_key(r.target) for r in self.released)),
            len(self.internal_lock_edges),
            tuple(sorted(self.net_lock_delta.items())),
            len(self.trylock_return_rules),
            self.has_blocking_calls,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "function": self.function_name,
            "is_entry_or_thread": self.is_entry_or_thread,
            "required_held": [r.target.format_canonical(True) for r in self.required_held],
            "required_unheld": [r.target.format_canonical(True) for r in self.required_unheld],
            "acquired_and_kept": [r.target.format_canonical(True) for r in self.acquired_and_kept],
            "released": [r.target.format_canonical(True) for r in self.released],
            "internal_lock_edges": [
                (e.src.format_canonical(True), e.dst.format_canonical(True), e.acquire_mode.value)
                for e in self.internal_lock_edges
            ],
            "net_lock_delta": dict(self.net_lock_delta),
            "condvar_ops": len(self.condvar_ops),
            "unlock_without_lock_count": len(self.unlock_without_lock_sites),
            "lock_leak_count": len(self.lock_leaks_on_return),
            "self_deadlock_count": len(self.self_deadlock_sites),
            "rwlock_upgrade_count": len(self.rwlock_upgrade_sites),
        }


@dataclass
class _FnCollector:
    """Mutable accumulator populated during final pass over a function after fixpoint."""

    edges: List[SymbolicLockEdge] = field(default_factory=list)
    condvar_ops: List[CondVarOpRecord] = field(default_factory=list)
    unlock_without_lock: List[UnlockWithoutLockSite] = field(default_factory=list)
    lock_leaks: List[LockLeakSite] = field(default_factory=list)
    self_deadlocks: List[SelfDeadlockSite] = field(default_factory=list)
    rwlock_upgrades: List[RwlockUpgradeSite] = field(default_factory=list)
    destroy_while_held: List[DestroyWhileHeldSite] = field(default_factory=list)
    blocking_with_lock: List[BlockingWithLockHeldSite] = field(default_factory=list)
    required_unheld: List[SymbolicLockRequirement] = field(default_factory=list)
    entry_released: List[SymbolicLockRequirement] = field(default_factory=list)
    entry_cond_wait_locks: List[SymbolicLockRequirement] = field(default_factory=list)
    return_states: List[Tuple[str, Optional[SourceSpan], Optional[IRValue], BlockLockState]] = field(
        default_factory=list
    )
    blocking_ops: List[Tuple[str, Optional[SourceSpan]]] = field(default_factory=list)
    point_locksets: Dict[
        Tuple[str, int], Tuple[Dict[str, HeldLockEntry], FrozenSet[str], int, FrozenSet[str]]
    ] = field(default_factory=dict)


class InterproceduralLockAnalyzer:
    """Bottom-up context-sensitive & flow-sensitive lock summary analyzer."""

    def __init__(
        self,
        module: IRModule,
        points_to: PointsToResult,
        resolver: Optional[PointerTargetResolver] = None,
    ) -> None:
        self.module = module
        self.points_to = points_to
        self.resolver = resolver or PointerTargetResolver(module, points_to)
        self.summaries: Dict[str, FunctionLockSummary] = {}
        self._loop_blocks: Dict[str, Set[str]] = {}
        self._epoch_counter = 1

    def _next_epoch(self) -> int:
        val = self._epoch_counter
        self._epoch_counter += 1
        return val

    def analyze_all(self) -> Dict[str, FunctionLockSummary]:
        """Compute ``FunctionLockSummary`` for every defined function in ``module``."""
        self.module.rebuild_call_graph()
        self._loop_blocks.clear()
        for fn in self.module.defined_functions():
            loops: List[NaturalLoop] = LoopInfoPass.analyze_function(fn)
            blk_set: Set[str] = set()
            for lp in loops:
                blk_set.update(lp.body)
            self._loop_blocks[fn.name] = blk_set

        # Tarjan SCC returns reverse topological order (callees before callers)
        sccs = self.module.call_graph.tarjan_scc()
        for scc in sccs:
            defined = [
                self.module.functions[name]
                for name in scc
                if name in self.module.functions and not self.module.functions[name].is_declaration
            ]
            if not defined:
                continue
            is_recursive = len(defined) > 1 or (
                len(defined) == 1
                and self.module.call_graph.has_edge(defined[0].name, defined[0].name)
            )
            max_iters = 6 if is_recursive else 1
            for _ in range(max_iters):
                changed = False
                for fn in defined:
                    prev = self.summaries.get(fn.name)
                    new_sum = self._analyze_function(fn)
                    self.summaries[fn.name] = new_sum
                    if prev is None or prev.summary_signature() != new_sum.summary_signature():
                        changed = True
                if not changed:
                    break
        return self.summaries

    def _analyze_function(self, fn: IRFunction) -> FunctionLockSummary:
        fn.rebuild_cfg_edges()
        cfg = fn.to_cfg_graph()
        rpo = cfg.reverse_postorder(fn.entry_block)
        reachable = set(rpo)
        def_map = fn.def_map()
        trylock_regs = self._collect_trylock_regs(fn)
        is_entry = fn.name == "main" or fn.is_thread_entry

        in_states: Dict[str, BlockLockState] = {}
        out_states: Dict[str, BlockLockState] = {}
        edge_overrides: Dict[Tuple[str, str], List[TrylockPolarity]] = {}

        # Iterative chaotic fixpoint over RPO
        changed = True
        iters = 0
        while changed and iters < 40:
            changed = False
            iters += 1
            for blk_lbl in rpo:
                blk = fn.blocks[blk_lbl]
                if blk_lbl == fn.entry_block:
                    init_state = BlockLockState()
                else:
                    pred_outs: List[Tuple[str, BlockLockState]] = []
                    for p in blk.predecessors:
                        if p in out_states and p in reachable:
                            st = out_states[p].clone()
                            self._apply_edge_refinements(
                                fn, p, blk_lbl, st, edge_overrides.get((p, blk_lbl), ())
                            )
                            pred_outs.append((p, st))
                    if not pred_outs:
                        init_state = BlockLockState()
                    else:
                        init_state = self._join_block_states(
                            [st for _, st in pred_outs],
                            fn,
                            blk_lbl,
                            pred_outs,
                        )

                in_states[blk_lbl] = init_state
                cur_state = init_state.clone()
                self._transfer_block(
                    fn,
                    blk_lbl,
                    cur_state,
                    def_map,
                    trylock_regs,
                    edge_overrides,
                    collector=None,
                )
                prev_out = out_states.get(blk_lbl)
                if prev_out is None or prev_out.copy_key_signature() != cur_state.copy_key_signature():
                    out_states[blk_lbl] = cur_state
                    changed = True

        # Final collection pass with converged block entry states
        collector = _FnCollector()
        for blk_lbl in rpo:
            st = in_states.get(blk_lbl, BlockLockState()).clone()
            self._transfer_block(
                fn,
                blk_lbl,
                st,
                def_map,
                trylock_regs,
                edge_overrides,
                collector=collector,
            )

        return self._build_summary(fn, is_entry, trylock_regs, def_map, collector)

    def _collect_trylock_regs(self, fn: IRFunction) -> Dict[IRRegister, TrylockPolarity]:
        """Collect all registers produced by trylock intrinsics or trylock wrappers."""
        regs: Dict[IRRegister, TrylockPolarity] = {}
        for _, ins in fn.all_instructions():
            if ins.result is None:
                continue
            if ins.opcode in (
                IROpcode.MUTEX_TRYLOCK,
                IROpcode.RWLOCK_TRYRDLOCK,
                IROpcode.RWLOCK_TRYWRLOCK,
            ):
                if ins.operands:
                    mode = (
                        LockAcquisitionMode.SHARED_READ
                        if ins.opcode == IROpcode.RWLOCK_TRYRDLOCK
                        else LockAcquisitionMode.EXCLUSIVE
                    )
                    default_lk = (
                        LockKind.RWLOCK
                        if ins.opcode in (IROpcode.RWLOCK_TRYRDLOCK, IROpcode.RWLOCK_TRYWRLOCK)
                        else LockKind.MUTEX
                    )
                    targets = self.resolver.resolve(fn.name, ins.operands[0], default_lk)
                    regs[ins.result] = TrylockPolarity(
                        lock_targets=targets,
                        mode=mode,
                        succeeds_when_true=False,
                        trylock_span=ins.span,
                        trylock_instr_id=ins.instr_id,
                    )
            elif ins.opcode == IROpcode.CALL and ins.callee_name:
                callee_sum = self.summaries.get(ins.callee_name)
                if callee_sum and callee_sum.trylock_return_rules:
                    rule = callee_sum.trylock_return_rules[0]
                    bindings = self._call_bindings(fn.name, ins)
                    bound: List[SymbolicTarget] = []
                    for lt in rule.lock_targets:
                        bound.extend(lt.substitute_params(ins.callee_name, bindings))
                    regs[ins.result] = TrylockPolarity(
                        lock_targets=tuple(bound),
                        mode=rule.mode,
                        succeeds_when_true=rule.succeeds_when_true,
                        trylock_span=ins.span,
                        trylock_instr_id=ins.instr_id,
                    )
        return regs

    def _apply_edge_refinements(
        self,
        fn: IRFunction,
        pred_lbl: str,
        succ_lbl: str,
        state: BlockLockState,
        pols: Iterable[TrylockPolarity],
    ) -> None:
        for pol in pols:
            for tgt in pol.lock_targets:
                key = _target_key(tgt)
                entry = HeldLockEntry(
                    target=tgt,
                    mode=pol.mode,
                    epoch=pol.trylock_instr_id or (self._epoch_counter),
                    acquire_span=pol.trylock_span,
                    acquire_point=ProgramPoint(fn.name, pred_lbl, 0),
                    acquire_call_stack=(fn.name,),
                    is_trylock=True,
                    guard_hint="trylock_success",
                )
                state.must_held[key] = entry
                state.may_held.setdefault(key, set()).add(pol.mode)
                state.may_held_entries.setdefault(key, entry)
                state.internally_acquired.add(key)
                if key not in {_target_key(x.target) for x in state.acquired_order}:
                    state.acquired_order.append(entry)

    def _join_block_states(
        self,
        states: List[BlockLockState],
        fn: IRFunction,
        blk_lbl: str,
        pred_outs: List[Tuple[str, BlockLockState]],
    ) -> BlockLockState:
        """Meet (must) and Join (may) across CFG predecessor outgoing states."""
        # Handle short-circuit `&&` / `||` phi filtering: if block ends with COND_BR on a PHI
        # and a predecessor passed constant False into PHI, that's handled on outgoing edges;
        # here at block entry, standard intersection for must_held and union for may_held:
        res = BlockLockState()
        common_keys = set(states[0].must_held.keys())
        for st in states[1:]:
            common_keys &= set(st.must_held.keys())

        for key in sorted(common_keys):
            entries = [st.must_held[key] for st in states]
            joined_mode = entries[0].mode
            for e in entries[1:]:
                joined_mode = joined_mode.join(e.mode)
            res.must_held[key] = entries[0].with_mode(joined_mode)

        for st in states:
            for key, modes in st.may_held.items():
                res.may_held.setdefault(key, set()).update(modes)
            for key, entry in st.may_held_entries.items():
                res.may_held_entries.setdefault(key, entry)
            res.internally_acquired.update(st.internally_acquired)
            res.internally_released.update(st.internally_released)

        # Preserve order of locks that remain must-held across predecessors
        seen_order: Set[str] = set()
        for entry in states[0].acquired_order:
            k = _target_key(entry.target)
            if k in res.must_held and k not in seen_order:
                seen_order.add(k)
                res.acquired_order.append(res.must_held[k])

        # Intersect entry-released requirements if required on all predecessors,
        # or retain union for callee precondition safety
        seen_rel: Set[str] = set()
        for st in states:
            for req in st.released_before_acquire:
                rk = _target_key(req.target)
                if rk not in seen_rel:
                    seen_rel.add(rk)
                    res.released_before_acquire.append(req)

        res.atomic_depth = min(st.atomic_depth for st in states)
        return res

    def _transfer_block(
        self,
        fn: IRFunction,
        blk_lbl: str,
        state: BlockLockState,
        def_map: Dict[IRRegister, Tuple[str, IRInstruction]],
        trylock_regs: Dict[IRRegister, TrylockPolarity],
        edge_overrides: Dict[Tuple[str, str], List[TrylockPolarity]],
        collector: Optional[_FnCollector],
    ) -> None:
        blk = fn.blocks[blk_lbl]
        in_loop = blk_lbl in self._loop_blocks.get(fn.name, set())

        for idx, ins in enumerate(blk.instructions):
            pt = ProgramPoint(fn.name, blk_lbl, idx, ins.instr_id)
            if collector is not None:
                entry_rel_keys = frozenset(
                    _target_key(r.target)
                    for r in state.released_before_acquire
                    if _target_key(r.target) not in state.must_held
                )
                collector.point_locksets[(blk_lbl, idx)] = (
                    dict(state.must_held),
                    frozenset(state.may_held.keys()),
                    state.atomic_depth,
                    entry_rel_keys,
                )

            if ins.opcode == IROpcode.ATOMIC_BEGIN:
                state.atomic_depth += 1
                continue
            if ins.opcode == IROpcode.ATOMIC_END:
                state.atomic_depth = max(0, state.atomic_depth - 1)
                continue

            if ins.opcode in (
                IROpcode.MUTEX_LOCK,
                IROpcode.RWLOCK_RDLOCK,
                IROpcode.RWLOCK_WRLOCK,
            ):
                self._handle_acquire(fn, ins, pt, state, collector, is_trylock=False)
                continue

            if ins.opcode in (
                IROpcode.MUTEX_TRYLOCK,
                IROpcode.RWLOCK_TRYRDLOCK,
                IROpcode.RWLOCK_TRYWRLOCK,
            ):
                # Non-blocking attempt: record hierarchy/check upgrade only, do not mutate must_held yet
                # (branch refinement activates lock on success edge!)
                self._handle_trylock_probe(fn, ins, pt, state, collector)
                continue

            if ins.opcode in (IROpcode.MUTEX_UNLOCK, IROpcode.RWLOCK_UNLOCK):
                self._handle_release(fn, ins, pt, state, collector)
                continue

            if ins.opcode in (IROpcode.MUTEX_DESTROY, IROpcode.FREE):
                self._handle_destroy_or_free(fn, ins, pt, state, collector)
                # Note: free/destroy on spinlock also checks blocking-with-spinlock
                if ins.opcode == IROpcode.FREE:
                    self._check_blocking_under_lock(fn, ins, pt, state, collector, "free")
                continue

            if ins.opcode in (
                IROpcode.MALLOC,
                IROpcode.CALLOC,
                IROpcode.REALLOC,
                IROpcode.THREAD_JOIN,
                IROpcode.SEM_WAIT,
                IROpcode.BARRIER_WAIT,
            ):
                self._check_blocking_under_lock(fn, ins, pt, state, collector, ins.opcode.value)
                continue

            if ins.opcode in (IROpcode.COND_WAIT, IROpcode.COND_SIGNAL, IROpcode.COND_BROADCAST):
                self._handle_condvar(fn, ins, pt, in_loop, state, collector)
                continue

            if ins.opcode == IROpcode.CALL and ins.callee_name:
                self._handle_call(
                    fn, ins, pt, in_loop, state, collector, trylock_regs, edge_overrides
                )
                continue

            if ins.opcode == IROpcode.COND_BR and len(ins.targets) >= 2 and ins.operands:
                self._evaluate_cond_br(
                    fn, blk_lbl, ins, state, def_map, trylock_regs, edge_overrides
                )
                continue

            if ins.opcode in (IROpcode.RET, IROpcode.THREAD_EXIT):
                if collector is not None:
                    ret_val = ins.operands[0] if ins.operands else None
                    collector.return_states.append(
                        (
                            "thread_exit" if ins.opcode == IROpcode.THREAD_EXIT else "ret",
                            ins.span,
                            ret_val,
                            state.clone(),
                        )
                    )

    def _acquire_mode_for_opcode(self, op: IROpcode) -> Tuple[LockAcquisitionMode, LockKind]:
        if op in (IROpcode.RWLOCK_RDLOCK, IROpcode.RWLOCK_TRYRDLOCK):
            return (LockAcquisitionMode.SHARED_READ, LockKind.RWLOCK)
        if op in (IROpcode.RWLOCK_WRLOCK, IROpcode.RWLOCK_TRYWRLOCK):
            return (LockAcquisitionMode.EXCLUSIVE, LockKind.RWLOCK)
        return (LockAcquisitionMode.EXCLUSIVE, LockKind.MUTEX)

    def _handle_acquire(
        self,
        fn: IRFunction,
        ins: IRInstruction,
        pt: ProgramPoint,
        state: BlockLockState,
        collector: Optional[_FnCollector],
        is_trylock: bool,
    ) -> None:
        if not ins.operands:
            return
        mode, default_lk = self._acquire_mode_for_opcode(ins.opcode)
        targets = self.resolver.resolve(fn.name, ins.operands[0], default_lk)
        if not targets:
            return

        # Spinlock/blocking check: acquiring another blocking lock while holding spinlock
        self._check_blocking_under_lock(fn, ins, pt, state, collector, ins.opcode.value)

        for tgt in targets:
            tkey = _target_key(tgt)
            is_recursive = tgt.lock_kind == LockKind.RECURSIVE_MUTEX

            # Check self-deadlock / rwlock upgrade against must_held or may_held
            existing_must = state.must_held.get(tkey)
            if existing_must is not None and not is_recursive:
                self._check_reacquire_conflict(
                    fn, ins, pt, tgt, mode, {existing_must.mode}, existing_must, False, collector
                )
            elif tkey in state.may_held and not is_recursive:
                prev_entry = state.may_held_entries.get(tkey)
                if prev_entry is not None:
                    self._check_reacquire_conflict(
                        fn, ins, pt, tgt, mode, state.may_held[tkey], prev_entry, True, collector
                    )

            # Record required_unheld precondition if not previously released in fn
            if collector is not None and tkey not in state.internally_released and not is_recursive:
                inner_excl = tuple(
                    e.target
                    for k, e in state.must_held.items()
                    if k != tkey and e.mode == LockAcquisitionMode.EXCLUSIVE and e.target.is_singleton
                )
                collector.required_unheld.append(
                    SymbolicLockRequirement(
                        target=tgt,
                        mode=mode,
                        span=ins.span,
                        point=pt,
                        reason="acquire",
                        inner_held=inner_excl,
                    )
                )

            # Record internal lock-order edges from all currently held locks -> tgt
            if collector is not None:
                self._emit_internal_edges(fn, state, tgt, mode, ins.span, pt, is_trylock, collector)

            # Update held locksets
            entry = HeldLockEntry(
                target=tgt,
                mode=mode,
                epoch=ins.instr_id,
                acquire_span=ins.span,
                acquire_point=pt,
                acquire_call_stack=(fn.name,),
                is_trylock=is_trylock,
            )
            if len(targets) == 1:
                state.must_held[tkey] = entry
            state.may_held.setdefault(tkey, set()).add(mode)
            state.may_held_entries.setdefault(tkey, entry)
            state.internally_acquired.add(tkey)
            state.acquired_order.append(entry)

    def _handle_trylock_probe(
        self,
        fn: IRFunction,
        ins: IRInstruction,
        pt: ProgramPoint,
        state: BlockLockState,
        collector: Optional[_FnCollector],
    ) -> None:
        if not ins.operands or collector is None:
            return
        mode, default_lk = self._acquire_mode_for_opcode(ins.opcode)
        targets = self.resolver.resolve(fn.name, ins.operands[0], default_lk)
        for tgt in targets:
            self._emit_internal_edges(
                fn,
                state,
                tgt,
                mode,
                ins.span,
                pt,
                is_trylock=True,
                collector=collector,
                guard_hint="trylock_probe",
            )

    def _emit_internal_edges(
        self,
        fn: IRFunction,
        state: BlockLockState,
        dst: SymbolicTarget,
        dst_mode: LockAcquisitionMode,
        dst_span: Optional[SourceSpan],
        dst_pt: ProgramPoint,
        is_trylock: bool,
        collector: _FnCollector,
        guard_hint: str = "unconditional",
        extra_gates: Tuple[SymbolicTarget, ...] = (),
    ) -> None:
        dst_key = _target_key(dst)
        # Emit from must_held entries (with exact gate locks)
        must_keys = set(state.must_held.keys())
        for src_key, src_entry in state.must_held.items():
            if src_key == dst_key and self._same_runtime_target(src_entry.target, dst):
                continue
            gates_list: List[SymbolicTarget] = [
                e.target
                for k, e in state.must_held.items()
                if k != src_key
                and k != dst_key
                and e.mode == LockAcquisitionMode.EXCLUSIVE
                and (e.target.is_singleton or e.target.origin_kind == TargetOriginKind.PARAM)
            ]
            for eg in extra_gates:
                eg_k = _target_key(eg)
                if (
                    eg_k != src_key
                    and eg_k != dst_key
                    and (eg.is_singleton or eg.origin_kind == TargetOriginKind.PARAM)
                ):
                    gates_list.append(eg)
            collector.edges.append(
                SymbolicLockEdge(
                    src=src_entry.target,
                    dst=dst,
                    held_mode=src_entry.mode,
                    acquire_mode=dst_mode,
                    gate_locks=tuple(gates_list),
                    source_span=dst_span,
                    held_span=src_entry.acquire_span,
                    call_stack=(fn.name,),
                    is_trylock=is_trylock,
                    guard_hint=guard_hint,
                    held_point=src_entry.acquire_point,
                    acquire_point=dst_pt,
                    root_point=dst_pt,
                )
            )
        # Also include may-held locks not already in must_held (e.g., conditional locks)
        for may_key, modes in state.may_held.items():
            if may_key in must_keys:
                continue
            may_entry = state.may_held_entries.get(may_key)
            if may_entry is None:
                continue
            if may_key == dst_key and self._same_runtime_target(may_entry.target, dst):
                continue
            held_mode = (
                LockAcquisitionMode.EXCLUSIVE
                if LockAcquisitionMode.EXCLUSIVE in modes
                else LockAcquisitionMode.SHARED_READ
            )
            gates = tuple(
                e.target
                for k, e in state.must_held.items()
                if k != dst_key
                and e.mode == LockAcquisitionMode.EXCLUSIVE
                and (e.target.is_singleton or e.target.origin_kind == TargetOriginKind.PARAM)
            )
            collector.edges.append(
                SymbolicLockEdge(
                    src=may_entry.target,
                    dst=dst,
                    held_mode=held_mode,
                    acquire_mode=dst_mode,
                    gate_locks=gates,
                    source_span=dst_span,
                    held_span=may_entry.acquire_span,
                    call_stack=(fn.name,),
                    is_trylock=is_trylock,
                    guard_hint="may_held_branch",
                    held_point=may_entry.acquire_point,
                    acquire_point=dst_pt,
                    root_point=dst_pt,
                )
            )

    def _handle_release(
        self,
        fn: IRFunction,
        ins: IRInstruction,
        pt: ProgramPoint,
        state: BlockLockState,
        collector: Optional[_FnCollector],
    ) -> None:
        if not ins.operands:
            return
        default_lk = LockKind.RWLOCK if ins.opcode == IROpcode.RWLOCK_UNLOCK else LockKind.MUTEX
        targets = self.resolver.resolve(fn.name, ins.operands[0], default_lk)
        if not targets:
            return

        for tgt in targets:
            tkey = _target_key(tgt)
            if tkey in state.must_held:
                del state.must_held[tkey]
                state.may_held.pop(tkey, None)
                state.may_held_entries.pop(tkey, None)
                state.internally_released.add(tkey)
                state.acquired_order = [
                    e for e in state.acquired_order if _target_key(e.target) != tkey
                ]
            elif tkey in state.may_held:
                # Partial-path unlock: lock was held on some paths reaching here, not all!
                state.may_held.pop(tkey, None)
                state.may_held_entries.pop(tkey, None)
                state.internally_released.add(tkey)
                if collector is not None:
                    collector.unlock_without_lock.append(
                        UnlockWithoutLockSite(
                            target=tgt,
                            span=ins.span,
                            point=pt,
                            call_stack=(fn.name,),
                            is_double_unlock=False,
                            is_partial_path=True,
                        )
                    )
            else:
                # Not held on any path in this function!
                already_rel = tkey in state.internally_released or any(
                    _target_key(r.target) == tkey for r in state.released_before_acquire
                )
                if already_rel or fn.name == "main" or fn.is_thread_entry:
                    if collector is not None:
                        collector.unlock_without_lock.append(
                            UnlockWithoutLockSite(
                                target=tgt,
                                span=ins.span,
                                point=pt,
                                call_stack=(fn.name,),
                                is_double_unlock=already_rel,
                                is_partial_path=False,
                            )
                        )
                else:
                    # Could be an intentional unlock wrapper (e.g. `unlock_pair`)!
                    req = SymbolicLockRequirement(
                        target=tgt,
                        mode=LockAcquisitionMode.EXCLUSIVE,
                        span=ins.span,
                        point=pt,
                        reason="unlock",
                    )
                    state.released_before_acquire.append(req)
                    state.internally_released.add(tkey)
                    if collector is not None:
                        collector.entry_released.append(req)

    def _handle_destroy_or_free(
        self,
        fn: IRFunction,
        ins: IRInstruction,
        pt: ProgramPoint,
        state: BlockLockState,
        collector: Optional[_FnCollector],
    ) -> None:
        if not ins.operands or collector is None:
            return
        targets = self.resolver.resolve(fn.name, ins.operands[0], None)
        dkind = "destroy" if ins.opcode == IROpcode.MUTEX_DESTROY else "free"
        for tgt in targets:
            tkey = _target_key(tgt)
            base_key = tgt.base_object_key()
            combined_entries = list(state.must_held.items()) + [
                (mk, me) for mk, me in state.may_held_entries.items() if mk not in state.must_held
            ]
            for held_key, held_entry in combined_entries:
                if held_key == tkey or (
                    dkind == "free" and held_entry.target.base_object_key() == base_key
                ):
                    collector.destroy_while_held.append(
                        DestroyWhileHeldSite(
                            target=tgt,
                            held_lock=held_entry.target,
                            destroy_kind=dkind,
                            held_span=held_entry.acquire_span,
                            destroy_span=ins.span,
                            point=pt,
                            call_stack=(fn.name,),
                        )
                    )

    def _check_reacquire_conflict(
        self,
        fn: IRFunction,
        ins: IRInstruction,
        pt: ProgramPoint,
        tgt: SymbolicTarget,
        mode: LockAcquisitionMode,
        prev_modes: Set[LockAcquisitionMode],
        prev_entry: HeldLockEntry,
        is_may_only: bool,
        collector: Optional[_FnCollector],
    ) -> None:
        if collector is None or not self._same_runtime_target(prev_entry.target, tgt):
            return
        if (
            LockAcquisitionMode.SHARED_READ in prev_modes
            and mode == LockAcquisitionMode.EXCLUSIVE
            and tgt.lock_kind == LockKind.RWLOCK
        ):
            collector.rwlock_upgrades.append(
                RwlockUpgradeSite(
                    target=tgt,
                    held_span=prev_entry.acquire_span,
                    acquire_span=ins.span,
                    point=pt,
                    call_stack=(fn.name,),
                    is_may_only=is_may_only,
                )
            )
        elif any(m.conflicts_with(mode) for m in prev_modes):
            collector.self_deadlocks.append(
                SelfDeadlockSite(
                    target=tgt,
                    held_mode=prev_entry.mode,
                    acquire_mode=mode,
                    held_span=prev_entry.acquire_span,
                    acquire_span=ins.span,
                    point=pt,
                    call_stack=(fn.name,),
                    is_may_only=is_may_only,
                )
            )

    def _check_blocking_under_lock(
        self,
        fn: IRFunction,
        ins: IRInstruction,
        pt: ProgramPoint,
        state: BlockLockState,
        collector: Optional[_FnCollector],
        op_label: str,
    ) -> None:
        if collector is None:
            return
        collector.blocking_ops.append((op_label, ins.span))
        for held_entry in state.must_held.values():
            is_spin = held_entry.target.lock_kind == LockKind.SPINLOCK
            if is_spin or _is_heavy_blocking_opcode(ins.opcode):
                collector.blocking_with_lock.append(
                    BlockingWithLockHeldSite(
                        held_lock=held_entry.target,
                        held_mode=held_entry.mode,
                        blocking_op=op_label,
                        held_span=held_entry.acquire_span,
                        blocking_span=ins.span,
                        point=pt,
                        call_stack=(fn.name,),
                    )
                )

    def _handle_condvar(
        self,
        fn: IRFunction,
        ins: IRInstruction,
        pt: ProgramPoint,
        in_loop: bool,
        state: BlockLockState,
        collector: Optional[_FnCollector],
    ) -> None:
        if collector is None or not ins.operands:
            return
        cvs = self.resolver.resolve(fn.name, ins.operands[0], None)
        if not cvs:
            return
        held_pairs = tuple((e.target, e.mode) for e in state.must_held.values())
        may_keys = frozenset(state.may_held.keys())

        if ins.opcode == IROpcode.COND_WAIT:
            mus = (
                self.resolver.resolve(fn.name, ins.operands[1], LockKind.MUTEX)
                if len(ins.operands) >= 2
                else ()
            )
            mu_tgt = mus[0] if mus else None
            mu_key = _target_key(mu_tgt) if mu_tgt is not None else ""

            # Check if an extra lock OTHER than the associated mutex is held across cond_wait
            for hk, held_entry in state.must_held.items():
                if hk != mu_key:
                    collector.blocking_with_lock.append(
                        BlockingWithLockHeldSite(
                            held_lock=held_entry.target,
                            held_mode=held_entry.mode,
                            blocking_op="pthread_cond_wait",
                            held_span=held_entry.acquire_span,
                            blocking_span=ins.span,
                            point=pt,
                            call_stack=(fn.name,),
                        )
                    )

            if mu_tgt is not None and mu_key not in state.must_held:
                if mu_key not in state.may_held and not (fn.name == "main" or fn.is_thread_entry):
                    collector.entry_cond_wait_locks.append(
                        SymbolicLockRequirement(
                            target=mu_tgt,
                            mode=LockAcquisitionMode.EXCLUSIVE,
                            span=ins.span,
                            point=pt,
                            reason="cond_wait",
                        )
                    )

            for cv in cvs:
                collector.condvar_ops.append(
                    CondVarOpRecord(
                        op_kind="wait",
                        condvar=cv,
                        mutex=mu_tgt,
                        held_locks=held_pairs,
                        may_held_keys=may_keys,
                        in_loop=in_loop,
                        span=ins.span,
                        point=pt,
                        call_stack=(fn.name,),
                    )
                )
        else:
            op_kind = "signal" if ins.opcode == IROpcode.COND_SIGNAL else "broadcast"
            for cv in cvs:
                collector.condvar_ops.append(
                    CondVarOpRecord(
                        op_kind=op_kind,
                        condvar=cv,
                        mutex=None,
                        held_locks=held_pairs,
                        may_held_keys=may_keys,
                        in_loop=in_loop,
                        span=ins.span,
                        point=pt,
                        call_stack=(fn.name,),
                    )
                )

    def _call_bindings(
        self,
        caller_name: str,
        ins: IRInstruction,
    ) -> Dict[int, Tuple[SymbolicTarget, ...]]:
        bindings: Dict[int, Tuple[SymbolicTarget, ...]] = {}
        for idx, arg in enumerate(ins.operands):
            bindings[idx] = self.resolver.resolve(caller_name, arg, None)
        return bindings

    def _handle_call(
        self,
        fn: IRFunction,
        ins: IRInstruction,
        pt: ProgramPoint,
        in_loop: bool,
        state: BlockLockState,
        collector: Optional[_FnCollector],
        trylock_regs: Dict[IRRegister, TrylockPolarity],
        edge_overrides: Dict[Tuple[str, str], List[TrylockPolarity]],
    ) -> None:
        callee_name = ins.callee_name or ""
        callee_sum = self.summaries.get(callee_name)
        if callee_sum is None:
            return
        bindings = self._call_bindings(fn.name, ins)

        # Check spinlock / blocking hazard if callee performs blocking operations
        if collector is not None and callee_sum.has_blocking_calls:
            for held_entry in state.must_held.values():
                if held_entry.target.lock_kind == LockKind.SPINLOCK:
                    for b_op, _ in callee_sum.blocking_call_ops[:1]:
                        collector.blocking_with_lock.append(
                            BlockingWithLockHeldSite(
                                held_lock=held_entry.target,
                                held_mode=held_entry.mode,
                                blocking_op=f"{callee_name}->{b_op}",
                                held_span=held_entry.acquire_span,
                                blocking_span=ins.span,
                                point=pt,
                                call_stack=(fn.name, callee_name),
                            )
                        )
            collector.blocking_ops.extend(callee_sum.blocking_call_ops)

        # 1. Check required_held preconditions (e.g., unlock_pair or cond_wait helpers)
        for req in callee_sum.required_held:
            for bound_req in req.bind(callee_name, bindings):
                bkey = _target_key(bound_req.target)
                if bkey in state.must_held:
                    continue
                if bkey in state.may_held:
                    if collector is not None and req.reason == "unlock":
                        collector.unlock_without_lock.append(
                            UnlockWithoutLockSite(
                                target=bound_req.target,
                                span=req.span or ins.span,
                                point=pt,
                                call_stack=(fn.name, callee_name),
                                is_partial_path=True,
                                call_span=ins.span,
                            )
                        )
                else:
                    if req.reason == "unlock":
                        already_rel = bkey in state.internally_released or any(
                            _target_key(r.target) == bkey for r in state.released_before_acquire
                        )
                        if already_rel or fn.name == "main" or fn.is_thread_entry:
                            if collector is not None:
                                collector.unlock_without_lock.append(
                                    UnlockWithoutLockSite(
                                        target=bound_req.target,
                                        span=req.span or ins.span,
                                        point=pt,
                                        call_stack=(fn.name, callee_name),
                                        is_double_unlock=already_rel,
                                        call_span=ins.span,
                                    )
                                )
                        else:
                            # Propagate unlock precondition up the wrapper chain!
                            new_req = SymbolicLockRequirement(
                                target=bound_req.target,
                                mode=bound_req.mode,
                                span=req.span or ins.span,
                                point=pt,
                                reason="unlock",
                            )
                            state.released_before_acquire.append(new_req)
                            if collector is not None:
                                collector.entry_released.append(new_req)

        # 2. Check required_unheld (self-deadlock / rwlock upgrade + edges from currently held locks)
        for req in callee_sum.required_unheld:
            for bound_req in req.bind(callee_name, bindings):
                bkey = _target_key(bound_req.target)
                is_rec = bound_req.target.lock_kind == LockKind.RECURSIVE_MUTEX
                existing = state.must_held.get(bkey)
                if existing is not None and not is_rec and self._same_runtime_target(existing.target, bound_req.target):
                    if (
                        existing.mode == LockAcquisitionMode.SHARED_READ
                        and bound_req.mode == LockAcquisitionMode.EXCLUSIVE
                        and bound_req.target.lock_kind == LockKind.RWLOCK
                    ):
                        if collector is not None:
                            collector.rwlock_upgrades.append(
                                RwlockUpgradeSite(
                                    target=bound_req.target,
                                    held_span=existing.acquire_span,
                                    acquire_span=bound_req.span or ins.span,
                                    point=pt,
                                    call_stack=(fn.name, callee_name),
                                )
                            )
                    elif not (
                        existing.mode == LockAcquisitionMode.SHARED_READ
                        and bound_req.mode == LockAcquisitionMode.SHARED_READ
                    ):
                        if collector is not None:
                            collector.self_deadlocks.append(
                                SelfDeadlockSite(
                                    target=bound_req.target,
                                    held_mode=existing.mode,
                                    acquire_mode=bound_req.mode,
                                    held_span=existing.acquire_span,
                                    acquire_span=bound_req.span or ins.span,
                                    point=pt,
                                    call_stack=(fn.name, callee_name),
                                )
                            )
                if collector is not None and not is_rec:
                    if bkey not in state.internally_released:
                        caller_inner = tuple(
                            e.target
                            for k, e in state.must_held.items()
                            if k != bkey and e.mode == LockAcquisitionMode.EXCLUSIVE and e.target.is_singleton
                        )
                        collector.required_unheld.append(
                            SymbolicLockRequirement(
                                target=bound_req.target,
                                mode=bound_req.mode,
                                span=bound_req.span or ins.span,
                                point=pt,
                                reason="acquire",
                                inner_held=bound_req.inner_held + caller_inner,
                            )
                        )
                    self._emit_internal_edges(
                        fn,
                        state,
                        bound_req.target,
                        bound_req.mode,
                        bound_req.span or ins.span,
                        pt,
                        bound_req.is_trylock,
                        collector,
                        extra_gates=bound_req.inner_held,
                    )

        # 3. Instantiate callee's internal lock edges with caller's gate locks
        if collector is not None:
            caller_gates = tuple(
                e.target
                for e in state.must_held.values()
                if e.mode == LockAcquisitionMode.EXCLUSIVE and e.target.is_singleton
            )
            for edge in callee_sum.internal_lock_edges:
                srcs = edge.src.substitute_params(callee_name, bindings)
                dsts = edge.dst.substitute_params(callee_name, bindings)
                bound_edge_gates: List[SymbolicTarget] = []
                for g in edge.gate_locks:
                    bound_edge_gates.extend(g.substitute_params(callee_name, bindings))
                for bs in srcs:
                    for bd in dsts:
                        bs_key = _target_key(bs)
                        bd_key = _target_key(bd)
                        all_gates = tuple(
                            g
                            for g in (*caller_gates, *bound_edge_gates)
                            if _target_key(g) not in (bs_key, bd_key)
                        )
                        collector.edges.append(
                            SymbolicLockEdge(
                                src=bs,
                                dst=bd,
                                held_mode=edge.held_mode,
                                acquire_mode=edge.acquire_mode,
                                gate_locks=all_gates,
                                source_span=edge.source_span or ins.span,
                                held_span=edge.held_span or ins.span,
                                call_stack=(fn.name,) + edge.call_stack,
                                is_trylock=edge.is_trylock,
                                guard_hint=edge.guard_hint,
                                held_point=edge.held_point or pt,
                                acquire_point=edge.acquire_point or pt,
                                root_point=pt,
                            )
                        )

            # Instantiate condvar ops with caller's held locks and enclosing loop info
            caller_held_pairs = tuple((e.target, e.mode) for e in state.must_held.values())
            caller_may_keys = frozenset(state.may_held.keys())
            for cvo in callee_sum.condvar_ops:
                bound_cvs = cvo.condvar.substitute_params(callee_name, bindings)
                bound_mus = (
                    cvo.mutex.substitute_params(callee_name, bindings)
                    if cvo.mutex is not None
                    else ()
                )
                extra_held: List[Tuple[SymbolicTarget, LockAcquisitionMode]] = list(caller_held_pairs)
                for ht, hm in cvo.held_locks:
                    for bht in ht.substitute_params(callee_name, bindings):
                        extra_held.append((bht, hm))
                for bcv in bound_cvs:
                    collector.condvar_ops.append(
                        CondVarOpRecord(
                            op_kind=cvo.op_kind,
                            condvar=bcv,
                            mutex=bound_mus[0] if bound_mus else None,
                            held_locks=tuple(extra_held),
                            may_held_keys=caller_may_keys | cvo.may_held_keys,
                            in_loop=cvo.in_loop or in_loop,
                            span=cvo.span or ins.span,
                            point=pt,
                            call_stack=(fn.name,) + cvo.call_stack,
                        )
                    )

            # Propagate callee's internal defects with call-stack context when caller-exposed
            for dw in callee_sum.destroy_while_held_sites:
                for bt in dw.target.substitute_params(callee_name, bindings):
                    for bh in dw.held_lock.substitute_params(callee_name, bindings):
                        collector.destroy_while_held.append(
                            DestroyWhileHeldSite(
                                target=bt,
                                held_lock=bh,
                                destroy_kind=dw.destroy_kind,
                                held_span=dw.held_span,
                                destroy_span=dw.destroy_span or ins.span,
                                point=pt,
                                call_stack=(fn.name,) + dw.call_stack,
                            )
                        )

        # 4. Apply post-call release & acquire deltas to caller's state
        for rel in callee_sum.released:
            for bound_rel in rel.bind(callee_name, bindings):
                rkey = _target_key(bound_rel.target)
                state.must_held.pop(rkey, None)
                state.may_held.pop(rkey, None)
                state.may_held_entries.pop(rkey, None)
                state.internally_released.add(rkey)
                state.acquired_order = [
                    e for e in state.acquired_order if _target_key(e.target) != rkey
                ]

        for acq in callee_sum.acquired_and_kept:
            bound_acqs = acq.bind(callee_name, bindings)
            for bound_acq in bound_acqs:
                akey = _target_key(bound_acq.target)
                entry = HeldLockEntry(
                    target=bound_acq.target,
                    mode=bound_acq.mode,
                    epoch=ins.instr_id,
                    acquire_span=bound_acq.span or ins.span,
                    acquire_point=pt,
                    acquire_call_stack=(fn.name, callee_name),
                    is_trylock=bound_acq.is_trylock,
                )
                if len(bound_acqs) == 1:
                    state.must_held[akey] = entry
                state.may_held.setdefault(akey, set()).add(bound_acq.mode)
                state.may_held_entries.setdefault(akey, entry)
                state.internally_acquired.add(akey)
                state.acquired_order.append(entry)

    def _evaluate_cond_br(
        self,
        fn: IRFunction,
        blk_lbl: str,
        ins: IRInstruction,
        state: BlockLockState,
        def_map: Dict[IRRegister, Tuple[str, IRInstruction]],
        trylock_regs: Dict[IRRegister, TrylockPolarity],
        edge_overrides: Dict[Tuple[str, str], List[TrylockPolarity]],
    ) -> None:
        cond_val = ins.operands[0]
        true_lbl, false_lbl = ins.targets[0], ins.targets[1]
        pol = resolve_trylock_condition(fn, cond_val, trylock_regs, def_map)
        if pol is None:
            return
        if pol.succeeds_when_true:
            edge_overrides[(blk_lbl, true_lbl)] = [pol]
            edge_overrides.pop((blk_lbl, false_lbl), None)
        else:
            edge_overrides[(blk_lbl, false_lbl)] = [pol]
            edge_overrides.pop((blk_lbl, true_lbl), None)

    def _build_summary(
        self,
        fn: IRFunction,
        is_entry: bool,
        trylock_regs: Dict[IRRegister, TrylockPolarity],
        def_map: Dict[IRRegister, Tuple[str, IRInstruction]],
        collector: _FnCollector,
    ) -> FunctionLockSummary:
        # Determine required_held (unlock/cond_wait preconditions)
        req_held_map: Dict[str, SymbolicLockRequirement] = {}
        rel_map: Dict[str, SymbolicLockRequirement] = {}
        for req in collector.entry_released:
            k = _target_key(req.target)
            req_held_map.setdefault(k, req)
            rel_map.setdefault(k, req)
        for req in collector.entry_cond_wait_locks:
            k = _target_key(req.target)
            req_held_map.setdefault(k, req)

        # Analyze return states for acquired_and_kept vs early-return lock leaks vs trylock wrappers
        ret_states = collector.return_states
        trylock_rules: List[TrylockReturnRule] = []
        acquired_kept: List[SymbolicLockRequirement] = []
        leaks: List[LockLeakSite] = list(collector.lock_leaks)

        if ret_states:
            # Check if function returns a trylock status code directly
            for _, _, ret_val, _ in ret_states:
                if ret_val is not None:
                    pol = resolve_trylock_condition(fn, ret_val, trylock_regs, def_map)
                    if pol is not None:
                        trylock_rules.append(
                            TrylockReturnRule(
                                lock_targets=pol.lock_targets,
                                mode=pol.mode,
                                succeeds_when_true=pol.succeeds_when_true,
                                span=pol.trylock_span,
                            )
                        )

            # Collect lock keys held on ANY return and keys NOT held on ANY return
            all_held_keys_across_rets: Set[str] = set()
            for _, _, _, rst in ret_states:
                all_held_keys_across_rets.update(rst.must_held.keys())
                all_held_keys_across_rets.update(rst.may_held.keys())

            for key in sorted(all_held_keys_across_rets):
                held_rets = [
                    (kind, sp, rv, rst)
                    for kind, sp, rv, rst in ret_states
                    if key in rst.must_held or key in rst.may_held
                ]
                unheld_rets = [
                    (kind, sp, rv, rst)
                    for kind, sp, rv, rst in ret_states
                    if key not in rst.must_held and key not in rst.may_held
                ]
                sample_entry = (
                    held_rets[0][3].must_held.get(key)
                    or held_rets[0][3].may_held_entries.get(key)
                )
                if sample_entry is None:
                    continue

                if is_entry:
                    # Main or thread entry MUST release all locks before returning/exiting
                    for rkind, rsp, _, _ in held_rets:
                        reason = "thread_exit" if rkind == "thread_exit" else (
                            "main_return" if fn.name == "main" else "thread_exit"
                        )
                        leaks.append(
                            LockLeakSite(
                                target=sample_entry.target,
                                mode=sample_entry.mode,
                                acquire_span=sample_entry.acquire_span,
                                return_span=rsp,
                                return_point=ProgramPoint(fn.name, rkind, 0),
                                call_stack=(fn.name,),
                                reason=reason,
                            )
                        )
                elif not unheld_rets:
                    # Held on ALL return paths -> legitimate lock wrapper (`lock_pair`)!
                    acquired_kept.append(
                        SymbolicLockRequirement(
                            target=sample_entry.target,
                            mode=sample_entry.mode,
                            span=sample_entry.acquire_span,
                            point=sample_entry.acquire_point,
                            reason="acquired_and_kept",
                            is_trylock=sample_entry.is_trylock,
                        )
                    )
                else:
                    # Held on SOME returns, unheld on OTHERS!
                    # Distinguish trylock-conditional wrapper (`if (trylock()==0) return 0; return -1;`)
                    # from asymmetric early-return lock leak (`lock(m); if (err) return -1; unlock(m); return 0;`).
                    is_trylock_wrapper = all(
                        (
                            (rst.must_held.get(key) or rst.may_held_entries.get(key)) is not None
                            and (rst.must_held.get(key) or rst.may_held_entries.get(key)).is_trylock  # type: ignore[union-attr]
                        )
                        for _, _, _, rst in held_rets
                    ) and not any(key in rst.internally_released for _, _, _, rst in unheld_rets)

                    if is_trylock_wrapper:
                        # Record trylock return rule based on return constant of held vs unheld
                        held_consts = {
                            rv.value
                            for _, _, rv, _ in held_rets
                            if isinstance(rv, IRConst) and isinstance(rv.value, (int, bool))
                        }
                        if held_consts == {0}:
                            trylock_rules.append(
                                TrylockReturnRule(
                                    lock_targets=(sample_entry.target,),
                                    mode=sample_entry.mode,
                                    succeeds_when_true=False,
                                    span=sample_entry.acquire_span,
                                )
                            )
                        elif held_consts == {1} or held_consts == {True}:
                            trylock_rules.append(
                                TrylockReturnRule(
                                    lock_targets=(sample_entry.target,),
                                    mode=sample_entry.mode,
                                    succeeds_when_true=True,
                                    span=sample_entry.acquire_span,
                                )
                            )
                    else:
                        # Early-return lock leak!
                        for rkind, rsp, _, rst in held_rets:
                            ent = rst.must_held.get(key) or rst.may_held_entries.get(key)
                            leaks.append(
                                LockLeakSite(
                                    target=ent.target if ent else sample_entry.target,
                                    mode=ent.mode if ent else sample_entry.mode,
                                    acquire_span=ent.acquire_span if ent else sample_entry.acquire_span,
                                    return_span=rsp,
                                    return_point=ProgramPoint(fn.name, rkind, 0),
                                    call_stack=(fn.name,),
                                    reason="thread_exit" if rkind == "thread_exit" else "early_return",
                                )
                            )

        # Compute net lock delta
        net_delta: Dict[str, int] = {}
        for req in acquired_kept:
            k = _target_key(req.target)
            net_delta[k] = net_delta.get(k, 0) + 1
        for k in rel_map:
            net_delta[k] = net_delta.get(k, 0) - 1

        # Deduplicate required_unheld preserving acquisition order
        seen_unheld: Set[str] = set()
        dedup_unheld: List[SymbolicLockRequirement] = []
        for req in collector.required_unheld:
            k = _target_key(req.target)
            if k not in seen_unheld:
                seen_unheld.add(k)
                dedup_unheld.append(req)

        return FunctionLockSummary(
            function_name=fn.name,
            is_entry_or_thread=is_entry,
            required_held=tuple(req_held_map.values()),
            required_unheld=tuple(dedup_unheld),
            acquired_and_kept=tuple(acquired_kept),
            released=tuple(rel_map.values()),
            internal_lock_edges=tuple(collector.edges),
            net_lock_delta=net_delta,
            condvar_ops=tuple(collector.condvar_ops),
            unlock_without_lock_sites=tuple(collector.unlock_without_lock),
            lock_leaks_on_return=tuple(leaks),
            self_deadlock_sites=tuple(collector.self_deadlocks),
            rwlock_upgrade_sites=tuple(collector.rwlock_upgrades),
            destroy_while_held_sites=tuple(collector.destroy_while_held),
            blocking_with_lock_held_sites=tuple(collector.blocking_with_lock),
            trylock_return_rules=tuple(trylock_rules),
            has_blocking_calls=bool(collector.blocking_ops),
            blocking_call_ops=tuple(collector.blocking_ops),
            point_locksets=collector.point_locksets,
        )

    @staticmethod
    def _same_runtime_target(a: SymbolicTarget, b: SymbolicTarget) -> bool:
        if a.format_canonical(True) != b.format_canonical(True):
            return False
        if a.is_singleton and b.is_singleton:
            return True
        if a.ssa_expr_tag and b.ssa_expr_tag:
            return a.ssa_expr_tag == b.ssa_expr_tag
        return a.origin_kind != TargetOriginKind.UNKNOWN and not any(
            st.is_wildcard for st in a.access_path
        )


__all__ = [
    "BlockLockState",
    "BlockingWithLockHeldSite",
    "CondVarOpRecord",
    "DestroyWhileHeldSite",
    "FunctionLockSummary",
    "HeldLockEntry",
    "InterproceduralLockAnalyzer",
    "LockLeakSite",
    "RwlockUpgradeSite",
    "SelfDeadlockSite",
    "SymbolicLockEdge",
    "SymbolicLockRequirement",
    "TrylockReturnRule",
    "UnlockWithoutLockSite",
]
