"""Static data-race, atomicity-violation, order-violation, and condvar misuse detector.

Combines four static analyses over SSA IR and ``PointsToResult``:
1. Lockset intersection (respecting ``EXCLUSIVE`` vs ``SHARED_READ`` rwlock modes)
2. Static thread spawn/join happens-before partial order (``HappensBeforeAnalyzer``)
3. Thread-escape & thread-private allocation filtering
4. SSA def-use & lock-epoch tracking for split-RMW / TOCTOU atomicity checks,
   pre-join teardown / post-spawn init order checks, and condition-variable misuse.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

from ..core.config import LockGraphConfig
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
from ..core.types import LockKind, PointerType
from ..frontend.ir import (
    IRFunction,
    IRInstruction,
    IRModule,
    IROpcode,
    IRRegister,
    IRValue,
)
from ..frontend.points_to_prepass import PointsToResult
from .interprocedural_lock import CondVarOpRecord, FunctionLockSummary, HeldLockEntry
from .lock_graph import HappensBeforeAnalyzer
from .lock_model import (
    CondVarId,
    LockAcquisitionMode,
    LockEquivalenceRegistry,
    LockId,
    MemoryLocationId,
    PointerTargetResolver,
    ProgramPoint,
    SymbolicTarget,
    TargetOriginKind,
    ThreadContext,
)


class AccessKind(str, Enum):
    READ = "read"
    WRITE = "write"
    READ_WRITE = "read_write"


@dataclass(frozen=True, eq=False)
class MemoryAccessSite:
    """Single instantiated memory read/write event inside a ``ThreadContext``."""

    thread_ctx: ThreadContext
    location: MemoryLocationId
    kind: AccessKind
    point: ProgramPoint
    root_point: ProgramPoint
    span: Optional[SourceSpan]
    call_stack: Tuple[str, ...]
    must_held: Dict[LockId, Tuple[LockAcquisitionMode, int]]  # LockId -> (mode, epoch)
    may_held_ids: FrozenSet[LockId]
    is_atomic: bool = False
    in_atomic_region: bool = False
    instr: Optional[IRInstruction] = None
    value_reg: Optional[IRRegister] = None
    stored_val: Optional[IRValue] = None

    @property
    def is_write(self) -> bool:
        return self.kind in (AccessKind.WRITE, AccessKind.READ_WRITE)

    @property
    def is_atomic_access(self) -> bool:
        return self.is_atomic or self.in_atomic_region


@dataclass(frozen=True)
class RaceCandidate:
    """Evaluated pair of concurrent memory accesses (confirmed race or filtered reason)."""

    location: MemoryLocationId
    access_a: MemoryAccessSite
    access_b: MemoryAccessSite
    status: str  # "confirmed" | "protected_by_lock" | "ordered_by_hb" | "protected_by_atomic" | "read_only"
    protecting_locks: Tuple[LockId, ...] = ()
    detail: str = ""


@dataclass(frozen=True)
class AtomicityViolationCandidate:
    """Detected non-atomic read-check-modify / TOCTOU across separate lock epochs."""

    location: MemoryLocationId
    thread_ctx: ThreadContext
    read_site: MemoryAccessSite
    write_site: MemoryAccessSite
    pattern: str  # "split_critical_section" | "toctou_branch" | "nonatomic_atomic_rmw" | "cross_lock_rmw" | "partial_lock_rmw"
    guard_span: Optional[SourceSpan] = None


@dataclass(frozen=True)
class OrderViolationCandidate:
    """Detected thread initialization or teardown ordering defect."""

    location: MemoryLocationId
    parent_ctx: ThreadContext
    child_ctx: ThreadContext
    parent_site: MemoryAccessSite
    child_site: MemoryAccessSite
    pattern: str  # "pre_join_teardown" | "post_spawn_init"


@dataclass(frozen=True)
class _BoundCondVarOp:
    thread_ctx: ThreadContext
    op_kind: str
    condvar_id: CondVarId
    mutex_id: Optional[LockId]
    held_locks: Dict[LockId, LockAcquisitionMode]
    may_held_ids: FrozenSet[LockId]
    in_loop: bool
    span: Optional[SourceSpan]
    point: ProgramPoint
    call_stack: Tuple[str, ...]


class StaticRaceDetector:
    """Whole-program static race, atomicity, order, and condvar misuse analyzer."""

    def __init__(
        self,
        module: IRModule,
        points_to: PointsToResult,
        summaries: Dict[str, FunctionLockSummary],
        resolver: PointerTargetResolver,
        happens_before: HappensBeforeAnalyzer,
        registry: LockEquivalenceRegistry,
        config: Optional[LockGraphConfig] = None,
    ) -> None:
        self.module = module
        self.points_to = points_to
        self.summaries = summaries
        self.resolver = resolver
        self.hb = happens_before
        self.registry = registry
        self.config = config or LockGraphConfig()

    def analyze(
        self,
    ) -> Tuple[List[RaceCandidate], List[Diagnostic]]:
        accesses, condvar_ops, teardown_sites = self._collect_thread_events()
        diagnostics: List[Diagnostic] = []
        race_candidates: List[RaceCandidate] = []

        if self.config.detect_data_races:
            candidates, race_diags = self._analyze_data_races(accesses)
            race_candidates.extend(candidates)
            diagnostics.extend(race_diags)

        if self.config.detect_atomicity_violations:
            atom_diags = self._analyze_atomicity_violations(accesses)
            diagnostics.extend(atom_diags)

        order_diags = self._analyze_order_violations(accesses, teardown_sites)
        diagnostics.extend(order_diags)

        if self.config.detect_condvar_misuse:
            cv_diags = self._analyze_condvar_misuse(condvar_ops)
            diagnostics.extend(cv_diags)

        return race_candidates, diagnostics

    def _collect_thread_events(
        self,
    ) -> Tuple[
        List[MemoryAccessSite],
        List[_BoundCondVarOp],
        List[Tuple[ThreadContext, MemoryLocationId, ProgramPoint, ProgramPoint, Optional[SourceSpan], str]],
    ]:
        accesses: List[MemoryAccessSite] = []
        condvar_ops: List[_BoundCondVarOp] = []
        teardown_sites: List[
            Tuple[ThreadContext, MemoryLocationId, ProgramPoint, ProgramPoint, Optional[SourceSpan], str]
        ] = []

        covered_fns: Set[str] = set()

        for ctx in self.hb.thread_contexts:
            bindings = self.hb.thread_arg_bindings.get(ctx.thread_id, {})
            priv_allocs = self.hb.thread_private_allocs.get(ctx.thread_id, frozenset())
            entry_fn = self.module.get_function(ctx.entry_function)
            if entry_fn is None or entry_fn.is_declaration:
                continue

            self._walk_function_for_events(
                ctx=ctx,
                fn=entry_fn,
                bindings=bindings,
                caller_must_held={},
                caller_may_ids=frozenset(),
                caller_atomic_depth=0,
                call_stack=(entry_fn.name,),
                root_point_override=None,
                priv_allocs=priv_allocs,
                epoch_offset=0,
                out_accesses=accesses,
                out_teardowns=teardown_sites,
                covered_fns=covered_fns,
            )

            # Collect instantiated condvar ops from entry summary
            entry_sum = self.summaries.get(ctx.entry_function)
            if entry_sum is not None:
                condvar_ops.extend(
                    self._bind_condvar_ops(ctx, ctx.entry_function, entry_sum.condvar_ops, bindings, priv_allocs)
                )

        # Fallback: inspect uncalled standalone functions for condvar misuse / atomicity
        called_anywhere: Set[str] = set()
        for fn in self.module.defined_functions():
            for _, ins in fn.all_instructions():
                if ins.opcode == IROpcode.CALL and ins.callee_name:
                    called_anywhere.add(ins.callee_name)

        for fn in self.module.defined_functions():
            if fn.name in covered_fns:
                continue
            synth_ctx = ThreadContext(thread_id=fn.name, entry_function=fn.name)
            self._walk_function_for_events(
                ctx=synth_ctx,
                fn=fn,
                bindings={},
                caller_must_held={},
                caller_may_ids=frozenset(),
                caller_atomic_depth=0,
                call_stack=(fn.name,),
                root_point_override=None,
                priv_allocs=frozenset(),
                epoch_offset=0,
                out_accesses=accesses,
                out_teardowns=teardown_sites,
                covered_fns=covered_fns,
            )
            if fn.name not in called_anywhere:
                fn_sum = self.summaries.get(fn.name)
                if fn_sum is not None:
                    condvar_ops.extend(
                        self._bind_condvar_ops(synth_ctx, fn.name, fn_sum.condvar_ops, {}, frozenset())
                    )

        return accesses, condvar_ops, teardown_sites

    def _walk_function_for_events(
        self,
        ctx: ThreadContext,
        fn: IRFunction,
        bindings: Dict[int, Tuple[SymbolicTarget, ...]],
        caller_must_held: Dict[LockId, Tuple[LockAcquisitionMode, int]],
        caller_may_ids: FrozenSet[LockId],
        caller_atomic_depth: int,
        call_stack: Tuple[str, ...],
        root_point_override: Optional[ProgramPoint],
        priv_allocs: FrozenSet[str],
        epoch_offset: int,
        out_accesses: List[MemoryAccessSite],
        out_teardowns: List[
            Tuple[ThreadContext, MemoryLocationId, ProgramPoint, ProgramPoint, Optional[SourceSpan], str]
        ],
        covered_fns: Set[str],
    ) -> None:
        if len(call_stack) > 8:
            return
        covered_fns.add(fn.name)
        fn_sum = self.summaries.get(fn.name)
        if fn_sum is None:
            return

        # Track thread handle slots so we don't report pthread_t load-before-join as data race
        join_handle_slots: Set[str] = set()
        for _, ins in fn.all_instructions():
            if ins.opcode in (IROpcode.THREAD_SPAWN, IROpcode.THREAD_JOIN, IROpcode.THREAD_DETACH):
                if ins.operands:
                    hid = self.resolver.resolve_thread_handle(fn.name, ins.operands[0])
                    if hid:
                        join_handle_slots.add(hid)

        for blk_lbl in fn.block_order:
            blk = fn.blocks[blk_lbl]
            for idx, ins in enumerate(blk.instructions):
                pt = ProgramPoint(fn.name, blk_lbl, idx, ins.instr_id)
                root_pt = root_point_override or pt
                local_must_map, local_may_keys, local_atomic, entry_rel_keys = fn_sum.point_locksets.get(
                    (blk_lbl, idx),
                    ({}, frozenset(), 0, frozenset()),
                )

                released_at_pt: Set[LockId] = set()
                for req in fn_sum.released:
                    rk = f"{req.target.format_canonical(True)}@{req.target.ssa_expr_tag}" if req.target.ssa_expr_tag else req.target.format_canonical(True)
                    if rk in entry_rel_keys:
                        for bt in req.target.substitute_params(fn.name, bindings):
                            released_at_pt.add(self.registry.to_lock_id(bt, thread_private_allocs=priv_allocs))

                eff_must: Dict[LockId, Tuple[LockAcquisitionMode, int]] = {}
                for lid, (lmode, lep) in caller_must_held.items():
                    if lid not in released_at_pt:
                        eff_must[lid] = (lmode, lep)

                for _, entry in local_must_map.items():
                    for bt in entry.target.substitute_params(fn.name, bindings):
                        lid = self.registry.to_lock_id(bt, thread_private_allocs=priv_allocs)
                        eff_must[lid] = (entry.mode, entry.epoch + epoch_offset)

                eff_may: Set[LockId] = set(caller_may_ids) | set(eff_must.keys())
                for k_raw in local_may_keys:
                    # local_may_keys matched against local_must_map already; include any remaining
                    pass
                in_atomic = (caller_atomic_depth + local_atomic) > 0

                if ins.opcode == IROpcode.CALL and ins.callee_name:
                    callee = self.module.get_function(ins.callee_name)
                    if callee is not None and not callee.is_declaration and callee.name not in call_stack:
                        call_bindings = self._bind_call(fn.name, ins, bindings)
                        self._walk_function_for_events(
                            ctx=ctx,
                            fn=callee,
                            bindings=call_bindings,
                            caller_must_held=eff_must,
                            caller_may_ids=frozenset(eff_may),
                            caller_atomic_depth=caller_atomic_depth + local_atomic,
                            call_stack=call_stack + (callee.name,),
                            root_point_override=root_pt,
                            priv_allocs=priv_allocs,
                            epoch_offset=epoch_offset + 10000 * len(call_stack),
                            out_accesses=out_accesses,
                            out_teardowns=out_teardowns,
                            covered_fns=covered_fns,
                        )
                    continue

                # Teardown operations (free / mutex_destroy) for order-violation checks
                if ins.opcode in (IROpcode.FREE, IROpcode.MUTEX_DESTROY) and ins.operands:
                    op_lbl = "free" if ins.opcode == IROpcode.FREE else "destroy"
                    for mloc in self._resolve_memory_locs(fn.name, ins.operands[0], bindings):
                        if mloc.is_escaped or mloc.root_kind in (TargetOriginKind.GLOBAL, TargetOriginKind.HEAP_ALLOC):
                            out_teardowns.append((ctx, mloc, pt, root_pt, ins.span, op_lbl))
                    continue

                # Memory access instructions
                for acc_kind, addr_op, stored_op, is_atomic in self._extract_mem_ops(ins):
                    for mloc in self._resolve_memory_locs(fn.name, addr_op, bindings):
                        if self._should_ignore_location(mloc, ctx, join_handle_slots):
                            continue
                        out_accesses.append(
                            MemoryAccessSite(
                                thread_ctx=ctx,
                                location=mloc,
                                kind=acc_kind,
                                point=pt,
                                root_point=root_pt,
                                span=ins.span,
                                call_stack=call_stack,
                                must_held=dict(eff_must),
                                may_held_ids=frozenset(eff_may),
                                is_atomic=is_atomic,
                                in_atomic_region=in_atomic,
                                instr=ins,
                                value_reg=ins.result if acc_kind in (AccessKind.READ, AccessKind.READ_WRITE) else None,
                                stored_val=stored_op,
                            )
                        )

    @staticmethod
    def _extract_mem_ops(
        ins: IRInstruction,
    ) -> List[Tuple[AccessKind, IRValue, Optional[IRValue], bool]]:
        op = ins.opcode
        if op == IROpcode.LOAD and ins.operands:
            return [(AccessKind.READ, ins.operands[0], None, False)]
        if op == IROpcode.STORE and len(ins.operands) >= 2:
            return [(AccessKind.WRITE, ins.operands[1], ins.operands[0], False)]
        if op in (IROpcode.MEMCPY, IROpcode.MEMMOVE) and len(ins.operands) >= 2:
            return [
                (AccessKind.WRITE, ins.operands[0], None, False),
                (AccessKind.READ, ins.operands[1], None, False),
            ]
        if op == IROpcode.MEMSET and ins.operands:
            return [(AccessKind.WRITE, ins.operands[0], None, False)]
        if op == IROpcode.ATOMIC_LOAD and ins.operands:
            return [(AccessKind.READ, ins.operands[0], None, True)]
        if op == IROpcode.ATOMIC_STORE and len(ins.operands) >= 2:
            return [(AccessKind.WRITE, ins.operands[0], ins.operands[1], True)]
        if op in (IROpcode.ATOMIC_RMW, IROpcode.ATOMIC_CAS) and ins.operands:
            return [(AccessKind.READ_WRITE, ins.operands[0], None, True)]
        return []

    def _bind_call(
        self,
        caller_fn: str,
        ins: IRInstruction,
        caller_bindings: Dict[int, Tuple[SymbolicTarget, ...]],
    ) -> Dict[int, Tuple[SymbolicTarget, ...]]:
        res: Dict[int, Tuple[SymbolicTarget, ...]] = {}
        for idx, arg in enumerate(ins.operands):
            raw = self.resolver.resolve(caller_fn, arg, None)
            bound: List[SymbolicTarget] = []
            for r in raw:
                bound.extend(r.substitute_params(caller_fn, caller_bindings))
            res[idx] = tuple(bound) if bound else raw
        return res

    def _resolve_memory_locs(
        self,
        fn_name: str,
        addr_val: IRValue,
        bindings: Dict[int, Tuple[SymbolicTarget, ...]],
    ) -> List[MemoryLocationId]:
        raw_targets = self.resolver.resolve(fn_name, addr_val, None)
        bound: List[SymbolicTarget] = []
        for rt in raw_targets:
            bound.extend(rt.substitute_params(fn_name, bindings))
        targets = bound or list(raw_targets)
        return [self.registry.to_memory_id(t) for t in targets]

    @staticmethod
    def _should_ignore_location(
        loc: MemoryLocationId,
        ctx: ThreadContext,
        join_handle_slots: Set[str],
    ) -> bool:
        if loc.is_const:
            return True
        # Ignore non-atomic sync objects (mutex/condvar/thread handles)
        if loc.is_sync_object and not loc.is_atomic_type:
            return True
        if loc.canonical_id in join_handle_slots:
            return True
        if loc.root_kind == TargetOriginKind.STACK_ALLOC and not loc.is_escaped:
            return True
        if loc.root_kind == TargetOriginKind.HEAP_ALLOC:
            return not loc.is_escaped
        return False

    def _bind_condvar_ops(
        self,
        ctx: ThreadContext,
        entry_fn: str,
        ops: Tuple[CondVarOpRecord, ...],
        bindings: Dict[int, Tuple[SymbolicTarget, ...]],
        priv_allocs: FrozenSet[str],
    ) -> List[_BoundCondVarOp]:
        out: List[_BoundCondVarOp] = []
        for rec in ops:
            cvs = rec.condvar.substitute_params(entry_fn, bindings) if bindings else (rec.condvar,)
            mus = (
                rec.mutex.substitute_params(entry_fn, bindings)
                if rec.mutex is not None and bindings
                else ((rec.mutex,) if rec.mutex is not None else ())
            )
            held_map: Dict[LockId, LockAcquisitionMode] = {}
            for ht, hm in rec.held_locks:
                bhts = ht.substitute_params(entry_fn, bindings) if bindings else (ht,)
                for bht in bhts:
                    lid = self.registry.to_lock_id(bht, thread_private_allocs=priv_allocs)
                    held_map[lid] = hm
            mu_id = (
                self.registry.to_lock_id(mus[0], LockKind.MUTEX, thread_private_allocs=priv_allocs)
                if mus
                else None
            )
            for bcv in cvs:
                cv_id = self.registry.to_condvar_id(bcv)
                out.append(
                    _BoundCondVarOp(
                        thread_ctx=ctx,
                        op_kind=rec.op_kind,
                        condvar_id=cv_id,
                        mutex_id=mu_id,
                        held_locks=held_map,
                        may_held_ids=frozenset(held_map.keys()),
                        in_loop=rec.in_loop,
                        span=rec.span,
                        point=rec.point,
                        call_stack=rec.call_stack,
                    )
                )
        return out

    def _analyze_data_races(
        self,
        accesses: List[MemoryAccessSite],
    ) -> Tuple[List[RaceCandidate], List[Diagnostic]]:
        candidates: List[RaceCandidate] = []
        diags: List[Diagnostic] = []
        seen_race_keys: Set[Tuple[str, str, int, str, int]] = set()

        # Group accesses by base_object_id to avoid quadratic blowup on disjoint objects
        by_base: Dict[str, List[MemoryAccessSite]] = {}
        unknowns: List[MemoryAccessSite] = []
        for acc in accesses:
            if acc.location.root_kind == TargetOriginKind.UNKNOWN:
                unknowns.append(acc)
            else:
                by_base.setdefault(acc.location.base_object_id, []).append(acc)

        for group in list(by_base.values()) + ([unknowns] if unknowns else []):
            n = len(group)
            for i in range(n):
                a1 = group[i]
                for j in range(i + 1, n):
                    a2 = group[j]
                    if not (a1.is_write or a2.is_write):
                        continue
                    if not a1.location.may_alias(a2.location):
                        continue
                    if a1.is_atomic_access and a2.is_atomic_access:
                        candidates.append(
                            RaceCandidate(
                                location=a1.location,
                                access_a=a1,
                                access_b=a2,
                                status="protected_by_atomic",
                                detail="Both accesses use atomic primitives/regions.",
                            )
                        )
                        continue
                    if not self.hb.may_events_be_concurrent(
                        a1.thread_ctx, a1.root_point, a2.thread_ctx, a2.root_point
                    ):
                        candidates.append(
                            RaceCandidate(
                                location=a1.location,
                                access_a=a1,
                                access_b=a2,
                                status="ordered_by_hb",
                                detail="Accesses are ordered by thread spawn/join happens-before.",
                            )
                        )
                        continue

                    # Lockset intersection respecting EXCLUSIVE vs SHARED_READ modes
                    common_locks: List[LockId] = []
                    for lid, (m1, _) in a1.must_held.items():
                        if not lid.is_singleton or lid.is_thread_private:
                            continue
                        if lid in a2.must_held:
                            m2, _ = a2.must_held[lid]
                            if m1.conflicts_with(m2):
                                common_locks.append(lid)

                    if common_locks:
                        candidates.append(
                            RaceCandidate(
                                location=a1.location,
                                access_a=a1,
                                access_b=a2,
                                status="protected_by_lock",
                                protecting_locks=tuple(sorted(common_locks)),
                                detail=f"Protected by common lock(s): {', '.join(l.canonical_id for l in common_locks)}",
                            )
                        )
                        continue

                    cand = RaceCandidate(
                        location=a1.location,
                        access_a=a1,
                        access_b=a2,
                        status="confirmed",
                        detail="Concurrent unsynchronized memory accesses with empty conflicting lockset.",
                    )
                    candidates.append(cand)

                    l1 = a1.span.start.line if a1.span else 0
                    l2 = a2.span.start.line if a2.span else 0
                    rkey = tuple(
                        sorted(
                            [
                                (a1.point.function_name, l1),
                                (a2.point.function_name, l2),
                            ]
                        )
                    )
                    dedup = (
                        a1.location.canonical_id,
                        rkey[0][0],
                        rkey[0][1],
                        rkey[1][0],
                        rkey[1][1],
                    )
                    if dedup not in seen_race_keys:
                        seen_race_keys.add(dedup)
                        diags.append(self._race_to_diagnostic(cand))

        return candidates, diags

    def _race_to_diagnostic(self, cand: RaceCandidate) -> Diagnostic:
        a1, a2 = cand.access_a, cand.access_b
        # Prefer showing write access as primary span
        primary, secondary = (a1, a2) if a1.is_write else (a2, a1)
        loc_id = cand.location.canonical_id
        t1_lbl = (
            f"{primary.thread_ctx.thread_id}#inst1"
            if primary.thread_ctx == secondary.thread_ctx and primary.thread_ctx.is_multi_instance
            else primary.thread_ctx.thread_id
        )
        t2_lbl = (
            f"{secondary.thread_ctx.thread_id}#inst2"
            if primary.thread_ctx == secondary.thread_ctx and primary.thread_ctx.is_multi_instance
            else secondary.thread_ctx.thread_id
        )
        locks_1 = tuple(sorted(l.canonical_id for l in primary.must_held))
        locks_2 = tuple(sorted(l.canonical_id for l in secondary.must_held))

        # Flag if both sides held an RWLock only in SHARED_READ mode
        rwlock_read_write_bug = False
        for lid, (m1, _) in primary.must_held.items():
            if lid in secondary.must_held:
                m2, _ = secondary.must_held[lid]
                if m1 == LockAcquisitionMode.SHARED_READ and m2 == LockAcquisitionMode.SHARED_READ:
                    rwlock_read_write_bug = True

        extra_note = (
            " (write executed while holding only shared rdlock, which does not exclude concurrent readers/writers)"
            if rwlock_read_write_bug
            else ""
        )
        sec_spans: List[Tuple[str, SourceSpan]] = []
        if secondary.span is not None:
            sec_spans.append(
                (f"conflicting {secondary.kind.value} in thread '{t2_lbl}'", secondary.span)
            )
        witness = [
            WitnessStep(
                step_index=1,
                thread_id=t1_lbl,
                function_name=primary.point.function_name,
                description=f"Performs {primary.kind.value} on '{loc_id}'",
                span=primary.span,
                block_name=primary.point.block_label,
                lockset=locks_1,
            ),
            WitnessStep(
                step_index=2,
                thread_id=t2_lbl,
                function_name=secondary.point.function_name,
                description=f"Concurrently performs {secondary.kind.value} on '{loc_id}'",
                span=secondary.span,
                block_name=secondary.point.block_label,
                lockset=locks_2,
            ),
        ]
        conf = Confidence.HIGH if cand.location.is_singleton else Confidence.MEDIUM
        return Diagnostic(
            category=BugCategory.DATA_RACE,
            severity=BugSeverity.HIGH,
            confidence=conf,
            engine=EngineSource.LOCK_GRAPH,
            message=(
                f"Data race on shared location '{loc_id}': {primary.kind.value} in "
                f"'{primary.point.function_name}' ({t1_lbl}) conflicts with {secondary.kind.value} "
                f"in '{secondary.point.function_name}' ({t2_lbl}){extra_note}."
            ),
            function_name=primary.point.function_name,
            span=primary.span,
            secondary_spans=sec_spans,
            witness=witness,
            counterexample=Counterexample(
                thread_schedule=[
                    (t1_lbl, primary.point.instr_id),
                    (t2_lbl, secondary.point.instr_id),
                ],
                failing_expression=f"race({loc_id})",
            ),
            remediation=(
                f"Protect all reads and writes to '{loc_id}' with a common mutex or exclusive "
                f"rwlock wrlock (or convert '{loc_id}' to an atomic type)."
            ),
            metadata={
                "location": loc_id,
                "access_kinds": [primary.kind.value, secondary.kind.value],
                "rwlock_rdlock_write": rwlock_read_write_bug,
            },
        )

    def _analyze_atomicity_violations(
        self,
        accesses: List[MemoryAccessSite],
    ) -> List[Diagnostic]:
        """Detect split read-modify-write and TOCTOU check-then-act across lock boundaries."""
        # Index whether a location has any concurrent writer (another concurrent thread or multi-instance)
        has_concurrent_writer: Set[str] = set()
        for idx, a1 in enumerate(accesses):
            for a2 in accesses[idx + 1 :]:
                if not (a1.is_write or a2.is_write):
                    continue
                if not a1.location.may_alias(a2.location):
                    continue
                if self.hb.may_events_be_concurrent(
                    a1.thread_ctx, a1.root_point, a2.thread_ctx, a2.root_point
                ):
                    has_concurrent_writer.add(a1.location.canonical_id)
                    has_concurrent_writer.add(a2.location.canonical_id)

        # Also multi-instance workers accessing a shared location with a write conflict with themselves
        for a in accesses:
            if a.is_write and a.thread_ctx.is_multi_instance:
                has_concurrent_writer.add(a.location.canonical_id)

        # Group accesses per (thread_ctx.thread_id, function_name)
        by_fn_ctx: Dict[Tuple[str, str], List[MemoryAccessSite]] = {}
        for acc in accesses:
            if acc.location.canonical_id in has_concurrent_writer:
                by_fn_ctx.setdefault(
                    (acc.thread_ctx.thread_id, acc.point.function_name), []
                ).append(acc)

        findings: List[AtomicityViolationCandidate] = []
        seen_keys: Set[Tuple[str, str, int, int]] = set()

        for (tid, fn_name), fn_accesses in by_fn_ctx.items():
            fn = self.module.get_function(fn_name)
            if fn is None or fn.is_declaration:
                continue
            reads_by_reg: Dict[IRRegister, MemoryAccessSite] = {}
            for acc in fn_accesses:
                if acc.value_reg is not None and acc.kind == AccessKind.READ:
                    reads_by_reg[acc.value_reg] = acc

            if not reads_by_reg:
                continue

            # Propagate SSA load dependencies forward through function instructions + local allocas
            reg_deps: Dict[IRRegister, Set[MemoryAccessSite]] = {
                r: {site} for r, site in reads_by_reg.items()
            }
            slot_deps: Dict[IRRegister, Set[MemoryAccessSite]] = {}

            def deps_of_val(v: Optional[IRValue]) -> Set[MemoryAccessSite]:
                if isinstance(v, IRRegister):
                    return set(reg_deps.get(v, set()))
                return set()

            fn.rebuild_cfg_edges()
            cfg = fn.to_cfg_graph()
            rpo = cfg.reverse_postorder(fn.entry_block)
            dom = fn.dominator_tree() if fn.entry_block in fn.blocks else None

            # Two passes over RPO suffice to propagate loop/phi dependencies cleanly
            for _ in range(2):
                for blk_lbl in rpo:
                    blk = fn.blocks[blk_lbl]
                    for ins in blk.instructions:
                        if ins.opcode == IROpcode.PHI and ins.result is not None:
                            d: Set[MemoryAccessSite] = set()
                            for _, iv in ins.phi_incoming:
                                d.update(deps_of_val(iv))
                            if d:
                                reg_deps.setdefault(ins.result, set()).update(d)
                        elif ins.opcode == IROpcode.STORE and len(ins.operands) >= 2:
                            dst = ins.operands[1]
                            if isinstance(dst, IRRegister):
                                d = deps_of_val(ins.operands[0])
                                if d:
                                    slot_deps.setdefault(dst, set()).update(d)
                        elif ins.opcode == IROpcode.LOAD and ins.result is not None and ins.operands:
                            src = ins.operands[0]
                            if isinstance(src, IRRegister) and src in slot_deps:
                                reg_deps.setdefault(ins.result, set()).update(slot_deps[src])
                        elif ins.result is not None:
                            d = set()
                            for op in ins.operands:
                                d.update(deps_of_val(op))
                            if d:
                                reg_deps.setdefault(ins.result, set()).update(d)

            # Collect branch control dependencies (block -> list of (cond_deps, br_span, cond_blk))
            block_ctrl_deps: Dict[str, List[Tuple[MemoryAccessSite, Optional[SourceSpan], str]]] = {}
            if dom is not None:
                for blk_lbl in rpo:
                    term = fn.blocks[blk_lbl].terminator
                    if term is not None and term.opcode == IROpcode.COND_BR and term.operands:
                        cdeps = deps_of_val(term.operands[0])
                        if not cdeps:
                            continue
                        for tgt_blk in term.targets:
                            # If blk_lbl dominates tgt_blk and tgt_blk only entered from blk_lbl
                            if len(fn.blocks[tgt_blk].predecessors) == 1 and dom.dominates(blk_lbl, tgt_blk):
                                for target_candidate in rpo:
                                    if dom.dominates(tgt_blk, target_candidate):
                                        for cdep in cdeps:
                                            block_ctrl_deps.setdefault(target_candidate, []).append(
                                                (cdep, term.span, blk_lbl)
                                            )

            # Check each write access against SSA data deps and control deps on aliasing location
            for w in fn_accesses:
                if w.kind != AccessKind.WRITE:
                    continue
                if w.in_atomic_region:
                    continue

                # 1. Data-dependent RMW check (`r` -> compute -> `w`)
                data_reads = deps_of_val(w.stored_val)
                for r in data_reads:
                    if not r.location.may_alias(w.location):
                        continue
                    pat = self._classify_atomicity_gap(r, w)
                    if pat is None:
                        continue
                    r_line = r.span.start.line if r.span else 0
                    w_line = w.span.start.line if w.span else 0
                    k = (w.location.canonical_id, fn_name, r_line, w_line)
                    if k not in seen_keys:
                        seen_keys.add(k)
                        findings.append(
                            AtomicityViolationCandidate(
                                location=w.location,
                                thread_ctx=w.thread_ctx,
                                read_site=r,
                                write_site=w,
                                pattern=pat,
                            )
                        )

                # 2. Control-dependent TOCTOU check (`r` -> `if (cond(r))` -> `w`)
                ctrl_list = block_ctrl_deps.get(w.point.block_label, ())
                # Double-checked locking: if a guarding read on the same location shares w's epoch, clean!
                has_recheck_in_epoch = any(
                    r2.location.may_alias(w.location)
                    and self._classify_atomicity_gap(r2, w, is_toctou=True) is None
                    for r2, _, _ in ctrl_list
                )
                if has_recheck_in_epoch:
                    continue
                for r, br_span, _ in ctrl_list:
                    if not r.location.may_alias(w.location):
                        continue
                    pat = self._classify_atomicity_gap(r, w, is_toctou=True)
                    if pat is None:
                        continue
                    r_line = r.span.start.line if r.span else 0
                    w_line = w.span.start.line if w.span else 0
                    k = (w.location.canonical_id, fn_name, r_line, w_line)
                    if k not in seen_keys:
                        seen_keys.add(k)
                        findings.append(
                            AtomicityViolationCandidate(
                                location=w.location,
                                thread_ctx=w.thread_ctx,
                                read_site=r,
                                write_site=w,
                                pattern=pat,
                                guard_span=br_span,
                            )
                        )

        return [self._atomicity_to_diagnostic(f) for f in findings]

    @staticmethod
    def _classify_atomicity_gap(
        r: MemoryAccessSite,
        w: MemoryAccessSite,
        is_toctou: bool = False,
    ) -> Optional[str]:
        if r.in_atomic_region and w.in_atomic_region:
            return None
        # Check if same lock held continuously in the same acquisition epoch
        for lid, (rmode, rep) in r.must_held.items():
            if not lid.is_singleton:
                continue
            if lid in w.must_held:
                wmode, wep = w.must_held[lid]
                if rep == wep and rmode.conflicts_with(wmode):
                    return None
                if rep != wep:
                    return "toctou_branch" if is_toctou else "split_critical_section"

        # Atomic load followed by atomic store without CAS/RMW
        if r.is_atomic and w.is_atomic and not r.must_held and not w.must_held:
            return "nonatomic_atomic_rmw"

        # Cross-lock or mixed locked/unlocked RMW/TOCTOU
        if r.must_held and w.must_held:
            return "cross_lock_rmw"
        if bool(r.must_held) != bool(w.must_held):
            return "partial_lock_rmw"
        return None

    def _atomicity_to_diagnostic(self, f: AtomicityViolationCandidate) -> Diagnostic:
        loc_id = f.location.canonical_id
        r, w = f.read_site, f.write_site
        pat_desc = {
            "split_critical_section": "read and write executed under separate lock acquisitions (unlocked gap in between)",
            "toctou_branch": "check-then-act condition evaluated under an earlier lock acquisition than the update",
            "nonatomic_atomic_rmw": "non-atomic read-modify-write split across atomic_load and atomic_store",
            "cross_lock_rmw": "read and write protected by different locks without continuous mutual exclusion",
            "partial_lock_rmw": "only one side of read-modify-write holds a protecting lock",
        }.get(f.pattern, "non-atomic read-modify-write across critical sections")

        sec: List[Tuple[str, SourceSpan]] = []
        if r.span is not None:
            sec.append(("initial shared read here", r.span))
        if f.guard_span is not None and f.guard_span != r.span:
            sec.append(("branch decision based on stale read", f.guard_span))

        conf = Confidence.HIGH if f.pattern in ("split_critical_section", "toctou_branch", "nonatomic_atomic_rmw") else Confidence.MEDIUM
        remed = (
            f"Use an atomic RMW/CAS operation (atomic_fetch_add / atomic_compare_exchange_strong) on '{loc_id}'."
            if f.pattern == "nonatomic_atomic_rmw"
            else f"Keep a single continuous lock acquisition spanning both the read/check and update of '{loc_id}'."
        )
        return Diagnostic(
            category=BugCategory.ATOMICITY_VIOLATION,
            severity=BugSeverity.HIGH,
            confidence=conf,
            engine=EngineSource.LOCK_GRAPH,
            message=(
                f"Atomicity violation on '{loc_id}' in '{w.point.function_name}': {pat_desc}."
            ),
            function_name=w.point.function_name,
            span=w.span,
            secondary_spans=sec,
            witness=[
                WitnessStep(
                    1,
                    f.thread_ctx.thread_id,
                    r.point.function_name,
                    f"Reads '{loc_id}'",
                    span=r.span,
                    lockset=tuple(sorted(l.canonical_id for l in r.must_held)),
                ),
                WitnessStep(
                    2,
                    f.thread_ctx.thread_id,
                    w.point.function_name,
                    f"Writes '{loc_id}' depending on earlier read ({f.pattern})",
                    span=w.span,
                    lockset=tuple(sorted(l.canonical_id for l in w.must_held)),
                ),
            ],
            counterexample=Counterexample(
                failing_expression=f"nonatomic_rmw({loc_id})",
                thread_schedule=[
                    (f.thread_ctx.thread_id, r.point.instr_id),
                    ("<interfering_thread>", 0),
                    (f.thread_ctx.thread_id, w.point.instr_id),
                ],
            ),
            remediation=remed,
            metadata={"pattern": f.pattern, "location": loc_id},
        )

    def _analyze_order_violations(
        self,
        accesses: List[MemoryAccessSite],
        teardown_sites: List[
            Tuple[ThreadContext, MemoryLocationId, ProgramPoint, ProgramPoint, Optional[SourceSpan], str]
        ],
    ) -> List[Diagnostic]:
        """Detect pre-join teardown and post-spawn pointer initialization order defects."""
        diags: List[Diagnostic] = []
        seen: Set[Tuple[str, str, int]] = set()

        # 1. Pre-join free/destroy while concurrent child accesses the base object
        for p_ctx, td_loc, td_pt, td_root_pt, td_span, op_lbl in teardown_sites:
            td_base = td_loc.base_object_id
            for acc in accesses:
                if acc.thread_ctx == p_ctx:
                    continue
                if acc.location.base_object_id != td_base:
                    continue
                if not self.hb.may_events_be_concurrent(
                    p_ctx, td_root_pt, acc.thread_ctx, acc.root_point
                ):
                    continue
                line = td_span.start.line if td_span else 0
                key = ("teardown", td_loc.canonical_id, line)
                if key in seen:
                    continue
                seen.add(key)
                sec = [("concurrent child access here", acc.span)] if acc.span else []
                diags.append(
                    Diagnostic(
                        category=BugCategory.ORDER_VIOLATION,
                        severity=BugSeverity.CRITICAL,
                        confidence=Confidence.HIGH,
                        engine=EngineSource.LOCK_GRAPH,
                        message=(
                            f"Thread order violation: '{p_ctx.thread_id}' calls {op_lbl}() on "
                            f"'{td_loc.canonical_id}' while thread '{acc.thread_ctx.thread_id}' may still "
                            f"access '{acc.location.canonical_id}' (missing pthread_join before teardown)."
                        ),
                        function_name=td_pt.function_name,
                        span=td_span,
                        secondary_spans=sec,
                        witness=[
                            WitnessStep(
                                1,
                                acc.thread_ctx.thread_id,
                                acc.point.function_name,
                                f"May access '{acc.location.canonical_id}' concurrently",
                                span=acc.span,
                            ),
                            WitnessStep(
                                2,
                                p_ctx.thread_id,
                                td_pt.function_name,
                                f"Calls {op_lbl}() on '{td_loc.canonical_id}' before thread completion",
                                span=td_span,
                            ),
                        ],
                        remediation=(
                            f"Join thread '{acc.thread_ctx.thread_id}' via pthread_join before calling "
                            f"{op_lbl}() on '{td_loc.canonical_id}'."
                        ),
                    )
                )

        # 2. Post-spawn pointer initialization race (parent writes pointer/alloc AFTER spawning child
        # that reads/dereferences the same location without lock/atomic sync)
        for p_acc in accesses:
            if not p_acc.is_write or p_acc.must_held or p_acc.is_atomic_access:
                continue
            # Check if parent stores a pointer or MALLOC result after spawning a child
            stored_is_ptr = (
                p_acc.stored_val is not None and isinstance(p_acc.stored_val.ir_type, PointerType)
            )
            if not stored_is_ptr:
                continue
            for c_acc in accesses:
                if c_acc.thread_ctx.parent_thread_id != p_acc.thread_ctx.thread_id:
                    continue
                if not p_acc.location.may_alias(c_acc.location):
                    continue
                if c_acc.must_held or c_acc.is_atomic_access:
                    continue
                # Must NOT be strictly before spawn (i.e. happens after spawn!)
                spawn_pt = c_acc.thread_ctx.root_spawn_point
                if spawn_pt is None:
                    continue
                if self.hb.strictly_before_spawn(
                    p_acc.thread_ctx.entry_function, p_acc.root_point, spawn_pt
                ):
                    continue
                if not self.hb.may_events_be_concurrent(
                    p_acc.thread_ctx, p_acc.root_point, c_acc.thread_ctx, c_acc.root_point
                ):
                    continue
                line = p_acc.span.start.line if p_acc.span else 0
                key = ("post_spawn_init", p_acc.location.canonical_id, line)
                if key in seen:
                    continue
                seen.add(key)
                sec = [("child thread reads uninitialized pointer here", c_acc.span)] if c_acc.span else []
                diags.append(
                    Diagnostic(
                        category=BugCategory.ORDER_VIOLATION,
                        severity=BugSeverity.HIGH,
                        confidence=Confidence.HIGH,
                        engine=EngineSource.LOCK_GRAPH,
                        message=(
                            f"Initialization order violation: '{p_acc.thread_ctx.thread_id}' initializes "
                            f"pointer '{p_acc.location.canonical_id}' after spawning '{c_acc.thread_ctx.thread_id}', "
                            f"which accesses it concurrently."
                        ),
                        function_name=p_acc.point.function_name,
                        span=p_acc.span,
                        secondary_spans=sec,
                        witness=[
                            WitnessStep(
                                1,
                                p_acc.thread_ctx.thread_id,
                                spawn_pt.function_name,
                                f"Spawns child '{c_acc.thread_ctx.thread_id}'",
                                span=c_acc.thread_ctx.spawn_span,
                            ),
                            WitnessStep(
                                2,
                                p_acc.thread_ctx.thread_id,
                                p_acc.point.function_name,
                                f"Initializes '{p_acc.location.canonical_id}' after pthread_create",
                                span=p_acc.span,
                            ),
                            WitnessStep(
                                3,
                                c_acc.thread_ctx.thread_id,
                                c_acc.point.function_name,
                                f"Reads '{c_acc.location.canonical_id}' concurrently",
                                span=c_acc.span,
                            ),
                        ],
                        remediation=(
                            f"Initialize '{p_acc.location.canonical_id}' completely BEFORE calling "
                            f"pthread_create, or synchronize via mutex/condvar."
                        ),
                    )
                )

        return diags

    def _analyze_condvar_misuse(
        self,
        ops: List[_BoundCondVarOp],
    ) -> List[Diagnostic]:
        diags: List[Diagnostic] = []
        assoc_mutexes: Dict[CondVarId, Set[LockId]] = {}
        for op in ops:
            if op.op_kind == "wait" and op.mutex_id is not None:
                assoc_mutexes.setdefault(op.condvar_id, set()).add(op.mutex_id)

        seen: Set[Tuple[str, str, str, int]] = set()
        for op in ops:
            line = op.span.start.line if op.span else 0
            if op.op_kind == "wait":
                # 1. Calling pthread_cond_wait without holding associated mutex
                if op.mutex_id is not None:
                    held_mode = op.held_locks.get(op.mutex_id)
                    if held_mode is None or held_mode != LockAcquisitionMode.EXCLUSIVE:
                        k = ("wait_no_lock", op.condvar_id.canonical_id, op.point.function_name, line)
                        if k not in seen:
                            seen.add(k)
                            held_str = ", ".join(sorted(l.canonical_id for l in op.held_locks)) or "none"
                            diags.append(
                                Diagnostic(
                                    category=BugCategory.CONDVAR_MISUSE,
                                    severity=BugSeverity.CRITICAL,
                                    confidence=Confidence.HIGH,
                                    engine=EngineSource.LOCK_GRAPH,
                                    message=(
                                        f"Condition variable misuse: pthread_cond_wait(&{op.condvar_id.canonical_id}, "
                                        f"&{op.mutex_id.canonical_id}) called without exclusively holding mutex "
                                        f"'{op.mutex_id.canonical_id}' (currently held: {held_str})."
                                    ),
                                    function_name=op.point.function_name,
                                    span=op.span,
                                    witness=[
                                        WitnessStep(
                                            1,
                                            op.thread_ctx.thread_id,
                                            op.point.function_name,
                                            f"Calls pthread_cond_wait without holding '{op.mutex_id.canonical_id}'",
                                            span=op.span,
                                            lockset=tuple(sorted(l.canonical_id for l in op.held_locks)),
                                        )
                                    ],
                                    remediation=(
                                        f"Acquire mutex '{op.mutex_id.canonical_id}' via pthread_mutex_lock "
                                        f"before entering the wait loop and calling pthread_cond_wait."
                                    ),
                                )
                            )

                # 2. Calling pthread_cond_wait outside a loop (spurious wakeup vulnerability)
                if not op.in_loop:
                    k = ("wait_no_loop", op.condvar_id.canonical_id, op.point.function_name, line)
                    if k not in seen:
                        seen.add(k)
                        diags.append(
                            Diagnostic(
                                category=BugCategory.CONDVAR_MISUSE,
                                severity=BugSeverity.HIGH,
                                confidence=Confidence.HIGH,
                                engine=EngineSource.LOCK_GRAPH,
                                message=(
                                    f"Condition variable misuse: pthread_cond_wait on '{op.condvar_id.canonical_id}' "
                                    f"is not enclosed in a predicate-checking while loop (vulnerable to spurious "
                                    f"wakeups and stolen signals)."
                                ),
                                function_name=op.point.function_name,
                                span=op.span,
                                witness=[
                                    WitnessStep(
                                        1,
                                        op.thread_ctx.thread_id,
                                        op.point.function_name,
                                        f"Calls pthread_cond_wait outside a loop",
                                        span=op.span,
                                        lockset=tuple(sorted(l.canonical_id for l in op.held_locks)),
                                    )
                                ],
                                remediation=(
                                    "Replace `if (!predicate)` with `while (!predicate)` around pthread_cond_wait "
                                    "so the condition is always re-verified after wakeup."
                                ),
                            )
                        )

                # 3. Multiple distinct mutexes associated with same condvar
                mus = assoc_mutexes.get(op.condvar_id, set())
                if len(mus) > 1:
                    k = ("multi_mutex", op.condvar_id.canonical_id, op.point.function_name, line)
                    if k not in seen:
                        seen.add(k)
                        mu_names = ", ".join(sorted(m.canonical_id for m in mus))
                        diags.append(
                            Diagnostic(
                                category=BugCategory.CONDVAR_MISUSE,
                                severity=BugSeverity.HIGH,
                                confidence=Confidence.HIGH,
                                engine=EngineSource.LOCK_GRAPH,
                                message=(
                                    f"Condition variable '{op.condvar_id.canonical_id}' is bound to multiple "
                                    f"distinct mutexes ({mu_names}), violating POSIX condvar semantics."
                                ),
                                function_name=op.point.function_name,
                                span=op.span,
                                remediation="Use exactly one dedicated mutex consistently with each condition variable.",
                            )
                        )

            elif op.op_kind in ("signal", "broadcast"):
                expected_mus = assoc_mutexes.get(op.condvar_id, set())
                held_set = {
                    lid
                    for lid, mode in op.held_locks.items()
                    if mode == LockAcquisitionMode.EXCLUSIVE
                }
                if expected_mus:
                    if not (held_set & expected_mus):
                        k = ("signal_no_assoc_mu", op.condvar_id.canonical_id, op.point.function_name, line)
                        if k not in seen:
                            seen.add(k)
                            exp_str = ", ".join(sorted(m.canonical_id for m in expected_mus))
                            diags.append(
                                Diagnostic(
                                    category=BugCategory.LOST_WAKEUP,
                                    severity=BugSeverity.HIGH,
                                    confidence=Confidence.HIGH,
                                    engine=EngineSource.LOCK_GRAPH,
                                    message=(
                                        f"Potential lost wakeup / condvar misuse: pthread_cond_{op.op_kind} on "
                                        f"'{op.condvar_id.canonical_id}' called without holding associated mutex "
                                        f"({exp_str})."
                                    ),
                                    function_name=op.point.function_name,
                                    span=op.span,
                                    witness=[
                                        WitnessStep(
                                            1,
                                            op.thread_ctx.thread_id,
                                            op.point.function_name,
                                            f"Signals '{op.condvar_id.canonical_id}' without holding '{exp_str}'",
                                            span=op.span,
                                            lockset=tuple(sorted(l.canonical_id for l in op.held_locks)),
                                        )
                                    ],
                                    remediation=(
                                        f"Hold mutex '{exp_str}' when updating the predicate and calling "
                                        f"pthread_cond_{op.op_kind} to prevent missed wakeups."
                                    ),
                                )
                            )
                elif not held_set:
                    k = ("signal_unlocked", op.condvar_id.canonical_id, op.point.function_name, line)
                    if k not in seen:
                        seen.add(k)
                        diags.append(
                            Diagnostic(
                                category=BugCategory.LOST_WAKEUP,
                                severity=BugSeverity.MEDIUM,
                                confidence=Confidence.MEDIUM,
                                engine=EngineSource.LOCK_GRAPH,
                                message=(
                                    f"Potential lost wakeup: pthread_cond_{op.op_kind} on "
                                    f"'{op.condvar_id.canonical_id}' called without holding any mutex."
                                ),
                                function_name=op.point.function_name,
                                span=op.span,
                                witness=[
                                    WitnessStep(
                                        1,
                                        op.thread_ctx.thread_id,
                                        op.point.function_name,
                                        f"Calls pthread_cond_{op.op_kind} with empty lockset",
                                        span=op.span,
                                        lockset=(),
                                    )
                                ],
                                remediation=(
                                    f"Acquire the mutex protecting the predicate associated with "
                                    f"'{op.condvar_id.canonical_id}' before signaling."
                                ),
                            )
                        )

        return diags


__all__ = [
    "AccessKind",
    "AtomicityViolationCandidate",
    "MemoryAccessSite",
    "OrderViolationCandidate",
    "RaceCandidate",
    "StaticRaceDetector",
]
