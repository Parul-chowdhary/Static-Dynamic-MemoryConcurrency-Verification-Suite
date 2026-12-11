"""WTO chaotic fixpoint engine, k-CFA interprocedural summary analysis, and AbstractInterpreter.

Features:
- Bourdoncle Weak Topological Ordering (reusing ``memcon_verify.core.graph.WeakTopologicalOrdering``)
- Delayed widening with threshold collection + descending narrowing passes
- Context-sensitive ``k``-CFA interprocedural engine with summary caching & recursion handling
- Thread entry analysis for functions spawned via ``THREAD_SPAWN``
- Full defect detection: memory leaks, potential leaks (overwrite & early return), UAF,
  double free, invalid free, null dereference, buffer overflow/underflow, alloc size
  overflow, uninitialized read, dangling stack return, division by zero, signed overflow,
  assertion failure, and unreachable code
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from ..core.config import AbstractInterpConfig
from ..core.diagnostics import (
    BugCategory,
    BugSeverity,
    Confidence,
    Diagnostic,
    DiagnosticCollection,
    EngineSource,
    WitnessStep,
)
from ..core.graph import WeakTopologicalOrdering, WTOComponent, WTOElement, WTOVertex
from ..core.source import SourceSpan
from ..core.telemetry import AnalysisMetrics, BudgetTracker
from ..core.types import DataLayout, PointerType
from ..frontend.ir import (
    IRConst,
    IRFunction,
    IRGlobalVar,
    IRInstruction,
    IRModule,
    IROpcode,
    IRRegister,
    IRValue,
)
from ..frontend.points_to_prepass import (
    AbstractLocation,
    AndersenPointsToAnalyzer,
    MemoryRegionKind,
    PointsToResult,
)
from .concurrency_domain import ConcurrencyDomain, EscapeState
from .heap_domain import (
    AbstractMemValue,
    AbstractPtr,
    AllocSiteState,
    Cardinality,
    HeapDomain,
    InitState,
    Nullability,
    OwnershipState,
    PtrTarget,
    TypestateFlag,
)
from .interval import DEFAULT_THRESHOLDS, Interval, is_inf
from .lattice import AbstractDomain
from .octagon import OctagonDomain
from .transfer import (
    AbstractState,
    AbstractTransformer,
    ScalarValue,
    SingleAbstractState,
    TransferContext,
    val_key,
)


@dataclass
class FunctionSummary:
    """Cached interprocedural input->output summary for a single callee context."""

    callee_name: str
    return_scalar: ScalarValue
    return_ptr: AbstractPtr
    out_heap: HeapDomain
    out_concurrency: ConcurrencyDomain
    return_outcomes: List[Tuple[ScalarValue, AbstractPtr, HeapDomain, ConcurrencyDomain]] = field(
        default_factory=list
    )
    escaped_or_freed_sites: Dict[str, OwnershipState] = field(default_factory=dict)
    diagnostics: List[Diagnostic] = field(default_factory=list)


@dataclass
class AbstractInterpResult:
    """Complete result bundle produced by :class:`AbstractInterpreter`."""

    diagnostics: List[Diagnostic] = field(default_factory=list)
    function_states: Dict[str, Dict[str, Dict[str, AbstractState]]] = field(default_factory=dict)
    loop_invariants: Dict[str, Dict[str, AbstractState]] = field(default_factory=dict)
    unreachable_blocks: Dict[str, List[str]] = field(default_factory=dict)
    metrics: AnalysisMetrics = field(default_factory=AnalysisMetrics)


CallString = Tuple[Tuple[str, int], ...]


class AbstractInterpreter:
    """Sound WTO-based Abstract Interpretation Engine with k-CFA interprocedural summaries."""

    def __init__(
        self,
        config: Optional[AbstractInterpConfig] = None,
        layout: Optional[DataLayout] = None,
        time_budget_seconds: float = 60.0,
    ) -> None:
        self.config = config or AbstractInterpConfig()
        self.layout = layout or DataLayout()
        self.time_budget_seconds = time_budget_seconds
        self.transformer = AbstractTransformer(self.config, self.layout)

    def analyze(
        self,
        module: IRModule,
        points_to: Optional[PointsToResult] = None,
    ) -> AbstractInterpResult:
        """Analyze ``module`` and return converged states, loop invariants, and diagnostics."""
        t_start = time.perf_counter()
        metrics = AnalysisMetrics()
        if not self.config.enabled:
            return AbstractInterpResult(metrics=metrics)

        if points_to is None:
            with metrics.measure("points_to_prepass"):
                points_to = AndersenPointsToAnalyzer(module).solve()

        module.rebuild_call_graph()
        budget = BudgetTracker(max_seconds=self.time_budget_seconds)
        diag_collection = DiagnosticCollection()
        fn_states: Dict[str, Dict[str, Dict[str, AbstractState]]] = {}
        loop_invs: Dict[str, Dict[str, AbstractState]] = {}
        unreach_map: Dict[str, List[str]] = {}
        summary_cache: Dict[Tuple[Any, ...], FunctionSummary] = {}
        analyzed_funcs: Set[str] = set()

        with metrics.measure("abstract_interpretation") as pm:
            roots = self._determine_entry_roots(module)
            for root_fn in roots:
                if budget.is_exceeded():
                    break
                if root_fn.name in analyzed_funcs:
                    continue
                entry_state = self._build_initial_state(module, root_fn, points_to)
                self._analyze_function_ctx(
                    module=module,
                    fn=root_fn,
                    entry_state=entry_state,
                    points_to=points_to,
                    call_string=(),
                    active_stack=(root_fn.name,),
                    summary_cache=summary_cache,
                    diag_collection=diag_collection,
                    fn_states=fn_states,
                    loop_invs=loop_invs,
                    unreach_map=unreach_map,
                    analyzed_funcs=analyzed_funcs,
                    budget=budget,
                    phase_metrics=pm,
                )

            # Analyze any remaining functions (e.g. thread entries not directly called or unreachable cycles)
            for fn in module.defined_functions():
                if budget.is_exceeded():
                    break
                if fn.name not in analyzed_funcs:
                    entry_state = self._build_initial_state(module, fn, points_to)
                    self._analyze_function_ctx(
                        module=module,
                        fn=fn,
                        entry_state=entry_state,
                        points_to=points_to,
                        call_string=(),
                        active_stack=(fn.name,),
                        summary_cache=summary_cache,
                        diag_collection=diag_collection,
                        fn_states=fn_states,
                        loop_invs=loop_invs,
                        unreach_map=unreach_map,
                        analyzed_funcs=analyzed_funcs,
                        budget=budget,
                        phase_metrics=pm,
                    )

            pm.items_analyzed = len(analyzed_funcs)

        metrics.total_duration_seconds = time.perf_counter() - t_start
        return AbstractInterpResult(
            diagnostics=diag_collection.sorted_items(),
            function_states=fn_states,
            loop_invariants=loop_invs,
            unreachable_blocks=unreach_map,
            metrics=metrics,
        )

    @staticmethod
    def _determine_entry_roots(module: IRModule) -> List[IRFunction]:
        """Select root entry functions: ``main``, ``in_degree == 0`` functions, and thread entries."""
        defined = module.defined_functions()
        by_name = {f.name: f for f in defined}
        roots: List[IRFunction] = []
        seen: Set[str] = set()

        def add_root(fn: Optional[IRFunction]) -> None:
            if fn is not None and not fn.is_declaration and fn.name not in seen:
                seen.add(fn.name)
                roots.append(fn)

        add_root(by_name.get("main"))
        for fn in defined:
            if not module.call_graph.has_node(fn.name) or not module.call_graph.predecessors(fn.name):
                add_root(fn)
        return roots

    def _build_initial_state(
        self,
        module: IRModule,
        fn: IRFunction,
        points_to: PointsToResult,
        arg_override: Optional[List[Tuple[ScalarValue, AbstractPtr]]] = None,
        base_heap: Optional[HeapDomain] = None,
        base_concurrency: Optional[ConcurrencyDomain] = None,
    ) -> AbstractState:
        """Construct function entry state including globals, parameters, and prepass escapes."""
        sites: Dict[str, AllocSiteState] = dict(base_heap.sites) if base_heap is not None else {}
        ptrs: Dict[str, AbstractPtr] = dict(base_heap.ptrs) if base_heap is not None else {}
        cells: Dict[Tuple[str, str], AbstractMemValue] = dict(base_heap.cells) if base_heap is not None else {}
        escapes: Dict[str, EscapeState] = dict(base_concurrency.escapes) if base_concurrency is not None else {}

        # 1. Seed globals
        for gname, gvar in module.globals.items():
            sid = f"global:{gname}"
            if sid not in sites:
                sz = max(1, gvar.value_type.size_bytes(self.layout))
                sites[sid] = AllocSiteState(
                    site_id=sid,
                    kind=MemoryRegionKind.GLOBAL_VAR,
                    function_name="<global>",
                    alloc_size=Interval.const(sz),
                    ownership=OwnershipState.of(TypestateFlag.SHARED_ESCAPED),
                    cardinality=Cardinality.ONE,
                    init_state=InitState.INIT,
                    alloc_span=gvar.span,
                )
            escapes[sid] = EscapeState.THREAD_ESCAPED
            if isinstance(gvar.initializer, IRConst) and isinstance(gvar.initializer.value, int):
                cells.setdefault(
                    (sid, "@0"),
                    AbstractMemValue(
                        ScalarValue.const(gvar.initializer.value).strided, AbstractPtr.top()
                    ),
                )

        # Seed escaped locations from Andersen prepass
        for loc in points_to.thread_shared_locations:
            escapes[loc.loc_id] = EscapeState.THREAD_ESCAPED

        # 2. Seed function parameters
        scalars: Dict[str, ScalarValue] = {}
        oct_d = OctagonDomain.top()
        for idx, param in enumerate(fn.parameters):
            pk = val_key(fn.name, param.register)
            if arg_override is not None and idx < len(arg_override):
                arg_sc, arg_ptr = arg_override[idx]
                if isinstance(param.ir_type, PointerType):
                    ptrs[pk] = arg_ptr
                else:
                    scalars[pk] = arg_sc
                    if self.config.enable_octagon_domain:
                        oct_d = oct_d.assign_interval(pk, arg_sc.interval)
            else:
                if isinstance(param.ir_type, PointerType):
                    psid = f"param:{fn.name}.{param.name}"
                    if psid not in sites:
                        sites[psid] = AllocSiteState(
                            site_id=psid,
                            kind=MemoryRegionKind.PARAM_EXTERNAL,
                            function_name=fn.name,
                            alloc_size=Interval.non_negative(),
                            ownership=OwnershipState.of(TypestateFlag.SHARED_ESCAPED),
                            cardinality=Cardinality.MANY,
                            init_state=InitState.INIT,
                        )
                    ptrs[pk] = AbstractPtr.to_site(
                        psid, Interval.const(0), nullability=Nullability.MAYBE_NULL
                    )
                else:
                    sv = ScalarValue.from_type(param.ir_type)
                    scalars[pk] = sv
                    if self.config.enable_octagon_domain:
                        oct_d = oct_d.assign_interval(pk, sv.interval)

        from .lattice import FunctionalEnv
        from .transfer import _SCALAR_TOP

        sc_env = FunctionalEnv(scalars, default_value=_SCALAR_TOP)
        hp = HeapDomain(sites, ptrs, cells)
        cc = (
            ConcurrencyDomain(
                base_concurrency.lockset,
                escapes,
                base_concurrency.threads,
                base_concurrency.atomics,
            )
            if base_concurrency is not None
            else ConcurrencyDomain(escapes=escapes)
        )
        single = SingleAbstractState(sc_env, oct_d, hp, cc)
        return AbstractState.from_single(single, max_partitions=self.config.disjunctive_branch_limit)

    def _analyze_function_ctx(
        self,
        *,
        module: IRModule,
        fn: IRFunction,
        entry_state: AbstractState,
        points_to: PointsToResult,
        call_string: CallString,
        active_stack: Tuple[str, ...],
        summary_cache: Dict[Tuple[Any, ...], FunctionSummary],
        diag_collection: DiagnosticCollection,
        fn_states: Dict[str, Dict[str, Dict[str, AbstractState]]],
        loop_invs: Dict[str, Dict[str, AbstractState]],
        unreach_map: Dict[str, List[str]],
        analyzed_funcs: Set[str],
        budget: BudgetTracker,
        phase_metrics: Any,
    ) -> FunctionSummary:
        """Run WTO fixpoint analysis on ``fn`` in context ``call_string``."""
        analyzed_funcs.add(fn.name)
        if fn.is_declaration or fn.entry_block not in fn.blocks:
            return FunctionSummary(
                callee_name=fn.name,
                return_scalar=ScalarValue.from_type(fn.return_type),
                return_ptr=AbstractPtr.top(),
                out_heap=HeapDomain.top(),
                out_concurrency=ConcurrencyDomain.top(),
            )

        cfg = fn.to_cfg_graph()
        wto = WeakTopologicalOrdering(cfg, fn.entry_block)
        thresholds = self._collect_thresholds(fn)
        def_map = fn.def_map()
        wto_heads = wto.heads()

        in_states: Dict[str, AbstractState] = {
            lbl: AbstractState.bottom(self.config.disjunctive_branch_limit) for lbl in fn.block_order
        }
        out_states: Dict[str, AbstractState] = {
            lbl: AbstractState.bottom(self.config.disjunctive_branch_limit) for lbl in fn.block_order
        }
        edge_states: Dict[Tuple[str, str], AbstractState] = {}
        in_states[fn.entry_block] = entry_state

        def make_call_handler(emit_diags: bool) -> Any:
            def handler(
                ins: IRInstruction, s: SingleAbstractState, blk_lbl: str
            ) -> Tuple[List[SingleAbstractState], List[Diagnostic]]:
                return self._handle_call_instruction(
                    module=module,
                    caller_fn=fn,
                    ins=ins,
                    caller_state=s,
                    points_to=points_to,
                    call_string=call_string,
                    active_stack=active_stack,
                    summary_cache=summary_cache,
                    diag_collection=diag_collection if emit_diags else None,
                    fn_states=fn_states,
                    loop_invs=loop_invs,
                    unreach_map=unreach_map,
                    analyzed_funcs=analyzed_funcs,
                    budget=budget,
                    phase_metrics=phase_metrics,
                )

            return handler

        scratch_ctx = TransferContext(
            module=module,
            function=fn,
            points_to=points_to,
            config=self.config,
            layout=self.layout,
            def_map=def_map,
            call_handler=make_call_handler(emit_diags=False),
        )

        def eval_block_node(lbl: str, ctx: TransferContext) -> AbstractState:
            blk = fn.blocks[lbl]
            if lbl == fn.entry_block:
                in_st = entry_state
            else:
                incoming: List[AbstractState] = []
                for p in blk.predecessors:
                    es = edge_states.get((p, lbl))
                    if es is not None and not es.is_bottom():
                        incoming.append(es)
                in_st = (
                    AbstractDomain.join_many(
                        AbstractState.bottom(self.config.disjunctive_branch_limit), incoming
                    )
                    if incoming
                    else AbstractState.bottom(self.config.disjunctive_branch_limit)
                )
            in_states[lbl] = in_st
            pred_edge_map = {p: edge_states[(p, lbl)] for p in blk.predecessors if (p, lbl) in edge_states}
            out_st = self.transformer.execute_block(blk, in_st, ctx, pred_states=pred_edge_map)
            out_states[lbl] = out_st
            for succ in blk.successors:
                edge_states[(lbl, succ)] = self.transformer.refine_terminator_edge(
                    blk.terminator, lbl, succ, out_st, ctx
                )
            phase_metrics.steps += 1
            return in_st

        def compute_head_incoming(head_lbl: str) -> AbstractState:
            if head_lbl == fn.entry_block:
                return entry_state
            blk = fn.blocks[head_lbl]
            incoming = [
                edge_states[(p, head_lbl)]
                for p in blk.predecessors
                if (p, head_lbl) in edge_states and not edge_states[(p, head_lbl)].is_bottom()
            ]
            if not incoming:
                return AbstractState.bottom(self.config.disjunctive_branch_limit)
            return AbstractDomain.join_many(
                AbstractState.bottom(self.config.disjunctive_branch_limit), incoming
            )

        def stabilize_component(comp: WTOComponent[str], ctx: TransferContext, is_narrowing: bool = False) -> None:
            head = comp.head
            if not is_narrowing:
                # Ascending chaotic iteration with delayed threshold widening
                for it in range(self.config.max_fixpoint_iterations):
                    if budget.is_exceeded():
                        break
                    budget.tick()
                    new_in = compute_head_incoming(head)
                    old_in = in_states[head]
                    if it == 0:
                        next_in = new_in
                    elif new_in.leq(old_in):
                        break
                    elif it < self.config.widening_delay:
                        next_in = old_in.join(new_in)
                    else:
                        next_in = old_in.widen_with_thresholds(new_in, thresholds)
                        if it > self.config.widening_delay and next_in.leq(old_in):
                            break

                    in_states[head] = next_in
                    blk = fn.blocks[head]
                    pred_map = {p: edge_states[(p, head)] for p in blk.predecessors if (p, head) in edge_states}
                    out_st = self.transformer.execute_block(blk, next_in, ctx, pred_states=pred_map)
                    out_states[head] = out_st
                    for succ in blk.successors:
                        edge_states[(head, succ)] = self.transformer.refine_terminator_edge(
                            blk.terminator, head, succ, out_st, ctx
                        )
                    phase_metrics.steps += 1

                    for elem in comp.body:
                        if isinstance(elem, WTOVertex):
                            eval_block_node(elem.node, ctx)
                        else:
                            stabilize_component(elem, ctx, is_narrowing=False)

                # Descending narrowing passes
                for _n_it in range(self.config.narrowing_iterations):
                    if budget.is_exceeded():
                        break
                    new_in = compute_head_incoming(head)
                    old_in = in_states[head]
                    if new_in.is_bottom() or old_in.is_bottom():
                        break
                    narrowed = old_in.narrow_bounded(new_in)
                    if narrowed == old_in:
                        break
                    in_states[head] = narrowed
                    blk = fn.blocks[head]
                    pred_map = {p: edge_states[(p, head)] for p in blk.predecessors if (p, head) in edge_states}
                    out_st = self.transformer.execute_block(blk, narrowed, ctx, pred_states=pred_map)
                    out_states[head] = out_st
                    for succ in blk.successors:
                        edge_states[(head, succ)] = self.transformer.refine_terminator_edge(
                            blk.terminator, head, succ, out_st, ctx
                        )
                    for elem in comp.body:
                        if isinstance(elem, WTOVertex):
                            eval_block_node(elem.node, ctx)
                        else:
                            stabilize_component(elem, ctx, is_narrowing=True)
            else:
                new_in = compute_head_incoming(head)
                narrowed = in_states[head].narrow_bounded(new_in)
                in_states[head] = narrowed
                blk = fn.blocks[head]
                pred_map = {p: edge_states[(p, head)] for p in blk.predecessors if (p, head) in edge_states}
                out_st = self.transformer.execute_block(blk, narrowed, ctx, pred_states=pred_map)
                out_states[head] = out_st
                for succ in blk.successors:
                    edge_states[(head, succ)] = self.transformer.refine_terminator_edge(
                        blk.terminator, head, succ, out_st, ctx
                    )
                for elem in comp.body:
                    if isinstance(elem, WTOVertex):
                        eval_block_node(elem.node, ctx)
                    else:
                        stabilize_component(elem, ctx, is_narrowing=True)

        # Phase 1: Run WTO fixpoint convergence (no speculative intermediate diagnostics)
        for elem in wto.elements:
            if budget.is_exceeded():
                break
            if isinstance(elem, WTOVertex):
                eval_block_node(elem.node, scratch_ctx)
            else:
                stabilize_component(elem, scratch_ctx, is_narrowing=False)

        # Phase 2: Final converged checking pass emitting sound diagnostics
        check_ctx = TransferContext(
            module=module,
            function=fn,
            points_to=points_to,
            config=self.config,
            layout=self.layout,
            def_map=def_map,
            call_handler=make_call_handler(emit_diags=True),
        )
        ret_scalar = ScalarValue.bottom()
        ret_ptr = AbstractPtr.bottom()
        exit_heaps: List[HeapDomain] = []
        exit_concs: List[ConcurrencyDomain] = []
        raw_outcomes: List[Tuple[ScalarValue, AbstractPtr, HeapDomain, ConcurrencyDomain]] = []

        # Collect parameter pointer sites passed in so callee doesn't treat them as leaked
        caller_param_sites: Set[str] = set()
        for p in fn.parameters:
            if isinstance(p.ir_type, PointerType):
                pk = val_key(fn.name, p.register)
                caller_param_sites.update(entry_state.collapse().heap.get_ptr(pk).site_ids())

        for lbl in wto.flat_order():
            blk = fn.blocks[lbl]
            in_st = in_states[lbl]
            if in_st.is_bottom():
                continue
            pred_map = {p: edge_states[(p, lbl)] for p in blk.predecessors if (p, lbl) in edge_states}
            out_st = self.transformer.execute_block(blk, in_st, check_ctx, pred_states=pred_map)
            out_states[lbl] = out_st

            term = blk.terminator
            if term is not None and term.opcode == IROpcode.RET and not out_st.is_bottom():
                parts = out_st.partitioned.partitions
                n_parts = len(parts)
                for single in parts.values():
                    r_ptr: Optional[AbstractPtr] = None
                    r_sc = ScalarValue.from_type(fn.return_type)
                    if term.operands:
                        rv = term.operands[0]
                        if isinstance(fn.return_type, PointerType) or isinstance(rv.ir_type, PointerType):
                            r_ptr = self.transformer._eval_ptr(rv, single, check_ctx)
                            ret_ptr = ret_ptr.join(r_ptr)
                        else:
                            r_sc = self.transformer._eval_scalar(rv, single, check_ctx)
                            ret_scalar = ret_scalar.join(r_sc)
                    checked_heap, exit_hazards = single.heap.check_function_exit(
                        fn.name,
                        r_ptr,
                        out_param_sites=caller_param_sites,
                        report_potential_leaks=self.config.report_potential_leaks,
                    )
                    exit_heaps.append(checked_heap)
                    exit_concs.append(single.concurrency)
                    raw_outcomes.append(
                        (
                            r_sc,
                            r_ptr if r_ptr is not None else AbstractPtr.top(),
                            checked_heap,
                            single.concurrency,
                        )
                    )
                    for h in exit_hazards:
                        d = self.transformer._hazard_to_diag(h, fn.name, term.span)
                        if n_parts > 1 and d.confidence == Confidence.HIGH and h.category == BugCategory.MEMORY_LEAK:
                            d = replace(
                                d,
                                category=BugCategory.POTENTIAL_MEMORY_LEAK,
                                severity=BugSeverity.MEDIUM,
                                confidence=Confidence.MEDIUM,
                            )
                        check_ctx.diagnostics.append(d)

        # Unreachable user-code block reporting (only in top-level context to avoid specialization artifacts)
        unreachable_here: List[str] = []
        for lbl in fn.block_order:
            if lbl == fn.entry_block:
                continue
            if in_states[lbl].is_bottom():
                unreachable_here.append(lbl)
                if call_string == ():
                    self._maybe_report_unreachable(fn, lbl, check_ctx)

        for d in check_ctx.diagnostics:
            diag_collection.add(d)

        # Store states for top-level / primary visit
        if call_string == () or fn.name not in fn_states:
            fn_states[fn.name] = {"entry": in_states, "exit": out_states}
            loop_invs[fn.name] = {h: in_states[h] for h in wto_heads if h in in_states}
            unreach_map[fn.name] = unreachable_here

        # Analyze spawned thread entries with exact state captured at THREAD_SPAWN
        for t_fn_name, spawn_single, arg_ptr in check_ctx.spawn_events:
            t_fn = module.get_function(t_fn_name)
            if t_fn is not None and not t_fn.is_declaration and t_fn.name not in analyzed_funcs and t_fn.name not in active_stack:
                t_args: List[Tuple[ScalarValue, AbstractPtr]] = []
                if t_fn.parameters:
                    eff_ptr = AbstractPtr(
                        arg_ptr.targets,
                        Nullability.NOT_NULL if arg_ptr.targets else arg_ptr.nullability,
                        from_alloc_oom=arg_ptr.from_alloc_oom,
                    )
                    t_args.append((ScalarValue.top(), eff_ptr))
                t_init = self._build_initial_state(
                    module,
                    t_fn,
                    points_to,
                    arg_override=t_args if t_args else None,
                    base_heap=spawn_single.heap,
                    base_concurrency=ConcurrencyDomain(escapes=spawn_single.concurrency.escapes),
                )
                self._analyze_function_ctx(
                    module=module,
                    fn=t_fn,
                    entry_state=t_init,
                    points_to=points_to,
                    call_string=call_string,
                    active_stack=active_stack + (t_fn.name,),
                    summary_cache=summary_cache,
                    diag_collection=diag_collection,
                    fn_states=fn_states,
                    loop_invs=loop_invs,
                    unreach_map=unreach_map,
                    analyzed_funcs=analyzed_funcs,
                    budget=budget,
                    phase_metrics=phase_metrics,
                )

        merged_heap = (
            AbstractDomain.join_many(HeapDomain.bottom(), exit_heaps)
            if exit_heaps
            else entry_state.collapse().heap
        )
        merged_conc = (
            AbstractDomain.join_many(ConcurrencyDomain.bottom(), exit_concs)
            if exit_concs
            else entry_state.collapse().concurrency
        )
        if ret_scalar.is_bottom():
            ret_scalar = ScalarValue.from_type(fn.return_type)

        # Group pointer-return outcomes by nullability (NULL vs non-NULL) so
        # error-cleanup freed paths never pollute successful non-null return paths
        grouped_outcomes: List[Tuple[ScalarValue, AbstractPtr, HeapDomain, ConcurrencyDomain]] = []
        if isinstance(fn.return_type, PointerType) and len(raw_outcomes) > 1 and self.config.disjunctive_branch_limit > 1:
            null_bucket = [o for o in raw_outcomes if o[1].nullability == Nullability.NULL]
            nonnull_bucket = [o for o in raw_outcomes if o[1].nullability != Nullability.NULL]
            for bucket in (null_bucket, nonnull_bucket):
                if not bucket:
                    continue
                b_sc, b_ptr, b_hp, b_cc = bucket[0]
                for sc_i, ptr_i, hp_i, cc_i in bucket[1:]:
                    b_sc = b_sc.join(sc_i)
                    b_ptr = b_ptr.join(ptr_i)
                    b_hp = b_hp.join(hp_i)
                    b_cc = b_cc.join(cc_i)
                grouped_outcomes.append((b_sc, b_ptr, b_hp, b_cc))
        elif raw_outcomes:
            grouped_outcomes.append(
                (
                    ret_scalar,
                    ret_ptr if not ret_ptr.is_bottom() else AbstractPtr.top(),
                    merged_heap,
                    merged_conc,
                )
            )

        return FunctionSummary(
            callee_name=fn.name,
            return_scalar=ret_scalar,
            return_ptr=ret_ptr if not ret_ptr.is_bottom() else AbstractPtr.top(),
            out_heap=merged_heap,
            out_concurrency=merged_conc,
            return_outcomes=grouped_outcomes,
            diagnostics=list(check_ctx.diagnostics),
        )

    def _handle_call_instruction(
        self,
        *,
        module: IRModule,
        caller_fn: IRFunction,
        ins: IRInstruction,
        caller_state: SingleAbstractState,
        points_to: PointsToResult,
        call_string: CallString,
        active_stack: Tuple[str, ...],
        summary_cache: Dict[Tuple[Any, ...], FunctionSummary],
        diag_collection: Optional[DiagnosticCollection],
        fn_states: Dict[str, Dict[str, Dict[str, AbstractState]]],
        loop_invs: Dict[str, Dict[str, AbstractState]],
        unreach_map: Dict[str, List[str]],
        analyzed_funcs: Set[str],
        budget: BudgetTracker,
        phase_metrics: Any,
    ) -> Tuple[List[SingleAbstractState], List[Diagnostic]]:
        cname = ins.callee_name
        callee = module.get_function(cname) if cname else None
        if callee is None or callee.is_declaration:
            # External declaration fallback
            cur_heap = caller_state.heap
            dummy_ctx = TransferContext(
                module=module,
                function=caller_fn,
                points_to=points_to,
                config=self.config,
                layout=self.layout,
                def_map={},
            )
            for arg in ins.operands:
                if isinstance(arg.ir_type, PointerType):
                    ap = self.transformer._eval_ptr(arg, caller_state, dummy_ctx)
                    cur_heap = cur_heap.mark_escaped(ap, TypestateFlag.MOVED)
            nxt = SingleAbstractState(caller_state.scalars, caller_state.octagon, cur_heap, caller_state.concurrency)
            if ins.result is not None:
                rk = val_key(caller_fn.name, ins.result)
                if isinstance(ins.result.ir_type, PointerType):
                    nxt = SingleAbstractState(nxt.scalars, nxt.octagon, nxt.heap.set_ptr(rk, AbstractPtr.top()), nxt.concurrency)
                else:
                    nxt = nxt.set_scalar(rk, ScalarValue.from_type(ins.result.ir_type), sync_oct=self.config.enable_octagon_domain)
            return ([nxt], [])

        # Prepare actual arguments in caller context
        dummy_ctx = TransferContext(
            module=module,
            function=caller_fn,
            points_to=points_to,
            config=self.config,
            layout=self.layout,
            def_map={},
        )
        arg_pairs: List[Tuple[ScalarValue, AbstractPtr]] = []
        arg_sig: List[Any] = []
        for idx, arg in enumerate(ins.operands):
            if isinstance(arg.ir_type, PointerType):
                ap = self.transformer._eval_ptr(arg, caller_state, dummy_ctx)
                arg_pairs.append((ScalarValue.top(64, False), ap))
                # Include site ownership/nullability in summary key
                own_sig = tuple(
                    (t.site_id, str(caller_state.heap.get_site(t.site_id).ownership) if caller_state.heap.get_site(t.site_id) else "none")
                    for t in ap.targets
                )
                arg_sig.append(("ptr", ap.nullability.value, own_sig))
            else:
                sc = self.transformer._eval_scalar(arg, caller_state, dummy_ctx)
                arg_pairs.append((sc, AbstractPtr.top()))
                arg_sig.append(("int", str(sc.interval), str(sc.strided.congruence)))

        k = max(0, self.config.context_sensitivity_k)
        new_ctx = (call_string + ((caller_fn.name, ins.instr_id),))[-k:] if k > 0 else ()
        cache_key = (callee.name, new_ctx, tuple(arg_sig), tuple(sorted(caller_state.concurrency.lockset.must_held.keys())))

        # Recursive call cycle detection
        if callee.name in active_stack:
            cached_rec = summary_cache.get(cache_key)
            if cached_rec is not None:
                return self._apply_callee_summary(
                    caller_fn, ins, caller_state, cached_rec, diag_collection
                )
            # Conservative recursive approximation
            cur_heap = caller_state.heap
            for _, ap in arg_pairs:
                if ap.targets:
                    cur_heap = cur_heap.mark_escaped(ap, TypestateFlag.MOVED)
            nxt = SingleAbstractState(caller_state.scalars, caller_state.octagon, cur_heap, caller_state.concurrency)
            if ins.result is not None:
                rk = val_key(caller_fn.name, ins.result)
                if isinstance(ins.result.ir_type, PointerType):
                    nxt = SingleAbstractState(nxt.scalars, nxt.octagon, nxt.heap.set_ptr(rk, AbstractPtr.top()), nxt.concurrency)
                else:
                    nxt = nxt.set_scalar(rk, ScalarValue.from_type(ins.result.ir_type), sync_oct=self.config.enable_octagon_domain)
            return ([nxt], [])

        cached = summary_cache.get(cache_key)
        if cached is not None:
            phase_metrics.cache_hits += 1
            return self._apply_callee_summary(
                caller_fn, ins, caller_state, cached, diag_collection
            )

        phase_metrics.cache_misses += 1
        callee_entry = self._build_initial_state(
            module,
            callee,
            points_to,
            arg_override=arg_pairs,
            base_heap=caller_state.heap,
            base_concurrency=caller_state.concurrency,
        )
        local_diags = DiagnosticCollection()
        summary = self._analyze_function_ctx(
            module=module,
            fn=callee,
            entry_state=callee_entry,
            points_to=points_to,
            call_string=new_ctx,
            active_stack=active_stack + (callee.name,),
            summary_cache=summary_cache,
            diag_collection=local_diags,
            fn_states=fn_states,
            loop_invs=loop_invs,
            unreach_map=unreach_map,
            analyzed_funcs=analyzed_funcs,
            budget=budget,
            phase_metrics=phase_metrics,
        )
        summary.diagnostics = list(local_diags)
        summary_cache[cache_key] = summary
        return self._apply_callee_summary(
            caller_fn, ins, caller_state, summary, diag_collection
        )

    def _apply_callee_summary(
        self,
        caller_fn: IRFunction,
        ins: IRInstruction,
        caller_state: SingleAbstractState,
        summary: FunctionSummary,
        diag_collection: Optional[DiagnosticCollection],
    ) -> Tuple[List[SingleAbstractState], List[Diagnostic]]:
        if diag_collection is not None:
            for d in summary.diagnostics:
                # Attach call-site witness step when reporting callee bug from caller context
                step = WitnessStep(
                    step_index=0,
                    thread_id="main",
                    function_name=caller_fn.name,
                    description=f"Called '{summary.callee_name}'",
                    span=ins.span,
                )
                enriched = replace(d, witness=[step] + list(d.witness)) if ins.span else d
                diag_collection.add(enriched)

        outcomes = summary.return_outcomes or [
            (summary.return_scalar, summary.return_ptr, summary.out_heap, summary.out_concurrency)
        ]
        results: List[SingleAbstractState] = []
        for ret_sc, ret_ptr, out_heap, out_conc in outcomes:
            # Merge callee heap effects back into caller (preserving caller register pointers!)
            merged_sites = dict(caller_state.heap.sites)
            for sid, c_site in out_heap.sites.items():
                # Restore Moved returned heap objects back to Owned in caller
                if (
                    c_site.function_name == summary.callee_name
                    and sid in ret_ptr.site_ids()
                    and c_site.ownership == OwnershipState.of(TypestateFlag.MOVED)
                ):
                    merged_sites[sid] = replace(
                        c_site,
                        ownership=OwnershipState.of(TypestateFlag.OWNED),
                        function_name=caller_fn.name,
                    )
                else:
                    merged_sites[sid] = c_site

            merged_cells = dict(caller_state.heap.cells)
            merged_cells.update(out_heap.cells)
            nxt_heap = HeapDomain(merged_sites, caller_state.heap.ptrs, merged_cells)
            nxt_conc = ConcurrencyDomain(
                out_conc.lockset,
                out_conc.escapes,
                out_conc.threads,
                out_conc.atomics,
            )
            nxt = SingleAbstractState(caller_state.scalars, caller_state.octagon, nxt_heap, nxt_conc)

            if ins.result is not None:
                rk = val_key(caller_fn.name, ins.result)
                if isinstance(ins.result.ir_type, PointerType):
                    nxt = SingleAbstractState(
                        nxt.scalars, nxt.octagon, nxt.heap.set_ptr(rk, ret_ptr), nxt.concurrency
                    )
                else:
                    nxt = nxt.set_scalar(rk, ret_sc, sync_oct=self.config.enable_octagon_domain)
            results.append(nxt)
        return (results, [])

    @staticmethod
    def _collect_thresholds(fn: IRFunction) -> Tuple[int, ...]:
        """Extract domain-specific widening thresholds from IR constants and neighbors."""
        vals: Set[int] = set(DEFAULT_THRESHOLDS)
        for _, ins in fn.all_instructions():
            for op in ins.operands:
                if isinstance(op, IRConst) and isinstance(op.value, int) and not isinstance(op.value, bool):
                    c = int(op.value)
                    vals.update((c - 1, c, c + 1))
            for cv, _ in ins.switch_cases:
                vals.add(cv)
            if ins.alloc_size_bytes is not None:
                vals.add(ins.alloc_size_bytes)
        return tuple(sorted(vals))

    @staticmethod
    def _maybe_report_unreachable(
        fn: IRFunction, lbl: str, ctx: TransferContext
    ) -> None:
        if lbl.startswith("after_") or lbl.endswith("_end"):
            return
        blk = fn.blocks[lbl]
        is_explicit_arm = lbl.startswith(("if_then", "if_else", "while_body", "for_body", "case"))
        user_spans = [
            ins.span
            for ins in blk.instructions
            if ins.span is not None
            and ins.span != fn.span
            and (is_explicit_arm or ins.opcode != IROpcode.BR)
        ]
        if not user_spans:
            return
        ctx.diagnostics.append(
            Diagnostic(
                category=BugCategory.UNREACHABLE_CODE,
                severity=BugSeverity.LOW,
                confidence=Confidence.HIGH,
                engine=EngineSource.ABSTRACT_INTERP,
                message=f"Unreachable basic block '{lbl}' in function '{fn.name}'",
                function_name=fn.name,
                span=user_spans[0],
            )
        )
