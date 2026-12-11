"""Symbolic Execution Engine over Custom SSA IR.

Implements path-sensitive interprocedural symbolic execution:
- Multiple search heuristics: DFS, BFS, RandomPath, CoverageGuided, BugTargeted
- Optional path-condition-factored state merging at CFG join points
- Bounded loop unrolling & interprocedural call stack with full SSA PHI support
- Nondeterministic inputs (`__VERIFIER_nondet_*`), `__VERIFIER_assume`, `__VERIFIER_assert`
- Concrete `Counterexample` & `WitnessStep` trace synthesis via `SMTSolver`
- False-positive warning refutation (`verify_warning`) and full module analysis (`analyze`)
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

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
from ..core.types import (
    ArrayType,
    AtomicType,
    BoolType,
    DataLayout,
    EnumType,
    IntType,
    PointerType,
    StructType,
    Type,
    TypeKind,
    UnionType,
    VoidType,
)
from ..frontend.ir import (
    IRConst,
    IRFunction,
    IRFunctionRef,
    IRGlobalRef,
    IRInstruction,
    IRModule,
    IROpcode,
    IRRegister,
    IRUndef,
    IRValue,
)
from ..frontend.points_to_prepass import MemoryRegionKind
from .expr import (
    SymBV,
    SymBool,
    SymExpr,
    bool_const,
    bool_var,
    bv_add,
    bv_and,
    bv_ashr,
    bv_const,
    bv_extract,
    bv_lshr,
    bv_mul,
    bv_neg,
    bv_not,
    bv_or,
    bv_resize,
    bv_sdiv,
    bv_sge,
    bv_sgt,
    bv_shl,
    bv_sle,
    bv_slt,
    bv_srem,
    bv_sub,
    bv_udiv,
    bv_uge,
    bv_ugt,
    bv_ule,
    bv_ult,
    bv_urem,
    bv_var,
    bv_xor,
    bv_zext,
    eq,
    format_expr,
    ite,
    land,
    lnot,
    lor,
    neq,
    to_signed,
)
from .smt_solver import SMTSolver, SatResult
from .sym_memory import MemorySafetyFinding, SymbolicMemory, SymbolicPointer

SymVal = Union[SymBV, SymBool, SymbolicPointer]


class SearchStrategy(str, Enum):
    DFS = "dfs"
    BFS = "bfs"
    RANDOM_PATH = "random_path"
    COVERAGE_GUIDED = "coverage_guided"
    BUG_TARGETED = "bug_targeted"


@dataclass
class CallFrame:
    """Single activation record on the symbolic execution call stack."""

    function: IRFunction
    block_label: str
    prev_block_label: Optional[str] = None
    instr_index: int = 0
    regs: Dict[str, SymVal] = field(default_factory=dict)
    local_allocas: List[int] = field(default_factory=list)
    call_site_span: Optional[SourceSpan] = None
    return_target_reg: Optional[str] = None

    def clone(self) -> CallFrame:
        return CallFrame(
            function=self.function,
            block_label=self.block_label,
            prev_block_label=self.prev_block_label,
            instr_index=self.instr_index,
            regs=dict(self.regs),
            local_allocas=list(self.local_allocas),
            call_site_span=self.call_site_span,
            return_target_reg=self.return_target_reg,
        )


@dataclass
class ExecutionState:
    """Complete symbolic state of one execution path."""

    state_id: int
    call_stack: List[CallFrame]
    memory: SymbolicMemory
    path_constraints: List[SymBool] = field(default_factory=list)
    sym_inputs: List[Tuple[str, SymExpr, bool, int, Optional[SourceSpan]]] = field(default_factory=list)
    witness: List[WitnessStep] = field(default_factory=list)
    depth: int = 0
    block_visits: Dict[Tuple[str, str], int] = field(default_factory=dict)
    covered_blocks: Set[Tuple[str, str]] = field(default_factory=set)
    terminated: bool = False
    reported_keys: Set[Tuple[Any, ...]] = field(default_factory=set)

    @property
    def current_frame(self) -> Optional[CallFrame]:
        return self.call_stack[-1] if self.call_stack else None

    def clone(self, new_state_id: int) -> ExecutionState:
        return ExecutionState(
            state_id=new_state_id,
            call_stack=[f.clone() for f in self.call_stack],
            memory=self.memory.clone(),
            path_constraints=list(self.path_constraints),
            sym_inputs=list(self.sym_inputs),
            witness=list(self.witness),
            depth=self.depth,
            block_visits=dict(self.block_visits),
            covered_blocks=set(self.covered_blocks),
            terminated=self.terminated,
            reported_keys=set(self.reported_keys),
        )


@dataclass
class SymbolicExecResult:
    """Aggregated results and metrics from SymbolicExecutor.analyze()."""

    diagnostics: List[Diagnostic] = field(default_factory=list)
    paths_explored: int = 0
    covered_blocks: Set[Tuple[str, str]] = field(default_factory=set)
    solver_queries: int = 0
    refuted_keys: Set[Tuple[str, str, str, int]] = field(default_factory=set)
    metrics: AnalysisMetrics = field(default_factory=AnalysisMetrics)


# ---------------------------------------------------------------------------
# Type & Liveness Helpers
# ---------------------------------------------------------------------------


def _type_bitwidth(ir_type: Type, layout: DataLayout) -> int:
    if isinstance(ir_type, BoolType):
        return 1
    if isinstance(ir_type, IntType):
        return ir_type.bit_width
    if isinstance(ir_type, EnumType):
        return 32
    if isinstance(ir_type, PointerType):
        return 64
    if isinstance(ir_type, AtomicType):
        return _type_bitwidth(ir_type.value_type, layout)
    sz = ir_type.size_bytes(layout)
    return max(8, sz * 8) if sz > 0 else 64


def _is_signed(ir_type: Type) -> bool:
    if isinstance(ir_type, IntType):
        return ir_type.signed
    if isinstance(ir_type, EnumType):
        return True
    if isinstance(ir_type, AtomicType):
        return _is_signed(ir_type.value_type)
    return False


def _compute_liveness(fn: IRFunction) -> Dict[str, Set[str]]:
    """Compute live-in register names per basic block using standard backward CFG fixpoint."""
    fn.rebuild_cfg_edges()
    use_map: Dict[str, Set[str]] = {}
    def_map: Dict[str, Set[str]] = {}
    for lbl in fn.block_order:
        blk = fn.blocks[lbl]
        uses: Set[str] = set()
        defs: Set[str] = set()
        for ins in blk.instructions:
            if ins.opcode != IROpcode.PHI:
                for ur in ins.used_registers():
                    if ur.full_name not in defs:
                        uses.add(ur.full_name)
            if ins.result is not None:
                defs.add(ins.result.full_name)
        use_map[lbl] = uses
        def_map[lbl] = defs

    live_in: Dict[str, Set[str]] = {lbl: set() for lbl in fn.block_order}
    changed = True
    while changed:
        changed = False
        for lbl in reversed(fn.block_order):
            blk = fn.blocks[lbl]
            out_set: Set[str] = set()
            for succ_lbl in blk.successors:
                out_set.update(live_in.get(succ_lbl, set()))
                succ_blk = fn.blocks[succ_lbl]
                for phi in succ_blk.phis:
                    for inc_lbl, inc_val in phi.phi_incoming:
                        if inc_lbl == lbl and isinstance(inc_val, IRRegister):
                            out_set.add(inc_val.full_name)
            new_in = use_map[lbl] | (out_set - def_map[lbl])
            if new_in != live_in[lbl]:
                live_in[lbl] = new_in
                changed = True
    return live_in


def _live_regs_after(frame: CallFrame, live_in_map: Dict[str, Set[str]]) -> Set[str]:
    """Return SSA register names live after `frame.instr_index` inside `frame.block_label`."""
    blk = frame.function.blocks[frame.block_label]
    live: Set[str] = set()
    for succ_lbl in blk.successors:
        live.update(live_in_map.get(succ_lbl, set()))
        for phi in frame.function.blocks[succ_lbl].phis:
            for inc_lbl, inc_val in phi.phi_incoming:
                if inc_lbl == frame.block_label and isinstance(inc_val, IRRegister):
                    live.add(inc_val.full_name)
    for ins in reversed(blk.instructions[frame.instr_index + 1 :]):
        if ins.result is not None:
            live.discard(ins.result.full_name)
        for ur in ins.used_registers():
            live.add(ur.full_name)
    return live


# ---------------------------------------------------------------------------
# Symbolic Executor
# ---------------------------------------------------------------------------


class SymbolicExecutor:
    """Path-sensitive symbolic execution engine over Custom SSA IR."""

    _SEVERITY_MAP: Dict[BugCategory, BugSeverity] = {
        BugCategory.USE_AFTER_FREE: BugSeverity.CRITICAL,
        BugCategory.DOUBLE_FREE: BugSeverity.CRITICAL,
        BugCategory.BUFFER_OVERFLOW: BugSeverity.CRITICAL,
        BugCategory.BUFFER_UNDERFLOW: BugSeverity.CRITICAL,
        BugCategory.NULL_DEREFERENCE: BugSeverity.HIGH,
        BugCategory.INVALID_FREE: BugSeverity.HIGH,
        BugCategory.DANGLING_STACK_RETURN: BugSeverity.CRITICAL,
        BugCategory.UNINITIALIZED_READ: BugSeverity.MEDIUM,
        BugCategory.ALLOC_SIZE_OVERFLOW: BugSeverity.HIGH,
        BugCategory.MEMORY_LEAK: BugSeverity.HIGH,
        BugCategory.POTENTIAL_MEMORY_LEAK: BugSeverity.MEDIUM,
        BugCategory.ASSERTION_FAILURE: BugSeverity.CRITICAL,
        BugCategory.DIVISION_BY_ZERO: BugSeverity.HIGH,
        BugCategory.SIGNED_OVERFLOW: BugSeverity.MEDIUM,
    }

    def __init__(self, config: Optional[SymbolicConfig] = None) -> None:
        self.config = config or SymbolicConfig()
        self._rng = random.Random(1337)
        self._state_seq = 0
        self._sym_seq = 0
        self._solver_queries = 0
        self._metrics = AnalysisMetrics()
        self._liveness_cache: Dict[str, Dict[str, Set[str]]] = {}
        self._string_globals: Dict[str, SymbolicPointer] = {}

    def _next_state_id(self) -> int:
        self._state_seq += 1
        return self._state_seq

    def _next_sym_name(self, prefix: str) -> str:
        self._sym_seq += 1
        return f"{prefix}_{self._sym_seq}"

    # ------------------------------------------------------------------
    # Public API: analyze() & verify_warning()
    # ------------------------------------------------------------------

    def analyze(
        self,
        module: IRModule,
        target_hints: Optional[List[Diagnostic]] = None,
    ) -> SymbolicExecResult:
        """Symbolically explore `module` and return confirmed diagnostics & coverage."""
        self._liveness_cache.clear()
        self._string_globals.clear()
        self._solver_queries = 0
        self._metrics = AnalysisMetrics()

        with self._metrics.measure("symbolic_execution") as pm:
            strategy = self._resolve_strategy(target_hints)
            entries = self._select_entry_functions(module, target_hints)
            target_dists = self._compute_target_distances(module, target_hints)

            all_diags: List[Diagnostic] = []
            diag_keys: Set[Tuple[Any, ...]] = set()
            covered_blocks: Set[Tuple[str, str]] = set()
            block_hit_counts: Dict[Tuple[str, str], int] = {}
            paths_explored = 0

            for entry_fn in entries:
                init_state = self._create_entry_state(module, entry_fn)
                worklist: List[ExecutionState] = [init_state]
                merge_pool: Dict[Tuple[str, str, int], ExecutionState] = {}

                while worklist and paths_explored < self.config.max_paths:
                    state = self._pop_next_state(
                        worklist, strategy, block_hit_counts, target_dists
                    )
                    finished, new_states, step_diags = self._run_until_branch_or_exit(
                        module, state, block_hit_counts, covered_blocks
                    )

                    for d in step_diags:
                        if d.dedup_key not in diag_keys:
                            diag_keys.add(d.dedup_key)
                            all_diags.append(d)

                    if finished:
                        paths_explored += 1

                    for ns in new_states:
                        if self.config.enable_state_merging and self._is_mergeable(ns):
                            mkey = self._merge_key(ns)
                            if mkey in merge_pool:
                                merged = self._merge_states(module, merge_pool.pop(mkey), ns)
                                worklist.append(merged)
                                continue
                            merge_pool[mkey] = ns
                        else:
                            worklist.append(ns)

                    if not worklist and merge_pool:
                        worklist.extend(merge_pool.values())
                        merge_pool.clear()

                # Account for any states left unexpanded if max_paths reached
                paths_explored += len(worklist)

            pm.queries = self._solver_queries
            pm.items_analyzed = paths_explored

        return SymbolicExecResult(
            diagnostics=all_diags,
            paths_explored=paths_explored,
            covered_blocks=covered_blocks,
            solver_queries=self._solver_queries,
            refuted_keys=set(),
            metrics=self._metrics,
        )

    def verify_warning(
        self,
        module: IRModule,
        diag: Diagnostic,
    ) -> Tuple[bool, Optional[Counterexample]]:
        """Verify or refute a candidate `diag` using bug-targeted symbolic execution.

        Returns `(True, None)` if the warning is proven unreachable/infeasible (refuted),
        or `(False, counterexample)` if confirmed feasible (or inconclusive without refutation).
        """
        self._liveness_cache.clear()
        self._string_globals.clear()
        self._solver_queries = 0

        entries = self._select_entry_functions(module, [diag])
        target_dists = self._compute_target_distances(module, [diag])
        covered_blocks: Set[Tuple[str, str]] = set()
        block_hit_counts: Dict[Tuple[str, str], int] = {}

        budget_exhausted = False
        paths = 0

        for entry_fn in entries:
            init_state = self._create_entry_state(module, entry_fn)
            worklist: List[ExecutionState] = [init_state]

            while worklist:
                if paths >= self.config.max_paths:
                    budget_exhausted = True
                    break
                state = self._pop_next_state(
                    worklist, SearchStrategy.BUG_TARGETED, block_hit_counts, target_dists
                )
                finished, new_states, step_diags = self._run_until_branch_or_exit(
                    module, state, block_hit_counts, covered_blocks
                )
                for d in step_diags:
                    if self._matches_target_diag(d, diag):
                        return (False, d.counterexample)
                if finished:
                    paths += 1
                worklist.extend(new_states)

        if budget_exhausted:
            # Conservative when path budget exceeded before exhausting target paths
            return (False, None)
        return (True, None)

    @staticmethod
    def _matches_target_diag(candidate: Diagnostic, target: Diagnostic) -> bool:
        cat_match = candidate.category == target.category or (
            target.category == BugCategory.POTENTIAL_MEMORY_LEAK
            and candidate.category == BugCategory.MEMORY_LEAK
        )
        if not cat_match:
            return False
        if target.span is None:
            return target.function_name in ("<global>", "", candidate.function_name)
        target_line = target.span.start.line
        if candidate.span is not None and candidate.span.start.line == target_line:
            return True
        for _, sp in candidate.secondary_spans:
            if sp.start.line == target_line:
                return True
        return False

    # ------------------------------------------------------------------
    # Entry Selection, Strategy, and Target Distance Precomputation
    # ------------------------------------------------------------------

    def _resolve_strategy(self, target_hints: Optional[List[Diagnostic]]) -> SearchStrategy:
        if target_hints:
            return SearchStrategy.BUG_TARGETED
        raw = self.config.search_strategy.lower().strip()
        for s in SearchStrategy:
            if s.value == raw:
                return s
        return SearchStrategy.COVERAGE_GUIDED

    def _select_entry_functions(
        self, module: IRModule, target_hints: Optional[List[Diagnostic]]
    ) -> List[IRFunction]:
        module.rebuild_call_graph()
        defined = [fn for fn in module.defined_functions() if fn.entry_block in fn.blocks]
        if not defined:
            return []

        if target_hints:
            # If main reaches the target function(s), start at main; else start directly at target fn(s)
            main_fn = module.get_function("main")
            target_fns = {
                d.function_name
                for d in target_hints
                if d.function_name in module.functions and not module.functions[d.function_name].is_declaration
            }
            if main_fn is not None and not main_fn.is_declaration:
                reachable = module.call_graph.reachable_from("main")
                if not target_fns or target_fns.issubset(reachable):
                    return [main_fn]
            if target_fns:
                return [module.functions[name] for name in module.function_order if name in target_fns]

        main_fn = module.get_function("main")
        if main_fn is not None and not main_fn.is_declaration:
            return [main_fn]

        # Library / standalone functions: pick call-graph roots (in-degree == 0), excluding thread entries
        roots = [
            fn
            for fn in defined
            if not module.call_graph.predecessors(fn.name) and not fn.is_thread_entry
        ]
        return roots if roots else defined

    def _compute_target_distances(
        self, module: IRModule, target_hints: Optional[List[Diagnostic]]
    ) -> Dict[Tuple[str, str], int]:
        if not target_hints:
            return {}
        target_blocks: Set[Tuple[str, str]] = set()
        for d in target_hints:
            fn = module.get_function(d.function_name)
            if fn is None or fn.is_declaration:
                continue
            target_line = d.span.start.line if d.span else None
            for lbl in fn.block_order:
                blk = fn.blocks[lbl]
                if target_line is None or any(
                    ins.span is not None and ins.span.start.line == target_line
                    for ins in blk.instructions
                ):
                    target_blocks.add((fn.name, lbl))
            if not target_blocks and fn.entry_block in fn.blocks:
                target_blocks.add((fn.name, fn.entry_block))

        # Reverse BFS inside each function + across callsites
        dists: Dict[Tuple[str, str], int] = {tb: 0 for tb in target_blocks}
        q: deque[Tuple[str, str]] = deque(target_blocks)
        callsites: Dict[str, List[Tuple[str, str]]] = {}
        for fn in module.defined_functions():
            fn.rebuild_cfg_edges()
            for lbl in fn.block_order:
                for ins in fn.blocks[lbl].instructions:
                    if ins.opcode == IROpcode.CALL and ins.callee_name:
                        callsites.setdefault(ins.callee_name, []).append((fn.name, lbl))

        while q:
            fn_name, lbl = q.popleft()
            d = dists[(fn_name, lbl)]
            fn = module.functions[fn_name]
            for pred in fn.blocks[lbl].predecessors:
                key = (fn_name, pred)
                if key not in dists:
                    dists[key] = d + 1
                    q.append(key)
            if lbl == fn.entry_block:
                for caller_fn, caller_blk in callsites.get(fn_name, ()):
                    key = (caller_fn, caller_blk)
                    if key not in dists:
                        dists[key] = d + 1
                        q.append(key)
        return dists

    def _pop_next_state(
        self,
        worklist: List[ExecutionState],
        strategy: SearchStrategy,
        block_hit_counts: Dict[Tuple[str, str], int],
        target_dists: Dict[Tuple[str, str], int],
    ) -> ExecutionState:
        if strategy == SearchStrategy.DFS or len(worklist) == 1:
            return worklist.pop()
        if strategy == SearchStrategy.BFS:
            return worklist.pop(0)
        if strategy == SearchStrategy.RANDOM_PATH:
            # Prefer shallower paths on average
            weights = [1.0 / (1.0 + s.depth) for s in worklist]
            chosen = self._rng.choices(range(len(worklist)), weights=weights, k=1)[0]
            return worklist.pop(chosen)

        if strategy == SearchStrategy.BUG_TARGETED and target_dists:
            best_idx = 0
            best_score = (10**9, 10**9)
            for idx, st in enumerate(worklist):
                fr = st.current_frame
                if fr is None:
                    continue
                d = target_dists.get((fr.function.name, fr.block_label), 10**6)
                score = (d, st.depth)
                if score < best_score:
                    best_score = score
                    best_idx = idx
            return worklist.pop(best_idx)

        # COVERAGE_GUIDED: prefer states in least-visited blocks
        best_idx = 0
        best_score2 = (10**9, 10**9)
        for idx, st in enumerate(worklist):
            fr = st.current_frame
            if fr is None:
                continue
            hits = block_hit_counts.get((fr.function.name, fr.block_label), 0)
            score2 = (hits, st.depth)
            if score2 < best_score2:
                best_score2 = score2
                best_idx = idx
        return worklist.pop(best_idx)

    # ------------------------------------------------------------------
    # State Initialization & Merging
    # ------------------------------------------------------------------

    def _create_entry_state(self, module: IRModule, entry_fn: IRFunction) -> ExecutionState:
        layout = module.type_registry.layout
        mem = SymbolicMemory(solver_timeout_ms=self.config.solver_timeout_ms)

        # Register function addresses
        for fn_name in module.function_order:
            fptr = mem.allocate(
                name=f"fn:{fn_name}",
                region=MemoryRegionKind.FUNCTION_OBJ,
                size_expr=8,
                alloc_fn="<module>",
            )
            mem.register_function_ptr(fn_name, fptr)

        # Allocate and initialize globals
        for gname, gvar in module.globals.items():
            sz = max(1, gvar.value_type.size_bytes(layout))
            gptr = mem.allocate(
                name=f"global:{gname}",
                region=MemoryRegionKind.GLOBAL_VAR,
                size_expr=sz,
                alloc_fn="<global>",
                span=gvar.span,
                default_zero=True,
            )
            mem.register_global(gname, gptr)
            if gvar.initializer is not None:
                c_oid = gptr.concrete_base
                assert c_oid is not None
                self._write_static_initializer(mem, c_oid, 0, gvar.value_type, gvar.initializer, layout)

        # Create symbolic parameters for entry function
        regs: Dict[str, SymVal] = {}
        sym_inputs: List[Tuple[str, SymExpr, bool, int, Optional[SourceSpan]]] = []
        for param in entry_fn.parameters:
            val, sym_rec = self._symbolize_param(mem, param.name, param.ir_type, layout, entry_fn.span)
            regs[param.register.full_name] = val
            if sym_rec is not None:
                sym_inputs.append(sym_rec)

        frame = CallFrame(
            function=entry_fn,
            block_label=entry_fn.entry_block,
            regs=regs,
        )
        return ExecutionState(
            state_id=self._next_state_id(),
            call_stack=[frame],
            memory=mem,
            sym_inputs=sym_inputs,
        )

    def _symbolize_param(
        self,
        mem: SymbolicMemory,
        name: str,
        ir_type: Type,
        layout: DataLayout,
        span: Optional[SourceSpan],
    ) -> Tuple[SymVal, Optional[Tuple[str, SymExpr, bool, int, Optional[SourceSpan]]]]:
        if isinstance(ir_type, BoolType):
            v = bool_var(name)
            return v, (name, v, False, 1, span)
        if isinstance(ir_type, PointerType):
            # Model external pointer parameter as nullable symbolic pointer to external object
            ext_sz = max(64, ir_type.pointee.size_bytes(layout) * 8)
            ext_ptr = mem.allocate(
                name=f"param:{name}",
                region=MemoryRegionKind.PARAM_EXTERNAL,
                size_expr=ext_sz,
                alloc_fn="<param>",
                span=span,
                default_zero=True,
            )
            is_nonnull = bool_var(f"{name}_nonnull")
            ptr = SymbolicPointer.ite_ptr(is_nonnull, ext_ptr, SymbolicPointer.null())
            return ptr, (name, is_nonnull, False, 1, span)
        w = _type_bitwidth(ir_type, layout)
        v_bv = bv_var(name, w)
        return v_bv, (name, v_bv, _is_signed(ir_type), w, span)

    def _write_static_initializer(
        self,
        mem: SymbolicMemory,
        oid: int,
        base_off: int,
        val_type: Type,
        init: Any,
        layout: DataLayout,
    ) -> None:
        if isinstance(init, IRConst):
            if init.is_null:
                mem.store_value(oid, bv_const(base_off, 64), SymbolicPointer.null(), layout.pointer_size)
            elif isinstance(init.value, str):
                raw = init.value.encode("utf-8") + b"\x00"
                for idx, byte_v in enumerate(raw):
                    mem.store_value(oid, bv_const(base_off + idx, 64), bv_const(byte_v, 8), 1)
            elif isinstance(init.value, (int, bool)):
                sz = max(1, val_type.size_bytes(layout))
                mem.store_value(oid, bv_const(base_off, 64), bv_const(int(init.value), sz * 8), sz)
        elif isinstance(init, list):
            if isinstance(val_type, ArrayType):
                elem_sz = max(1, val_type.element.size_bytes(layout))
                for idx, item in enumerate(init):
                    if item is not None:
                        self._write_static_initializer(mem, oid, base_off + idx * elem_sz, val_type.element, item, layout)
            elif isinstance(val_type, StructType):
                for idx, item in enumerate(init):
                    if item is not None and idx < len(val_type.fields):
                        fld = val_type.fields[idx]
                        self._write_static_initializer(mem, oid, base_off + fld.offset_bytes, fld.field_type, item, layout)

    @staticmethod
    def _is_mergeable(state: ExecutionState) -> bool:
        fr = state.current_frame
        return fr is not None and fr.instr_index == 0 and not state.terminated

    @staticmethod
    def _merge_key(state: ExecutionState) -> Tuple[str, str, int]:
        fr = state.current_frame
        assert fr is not None
        return (fr.function.name, fr.block_label, len(state.call_stack))

    def _merge_states(
        self, module: IRModule, s1: ExecutionState, s2: ExecutionState
    ) -> ExecutionState:
        """Merge two states waiting at the same basic block entry using path-condition ITE."""
        layout = module.type_registry.layout
        # Factor common path-constraint prefix
        common_len = 0
        for a, b in zip(s1.path_constraints, s2.path_constraints):
            if a is b:
                common_len += 1
            else:
                break
        rem1 = s1.path_constraints[common_len:]
        rem2 = s2.path_constraints[common_len:]
        sel1 = land(*rem1) if rem1 else bool_const(True)
        sel2 = land(*rem2) if rem2 else bool_const(True)
        merged_pc = list(s1.path_constraints[:common_len])
        disj = lor(sel1, sel2)
        if not disj.is_true:
            merged_pc.append(disj)

        out = s1.clone(self._next_state_id())
        out.path_constraints = merged_pc
        out.covered_blocks = s1.covered_blocks | s2.covered_blocks

        # Resolve any PHI nodes at the top of the current merge block before merging frames
        f1 = s1.current_frame
        f2 = s2.current_frame
        f_out = out.current_frame
        phi_resolved: Dict[str, SymVal] = {}
        num_phis = 0
        if f1 is not None and f2 is not None and f_out is not None and f1.block_label == f2.block_label:
            blk = f1.function.blocks[f1.block_label]
            phis = blk.phis
            num_phis = len(phis)
            for phi in phis:
                if phi.result is None:
                    continue
                v1_ir = next((v for b, v in phi.phi_incoming if b == f1.prev_block_label), None)
                v2_ir = next((v for b, v in phi.phi_incoming if b == f2.prev_block_label), None)
                if v1_ir is not None and v2_ir is not None:
                    sv1 = self._eval_val(s1, f1, v1_ir, layout)
                    sv2 = self._eval_val(s2, f2, v2_ir, layout)
                    phi_resolved[phi.result.full_name] = self._ite_symval(sel1, sv1, sv2)

        # Merge registers in matching frames
        for fo, fr2 in zip(out.call_stack, s2.call_stack):
            for rname, v2 in fr2.regs.items():
                v1 = fo.regs.get(rname)
                if v1 is None:
                    fo.regs[rname] = v2
                elif v1 is not v2:
                    fo.regs[rname] = self._ite_symval(sel1, v1, v2)

        if f_out is not None and num_phis > 0:
            f_out.regs.update(phi_resolved)
            f_out.instr_index = num_phis

        # Merge symbolic inputs list
        seen_in = {x[0] for x in out.sym_inputs}
        for inp in s2.sym_inputs:
            if inp[0] not in seen_in:
                seen_in.add(inp[0])
                out.sym_inputs.append(inp)
        return out

    @staticmethod
    def _ite_symval(cond: SymBool, v1: SymVal, v2: SymVal) -> SymVal:
        if isinstance(v1, SymbolicPointer) and isinstance(v2, SymbolicPointer):
            return SymbolicPointer.ite_ptr(cond, v1, v2)
        if isinstance(v1, SymBool) and isinstance(v2, SymBool):
            res = ite(cond, v1, v2)
            assert isinstance(res, SymBool)
            return res
        if isinstance(v1, SymBV) and isinstance(v2, SymBV):
            if v1.width != v2.width:
                v2 = bv_resize(v2, v1.width, signed=False)
            res = ite(cond, v1, v2)
            assert isinstance(res, SymBV)
            return res
        return v1

    # ------------------------------------------------------------------
    # Solver Queries & Counterexample Synthesis
    # ------------------------------------------------------------------

    def _solve_constraints(
        self, constraints: Sequence[SymBool]
    ) -> Optional[Dict[str, Any]]:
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

    def _synthesize_counterexample(
        self,
        state: ExecutionState,
        model: Dict[str, Any],
        failing_expr: Optional[SymBool],
        leaked_bytes: Optional[int] = None,
    ) -> Counterexample:
        inputs: Dict[str, Any] = {}
        for name, sym_expr, signed, width, _ in state.sym_inputs:
            raw = SMTSolver._eval_with_model(sym_expr, model)
            if isinstance(raw, bool):
                inputs[name] = raw
            elif isinstance(raw, int):
                inputs[name] = to_signed(raw, width) if signed else raw
            else:
                inputs[name] = raw

        pc_str = " && ".join(format_expr(pc) for pc in state.path_constraints[:12])
        if len(state.path_constraints) > 12:
            pc_str += f" && ... ({len(state.path_constraints) - 12} more)"

        return Counterexample(
            inputs=inputs,
            thread_schedule=[],
            path_condition=pc_str,
            failing_expression=format_expr(failing_expr) if failing_expr is not None else "",
            leaked_bytes=leaked_bytes,
        )

    def _make_diagnostic(
        self,
        state: ExecutionState,
        category: BugCategory,
        message: str,
        fn_name: str,
        span: Optional[SourceSpan],
        model: Dict[str, Any],
        failing_expr: Optional[SymBool] = None,
        secondary_spans: Sequence[Tuple[str, SourceSpan]] = (),
        leaked_bytes: Optional[int] = None,
    ) -> Diagnostic:
        fr = state.current_frame
        blk_lbl = fr.block_label if fr else ""
        cex = self._synthesize_counterexample(state, model, failing_expr, leaked_bytes=leaked_bytes)
        witness = list(state.witness)
        witness.append(
            WitnessStep(
                step_index=len(witness),
                thread_id="main",
                function_name=fn_name,
                description=message,
                span=span,
                block_name=blk_lbl,
                state_summary={k: str(v) for k, v in cex.inputs.items()},
            )
        )
        return Diagnostic(
            category=category,
            severity=self._SEVERITY_MAP.get(category, BugSeverity.HIGH),
            confidence=Confidence.CONFIRMED,
            engine=EngineSource.SYMBOLIC_EXEC,
            message=message,
            function_name=fn_name,
            span=span,
            secondary_spans=list(secondary_spans),
            witness=witness,
            counterexample=cex,
        )

    def _emit_finding(
        self,
        state: ExecutionState,
        finding: MemorySafetyFinding,
        fn_name: str,
        span: Optional[SourceSpan],
        out_diags: List[Diagnostic],
    ) -> None:
        key = (finding.category.value, fn_name, span.start.line if span else 0, finding.obj_id)
        if key in state.reported_keys:
            return
        state.reported_keys.add(key)
        sec: List[Tuple[str, SourceSpan]] = []
        if finding.alloc_span is not None:
            sec.append(("allocated here", finding.alloc_span))
        if finding.free_span is not None:
            sec.append(("freed here", finding.free_span))
        out_diags.append(
            self._make_diagnostic(
                state=state,
                category=finding.category,
                message=finding.message,
                fn_name=fn_name,
                span=span,
                model=finding.model,
                failing_expr=finding.failing_condition,
                secondary_spans=sec,
                leaked_bytes=finding.leaked_bytes,
            )
        )

    # ------------------------------------------------------------------
    # Single-Path Stepper until Fork, Termination, or Budget
    # ------------------------------------------------------------------

    def _run_until_branch_or_exit(
        self,
        module: IRModule,
        state: ExecutionState,
        block_hit_counts: Dict[Tuple[str, str], int],
        covered_blocks: Set[Tuple[str, str]],
    ) -> Tuple[bool, List[ExecutionState], List[Diagnostic]]:
        """Execute instructions on `state` until a branch fork, exit, or bound."""
        diags: List[Diagnostic] = []
        layout = module.type_registry.layout

        while state.call_stack and not state.terminated:
            if state.depth >= self.config.max_depth:
                state.terminated = True
                return (True, [], diags)

            frame = state.call_stack[-1]
            fn = frame.function
            blk = fn.blocks[frame.block_label]
            bkey = (fn.name, frame.block_label)

            if frame.instr_index == 0:
                covered_blocks.add(bkey)
                state.covered_blocks.add(bkey)
                block_hit_counts[bkey] = block_hit_counts.get(bkey, 0) + 1
                visits = state.block_visits.get(bkey, 0) + 1
                state.block_visits[bkey] = visits
                if visits > self.config.max_loop_iterations + 1:
                    state.terminated = True
                    return (True, [], diags)

            if frame.instr_index >= len(blk.instructions):
                state.terminated = True
                return (True, [], diags)

            ins = blk.instructions[frame.instr_index]
            state.depth += 1

            forked = self._execute_instruction(module, state, frame, ins, layout, diags)
            if state.terminated:
                return (True, [], diags)
            if forked is not None:
                return (False, forked, diags)

        return (True, [], diags)

    # ------------------------------------------------------------------
    # Instruction Semantics
    # ------------------------------------------------------------------

    def _eval_val(
        self, state: ExecutionState, frame: CallFrame, val: IRValue, layout: DataLayout
    ) -> SymVal:
        if isinstance(val, IRRegister):
            res = frame.regs.get(val.full_name)
            if res is not None:
                return res
            if isinstance(val.ir_type, PointerType):
                return SymbolicPointer.null()
            if isinstance(val.ir_type, BoolType):
                return bool_var(val.full_name)
            return bv_var(val.full_name, _type_bitwidth(val.ir_type, layout))

        if isinstance(val, IRGlobalRef):
            gptr = state.memory.get_global_ptr(val.name)
            return gptr if gptr is not None else SymbolicPointer.null()

        if isinstance(val, IRFunctionRef):
            fptr = state.memory.get_function_ptr(val.name)
            return fptr if fptr is not None else SymbolicPointer.null()

        if isinstance(val, IRUndef):
            name = self._next_sym_name("undef")
            if isinstance(val.ir_type, BoolType):
                return bool_var(name)
            if isinstance(val.ir_type, PointerType):
                return SymbolicPointer.null()
            return bv_var(name, _type_bitwidth(val.ir_type, layout))

        if isinstance(val, IRConst):
            if val.is_null or (isinstance(val.ir_type, PointerType) and val.value == 0):
                return SymbolicPointer.null()
            if isinstance(val.value, str):
                cached = self._string_globals.get(val.value)
                if cached is not None and state.memory.get_obj(cached.concrete_base or -1) is not None:
                    return cached
                raw = val.value.encode("utf-8") + b"\x00"
                sptr = state.memory.allocate(
                    name=f".str:{val.value[:16]}",
                    region=MemoryRegionKind.GLOBAL_VAR,
                    size_expr=len(raw),
                    alloc_fn="<literal>",
                    default_zero=True,
                )
                oid = sptr.concrete_base
                assert oid is not None
                for idx, byte_v in enumerate(raw):
                    state.memory.store_value(oid, bv_const(idx, 64), bv_const(byte_v, 8), 1)
                self._string_globals[val.value] = sptr
                return sptr
            if isinstance(val.ir_type, BoolType):
                return bool_const(bool(val.value))
            w = _type_bitwidth(val.ir_type, layout)
            if isinstance(val.value, bool):
                return bv_const(1 if val.value else 0, w)
            if isinstance(val.value, int):
                return bv_const(val.value, w)
            if isinstance(val.value, float):
                return bv_const(int(val.value), w)
            return bv_const(0, w)

        return bv_const(0, 64)

    @staticmethod
    def _to_bool(v: SymVal) -> SymBool:
        if isinstance(v, SymBool):
            return v
        if isinstance(v, SymbolicPointer):
            return lnot(v.is_null_cond())
        return neq(v, 0)

    @staticmethod
    def _to_bv(v: SymVal, width: int, signed: bool = False) -> SymBV:
        if isinstance(v, SymBV):
            return bv_resize(v, width, signed=signed)
        if isinstance(v, SymBool):
            res = ite(v, bv_const(1, width), bv_const(0, width))
            assert isinstance(res, SymBV)
            return res
        # SymbolicPointer -> integer representation preserving non-zero status
        nonnull_val = bv_add(bv_shl(v.base_bv, 32), bv_and(v.offset_expr, 0xFFFFFFFF))
        res = ite(v.is_null_cond(), bv_const(0, 64), nonnull_val)
        assert isinstance(res, SymBV)
        return bv_resize(res, width, signed=False)

    @staticmethod
    def _to_ptr(v: SymVal) -> SymbolicPointer:
        if isinstance(v, SymbolicPointer):
            return v
        if isinstance(v, SymBV):
            if v.bv_value == 0:
                return SymbolicPointer.null()
            return SymbolicPointer(bv_resize(v, 64, signed=False), bv_const(0, 64))
        return SymbolicPointer.null()

    def _execute_instruction(
        self,
        module: IRModule,
        state: ExecutionState,
        frame: CallFrame,
        ins: IRInstruction,
        layout: DataLayout,
        diags: List[Diagnostic],
    ) -> Optional[List[ExecutionState]]:
        op = ins.opcode
        fn = frame.function

        # 1. Terminators & Control Flow
        if op == IROpcode.BR:
            frame.prev_block_label = frame.block_label
            frame.block_label = ins.targets[0]
            frame.instr_index = 0
            return None

        if op == IROpcode.COND_BR:
            cond_expr = self._to_bool(self._eval_val(state, frame, ins.operands[0], layout))
            t_lbl, f_lbl = ins.targets[0], ins.targets[1]

            if cond_expr.is_true:
                frame.prev_block_label = frame.block_label
                frame.block_label = t_lbl
                frame.instr_index = 0
                return None
            if cond_expr.is_false:
                frame.prev_block_label = frame.block_label
                frame.block_label = f_lbl
                frame.instr_index = 0
                return None

            t_sat = self._solve_constraints(state.path_constraints + [cond_expr]) is not None
            f_sat = self._solve_constraints(state.path_constraints + [lnot(cond_expr)]) is not None

            if t_sat and not f_sat:
                state.path_constraints.append(cond_expr)
                frame.prev_block_label = frame.block_label
                frame.block_label = t_lbl
                frame.instr_index = 0
                return None
            if f_sat and not t_sat:
                state.path_constraints.append(lnot(cond_expr))
                frame.prev_block_label = frame.block_label
                frame.block_label = f_lbl
                frame.instr_index = 0
                return None
            if not t_sat and not f_sat:
                state.terminated = True
                return []

            # Both branches feasible -> fork!
            t_state = state.clone(self._next_state_id())
            t_state.path_constraints.append(cond_expr)
            t_state.witness.append(
                WitnessStep(
                    step_index=len(t_state.witness),
                    thread_id="main",
                    function_name=fn.name,
                    description=f"Branch true -> %{t_lbl} ({format_expr(cond_expr)})",
                    span=ins.span,
                    block_name=frame.block_label,
                )
            )
            t_fr = t_state.call_stack[-1]
            t_fr.prev_block_label = frame.block_label
            t_fr.block_label = t_lbl
            t_fr.instr_index = 0

            f_state = state.clone(self._next_state_id())
            f_state.path_constraints.append(lnot(cond_expr))
            f_state.witness.append(
                WitnessStep(
                    step_index=len(f_state.witness),
                    thread_id="main",
                    function_name=fn.name,
                    description=f"Branch false -> %{f_lbl} (!({format_expr(cond_expr)}))",
                    span=ins.span,
                    block_name=frame.block_label,
                )
            )
            f_fr = f_state.call_stack[-1]
            f_fr.prev_block_label = frame.block_label
            f_fr.block_label = f_lbl
            f_fr.instr_index = 0

            return [f_state, t_state]

        if op == IROpcode.SWITCH:
            sel_bv = self._to_bv(self._eval_val(state, frame, ins.operands[0], layout), 64, signed=True)
            default_lbl = ins.targets[0]
            forks: List[ExecutionState] = []
            neg_cases: List[SymBool] = []
            for case_val, tgt_lbl in ins.switch_cases:
                cond = eq(sel_bv, bv_const(case_val, 64))
                neg_cases.append(neq(sel_bv, bv_const(case_val, 64)))
                if self._solve_constraints(state.path_constraints + [cond]) is not None:
                    cs = state.clone(self._next_state_id())
                    if not cond.is_true:
                        cs.path_constraints.append(cond)
                    cfr = cs.call_stack[-1]
                    cfr.prev_block_label = frame.block_label
                    cfr.block_label = tgt_lbl
                    cfr.instr_index = 0
                    forks.append(cs)
            def_cond = land(*neg_cases) if neg_cases else bool_const(True)
            if self._solve_constraints(state.path_constraints + [def_cond]) is not None:
                ds = state.clone(self._next_state_id())
                if not def_cond.is_true:
                    ds.path_constraints.append(def_cond)
                dfr = ds.call_stack[-1]
                dfr.prev_block_label = frame.block_label
                dfr.block_label = default_lbl
                dfr.instr_index = 0
                forks.append(ds)
            if len(forks) == 1:
                only = forks[0]
                state.path_constraints = only.path_constraints
                frame.prev_block_label = frame.block_label
                frame.block_label = only.call_stack[-1].block_label
                frame.instr_index = 0
                return None
            return forks

        if op in (IROpcode.UNREACHABLE, IROpcode.THREAD_EXIT):
            state.terminated = True
            return []

        if op == IROpcode.RET:
            ret_val = self._eval_val(state, frame, ins.operands[0], layout) if ins.operands else None
            # 1. Check dangling stack return
            local_set = set(frame.local_allocas)
            if isinstance(ret_val, SymbolicPointer):
                for cid in ret_val.candidate_bases():
                    if cid in local_set:
                        model = self._solve_constraints(
                            state.path_constraints + [eq(ret_val.base_bv, cid)]
                        )
                        if model is not None:
                            obj = state.memory.get_obj(cid)
                            diags.append(
                                self._make_diagnostic(
                                    state=state,
                                    category=BugCategory.DANGLING_STACK_RETURN,
                                    message=f"Returning pointer to local stack variable '{obj.name if obj else cid}'",
                                    fn_name=fn.name,
                                    span=ins.span,
                                    model=model,
                                    failing_expr=eq(ret_val.base_bv, cid),
                                )
                            )

            # 2. Pop frame & mark local stack objects dead
            popped = state.call_stack.pop()
            state.memory.mark_stack_frame_dead(popped.local_allocas)

            # 3. Reachability-based heap memory leak check
            live_roots: List[Any] = []
            if ret_val is not None:
                live_roots.append(ret_val)
            surviving_objs: List[int] = []
            for caller_fr in state.call_stack:
                if caller_fr.function.name not in self._liveness_cache:
                    self._liveness_cache[caller_fr.function.name] = _compute_liveness(caller_fr.function)
                lmap = self._liveness_cache[caller_fr.function.name]
                live_names = _live_regs_after(caller_fr, lmap)
                for rname in live_names:
                    if rname in caller_fr.regs:
                        live_roots.append(caller_fr.regs[rname])
                surviving_objs.extend(caller_fr.local_allocas)
            for gname in module.globals:
                gp = state.memory.get_global_ptr(gname)
                if gp is not None and gp.concrete_base is not None:
                    surviving_objs.append(gp.concrete_base)

            leaks = state.memory.find_unreachable_heap_leaks(live_roots, surviving_objs)
            if leaks:
                model = self._solve_constraints(state.path_constraints)
                if model is not None:
                    for leaked_obj in leaks:
                        sec = [("allocated here", leaked_obj.alloc_span)] if leaked_obj.alloc_span else []
                        l_sz = leaked_obj.concrete_size
                        diags.append(
                            self._make_diagnostic(
                                state=state,
                                category=BugCategory.MEMORY_LEAK,
                                message=(
                                    f"Memory leak of '{leaked_obj.name}' "
                                    f"(allocated in {leaked_obj.alloc_fn or fn.name}, unreachable at return from {fn.name})"
                                ),
                                fn_name=fn.name,
                                span=ins.span or leaked_obj.alloc_span,
                                model=model,
                                secondary_spans=sec,
                                leaked_bytes=l_sz,
                            )
                        )

            # 4. Resume caller if any (caller.instr_index was already advanced past CALL)
            if not state.call_stack:
                state.terminated = True
                return []
            caller = state.call_stack[-1]
            if popped.return_target_reg is not None and ret_val is not None:
                caller.regs[popped.return_target_reg] = ret_val
            return None

        # Advance instruction pointer for non-terminator instructions (calls override if pushing frame)
        frame.instr_index += 1

        # 2. Pure / SSA / Arithmetic / Comparison Instructions
        if op == IROpcode.PHI:
            chosen_val: Optional[IRValue] = None
            for inc_lbl, inc_v in ins.phi_incoming:
                if inc_lbl == frame.prev_block_label:
                    chosen_val = inc_v
                    break
            if chosen_val is None and ins.phi_incoming:
                chosen_val = ins.phi_incoming[0][1]
            if ins.result is not None and chosen_val is not None:
                frame.regs[ins.result.full_name] = self._eval_val(state, frame, chosen_val, layout)
            return None

        if op == IROpcode.COPY and ins.result is not None:
            frame.regs[ins.result.full_name] = self._eval_val(state, frame, ins.operands[0], layout)
            return None

        if op == IROpcode.SELECT and ins.result is not None:
            c = self._to_bool(self._eval_val(state, frame, ins.operands[0], layout))
            tv = self._eval_val(state, frame, ins.operands[1], layout)
            fv = self._eval_val(state, frame, ins.operands[2], layout)
            frame.regs[ins.result.full_name] = self._ite_symval(c, tv, fv)
            return None

        if op == IROpcode.CAST and ins.result is not None:
            src_ir = ins.operands[0]
            src_val = self._eval_val(state, frame, src_ir, layout)
            tgt_t = ins.target_type or ins.result.ir_type
            if isinstance(tgt_t, PointerType):
                frame.regs[ins.result.full_name] = self._to_ptr(src_val)
            elif isinstance(tgt_t, BoolType):
                frame.regs[ins.result.full_name] = self._to_bool(src_val)
            else:
                tgt_w = _type_bitwidth(tgt_t, layout)
                frame.regs[ins.result.full_name] = self._to_bv(src_val, tgt_w, signed=_is_signed(src_ir.ir_type))
            return None

        if op in (IROpcode.NEG, IROpcode.NOT, IROpcode.LNOT) and ins.result is not None:
            v = self._eval_val(state, frame, ins.operands[0], layout)
            if op == IROpcode.LNOT:
                frame.regs[ins.result.full_name] = lnot(self._to_bool(v))
            else:
                bv = self._to_bv(v, _type_bitwidth(ins.result.ir_type, layout), signed=_is_signed(ins.result.ir_type))
                frame.regs[ins.result.full_name] = bv_neg(bv) if op == IROpcode.NEG else bv_not(bv)
            return None

        if op in (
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
        ):
            if ins.result is None:
                return None
            w = _type_bitwidth(ins.result.ir_type, layout)
            s_flag = _is_signed(ins.result.ir_type)
            lhs_bv = self._to_bv(self._eval_val(state, frame, ins.operands[0], layout), w, signed=s_flag)
            rhs_bv = self._to_bv(self._eval_val(state, frame, ins.operands[1], layout), w, signed=s_flag)

            if op in (IROpcode.SDIV, IROpcode.UDIV, IROpcode.SREM, IROpcode.UREM):
                div_zero_cond = eq(rhs_bv, 0)
                model = self._solve_constraints(state.path_constraints + [div_zero_cond])
                if model is not None:
                    diags.append(
                        self._make_diagnostic(
                            state=state,
                            category=BugCategory.DIVISION_BY_ZERO,
                            message="Division or modulo by zero",
                            fn_name=fn.name,
                            span=ins.span,
                            model=model,
                            failing_expr=div_zero_cond,
                        )
                    )
                    # Constrain divisor nonzero along continuing path
                    if not div_zero_cond.is_true:
                        state.path_constraints.append(neq(rhs_bv, 0))

            bv_ops = {
                IROpcode.ADD: bv_add,
                IROpcode.SUB: bv_sub,
                IROpcode.MUL: bv_mul,
                IROpcode.SDIV: bv_sdiv,
                IROpcode.UDIV: bv_udiv,
                IROpcode.SREM: bv_srem,
                IROpcode.UREM: bv_urem,
                IROpcode.AND: bv_and,
                IROpcode.OR: bv_or,
                IROpcode.XOR: bv_xor,
                IROpcode.SHL: bv_shl,
                IROpcode.LSHR: bv_lshr,
                IROpcode.ASHR: bv_ashr,
            }
            frame.regs[ins.result.full_name] = bv_ops[op](lhs_bv, rhs_bv)
            return None

        if op in (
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
        ):
            if ins.result is None:
                return None
            v1 = self._eval_val(state, frame, ins.operands[0], layout)
            v2 = self._eval_val(state, frame, ins.operands[1], layout)

            if isinstance(v1, SymbolicPointer) or isinstance(v2, SymbolicPointer):
                p1 = self._to_ptr(v1)
                p2 = self._to_ptr(v2)
                if op == IROpcode.CMP_EQ:
                    cmp_res = p1.eq_cond(p2)
                elif op == IROpcode.CMP_NE:
                    cmp_res = lnot(p1.eq_cond(p2))
                elif op in (IROpcode.CMP_SLT, IROpcode.CMP_ULT):
                    cmp_res = bv_slt(p1.offset_expr, p2.offset_expr)
                elif op in (IROpcode.CMP_SLE, IROpcode.CMP_ULE):
                    cmp_res = bv_sle(p1.offset_expr, p2.offset_expr)
                elif op in (IROpcode.CMP_SGT, IROpcode.CMP_UGT):
                    cmp_res = bv_sgt(p1.offset_expr, p2.offset_expr)
                else:
                    cmp_res = bv_sge(p1.offset_expr, p2.offset_expr)
                frame.regs[ins.result.full_name] = cmp_res
                return None

            if isinstance(v1, SymBool) and isinstance(v2, SymBool) and op in (IROpcode.CMP_EQ, IROpcode.CMP_NE):
                frame.regs[ins.result.full_name] = eq(v1, v2) if op == IROpcode.CMP_EQ else neq(v1, v2)
                return None

            w1 = _type_bitwidth(ins.operands[0].ir_type, layout)
            w2 = _type_bitwidth(ins.operands[1].ir_type, layout)
            cw = max(w1, w2)
            s1 = _is_signed(ins.operands[0].ir_type)
            s2 = _is_signed(ins.operands[1].ir_type)
            b1 = self._to_bv(v1, cw, signed=s1)
            b2 = self._to_bv(v2, cw, signed=s2)
            cmp_map = {
                IROpcode.CMP_EQ: eq,
                IROpcode.CMP_NE: neq,
                IROpcode.CMP_SLT: bv_slt,
                IROpcode.CMP_SLE: bv_sle,
                IROpcode.CMP_SGT: bv_sgt,
                IROpcode.CMP_SGE: bv_sge,
                IROpcode.CMP_ULT: bv_ult,
                IROpcode.CMP_ULE: bv_ule,
                IROpcode.CMP_UGT: bv_ugt,
                IROpcode.CMP_UGE: bv_uge,
            }
            frame.regs[ins.result.full_name] = cmp_map[op](b1, b2)
            return None

        # 3. Memory & Pointer Instructions
        if op == IROpcode.ALLOCA and ins.result is not None:
            t_type = ins.target_type or (
                ins.result.ir_type.pointee if isinstance(ins.result.ir_type, PointerType) else layout
            )
            sz = ins.alloc_size_bytes or (
                t_type.size_bytes(layout) if isinstance(t_type, Type) else 8
            )
            sz = max(1, sz)
            is_sync = isinstance(t_type, Type) and t_type.is_sync_object()
            ptr = state.memory.allocate(
                name=ins.result.source_name or ins.result.name,
                region=MemoryRegionKind.STACK_ALLOCA,
                size_expr=sz,
                alloc_fn=fn.name,
                span=ins.span,
                default_zero=is_sync,
                is_sync_object=is_sync,
            )
            if ptr.concrete_base is not None:
                frame.local_allocas.append(ptr.concrete_base)
            frame.regs[ins.result.full_name] = ptr
            return None

        if op == IROpcode.MALLOC and ins.result is not None:
            sz_bv = self._to_bv(self._eval_val(state, frame, ins.operands[0], layout), 64, signed=False)
            # Check suspicious signed/size overflow (> 2^62)
            ov_cond = bv_ugt(sz_bv, bv_const(1 << 62, 64))
            ov_model = self._solve_constraints(state.path_constraints + [ov_cond])
            if ov_model is not None:
                diags.append(
                    self._make_diagnostic(
                        state=state,
                        category=BugCategory.ALLOC_SIZE_OVERFLOW,
                        message="Potential integer overflow / negative size passed to malloc()",
                        fn_name=fn.name,
                        span=ins.span,
                        model=ov_model,
                        failing_expr=ov_cond,
                    )
                )
            ptr = state.memory.allocate(
                name=f"malloc@{fn.name}:{ins.span.start.line if ins.span else ins.instr_id}",
                region=MemoryRegionKind.HEAP_ALLOC,
                size_expr=sz_bv,
                alloc_fn=fn.name,
                span=ins.span,
                default_zero=False,
            )
            frame.regs[ins.result.full_name] = ptr
            return None

        if op == IROpcode.CALLOC and ins.result is not None:
            n_bv = self._to_bv(self._eval_val(state, frame, ins.operands[0], layout), 64, signed=False)
            el_bv = self._to_bv(self._eval_val(state, frame, ins.operands[1], layout), 64, signed=False)
            total_bv = bv_mul(n_bv, el_bv)
            # Division-free 64-bit unsigned multiplication overflow check
            ov_cond: Optional[SymBool] = None
            ov_model: Optional[Dict[str, Any]] = None
            if el_bv.bv_value is not None:
                if el_bv.bv_value > 0:
                    ov_cond = bv_ugt(n_bv, bv_const(((1 << 64) - 1) // el_bv.bv_value, 64))
                    ov_model = self._solve_constraints(state.path_constraints + [ov_cond])
            elif n_bv.bv_value is not None:
                if n_bv.bv_value > 0:
                    ov_cond = bv_ugt(el_bv, bv_const(((1 << 64) - 1) // n_bv.bv_value, 64))
                    ov_model = self._solve_constraints(state.path_constraints + [ov_cond])
            else:
                fast_ov = land(
                    neq(bv_extract(n_bv, 63, 32), 0),
                    neq(bv_extract(el_bv, 63, 32), 0),
                )
                ov_model = self._solve_constraints(state.path_constraints + [fast_ov])
                if ov_model is not None:
                    ov_cond = fast_ov
                else:
                    wide_prod = bv_mul(bv_zext(n_bv, 128), bv_zext(el_bv, 128))
                    ov_cond = neq(bv_extract(wide_prod, 127, 64), 0)
                    ov_model = self._solve_constraints(state.path_constraints + [ov_cond])
            if ov_model is not None and ov_cond is not None:
                diags.append(
                    self._make_diagnostic(
                        state=state,
                        category=BugCategory.ALLOC_SIZE_OVERFLOW,
                        message="Integer overflow in calloc(count, size) multiplication",
                        fn_name=fn.name,
                        span=ins.span,
                        model=ov_model,
                        failing_expr=ov_cond,
                    )
                )
            ptr = state.memory.allocate(
                name=f"calloc@{fn.name}:{ins.span.start.line if ins.span else ins.instr_id}",
                region=MemoryRegionKind.HEAP_ALLOC,
                size_expr=total_bv,
                alloc_fn=fn.name,
                span=ins.span,
                default_zero=True,
            )
            frame.regs[ins.result.full_name] = ptr
            return None

        if op == IROpcode.REALLOC and ins.result is not None:
            old_ptr = self._to_ptr(self._eval_val(state, frame, ins.operands[0], layout))
            new_sz = self._to_bv(self._eval_val(state, frame, ins.operands[1], layout), 64, signed=False)
            if old_ptr.is_definitely_null:
                ptr = state.memory.allocate(
                    name=f"realloc@{fn.name}:{ins.span.start.line if ins.span else ins.instr_id}",
                    region=MemoryRegionKind.HEAP_ALLOC,
                    size_expr=new_sz,
                    alloc_fn=fn.name,
                    span=ins.span,
                    default_zero=False,
                )
                frame.regs[ins.result.full_name] = ptr
                return None

            findings, to_free = state.memory.check_free(old_ptr, state.path_constraints)
            for f in findings:
                self._emit_finding(state, f, fn.name, ins.span, diags)
            if new_sz.bv_value == 0:
                for oid in to_free:
                    state.memory.mark_freed(oid, ins.span)
                frame.regs[ins.result.full_name] = SymbolicPointer.null()
                return None

            new_ptr = state.memory.allocate(
                name=f"realloc@{fn.name}:{ins.span.start.line if ins.span else ins.instr_id}",
                region=MemoryRegionKind.HEAP_ALLOC,
                size_expr=new_sz,
                alloc_fn=fn.name,
                span=ins.span,
                default_zero=False,
            )
            new_oid = new_ptr.concrete_base
            assert new_oid is not None
            if to_free:
                old_oid = to_free[0]
                old_obj = state.memory.get_obj(old_oid)
                if old_obj is not None:
                    copy_len = old_obj.concrete_size if old_obj.concrete_size is not None else 64
                    if new_sz.bv_value is not None:
                        copy_len = min(copy_len, new_sz.bv_value)
                    state.memory.copy_bytes(new_oid, bv_const(0, 64), old_oid, bv_const(0, 64), bv_const(copy_len, 64))
                    state.memory.mark_freed(old_oid, ins.span)
            frame.regs[ins.result.full_name] = new_ptr
            return None

        if op == IROpcode.FREE:
            ptr = self._to_ptr(self._eval_val(state, frame, ins.operands[0], layout))
            findings, to_free = state.memory.check_free(ptr, state.path_constraints)
            for f in findings:
                self._emit_finding(state, f, fn.name, ins.span, diags)
            for oid in to_free:
                state.memory.mark_freed(oid, ins.span)
            return None

        if op == IROpcode.GEP and ins.result is not None:
            base_ptr = self._to_ptr(self._eval_val(state, frame, ins.operands[0], layout))
            base_t = ins.operands[0].ir_type
            if ins.field_name is not None or ins.field_index is not None:
                agg_t = base_t.pointee if isinstance(base_t, PointerType) else base_t
                delta_bytes = 0
                if isinstance(agg_t, StructType):
                    fld = agg_t.get_field(ins.field_name) if ins.field_name else None
                    if fld is None and ins.field_index is not None and ins.field_index < len(agg_t.fields):
                        fld = agg_t.fields[ins.field_index]
                    if fld is not None:
                        delta_bytes = fld.offset_bytes
                frame.regs[ins.result.full_name] = base_ptr.add_offset(delta_bytes)
            else:
                idx_ir = ins.operands[1] if len(ins.operands) > 1 else IRConst(module.type_registry.i64_t, 0)
                idx_bv = self._to_bv(self._eval_val(state, frame, idx_ir, layout), 64, signed=_is_signed(idx_ir.ir_type))
                elem_t = ins.result.ir_type.pointee if isinstance(ins.result.ir_type, PointerType) else None
                elem_sz = max(1, elem_t.size_bytes(layout)) if elem_t is not None else 1
                frame.regs[ins.result.full_name] = base_ptr.add_offset(bv_mul(idx_bv, elem_sz))
            return None

        if op == IROpcode.PTR_DIFF and ins.result is not None:
            p1 = self._to_ptr(self._eval_val(state, frame, ins.operands[0], layout))
            p2 = self._to_ptr(self._eval_val(state, frame, ins.operands[1], layout))
            elem_t = ins.operands[0].ir_type.pointee if isinstance(ins.operands[0].ir_type, PointerType) else None
            elem_sz = max(1, elem_t.size_bytes(layout)) if elem_t is not None else 1
            diff = bv_sdiv(bv_sub(p1.offset_expr, p2.offset_expr), elem_sz)
            frame.regs[ins.result.full_name] = bv_resize(diff, _type_bitwidth(ins.result.ir_type, layout), signed=True)
            return None

        if op in (IROpcode.LOAD, IROpcode.ATOMIC_LOAD) and ins.result is not None:
            ptr = self._to_ptr(self._eval_val(state, frame, ins.operands[0], layout))
            access_bytes = max(1, ins.result.ir_type.size_bytes(layout))
            findings, valid_oids = state.memory.check_access(
                ptr, access_bytes, is_write=False, path_constraints=state.path_constraints
            )
            for f in findings:
                self._emit_finding(state, f, fn.name, ins.span, diags)

            expect_ptr = isinstance(ins.result.ir_type, PointerType)
            if not valid_oids:
                # Error-only path (e.g., null deref / UAF): synthesize fresh value and terminate path if fatal
                if expect_ptr:
                    frame.regs[ins.result.full_name] = SymbolicPointer.null()
                else:
                    frame.regs[ins.result.full_name] = bv_var(
                        self._next_sym_name("err_ld"), _type_bitwidth(ins.result.ir_type, layout)
                    )
                state.terminated = True
                return []

            if len(valid_oids) == 1:
                loaded = state.memory.load_value(valid_oids[0], ptr.offset_expr, access_bytes, expect_pointer=expect_ptr)
            else:
                loaded = state.memory.load_value(valid_oids[0], ptr.offset_expr, access_bytes, expect_pointer=expect_ptr)
                for oid in valid_oids[1:]:
                    alt = state.memory.load_value(oid, ptr.offset_expr, access_bytes, expect_pointer=expect_ptr)
                    loaded = self._ite_symval(eq(ptr.base_bv, oid), alt, loaded)

            if isinstance(ins.result.ir_type, BoolType) and isinstance(loaded, SymBV):
                loaded = neq(loaded, 0)
            frame.regs[ins.result.full_name] = loaded
            return None

        if op in (IROpcode.STORE, IROpcode.ATOMIC_STORE):
            val_ir = ins.operands[0]
            ptr_ir = ins.operands[1]
            val = self._eval_val(state, frame, val_ir, layout)
            ptr = self._to_ptr(self._eval_val(state, frame, ptr_ir, layout))
            access_bytes = max(1, val_ir.ir_type.size_bytes(layout))
            findings, valid_oids = state.memory.check_access(
                ptr, access_bytes, is_write=True, path_constraints=state.path_constraints
            )
            for f in findings:
                self._emit_finding(state, f, fn.name, ins.span, diags)

            if not valid_oids:
                state.terminated = True
                return []

            for oid in valid_oids:
                state.memory.store_value(oid, ptr.offset_expr, val, access_bytes)
            return None

        if op == IROpcode.MEMSET:
            dst_ptr = self._to_ptr(self._eval_val(state, frame, ins.operands[0], layout))
            b_val = self._to_bv(self._eval_val(state, frame, ins.operands[1], layout), 8, signed=False)
            ln = self._to_bv(self._eval_val(state, frame, ins.operands[2], layout), 64, signed=False)
            c_len = ln.bv_value if ln.bv_value is not None else 1
            findings, valid_oids = state.memory.check_access(
                dst_ptr, max(1, c_len), is_write=True, path_constraints=state.path_constraints
            )
            for f in findings:
                self._emit_finding(state, f, fn.name, ins.span, diags)
            for oid in valid_oids:
                state.memory.memset_bytes(oid, dst_ptr.offset_expr, b_val, ln)
            if ins.result is not None:
                frame.regs[ins.result.full_name] = dst_ptr
            return None

        if op in (IROpcode.MEMCPY, IROpcode.MEMMOVE):
            dst_ptr = self._to_ptr(self._eval_val(state, frame, ins.operands[0], layout))
            src_ptr = self._to_ptr(self._eval_val(state, frame, ins.operands[1], layout))
            ln = self._to_bv(self._eval_val(state, frame, ins.operands[2], layout), 64, signed=False)
            c_len = ln.bv_value if ln.bv_value is not None else 1
            f_dst, d_oids = state.memory.check_access(
                dst_ptr, max(1, c_len), is_write=True, path_constraints=state.path_constraints
            )
            f_src, s_oids = state.memory.check_access(
                src_ptr, max(1, c_len), is_write=False, path_constraints=state.path_constraints
            )
            for f in f_dst + f_src:
                self._emit_finding(state, f, fn.name, ins.span, diags)
            if d_oids and s_oids:
                state.memory.copy_bytes(d_oids[0], dst_ptr.offset_expr, s_oids[0], src_ptr.offset_expr, ln)
            if ins.result is not None:
                frame.regs[ins.result.full_name] = dst_ptr
            return None

        # 4. Atomics (sequential single-thread semantics inside SymbolicExecutor)
        if op == IROpcode.ATOMIC_RMW and ins.result is not None:
            ptr = self._to_ptr(self._eval_val(state, frame, ins.operands[0], layout))
            arg_bv = self._to_bv(self._eval_val(state, frame, ins.operands[1], layout), _type_bitwidth(ins.result.ir_type, layout))
            access_bytes = max(1, ins.result.ir_type.size_bytes(layout))
            findings, valid_oids = state.memory.check_access(
                ptr, access_bytes, is_write=True, path_constraints=state.path_constraints
            )
            for f in findings:
                self._emit_finding(state, f, fn.name, ins.span, diags)
            if not valid_oids:
                frame.regs[ins.result.full_name] = bv_const(0, arg_bv.width)
                return None
            old_val = state.memory.load_value(valid_oids[0], ptr.offset_expr, access_bytes)
            old_bv = self._to_bv(old_val, arg_bv.width)
            rmw_map = {
                "add": lambda a, b: bv_add(a, b),
                "sub": lambda a, b: bv_sub(a, b),
                "and": lambda a, b: bv_and(a, b),
                "or": lambda a, b: bv_or(a, b),
                "xor": lambda a, b: bv_xor(a, b),
                "xchg": lambda a, b: b,
            }
            rmw_key = ins.rmw_op.value if ins.rmw_op else "add"
            new_bv = rmw_map[rmw_key](old_bv, arg_bv)
            state.memory.store_value(valid_oids[0], ptr.offset_expr, new_bv, access_bytes)
            frame.regs[ins.result.full_name] = old_bv
            return None

        if op == IROpcode.ATOMIC_CAS and ins.result is not None:
            obj_ptr = self._to_ptr(self._eval_val(state, frame, ins.operands[0], layout))
            exp_ptr = self._to_ptr(self._eval_val(state, frame, ins.operands[1], layout))
            des_bv = self._to_bv(self._eval_val(state, frame, ins.operands[2], layout), 32)
            _, valid_oids = state.memory.check_access(obj_ptr, 4, is_write=True, path_constraints=state.path_constraints)
            _, exp_oids = state.memory.check_access(exp_ptr, 4, is_write=False, path_constraints=state.path_constraints)
            if valid_oids and exp_oids:
                cur_v = self._to_bv(state.memory.load_value(valid_oids[0], obj_ptr.offset_expr, 4), 32)
                exp_v = self._to_bv(state.memory.load_value(exp_oids[0], exp_ptr.offset_expr, 4), 32)
                ok_cond = eq(cur_v, exp_v)
                state.memory.store_value(valid_oids[0], obj_ptr.offset_expr, ite(ok_cond, des_bv, cur_v), 4)
                state.memory.store_value(exp_oids[0], exp_ptr.offset_expr, cur_v, 4)
                frame.regs[ins.result.full_name] = ok_cond
            else:
                frame.regs[ins.result.full_name] = bool_const(False)
            return None

        # 5. Verification Intrinsics
        if op == IROpcode.NONDET and ins.result is not None:
            vname = self._next_sym_name(ins.callee_name or "nondet")
            if isinstance(ins.result.ir_type, BoolType):
                sb = bool_var(vname)
                state.sym_inputs.append((vname, sb, False, 1, ins.span))
                frame.regs[ins.result.full_name] = sb
            else:
                w = _type_bitwidth(ins.result.ir_type, layout)
                bv = bv_var(vname, w)
                state.sym_inputs.append((vname, bv, _is_signed(ins.result.ir_type), w, ins.span))
                frame.regs[ins.result.full_name] = bv
            return None

        if op == IROpcode.ASSUME:
            cond = self._to_bool(self._eval_val(state, frame, ins.operands[0], layout))
            if cond.is_false or self._solve_constraints(state.path_constraints + [cond]) is None:
                state.terminated = True
                return []
            if not cond.is_true:
                state.path_constraints.append(cond)
            return None

        if op == IROpcode.ASSERT:
            cond = self._to_bool(self._eval_val(state, frame, ins.operands[0], layout))
            fail_cond = lnot(cond)
            model = self._solve_constraints(state.path_constraints + [fail_cond])
            if model is not None:
                diags.append(
                    self._make_diagnostic(
                        state=state,
                        category=BugCategory.ASSERTION_FAILURE,
                        message=f"Assertion violation: {format_expr(cond)} can be false",
                        fn_name=fn.name,
                        span=ins.span,
                        model=model,
                        failing_expr=fail_cond,
                    )
                )
            if not cond.is_false and self._solve_constraints(state.path_constraints + [cond]) is not None:
                if not cond.is_true:
                    state.path_constraints.append(cond)
            else:
                state.terminated = True
                return []
            return None

        # 6. Function Calls & External Stubs
        if op in (IROpcode.CALL, IROpcode.INDIRECT_CALL):
            callee_name = ins.callee_name
            arg_vals = [self._eval_val(state, frame, a, layout) for a in ins.operands]
            if op == IROpcode.INDIRECT_CALL and arg_vals:
                fn_ptr = self._to_ptr(arg_vals[0])
                arg_vals = arg_vals[1:]
                cands: List[Tuple[str, SymBool]] = []
                for fname in module.function_order:
                    fp = state.memory.get_function_ptr(fname)
                    if fp is None or fp.concrete_base is None:
                        continue
                    if fn_ptr.concrete_base is not None:
                        if fp.concrete_base == fn_ptr.concrete_base:
                            callee_name = fname
                            break
                    elif fp.concrete_base in fn_ptr.candidate_bases():
                        cond = eq(fn_ptr.base_bv, fp.concrete_base)
                        if self._solve_constraints(state.path_constraints + [cond]) is not None:
                            cands.append((fname, cond))
                if callee_name is None and len(cands) == 1:
                    callee_name = cands[0][0]
                    if not cands[0][1].is_true:
                        state.path_constraints.append(cands[0][1])
                elif callee_name is None and len(cands) > 1:
                    forks: List[ExecutionState] = []
                    for cname, ccond in cands:
                        cf = state.clone(self._next_state_id())
                        if not ccond.is_true:
                            cf.path_constraints.append(ccond)
                        c_callee = module.get_function(cname)
                        if c_callee is not None and not c_callee.is_declaration and c_callee.entry_block in c_callee.blocks:
                            c_regs: Dict[str, SymVal] = {}
                            for idx, p in enumerate(c_callee.parameters):
                                if idx < len(arg_vals):
                                    c_regs[p.register.full_name] = arg_vals[idx]
                                else:
                                    v, _ = self._symbolize_param(cf.memory, p.name, p.ir_type, layout, ins.span)
                                    c_regs[p.register.full_name] = v
                            cf.call_stack.append(
                                CallFrame(
                                    function=c_callee,
                                    block_label=c_callee.entry_block,
                                    regs=c_regs,
                                    call_site_span=ins.span,
                                    return_target_reg=ins.result.full_name if ins.result is not None else None,
                                )
                            )
                        forks.append(cf)
                    return forks

            callee = module.get_function(callee_name) if callee_name else None
            if callee is not None and not callee.is_declaration and callee.entry_block in callee.blocks:
                if len(state.call_stack) >= 16:
                    # Bounded recursion fallback
                    if ins.result is not None:
                        frame.regs[ins.result.full_name] = self._fresh_result_sym(
                            ins.result.ir_type, layout, state, ins.span
                        )
                    return None
                callee_regs: Dict[str, SymVal] = {}
                for idx, p in enumerate(callee.parameters):
                    if idx < len(arg_vals):
                        callee_regs[p.register.full_name] = arg_vals[idx]
                    else:
                        v, _ = self._symbolize_param(state.memory, p.name, p.ir_type, layout, ins.span)
                        callee_regs[p.register.full_name] = v
                new_frame = CallFrame(
                    function=callee,
                    block_label=callee.entry_block,
                    regs=callee_regs,
                    call_site_span=ins.span,
                    return_target_reg=ins.result.full_name if ins.result is not None else None,
                )
                state.call_stack.append(new_frame)
                state.witness.append(
                    WitnessStep(
                        step_index=len(state.witness),
                        thread_id="main",
                        function_name=fn.name,
                        description=f"Call @{callee.name}(...)",
                        span=ins.span,
                        block_name=frame.block_label,
                    )
                )
                return None

            # External function / declaration stub
            if callee_name in ("abort", "exit", "_exit"):
                state.terminated = True
                return []
            if ins.result is not None:
                frame.regs[ins.result.full_name] = self._fresh_result_sym(
                    ins.result.ir_type, layout, state, ins.span, hint=callee_name or "ext"
                )
            return None

        # 7. Default for unhandled sync ops in single-thread explorer
        if ins.result is not None:
            frame.regs[ins.result.full_name] = bv_const(0, _type_bitwidth(ins.result.ir_type, layout))
        return None

    def _fresh_result_sym(
        self,
        ir_type: Type,
        layout: DataLayout,
        state: ExecutionState,
        span: Optional[SourceSpan],
        hint: str = "ext",
    ) -> SymVal:
        name = self._next_sym_name(hint)
        if isinstance(ir_type, BoolType):
            sb = bool_var(name)
            state.sym_inputs.append((name, sb, False, 1, span))
            return sb
        if isinstance(ir_type, PointerType):
            return SymbolicPointer.null()
        w = _type_bitwidth(ir_type, layout)
        bv = bv_var(name, w)
        state.sym_inputs.append((name, bv, _is_signed(ir_type), w, span))
        return bv


__all__ = [
    "CallFrame",
    "ExecutionState",
    "SearchStrategy",
    "SymbolicExecResult",
    "SymbolicExecutor",
]
