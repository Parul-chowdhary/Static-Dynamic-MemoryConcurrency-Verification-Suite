"""Lock-graph builder, static happens-before partial order, and deadlock verifier.

Reuses ``DirectedGraph`` from ``memcon_verify.core.graph`` for Tarjan SCC
decomposition and Johnson elementary cycle enumeration, layered with:

- ``HappensBeforeAnalyzer``: Static thread spawn/join partial order over
  ``ThreadContext``s and intra-function ``ProgramPoint``s, excluding phases
  separated by ``pthread_create`` / ``pthread_join`` barriers.
- ``LockGraph`` & ``LockGraphBuilder``: Context-sensitive instantiation of
  interprocedural lock summaries into a concrete lock-acquisition multigraph.
- ``DeadlockAnalyzer``: Detects ``DEADLOCK_CYCLE`` (ABBA, N-cycles, and
  multi-instance thread pools), ``SELF_DEADLOCK``, ``RWLOCK_UPGRADE_DEADLOCK``,
  ``UNLOCK_WITHOUT_LOCK``, ``LOCK_LEAK``, ``LOCK_DESTROY_WHILE_HELD``, and
  ``BLOCKING_WITH_LOCK_HELD``, with gate-lock filtering, happens-before
  filtering, ``Counterexample`` construction, and chronological ``WitnessStep``s.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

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
from ..core.graph import DirectedGraph, DominatorTree
from ..core.source import SourceSpan
from ..core.types import LockKind
from ..frontend.ir import IRFunction, IRFunctionRef, IRInstruction, IRModule, IROpcode
from ..frontend.ir_passes import LoopInfoPass, NaturalLoop
from ..frontend.points_to_prepass import PointsToResult
from .interprocedural_lock import (
    BlockingWithLockHeldSite,
    DestroyWhileHeldSite,
    FunctionLockSummary,
    InterproceduralLockAnalyzer,
    LockLeakSite,
    RwlockUpgradeSite,
    SelfDeadlockSite,
    SymbolicLockEdge,
    UnlockWithoutLockSite,
)
from .lock_model import (
    LockAcquisitionMode,
    LockEdgeContext,
    LockEquivalenceRegistry,
    LockId,
    PointerTargetResolver,
    ProgramPoint,
    SymbolicTarget,
    TargetOriginKind,
    ThreadContext,
)


@dataclass
class _SpawnEdgeInfo:
    """Internal spawn-site metadata connecting parent point to child ThreadContext."""

    child_ctx: ThreadContext
    spawn_point_in_root: ProgramPoint
    handle_id: Optional[str]
    spawn_in_loop: bool
    join_points_in_root: List[ProgramPoint] = field(default_factory=list)
    join_in_loop_blocks: Set[str] = field(default_factory=set)
    arg_bindings: Dict[int, Tuple[SymbolicTarget, ...]] = field(default_factory=dict)


class HappensBeforeAnalyzer:
    """Static thread-spawn and thread-join partial-order analyzer.

    Computes whether two static events ``(thread_ctx_1, point_1)`` and
    ``(thread_ctx_2, point_2)`` may overlap concurrently under POSIX thread
    creation/join semantics.
    """

    def __init__(
        self,
        module: IRModule,
        resolver: PointerTargetResolver,
    ) -> None:
        self.module = module
        self.resolver = resolver
        self.thread_contexts: List[ThreadContext] = []
        self.thread_arg_bindings: Dict[str, Dict[int, Tuple[SymbolicTarget, ...]]] = {}
        self.thread_private_allocs: Dict[str, FrozenSet[str]] = {}
        self._ctx_by_id: Dict[str, ThreadContext] = {}
        self._spawn_info: Dict[str, _SpawnEdgeInfo] = {}
        self._parent_map: Dict[str, Optional[str]] = {}
        self._cfgs: Dict[str, DirectedGraph[str, str]] = {}
        self._doms: Dict[str, DominatorTree[str]] = {}
        self._loops: Dict[str, List[NaturalLoop]] = {}
        self._block_loops: Dict[str, Dict[str, Set[str]]] = {}
        self._join_sites_by_fn_handle: Dict[Tuple[str, str], List[ProgramPoint]] = {}
        self._detach_sites_by_fn_handle: Dict[Tuple[str, str], List[ProgramPoint]] = {}
        self._build()

    def _build(self) -> None:
        self.module.rebuild_call_graph()
        for fn in self.module.defined_functions():
            fn.rebuild_cfg_edges()
            self._cfgs[fn.name] = fn.to_cfg_graph()
            if fn.entry_block in fn.blocks:
                self._doms[fn.name] = fn.dominator_tree()
            loops = LoopInfoPass.analyze_function(fn)
            self._loops[fn.name] = loops
            blk_map: Dict[str, Set[str]] = {}
            for lp in loops:
                for b in lp.body:
                    blk_map.setdefault(b, set()).add(lp.header)
            self._block_loops[fn.name] = blk_map

        # Index all THREAD_JOIN and THREAD_DETACH points by (function, handle_id)
        for fn in self.module.defined_functions():
            for blk_lbl in fn.block_order:
                blk = fn.blocks[blk_lbl]
                for idx, ins in enumerate(blk.instructions):
                    if ins.opcode == IROpcode.THREAD_JOIN and ins.operands:
                        hid = self.resolver.resolve_thread_handle(fn.name, ins.operands[0])
                        if hid:
                            self._join_sites_by_fn_handle.setdefault((fn.name, hid), []).append(
                                ProgramPoint(fn.name, blk_lbl, idx, ins.instr_id)
                            )
                    elif ins.opcode == IROpcode.THREAD_DETACH and ins.operands:
                        hid = self.resolver.resolve_thread_handle(fn.name, ins.operands[0])
                        if hid:
                            self._detach_sites_by_fn_handle.setdefault((fn.name, hid), []).append(
                                ProgramPoint(fn.name, blk_lbl, idx, ins.instr_id)
                            )

        main_fn = self.module.get_function("main")
        if main_fn is not None and not main_fn.is_declaration:
            main_ctx = ThreadContext(thread_id="main", entry_function="main")
            self._register_ctx(main_ctx, None, {})
            self._discover_spawns_from_context(main_ctx)
        else:
            # No `main`: treat all thread entries or root functions as concurrent threads
            roots = self._fallback_root_functions()
            for idx, rfn in enumerate(roots):
                tid = f"thr:{rfn.name}" if idx == 0 else f"thr:{rfn.name}#{idx}"
                ctx = ThreadContext(
                    thread_id=tid,
                    entry_function=rfn.name,
                    is_multi_instance=False,
                )
                self._register_ctx(ctx, None, {})
                self._discover_spawns_from_context(ctx)

        self._compute_thread_private_allocs()

    def _fallback_root_functions(self) -> List[IRFunction]:
        defined = self.module.defined_functions()
        thread_entries = [fn for fn in defined if fn.is_thread_entry]
        if thread_entries:
            return thread_entries
        called: Set[str] = set()
        for fn in defined:
            for _, ins in fn.all_instructions():
                if ins.opcode == IROpcode.CALL and ins.callee_name:
                    called.add(ins.callee_name)
        roots = [fn for fn in defined if fn.name not in called]
        return roots if roots else defined

    def _register_ctx(
        self,
        ctx: ThreadContext,
        spawn_info: Optional[_SpawnEdgeInfo],
        arg_bindings: Dict[int, Tuple[SymbolicTarget, ...]],
    ) -> None:
        self.thread_contexts.append(ctx)
        self._ctx_by_id[ctx.thread_id] = ctx
        self._parent_map[ctx.thread_id] = ctx.parent_thread_id
        self.thread_arg_bindings[ctx.thread_id] = arg_bindings
        if spawn_info is not None:
            self._spawn_info[ctx.thread_id] = spawn_info

    def _discover_spawns_from_context(self, parent_ctx: ThreadContext) -> None:
        """Walk parent_ctx entry function + callees to discover all child threads."""
        entry_fn = self.module.get_function(parent_ctx.entry_function)
        if entry_fn is None or entry_fn.is_declaration:
            return
        parent_bindings = self.thread_arg_bindings.get(parent_ctx.thread_id, {})
        queue: deque[
            Tuple[
                IRFunction,
                Tuple[str, ...],
                Dict[int, Tuple[SymbolicTarget, ...]],
                Optional[ProgramPoint],
                bool,
            ]
        ] = deque([(entry_fn, (entry_fn.name,), parent_bindings, None, False)])
        visited_stacks: Set[Tuple[str, ...]] = set()
        spawn_seq = 0

        while queue:
            cur_fn, call_stack, bindings, root_call_pt, ancestor_in_loop = queue.popleft()
            if call_stack in visited_stacks or len(call_stack) > 8:
                continue
            visited_stacks.add(call_stack)

            for blk_lbl in cur_fn.block_order:
                blk = cur_fn.blocks[blk_lbl]
                blk_in_loop = ancestor_in_loop or bool(
                    self._block_loops.get(cur_fn.name, {}).get(blk_lbl)
                )
                for idx, ins in enumerate(blk.instructions):
                    pt = ProgramPoint(cur_fn.name, blk_lbl, idx, ins.instr_id)
                    eff_pt = root_call_pt or pt

                    if ins.opcode == IROpcode.CALL and ins.callee_name:
                        callee = self.module.get_function(ins.callee_name)
                        if callee is not None and not callee.is_declaration and callee.name not in call_stack:
                            next_bindings = self._bind_call_args(
                                cur_fn.name, ins, callee.name, bindings
                            )
                            queue.append(
                                (
                                    callee,
                                    call_stack + (callee.name,),
                                    next_bindings,
                                    eff_pt,
                                    blk_in_loop,
                                )
                            )
                    elif ins.opcode == IROpcode.THREAD_SPAWN:
                        target_names = self._spawn_target_functions(cur_fn.name, ins)
                        hid = (
                            self.resolver.resolve_thread_handle(cur_fn.name, ins.operands[0])
                            if ins.operands
                            else None
                        )
                        bound_hid = self._bind_handle_id(cur_fn.name, ins.operands[0], bindings) if ins.operands else hid
                        effective_hid = bound_hid or hid

                        # Collect child arg bindings (arg 3 of pthread_create)
                        child_bindings: Dict[int, Tuple[SymbolicTarget, ...]] = {}
                        if len(ins.operands) >= 4:
                            raw_args = self.resolver.resolve(cur_fn.name, ins.operands[3], None)
                            bound_args: List[SymbolicTarget] = []
                            for ra in raw_args:
                                bound_args.extend(ra.substitute_params(cur_fn.name, bindings))
                            child_bindings[0] = tuple(bound_args) if bound_args else raw_args

                        # Look up join sites in same function or root function matching handle
                        join_pts, join_loop_blks, is_detached = self._find_joins_for_spawn(
                            parent_ctx.entry_function,
                            cur_fn.name,
                            pt,
                            eff_pt,
                            effective_hid,
                        )
                        is_multi = self._is_multi_instance_spawn(
                            cur_fn,
                            pt,
                            blk_in_loop,
                            join_pts,
                            parent_ctx.entry_function,
                            eff_pt,
                        )

                        for tname in target_names:
                            spawn_seq += 1
                            tid = f"thr:{parent_ctx.thread_id}#{ins.instr_id}:{tname}"
                            if tid in self._ctx_by_id:
                                tid = f"{tid}#{spawn_seq}"
                            arg_keys = tuple(
                                sorted(t.format_canonical(True) for t in child_bindings.get(0, ()))
                            )
                            child_ctx = ThreadContext(
                                thread_id=tid,
                                entry_function=tname,
                                spawn_site_fn=cur_fn.name,
                                spawn_block=blk_lbl,
                                spawn_instr_id=ins.instr_id,
                                spawn_span=ins.span,
                                parent_thread_id=parent_ctx.thread_id,
                                spawn_call_stack=call_stack,
                                root_spawn_point=eff_pt,
                                thread_handle_id=effective_hid,
                                is_detached=is_detached,
                                is_multi_instance=is_multi,
                                arg_target_keys=arg_keys,
                            )
                            sinfo = _SpawnEdgeInfo(
                                child_ctx=child_ctx,
                                spawn_point_in_root=eff_pt,
                                handle_id=effective_hid,
                                spawn_in_loop=blk_in_loop,
                                join_points_in_root=join_pts,
                                join_in_loop_blocks=join_loop_blks,
                                arg_bindings=child_bindings,
                            )
                            self._register_ctx(child_ctx, sinfo, child_bindings)
                            self._discover_spawns_from_context(child_ctx)

    def _bind_call_args(
        self,
        caller_fn: str,
        ins: IRInstruction,
        callee_fn: str,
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

    def _bind_handle_id(
        self,
        fn_name: str,
        handle_val: IRValue,
        bindings: Dict[int, Tuple[SymbolicTarget, ...]],
    ) -> Optional[str]:
        targets = self.resolver.resolve(fn_name, handle_val)
        if not targets:
            return None
        bound: List[SymbolicTarget] = []
        for t in targets:
            bound.extend(t.substitute_params(fn_name, bindings))
        ids = sorted({t.format_canonical(True) for t in (bound or targets)})
        return "|".join(ids)

    def _spawn_target_functions(self, fn_name: str, ins: IRInstruction) -> List[str]:
        out: List[str] = []
        if ins.callee_name:
            out.append(ins.callee_name)
        if len(ins.operands) >= 3:
            op = ins.operands[2]
            if isinstance(op, IRFunctionRef) and op.name not in out:
                out.append(op.name)
            else:
                for loc in self.resolver.points_to.points_to_val(fn_name, op):
                    if loc.function_name and loc.function_name not in out:
                        if self.module.get_function(loc.function_name) is not None:
                            out.append(loc.function_name)
        return out

    def _find_joins_for_spawn(
        self,
        root_fn: str,
        spawn_fn: str,
        spawn_pt: ProgramPoint,
        root_spawn_pt: ProgramPoint,
        handle_id: Optional[str],
    ) -> Tuple[List[ProgramPoint], Set[str], bool]:
        if not handle_id:
            return ([], set(), False)
        is_detached = bool(
            self._detach_sites_by_fn_handle.get((spawn_fn, handle_id))
            or self._detach_sites_by_fn_handle.get((root_fn, handle_id))
        )
        if is_detached:
            return ([], set(), True)

        # Normalize wildcard array handle matching: `stack#main.th[0]` matches `stack#main.th[*]`
        join_pts: List[ProgramPoint] = []
        join_loop_blks: Set[str] = set()

        def match_handle(cand: str) -> bool:
            if cand == handle_id:
                return True
            if "[*]" in cand or "[*]" in handle_id:
                base_c = cand.split("[", 1)[0]
                base_h = handle_id.split("[", 1)[0]
                return base_c == base_h
            return False

        for (jfn, jhid), pts in self._join_sites_by_fn_handle.items():
            if not match_handle(jhid):
                continue
            if jfn == root_fn:
                for jp in pts:
                    if self._can_reach_point(root_fn, root_spawn_pt, jp):
                        join_pts.append(jp)
                        if self._block_loops.get(root_fn, {}).get(jp.block_label):
                            join_loop_blks.add(jp.block_label)
            elif jfn == spawn_fn and spawn_fn != root_fn:
                # Spawn and join inside the same helper function: lifetime bounded at root_spawn_pt
                for jp in pts:
                    if self._can_reach_point(spawn_fn, spawn_pt, jp):
                        # Bounded within the helper call! Point right after call in root_fn
                        join_pts.append(
                            ProgramPoint(
                                root_fn,
                                root_spawn_pt.block_label,
                                root_spawn_pt.instr_index,
                                root_spawn_pt.instr_id,
                            )
                        )
        return (join_pts, join_loop_blks, False)

    def _is_multi_instance_spawn(
        self,
        cur_fn: IRFunction,
        spawn_pt: ProgramPoint,
        blk_in_loop: bool,
        join_pts: List[ProgramPoint],
        root_fn: str,
        root_spawn_pt: ProgramPoint,
    ) -> bool:
        if not blk_in_loop:
            return False
        # If there is a join in the SAME loop iteration after the spawn and before loop backedge,
        # iterations execute sequentially one at a time (not concurrently).
        cur_loops = self._block_loops.get(cur_fn.name, {}).get(spawn_pt.block_label, set())
        if cur_fn.name == root_fn and cur_loops:
            for jp in join_pts:
                j_loops = self._block_loops.get(root_fn, {}).get(jp.block_label, set())
                if cur_loops & j_loops and self._point_precedes_in_iteration(root_fn, spawn_pt, jp):
                    return False
        # Also if helper both spawns and joins within the same helper call inside a loop
        if cur_fn.name != root_fn:
            for jp in join_pts:
                if jp == root_spawn_pt:
                    return False
        return True

    def _compute_thread_private_allocs(self) -> None:
        """Identify stack/heap allocations created inside a thread that never escape."""
        escaped_keys = {
            f"stack#{loc.loc_id.removeprefix('stack:')}"
            if loc.loc_id.startswith("stack:")
            else f"alloc#{loc.loc_id.removeprefix('heap:')}"
            for loc in self.resolver.points_to.escaped_locations
        }
        for ctx in self.thread_contexts:
            fn = self.module.get_function(ctx.entry_function)
            if fn is None:
                continue
            priv: Set[str] = set()
            for _, ins in fn.all_instructions():
                if ins.opcode == IROpcode.ALLOCA and ins.result is not None:
                    k = f"stack#{fn.name}.{ins.result.name}"
                    if k not in escaped_keys:
                        priv.add(k)
                elif ins.opcode in (IROpcode.MALLOC, IROpcode.CALLOC) and ins.result is not None:
                    k = f"alloc#{fn.name}#{ins.instr_id}"
                    if k not in escaped_keys:
                        priv.add(k)
            self.thread_private_allocs[ctx.thread_id] = frozenset(priv)

    def _has_non_trivial_path(self, fn_name: str, src_blk: str, dst_blk: str) -> bool:
        cfg = self._cfgs.get(fn_name)
        if cfg is None or not cfg.has_node(src_blk):
            return False
        for succ in cfg.successors(src_blk):
            if dst_blk in cfg.reachable_from(succ):
                return True
        return False

    def _can_reach_point(self, fn_name: str, src_pt: ProgramPoint, dst_pt: ProgramPoint) -> bool:
        if src_pt.function_name != fn_name or dst_pt.function_name != fn_name:
            return False
        if src_pt.block_label == dst_pt.block_label:
            if src_pt.instr_index < dst_pt.instr_index:
                return True
            return bool(self._block_loops.get(fn_name, {}).get(src_pt.block_label))
        return self._has_non_trivial_path(fn_name, src_pt.block_label, dst_pt.block_label)

    def _point_precedes_in_iteration(
        self,
        fn_name: str,
        a: ProgramPoint,
        b: ProgramPoint,
    ) -> bool:
        if a.block_label == b.block_label:
            return a.instr_index < b.instr_index
        dom = self._doms.get(fn_name)
        if dom is not None and dom.dominates(a.block_label, b.block_label):
            return True
        return False

    def strictly_precedes_in_fn(self, fn_name: str, a: ProgramPoint, b: ProgramPoint) -> bool:
        """Return True iff every execution of ``a`` occurs strictly before ``b`` (and never after)."""
        if a.function_name != fn_name or b.function_name != fn_name:
            return False
        a_loops = self._block_loops.get(fn_name, {}).get(a.block_label, set())
        b_loops = self._block_loops.get(fn_name, {}).get(b.block_label, set())
        if a.block_label == b.block_label:
            if a.instr_index >= b.instr_index:
                return False
            # If they share a loop, a subsequent iteration of `a` can execute after `b`
            return not bool(a_loops & b_loops)

        dom = self._doms.get(fn_name)
        if dom is None or not dom.dominates(a.block_label, b.block_label):
            return False
        # Must NOT have any backward path from b back to a
        return not self._has_non_trivial_path(fn_name, b.block_label, a.block_label)

    def strictly_before_spawn(self, parent_fn: str, pt: ProgramPoint, spawn_pt: ProgramPoint) -> bool:
        """Return True iff ``pt`` in ``parent_fn`` strictly executes before ``spawn_pt``."""
        return self.strictly_precedes_in_fn(parent_fn, pt, spawn_pt)

    def strictly_after_join(self, parent_fn: str, pt: ProgramPoint, sinfo: _SpawnEdgeInfo) -> bool:
        """Return True iff ``pt`` in ``parent_fn`` cannot execute until child has been joined."""
        if not sinfo.join_points_in_root:
            return False
        spawn_pt = sinfo.spawn_point_in_root
        # Case A: Same-instruction-bounded helper (spawn+join inside single helper call)
        for jp in sinfo.join_points_in_root:
            if jp == spawn_pt and self.strictly_precedes_in_fn(parent_fn, jp, pt):
                return True

        # Case B: Single join point separating spawn from pt (every path spawn -> pt crosses join)
        cfg = self._cfgs.get(parent_fn)
        if cfg is None:
            return False

        # First ensure pt itself is not strictly before all joins and not inside a join loop
        pt_loops = self._block_loops.get(parent_fn, {}).get(pt.block_label, set())
        for jp in sinfo.join_points_in_root:
            if jp.block_label == pt.block_label:
                if pt.instr_index > jp.instr_index and not (pt_loops & self._block_loops.get(parent_fn, {}).get(jp.block_label, set())):
                    if not self._has_non_trivial_path(parent_fn, pt.block_label, spawn_pt.block_label):
                        return True
            else:
                if self.strictly_precedes_in_fn(parent_fn, jp, pt):
                    return True

        # Case C: Join sits inside a dedicated post-spawn join loop (`for (i=0; i<N; i++) pthread_join(t[i], ...)`)
        # Check if every path from spawn_pt to pt passes through one of join_loop_blks or its loop header,
        # and pt cannot loop back to spawn_pt.
        if sinfo.join_in_loop_blocks and not self._has_non_trivial_path(parent_fn, pt.block_label, spawn_pt.block_label):
            join_headers: Set[str] = set()
            for jblk in sinfo.join_in_loop_blocks:
                join_headers.update(self._block_loops.get(parent_fn, {}).get(jblk, set()))
            cut_blocks = set(sinfo.join_in_loop_blocks) | join_headers
            if pt.block_label not in cut_blocks and not self._reachable_without(
                cfg, spawn_pt.block_label, pt.block_label, cut_blocks
            ):
                return True

        # Case D: Multiple join branches that collectively cut all paths from spawn_pt to pt
        join_blks = {jp.block_label for jp in sinfo.join_points_in_root if jp.block_label != pt.block_label}
        if join_blks and not self._has_non_trivial_path(parent_fn, pt.block_label, spawn_pt.block_label):
            if not self._reachable_without(cfg, spawn_pt.block_label, pt.block_label, join_blks):
                return True

        return False

    @staticmethod
    def _reachable_without(
        cfg: DirectedGraph[str, str],
        start: str,
        target: str,
        blocked: Set[str],
    ) -> bool:
        if start in blocked:
            return False
        if start == target:
            return True
        visited: Set[str] = {start}
        q: deque[str] = deque([start])
        while q:
            u = q.popleft()
            for v in cfg.successors(u):
                if v in blocked or v in visited:
                    continue
                if v == target:
                    return True
                visited.add(v)
                q.append(v)
        return False

    def happens_before_threads(self, t1: ThreadContext, t2: ThreadContext) -> bool:
        """Return True iff thread ``t1`` strictly completes before ``t2`` begins."""
        if t1.thread_id == t2.thread_id:
            return False
        s1 = self._spawn_info.get(t1.thread_id)
        s2 = self._spawn_info.get(t2.thread_id)
        if s1 is None or s2 is None:
            return False
        # Both spawned in the same parent thread (or share an ancestor)
        if t1.parent_thread_id == t2.parent_thread_id and t1.parent_thread_id is not None:
            parent_ctx = self._ctx_by_id.get(t1.parent_thread_id)
            if parent_ctx is None:
                return False
            pfn = parent_ctx.entry_function
            return self.strictly_after_join(pfn, s2.spawn_point_in_root, s1)
        # Walk t2 up to t1's parent if nested spawn
        anc_pt = self._project_to_ancestor(t2, t1.parent_thread_id)
        if anc_pt is not None and t1.parent_thread_id is not None:
            parent_ctx = self._ctx_by_id.get(t1.parent_thread_id)
            if parent_ctx is not None:
                return self.strictly_after_join(parent_ctx.entry_function, anc_pt, s1)
        return False

    def _project_to_ancestor(
        self,
        ctx: ThreadContext,
        target_ancestor_id: Optional[str],
    ) -> Optional[ProgramPoint]:
        if target_ancestor_id is None:
            return None
        cur: Optional[ThreadContext] = ctx
        while cur is not None and cur.parent_thread_id is not None:
            if cur.parent_thread_id == target_ancestor_id:
                sinfo = self._spawn_info.get(cur.thread_id)
                return sinfo.spawn_point_in_root if sinfo else None
            cur = self._ctx_by_id.get(cur.parent_thread_id)
        return None

    def may_events_be_concurrent(
        self,
        ctx1: ThreadContext,
        pt1: Optional[ProgramPoint],
        ctx2: ThreadContext,
        pt2: Optional[ProgramPoint],
    ) -> bool:
        """Return True iff static events ``(ctx1, pt1)`` and ``(ctx2, pt2)`` may execute concurrently."""
        if ctx1.thread_id == ctx2.thread_id:
            return ctx1.is_multi_instance

        if self.happens_before_threads(ctx1, ctx2) or self.happens_before_threads(ctx2, ctx1):
            return False

        # Check parent-child happens-before when one thread spawned the other (directly or transitively)
        if self._is_strict_ancestor(ctx1.thread_id, ctx2.thread_id) and pt1 is not None:
            spawn_pt_in_ctx1 = self._project_to_ancestor(ctx2, ctx1.thread_id)
            if spawn_pt_in_ctx1 is not None and pt1.function_name == ctx1.entry_function:
                if self.strictly_before_spawn(ctx1.entry_function, pt1, spawn_pt_in_ctx1):
                    return False
                # Direct child join check
                if ctx2.parent_thread_id == ctx1.thread_id:
                    s2 = self._spawn_info.get(ctx2.thread_id)
                    if s2 is not None and self.strictly_after_join(ctx1.entry_function, pt1, s2):
                        return False

        if self._is_strict_ancestor(ctx2.thread_id, ctx1.thread_id) and pt2 is not None:
            spawn_pt_in_ctx2 = self._project_to_ancestor(ctx1, ctx2.thread_id)
            if spawn_pt_in_ctx2 is not None and pt2.function_name == ctx2.entry_function:
                if self.strictly_before_spawn(ctx2.entry_function, pt2, spawn_pt_in_ctx2):
                    return False
                if ctx1.parent_thread_id == ctx2.thread_id:
                    s1 = self._spawn_info.get(ctx1.thread_id)
                    if s1 is not None and self.strictly_after_join(ctx2.entry_function, pt2, s1):
                        return False

        return True

    def _is_strict_ancestor(self, anc_id: str, desc_id: str) -> bool:
        cur = self._parent_map.get(desc_id)
        seen: Set[str] = set()
        while cur is not None and cur not in seen:
            if cur == anc_id:
                return True
            seen.add(cur)
            cur = self._parent_map.get(cur)
        return False


class LockGraph:
    """Directed lock-acquisition graph backed by ``memcon_verify.core.graph.DirectedGraph``."""

    def __init__(self) -> None:
        self.graph: DirectedGraph[LockId, LockEdgeContext] = DirectedGraph()

    def add_lock(self, lock: LockId) -> None:
        self.graph.add_node(lock)

    def add_edge(self, src: LockId, dst: LockId, ctx: LockEdgeContext) -> None:
        self.graph.add_edge(src, dst, ctx)

    def nodes(self) -> List[LockId]:
        return self.graph.nodes()

    def all_edges(self) -> List[Tuple[LockId, LockId, LockEdgeContext]]:
        return self.graph.edges()

    def edge_contexts(self, src: LockId, dst: LockId) -> List[LockEdgeContext]:
        return self.graph.edge_labels(src, dst)

    def sccs(self) -> List[List[LockId]]:
        return self.graph.tarjan_scc()

    def raw_cycles(
        self,
        max_cycle_length: int = 8,
        max_cycles: int = 256,
    ) -> List[List[LockId]]:
        return self.graph.elementary_cycles(
            max_cycle_length=max_cycle_length,
            max_cycles=max_cycles,
        )

    def blocking_subgraph(self) -> DirectedGraph[LockId, LockEdgeContext]:
        """Return subgraph containing only blocking lock-acquisition edges."""
        sub: DirectedGraph[LockId, LockEdgeContext] = DirectedGraph()
        for n in self.graph.nodes():
            sub.add_node(n)
        for u, v, ctx in self.graph.edges():
            if not ctx.is_trylock:
                sub.add_edge(u, v, ctx)
        return sub

    def to_dot(self) -> str:
        lines = ["digraph LockGraph {"]
        for u, v, ctx in self.all_edges():
            style = ' style=dashed' if ctx.is_trylock else ""
            lbl = f"{ctx.thread_ctx.thread_id}:{ctx.acquire_point.function_name if ctx.acquire_point else ''}"
            lines.append(f'  "{u.canonical_id}" -> "{v.canonical_id}" [label="{lbl}"{style}];')
        lines.append("}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "nodes": [n.canonical_id for n in self.nodes()],
            "edges": [
                {
                    "src": u.canonical_id,
                    "dst": v.canonical_id,
                    "thread": ctx.thread_ctx.thread_id,
                    "mode": ctx.mode.value,
                    "held_mode": ctx.held_mode.value,
                    "is_trylock": ctx.is_trylock,
                    "gate_locks": sorted(g.canonical_id for g in ctx.gate_locks),
                    "location": ctx.source_span.format_short() if ctx.source_span else None,
                }
                for u, v, ctx in self.all_edges()
            ],
        }


@dataclass(frozen=True)
class DeadlockCycle:
    """Represents a discovered or filtered lock-graph deadlock cycle."""

    locks: Tuple[LockId, ...]
    edges: Tuple[LockEdgeContext, ...]
    threads: Tuple[ThreadContext, ...]
    is_multi_instance: bool = False
    filtered_by_gate: bool = False
    filtered_by_hb: bool = False
    gate_lock_reason: str = ""
    hb_reason: str = ""

    @property
    def cycle_length(self) -> int:
        return len(self.locks)

    def canonical_rotation(self) -> Tuple[str, ...]:
        ids = [l.canonical_id for l in self.locks]
        if not ids:
            return ()
        min_idx = min(range(len(ids)), key=lambda i: ids[i])
        return tuple(ids[min_idx:] + ids[:min_idx])


@dataclass
class LockGraphBuildResult:
    """Concrete instantiated lock graph and all concrete single-thread/interprocedural defects."""

    lock_graph: LockGraph
    happens_before: HappensBeforeAnalyzer
    registry: LockEquivalenceRegistry
    self_deadlocks: List[Tuple[ThreadContext, LockId, SelfDeadlockSite]] = field(default_factory=list)
    rwlock_upgrades: List[Tuple[ThreadContext, LockId, RwlockUpgradeSite]] = field(default_factory=list)
    unlock_without_locks: List[Tuple[ThreadContext, LockId, UnlockWithoutLockSite]] = field(default_factory=list)
    lock_leaks: List[Tuple[ThreadContext, LockId, LockLeakSite]] = field(default_factory=list)
    destroy_while_held: List[Tuple[ThreadContext, LockId, DestroyWhileHeldSite]] = field(default_factory=list)
    blocking_with_lock: List[Tuple[ThreadContext, LockId, BlockingWithLockHeldSite]] = field(default_factory=list)


class LockGraphBuilder:
    """Materializes concrete ``LockGraph`` edges and bound defects across all threads."""

    def __init__(
        self,
        module: IRModule,
        points_to: PointsToResult,
        summaries: Dict[str, FunctionLockSummary],
        resolver: PointerTargetResolver,
        happens_before: Optional[HappensBeforeAnalyzer] = None,
    ) -> None:
        self.module = module
        self.points_to = points_to
        self.summaries = summaries
        self.resolver = resolver
        self.hb = happens_before or HappensBeforeAnalyzer(module, resolver)
        self.registry = LockEquivalenceRegistry(points_to)

    def build(self) -> LockGraphBuildResult:
        lg = LockGraph()
        res = LockGraphBuildResult(
            lock_graph=lg,
            happens_before=self.hb,
            registry=self.registry,
        )

        covered_fns: Set[str] = set()
        entry_fn_processed: Set[str] = set()
        seen_edges: Set[Tuple[Any, ...]] = set()

        for ctx in self.hb.thread_contexts:
            entry_sum = self.summaries.get(ctx.entry_function)
            if entry_sum is None:
                continue
            covered_fns.add(ctx.entry_function)
            entry_fn_processed.add(ctx.entry_function)
            self._collect_reachable_fns(ctx.entry_function, covered_fns)
            bindings = self.hb.thread_arg_bindings.get(ctx.thread_id, {})
            priv_allocs = self.hb.thread_private_allocs.get(ctx.thread_id, frozenset())

            for sym_edge in entry_sum.internal_lock_edges:
                self._instantiate_edge(
                    ctx,
                    ctx.entry_function,
                    sym_edge,
                    bindings,
                    priv_allocs,
                    lg,
                    seen_edges,
                )

            self._instantiate_summary_defects(ctx, entry_sum, bindings, priv_allocs, res)

        # Collect intra-function defects (early-return leaks, self-deadlocks, etc.) from helper functions
        # that weren't already processed as a ThreadContext entry function.
        for fn in self.module.defined_functions():
            if fn.name in entry_fn_processed:
                continue
            fn_sum = self.summaries.get(fn.name)
            if fn_sum is None:
                continue
            synth_ctx = self._preferred_context_for_function(fn.name)
            bindings = (
                self.hb.thread_arg_bindings.get(synth_ctx.thread_id, {})
                if synth_ctx.entry_function == fn.name
                else {}
            )
            priv_allocs = self.hb.thread_private_allocs.get(synth_ctx.thread_id, frozenset())
            self._instantiate_summary_defects(synth_ctx, fn_sum, bindings, priv_allocs, res)

            # If function is completely unreachable from main/threads (standalone module test),
            # also materialize its internal lock edges under its synthetic context
            if fn.name not in covered_fns:
                for sym_edge in fn_sum.internal_lock_edges:
                    self._instantiate_edge(
                        synth_ctx,
                        fn.name,
                        sym_edge,
                        {},
                        frozenset(),
                        lg,
                        seen_edges,
                    )

        return res

    def _preferred_context_for_function(self, fn_name: str) -> ThreadContext:
        for ctx in self.hb.thread_contexts:
            if ctx.entry_function == fn_name:
                return ctx
        return ThreadContext(thread_id=fn_name, entry_function=fn_name)

    def _collect_reachable_fns(self, fn_name: str, out: Set[str]) -> None:
        stack = [fn_name]
        while stack:
            cur = stack.pop()
            for succ in self.module.call_graph.successors(cur):
                if succ not in out:
                    out.add(succ)
                    stack.append(succ)

    def _bind_targets(
        self,
        entry_fn: str,
        target: SymbolicTarget,
        bindings: Dict[int, Tuple[SymbolicTarget, ...]],
    ) -> Tuple[SymbolicTarget, ...]:
        if not bindings:
            return (target,)
        return target.substitute_params(entry_fn, bindings)

    def _instantiate_edge(
        self,
        ctx: ThreadContext,
        entry_fn: str,
        sym_edge: SymbolicLockEdge,
        bindings: Dict[int, Tuple[SymbolicTarget, ...]],
        priv_allocs: FrozenSet[str],
        lg: LockGraph,
        seen_edges: Set[Tuple[Any, ...]],
    ) -> None:
        srcs = self._bind_targets(entry_fn, sym_edge.src, bindings)
        dsts = self._bind_targets(entry_fn, sym_edge.dst, bindings)
        bound_gates: List[LockId] = []
        for g in sym_edge.gate_locks:
            for bg in self._bind_targets(entry_fn, g, bindings):
                bound_gates.append(
                    self.registry.to_lock_id(bg, thread_private_allocs=priv_allocs)
                )

        for s in srcs:
            for d in dsts:
                s_id = self.registry.to_lock_id(s, thread_private_allocs=priv_allocs)
                d_id = self.registry.to_lock_id(d, thread_private_allocs=priv_allocs)
                gates = frozenset(g for g in bound_gates if g != s_id and g != d_id)
                edge_ctx = LockEdgeContext(
                    thread_ctx=ctx,
                    source_span=sym_edge.source_span,
                    call_stack=sym_edge.call_stack,
                    gate_locks=gates,
                    mode=sym_edge.acquire_mode,
                    held_mode=sym_edge.held_mode,
                    is_trylock=sym_edge.is_trylock,
                    guard_hint=sym_edge.guard_hint,
                    held_span=sym_edge.held_span,
                    held_point=sym_edge.held_point,
                    acquire_point=sym_edge.acquire_point,
                    root_point=sym_edge.root_point,
                )
                dedup = (
                    s_id.canonical_id,
                    d_id.canonical_id,
                    ctx.thread_id,
                    sym_edge.source_span.start.line if sym_edge.source_span else 0,
                    sym_edge.held_span.start.line if sym_edge.held_span else 0,
                    sym_edge.acquire_mode.value,
                    sym_edge.held_mode.value,
                    sym_edge.is_trylock,
                    tuple(sorted(g.canonical_id for g in gates)),
                )
                if dedup not in seen_edges:
                    seen_edges.add(dedup)
                    lg.add_edge(s_id, d_id, edge_ctx)

    def _instantiate_summary_defects(
        self,
        ctx: ThreadContext,
        fn_sum: FunctionLockSummary,
        bindings: Dict[int, Tuple[SymbolicTarget, ...]],
        priv_allocs: FrozenSet[str],
        res: LockGraphBuildResult,
    ) -> None:
        entry = ctx.entry_function
        for sd in fn_sum.self_deadlock_sites:
            for bt in self._bind_targets(entry, sd.target, bindings):
                lid = self.registry.to_lock_id(bt, thread_private_allocs=priv_allocs)
                res.self_deadlocks.append((ctx, lid, sd))
        for rw in fn_sum.rwlock_upgrade_sites:
            for bt in self._bind_targets(entry, rw.target, bindings):
                lid = self.registry.to_lock_id(bt, LockKind.RWLOCK, thread_private_allocs=priv_allocs)
                res.rwlock_upgrades.append((ctx, lid, rw))
        for uw in fn_sum.unlock_without_lock_sites:
            for bt in self._bind_targets(entry, uw.target, bindings):
                lid = self.registry.to_lock_id(bt, thread_private_allocs=priv_allocs)
                res.unlock_without_locks.append((ctx, lid, uw))
        for lk in fn_sum.lock_leaks_on_return:
            for bt in self._bind_targets(entry, lk.target, bindings):
                lid = self.registry.to_lock_id(bt, thread_private_allocs=priv_allocs)
                res.lock_leaks.append((ctx, lid, lk))
        for dw in fn_sum.destroy_while_held_sites:
            for bt in self._bind_targets(entry, dw.held_lock, bindings):
                lid = self.registry.to_lock_id(bt, thread_private_allocs=priv_allocs)
                res.destroy_while_held.append((ctx, lid, dw))
        for bw in fn_sum.blocking_with_lock_held_sites:
            for bt in self._bind_targets(entry, bw.held_lock, bindings):
                lid = self.registry.to_lock_id(bt, thread_private_allocs=priv_allocs)
                res.blocking_with_lock.append((ctx, lid, bw))


class DeadlockAnalyzer:
    """Detects lock-graph cycles (with gate-lock & happens-before filtering) and lock misuse."""

    def __init__(self, config: Optional[LockGraphConfig] = None) -> None:
        self.config = config or LockGraphConfig()

    def analyze(
        self,
        build_res: LockGraphBuildResult,
    ) -> Tuple[List[DeadlockCycle], List[DeadlockCycle], List[Diagnostic]]:
        confirmed_cycles, filtered_cycles = self._find_deadlock_cycles(build_res)
        diagnostics: List[Diagnostic] = []

        for cyc in confirmed_cycles:
            diagnostics.append(self._cycle_to_diagnostic(cyc))

        diagnostics.extend(self._emit_self_deadlock_diags(build_res))
        diagnostics.extend(self._emit_rwlock_upgrade_diags(build_res))
        diagnostics.extend(self._emit_unlock_without_lock_diags(build_res))
        diagnostics.extend(self._emit_lock_leak_diags(build_res))
        diagnostics.extend(self._emit_destroy_while_held_diags(build_res))
        diagnostics.extend(self._emit_blocking_with_lock_diags(build_res))

        return confirmed_cycles, filtered_cycles, diagnostics

    def _find_deadlock_cycles(
        self,
        build_res: LockGraphBuildResult,
    ) -> Tuple[List[DeadlockCycle], List[DeadlockCycle]]:
        blocking_graph = build_res.lock_graph.blocking_subgraph()
        raw_cycles = blocking_graph.elementary_cycles(
            max_cycle_length=self.config.check_max_cycle_length,
            max_cycles=256,
        )
        hb = build_res.happens_before

        confirmed: List[DeadlockCycle] = []
        filtered: List[DeadlockCycle] = []
        seen_canon: Set[Tuple[str, ...]] = set()

        for node_cycle in raw_cycles:
            k = len(node_cycle)
            if k == 1:
                # 1-node cycle is only a cross-thread deadlock on non-singleton lock arrays
                # (e.g. dining philosophers `forks[i] -> forks[(i+1)%N]`)
                lock_n = node_cycle[0]
                if lock_n.is_singleton or lock_n.is_thread_private:
                    continue
                ctxs = blocking_graph.edge_labels(lock_n, lock_n)
                concurrent_ctxs = [
                    c
                    for c in ctxs
                    if not c.is_trylock
                    and (
                        c.thread_ctx.is_multi_instance
                        or any(
                            c2.thread_ctx != c.thread_ctx
                            and hb.may_events_be_concurrent(
                                c.thread_ctx,
                                c.acquire_point,
                                c2.thread_ctx,
                                c2.acquire_point,
                            )
                            for c2 in ctxs
                        )
                    )
                ]
                if concurrent_ctxs:
                    c0 = concurrent_ctxs[0]
                    cyc = DeadlockCycle(
                        locks=(lock_n,),
                        edges=(c0,),
                        threads=(c0.thread_ctx,),
                        is_multi_instance=c0.thread_ctx.is_multi_instance,
                    )
                    canon = cyc.canonical_rotation()
                    if canon not in seen_canon:
                        seen_canon.add(canon)
                        confirmed.append(cyc)
                continue

            # Reject cycles involving thread-private locks unless held across distinct threads
            if any(l.is_thread_private for l in node_cycle):
                continue

            edge_lists: List[List[LockEdgeContext]] = []
            empty_edge = False
            for i in range(k):
                u = node_cycle[i]
                v = node_cycle[(i + 1) % k]
                lbls = [e for e in blocking_graph.edge_labels(u, v) if not e.is_trylock]
                if not lbls:
                    empty_edge = True
                    break
                edge_lists.append(self._dedup_edge_contexts(lbls))
            if empty_edge:
                continue

            witness_info = self._search_cycle_witness(node_cycle, edge_lists, hb)
            status, edges_tuple, reason = witness_info
            if status == "confirmed" and edges_tuple is not None:
                threads = tuple(e.thread_ctx for e in edges_tuple)
                is_multi = any(
                    threads[i] == threads[j]
                    for i in range(len(threads))
                    for j in range(i + 1, len(threads))
                )
                cyc = DeadlockCycle(
                    locks=tuple(node_cycle),
                    edges=edges_tuple,
                    threads=threads,
                    is_multi_instance=is_multi,
                )
                canon = cyc.canonical_rotation()
                if canon not in seen_canon:
                    seen_canon.add(canon)
                    confirmed.append(cyc)
            elif status in ("filtered_gate", "filtered_hb") and edges_tuple is not None:
                threads = tuple(e.thread_ctx for e in edges_tuple)
                filtered.append(
                    DeadlockCycle(
                        locks=tuple(node_cycle),
                        edges=edges_tuple,
                        threads=threads,
                        filtered_by_gate=(status == "filtered_gate"),
                        filtered_by_hb=(status == "filtered_hb"),
                        gate_lock_reason=reason if status == "filtered_gate" else "",
                        hb_reason=reason if status == "filtered_hb" else "",
                    )
                )

        return confirmed, filtered

    @staticmethod
    def _dedup_edge_contexts(ctxs: List[LockEdgeContext]) -> List[LockEdgeContext]:
        seen: Set[Tuple[Any, ...]] = set()
        out: List[LockEdgeContext] = []
        for c in ctxs:
            key = (
                c.thread_ctx.thread_id,
                c.held_mode.value,
                c.mode.value,
                tuple(sorted(g.canonical_id for g in c.gate_locks)),
                c.source_span.start.line if c.source_span else 0,
            )
            if key not in seen:
                seen.add(key)
                out.append(c)
        return out

    def _search_cycle_witness(
        self,
        nodes: List[LockId],
        edge_lists: List[List[LockEdgeContext]],
        hb: HappensBeforeAnalyzer,
    ) -> Tuple[str, Optional[Tuple[LockEdgeContext, ...]], str]:
        """Backtrack over edge labels to find a feasible concurrent un-gated witness."""
        k = len(nodes)
        chosen: List[LockEdgeContext] = []
        gated_sample: Optional[Tuple[Tuple[LockEdgeContext, ...], str]] = None
        hb_sample: Optional[Tuple[Tuple[LockEdgeContext, ...], str]] = None

        def excl_held_set(edge: LockEdgeContext, held_lock: LockId) -> Set[LockId]:
            s = {g for g in edge.gate_locks if g.is_singleton}
            if held_lock.is_singleton and edge.held_mode == LockAcquisitionMode.EXCLUSIVE:
                s.add(held_lock)
            return s

        def backtrack(idx: int) -> Optional[Tuple[LockEdgeContext, ...]]:
            nonlocal gated_sample, hb_sample
            if idx == k:
                # Check wrap-around conflict at node 0: edge[k-1].mode vs edge[0].held_mode
                if not chosen[0].held_mode.conflicts_with(chosen[k - 1].mode):
                    return None
                return tuple(chosen)

            for cand in edge_lists[idx]:
                # Mode conflict with incoming edge at node[idx]
                if idx > 0 and not cand.held_mode.conflicts_with(chosen[idx - 1].mode):
                    continue

                # Pairwise checks against previously chosen edges in this cycle
                hb_fail_reason = ""
                gate_fail_reason = ""
                cand_excl = excl_held_set(cand, nodes[idx])

                for prev_i, prev_e in enumerate(chosen):
                    # Distinct runtime threads or multi-instance worker pool
                    if prev_e.thread_ctx == cand.thread_ctx:
                        if not cand.thread_ctx.is_multi_instance:
                            hb_fail_reason = f"edges belong to same single-instance thread '{cand.thread_ctx.thread_id}'"
                            break
                    elif self.config.filter_happens_before:
                        pt_prev = prev_e.root_point or prev_e.acquire_point or prev_e.held_point
                        pt_cand = cand.root_point or cand.acquire_point or cand.held_point
                        if not hb.may_events_be_concurrent(
                            prev_e.thread_ctx, pt_prev, cand.thread_ctx, pt_cand
                        ):
                            hb_fail_reason = (
                                f"happens-before orders '{prev_e.thread_ctx.thread_id}' "
                                f"and '{cand.thread_ctx.thread_id}'"
                            )
                            break

                    if self.config.filter_gate_locks:
                        prev_excl = excl_held_set(prev_e, nodes[prev_i])
                        common = prev_excl & cand_excl
                        if common:
                            gnames = ", ".join(sorted(g.canonical_id for g in common))
                            gate_fail_reason = f"protected by common exclusive gate lock(s): {gnames}"
                            break

                if hb_fail_reason:
                    if hb_sample is None and idx == k - 1:
                        hb_sample = (tuple(chosen + [cand]), hb_fail_reason)
                    continue
                if gate_fail_reason:
                    if gated_sample is None and idx == k - 1:
                        gated_sample = (tuple(chosen + [cand]), gate_fail_reason)
                    continue

                chosen.append(cand)
                res = backtrack(idx + 1)
                if res is not None:
                    return res
                chosen.pop()
            return None

        found = backtrack(0)
        if found is not None:
            return ("confirmed", found, "")
        if gated_sample is not None:
            return ("filtered_gate", gated_sample[0], gated_sample[1])
        if hb_sample is not None:
            return ("filtered_hb", hb_sample[0], hb_sample[1])
        return ("none", None, "")

    def _cycle_to_diagnostic(self, cyc: DeadlockCycle) -> Diagnostic:
        k = cyc.cycle_length
        cycle_ids = list(cyc.canonical_rotation())
        primary_edge = cyc.edges[0]
        primary_span = primary_edge.source_span or primary_edge.held_span
        primary_fn = (
            primary_edge.acquire_point.function_name
            if primary_edge.acquire_point is not None
            else primary_edge.thread_ctx.entry_function
        )

        # Build chronological witness steps: first all threads acquire their held lock,
        # then each thread attempts to acquire the next lock in the cycle.
        witness: List[WitnessStep] = []
        secondary_spans: List[Tuple[str, SourceSpan]] = []
        schedule: List[Tuple[str, int]] = []
        step_num = 1

        for i in range(k):
            edge = cyc.edges[i]
            held_lock = cyc.locks[i]
            tid_lbl = (
                f"{edge.thread_ctx.thread_id}#inst{i + 1}"
                if cyc.is_multi_instance
                else edge.thread_ctx.thread_id
            )
            held_fn = (
                edge.held_point.function_name
                if edge.held_point is not None
                else edge.thread_ctx.entry_function
            )
            witness.append(
                WitnessStep(
                    step_index=step_num,
                    thread_id=tid_lbl,
                    function_name=held_fn,
                    description=(
                        f"Acquires {held_lock.canonical_id} ({edge.held_mode.value})"
                    ),
                    span=edge.held_span,
                    block_name=edge.held_point.block_label if edge.held_point else "",
                    lockset=(held_lock.canonical_id,),
                )
            )
            step_num += 1
            if edge.held_span is not None:
                secondary_spans.append(
                    (f"[{tid_lbl}] acquires held lock {held_lock.canonical_id}", edge.held_span)
                )
            schedule.append((tid_lbl, edge.held_point.instr_id if edge.held_point else i))

        for i in range(k):
            edge = cyc.edges[i]
            held_lock = cyc.locks[i]
            req_lock = cyc.locks[(i + 1) % k]
            tid_lbl = (
                f"{edge.thread_ctx.thread_id}#inst{i + 1}"
                if cyc.is_multi_instance
                else edge.thread_ctx.thread_id
            )
            acq_fn = (
                edge.acquire_point.function_name
                if edge.acquire_point is not None
                else edge.thread_ctx.entry_function
            )
            witness.append(
                WitnessStep(
                    step_index=step_num,
                    thread_id=tid_lbl,
                    function_name=acq_fn,
                    description=(
                        f"Blocks attempting to acquire {req_lock.canonical_id} ({edge.mode.value}) "
                        f"while holding {held_lock.canonical_id}"
                    ),
                    span=edge.source_span,
                    block_name=edge.acquire_point.block_label if edge.acquire_point else "",
                    lockset=(held_lock.canonical_id,),
                )
            )
            step_num += 1
            if edge.source_span is not None and i > 0:
                secondary_spans.append(
                    (f"[{tid_lbl}] waits for {req_lock.canonical_id} while holding {held_lock.canonical_id}", edge.source_span)
                )
            schedule.append((tid_lbl, edge.acquire_point.instr_id if edge.acquire_point else k + i))

        all_singleton = all(l.is_singleton for l in cyc.locks)
        conf = Confidence.HIGH if all_singleton else Confidence.MEDIUM
        cycle_text = " -> ".join(cycle_ids + [cycle_ids[0]])
        thread_list = ", ".join(
            f"{e.thread_ctx.thread_id} ({e.thread_ctx.entry_function})" for e in cyc.edges
        )
        sorted_order = " < ".join(sorted(cycle_ids))

        return Diagnostic(
            category=BugCategory.DEADLOCK_CYCLE,
            severity=BugSeverity.CRITICAL,
            confidence=conf,
            engine=EngineSource.LOCK_GRAPH,
            message=(
                f"Potential {k}-lock deadlock cycle detected: {cycle_text} "
                f"across concurrent thread(s) [{thread_list}]."
            ),
            function_name=primary_fn,
            span=primary_span,
            secondary_spans=secondary_spans,
            witness=witness,
            counterexample=Counterexample(
                lock_cycle=cycle_ids,
                thread_schedule=schedule,
                failing_expression=cycle_text,
            ),
            remediation=(
                f"Establish a strict global lock acquisition hierarchy ({sorted_order}) "
                f"and reorder lock acquisitions so every thread acquires locks in ascending rank order."
            ),
            metadata={
                "cycle_length": k,
                "is_multi_instance": cyc.is_multi_instance,
                "threads": [t.thread_id for t in cyc.threads],
            },
        )

    def _emit_self_deadlock_diags(self, build_res: LockGraphBuildResult) -> List[Diagnostic]:
        diags: List[Diagnostic] = []
        seen: Set[Tuple[str, str, int]] = set()
        for ctx, lid, sd in build_res.self_deadlocks:
            line = sd.acquire_span.start.line if sd.acquire_span else 0
            key = (lid.canonical_id, sd.point.function_name, line)
            if key in seen:
                continue
            seen.add(key)
            sec = [("first acquired here", sd.held_span)] if sd.held_span else []
            witness = [
                WitnessStep(
                    1,
                    ctx.thread_id,
                    sd.point.function_name,
                    f"Acquires non-recursive lock {lid.canonical_id} ({sd.held_mode.value})",
                    span=sd.held_span,
                    lockset=(),
                ),
                WitnessStep(
                    2,
                    ctx.thread_id,
                    sd.point.function_name,
                    f"Re-acquires {lid.canonical_id} ({sd.acquire_mode.value}) while already held",
                    span=sd.acquire_span,
                    block_name=sd.point.block_label,
                    lockset=(lid.canonical_id,),
                ),
            ]
            diags.append(
                Diagnostic(
                    category=BugCategory.SELF_DEADLOCK,
                    severity=BugSeverity.CRITICAL,
                    confidence=Confidence.MEDIUM if sd.is_may_only or not lid.is_singleton else Confidence.HIGH,
                    engine=EngineSource.LOCK_GRAPH,
                    message=(
                        f"Self-deadlock (AA): non-recursive {lid.kind.value} '{lid.canonical_id}' "
                        f"re-acquired while already held in thread '{ctx.thread_id}'."
                    ),
                    function_name=sd.point.function_name,
                    span=sd.acquire_span,
                    secondary_spans=sec,
                    witness=witness,
                    counterexample=Counterexample(
                        lock_cycle=[lid.canonical_id],
                        failing_expression=f"re-lock({lid.canonical_id})",
                    ),
                    remediation=(
                        f"Unlock '{lid.canonical_id}' before re-acquiring it, factor the inner "
                        f"critical section into an unlocked helper, or use a recursive mutex."
                    ),
                )
            )
        return diags

    def _emit_rwlock_upgrade_diags(self, build_res: LockGraphBuildResult) -> List[Diagnostic]:
        diags: List[Diagnostic] = []
        seen: Set[Tuple[str, str, int]] = set()
        for ctx, lid, rw in build_res.rwlock_upgrades:
            line = rw.acquire_span.start.line if rw.acquire_span else 0
            key = (lid.canonical_id, rw.point.function_name, line)
            if key in seen:
                continue
            seen.add(key)
            sec = [("read lock acquired here", rw.held_span)] if rw.held_span else []
            witness = [
                WitnessStep(
                    1,
                    ctx.thread_id,
                    rw.point.function_name,
                    f"Acquires read lock (rdlock) on {lid.canonical_id}",
                    span=rw.held_span,
                    lockset=(),
                ),
                WitnessStep(
                    2,
                    ctx.thread_id,
                    rw.point.function_name,
                    f"Attempts write lock (wrlock) upgrade on {lid.canonical_id} while holding rdlock",
                    span=rw.acquire_span,
                    block_name=rw.point.block_label,
                    lockset=(lid.canonical_id,),
                ),
            ]
            diags.append(
                Diagnostic(
                    category=BugCategory.RWLOCK_UPGRADE_DEADLOCK,
                    severity=BugSeverity.CRITICAL,
                    confidence=Confidence.MEDIUM if rw.is_may_only else Confidence.HIGH,
                    engine=EngineSource.LOCK_GRAPH,
                    message=(
                        f"RWLock upgrade deadlock on '{lid.canonical_id}': thread '{ctx.thread_id}' "
                        f"requests wrlock while already holding rdlock."
                    ),
                    function_name=rw.point.function_name,
                    span=rw.acquire_span,
                    secondary_spans=sec,
                    witness=witness,
                    counterexample=Counterexample(
                        lock_cycle=[lid.canonical_id],
                        failing_expression=f"rdlock -> wrlock({lid.canonical_id})",
                    ),
                    remediation=(
                        f"Release the read lock on '{lid.canonical_id}' via pthread_rwlock_unlock "
                        f"before acquiring pthread_rwlock_wrlock, or acquire wrlock upfront."
                    ),
                )
            )
        return diags

    def _emit_unlock_without_lock_diags(self, build_res: LockGraphBuildResult) -> List[Diagnostic]:
        diags: List[Diagnostic] = []
        seen: Set[Tuple[str, str, int]] = set()
        for ctx, lid, uw in build_res.unlock_without_locks:
            line = uw.span.start.line if uw.span else 0
            key = (lid.canonical_id, uw.point.function_name, line)
            if key in seen:
                continue
            seen.add(key)
            sec = [("via call site", uw.call_span)] if uw.call_span else []
            detail = (
                "double unlock after previous release"
                if uw.is_double_unlock
                else (
                    "lock only held on some incoming control-flow paths"
                    if uw.is_partial_path
                    else "lock is not held at this program point"
                )
            )
            diags.append(
                Diagnostic(
                    category=BugCategory.UNLOCK_WITHOUT_LOCK,
                    severity=BugSeverity.HIGH,
                    confidence=Confidence.HIGH,
                    engine=EngineSource.LOCK_GRAPH,
                    message=(
                        f"Unlock without holding lock '{lid.canonical_id}' in '{uw.point.function_name}' ({detail})."
                    ),
                    function_name=uw.point.function_name,
                    span=uw.span,
                    secondary_spans=sec,
                    witness=[
                        WitnessStep(
                            1,
                            ctx.thread_id,
                            uw.point.function_name,
                            f"Calls unlock on '{lid.canonical_id}' when {detail}",
                            span=uw.span,
                            block_name=uw.point.block_label,
                            lockset=(),
                        )
                    ],
                    remediation=(
                        f"Ensure '{lid.canonical_id}' is unconditionally held before calling unlock, "
                        f"and guard conditional cleanup paths consistently."
                    ),
                )
            )
        return diags

    def _emit_lock_leak_diags(self, build_res: LockGraphBuildResult) -> List[Diagnostic]:
        if not self.config.detect_lock_leaks:
            return []
        diags: List[Diagnostic] = []
        seen: Set[Tuple[str, str, int]] = set()
        for ctx, lid, lk in build_res.lock_leaks:
            line = lk.return_span.start.line if lk.return_span else 0
            key = (lid.canonical_id, lk.return_point.function_name, line)
            if key in seen:
                continue
            seen.add(key)
            sec = [("lock acquired here", lk.acquire_span)] if lk.acquire_span else []
            reason_desc = {
                "early_return": "on early return path",
                "thread_exit": "when thread exits/returns",
                "main_return": "when main returns",
            }.get(lk.reason, "on return")
            diags.append(
                Diagnostic(
                    category=BugCategory.LOCK_LEAK,
                    severity=BugSeverity.HIGH,
                    confidence=Confidence.HIGH,
                    engine=EngineSource.LOCK_GRAPH,
                    message=(
                        f"Lock leak: '{lid.canonical_id}' remains held {reason_desc} in '{lk.return_point.function_name}'."
                    ),
                    function_name=lk.return_point.function_name,
                    span=lk.return_span,
                    secondary_spans=sec,
                    witness=[
                        WitnessStep(
                            1,
                            ctx.thread_id,
                            lk.return_point.function_name,
                            f"Acquires '{lid.canonical_id}'",
                            span=lk.acquire_span,
                            lockset=(),
                        ),
                        WitnessStep(
                            2,
                            ctx.thread_id,
                            lk.return_point.function_name,
                            f"Returns/exits {reason_desc} without releasing '{lid.canonical_id}'",
                            span=lk.return_span,
                            lockset=(lid.canonical_id,),
                        ),
                    ],
                    remediation=(
                        f"Release '{lid.canonical_id}' along all return and error-handling paths "
                        f"(e.g., using a unified cleanup label before returning)."
                    ),
                )
            )
        return diags

    def _emit_destroy_while_held_diags(self, build_res: LockGraphBuildResult) -> List[Diagnostic]:
        diags: List[Diagnostic] = []
        seen: Set[Tuple[str, str, int]] = set()
        for ctx, lid, dw in build_res.destroy_while_held:
            line = dw.destroy_span.start.line if dw.destroy_span else 0
            key = (lid.canonical_id, dw.point.function_name, line)
            if key in seen:
                continue
            seen.add(key)
            sec = [("lock acquired here", dw.held_span)] if dw.held_span else []
            op_name = "free()" if dw.destroy_kind == "free" else "pthread_*_destroy()"
            diags.append(
                Diagnostic(
                    category=BugCategory.LOCK_DESTROY_WHILE_HELD,
                    severity=BugSeverity.HIGH,
                    confidence=Confidence.HIGH,
                    engine=EngineSource.LOCK_GRAPH,
                    message=(
                        f"Destroying/freeing synchronization object via {op_name} while lock "
                        f"'{lid.canonical_id}' is still held."
                    ),
                    function_name=dw.point.function_name,
                    span=dw.destroy_span,
                    secondary_spans=sec,
                    witness=[
                        WitnessStep(
                            1,
                            ctx.thread_id,
                            dw.point.function_name,
                            f"Acquires '{lid.canonical_id}'",
                            span=dw.held_span,
                        ),
                        WitnessStep(
                            2,
                            ctx.thread_id,
                            dw.point.function_name,
                            f"Calls {op_name} while holding '{lid.canonical_id}'",
                            span=dw.destroy_span,
                            lockset=(lid.canonical_id,),
                        ),
                    ],
                    remediation=(
                        f"Unlock '{lid.canonical_id}' and ensure no other thread holds or waits on it "
                        f"before calling {op_name}."
                    ),
                )
            )
        return diags

    def _emit_blocking_with_lock_diags(self, build_res: LockGraphBuildResult) -> List[Diagnostic]:
        diags: List[Diagnostic] = []
        seen: Set[Tuple[str, str, int]] = set()
        for ctx, lid, bw in build_res.blocking_with_lock:
            line = bw.blocking_span.start.line if bw.blocking_span else 0
            key = (lid.canonical_id, bw.point.function_name, line)
            if key in seen:
                continue
            seen.add(key)
            sec = [("lock acquired here", bw.held_span)] if bw.held_span else []
            sev = BugSeverity.HIGH if lid.is_spinlock else BugSeverity.MEDIUM
            diags.append(
                Diagnostic(
                    category=BugCategory.BLOCKING_WITH_LOCK_HELD,
                    severity=sev,
                    confidence=Confidence.HIGH,
                    engine=EngineSource.LOCK_GRAPH,
                    message=(
                        f"Potentially blocking operation '{bw.blocking_op}' invoked while holding "
                        f"{lid.kind.value} '{lid.canonical_id}'."
                    ),
                    function_name=bw.point.function_name,
                    span=bw.blocking_span,
                    secondary_spans=sec,
                    witness=[
                        WitnessStep(
                            1,
                            ctx.thread_id,
                            bw.point.function_name,
                            f"Holds {lid.kind.value} '{lid.canonical_id}'",
                            span=bw.held_span,
                        ),
                        WitnessStep(
                            2,
                            ctx.thread_id,
                            bw.point.function_name,
                            f"Invokes blocking operation '{bw.blocking_op}' with lock held",
                            span=bw.blocking_span,
                            lockset=(lid.canonical_id,),
                        ),
                    ],
                    remediation=(
                        f"Release '{lid.canonical_id}' before calling '{bw.blocking_op}' to prevent "
                        f"deadlocks, priority inversion, or spinlock starvation."
                    ),
                )
            )
        return diags


__all__ = [
    "DeadlockAnalyzer",
    "DeadlockCycle",
    "HappensBeforeAnalyzer",
    "LockGraph",
    "LockGraphBuildResult",
    "LockGraphBuilder",
]
