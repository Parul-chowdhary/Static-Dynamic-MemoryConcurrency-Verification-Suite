"""Proof-Producing Congruence Closure (E-Graph) & McCarthy Array Theory Solver.

Implements:
- Union-Find with signature table & parent-use indexing for O(n log n) congruence closure
- Uncompressed proof forest with small-to-large edge reversal & LCA conflict explanation
- Constant-class conflict detection and disequality checking
- Incremental `push()` / `pop()` via deterministic undo trail
- McCarthy Read-Over-Write (`select`/`store`), constant-array, and extensionality axioms
  with guaranteed-terminating lazy lemma instantiation for DPLL(T)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .expr import (
    ArraySort,
    BVSort,
    ExprOp,
    SortKind,
    SymArray,
    SymBool,
    SymExpr,
    array_var,
    bool_var,
    bv_var,
    eq,
    implies,
    int_var,
    ite,
    lor,
    neq,
    select,
)


@dataclass(frozen=True, slots=True)
class _CongruenceReason:
    """Internal proof edge meaning `t1` and `t2` merged by congruence."""

    t1: int
    t2: int


@dataclass(frozen=True, slots=True)
class _TheoryReason:
    """Internal proof edge derived from equality pairs and SAT literals."""

    pairs: Tuple[Tuple[int, int], ...]
    lits: Tuple[int, ...]


_ProofEdgeReason = int | _CongruenceReason | _TheoryReason


@dataclass(slots=True)
class _ENode:
    eid: int
    expr: SymExpr
    fn_sym: Any
    args: Tuple[int, ...]
    const_key: Optional[Tuple[Any, Any]]


@dataclass(slots=True)
class _TrailScope:
    nodes_len: int = 0
    uf_parent_log: List[Tuple[int, int]] = field(default_factory=list)
    uf_size_log: List[Tuple[int, int]] = field(default_factory=list)
    class_const_log: List[Tuple[int, Optional[int]]] = field(default_factory=list)
    parent_use_len: List[Tuple[int, int]] = field(default_factory=list)
    sig_log: List[Tuple[Tuple[Any, ...], bool, Optional[int]]] = field(default_factory=list)
    proof_log: List[Tuple[int, Optional[Tuple[int, _ProofEdgeReason]]]] = field(default_factory=list)
    diseq_len: int = 0


class CongruenceClosure:
    """Incremental proof-producing Congruence Closure over symbolic expressions."""

    def __init__(self) -> None:
        self._nodes: List[_ENode] = []
        self._expr_to_eid: Dict[int, int] = {}

        # Union-Find & E-graph state
        self._uf_parent: List[int] = []
        self._uf_size: List[int] = []
        self._class_const: List[Optional[int]] = []
        self._parent_use: List[List[int]] = []
        self._sig_table: Dict[Tuple[Any, ...], int] = {}

        # Proof forest (edge toward arbitrary component root)
        self._proof_next: List[Optional[Tuple[int, _ProofEdgeReason]]] = []

        # Asserted disequalities: (eid1, eid2, reason_lit)
        self._diseqs: List[Tuple[int, int, int]] = []

        # Incremental push/pop trail
        self._scopes: List[_TrailScope] = []
        self._pending_conflict: Optional[List[int]] = None

    def push(self) -> None:
        self._scopes.append(
            _TrailScope(nodes_len=len(self._nodes), diseq_len=len(self._diseqs))
        )

    def pop(self) -> None:
        if not self._scopes:
            raise IndexError("Cannot pop empty CongruenceClosure scope stack")
        sc = self._scopes.pop()
        self._pending_conflict = None

        del self._diseqs[sc.diseq_len :]

        for node_id, old_proof in reversed(sc.proof_log):
            if node_id < sc.nodes_len:
                self._proof_next[node_id] = old_proof

        for sig, had_old, old_val in reversed(sc.sig_log):
            if had_old and old_val is not None and old_val < sc.nodes_len:
                self._sig_table[sig] = old_val
            else:
                self._sig_table.pop(sig, None)

        for rep, old_len in reversed(sc.parent_use_len):
            if rep < sc.nodes_len:
                del self._parent_use[rep][old_len:]

        for rep, old_const in reversed(sc.class_const_log):
            if rep < sc.nodes_len:
                self._class_const[rep] = old_const

        for rep, old_sz in reversed(sc.uf_size_log):
            if rep < sc.nodes_len:
                self._uf_size[rep] = old_sz

        for node_id, old_p in reversed(sc.uf_parent_log):
            if node_id < sc.nodes_len:
                self._uf_parent[node_id] = old_p

        if len(self._nodes) > sc.nodes_len:
            for eid in range(sc.nodes_len, len(self._nodes)):
                self._expr_to_eid.pop(self._nodes[eid].expr.node_id, None)
            del self._nodes[sc.nodes_len :]
            del self._uf_parent[sc.nodes_len :]
            del self._uf_size[sc.nodes_len :]
            del self._class_const[sc.nodes_len :]
            del self._parent_use[sc.nodes_len :]
            del self._proof_next[sc.nodes_len :]

    # ------------------------------------------------------------------
    # E-Node Registration
    # ------------------------------------------------------------------

    @staticmethod
    def _term_descriptor(expr: SymExpr) -> Tuple[Any, Tuple[SymExpr, ...], Optional[Tuple[Any, Any]]]:
        op = expr.op
        if expr.is_const:
            return (None, (), (expr.sort, expr.payload))
        if op == ExprOp.UF_APP:
            return (("uf", expr.payload, expr.sort), expr.children, None)
        if op == ExprOp.SELECT:
            return (("select", expr.sort), expr.children, None)
        if op == ExprOp.STORE:
            return (("store", expr.sort), expr.children, None)
        if op == ExprOp.CONST_ARRAY:
            return (("const_array", expr.sort), expr.children, None)
        return (None, (), None)

    def add_term(self, expr: SymExpr) -> int:
        """Register `expr` (and UF/Array subterms) in the E-graph and return its E-node ID."""
        existing = self._expr_to_eid.get(expr.node_id)
        if existing is not None:
            return existing

        # Iterative postorder registration for UF/Array children
        stack: List[Tuple[SymExpr, bool]] = [(expr, False)]
        while stack:
            node, ready = stack.pop()
            if node.node_id in self._expr_to_eid:
                continue
            fn_sym, ch_exprs, const_key = self._term_descriptor(node)
            if not ready and ch_exprs:
                stack.append((node, True))
                for c in ch_exprs:
                    if c.node_id not in self._expr_to_eid:
                        stack.append((c, False))
                continue

            arg_eids = tuple(self._expr_to_eid[c.node_id] for c in ch_exprs)
            eid = len(self._nodes)
            enode = _ENode(
                eid=eid,
                expr=node,
                fn_sym=fn_sym,
                args=arg_eids,
                const_key=const_key,
            )
            self._nodes.append(enode)
            self._expr_to_eid[node.node_id] = eid
            self._uf_parent.append(eid)
            self._uf_size.append(1)
            self._class_const.append(eid if const_key is not None else None)
            self._parent_use.append([])
            self._proof_next.append(None)

            if fn_sym is not None:
                sig = (fn_sym,) + tuple(self.find(a) for a in arg_eids)
                for a in arg_eids:
                    rep = self.find(a)
                    if self._scopes:
                        self._scopes[-1].parent_use_len.append((rep, len(self._parent_use[rep])))
                    self._parent_use[rep].append(eid)
                canon = self._sig_table.get(sig)
                if canon is not None:
                    # Immediate congruence with pre-existing term having same representative signature
                    self.merge(eid, canon, _CongruenceReason(eid, canon))
                else:
                    if self._scopes:
                        self._scopes[-1].sig_log.append((sig, False, None))
                    self._sig_table[sig] = eid

        return self._expr_to_eid[expr.node_id]

    def get_eid(self, expr: SymExpr) -> Optional[int]:
        return self._expr_to_eid.get(expr.node_id)

    def expr_of(self, eid: int) -> SymExpr:
        return self._nodes[eid].expr

    def find(self, eid: int) -> int:
        """Find equivalence class representative (non-compressing when scoped for clean undo)."""
        while self._uf_parent[eid] != eid:
            eid = self._uf_parent[eid]
        return eid

    def are_equal(self, a: SymExpr, b: SymExpr) -> bool:
        ea = self.get_eid(a)
        eb = self.get_eid(b)
        if ea is None or eb is None:
            return a is b
        return self.find(ea) == self.find(eb)

    # ------------------------------------------------------------------
    # Proof Forest Edge Reversal & Explanation
    # ------------------------------------------------------------------

    def _set_proof_next(self, node: int, val: Optional[Tuple[int, _ProofEdgeReason]]) -> None:
        if self._scopes:
            self._scopes[-1].proof_log.append((node, self._proof_next[node]))
        self._proof_next[node] = val

    def _reroot_proof_tree(self, node: int) -> None:
        """Reverse proof forest edges on the path from `node` to its component root."""
        chain: List[Tuple[int, int, _ProofEdgeReason]] = []
        cur = node
        while self._proof_next[cur] is not None:
            nxt, reason = self._proof_next[cur]  # type: ignore[misc]
            chain.append((cur, nxt, reason))
            cur = nxt
        if not chain:
            return
        self._set_proof_next(node, None)
        for u, v, reason in chain:
            self._set_proof_next(v, (u, reason))

    def explain_eids(self, u: int, v: int) -> List[int]:
        """Extract SAT literal reasons proving `u == v` in the current E-graph."""
        if u == v:
            return []
        lits: List[int] = []
        seen_lits: Set[int] = set()
        visited_pairs: Set[Tuple[int, int]] = set()
        pair_queue: deque[Tuple[int, int]] = deque([(u, v)])

        def add_lit(r: int) -> None:
            if r not in seen_lits:
                seen_lits.add(r)
                lits.append(r)

        while pair_queue:
            a, b = pair_queue.popleft()
            if a == b:
                continue
            pkey = (a, b) if a < b else (b, a)
            if pkey in visited_pairs:
                continue
            visited_pairs.add(pkey)

            # Find LCA of `a` and `b` in proof forest
            ancestors: Dict[int, int] = {}
            cur: Optional[int] = a
            steps = 0
            while cur is not None:
                ancestors[cur] = steps
                nxt_info = self._proof_next[cur]
                cur = nxt_info[0] if nxt_info is not None else None
                steps += 1

            lca = b
            while lca not in ancestors:
                nxt_info = self._proof_next[lca]
                assert nxt_info is not None, "explain_eids called on disconnected E-nodes"
                lca = nxt_info[0]

            # Collect edges along a -> lca and b -> lca
            for start in (a, b):
                walk = start
                while walk != lca:
                    nxt_info = self._proof_next[walk]
                    assert nxt_info is not None
                    nxt_node, reason = nxt_info
                    if isinstance(reason, int):
                        add_lit(reason)
                    elif isinstance(reason, _CongruenceReason):
                        n1 = self._nodes[reason.t1]
                        n2 = self._nodes[reason.t2]
                        for arg1, arg2 in zip(n1.args, n2.args):
                            if arg1 != arg2:
                                pair_queue.append((arg1, arg2))
                    elif isinstance(reason, _TheoryReason):
                        for lit in reason.lits:
                            add_lit(lit)
                        for p1, p2 in reason.pairs:
                            if p1 != p2:
                                pair_queue.append((p1, p2))
                    walk = nxt_node

        return lits

    # ------------------------------------------------------------------
    # Congruence Closure Merge & Disequality Validation
    # ------------------------------------------------------------------

    def merge(self, u: int, v: int, reason: _ProofEdgeReason) -> Optional[List[int]]:
        """Merge equivalence classes of `u` and `v` and propagate congruences.

        Returns None if consistent so far, or a conflict list of SAT literal reasons.
        """
        if self._pending_conflict is not None:
            return self._pending_conflict

        work: deque[Tuple[int, int, _ProofEdgeReason]] = deque([(u, v, reason)])
        while work:
            a, b, r = work.popleft()
            ra = self.find(a)
            rb = self.find(b)
            if ra == rb:
                continue

            # Check distinct domain constants before merging
            ca = self._class_const[ra]
            cb = self._class_const[rb]

            # Small-to-large union
            if self._uf_size[ra] > self._uf_size[rb]:
                ra, rb = rb, ra
                a, b = b, a

            # Re-root smaller proof tree `a` and connect `a -> b`
            self._reroot_proof_tree(a)
            self._set_proof_next(a, (b, r))

            if ca is not None and cb is not None:
                if self._nodes[ca].const_key != self._nodes[cb].const_key:
                    conflict = self.explain_eids(ca, cb)
                    self._pending_conflict = conflict
                    return conflict

            sc = self._scopes[-1] if self._scopes else None
            if sc is not None:
                sc.uf_parent_log.append((ra, self._uf_parent[ra]))
                sc.uf_size_log.append((rb, self._uf_size[rb]))
                sc.class_const_log.append((rb, self._class_const[rb]))

            self._uf_parent[ra] = rb
            self._uf_size[rb] += self._uf_size[ra]
            if self._class_const[rb] is None and self._class_const[ra] is not None:
                self._class_const[rb] = self._class_const[ra]

            # Recompute signatures for parent uses of `ra` and move them to `rb`
            uses_a = list(self._parent_use[ra])
            for p_eid in uses_a:
                p_node = self._nodes[p_eid]
                sig = (p_node.fn_sym,) + tuple(self.find(arg) for arg in p_node.args)
                existing = self._sig_table.get(sig)
                if existing is not None:
                    if self.find(existing) != self.find(p_eid):
                        work.append((p_eid, existing, _CongruenceReason(p_eid, existing)))
                else:
                    if sc is not None:
                        sc.sig_log.append((sig, False, None))
                    self._sig_table[sig] = p_eid

                if sc is not None:
                    sc.parent_use_len.append((rb, len(self._parent_use[rb])))
                self._parent_use[rb].append(p_eid)

        return self.check_disequalities()

    def add_equality(self, a: SymExpr, b: SymExpr, reason_lit: int) -> Optional[List[int]]:
        ea = self.add_term(a)
        eb = self.add_term(b)
        return self.merge(ea, eb, reason_lit)

    def add_disequality(self, a: SymExpr, b: SymExpr, reason_lit: int) -> Optional[List[int]]:
        ea = self.add_term(a)
        eb = self.add_term(b)
        self._diseqs.append((ea, eb, reason_lit))
        if self.find(ea) == self.find(eb):
            return self._dedup([reason_lit] + self.explain_eids(ea, eb))
        return None

    def check_disequalities(self) -> Optional[List[int]]:
        if self._pending_conflict is not None:
            return self._pending_conflict
        for ea, eb, r in self._diseqs:
            if self.find(ea) == self.find(eb):
                return self._dedup([r] + self.explain_eids(ea, eb))
        return None

    def explain_disequality(self, ea: int, eb: int) -> Optional[List[int]]:
        """If `ea != eb` is already entailed by constants or asserted disequalities, return reasons."""
        ra = self.find(ea)
        rb = self.find(eb)
        ca = self._class_const[ra]
        cb = self._class_const[rb]
        if ca is not None and cb is not None and self._nodes[ca].const_key != self._nodes[cb].const_key:
            return self._dedup(self.explain_eids(ea, ca) + self.explain_eids(eb, cb))
        for d1, d2, r in self._diseqs:
            r1, r2 = self.find(d1), self.find(d2)
            if r1 == ra and r2 == rb:
                return self._dedup([r] + self.explain_eids(ea, d1) + self.explain_eids(eb, d2))
            if r1 == rb and r2 == ra:
                return self._dedup([r] + self.explain_eids(ea, d2) + self.explain_eids(eb, d1))
        return None

    @staticmethod
    def _dedup(items: Iterable[int]) -> List[int]:
        return list(dict.fromkeys(items))


# ---------------------------------------------------------------------------
# McCarthy Read-Over-Write & Extensionality Array Theory Solver
# ---------------------------------------------------------------------------


class UFArraySolver:
    """Combined Congruence Closure + McCarthy Read-Over-Write Array Theory Solver."""

    def __init__(self) -> None:
        self.cc = CongruenceClosure()
        self._selects: List[SymExpr] = []
        self._stores: List[SymArray] = []
        self._const_arrays: List[SymArray] = []
        self._registered_nids: Set[int] = set()
        self._added_nids_log: List[int] = []
        self._row_instantiated: Set[Tuple[int, int]] = set()
        self._const_instantiated: Set[Tuple[int, int]] = set()
        self._ext_instantiated: Set[Tuple[int, int]] = set()
        self._ext_counter: int = 0
        self._array_diseqs: List[Tuple[SymExpr, SymExpr, int]] = []
        self._scope_marks: List[Tuple[int, int, int, int, int]] = []

    def push(self) -> None:
        self.cc.push()
        self._scope_marks.append(
            (
                len(self._selects),
                len(self._stores),
                len(self._const_arrays),
                len(self._array_diseqs),
                len(self._added_nids_log),
            )
        )

    def pop(self) -> None:
        self.cc.pop()
        s_len, st_len, ca_len, d_len, n_len = self._scope_marks.pop()
        del self._selects[s_len:]
        del self._stores[st_len:]
        del self._const_arrays[ca_len:]
        del self._array_diseqs[d_len:]
        for nid in self._added_nids_log[n_len:]:
            self._registered_nids.discard(nid)
        del self._added_nids_log[n_len:]

    def register_expr(self, expr: SymExpr) -> None:
        """Recursively register all UF/Array terms reachable in `expr`."""
        if expr.node_id in self._registered_nids:
            return
        stack: List[SymExpr] = [expr]
        while stack:
            node = stack.pop()
            if node.node_id in self._registered_nids:
                continue
            self._registered_nids.add(node.node_id)
            if self._scope_marks:
                self._added_nids_log.append(node.node_id)
            if node.op in (ExprOp.UF_APP, ExprOp.SELECT, ExprOp.STORE, ExprOp.CONST_ARRAY) or node.is_var or node.is_const:
                self.cc.add_term(node)
            if node.op == ExprOp.SELECT:
                self._selects.append(node)
            elif node.op == ExprOp.STORE:
                assert isinstance(node, SymArray)
                self._stores.append(node)
            elif node.op == ExprOp.CONST_ARRAY:
                assert isinstance(node, SymArray)
                self._const_arrays.append(node)
            for ch in node.children:
                if ch.node_id not in self._registered_nids:
                    stack.append(ch)

    def assert_equality(self, a: SymExpr, b: SymExpr, reason_lit: int) -> Optional[List[int]]:
        self.register_expr(a)
        self.register_expr(b)
        return self.cc.add_equality(a, b, reason_lit)

    def assert_disequality(self, a: SymExpr, b: SymExpr, reason_lit: int) -> Optional[List[int]]:
        self.register_expr(a)
        self.register_expr(b)
        if isinstance(a, SymArray) and isinstance(b, SymArray):
            self._array_diseqs.append((a, b, reason_lit))
        return self.cc.add_disequality(a, b, reason_lit)

    def _fresh_index_var(self, sort: Any) -> SymExpr:
        self._ext_counter += 1
        name = f"__arr_ext_{self._ext_counter}"
        if isinstance(sort, BVSort):
            return bv_var(name, sort.width)
        if sort.kind == SortKind.INT:
            return int_var(name)
        if sort.kind == SortKind.BOOL:
            return bool_var(name)
        return array_var(name, sort.index_sort, sort.elem_sort)  # type: ignore[arg-type]

    def propagate_and_instantiate(self) -> Tuple[Optional[List[int]], List[SymBool]]:
        """Propagate E-graph equalities and lazily instantiate McCarthy Array lemmas.

        Returns `(conflict_lits, new_lemmas)`. If `conflict_lits` is not None, a
        theory conflict occurred immediately. Otherwise `new_lemmas` should be
        asserted into the SAT/DPLL(T) solver.
        """
        confl = self.cc.check_disequalities()
        if confl is not None:
            return (confl, [])

        new_lemmas: List[SymBool] = []

        # 1. Constant-array read axiom: a == const_array(v) => select(a, i) == v
        for sel in list(self._selects):
            arr, _ = sel.children
            ea = self.cc.get_eid(arr)
            if ea is None:
                continue
            ra = self.cc.find(ea)
            for ca in list(self._const_arrays):
                eca = self.cc.get_eid(ca)
                if eca is None or self.cc.find(eca) != ra:
                    continue
                key = (sel.node_id, ca.node_id)
                if key in self._const_instantiated:
                    continue
                self._const_instantiated.add(key)
                esel = self.cc.get_eid(sel)
                edef = self.cc.add_term(ca.children[0])
                assert esel is not None
                confl = self.cc.merge(esel, edef, _TheoryReason(((ea, eca),), ()))
                if confl is not None:
                    return (confl, [])

        # 2. McCarthy Read-Over-Write (ROW-1 & ROW-2)
        for sel in list(self._selects):
            arr, rd_idx = sel.children
            ea = self.cc.get_eid(arr)
            ei = self.cc.get_eid(rd_idx)
            if ea is None or ei is None:
                continue
            ra = self.cc.find(ea)

            for st in list(self._stores):
                est = self.cc.get_eid(st)
                if est is None or self.cc.find(est) != ra:
                    continue
                base_arr, wr_idx, wr_val = st.children
                ej = self.cc.get_eid(wr_idx)
                if ej is None:
                    continue

                if self.cc.find(ei) == self.cc.find(ej):
                    # ROW-1 directly applicable in current E-graph
                    esel = self.cc.get_eid(sel)
                    eval_id = self.cc.add_term(wr_val)
                    assert esel is not None
                    confl = self.cc.merge(
                        esel,
                        eval_id,
                        _TheoryReason(((ea, est), (ei, ej)), ()),
                    )
                    if confl is not None:
                        return (confl, [])
                    continue

                # Check if index disequality is already known
                diseq_reasons = self.cc.explain_disequality(ei, ej)
                if diseq_reasons is not None:
                    prev_sel = select(base_arr, rd_idx)  # type: ignore[arg-type]
                    self.register_expr(prev_sel)
                    esel = self.cc.get_eid(sel)
                    eprev = self.cc.get_eid(prev_sel)
                    assert esel is not None and eprev is not None
                    confl = self.cc.merge(
                        esel,
                        eprev,
                        _TheoryReason(((ea, est),), tuple(diseq_reasons)),
                    )
                    if confl is not None:
                        return (confl, [])
                    continue

                # Lazy ROW-2 lemma: (a == st) => ((i == j) ? sel == wr_val : sel == select(base_arr, i))
                row_key = (sel.node_id, st.node_id)
                if row_key not in self._row_instantiated:
                    self._row_instantiated.add(row_key)
                    prev_sel = select(base_arr, rd_idx)  # type: ignore[arg-type]
                    self.register_expr(prev_sel)
                    core_row = ite(
                        eq(rd_idx, wr_idx),
                        eq(sel, wr_val),
                        eq(sel, prev_sel),
                    )
                    assert isinstance(core_row, SymBool)
                    lemma = implies(eq(arr, st), core_row)
                    if not lemma.is_true:
                        new_lemmas.append(lemma)

        # 3. Lazy Array Extensionality for asserted array disequalities
        for a, b, _ in self._array_diseqs:
            pair = (min(a.node_id, b.node_id), max(a.node_id, b.node_id))
            if pair in self._ext_instantiated:
                continue
            self._ext_instantiated.add(pair)
            assert isinstance(a.sort, ArraySort)
            k = self._fresh_index_var(a.sort.index_sort)
            sa = select(a, k)  # type: ignore[arg-type]
            sb = select(b, k)  # type: ignore[arg-type]
            self.register_expr(sa)
            self.register_expr(sb)
            lemma = lor(eq(a, b), neq(sa, sb))
            if not lemma.is_true:
                new_lemmas.append(lemma)

        return (None, new_lemmas)

    def extract_uf_array_values(
        self, eval_scalar: Any
    ) -> Dict[int, Dict[Any, Any]]:
        """Build concrete map representations `{arr_rep_eid: {idx_val: elem_val}}` from E-graph."""
        arr_maps: Dict[int, Dict[Any, Any]] = {}
        for sel in self._selects:
            arr, idx = sel.children
            ea = self.cc.get_eid(arr)
            if ea is None:
                continue
            rep = self.cc.find(ea)
            m = arr_maps.setdefault(rep, {})
            iv = eval_scalar(idx)
            sv = eval_scalar(sel)
            m[iv] = sv
        for st in self._stores:
            base, idx, val = st.children
            est = self.cc.get_eid(st)
            if est is None:
                continue
            rep = self.cc.find(est)
            m = arr_maps.setdefault(rep, {})
            iv = eval_scalar(idx)
            vv = eval_scalar(val)
            m.setdefault(iv, vv)
        return arr_maps


__all__ = [
    "CongruenceClosure",
    "UFArraySolver",
]
