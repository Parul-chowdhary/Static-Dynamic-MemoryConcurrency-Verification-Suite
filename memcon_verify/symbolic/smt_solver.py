"""Combined DPLL(T) SMT Solver (Bitvectors + LIA + UF + Arrays + Word-Level Prepass).

Integrates:
- Word-level interval/bounds propagation and fast contradiction detection
- Full Tseitin/circuit Bit-Blaster lowering arbitrary bitvector arithmetic, bitwise,
  barrel shifts, division/remainder, comparisons, and slicing into `CDCLSatSolver`
- Exact `LIASimplexSolver` for unbounded integer linear arithmetic
- `UFArraySolver` for congruence closure and McCarthy Read-Over-Write arrays
- Nelson-Oppen / lazy interface equality sharing across theories
- Incremental `push()`, `pop()`, `add()`, `check_sat()`, `get_model()`,
  `eval_expr()`, and `unsat_core()`
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

from .expr import (
    BOOL_SORT,
    BVSort,
    ExprOp,
    SortKind,
    SymArray,
    SymBV,
    SymBool,
    SymExpr,
    SymInt,
    _postorder,
    bool_const,
    bv_sdiv_val,
    bv_srem_val,
    bv_udiv_val,
    bv_urem_val,
    eq,
    int_lt,
    land,
    lor,
    mask_bv,
    to_signed,
)
from .lia_simplex import LIASimplexSolver
from .sat_solver import CDCLSatSolver, SatStatus, TseitinConverter
from .uf_array import UFArraySolver


class SatResult(str, Enum):
    SAT = "SAT"
    UNSAT = "UNSAT"
    UNKNOWN = "UNKNOWN"


class _SolverTimeout(Exception):
    """Internal exception raised when DPLL(T) check hits wall-clock timeout."""


# ---------------------------------------------------------------------------
# Bitvector Bit-Blaster
# ---------------------------------------------------------------------------


class BitBlaster:
    """Bit-blasts SymBV expressions and BV predicates into clauses on CDCLSatSolver."""

    def __init__(self, sat: CDCLSatSolver, tseitin: TseitinConverter) -> None:
        self.sat = sat
        self.tseitin = tseitin
        self.T = tseitin.true_lit
        self.F = tseitin.false_lit

        self._bv_cache: Dict[int, List[int]] = {}
        self._bv_vars: Dict[str, Tuple[int, List[int]]] = {}  # name -> (width, lits)
        self._cmp_linked: Set[int] = set()
        self._div_cache: Dict[Tuple[int, int], Tuple[List[int], List[int]]] = {}
        self._and_cache: Dict[Tuple[int, int], int] = {}
        self._xor_cache: Dict[Tuple[int, int], int] = {}
        self._mux_cache: Dict[Tuple[int, int, int], int] = {}

    # ------------------------------------------------------------------
    # Gate Primitives with Constant Folding & Caching
    # ------------------------------------------------------------------

    def _and2(self, a: int, b: int) -> int:
        if a == self.F or b == self.F or a == -b:
            return self.F
        if a == self.T:
            return b
        if b == self.T or a == b:
            return a
        key = (a, b) if a <= b else (b, a)
        cached = self._and_cache.get(key)
        if cached is not None:
            return cached
        z = self.sat.new_var()
        self.sat.add_permanent_clause([-z, a])
        self.sat.add_permanent_clause([-z, b])
        self.sat.add_permanent_clause([z, -a, -b])
        self._and_cache[key] = z
        return z

    def _or2(self, a: int, b: int) -> int:
        return -self._and2(-a, -b)

    def _xor2(self, a: int, b: int) -> int:
        if a == self.F:
            return b
        if b == self.F:
            return a
        if a == self.T:
            return -b
        if b == self.T:
            return -a
        if a == b:
            return self.F
        if a == -b:
            return self.T
        key = (a, b) if a <= b else (b, a)
        cached = self._xor_cache.get(key)
        if cached is not None:
            return cached
        z = self.sat.new_var()
        self.sat.add_permanent_clause([-z, -a, -b])
        self.sat.add_permanent_clause([-z, a, b])
        self.sat.add_permanent_clause([z, -a, b])
        self.sat.add_permanent_clause([z, a, -b])
        self._xor_cache[key] = z
        return z

    def _xnor2(self, a: int, b: int) -> int:
        return -self._xor2(a, b)

    def _mux(self, s: int, t: int, e: int) -> int:
        """Compute `(s ? t : e)`."""
        if s == self.T or t == e:
            return t
        if s == self.F:
            return e
        if t == self.T and e == self.F:
            return s
        if t == self.F and e == self.T:
            return -s
        if t == self.T:
            return self._or2(s, e)
        if t == self.F:
            return self._and2(-s, e)
        if e == self.T:
            return self._or2(-s, t)
        if e == self.F:
            return self._and2(s, t)
        key = (s, t, e)
        cached = self._mux_cache.get(key)
        if cached is not None:
            return cached
        z = self.sat.new_var()
        self.sat.add_permanent_clause([-z, -s, t])
        self.sat.add_permanent_clause([-z, s, e])
        self.sat.add_permanent_clause([z, -s, -t])
        self.sat.add_permanent_clause([z, s, -e])
        # Consensus clauses for stronger BCP when t == e dynamically
        self.sat.add_permanent_clause([-t, -e, z])
        self.sat.add_permanent_clause([t, e, -z])
        self._mux_cache[key] = z
        return z

    def _and_many(self, lits: Sequence[int]) -> int:
        cur = self.T
        for lit in lits:
            cur = self._and2(cur, lit)
            if cur == self.F:
                return self.F
        return cur

    def _or_many(self, lits: Sequence[int]) -> int:
        cur = self.F
        for lit in lits:
            cur = self._or2(cur, lit)
            if cur == self.T:
                return self.T
        return cur

    def _link_equiv(self, a: int, b: int) -> None:
        if a == b:
            return
        self.sat.add_permanent_clause([-a, b])
        self.sat.add_permanent_clause([a, -b])

    # ------------------------------------------------------------------
    # Multi-Bit Arithmetic Circuits
    # ------------------------------------------------------------------

    def _full_adder(self, a: int, b: int, cin: int) -> Tuple[int, int]:
        p = self._xor2(a, b)
        s = self._xor2(p, cin)
        cout = self._or2(self._and2(a, b), self._and2(p, cin))
        return s, cout

    def _add_bits(self, a: Sequence[int], b: Sequence[int], cin: int) -> Tuple[List[int], int]:
        res: List[int] = []
        carry = cin
        for ai, bi in zip(a, b):
            s, carry = self._full_adder(ai, bi, carry)
            res.append(s)
        return res, carry

    def _neg_bits(self, a: Sequence[int]) -> List[int]:
        inv = [-bit for bit in a]
        res, _ = self._add_bits(inv, [self.F] * len(a), self.T)
        return res

    def _sub_bits(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], int]:
        """Return `(a - b, borrow_out)` where `borrow_out == 1` iff `a < b` (unsigned)."""
        inv_b = [-bit for bit in b]
        diff, cout = self._add_bits(a, inv_b, self.T)
        return diff, -cout

    def _mul_bits(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        w = len(a)
        # Put operand with fewer non-zero constant bits as multiplier `b`
        nz_a = sum(1 for bit in a if bit != self.F)
        nz_b = sum(1 for bit in b if bit != self.F)
        if nz_a < nz_b:
            a, b = b, a

        acc = [self.F] * w
        for shift in range(w):
            bi = b[shift]
            if bi == self.F:
                continue
            # Partial product shifted by `shift`: only bits [0 .. w - 1 - shift] fit
            limit = w - shift
            if bi == self.T:
                pp = [self.F] * shift + list(a[:limit])
            else:
                pp = [self.F] * shift + [self._and2(bi, a[j]) for j in range(limit)]
            # Only add bits from `shift` upward
            lo_part = acc[:shift]
            hi_sum, _ = self._add_bits(acc[shift:], pp[shift:], self.F)
            acc = lo_part + hi_sum
        return acc

    def _barrel_shift(self, a: Sequence[int], sh: Sequence[int], kind: ExprOp) -> List[int]:
        w = len(a)
        fill_bit = a[-1] if kind == ExprOp.BV_ASHR else self.F
        cur = list(a)
        step = 1
        bit_idx = 0
        while step < w and bit_idx < len(sh):
            ctrl = sh[bit_idx]
            if ctrl != self.F:
                if kind == ExprOp.BV_SHL:
                    shifted = [self.F] * step + cur[: w - step]
                else:
                    shifted = cur[step:] + [fill_bit] * step
                cur = [self._mux(ctrl, shifted[i], cur[i]) for i in range(w)]
            step <<= 1
            bit_idx += 1

        if bit_idx < len(sh):
            overflow = self._or_many(sh[bit_idx:])
            if overflow != self.F:
                cur = [self._mux(overflow, fill_bit, cur[i]) for i in range(w)]
        return cur

    def _udiv_urem_bits(
        self, a: Sequence[int], b: Sequence[int], key: Tuple[int, int]
    ) -> Tuple[List[int], List[int]]:
        cached = self._div_cache.get(key)
        if cached is not None:
            return cached

        w = len(a)
        rem = [self.F] * w
        q = [self.F] * w
        b_ext = list(b) + [self.F]

        for i in range(w - 1, -1, -1):
            # (w+1)-bit shifted remainder with incoming bit a[i]
            rem_ext = [a[i]] + rem
            diff_ext, borrow = self._sub_bits(rem_ext, b_ext)
            ge_b = -borrow
            q[i] = ge_b
            rem = [self._mux(ge_b, diff_ext[j], rem_ext[j]) for j in range(w)]

        self._div_cache[key] = (q, rem)
        return q, rem

    # ------------------------------------------------------------------
    # Recursive DAG Lowering
    # ------------------------------------------------------------------

    def blast_bv(self, expr: SymBV) -> List[int]:
        """Return list of `expr.width` SAT literals (LSB at index 0)."""
        cached = self._bv_cache.get(expr.node_id)
        if cached is not None:
            return cached

        for node in _postorder((expr,)):
            nid = node.node_id
            if nid in self._bv_cache or node.sort.kind != SortKind.BV:
                continue
            w = node.sort.width  # type: ignore[attr-defined]
            op = node.op

            if op == ExprOp.BV_CONST:
                v = int(node.payload)
                bits = [self.T if ((v >> i) & 1) else self.F for i in range(w)]

            elif op == ExprOp.BV_VAR:
                name = str(node.payload)
                if name in self._bv_vars:
                    bits = self._bv_vars[name][1]
                else:
                    bits = [self.sat.new_var() for _ in range(w)]
                    self._bv_vars[name] = (w, bits)

            elif op in (ExprOp.SELECT, ExprOp.UF_APP):
                bits = [self.sat.new_var() for _ in range(w)]

            elif op == ExprOp.ITE:
                c_node = node.children[0]
                assert isinstance(c_node, SymBool)
                sc = self.tseitin.encode(c_node, need_pos=True, need_neg=True)
                tb = self.blast_bv(node.children[1])  # type: ignore[arg-type]
                eb = self.blast_bv(node.children[2])  # type: ignore[arg-type]
                bits = [self._mux(sc, tb[i], eb[i]) for i in range(w)]

            elif op == ExprOp.BV_NOT:
                ab = self.blast_bv(node.children[0])  # type: ignore[arg-type]
                bits = [-bit for bit in ab]

            elif op == ExprOp.BV_NEG:
                ab = self.blast_bv(node.children[0])  # type: ignore[arg-type]
                bits = self._neg_bits(ab)

            elif op == ExprOp.BV_AND:
                ab = self.blast_bv(node.children[0])  # type: ignore[arg-type]
                bb = self.blast_bv(node.children[1])  # type: ignore[arg-type]
                bits = [self._and2(ab[i], bb[i]) for i in range(w)]

            elif op == ExprOp.BV_OR:
                ab = self.blast_bv(node.children[0])  # type: ignore[arg-type]
                bb = self.blast_bv(node.children[1])  # type: ignore[arg-type]
                bits = [self._or2(ab[i], bb[i]) for i in range(w)]

            elif op == ExprOp.BV_XOR:
                ab = self.blast_bv(node.children[0])  # type: ignore[arg-type]
                bb = self.blast_bv(node.children[1])  # type: ignore[arg-type]
                bits = [self._xor2(ab[i], bb[i]) for i in range(w)]

            elif op == ExprOp.BV_ADD:
                ab = self.blast_bv(node.children[0])  # type: ignore[arg-type]
                bb = self.blast_bv(node.children[1])  # type: ignore[arg-type]
                bits, _ = self._add_bits(ab, bb, self.F)

            elif op == ExprOp.BV_SUB:
                ab = self.blast_bv(node.children[0])  # type: ignore[arg-type]
                bb = self.blast_bv(node.children[1])  # type: ignore[arg-type]
                bits, _ = self._sub_bits(ab, bb)

            elif op == ExprOp.BV_MUL:
                ab = self.blast_bv(node.children[0])  # type: ignore[arg-type]
                bb = self.blast_bv(node.children[1])  # type: ignore[arg-type]
                bits = self._mul_bits(ab, bb)

            elif op in (ExprOp.BV_SHL, ExprOp.BV_LSHR, ExprOp.BV_ASHR):
                ab = self.blast_bv(node.children[0])  # type: ignore[arg-type]
                bb = self.blast_bv(node.children[1])  # type: ignore[arg-type]
                bits = self._barrel_shift(ab, bb, op)

            elif op in (ExprOp.BV_UDIV, ExprOp.BV_UREM):
                a_node, b_node = node.children
                ab = self.blast_bv(a_node)  # type: ignore[arg-type]
                bb = self.blast_bv(b_node)  # type: ignore[arg-type]
                # Power-of-2 constant optimization
                if b_node.op == ExprOp.BV_CONST:
                    bv_val = int(b_node.payload)
                    if bv_val > 0 and (bv_val & (bv_val - 1)) == 0:
                        k = bv_val.bit_length() - 1
                        if op == ExprOp.BV_UDIV:
                            bits = ab[k:] + [self.F] * min(k, w)
                        else:
                            bits = ab[:k] + [self.F] * max(0, w - k)
                        self._bv_cache[nid] = bits
                        continue
                q_bits, r_bits = self._udiv_urem_bits(ab, bb, (a_node.node_id, b_node.node_id))
                bits = q_bits if op == ExprOp.BV_UDIV else r_bits

            elif op in (ExprOp.BV_SDIV, ExprOp.BV_SREM):
                a_node, b_node = node.children
                ab = self.blast_bv(a_node)  # type: ignore[arg-type]
                bb = self.blast_bv(b_node)  # type: ignore[arg-type]
                sa, sb = ab[-1], bb[-1]
                neg_a = self._neg_bits(ab)
                neg_b = self._neg_bits(bb)
                abs_a = [self._mux(sa, neg_a[i], ab[i]) for i in range(w)]
                abs_b = [self._mux(sb, neg_b[i], bb[i]) for i in range(w)]
                uq, ur = self._udiv_urem_bits(abs_a, abs_b, (-a_node.node_id, -b_node.node_id))
                b_zero = self._and_many([-bit for bit in bb])
                if op == ExprOp.BV_SDIV:
                    neg_uq = self._neg_bits(uq)
                    q_sign = self._xor2(sa, sb)
                    signed_q = [self._mux(q_sign, neg_uq[i], uq[i]) for i in range(w)]
                    # div by 0: 1 if a < 0 else all_ones
                    zero_res = [self.T] + [self._mux(sa, self.F, self.T) for _ in range(w - 1)]
                    bits = [self._mux(b_zero, zero_res[i], signed_q[i]) for i in range(w)]
                else:
                    neg_ur = self._neg_bits(ur)
                    signed_r = [self._mux(sa, neg_ur[i], ur[i]) for i in range(w)]
                    bits = [self._mux(b_zero, ab[i], signed_r[i]) for i in range(w)]

            elif op == ExprOp.BV_CONCAT:
                hi_b = self.blast_bv(node.children[0])  # type: ignore[arg-type]
                lo_b = self.blast_bv(node.children[1])  # type: ignore[arg-type]
                bits = list(lo_b) + list(hi_b)

            elif op == ExprOp.BV_EXTRACT:
                hi, lo = node.payload
                ab = self.blast_bv(node.children[0])  # type: ignore[arg-type]
                bits = list(ab[lo : hi + 1])

            elif op == ExprOp.BV_ZEXT:
                ab = self.blast_bv(node.children[0])  # type: ignore[arg-type]
                bits = list(ab) + [self.F] * int(node.payload)

            elif op == ExprOp.BV_SEXT:
                ab = self.blast_bv(node.children[0])  # type: ignore[arg-type]
                bits = list(ab) + [ab[-1]] * int(node.payload)

            else:
                bits = [self.sat.new_var() for _ in range(w)]

            self._bv_cache[nid] = bits

        return self._bv_cache[expr.node_id]

    def blast_bv_predicate(self, atom: SymExpr) -> None:
        """Link a Boolean BV comparison/equality atom's SAT variable to its bit circuit."""
        nid = atom.node_id
        if nid in self._cmp_linked:
            return
        self._cmp_linked.add(nid)

        op = atom.op
        if op not in (
            ExprOp.EQ,
            ExprOp.NEQ,
            ExprOp.BV_ULT,
            ExprOp.BV_ULE,
            ExprOp.BV_SLT,
            ExprOp.BV_SLE,
        ):
            return
        a_node, b_node = atom.children
        if a_node.sort.kind != SortKind.BV:
            return

        ab = self.blast_bv(a_node)  # type: ignore[arg-type]
        bb = self.blast_bv(b_node)  # type: ignore[arg-type]
        v = self.tseitin.var_for_expr(atom)

        if op in (ExprOp.EQ, ExprOp.NEQ):
            eq_lit = self._and_many([self._xnor2(ai, bi) for ai, bi in zip(ab, bb)])
            self._link_equiv(v, eq_lit if op == ExprOp.EQ else -eq_lit)
        elif op == ExprOp.BV_ULT:
            _, borrow = self._sub_bits(ab, bb)
            self._link_equiv(v, borrow)
        elif op == ExprOp.BV_ULE:
            _, borrow = self._sub_bits(bb, ab)
            self._link_equiv(v, -borrow)
        elif op == ExprOp.BV_SLT:
            sa_flipped = ab[:-1] + [-ab[-1]]
            sb_flipped = bb[:-1] + [-bb[-1]]
            _, borrow = self._sub_bits(sa_flipped, sb_flipped)
            self._link_equiv(v, borrow)
        elif op == ExprOp.BV_SLE:
            sa_flipped = ab[:-1] + [-ab[-1]]
            sb_flipped = bb[:-1] + [-bb[-1]]
            _, borrow = self._sub_bits(sb_flipped, sa_flipped)
            self._link_equiv(v, -borrow)

    def eval_bv_in_assignment(
        self, expr: SymBV, get_val: Any
    ) -> Optional[int]:
        """Evaluate bitvector value from SAT solver literal state; None if any bit unassigned."""
        bits = self._bv_cache.get(expr.node_id)
        if bits is None:
            return None
        val = 0
        for idx, lit in enumerate(bits):
            lv = get_val(lit)
            if lv == 0:
                return None
            if lv == 1:
                val |= 1 << idx
        return val

    def extract_model_bvs(self, sat_model: Dict[int, bool]) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for name, (_, bits) in self._bv_vars.items():
            val = 0
            for idx, lit in enumerate(bits):
                if lit == self.T:
                    bit_val = True
                elif lit == self.F:
                    bit_val = False
                elif lit > 0:
                    bit_val = sat_model.get(lit, False)
                else:
                    bit_val = not sat_model.get(-lit, False)
                if bit_val:
                    val |= 1 << idx
            out[name] = val
        return out


# ---------------------------------------------------------------------------
# Combined Incremental DPLL(T) SMT Solver
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _AssertedConstraint:
    expr: SymBool
    assump_lit: int
    label: str


class SMTSolver:
    """Combined incremental DPLL(T) SMT solver over BV, LIA, Arrays, UF, and Bool."""

    def __init__(self, timeout_ms: Optional[int] = 2000) -> None:
        self.timeout_ms = timeout_ms
        self.sat = CDCLSatSolver()
        self.tseitin = TseitinConverter(self.sat)
        self.bitblaster = BitBlaster(self.sat, self.tseitin)
        self.lia = LIASimplexSolver()
        self.uf = UFArraySolver()

        self._constraints: List[_AssertedConstraint] = []
        self._scope_marks: List[int] = []
        self._bool_vars: Dict[str, int] = {}
        self._array_vars: Dict[str, SymArray] = {}
        self._prepared_nids: Set[int] = set()
        self._lia_eq_encoded: Set[int] = set()
        self._interface_eqs_added: Set[Tuple[int, int]] = set()
        self._bv_uf_terms: List[SymBV] = []
        self._int_uf_terms: List[SymInt] = []
        self._uf_term_nids: Set[int] = set()

        # Last solve outputs
        self._last_result: SatResult = SatResult.UNKNOWN
        self._last_model: Dict[str, Any] = {}
        self._last_unsat_core: List[str] = []

    def push(self) -> None:
        """Create an incremental solver checkpoint."""
        self.sat.push()
        self.lia.push()
        self.uf.push()
        self._scope_marks.append(len(self._constraints))

    def pop(self) -> None:
        """Restore solver state to the previous `push()` checkpoint."""
        if not self._scope_marks:
            raise IndexError("Cannot pop empty SMTSolver scope stack")
        mark = self._scope_marks.pop()
        del self._constraints[mark:]
        self.sat.pop()
        self.lia.pop()
        self.uf.pop()

    def add(self, constraint: SymBool, label: Optional[str] = None) -> None:
        """Assert a Boolean constraint in the current scope (with optional core label)."""
        if not isinstance(constraint, SymBool):
            raise TypeError(f"Expected SymBool constraint, got {type(constraint).__name__}")

        assump_var = self.sat.new_var(initial_phase=True, decision_var=False)
        lbl = label if label is not None else f"c_{len(self._constraints)}"
        self._constraints.append(_AssertedConstraint(constraint, assump_var, lbl))

        if constraint.is_true:
            return
        if constraint.is_false:
            self.sat.add_clause([-assump_var])
            return

        self._prepare_formula(constraint)
        self.tseitin.assert_formula(constraint, guard_lit=assump_var)

    def _prepare_formula(self, expr: SymExpr) -> None:
        """Prepare SAT/Theory structures for all subexpressions in `expr`."""
        for node in _postorder((expr,)):
            nid = node.node_id
            op = node.op

            if op == ExprOp.BOOL_VAR:
                self._bool_vars[str(node.payload)] = self.tseitin.var_for_expr(node)
            elif op == ExprOp.ARRAY_VAR:
                assert isinstance(node, SymArray)
                self._array_vars[str(node.payload)] = node

            if nid in self._prepared_nids:
                continue
            self._prepared_nids.add(nid)

            if op == ExprOp.INT_VAR:
                self.lia.get_or_create_var(str(node.payload), is_int=True)

            # Bit-blast all BV expressions & BV predicates
            if node.sort.kind == SortKind.BV:
                self.bitblaster.blast_bv(node)  # type: ignore[arg-type]
                if op in (ExprOp.SELECT, ExprOp.UF_APP) and nid not in self._uf_term_nids:
                    self._uf_term_nids.add(nid)
                    self._bv_uf_terms.append(node)  # type: ignore[arg-type]

            if op in (ExprOp.SELECT, ExprOp.STORE, ExprOp.CONST_ARRAY, ExprOp.UF_APP):
                self.uf.register_expr(node)
                for ch in node.children:
                    if ch.sort.kind == SortKind.BV and ch.node_id not in self._uf_term_nids:
                        self._uf_term_nids.add(ch.node_id)
                        self._bv_uf_terms.append(ch)  # type: ignore[arg-type]
                    elif ch.sort.kind == SortKind.INT and ch.node_id not in self._uf_term_nids:
                        self._uf_term_nids.add(ch.node_id)
                        self._int_uf_terms.append(ch)  # type: ignore[arg-type]

            if op in (
                ExprOp.BV_ULT,
                ExprOp.BV_ULE,
                ExprOp.BV_SLT,
                ExprOp.BV_SLE,
            ):
                self.bitblaster.blast_bv_predicate(node)

            elif op in (ExprOp.EQ, ExprOp.NEQ):
                a, b = node.children
                if a.sort.kind == SortKind.BV:
                    self.bitblaster.blast_bv_predicate(node)
                    for side in (a, b):
                        if side.node_id not in self._uf_term_nids:
                            self._uf_term_nids.add(side.node_id)
                            self._bv_uf_terms.append(side)  # type: ignore[arg-type]
                elif a.sort.kind == SortKind.INT:
                    self._encode_int_eq_atom(node)
                    for side in (a, b):
                        if side.node_id not in self._uf_term_nids:
                            self._uf_term_nids.add(side.node_id)
                            self._int_uf_terms.append(side)  # type: ignore[arg-type]
                if a.sort != BOOL_SORT:
                    self.uf.register_expr(a)
                    self.uf.register_expr(b)

    def _encode_int_eq_atom(self, atom: SymExpr) -> None:
        """Link `eq(a, b)` / `neq(a, b)` on SymInt to `(a < b)` and `(b < a)` atoms."""
        nid = atom.node_id
        if nid in self._lia_eq_encoded:
            return
        self._lia_eq_encoded.add(nid)
        a, b = atom.children
        assert isinstance(a, SymInt) and isinstance(b, SymInt)
        lt_ab = int_lt(a, b)
        lt_ba = int_lt(b, a)
        v_eq = self.tseitin.var_for_expr(atom)
        if atom.op == ExprOp.NEQ:
            v_eq = -v_eq
        v_lt_ab = self.tseitin.var_for_expr(lt_ab)
        v_lt_ba = self.tseitin.var_for_expr(lt_ba)
        # v_eq <=> (~v_lt_ab & ~v_lt_ba)
        self.sat.add_permanent_clause([-v_eq, -v_lt_ab])
        self.sat.add_permanent_clause([-v_eq, -v_lt_ba])
        self.sat.add_permanent_clause([v_eq, v_lt_ab, v_lt_ba])
        # Mutual exclusion of strict < in both directions
        self.sat.add_permanent_clause([-v_lt_ab, -v_lt_ba])

    def _word_level_preprocess(self) -> Optional[List[str]]:
        """Fast word-level interval & constant-equality prepass with exact core tracking.

        Returns list of conflicting constraint labels if immediately UNSAT, else None.
        """
        # Intervals track (lo, hi, lo_label, hi_label)
        u_intervals: Dict[int, List[Any]] = {}
        s_intervals: Dict[int, List[Any]] = {}
        int_intervals: Dict[int, List[Any]] = {}
        bv_diseqs: Dict[int, Dict[int, str]] = {}
        int_diseqs: Dict[int, Dict[int, str]] = {}

        def update_u(nid: int, w: int, new_lo: Optional[int], new_hi: Optional[int], lbl: str) -> Optional[List[str]]:
            max_u = (1 << w) - 1
            entry = u_intervals.setdefault(nid, [0, max_u, None, None])
            if new_lo is not None and new_lo > entry[0]:
                entry[0] = new_lo
                entry[2] = lbl
            if new_hi is not None and new_hi < entry[1]:
                entry[1] = new_hi
                entry[3] = lbl
            if entry[0] > entry[1]:
                return [l for l in (entry[2], entry[3]) if l is not None] or [lbl]
            if entry[0] == entry[1] and entry[0] in bv_diseqs.get(nid, {}):
                dl = bv_diseqs[nid][entry[0]]
                return list(dict.fromkeys([l for l in (entry[2], entry[3], dl) if l is not None]))
            return None

        def update_s(nid: int, w: int, new_lo: Optional[int], new_hi: Optional[int], lbl: str) -> Optional[List[str]]:
            min_s = -(1 << (w - 1))
            max_s = (1 << (w - 1)) - 1
            entry = s_intervals.setdefault(nid, [min_s, max_s, None, None])
            if new_lo is not None and new_lo > entry[0]:
                entry[0] = new_lo
                entry[2] = lbl
            if new_hi is not None and new_hi < entry[1]:
                entry[1] = new_hi
                entry[3] = lbl
            if entry[0] > entry[1]:
                return [l for l in (entry[2], entry[3]) if l is not None] or [lbl]
            u_val = mask_bv(entry[0], w)
            if entry[0] == entry[1] and u_val in bv_diseqs.get(nid, {}):
                dl = bv_diseqs[nid][u_val]
                return list(dict.fromkeys([l for l in (entry[2], entry[3], dl) if l is not None]))
            return None

        def update_int(nid: int, new_lo: Optional[int], new_hi: Optional[int], lbl: str) -> Optional[List[str]]:
            entry = int_intervals.setdefault(nid, [None, None, None, None])
            if new_lo is not None and (entry[0] is None or new_lo > entry[0]):
                entry[0] = new_lo
                entry[2] = lbl
            if new_hi is not None and (entry[1] is None or new_hi < entry[1]):
                entry[1] = new_hi
                entry[3] = lbl
            if entry[0] is not None and entry[1] is not None and entry[0] > entry[1]:
                return [l for l in (entry[2], entry[3]) if l is not None] or [lbl]
            if entry[0] is not None and entry[0] == entry[1] and entry[0] in int_diseqs.get(nid, {}):
                dl = int_diseqs[nid][entry[0]]
                return list(dict.fromkeys([l for l in (entry[2], entry[3], dl) if l is not None]))
            return None

        for c in self._constraints:
            stack: List[SymExpr] = [c.expr]
            lbl = c.label
            while stack:
                it = stack.pop()
                op = it.op
                if op == ExprOp.BOOL_CONST:
                    if not it.payload:
                        return [lbl]
                    continue
                if op == ExprOp.LAND:
                    stack.extend(it.children)
                    continue

                if op == ExprOp.EQ:
                    a, b = it.children
                    if a.op == ExprOp.BV_VAR and b.op == ExprOp.BV_CONST:
                        v = int(b.payload)
                        w = a.width
                        sv = to_signed(v, w)
                        c1 = update_u(a.node_id, w, v, v, lbl)
                        if c1 is not None:
                            return c1
                        c2 = update_s(a.node_id, w, sv, sv, lbl)
                        if c2 is not None:
                            return c2
                    elif a.op == ExprOp.INT_VAR and b.op == ExprOp.INT_CONST:
                        v = int(b.payload)
                        ci = update_int(a.node_id, v, v, lbl)
                        if ci is not None:
                            return ci

                elif op == ExprOp.NEQ:
                    a, b = it.children
                    if a.op == ExprOp.BV_VAR and b.op == ExprOp.BV_CONST:
                        v = int(b.payload)
                        w = a.width
                        bv_diseqs.setdefault(a.node_id, {})[v] = lbl
                        ue = u_intervals.get(a.node_id)
                        if ue and ue[0] == ue[1] == v:
                            return list(dict.fromkeys([l for l in (ue[2], ue[3], lbl) if l is not None]))
                        se = s_intervals.get(a.node_id)
                        sv = to_signed(v, w)
                        if se and se[0] == se[1] == sv:
                            return list(dict.fromkeys([l for l in (se[2], se[3], lbl) if l is not None]))
                    elif a.op == ExprOp.INT_VAR and b.op == ExprOp.INT_CONST:
                        v = int(b.payload)
                        int_diseqs.setdefault(a.node_id, {})[v] = lbl
                        ie = int_intervals.get(a.node_id)
                        if ie and ie[0] == ie[1] == v:
                            return list(dict.fromkeys([l for l in (ie[2], ie[3], lbl) if l is not None]))

                elif op in (ExprOp.BV_ULT, ExprOp.BV_ULE, ExprOp.BV_SLT, ExprOp.BV_SLE):
                    a, b = it.children
                    strict = op in (ExprOp.BV_ULT, ExprOp.BV_SLT)
                    signed = op in (ExprOp.BV_SLT, ExprOp.BV_SLE)
                    if a.op == ExprOp.BV_VAR and b.op == ExprOp.BV_CONST:
                        val = to_signed(int(b.payload), a.width) if signed else int(b.payload)
                        hi = val - 1 if strict else val
                        cf = update_s(a.node_id, a.width, None, hi, lbl) if signed else update_u(a.node_id, a.width, None, hi, lbl)
                        if cf is not None:
                            return cf
                    elif b.op == ExprOp.BV_VAR and a.op == ExprOp.BV_CONST:
                        val = to_signed(int(a.payload), b.width) if signed else int(a.payload)
                        lo = val + 1 if strict else val
                        cf = update_s(b.node_id, b.width, lo, None, lbl) if signed else update_u(b.node_id, b.width, lo, None, lbl)
                        if cf is not None:
                            return cf

                elif op in (ExprOp.INT_LT, ExprOp.INT_LE):
                    a, b = it.children
                    strict = op == ExprOp.INT_LT
                    if a.op == ExprOp.INT_VAR and b.op == ExprOp.INT_CONST:
                        hi = int(b.payload) - (1 if strict else 0)
                        cf = update_int(a.node_id, None, hi, lbl)
                        if cf is not None:
                            return cf
                    elif b.op == ExprOp.INT_VAR and a.op == ExprOp.INT_CONST:
                        lo = int(a.payload) + (1 if strict else 0)
                        cf = update_int(b.node_id, lo, None, lbl)
                        if cf is not None:
                            return cf

        return None

    # ------------------------------------------------------------------
    # DPLL(T) Theory Check Callback
    # ------------------------------------------------------------------

    def _dpll_t_check(self, is_final_model: bool, deadline: Optional[float]) -> Optional[List[int]]:
        if deadline is not None and time.perf_counter() >= deadline:
            raise _SolverTimeout()
        if not is_final_model:
            return None

        # 1. Check Linear Integer Arithmetic (LIA)
        lia_model: Dict[str, Any] = {}
        has_lia = False
        self.lia.push()
        try:
            for var, atom in list(self.tseitin.all_atoms()):
                if atom.op not in (ExprOp.INT_LT, ExprOp.INT_LE) and not (
                    atom.op in (ExprOp.EQ, ExprOp.NEQ) and atom.children[0].sort.kind == SortKind.INT
                ):
                    continue
                val = self.sat.var_val(var)
                if val == 0:
                    continue
                has_lia = True
                truth = val == 1
                lit = var if truth else -var
                confl = self.lia.assert_sym_atom(atom, truth, lit)
                if confl is not None:
                    return [-r for r in confl]

            if has_lia:
                ok, confl = self.lia.check_sat(integer_mode=True)
                if ok is None:
                    raise _SolverTimeout()
                if ok is False:
                    if not confl:
                        raise _SolverTimeout()
                    return [-r for r in confl]
                lia_model = self.lia.get_model()
        finally:
            self.lia.pop()

        # 2. Check Congruence Closure & Arrays (UF + ROW)
        self.uf.push()
        try:
            for var, atom in list(self.tseitin.all_atoms()):
                val = self.sat.var_val(var)
                if val == 0:
                    continue
                truth = val == 1
                lit = var if truth else -var

                if atom.op in (ExprOp.EQ, ExprOp.NEQ) and atom.children[0].sort != BOOL_SORT:
                    a, b = atom.children
                    is_eq = truth if atom.op == ExprOp.EQ else (not truth)
                    confl = (
                        self.uf.assert_equality(a, b, lit)
                        if is_eq
                        else self.uf.assert_disequality(a, b, lit)
                    )
                    if confl is not None:
                        return [-r for r in confl]
                elif atom.op in (ExprOp.SELECT, ExprOp.UF_APP) and atom.sort == BOOL_SORT:
                    confl = self.uf.assert_equality(atom, bool_const(truth), lit)
                    if confl is not None:
                        return [-r for r in confl]

            confl, lemmas = self.uf.propagate_and_instantiate()
            if confl is not None:
                return [-r for r in confl]

            if lemmas:
                self.sat.cancel_until(0)
                for lemma in lemmas:
                    self._prepare_formula(lemma)
                    lit = self.tseitin.encode(lemma, need_pos=True, need_neg=False)
                    self.sat.add_permanent_clause([lit])
                return []

            # 3. Nelson-Oppen / BV <-> UF & LIA <-> UF equality bridge
            # (a) If two BV terms are congruent in E-graph, ensure SAT bitvectors agree
            by_rep: Dict[int, List[Tuple[SymBV, int]]] = {}
            bv_vals: Dict[int, int] = {}
            for bv_t in self._bv_uf_terms:
                eid = self.uf.cc.get_eid(bv_t)
                if eid is None:
                    continue
                v_int = self.bitblaster.eval_bv_in_assignment(bv_t, self.sat.lit_val)
                if v_int is None:
                    continue
                bv_vals[bv_t.node_id] = v_int
                rep = self.uf.cc.find(eid)
                bucket = by_rep.setdefault(rep, [])
                if bucket:
                    first_t, first_v = bucket[0]
                    if first_t.width == bv_t.width and first_v != v_int:
                        # E-graph says first_t == bv_t, SAT bitvectors disagree -> emit bridge lemma!
                        explain = self.uf.cc.explain_eids(
                            self.uf.cc.get_eid(first_t),  # type: ignore[arg-type]
                            eid,
                        )
                        eq_atom = eq(first_t, bv_t)
                        self.sat.cancel_until(0)
                        self._prepare_formula(eq_atom)
                        eq_lit = self.tseitin.encode(eq_atom, need_pos=True, need_neg=True)
                        self.sat.add_permanent_clause([-r for r in explain] + [eq_lit])
                        return []
                bucket.append((bv_t, v_int))

            # (b) If two BV terms in UF/Array positions have equal SAT bitvector values
            #     but distinct E-graph classes, introduce interface equality `eq(t1, t2)`
            by_val_sort: Dict[Tuple[int, int], List[SymBV]] = {}
            for bv_t in self._bv_uf_terms:
                v_int = bv_vals.get(bv_t.node_id)
                if v_int is None:
                    continue
                skey = (bv_t.width, v_int)
                peers = by_val_sort.setdefault(skey, [])
                for prev_t in peers:
                    e1 = self.uf.cc.get_eid(prev_t)
                    e2 = self.uf.cc.get_eid(bv_t)
                    if e1 is not None and e2 is not None and self.uf.cc.find(e1) != self.uf.cc.find(e2):
                        pair = (min(prev_t.node_id, bv_t.node_id), max(prev_t.node_id, bv_t.node_id))
                        if pair not in self._interface_eqs_added:
                            self._interface_eqs_added.add(pair)
                            eq_atom = eq(prev_t, bv_t)
                            if not eq_atom.is_true and not eq_atom.is_false:
                                self.sat.cancel_until(0)
                                self._prepare_formula(eq_atom)
                                self.tseitin.encode(eq_atom, need_pos=True, need_neg=True)
                                return []
                peers.append(bv_t)

            # (c) LIA <-> UF equality bridge for SymInt terms appearing in UF/Arrays
            if lia_model:
                int_by_rep: Dict[int, List[Tuple[SymInt, int]]] = {}
                int_vals: Dict[int, int] = {}
                for it in self._int_uf_terms:
                    eid = self.uf.cc.get_eid(it)
                    if eid is None:
                        continue
                    iv = self._eval_int_in_lia(it, lia_model)
                    int_vals[it.node_id] = iv
                    rep = self.uf.cc.find(eid)
                    ibucket = int_by_rep.setdefault(rep, [])
                    if ibucket and ibucket[0][1] != iv:
                        first_it, _ = ibucket[0]
                        explain = self.uf.cc.explain_eids(
                            self.uf.cc.get_eid(first_it),  # type: ignore[arg-type]
                            eid,
                        )
                        eq_atom = eq(first_it, it)
                        self.sat.cancel_until(0)
                        self._prepare_formula(eq_atom)
                        eq_lit = self.tseitin.encode(eq_atom, need_pos=True, need_neg=True)
                        self.sat.add_permanent_clause([-r for r in explain] + [eq_lit])
                        return []
                    ibucket.append((it, iv))

                int_by_val: Dict[int, List[SymInt]] = {}
                for it in self._int_uf_terms:
                    iv = int_vals.get(it.node_id)
                    if iv is None:
                        continue
                    ipeers = int_by_val.setdefault(iv, [])
                    for prev_it in ipeers:
                        e1 = self.uf.cc.get_eid(prev_it)
                        e2 = self.uf.cc.get_eid(it)
                        if e1 is not None and e2 is not None and self.uf.cc.find(e1) != self.uf.cc.find(e2):
                            pair = (min(prev_it.node_id, it.node_id), max(prev_it.node_id, it.node_id))
                            if pair not in self._interface_eqs_added:
                                self._interface_eqs_added.add(pair)
                                eq_atom = eq(prev_it, it)
                                if not eq_atom.is_true and not eq_atom.is_false:
                                    self.sat.cancel_until(0)
                                    self._prepare_formula(eq_atom)
                                    self.tseitin.encode(eq_atom, need_pos=True, need_neg=True)
                                    return []
                    ipeers.append(it)

            # Build full model snapshot while E-graph & LIA are consistent
            self._build_model_snapshot(lia_model)
            return None
        finally:
            self.uf.pop()

    @staticmethod
    def _eval_int_in_lia(expr: SymInt, lia_model: Dict[str, Any]) -> int:
        memo: Dict[int, int] = {}
        for node in _postorder((expr,)):
            op = node.op
            if op == ExprOp.INT_CONST:
                memo[node.node_id] = int(node.payload)
            elif op == ExprOp.INT_VAR:
                memo[node.node_id] = int(lia_model.get(str(node.payload), 0))
            elif op == ExprOp.INT_NEG:
                memo[node.node_id] = -memo[node.children[0].node_id]
            elif op == ExprOp.INT_ADD:
                memo[node.node_id] = memo[node.children[0].node_id] + memo[node.children[1].node_id]
            elif op == ExprOp.INT_SUB:
                memo[node.node_id] = memo[node.children[0].node_id] - memo[node.children[1].node_id]
            elif op == ExprOp.INT_MUL:
                memo[node.node_id] = memo[node.children[0].node_id] * memo[node.children[1].node_id]
            else:
                memo[node.node_id] = int(lia_model.get(f"__lia_term_{node.node_id}", 0))
        return memo[expr.node_id]

    def _build_model_snapshot(self, lia_model: Dict[str, Any]) -> None:
        sat_model = {
            v: (self.sat.var_val(v) == 1)
            for v in range(1, self.sat.num_vars + 1)
        }
        model: Dict[str, Any] = {}
        for name, v in self._bool_vars.items():
            model[name] = sat_model.get(v, False)
        model.update(self.bitblaster.extract_model_bvs(sat_model))
        for name, val in lia_model.items():
            if not name.startswith("__"):
                model[name] = val

        # Ensure declared Int variables not constrained in LIA default to 0
        for c in self._constraints:
            for node in _postorder((c.expr,)):
                if node.op == ExprOp.INT_VAR:
                    model.setdefault(str(node.payload), 0)

        # Build equivalence-class canonical concrete values from constants, BV bits, and LIA
        rep_val: Dict[int, Any] = {}
        for eid, enode in enumerate(self.uf.cc._nodes):
            term = enode.expr
            rep = self.uf.cc.find(eid)
            if rep in rep_val:
                continue
            if term.op == ExprOp.BV_CONST:
                rep_val[rep] = int(term.payload)
            elif term.op == ExprOp.INT_CONST:
                rep_val[rep] = int(term.payload)
            elif term.op == ExprOp.BOOL_CONST:
                rep_val[rep] = bool(term.payload)
            elif term.sort.kind == SortKind.BV:
                v = self.bitblaster.eval_bv_in_assignment(term, self.sat.lit_val)  # type: ignore[arg-type]
                if v is not None:
                    rep_val[rep] = v
            elif term.sort.kind == SortKind.INT and lia_model:
                rep_val[rep] = self._eval_int_in_lia(term, lia_model)  # type: ignore[arg-type]
            elif term.sort == BOOL_SORT:
                v_sat = self.tseitin._node_to_var.get(term.node_id)
                if v_sat is not None:
                    lv = self.sat.lit_val(v_sat)
                    if lv != 0:
                        rep_val[rep] = lv == 1

        # Array models
        def eval_scalar(term: SymExpr) -> Any:
            eid = self.uf.cc.get_eid(term)
            if eid is not None:
                rep = self.uf.cc.find(eid)
                if rep in rep_val:
                    return rep_val[rep]
            if term.sort.kind == SortKind.BV:
                v = self.bitblaster.eval_bv_in_assignment(term, self.sat.lit_val)  # type: ignore[arg-type]
                if v is not None:
                    return v
            return self._eval_with_model(term, model)

        arr_maps = self.uf.extract_uf_array_values(eval_scalar)
        for name, arr_var_node in self._array_vars.items():
            eid = self.uf.cc.get_eid(arr_var_node)
            if eid is not None:
                rep = self.uf.cc.find(eid)
                model[name] = dict(arr_maps.get(rep, {}))
            else:
                model[name] = {}

        self._last_model = model

    # ------------------------------------------------------------------
    # Solve & Query API
    # ------------------------------------------------------------------

    def check_sat(self, timeout_ms: Optional[int] = None) -> SatResult:
        """Solve conjunction of all currently asserted constraints."""
        t_ms = self.timeout_ms if timeout_ms is None else timeout_ms
        deadline = (time.perf_counter() + t_ms / 1000.0) if (t_ms is not None and t_ms > 0) else None

        self._last_model = {}
        self._last_unsat_core = []
        quick_core = self._word_level_preprocess()
        if quick_core is not None:
            self._last_result = SatResult.UNSAT
            self._last_unsat_core = quick_core
            return SatResult.UNSAT

        assumptions = [c.assump_lit for c in self._constraints]
        lit_to_label = {c.assump_lit: c.label for c in self._constraints}

        try:
            status = self.sat.solve(
                assumptions=assumptions,
                timeout_ms=t_ms,
                theory_check=lambda is_final: self._dpll_t_check(is_final, deadline),
            )
        except _SolverTimeout:
            self.sat.cancel_until(0)
            self._last_result = SatResult.UNKNOWN
            return SatResult.UNKNOWN

        if status == SatStatus.SAT:
            self._last_result = SatResult.SAT
            return SatResult.SAT
        if status == SatStatus.UNSAT:
            self._last_result = SatResult.UNSAT
            core_lits = self.sat.get_unsat_core()
            if core_lits:
                self._last_unsat_core = [lit_to_label[l] for l in core_lits if l in lit_to_label]
            elif len(self._constraints) == 1:
                self._last_unsat_core = [self._constraints[0].label]
            return SatResult.UNSAT

        self._last_result = SatResult.UNKNOWN
        return SatResult.UNKNOWN

    def is_sat(self) -> bool:
        return self.check_sat() == SatResult.SAT

    def get_model(self) -> Dict[str, Any]:
        """Return variable -> concrete value map from the last SAT check."""
        return dict(self._last_model)

    def unsat_core(self) -> List[str]:
        """Return constraint labels participating in the last UNSAT proof."""
        return list(self._last_unsat_core)

    def eval_expr(self, expr: SymExpr) -> Any:
        """Evaluate any symbolic expression under the current SAT model."""
        return self._eval_with_model(expr, self._last_model)

    @staticmethod
    def _eval_with_model(expr: SymExpr, model: Dict[str, Any]) -> Any:
        memo: Dict[int, Any] = {}
        for node in _postorder((expr,)):
            nid = node.node_id
            op = node.op
            if op == ExprOp.BOOL_CONST:
                memo[nid] = bool(node.payload)
            elif op == ExprOp.BOOL_VAR:
                memo[nid] = bool(model.get(str(node.payload), False))
            elif op == ExprOp.BV_CONST:
                memo[nid] = int(node.payload)
            elif op == ExprOp.BV_VAR:
                memo[nid] = mask_bv(int(model.get(str(node.payload), 0)), node.width)
            elif op == ExprOp.INT_CONST:
                memo[nid] = int(node.payload)
            elif op == ExprOp.INT_VAR:
                memo[nid] = int(model.get(str(node.payload), 0))
            elif op == ExprOp.ARRAY_VAR:
                memo[nid] = dict(model.get(str(node.payload), {}))
            elif op == ExprOp.CONST_ARRAY:
                memo[nid] = {"__default__": memo[node.children[0].node_id]}
            elif op == ExprOp.LNOT:
                memo[nid] = not memo[node.children[0].node_id]
            elif op == ExprOp.LAND:
                memo[nid] = all(memo[c.node_id] for c in node.children)
            elif op == ExprOp.LOR:
                memo[nid] = any(memo[c.node_id] for c in node.children)
            elif op == ExprOp.IMPLIES:
                memo[nid] = (not memo[node.children[0].node_id]) or memo[node.children[1].node_id]
            elif op == ExprOp.LXOR:
                memo[nid] = bool(memo[node.children[0].node_id]) ^ bool(memo[node.children[1].node_id])
            elif op == ExprOp.IFF or op == ExprOp.EQ:
                memo[nid] = memo[node.children[0].node_id] == memo[node.children[1].node_id]
            elif op == ExprOp.NEQ:
                memo[nid] = memo[node.children[0].node_id] != memo[node.children[1].node_id]
            elif op == ExprOp.ITE:
                memo[nid] = (
                    memo[node.children[1].node_id]
                    if memo[node.children[0].node_id]
                    else memo[node.children[2].node_id]
                )
            elif op == ExprOp.BV_NEG:
                memo[nid] = mask_bv(-memo[node.children[0].node_id], node.width)
            elif op == ExprOp.BV_NOT:
                memo[nid] = mask_bv(~memo[node.children[0].node_id], node.width)
            elif op == ExprOp.BV_ADD:
                memo[nid] = mask_bv(memo[node.children[0].node_id] + memo[node.children[1].node_id], node.width)
            elif op == ExprOp.BV_SUB:
                memo[nid] = mask_bv(memo[node.children[0].node_id] - memo[node.children[1].node_id], node.width)
            elif op == ExprOp.BV_MUL:
                memo[nid] = mask_bv(memo[node.children[0].node_id] * memo[node.children[1].node_id], node.width)
            elif op == ExprOp.BV_AND:
                memo[nid] = memo[node.children[0].node_id] & memo[node.children[1].node_id]
            elif op == ExprOp.BV_OR:
                memo[nid] = memo[node.children[0].node_id] | memo[node.children[1].node_id]
            elif op == ExprOp.BV_XOR:
                memo[nid] = memo[node.children[0].node_id] ^ memo[node.children[1].node_id]
            elif op == ExprOp.BV_UDIV:
                memo[nid] = bv_udiv_val(memo[node.children[0].node_id], memo[node.children[1].node_id], node.width)
            elif op == ExprOp.BV_UREM:
                memo[nid] = bv_urem_val(memo[node.children[0].node_id], memo[node.children[1].node_id], node.width)
            elif op == ExprOp.BV_SDIV:
                memo[nid] = bv_sdiv_val(memo[node.children[0].node_id], memo[node.children[1].node_id], node.width)
            elif op == ExprOp.BV_SREM:
                memo[nid] = bv_srem_val(memo[node.children[0].node_id], memo[node.children[1].node_id], node.width)
            elif op == ExprOp.BV_SHL:
                sh = memo[node.children[1].node_id]
                memo[nid] = 0 if sh >= node.width else mask_bv(memo[node.children[0].node_id] << sh, node.width)
            elif op == ExprOp.BV_LSHR:
                sh = memo[node.children[1].node_id]
                memo[nid] = 0 if sh >= node.width else (memo[node.children[0].node_id] >> sh)
            elif op == ExprOp.BV_ASHR:
                sh = memo[node.children[1].node_id]
                sa = to_signed(memo[node.children[0].node_id], node.width)
                memo[nid] = mask_bv(sa >> min(sh, node.width), node.width)
            elif op == ExprOp.BV_CONCAT:
                lo_w = node.children[1].width
                memo[nid] = (memo[node.children[0].node_id] << lo_w) | memo[node.children[1].node_id]
            elif op == ExprOp.BV_EXTRACT:
                hi, lo = node.payload
                memo[nid] = (memo[node.children[0].node_id] >> lo) & ((1 << (hi - lo + 1)) - 1)
            elif op == ExprOp.BV_ZEXT:
                memo[nid] = memo[node.children[0].node_id]
            elif op == ExprOp.BV_SEXT:
                src_w = node.children[0].width
                memo[nid] = mask_bv(to_signed(memo[node.children[0].node_id], src_w), node.width)
            elif op == ExprOp.BV_ULT:
                memo[nid] = memo[node.children[0].node_id] < memo[node.children[1].node_id]
            elif op == ExprOp.BV_ULE:
                memo[nid] = memo[node.children[0].node_id] <= memo[node.children[1].node_id]
            elif op == ExprOp.BV_SLT:
                w = node.children[0].width
                memo[nid] = to_signed(memo[node.children[0].node_id], w) < to_signed(memo[node.children[1].node_id], w)
            elif op == ExprOp.BV_SLE:
                w = node.children[0].width
                memo[nid] = to_signed(memo[node.children[0].node_id], w) <= to_signed(memo[node.children[1].node_id], w)
            elif op == ExprOp.INT_NEG:
                memo[nid] = -memo[node.children[0].node_id]
            elif op == ExprOp.INT_ADD:
                memo[nid] = memo[node.children[0].node_id] + memo[node.children[1].node_id]
            elif op == ExprOp.INT_SUB:
                memo[nid] = memo[node.children[0].node_id] - memo[node.children[1].node_id]
            elif op == ExprOp.INT_MUL:
                memo[nid] = memo[node.children[0].node_id] * memo[node.children[1].node_id]
            elif op == ExprOp.INT_LT:
                memo[nid] = memo[node.children[0].node_id] < memo[node.children[1].node_id]
            elif op == ExprOp.INT_LE:
                memo[nid] = memo[node.children[0].node_id] <= memo[node.children[1].node_id]
            elif op == ExprOp.SELECT:
                arr_m = memo[node.children[0].node_id]
                idx_v = memo[node.children[1].node_id]
                memo[nid] = arr_m.get(idx_v, arr_m.get("__default__", 0))
            elif op == ExprOp.STORE:
                arr_m = dict(memo[node.children[0].node_id])
                idx_v = memo[node.children[1].node_id]
                val_v = memo[node.children[2].node_id]
                arr_m[idx_v] = val_v
                memo[nid] = arr_m
            else:
                memo[nid] = 0
        return memo[expr.node_id]


__all__ = [
    "BitBlaster",
    "SMTSolver",
    "SatResult",
]
