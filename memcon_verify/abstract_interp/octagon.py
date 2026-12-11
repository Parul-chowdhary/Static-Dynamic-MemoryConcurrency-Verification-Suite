"""Antoine Mine's Octagon Abstract Domain (+/-x +/- y <= c) over integers.

Implements a 2n x 2n Difference Bound Matrix (DBM) representation with:
- Variable encoding: variable ``k`` maps to ``+x_k`` at ``2k`` and ``-x_k`` at ``2k+1``
- Convention: ``M[i][j] = c`` encodes ``v_i - v_j <= c``
- Exact Z-octagon tight strong closure (Floyd-Warshall + coherency + integer
  even-rounding on unary diagonal pairs + Bagnara tight closure iteration)
- Dynamic variable projection / forgetting, alignment, interval extraction
- Exact invertible & fallback affine assignment transformers
- Relational comparison guard refinement (including ``!=`` tightening when ordered)
- Termination-guaranteed unclosed-LHS widening, threshold widening, and narrowing
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ..frontend.ir import IROpcode
from .interval import (
    DEFAULT_THRESHOLDS,
    NEG_INF,
    POS_INF,
    Bound,
    Interval,
    _b_add,
    _b_mul,
    _b_neg,
    _b_sub,
    is_inf,
    is_neg_inf,
    is_pos_inf,
)
from .lattice import AbstractDomain

Matrix = List[List[Bound]]


def _bar(idx: int) -> int:
    return idx ^ 1


def _empty_matrix(size: int) -> Matrix:
    m: Matrix = [[POS_INF] * size for _ in range(size)]
    for i in range(size):
        m[i][i] = 0
    return m


def _copy_matrix(m: Matrix) -> Matrix:
    return [row[:] for row in m]


def _tight_close(mat: Matrix) -> Optional[Matrix]:
    """Compute exact Z-octagon tight strong closure; return None if infeasible."""
    dim = len(mat)
    if dim == 0:
        return []
    m = _copy_matrix(mat)

    # Enforce initial coherency: M[i][j] = min(M[i][j], M[bar(j)][bar(i)])
    for i in range(dim):
        bi = _bar(i)
        for j in range(dim):
            bj = _bar(j)
            if m[bj][bi] < m[i][j]:
                m[i][j] = m[bj][bi]

    for _round in range(3):
        # 1. Floyd-Warshall shortest paths
        for k in range(dim):
            row_k = m[k]
            for i in range(dim):
                mik = m[i][k]
                if mik == POS_INF:
                    continue
                row_i = m[i]
                for j in range(dim):
                    mkj = row_k[j]
                    if mkj == POS_INF:
                        continue
                    cand = mik + mkj
                    if cand < row_i[j]:
                        row_i[j] = cand
            if m[k][k] < 0:
                return None

        for i in range(dim):
            if m[i][i] < 0:
                return None
            m[i][i] = 0

        # 2. Integer unary tightening: 2*x <= c -> 2*x <= 2*floor(c/2)
        tightened = False
        for i in range(dim):
            bi = _bar(i)
            val = m[i][bi]
            if not is_inf(val):
                even_val = 2 * (int(val) // 2)
                if even_val < val:
                    m[i][bi] = even_val
                    tightened = True
            # Check unary lower+upper contradiction
            other_val = m[bi][i]
            if not is_inf(m[i][bi]) and not is_inf(other_val):
                if m[i][bi] + other_val < 0:
                    return None

        # 3. Strong closure step: v_i - v_j <= (M[i][bar(i)] + M[bar(j)][j]) // 2
        for i in range(dim):
            bi = _bar(i)
            ui = m[i][bi]
            if ui == POS_INF:
                continue
            for j in range(dim):
                if i == j:
                    continue
                bj = _bar(j)
                uj = m[bj][j]
                if uj == POS_INF:
                    continue
                cand = (int(ui) + int(uj)) // 2
                if cand < m[i][j]:
                    m[i][j] = cand
                    tightened = True

        # Re-enforce coherency
        for i in range(dim):
            bi = _bar(i)
            for j in range(dim):
                bj = _bar(j)
                if m[bj][bi] < m[i][j]:
                    m[i][j] = m[bj][bi]

        if not tightened:
            break

    return m


class OctagonDomain(AbstractDomain["OctagonDomain"]):
    """Relational octagon domain (``±x ± y <= c``) backed by a 2n x 2n DBM."""

    __slots__ = ("_vars", "_var_idx", "_matrix", "_closed_cache", "_is_bot", "_max_vars")

    def __init__(
        self,
        variables: Sequence[str] = (),
        matrix: Optional[Matrix] = None,
        *,
        is_bottom: bool = False,
        is_closed: bool = False,
        max_vars: int = 48,
    ) -> None:
        self._max_vars = max_vars
        self._vars: Tuple[str, ...] = tuple(variables)
        self._var_idx: Dict[str, int] = {v: i for i, v in enumerate(self._vars)}
        if is_bottom:
            self._is_bot = True
            self._matrix: Matrix = []
            self._closed_cache: Optional[Matrix] = None
            return

        dim = 2 * len(self._vars)
        if matrix is None:
            self._matrix = _empty_matrix(dim)
            self._closed_cache = self._matrix
            self._is_bot = False
            return

        self._matrix = _copy_matrix(matrix)
        if is_closed:
            self._closed_cache = self._matrix
            self._is_bot = False
        else:
            self._closed_cache = None
            self._is_bot = False

    @classmethod
    def bottom(cls, max_vars: int = 48) -> OctagonDomain:
        return cls((), is_bottom=True, max_vars=max_vars)

    @classmethod
    def top(cls, variables: Sequence[str] = (), max_vars: int = 48) -> OctagonDomain:
        return cls(variables, max_vars=max_vars)

    def _ensure_closed(self) -> Optional[Matrix]:
        if self._is_bot:
            return None
        if self._closed_cache is None:
            closed = _tight_close(self._matrix)
            if closed is None:
                self._is_bot = True
                self._matrix = []
                self._closed_cache = None
                return None
            self._closed_cache = closed
        return self._closed_cache

    def close(self) -> OctagonDomain:
        """Return an equivalent tight-closed OctagonDomain (or Bottom if inconsistent)."""
        if self._is_bot:
            return self
        closed = self._ensure_closed()
        if closed is None:
            return OctagonDomain.bottom(self._max_vars)
        if self._matrix is closed:
            return self
        return OctagonDomain(self._vars, closed, is_closed=True, max_vars=self._max_vars)

    @property
    def variables(self) -> Tuple[str, ...]:
        return self._vars

    def has_var(self, name: str) -> bool:
        return (not self._is_bot) and (name in self._var_idx)

    def is_bottom(self) -> bool:
        if self._is_bot:
            return True
        return self._ensure_closed() is None

    def is_top(self) -> bool:
        if self.is_bottom():
            return False
        closed = self._ensure_closed()
        if closed is None:
            return False
        dim = len(closed)
        for i in range(dim):
            for j in range(dim):
                if i != j and closed[i][j] != POS_INF:
                    return False
        return True

    # ------------------------------------------------------------------
    # Variable Management & Alignment
    # ------------------------------------------------------------------

    def add_var(self, name: str) -> OctagonDomain:
        if self._is_bot or name in self._var_idx:
            return self
        if len(self._vars) >= self._max_vars:
            return self
        return self._expand_to(self._vars + (name,), use_closed=False)

    def ensure_vars(self, names: Iterable[str]) -> OctagonDomain:
        if self._is_bot:
            return self
        missing = [n for n in names if n not in self._var_idx]
        if not missing:
            return self
        avail = max(0, self._max_vars - len(self._vars))
        to_add = tuple(missing[:avail])
        if not to_add:
            return self
        return self._expand_to(self._vars + to_add, use_closed=False)

    def _expand_to(self, target_vars: Tuple[str, ...], *, use_closed: bool) -> OctagonDomain:
        if self._is_bot:
            return self
        if target_vars == self._vars:
            return self.close() if use_closed else self
        src = self._ensure_closed() if use_closed else self._matrix
        if src is None:
            return OctagonDomain.bottom(self._max_vars)

        new_dim = 2 * len(target_vars)
        new_m = _empty_matrix(new_dim)
        # Map old indices into new indices
        idx_map: List[Tuple[int, int]] = []
        for new_k, v in enumerate(target_vars):
            old_k = self._var_idx.get(v)
            if old_k is not None:
                idx_map.append((2 * new_k, 2 * old_k))
                idx_map.append((2 * new_k + 1, 2 * old_k + 1))

        for ni, oi in idx_map:
            row_o = src[oi]
            row_n = new_m[ni]
            for nj, oj in idx_map:
                row_n[nj] = row_o[oj]

        return OctagonDomain(target_vars, new_m, is_closed=use_closed, max_vars=self._max_vars)

    def forget(self, name: str) -> OctagonDomain:
        """Project out ``name`` after closing so all transitive relations are kept."""
        if self._is_bot or name not in self._var_idx:
            return self
        closed = self._ensure_closed()
        if closed is None:
            return OctagonDomain.bottom(self._max_vars)
        drop_k = self._var_idx[name]
        new_vars = tuple(v for v in self._vars if v != name)
        keep_indices: List[int] = []
        for k in range(len(self._vars)):
            if k != drop_k:
                keep_indices.append(2 * k)
                keep_indices.append(2 * k + 1)
        new_dim = len(keep_indices)
        new_m: Matrix = [[closed[r][c] for c in keep_indices] for r in keep_indices]
        return OctagonDomain(new_vars, new_m, is_closed=True, max_vars=self._max_vars)

    def forget_many(self, names: Iterable[str]) -> OctagonDomain:
        if self._is_bot:
            return self
        drop_set = set(names) & set(self._vars)
        if not drop_set:
            return self
        closed = self._ensure_closed()
        if closed is None:
            return OctagonDomain.bottom(self._max_vars)
        new_vars = tuple(v for v in self._vars if v not in drop_set)
        keep_indices: List[int] = []
        for k, v in enumerate(self._vars):
            if v not in drop_set:
                keep_indices.append(2 * k)
                keep_indices.append(2 * k + 1)
        new_m: Matrix = [[closed[r][c] for c in keep_indices] for r in keep_indices]
        return OctagonDomain(new_vars, new_m, is_closed=True, max_vars=self._max_vars)

    def project(self, keep_vars: Iterable[str]) -> OctagonDomain:
        if self._is_bot:
            return self
        keep = set(keep_vars)
        to_drop = [v for v in self._vars if v not in keep]
        return self.forget_many(to_drop)

    # ------------------------------------------------------------------
    # Lattice Operations
    # ------------------------------------------------------------------

    @staticmethod
    def _align_pair(
        a: OctagonDomain, b: OctagonDomain, *, close_a: bool = True, close_b: bool = True
    ) -> Tuple[Tuple[str, ...], Matrix, Matrix]:
        if a._vars == b._vars:
            ma = a._ensure_closed() if close_a else a._matrix
            mb = b._ensure_closed() if close_b else b._matrix
            assert ma is not None and mb is not None
            return (a._vars, ma, mb)
        merged_vars = tuple(dict.fromkeys(a._vars + b._vars))
        ea = a._expand_to(merged_vars, use_closed=close_a)
        eb = b._expand_to(merged_vars, use_closed=close_b)
        ma = ea._ensure_closed() if close_a else ea._matrix
        mb = eb._ensure_closed() if close_b else eb._matrix
        assert ma is not None and mb is not None
        return (merged_vars, ma, mb)

    def leq(self, other: OctagonDomain) -> bool:
        if self.is_bottom():
            return True
        if other.is_bottom():
            return False
        if other.is_top():
            return True
        _, ma, mb = self._align_pair(self, other, close_a=True, close_b=True)
        dim = len(ma)
        for i in range(dim):
            ra, rb = ma[i], mb[i]
            for j in range(dim):
                if ra[j] > rb[j]:
                    return False
        return True

    def join(self, other: OctagonDomain) -> OctagonDomain:
        if self.is_bottom():
            return other
        if other.is_bottom():
            return self
        # Only variables present in BOTH (or constrained in both) survive join;
        # variables absent in either are Top in that branch, so their constraints drop to +inf.
        common_vars = tuple(v for v in self._vars if v in other._var_idx)
        a_proj = self.project(common_vars)
        b_proj = other.project(common_vars)
        ma = a_proj._ensure_closed()
        mb = b_proj._ensure_closed()
        assert ma is not None and mb is not None
        dim = len(ma)
        res = [[max(ma[i][j], mb[i][j]) for j in range(dim)] for i in range(dim)]
        return OctagonDomain(
            common_vars,
            res,
            is_closed=True,
            max_vars=max(self._max_vars, other._max_vars),
        )

    def meet(self, other: OctagonDomain) -> OctagonDomain:
        if self.is_bottom() or other.is_bottom():
            return OctagonDomain.bottom(self._max_vars)
        vars_u, ma, mb = self._align_pair(self, other, close_a=True, close_b=True)
        dim = len(ma)
        res = [[min(ma[i][j], mb[i][j]) for j in range(dim)] for i in range(dim)]
        return OctagonDomain(
            vars_u, res, is_closed=False, max_vars=max(self._max_vars, other._max_vars)
        ).close()

    def widen(self, other: OctagonDomain) -> OctagonDomain:
        return self.widen_with_thresholds(other, thresholds=())

    def widen_with_thresholds(
        self, other: OctagonDomain, thresholds: Sequence[int] = ()
    ) -> OctagonDomain:
        """Miné widening: compares unclosed LHS against closed RHS without closing result."""
        if self.is_bottom():
            return other
        if other.is_bottom():
            return self
        common_vars = tuple(v for v in self._vars if v in other._var_idx)
        a_proj = self if common_vars == self._vars else self.project(common_vars)
        b_proj = other.project(common_vars)
        ma = a_proj._matrix  # Intentionally NOT closed to guarantee convergence!
        mb = b_proj._ensure_closed()
        if mb is None:
            return self
        dim = len(ma)
        w_mat = _empty_matrix(dim)
        sorted_t = sorted(set(thresholds)) if thresholds else []
        for i in range(dim):
            for j in range(dim):
                if i == j:
                    continue
                v1 = ma[i][j]
                v2 = mb[i][j]
                if v2 <= v1:
                    w_mat[i][j] = v1
                elif sorted_t and not is_inf(v2):
                    is_unary = (j == _bar(i))
                    cands = (
                        [2 * t for t in sorted_t if 2 * t >= v2]
                        if is_unary
                        else [t for t in sorted_t if t >= v2]
                    )
                    w_mat[i][j] = cands[0] if cands else POS_INF
                else:
                    w_mat[i][j] = POS_INF
        return OctagonDomain(
            common_vars,
            w_mat,
            is_closed=False,
            max_vars=max(self._max_vars, other._max_vars),
        )

    def narrow(self, other: OctagonDomain) -> OctagonDomain:
        if self.is_bottom() or other.is_bottom():
            return OctagonDomain.bottom(self._max_vars)
        vars_u, ma, mb = self._align_pair(self, other, close_a=False, close_b=True)
        dim = len(ma)
        n_mat = _empty_matrix(dim)
        for i in range(dim):
            for j in range(dim):
                if i == j:
                    continue
                n_mat[i][j] = mb[i][j] if ma[i][j] == POS_INF else ma[i][j]
        return OctagonDomain(
            vars_u, n_mat, is_closed=False, max_vars=max(self._max_vars, other._max_vars)
        ).close()

    def narrow_bounded(self, other: OctagonDomain) -> OctagonDomain:
        if self.is_bottom() or other.is_bottom():
            return OctagonDomain.bottom(self._max_vars)
        vars_u, ma, mb = self._align_pair(self, other, close_a=True, close_b=True)
        dim = len(ma)
        n_mat = [[min(ma[i][j], mb[i][j]) for j in range(dim)] for i in range(dim)]
        return OctagonDomain(
            vars_u, n_mat, is_closed=False, max_vars=max(self._max_vars, other._max_vars)
        ).close()

    # ------------------------------------------------------------------
    # Queries & Interval Extraction
    # ------------------------------------------------------------------

    def extract_interval(self, var: str) -> Interval:
        if self.is_bottom():
            return Interval.bottom()
        k = self._var_idx.get(var)
        if k is None:
            return Interval.top()
        closed = self._ensure_closed()
        assert closed is not None
        p, n = 2 * k, 2 * k + 1
        hi_2 = closed[p][n]
        lo_neg_2 = closed[n][p]
        hi: Bound = POS_INF if is_inf(hi_2) else int(hi_2) // 2
        lo: Bound = NEG_INF if is_inf(lo_neg_2) else -(int(lo_neg_2) // 2)
        return Interval(lo, hi)

    def extract_diff_interval(self, x: str, y: str) -> Interval:
        """Return interval bound on ``x - y``."""
        if self.is_bottom():
            return Interval.bottom()
        if x == y:
            return Interval.const(0)
        kx = self._var_idx.get(x)
        ky = self._var_idx.get(y)
        if kx is None or ky is None:
            return self.extract_interval(x).sub(self.extract_interval(y))
        closed = self._ensure_closed()
        assert closed is not None
        ub = closed[2 * kx][2 * ky]
        lb_neg = closed[2 * ky][2 * kx]
        hi = POS_INF if is_inf(ub) else int(ub)
        lo = NEG_INF if is_inf(lb_neg) else -int(lb_neg)
        return Interval(lo, hi)

    def extract_sum_interval(self, x: str, y: str) -> Interval:
        """Return interval bound on ``x + y``."""
        if self.is_bottom():
            return Interval.bottom()
        kx = self._var_idx.get(x)
        ky = self._var_idx.get(y)
        if kx is None or ky is None:
            return self.extract_interval(x).add(self.extract_interval(y))
        closed = self._ensure_closed()
        assert closed is not None
        ub = closed[2 * kx][2 * ky + 1]
        lb_neg = closed[2 * kx + 1][2 * ky]
        hi = POS_INF if is_inf(ub) else int(ub)
        lo = NEG_INF if is_inf(lb_neg) else -int(lb_neg)
        return Interval(lo, hi)

    def eval_cmp(self, op: IROpcode, x: str, y: str, offset: int = 0) -> Interval:
        """Evaluate relational comparison ``x <op> (y + offset)``."""
        if self.is_bottom():
            return Interval.bottom()
        diff = self.extract_diff_interval(x, y).sub(Interval.const(offset))
        return diff.eval_cmp(op, Interval.const(0))

    # ------------------------------------------------------------------
    # Guard Refinement / Constraints
    # ------------------------------------------------------------------

    def assume_oct_constraint(
        self, a: int, x: str, b: int, y: Optional[str], c: Bound
    ) -> OctagonDomain:
        """Add octagonal constraint ``a*x + b*y <= c`` where ``a, b in {-1, 0, 1}``."""
        if self._is_bot or is_pos_inf(c):
            return self
        if is_neg_inf(c):
            return OctagonDomain.bottom(self._max_vars)
        c_int = int(c)
        need = [x] + ([y] if y is not None else [])
        oct_ext = self.ensure_vars(need)
        if any(v not in oct_ext._var_idx for v in need):
            return oct_ext
        closed = oct_ext._ensure_closed()
        if closed is None:
            return OctagonDomain.bottom(self._max_vars)
        m = _copy_matrix(closed)
        kx = oct_ext._var_idx[x]

        if y is None or b == 0:
            if a == 0:
                return oct_ext if 0 <= c_int else OctagonDomain.bottom(self._max_vars)
            i = 2 * kx if a == 1 else 2 * kx + 1
            j = _bar(i)
            m[i][j] = min(m[i][j], 2 * c_int)
        elif x == y:
            coeff = a + b
            if coeff == 0:
                return oct_ext if 0 <= c_int else OctagonDomain.bottom(self._max_vars)
            if abs(coeff) == 2:
                i = 2 * kx if coeff > 0 else 2 * kx + 1
                j = _bar(i)
                m[i][j] = min(m[i][j], c_int)
        else:
            ky = oct_ext._var_idx[y]
            if a == 0:
                i = 2 * ky if b == 1 else 2 * ky + 1
                m[i][_bar(i)] = min(m[i][_bar(i)], 2 * c_int)
            else:
                # v_i - v_j <= c where v_i = a*x, v_j = -b*y
                i = 2 * kx if a == 1 else 2 * kx + 1
                j = 2 * ky if b == -1 else 2 * ky + 1
                m[i][j] = min(m[i][j], c_int)
                m[_bar(j)][_bar(i)] = min(m[_bar(j)][_bar(i)], c_int)

        return OctagonDomain(oct_ext._vars, m, is_closed=False, max_vars=self._max_vars).close()

    def assume_interval(self, var: str, iv: Interval) -> OctagonDomain:
        if self._is_bot or iv.is_bottom():
            return OctagonDomain.bottom(self._max_vars)
        if iv.is_top():
            return self
        res = self
        if not is_inf(iv.hi):
            res = res.assume_oct_constraint(1, var, 0, None, int(iv.hi))
        if not is_inf(iv.lo):
            res = res.assume_oct_constraint(-1, var, 0, None, -int(iv.lo))
        return res

    def assume_cmp_const(
        self, op: IROpcode, var: str, const_val: int, truth: bool = True
    ) -> OctagonDomain:
        eff_op = op if truth else Interval.negate_cmp_op(op)
        if eff_op == IROpcode.CMP_EQ:
            return self.assume_interval(var, Interval.const(const_val))
        if eff_op == IROpcode.CMP_NE:
            iv = self.extract_interval(var)
            if iv.is_singleton() and iv.lo == const_val:
                return OctagonDomain.bottom(self._max_vars)
            if iv.lo == const_val:
                return self.assume_oct_constraint(-1, var, 0, None, -(const_val + 1))
            if iv.hi == const_val:
                return self.assume_oct_constraint(1, var, 0, None, const_val - 1)
            return self
        if eff_op == IROpcode.CMP_SLT:
            return self.assume_oct_constraint(1, var, 0, None, const_val - 1)
        if eff_op == IROpcode.CMP_SLE:
            return self.assume_oct_constraint(1, var, 0, None, const_val)
        if eff_op == IROpcode.CMP_SGT:
            return self.assume_oct_constraint(-1, var, 0, None, -(const_val + 1))
        if eff_op == IROpcode.CMP_SGE:
            return self.assume_oct_constraint(-1, var, 0, None, -const_val)
        if eff_op in (IROpcode.CMP_ULT, IROpcode.CMP_ULE, IROpcode.CMP_UGT, IROpcode.CMP_UGE):
            iv = self.extract_interval(var)
            if iv.lo >= 0 and const_val >= 0:
                signed_op = {
                    IROpcode.CMP_ULT: IROpcode.CMP_SLT,
                    IROpcode.CMP_ULE: IROpcode.CMP_SLE,
                    IROpcode.CMP_UGT: IROpcode.CMP_SGT,
                    IROpcode.CMP_UGE: IROpcode.CMP_SGE,
                }[eff_op]
                return self.assume_cmp_const(signed_op, var, const_val, truth=True)
            if eff_op in (IROpcode.CMP_ULT, IROpcode.CMP_ULE) and const_val >= 0:
                bound = const_val - 1 if eff_op == IROpcode.CMP_ULT else const_val
                return self.assume_interval(var, Interval(0, bound))
        return self

    def assume_cmp_vars(
        self, op: IROpcode, x: str, y: str, offset: int = 0, truth: bool = True
    ) -> OctagonDomain:
        """Refine octagon under ``x <op> (y + offset)`` == ``truth``."""
        if self._is_bot:
            return self
        if x == y:
            return OctagonDomain.bottom(self._max_vars) if (
                Interval.const(0).eval_cmp(op, Interval.const(offset)) == Interval.boolean(not truth)
            ) else self

        eff_op = op if truth else Interval.negate_cmp_op(op)
        if eff_op == IROpcode.CMP_EQ:
            # x - y <= offset and y - x <= -offset
            r = self.assume_oct_constraint(1, x, -1, y, offset)
            return r.assume_oct_constraint(-1, x, 1, y, -offset)
        if eff_op == IROpcode.CMP_NE:
            diff = self.extract_diff_interval(x, y)
            if diff.is_singleton() and diff.lo == offset:
                return OctagonDomain.bottom(self._max_vars)
            if diff.hi == offset:
                return self.assume_oct_constraint(1, x, -1, y, offset - 1)
            if diff.lo == offset:
                return self.assume_oct_constraint(-1, x, 1, y, -(offset + 1))
            return self
        if eff_op == IROpcode.CMP_SLT:
            return self.assume_oct_constraint(1, x, -1, y, offset - 1)
        if eff_op == IROpcode.CMP_SLE:
            return self.assume_oct_constraint(1, x, -1, y, offset)
        if eff_op == IROpcode.CMP_SGT:
            return self.assume_oct_constraint(-1, x, 1, y, -(offset + 1))
        if eff_op == IROpcode.CMP_SGE:
            return self.assume_oct_constraint(-1, x, 1, y, -offset)
        if eff_op in (IROpcode.CMP_ULT, IROpcode.CMP_ULE, IROpcode.CMP_UGT, IROpcode.CMP_UGE):
            ix = self.extract_interval(x)
            iy = self.extract_interval(y)
            if ix.lo >= 0 and (iy.lo + offset) >= 0:
                signed_op = {
                    IROpcode.CMP_ULT: IROpcode.CMP_SLT,
                    IROpcode.CMP_ULE: IROpcode.CMP_SLE,
                    IROpcode.CMP_UGT: IROpcode.CMP_SGT,
                    IROpcode.CMP_UGE: IROpcode.CMP_SGE,
                }[eff_op]
                return self.assume_cmp_vars(signed_op, x, y, offset=offset, truth=True)
            # If y + offset >= 0 and x <u (y + offset), x must be >= 0 and < y + offset
            if eff_op in (IROpcode.CMP_ULT, IROpcode.CMP_ULE) and (iy.lo + offset) >= 0:
                r = self.assume_interval(x, Interval(0, POS_INF))
                signed_op = IROpcode.CMP_SLT if eff_op == IROpcode.CMP_ULT else IROpcode.CMP_SLE
                return r.assume_cmp_vars(signed_op, x, y, offset=offset, truth=True)
        return self

    # ------------------------------------------------------------------
    # Affine & Non-Relational Assignment Transformers
    # ------------------------------------------------------------------

    def assign_const(self, x: str, c: int) -> OctagonDomain:
        if self._is_bot:
            return self
        return self.forget(x).assume_interval(x, Interval.const(c))

    def assign_interval(self, x: str, iv: Interval) -> OctagonDomain:
        if self._is_bot or iv.is_bottom():
            return OctagonDomain.bottom(self._max_vars)
        res = self.forget(x)
        return res.assume_interval(x, iv)

    def assign_var_plus_const(self, x: str, y: str, c: int = 0) -> OctagonDomain:
        """Exact relational transformer for ``x = y + c`` (invertible when ``x == y``)."""
        if self._is_bot:
            return self
        if x == y:
            if c == 0:
                return self
            if x not in self._var_idx:
                return self
            closed = self._ensure_closed()
            if closed is None:
                return OctagonDomain.bottom(self._max_vars)
            m = _copy_matrix(closed)
            k = self._var_idx[x]
            p, n = 2 * k, 2 * k + 1
            dim = len(m)
            for j in range(dim):
                if j == p or j == n:
                    continue
                m[p][j] = _b_add(m[p][j], c)
                m[j][p] = _b_sub(m[j][p], c)
                m[n][j] = _b_sub(m[n][j], c)
                m[j][n] = _b_add(m[j][n], c)
            m[p][n] = _b_add(m[p][n], 2 * c)
            m[n][p] = _b_sub(m[n][p], 2 * c)
            return OctagonDomain(self._vars, m, is_closed=True, max_vars=self._max_vars)

        res = self.forget(x).ensure_vars((x, y))
        if x not in res._var_idx or y not in res._var_idx:
            return res
        res = res.assume_oct_constraint(1, x, -1, y, c)
        return res.assume_oct_constraint(-1, x, 1, y, -c)

    def assign_neg_var_plus_const(self, x: str, y: str, c: int = 0) -> OctagonDomain:
        """Exact relational transformer for ``x = -y + c`` (invertible when ``x == y``)."""
        if self._is_bot:
            return self
        if x == y:
            if x not in self._var_idx:
                return self
            closed = self._ensure_closed()
            if closed is None:
                return OctagonDomain.bottom(self._max_vars)
            m = _copy_matrix(closed)
            k = self._var_idx[x]
            p, n = 2 * k, 2 * k + 1
            # Swap rows p <-> n and cols p <-> n, then apply += c
            m[p], m[n] = m[n], m[p]
            for row in m:
                row[p], row[n] = row[n], row[p]
            negated = OctagonDomain(self._vars, m, is_closed=True, max_vars=self._max_vars)
            return negated.assign_var_plus_const(x, x, c)

        res = self.forget(x).ensure_vars((x, y))
        if x not in res._var_idx or y not in res._var_idx:
            return res
        res = res.assume_oct_constraint(1, x, 1, y, c)
        return res.assume_oct_constraint(-1, x, -1, y, -c)

    def assign_add_vars(
        self, x: str, y: str, z: str, y_iv: Optional[Interval] = None, z_iv: Optional[Interval] = None
    ) -> OctagonDomain:
        """Relational transformer for ``x = y + z`` using interval fallback for non-invertible cases."""
        if self._is_bot:
            return self
        iy = self.extract_interval(y) if y_iv is None else self.extract_interval(y).meet(y_iv)
        iz = self.extract_interval(z) if z_iv is None else self.extract_interval(z).meet(z_iv)
        if iy.is_bottom() or iz.is_bottom():
            return OctagonDomain.bottom(self._max_vars)

        if iz.is_singleton():
            return self.assign_var_plus_const(x, y, int(iz.lo))
        if iy.is_singleton():
            return self.assign_var_plus_const(x, z, int(iy.lo))

        # Self-update x = x + z where z != x
        if x == y and z != x:
            if x not in self._var_idx:
                return self
            closed = self._ensure_closed()
            if closed is None:
                return OctagonDomain.bottom(self._max_vars)
            m = _copy_matrix(closed)
            k = self._var_idx[x]
            p, n = 2 * k, 2 * k + 1
            dim = len(m)
            for j in range(dim):
                if j == p or j == n:
                    continue
                m[p][j] = _b_add(m[p][j], iz.hi)
                m[j][p] = _b_sub(m[j][p], iz.lo)
                m[n][j] = _b_sub(m[n][j], iz.lo)
                m[j][n] = _b_add(m[j][n], iz.hi)
            m[p][n] = _b_add(m[p][n], _b_mul(2, iz.hi))
            m[n][p] = _b_sub(m[n][p], _b_mul(2, iz.lo))
            return OctagonDomain(self._vars, m, is_closed=False, max_vars=self._max_vars).close()
        if x == z and y != x:
            return self.assign_add_vars(x, z, y, y_iv=iz, z_iv=iy)
        if x == y and x == z:
            return self.assign_interval(x, iy.add(iz))

        res = self.forget(x).ensure_vars((x, y, z))
        res = res.assume_interval(x, iy.add(iz))
        if x in res._var_idx and y in res._var_idx:
            if not is_inf(iz.hi):
                res = res.assume_oct_constraint(1, x, -1, y, int(iz.hi))
            if not is_inf(iz.lo):
                res = res.assume_oct_constraint(-1, x, 1, y, -int(iz.lo))
        if x in res._var_idx and z in res._var_idx:
            if not is_inf(iy.hi):
                res = res.assume_oct_constraint(1, x, -1, z, int(iy.hi))
            if not is_inf(iy.lo):
                res = res.assume_oct_constraint(-1, x, 1, z, -int(iy.lo))
        return res

    def assign_sub_vars(
        self, x: str, y: str, z: str, y_iv: Optional[Interval] = None, z_iv: Optional[Interval] = None
    ) -> OctagonDomain:
        """Relational transformer for ``x = y - z``."""
        if self._is_bot:
            return self
        if y == z:
            return self.assign_const(x, 0)
        iy = self.extract_interval(y) if y_iv is None else self.extract_interval(y).meet(y_iv)
        iz = self.extract_interval(z) if z_iv is None else self.extract_interval(z).meet(z_iv)
        if iy.is_bottom() or iz.is_bottom():
            return OctagonDomain.bottom(self._max_vars)
        if iz.is_singleton():
            return self.assign_var_plus_const(x, y, -int(iz.lo))
        if iy.is_singleton():
            return self.assign_neg_var_plus_const(x, z, int(iy.lo))

        if x == y:
            if x not in self._var_idx:
                return self
            closed = self._ensure_closed()
            if closed is None:
                return OctagonDomain.bottom(self._max_vars)
            m = _copy_matrix(closed)
            k = self._var_idx[x]
            p, n = 2 * k, 2 * k + 1
            dim = len(m)
            for j in range(dim):
                if j == p or j == n:
                    continue
                m[p][j] = _b_sub(m[p][j], iz.lo)
                m[j][p] = _b_add(m[j][p], iz.hi)
                m[n][j] = _b_add(m[n][j], iz.hi)
                m[j][n] = _b_sub(m[j][n], iz.lo)
            m[p][n] = _b_sub(m[p][n], _b_mul(2, iz.lo))
            m[n][p] = _b_add(m[n][p], _b_mul(2, iz.hi))
            return OctagonDomain(self._vars, m, is_closed=False, max_vars=self._max_vars).close()

        res = self.forget(x).ensure_vars((x, y, z))
        res = res.assume_interval(x, iy.sub(iz))
        if x in res._var_idx and y in res._var_idx:
            if not is_inf(iz.lo):
                res = res.assume_oct_constraint(1, x, -1, y, -int(iz.lo))
            if not is_inf(iz.hi):
                res = res.assume_oct_constraint(-1, x, 1, y, int(iz.hi))
        if x in res._var_idx and z in res._var_idx:
            if not is_inf(iy.hi):
                res = res.assume_oct_constraint(1, x, 1, z, int(iy.hi))
            if not is_inf(iy.lo):
                res = res.assume_oct_constraint(-1, x, -1, z, -int(iy.lo))
        return res

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, OctagonDomain):
            return False
        if self.is_bottom() and other.is_bottom():
            return True
        if self.is_bottom() or other.is_bottom():
            return False
        return self.leq(other) and other.leq(self)

    def format_constraints(self) -> List[str]:
        if self.is_bottom():
            return ["Bottom"]
        closed = self._ensure_closed()
        if closed is None:
            return ["Bottom"]
        out: List[str] = []
        n = len(self._vars)
        for i in range(n):
            v = self._vars[i]
            iv = self.extract_interval(v)
            if not iv.is_top():
                out.append(f"{v} in {iv}")
            for j in range(i + 1, n):
                w = self._vars[j]
                d = self.extract_diff_interval(v, w)
                if not d.is_top():
                    out.append(f"{v} - {w} in {d}")
                s = self.extract_sum_interval(v, w)
                if not s.is_top():
                    out.append(f"{v} + {w} in {s}")
        return out

    def __repr__(self) -> str:
        if self.is_bottom():
            return "Octagon(Bottom)"
        c = self.format_constraints()
        if not c:
            return "Octagon(Top)"
        return f"Octagon({', '.join(c[:8])}{'...' if len(c) > 8 else ''})"
