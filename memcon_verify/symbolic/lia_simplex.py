"""Exact Rational & Integer Linear Arithmetic Solver (Dual Simplex + Cuts + B&B).

Implements Dutertre & de Moura's Dual Simplex algorithm for DPLL(T):
- Exact `fractions.Fraction` arithmetic (zero floating-point error)
- Infinitesimal `DeltaRational(r, d)` handling strict inequalities (`<`, `>`)
- Bland's anti-cycling rule for guaranteed termination
- Minimal Farkas-like conflict explanation extraction
- Incremental `push()` / `pop()` via bound-trail restoration
- Integer tightening, Gomory fractional cuts (with cut-reason expansion),
  and Branch-and-Bound for Linear Integer Arithmetic (LIA)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, Iterable, List, Optional, Set, Tuple

from .expr import ExprOp, SymBool, SymExpr, SymInt


@dataclass(frozen=True, order=True, slots=True)
class DeltaRational:
    """Represents `r + d * delta` where `delta > 0` is an infinitesimal."""

    r: Fraction
    d: Fraction = Fraction(0)

    @classmethod
    def from_int(cls, val: int) -> DeltaRational:
        return cls(Fraction(val), Fraction(0))

    @classmethod
    def from_frac(cls, val: Fraction, d: Fraction = Fraction(0)) -> DeltaRational:
        return cls(val, d)

    def __add__(self, other: DeltaRational) -> DeltaRational:
        return DeltaRational(self.r + other.r, self.d + other.d)

    def __sub__(self, other: DeltaRational) -> DeltaRational:
        return DeltaRational(self.r - other.r, self.d - other.d)

    def __neg__(self) -> DeltaRational:
        return DeltaRational(-self.r, -self.d)

    def scale(self, factor: Fraction) -> DeltaRational:
        return DeltaRational(self.r * factor, self.d * factor)

    def is_integer(self) -> bool:
        return self.d == 0 and self.r.denominator == 1

    def floor_int(self) -> int:
        if self.r.denominator == 1:
            return int(self.r) - (1 if self.d < 0 else 0)
        return math.floor(self.r)

    def ceil_int(self) -> int:
        if self.r.denominator == 1:
            return int(self.r) + (1 if self.d > 0 else 0)
        return math.ceil(self.r)


_ZERO_DR = DeltaRational(Fraction(0), Fraction(0))


@dataclass(slots=True)
class _BoundTrailEntry:
    var_id: int
    old_lower: Optional[DeltaRational]
    old_upper: Optional[DeltaRational]
    old_lower_reason: Optional[int]
    old_upper_reason: Optional[int]


def _frac_part(q: Fraction) -> Fraction:
    """Fractional part `q - floor(q)` in [0, 1)."""
    return q - math.floor(q)


class _PivotLimitExceeded(Exception):
    """Internal signal when Simplex pivot budget is reached."""


class LIASimplexSolver:
    """Incremental Dual Simplex + Integer Cutting-Plane / B&B solver."""

    def __init__(self, max_bb_nodes: int = 512, max_cuts_per_node: int = 8) -> None:
        self.max_bb_nodes = max_bb_nodes
        self.max_cuts_per_node = max_cuts_per_node

        # Variable registry
        self._num_vars: int = 0
        self._name_to_id: Dict[str, int] = {}
        self._id_to_name: List[str] = []
        self._is_int: List[bool] = []
        self._is_basic: List[bool] = []
        self._val: List[DeltaRational] = []
        self._lower: List[Optional[DeltaRational]] = []
        self._upper: List[Optional[DeltaRational]] = []
        self._lower_reason: List[Optional[int]] = []
        self._upper_reason: List[Optional[int]] = []

        # Sparse Tableau: rows[basic_var][nonbasic_var] = Fraction
        self._rows: Dict[int, Dict[int, Fraction]] = {}
        self._cols: Dict[int, Set[int]] = {}
        self._slack_cache: Dict[Tuple[Tuple[int, Fraction], ...], int] = {}

        # Incremental push/pop trail
        self._trail: List[_BoundTrailEntry] = []
        self._scope_marks: List[Tuple[int, int, Optional[List[int]]]] = []
        self._pending_conflict: Optional[List[int]] = None

        # Virtual reason IDs (< 0) for Gomory cuts mapping to sets of real reason IDs
        self._virtual_reasons: List[Set[int]] = []

        # Last computed concrete model
        self._last_model: Dict[str, Fraction] = {}

    # ------------------------------------------------------------------
    # Variable & Scope Management
    # ------------------------------------------------------------------

    def get_or_create_var(self, name: str, is_int: bool = True) -> int:
        vid = self._name_to_id.get(name)
        if vid is not None:
            return vid
        return self._alloc_var(name, is_int=is_int, is_basic=False)

    def _alloc_var(self, name: str, is_int: bool, is_basic: bool) -> int:
        vid = self._num_vars
        self._num_vars += 1
        if not is_basic:
            self._name_to_id[name] = vid
        self._id_to_name.append(name)
        self._is_int.append(is_int)
        self._is_basic.append(is_basic)
        self._val.append(_ZERO_DR)
        self._lower.append(None)
        self._upper.append(None)
        self._lower_reason.append(None)
        self._upper_reason.append(None)
        if not is_basic:
            self._cols[vid] = set()
        return vid

    def push(self) -> None:
        """Save current bound state for incremental backtracking."""
        self._scope_marks.append(
            (len(self._trail), len(self._virtual_reasons), self._pending_conflict)
        )

    def pop(self) -> None:
        """Restore bounds to the matching push() checkpoint."""
        if not self._scope_marks:
            raise IndexError("Cannot pop empty LIA scope stack")
        target_trail_len, target_vreason_len, old_confl = self._scope_marks.pop()
        self._pending_conflict = old_confl

        while len(self._trail) > target_trail_len:
            entry = self._trail.pop()
            v = entry.var_id
            self._lower[v] = entry.old_lower
            self._upper[v] = entry.old_upper
            self._lower_reason[v] = entry.old_lower_reason
            self._upper_reason[v] = entry.old_upper_reason

        del self._virtual_reasons[target_vreason_len:]

        # Ensure Invariant 1 & 2 after restoring bounds: clamp non-basics & recompute basics
        for j in range(self._num_vars):
            if not self._is_basic[j]:
                v = self._val[j]
                lo = self._lower[j]
                hi = self._upper[j]
                if lo is not None and v < lo:
                    self._val[j] = lo
                elif hi is not None and v > hi:
                    self._val[j] = hi
        self._recompute_basic_values()

    def _recompute_basic_values(self) -> None:
        for i, row in self._rows.items():
            total = _ZERO_DR
            for j, coeff in row.items():
                if coeff != 0:
                    total = total + self._val[j].scale(coeff)
            self._val[i] = total

    def _record_bound_trail(self, v: int) -> None:
        if self._scope_marks:
            self._trail.append(
                _BoundTrailEntry(
                    var_id=v,
                    old_lower=self._lower[v],
                    old_upper=self._upper[v],
                    old_lower_reason=self._lower_reason[v],
                    old_upper_reason=self._upper_reason[v],
                )
            )

    def _expand_reasons(self, raw: Iterable[Optional[int]]) -> List[int]:
        """Expand negative virtual cut reason IDs into positive input literal IDs."""
        out: List[int] = []
        seen: Set[int] = set()
        stack: List[Optional[int]] = list(raw)
        while stack:
            r = stack.pop()
            if r is None:
                continue
            if r < 0:
                idx = -r - 1
                if 0 <= idx < len(self._virtual_reasons):
                    for sub in self._virtual_reasons[idx]:
                        stack.append(sub)
            elif r not in seen:
                seen.add(r)
                out.append(r)
        return out

    def _new_virtual_reason(self, deps: Iterable[Optional[int]]) -> int:
        expanded = set(self._expand_reasons(deps))
        self._virtual_reasons.append(expanded)
        return -len(self._virtual_reasons)

    # ------------------------------------------------------------------
    # Constraint Ingestion (Raw Linear Forms & SymInt Expressions)
    # ------------------------------------------------------------------

    def add_linear_constraint(
        self,
        coeffs: Dict[int, Fraction],
        op: str,
        rhs: Fraction,
        reason: Optional[int] = None,
    ) -> Optional[List[int]]:
        """Assert `sum(coeffs[v] * x_v) <op> rhs` where op in {'<=', '<', '>=', '>', '=='}.

        Returns None if trivially consistent so far, or a conflict list of reason IDs.
        """
        # Filter zero coefficients
        clean: Dict[int, Fraction] = {v: c for v, c in coeffs.items() if c != 0}
        if not clean:
            # Degenerate 0 <op> rhs
            ok = self._eval_zero_cmp(op, rhs)
            if ok:
                return None
            confl = self._expand_reasons([reason])
            self._pending_conflict = confl
            return confl

        # Normalize strict inequalities on pure integer linear forms
        all_int = all(self._is_int[v] for v in clean)
        if all_int:
            lcm_den = 1
            for c in clean.values():
                lcm_den = math.lcm(lcm_den, c.denominator)
            if rhs.denominator != 1:
                lcm_den = math.lcm(lcm_den, rhs.denominator)
            if lcm_den > 1:
                clean = {v: c * lcm_den for v, c in clean.items()}
                rhs = rhs * lcm_den
            if op == "<":
                op = "<="
                rhs -= 1
            elif op == ">":
                op = ">="
                rhs += 1

        # Single-variable constraint fast path
        if len(clean) == 1:
            v, c = next(iter(clean.items()))
            bound_val = rhs / c
            if c < 0:
                flip = {"<=": ">=", "<": ">", ">=": "<=", ">": "<", "==": "=="}
                op = flip[op]
            confl = self._apply_bound_op(v, op, bound_val, reason)
            if confl is not None:
                self._pending_conflict = confl
            return confl

        # Multi-variable: represent `s = sum(clean[v] * x_v)` as a tableau row
        items = sorted(clean.items())
        if all_int and all(c.denominator == 1 for _, c in items):
            g = 0
            for _, c in items:
                g = math.gcd(g, abs(int(c)))
            scale = Fraction(max(1, g))
        else:
            scale = abs(items[0][1])
        norm_items = tuple((v, c / scale) for v, c in items)
        norm_rhs = rhs / scale
        norm_op = op

        s = self._slack_cache.get(norm_items)
        if s is None:
            s_is_int = all_int and all(c.denominator == 1 for _, c in norm_items)
            s = self._alloc_var(f"__slack_{self._num_vars}", is_int=s_is_int, is_basic=True)
            row: Dict[int, Fraction] = {}
            for v, c in norm_items:
                if self._is_basic[v]:
                    for nb, sub_c in self._rows[v].items():
                        nv = row.get(nb, Fraction(0)) + c * sub_c
                        if nv == 0:
                            row.pop(nb, None)
                        else:
                            row[nb] = nv
                else:
                    nv = row.get(v, Fraction(0)) + c
                    if nv == 0:
                        row.pop(v, None)
                    else:
                        row[v] = nv
            if not row:
                # Linearly dependent combination collapsed to 0
                if self._eval_zero_cmp(norm_op, norm_rhs):
                    return None
                confl = self._expand_reasons([reason])
                self._pending_conflict = confl
                return confl

            self._rows[s] = row
            for nb in row:
                self._cols.setdefault(nb, set()).add(s)
            total = _ZERO_DR
            for nb, c in row.items():
                total = total + self._val[nb].scale(c)
            self._val[s] = total
            self._slack_cache[norm_items] = s

        confl = self._apply_bound_op(s, norm_op, norm_rhs, reason)
        if confl is not None:
            self._pending_conflict = confl
        return confl

    @staticmethod
    def _eval_zero_cmp(op: str, rhs: Fraction) -> bool:
        if op == "<=":
            return Fraction(0) <= rhs
        if op == "<":
            return Fraction(0) < rhs
        if op == ">=":
            return Fraction(0) >= rhs
        if op == ">":
            return Fraction(0) > rhs
        if op == "==":
            return Fraction(0) == rhs
        raise ValueError(f"Unknown comparison op: {op}")

    def _apply_bound_op(
        self, v: int, op: str, rhs: Fraction, reason: Optional[int]
    ) -> Optional[List[int]]:
        if op == "<=":
            return self._assert_upper(v, DeltaRational(rhs, Fraction(0)), reason)
        if op == "<":
            return self._assert_upper(v, DeltaRational(rhs, Fraction(-1)), reason)
        if op == ">=":
            return self._assert_lower(v, DeltaRational(rhs, Fraction(0)), reason)
        if op == ">":
            return self._assert_lower(v, DeltaRational(rhs, Fraction(1)), reason)
        if op == "==":
            dr = DeltaRational(rhs, Fraction(0))
            c1 = self._assert_lower(v, dr, reason)
            if c1 is not None:
                return c1
            return self._assert_upper(v, dr, reason)
        raise ValueError(f"Unknown bound op: {op}")

    def _assert_lower(
        self, v: int, b: DeltaRational, reason: Optional[int]
    ) -> Optional[List[int]]:
        if self._is_int[v]:
            b = DeltaRational.from_int(b.ceil_int())
        hi = self._upper[v]
        if hi is not None and b > hi:
            return self._expand_reasons([reason, self._upper_reason[v]])
        lo = self._lower[v]
        if lo is None or b > lo:
            self._record_bound_trail(v)
            self._lower[v] = b
            self._lower_reason[v] = reason
            if not self._is_basic[v] and self._val[v] < b:
                self._update_nonbasic(v, b)
        return None

    def _assert_upper(
        self, v: int, b: DeltaRational, reason: Optional[int]
    ) -> Optional[List[int]]:
        if self._is_int[v]:
            b = DeltaRational.from_int(b.floor_int())
        lo = self._lower[v]
        if lo is not None and b < lo:
            return self._expand_reasons([reason, self._lower_reason[v]])
        hi = self._upper[v]
        if hi is None or b < hi:
            self._record_bound_trail(v)
            self._upper[v] = b
            self._upper_reason[v] = reason
            if not self._is_basic[v] and self._val[v] > b:
                self._update_nonbasic(v, b)
        return None

    def _update_nonbasic(self, j: int, new_val: DeltaRational) -> None:
        delta = new_val - self._val[j]
        self._val[j] = new_val
        for i in self._cols.get(j, ()):
            self._val[i] = self._val[i] + delta.scale(self._rows[i][j])

    def _pivot(self, basic_i: int, nonbasic_j: int, target_val_i: DeltaRational) -> None:
        row_i = self._rows.pop(basic_i)
        a_ij = row_i[nonbasic_j]
        theta = (target_val_i - self._val[basic_i]).scale(Fraction(1, 1) / a_ij)

        self._val[basic_i] = target_val_i
        self._val[nonbasic_j] = self._val[nonbasic_j] + theta

        for k in row_i:
            self._cols[k].discard(basic_i)

        inv_a = Fraction(1, 1) / a_ij
        new_row_j: Dict[int, Fraction] = {basic_i: inv_a}
        for k, c in row_i.items():
            if k != nonbasic_j:
                new_row_j[k] = -c * inv_a

        self._is_basic[basic_i] = False
        self._is_basic[nonbasic_j] = True
        self._rows[nonbasic_j] = new_row_j
        self._cols.setdefault(basic_i, set())

        # Substitute nonbasic_j out of all other basic rows
        affected_rows = list(self._cols.get(nonbasic_j, ()))
        for r in affected_rows:
            row_r = self._rows[r]
            c_rj = row_r.pop(nonbasic_j)
            self._cols[nonbasic_j].discard(r)
            self._val[r] = self._val[r] + theta.scale(c_rj)
            for k, coeff in new_row_j.items():
                nv = row_r.get(k, Fraction(0)) + c_rj * coeff
                if nv == 0:
                    if k in row_r:
                        del row_r[k]
                        self._cols[k].discard(r)
                else:
                    row_r[k] = nv
                    self._cols.setdefault(k, set()).add(r)

        for k in new_row_j:
            self._cols.setdefault(k, set()).add(nonbasic_j)

    # ------------------------------------------------------------------
    # Rational Dual Simplex Check
    # ------------------------------------------------------------------

    def check_rational(self) -> Optional[List[int]]:
        """Run Dual Simplex over rationals. Returns None if SAT, or conflict reason IDs."""
        basic_ids = sorted(self._rows.keys())
        max_pivots = max(10_000, len(basic_ids) * 200)
        pivots = 0

        while pivots < max_pivots:
            violated_i: Optional[int] = None
            violated_lower = False
            for i in sorted(self._rows.keys()):
                lo = self._lower[i]
                hi = self._upper[i]
                v = self._val[i]
                if lo is not None and v < lo:
                    violated_i = i
                    violated_lower = True
                    break
                if hi is not None and v > hi:
                    violated_i = i
                    violated_lower = False
                    break

            if violated_i is None:
                return None

            row_i = self._rows[violated_i]
            pivot_j: Optional[int] = None

            if violated_lower:
                for j in sorted(row_i.keys()):
                    a_ij = row_i[j]
                    if a_ij > 0 and (self._upper[j] is None or self._val[j] < self._upper[j]):
                        pivot_j = j
                        break
                    if a_ij < 0 and (self._lower[j] is None or self._val[j] > self._lower[j]):
                        pivot_j = j
                        break
                if pivot_j is None:
                    reasons: List[Optional[int]] = [self._lower_reason[violated_i]]
                    for j, a_ij in row_i.items():
                        reasons.append(self._upper_reason[j] if a_ij > 0 else self._lower_reason[j])
                    return self._expand_reasons(reasons)
                target = self._lower[violated_i]
                assert target is not None
                self._pivot(violated_i, pivot_j, target)
            else:
                for j in sorted(row_i.keys()):
                    a_ij = row_i[j]
                    if a_ij > 0 and (self._lower[j] is None or self._val[j] > self._lower[j]):
                        pivot_j = j
                        break
                    if a_ij < 0 and (self._upper[j] is None or self._val[j] < self._upper[j]):
                        pivot_j = j
                        break
                if pivot_j is None:
                    reasons = [self._upper_reason[violated_i]]
                    for j, a_ij in row_i.items():
                        reasons.append(self._lower_reason[j] if a_ij > 0 else self._upper_reason[j])
                    return self._expand_reasons(reasons)
                target = self._upper[violated_i]
                assert target is not None
                self._pivot(violated_i, pivot_j, target)

            pivots += 1

        raise _PivotLimitExceeded()

    # ------------------------------------------------------------------
    # Gomory Cuts & Branch-and-Bound for LIA
    # ------------------------------------------------------------------

    def _try_gomory_cut(self) -> Optional[Tuple[Dict[int, Fraction], str, Fraction, int]]:
        """Generate a valid Gomory fractional cut for a fractional basic integer variable."""
        for i in sorted(self._rows.keys()):
            if not self._is_int[i]:
                continue
            v_i = self._val[i]
            if v_i.d != 0 or v_i.r.denominator == 1:
                continue

            row_i = self._rows[i]
            # Check all non-basic variables in row_i are integer and pegged at finite bounds
            eligible = True
            bound_sides: List[Tuple[int, Fraction, bool, Fraction]] = []  # (j, a_ij, at_lower, bound_r)
            reasons: List[Optional[int]] = []

            for j, a_ij in row_i.items():
                if not self._is_int[j]:
                    eligible = False
                    break
                lo = self._lower[j]
                hi = self._upper[j]
                vj = self._val[j]
                if vj.d != 0:
                    eligible = False
                    break
                if lo is not None and vj == lo:
                    bound_sides.append((j, a_ij, True, lo.r))
                    reasons.append(self._lower_reason[j])
                elif hi is not None and vj == hi:
                    bound_sides.append((j, a_ij, False, hi.r))
                    reasons.append(self._upper_reason[j])
                else:
                    eligible = False
                    break

            if not eligible or not bound_sides:
                continue

            # Write: x_i + sum (-a_ij)(x_j - l_j) + sum (a_ij)(u_j - x_j) = val(x_i)
            f0 = _frac_part(v_i.r)
            if f0 == 0:
                continue

            cut_coeffs: Dict[int, Fraction] = {}
            cut_rhs = f0
            for j, a_ij, at_lower, b_r in bound_sides:
                if at_lower:
                    fj = _frac_part(-a_ij)
                    if fj != 0:
                        # fj * (x_j - b_r) contributes fj * x_j on LHS, + fj * b_r on RHS
                        cut_coeffs[j] = cut_coeffs.get(j, Fraction(0)) + fj
                        cut_rhs += fj * b_r
                else:
                    fj = _frac_part(a_ij)
                    if fj != 0:
                        # fj * (b_r - x_j) contributes -fj * x_j on LHS, - fj * b_r on RHS
                        cut_coeffs[j] = cut_coeffs.get(j, Fraction(0)) - fj
                        cut_rhs -= fj * b_r

            if not cut_coeffs:
                # Purely inconsistent fractional remainder 0 >= f0 > 0
                vreason = self._new_virtual_reason(reasons)
                return ({}, ">=", cut_rhs, vreason)

            vreason = self._new_virtual_reason(reasons)
            return (cut_coeffs, ">=", cut_rhs, vreason)

        return None

    def _find_fractional_int_var(self) -> Optional[int]:
        """Return an original or basic integer variable whose current value is non-integer."""
        for v in range(self._num_vars):
            if self._is_int[v] and not self._val[v].is_integer():
                return v
        return None

    def check_sat(self, integer_mode: bool = True) -> Tuple[Optional[bool], Optional[List[int]]]:
        """Check satisfiability of all asserted linear constraints.

        Returns `(True, None)` if SAT (with model accessible via `get_model()`),
        `(False, conflict_reasons)` if UNSAT, or `(None, None)` if node budget exceeded.
        """
        if self._pending_conflict is not None:
            return (False, list(self._pending_conflict))
        try:
            confl = self.check_rational()
        except _PivotLimitExceeded:
            return (None, None)
        if confl is not None:
            return (False, confl)

        if not integer_mode:
            self._extract_model(integer_mode=False)
            return (True, None)

        bb_nodes = 0
        budget_exceeded = False

        def search() -> Tuple[Optional[bool], Optional[List[int]]]:
            nonlocal bb_nodes, budget_exceeded
            bb_nodes += 1
            if bb_nodes > self.max_bb_nodes:
                budget_exceeded = True
                return (None, None)

            # Try Gomory cuts in current node
            self.push()
            cuts_added = 0
            while cuts_added < self.max_cuts_per_node:
                cut = self._try_gomory_cut()
                if cut is None:
                    break
                coeffs, op, rhs, vreason = cut
                c_confl = self.add_linear_constraint(coeffs, op, rhs, reason=vreason)
                if c_confl is not None:
                    self.pop()
                    return (False, c_confl)
                r_confl = self.check_rational()
                if r_confl is not None:
                    self.pop()
                    return (False, r_confl)
                cuts_added += 1

            frac_v = self._find_fractional_int_var()
            if frac_v is None:
                self._extract_model(integer_mode=True)
                self.pop()
                return (True, None)

            val = self._val[frac_v]
            if val.r.denominator == 1 and val.d != 0:
                if val.d > 0:
                    lo_bound = int(val.r)
                    hi_bound = int(val.r) + 1
                else:
                    lo_bound = int(val.r) - 1
                    hi_bound = int(val.r)
            else:
                lo_bound = val.floor_int()
                hi_bound = lo_bound + 1

            # Branch 1: v <= lo_bound
            self.push()
            c1 = self._assert_upper(frac_v, DeltaRational.from_int(lo_bound), None)
            if c1 is None:
                c1 = self.check_rational()
            if c1 is None:
                ok1, res1 = search()
                if ok1 is True:
                    self.pop()
                    self.pop()
                    return (True, None)
                if ok1 is None:
                    self.pop()
                    self.pop()
                    return (None, None)
                c1 = res1
            self.pop()

            # Branch 2: v >= hi_bound
            self.push()
            c2 = self._assert_lower(frac_v, DeltaRational.from_int(hi_bound), None)
            if c2 is None:
                c2 = self.check_rational()
            if c2 is None:
                ok2, res2 = search()
                if ok2 is True:
                    self.pop()
                    self.pop()
                    return (True, None)
                if ok2 is None:
                    self.pop()
                    self.pop()
                    return (None, None)
                c2 = res2
            self.pop()

            self.pop()
            if c1 is None or c2 is None:
                return (None, None) if budget_exceeded else (False, [])
            merged = list(dict.fromkeys(c1 + c2))
            return (False, merged)

        return search()

    def _extract_model(self, integer_mode: bool) -> None:
        if integer_mode:
            self._last_model = {
                name: self._val[vid].r
                for name, vid in self._name_to_id.items()
            }
            return

        # Choose a small enough epsilon > 0 to realize all DeltaRational infinitesimals
        eps = Fraction(1, 2)
        for v in range(self._num_vars):
            val = self._val[v]
            for b, is_lo in ((self._lower[v], True), (self._upper[v], False)):
                if b is None:
                    continue
                if is_lo and b.r == val.r and val.d > b.d:
                    continue
                if is_lo and val.r > b.r and val.d < b.d:
                    ratio = (val.r - b.r) / (b.d - val.d)
                    if ratio / 2 < eps:
                        eps = ratio / 2
                if not is_lo and val.r < b.r and val.d > b.d:
                    ratio = (b.r - val.r) / (val.d - b.d)
                    if ratio / 2 < eps:
                        eps = ratio / 2

        self._last_model = {
            name: self._val[vid].r + self._val[vid].d * eps
            for name, vid in self._name_to_id.items()
        }

    def get_model(self) -> Dict[str, int | Fraction]:
        """Return variable values from the last SAT check."""
        out: Dict[str, int | Fraction] = {}
        for name, val in self._last_model.items():
            if val.denominator == 1:
                out[name] = int(val)
            else:
                out[name] = val
        return out

    # ------------------------------------------------------------------
    # SymInt AST Linearizer
    # ------------------------------------------------------------------

    def linearize_sym_int(self, expr: SymInt) -> Tuple[Dict[int, Fraction], Fraction]:
        """Convert a linear SymInt expression into `(coeffs, constant_offset)`."""
        memo: Dict[int, Tuple[Dict[int, Fraction], Fraction]] = {}

        def eval_node(node: SymExpr) -> Tuple[Dict[int, Fraction], Fraction]:
            nid = node.node_id
            if nid in memo:
                return memo[nid]
            op = node.op
            if op == ExprOp.INT_CONST:
                res = ({}, Fraction(int(node.payload)))
            elif op == ExprOp.INT_VAR:
                vid = self.get_or_create_var(str(node.payload), is_int=True)
                res = ({vid: Fraction(1)}, Fraction(0))
            elif op == ExprOp.INT_NEG:
                c, k = eval_node(node.children[0])
                res = ({v: -coeff for v, coeff in c.items()}, -k)
            elif op == ExprOp.INT_ADD:
                c1, k1 = eval_node(node.children[0])
                c2, k2 = eval_node(node.children[1])
                merged = dict(c1)
                for v, coeff in c2.items():
                    nv = merged.get(v, Fraction(0)) + coeff
                    if nv == 0:
                        merged.pop(v, None)
                    else:
                        merged[v] = nv
                res = (merged, k1 + k2)
            elif op == ExprOp.INT_SUB:
                c1, k1 = eval_node(node.children[0])
                c2, k2 = eval_node(node.children[1])
                merged = dict(c1)
                for v, coeff in c2.items():
                    nv = merged.get(v, Fraction(0)) - coeff
                    if nv == 0:
                        merged.pop(v, None)
                    else:
                        merged[v] = nv
                res = (merged, k1 - k2)
            elif op == ExprOp.INT_MUL:
                c1, k1 = eval_node(node.children[0])
                c2, k2 = eval_node(node.children[1])
                if not c1:
                    res = ({v: coeff * k1 for v, coeff in c2.items() if coeff * k1 != 0}, k1 * k2)
                elif not c2:
                    res = ({v: coeff * k2 for v, coeff in c1.items() if coeff * k2 != 0}, k1 * k2)
                else:
                    # Non-linear term fallback: abstract product as a fresh variable
                    sym_name = f"__nl_mul_{nid}"
                    vid = self.get_or_create_var(sym_name, is_int=True)
                    res = ({vid: Fraction(1)}, Fraction(0))
            else:
                # Theory term (e.g. select / uf_app of IntSort): treat as linear leaf variable
                vid = self.get_or_create_var(f"__lia_term_{nid}", is_int=True)
                res = ({vid: Fraction(1)}, Fraction(0))
            memo[nid] = res
            return res

        return eval_node(expr)

    def assert_sym_atom(self, atom: SymBool, truth: bool, reason: int) -> Optional[List[int]]:
        """Assert a SymBool LIA comparison (`int_lt`, `int_le`, `eq`, `neq`) with polarity `truth`."""
        op = atom.op
        if op == ExprOp.INT_LT:
            lhs, rhs = atom.children
            cmp_op = "<" if truth else ">="
        elif op == ExprOp.INT_LE:
            lhs, rhs = atom.children
            cmp_op = "<=" if truth else ">"
        elif op == ExprOp.EQ and isinstance(atom.children[0], SymInt):
            if not truth:
                return None  # Handled via disjunction (lhs < rhs) | (lhs > rhs) in SMT layer
            lhs, rhs = atom.children
            cmp_op = "=="
        elif op == ExprOp.NEQ and isinstance(atom.children[0], SymInt):
            if truth:
                return None  # Handled via disjunction in SMT layer
            lhs, rhs = atom.children
            cmp_op = "=="
        else:
            return None

        c1, k1 = self.linearize_sym_int(lhs)  # type: ignore[arg-type]
        c2, k2 = self.linearize_sym_int(rhs)  # type: ignore[arg-type]
        diff = dict(c1)
        for v, coeff in c2.items():
            nv = diff.get(v, Fraction(0)) - coeff
            if nv == 0:
                diff.pop(v, None)
            else:
                diff[v] = nv
        return self.add_linear_constraint(diff, cmp_op, k2 - k1, reason=reason)


__all__ = [
    "DeltaRational",
    "LIASimplexSolver",
]
