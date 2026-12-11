"""CDCL SAT Solver and Incremental Polarity-Optimized Tseitin CNF Converter.

Implements from scratch in pure Python:
- Two-watched-literals Boolean Constraint Propagation (BCP)
- VSIDS branching heuristic with binary max-heap and phase saving
- 1-UIP conflict analysis with Sorensson-Biere recursive clause minimization
- Non-chronological backjumping
- LBD (Literal Block Distance) clause tiering (core / mid / local) & garbage collection
- Luby restart schedule
- Scoped incremental push()/pop() via activation literals
- Assumption-based solving (`solve(assumptions=...)`) and exact UNSAT core extraction
- Incremental Plaisted-Greenbaum polarity-optimized Tseitin CNF conversion
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .expr import BOOL_SORT, ExprOp, SymBool, SymExpr, _postorder


class SatStatus(str, Enum):
    SAT = "SAT"
    UNSAT = "UNSAT"
    UNKNOWN = "UNKNOWN"


@dataclass(slots=True)
class Clause:
    """Internal SAT clause with watched literals in lits[0], lits[1]."""

    lits: List[int]
    learnt: bool = False
    lbd: int = 0
    tier: int = 0  # 0 = core (lbd <= 2), 1 = mid (3 <= lbd <= 6), 2 = local (lbd > 6)
    activity: float = 0.0
    deleted: bool = False


def _luby(i: int) -> int:
    """Compute the i-th (1-based) term of the Luby restart sequence."""
    k = 1
    while (1 << k) - 1 < i:
        k += 1
    if i == (1 << k) - 1:
        return 1 << (k - 1)
    return _luby(i - (1 << (k - 1)) + 1)


class _VarHeap:
    """Binary max-heap of unassigned SAT variables ordered by VSIDS activity."""

    def __init__(self, activities: List[float]) -> None:
        self._act = activities
        self._heap: List[int] = []
        self._pos: List[int] = [-1]  # 1-based indexing for variables

    def ensure_var(self, var: int) -> None:
        while len(self._pos) <= var:
            self._pos.append(-1)

    def in_heap(self, var: int) -> bool:
        return var < len(self._pos) and self._pos[var] >= 0

    def insert(self, var: int) -> None:
        self.ensure_var(var)
        if self._pos[var] >= 0:
            return
        idx = len(self._heap)
        self._heap.append(var)
        self._pos[var] = idx
        self._sift_up(idx)

    def update(self, var: int) -> None:
        if self.in_heap(var):
            self._sift_up(self._pos[var])

    def empty(self) -> bool:
        return not self._heap

    def pop_max(self) -> int:
        top = self._heap[0]
        last = self._heap.pop()
        self._pos[top] = -1
        if self._heap:
            self._heap[0] = last
            self._pos[last] = 0
            self._sift_down(0)
        return top

    def _sift_up(self, idx: int) -> None:
        v = self._heap[idx]
        act_v = self._act[v]
        while idx > 0:
            parent = (idx - 1) >> 1
            pv = self._heap[parent]
            if act_v <= self._act[pv]:
                break
            self._heap[idx] = pv
            self._pos[pv] = idx
            idx = parent
        self._heap[idx] = v
        self._pos[v] = idx

    def _sift_down(self, idx: int) -> None:
        n = len(self._heap)
        v = self._heap[idx]
        act_v = self._act[v]
        while True:
            left = (idx << 1) + 1
            if left >= n:
                break
            right = left + 1
            best = right if (right < n and self._act[self._heap[right]] > self._act[self._heap[left]]) else left
            bv = self._heap[best]
            if self._act[bv] <= act_v:
                break
            self._heap[idx] = bv
            self._pos[bv] = idx
            idx = best
        self._heap[idx] = v
        self._pos[v] = idx


class CDCLSatSolver:
    """Incremental CDCL SAT Solver with 2WL, VSIDS, 1-UIP, LBD GC, Luby, and UNSAT cores."""

    def __init__(self) -> None:
        self._num_vars: int = 0
        self._ok: bool = True

        # Variable state (1-indexed; slot 0 unused)
        self._assigns: List[int] = [0]       # 0=unassigned, 1=True, -1=False
        self._level: List[int] = [0]
        self._reason: List[Optional[int]] = [None]
        self._saved_phase: List[bool] = [False]
        self._activity: List[float] = [0.0]
        self._seen: List[int] = [0]
        self._var_heap = _VarHeap(self._activity)

        # Clause DB & 2WL watches (watch index: 2*v for +v, 2*v+1 for -v)
        self._clauses: List[Clause] = []
        self._watches: List[List[int]] = [[], []]
        self._num_learnts: int = 0

        # Search trail
        self._trail: List[int] = []
        self._trail_lim: List[int] = []
        self._qhead: int = 0

        # Heuristic & GC parameters
        self._var_inc: float = 1.0
        self._var_decay: float = 0.95
        self._cla_inc: float = 1.0
        self._cla_decay: float = 0.999
        self._lbd_stamp: List[int] = [0]
        self._lbd_counter: int = 0
        self._conflicts: int = 0
        self._decisions: int = 0
        self._propagations: int = 0
        self._restarts: int = 0
        self._gc_threshold: int = 4096

        # Incremental scoping via activation literals
        self._scope_lits: List[int] = []

        # Last model and UNSAT core
        self._model: Dict[int, bool] = {}
        self._unsat_core: List[int] = []

    # ------------------------------------------------------------------
    # Variable & Scope Management
    # ------------------------------------------------------------------

    @property
    def num_vars(self) -> int:
        return self._num_vars

    @property
    def num_clauses(self) -> int:
        return sum(1 for c in self._clauses if not c.deleted)

    @property
    def decision_level(self) -> int:
        return len(self._trail_lim)

    @property
    def conflicts(self) -> int:
        return self._conflicts

    @property
    def decisions(self) -> int:
        return self._decisions

    @property
    def propagations(self) -> int:
        return self._propagations

    def new_var(self, initial_phase: bool = False, decision_var: bool = True) -> int:
        """Allocate a fresh positive SAT variable ID (1..N)."""
        self._num_vars += 1
        v = self._num_vars
        self._assigns.append(0)
        self._level.append(0)
        self._reason.append(None)
        self._saved_phase.append(initial_phase)
        self._activity.append(0.0)
        self._seen.append(0)
        self._lbd_stamp.append(0)
        self._watches.append([])  # +v
        self._watches.append([])  # -v
        if decision_var:
            self._var_heap.insert(v)
        return v

    def push(self) -> None:
        """Open a new incremental assertion scope."""
        self.cancel_until(0)
        act = self.new_var(initial_phase=True, decision_var=False)
        self._scope_lits.append(act)

    def pop(self) -> None:
        """Close and invalidate the innermost incremental assertion scope."""
        if not self._scope_lits:
            raise IndexError("Cannot pop empty solver scope stack")
        self.cancel_until(0)
        act = self._scope_lits.pop()
        # Falsify the popped scope's activation literal permanently at root level
        self._add_root_unit(-act)

    # ------------------------------------------------------------------
    # Literal Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _lit_idx(lit: int) -> int:
        return (lit << 1) if lit > 0 else ((-lit) << 1) | 1

    def lit_val(self, lit: int) -> int:
        """Return 1 (True), -1 (False), or 0 (Unassigned)."""
        if lit > 0:
            return self._assigns[lit]
        return -self._assigns[-lit]

    def var_val(self, var: int) -> int:
        return self._assigns[var]

    def current_trail(self) -> List[int]:
        return list(self._trail)

    # ------------------------------------------------------------------
    # Clause Addition
    # ------------------------------------------------------------------

    def add_clause(self, lits: Sequence[int]) -> bool:
        """Add a clause to the current scope. Returns False if root conflict occurs."""
        return self._add_clause_impl(lits, scoped=True)

    def add_permanent_clause(self, lits: Sequence[int]) -> bool:
        """Add a globally valid definitional clause independent of push()/pop() scopes."""
        return self._add_clause_impl(lits, scoped=False)

    def _add_clause_impl(self, lits: Sequence[int], scoped: bool) -> bool:
        if not self._ok:
            return False
        self.cancel_until(0)

        cleaned: List[int] = []
        seen_lits: Set[int] = set()
        for lit in lits:
            if lit == 0:
                raise ValueError("SAT literal cannot be 0")
            v = lit if lit > 0 else -lit
            while v > self._num_vars:
                self.new_var()
            if -lit in seen_lits:
                return True  # Tautology
            if lit not in seen_lits:
                val = self.lit_val(lit)
                if val == 1:
                    return True  # Already satisfied at root
                if val == 0:
                    seen_lits.add(lit)
                    cleaned.append(lit)

        if scoped and self._scope_lits:
            # Guard clause with current scope activation literal
            cleaned.append(-self._scope_lits[-1])

        if not cleaned:
            self._ok = False
            return False
        if len(cleaned) == 1:
            return self._add_root_unit(cleaned[0])

        self._attach_clause(cleaned, learnt=False, lbd=0)
        return True

    def _add_root_unit(self, lit: int) -> bool:
        val = self.lit_val(lit)
        if val == -1:
            self._ok = False
            return False
        if val == 0:
            self._enqueue(lit, None)
            if self._propagate() is not None:
                self._ok = False
                return False
        return True

    def _attach_clause(self, lits: List[int], learnt: bool, lbd: int) -> int:
        cid = len(self._clauses)
        if not learnt:
            tier = 0
        elif lbd <= 2:
            tier = 0
        elif lbd <= 6:
            tier = 1
        else:
            tier = 2
        clause = Clause(lits=lits, learnt=learnt, lbd=lbd, tier=tier)
        self._clauses.append(clause)
        if learnt:
            self._num_learnts += 1
        self._watches[self._lit_idx(lits[0])].append(cid)
        self._watches[self._lit_idx(lits[1])].append(cid)
        return cid

    def add_theory_clause(self, lits: Sequence[int]) -> Optional[int]:
        """Add a theory lemma/conflict clause during DPLL(T) search.

        Returns the clause ID if all literals are currently falsified (conflict),
        otherwise propagates if unit or attaches watches and returns None.
        """
        cleaned: List[int] = []
        seen: Set[int] = set()
        for lit in lits:
            v = lit if lit > 0 else -lit
            while v > self._num_vars:
                self.new_var()
            if -lit in seen:
                return None
            if lit not in seen:
                seen.add(lit)
                cleaned.append(lit)

        if not cleaned:
            self._ok = False
            return -1

        # Partition by truth value under current trail
        unassigned: List[int] = []
        falsified: List[int] = []
        for lit in cleaned:
            val = self.lit_val(lit)
            if val == 1:
                # Satisfied, still record as learnt clause if needed
                if len(cleaned) >= 2:
                    self._attach_clause(cleaned, learnt=True, lbd=len(cleaned))
                return None
            if val == 0:
                unassigned.append(lit)
            else:
                falsified.append(lit)

        if len(unassigned) == 0:
            # All falsified -> theory conflict!
            falsified.sort(key=lambda l: self._level[l if l > 0 else -l], reverse=True)
            if len(falsified) == 1:
                self.cancel_until(0)
                self._add_root_unit(falsified[0])
                return -1
            cid = self._attach_clause(falsified, learnt=True, lbd=len(falsified))
            return cid

        if len(unassigned) == 1:
            u = unassigned[0]
            if not falsified:
                self.cancel_until(0)
                self._add_root_unit(u)
                return None
            falsified.sort(key=lambda l: self._level[l if l > 0 else -l], reverse=True)
            ordered = [u] + falsified
            max_false_lvl = self._level[falsified[0] if falsified[0] > 0 else -falsified[0]]
            if self.decision_level > max_false_lvl:
                self.cancel_until(max_false_lvl)
            cid = self._attach_clause(ordered, learnt=True, lbd=len(ordered))
            if self.lit_val(u) == 0:
                self._enqueue(u, cid)
            return None

        ordered = unassigned + falsified
        self._attach_clause(ordered, learnt=True, lbd=len(ordered))
        return None

    # ------------------------------------------------------------------
    # Propagation, Backtracking, and Conflict Analysis
    # ------------------------------------------------------------------

    def _enqueue(self, lit: int, reason_cid: Optional[int]) -> None:
        v = lit if lit > 0 else -lit
        self._assigns[v] = 1 if lit > 0 else -1
        self._level[v] = self.decision_level
        self._reason[v] = reason_cid
        self._trail.append(lit)

    def cancel_until(self, target_level: int) -> None:
        """Undo assignments back to `target_level`."""
        while len(self._trail_lim) > target_level:
            lim = self._trail_lim.pop()
            while len(self._trail) > lim:
                lit = self._trail.pop()
                v = lit if lit > 0 else -lit
                self._saved_phase[v] = self._assigns[v] == 1
                self._assigns[v] = 0
                self._reason[v] = None
                self._var_heap.insert(v)
        self._qhead = len(self._trail)

    def _propagate(self) -> Optional[int]:
        """Run Two-Watched-Literals BCP. Returns conflicting clause ID or None."""
        clauses = self._clauses
        watches = self._watches
        while self._qhead < len(self._trail):
            p = self._trail[self._qhead]
            self._qhead += 1
            self._propagations += 1

            false_lit = -p
            w_idx = self._lit_idx(false_lit)
            w_list = watches[w_idx]
            i = 0
            n = len(w_list)
            kept: List[int] = []
            conflict_cid: Optional[int] = None

            while i < n:
                cid = w_list[i]
                i += 1
                c = clauses[cid]
                if c.deleted:
                    continue
                lits = c.lits
                if lits[0] == false_lit:
                    lits[0], lits[1] = lits[1], lits[0]

                first = lits[0]
                first_val = self.lit_val(first)
                if first_val == 1:
                    kept.append(cid)
                    continue

                # Search for replacement watch in lits[2:]
                found_new = False
                for k in range(2, len(lits)):
                    lk = lits[k]
                    if self.lit_val(lk) != -1:
                        lits[1], lits[k] = lk, false_lit
                        watches[self._lit_idx(lk)].append(cid)
                        found_new = True
                        break
                if found_new:
                    continue

                kept.append(cid)
                if first_val == -1:
                    # Conflict: copy remaining watches and abort propagation
                    conflict_cid = cid
                    while i < n:
                        kept.append(w_list[i])
                        i += 1
                    break
                else:
                    self._enqueue(first, cid)

            watches[w_idx] = kept
            if conflict_cid is not None:
                self._qhead = len(self._trail)
                return conflict_cid
        return None

    def _bump_var(self, var: int) -> None:
        self._activity[var] += self._var_inc
        if self._activity[var] > 1e100:
            scale = 1e-100
            for i in range(1, self._num_vars + 1):
                self._activity[i] *= scale
            self._var_inc *= scale
        self._var_heap.update(var)

    def _bump_clause(self, c: Clause) -> None:
        c.activity += self._cla_inc
        if c.activity > 1e20:
            scale = 1e-20
            for cl in self._clauses:
                if cl.learnt and not cl.deleted:
                    cl.activity *= scale
            self._cla_inc *= scale

    def _decay_activities(self) -> None:
        self._var_inc /= self._var_decay
        self._cla_inc /= self._cla_decay

    def _compute_lbd(self, lits: Sequence[int]) -> int:
        self._lbd_counter += 1
        stamp = self._lbd_counter
        count = 0
        for lit in lits:
            lvl = self._level[lit if lit > 0 else -lit]
            if lvl == 0:
                continue
            while len(self._lbd_stamp) <= lvl:
                self._lbd_stamp.append(0)
            if self._lbd_stamp[lvl] != stamp:
                self._lbd_stamp[lvl] = stamp
                count += 1
        return max(1, count)

    def _lit_redundant(self, lit: int, abstract_levels: int, to_clear: List[int]) -> bool:
        """Sorensson-Biere recursive self-subsuming literal redundancy check."""
        stack: List[int] = [lit]
        top_clear_start = len(to_clear)
        seen = self._seen
        while stack:
            cur = stack.pop()
            v = cur if cur > 0 else -cur
            cid = self._reason[v]
            if cid is None:
                # Decision variable not in learned clause -> cannot eliminate
                for idx in range(top_clear_start, len(to_clear)):
                    seen[to_clear[idx]] = 0
                del to_clear[top_clear_start:]
                return False
            c = self._clauses[cid]
            for k in range(len(c.lits)):
                q = c.lits[k]
                qv = q if q > 0 else -q
                if qv == v:
                    continue
                qlvl = self._level[qv]
                if qlvl == 0 or seen[qv]:
                    continue
                if self._reason[qv] is None or ((1 << (qlvl & 63)) & abstract_levels) == 0:
                    for idx in range(top_clear_start, len(to_clear)):
                        seen[to_clear[idx]] = 0
                    del to_clear[top_clear_start:]
                    return False
                seen[qv] = 1
                to_clear.append(qv)
                stack.append(q)
        return True

    def _analyze_conflict(self, confl_cid: int) -> Tuple[List[int], int, int]:
        """1-UIP conflict analysis with recursive minimization and LBD computation."""
        learnt: List[int] = [0]
        path_c = 0
        p: Optional[int] = None
        cur_level = self.decision_level
        seen = self._seen
        to_clear: List[int] = []
        idx = len(self._trail) - 1

        while True:
            c = self._clauses[confl_cid]
            if c.learnt:
                self._bump_clause(c)
                if c.lbd > 2:
                    new_lbd = self._compute_lbd(c.lits)
                    if new_lbd < c.lbd:
                        c.lbd = new_lbd
                        c.tier = 0 if new_lbd <= 2 else (1 if new_lbd <= 6 else 2)

            for q in c.lits:
                if q == p:
                    continue
                v = q if q > 0 else -q
                if not seen[v] and self._level[v] > 0:
                    self._bump_var(v)
                    seen[v] = 1
                    to_clear.append(v)
                    if self._level[v] >= cur_level:
                        path_c += 1
                    else:
                        learnt.append(q)

            # Walk trail backwards until the next seen literal
            while True:
                p = self._trail[idx]
                idx -= 1
                pv = p if p > 0 else -p
                if seen[pv]:
                    break

            path_c -= 1
            if path_c <= 0:
                learnt[0] = -p
                break
            seen[p if p > 0 else -p] = 0
            next_cid = self._reason[p if p > 0 else -p]
            assert next_cid is not None
            confl_cid = next_cid

        # Recursive clause minimization
        abstract_levels = 0
        for q in learnt:
            ql = self._level[q if q > 0 else -q]
            if ql > 0:
                abstract_levels |= 1 << (ql & 63)

        minimized: List[int] = [learnt[0]]
        for q in learnt[1:]:
            qv = q if q > 0 else -q
            if self._reason[qv] is None or not self._lit_redundant(q, abstract_levels, to_clear):
                minimized.append(q)

        for v in to_clear:
            seen[v] = 0

        # Compute LBD and backtracking level
        lbd = self._compute_lbd(minimized)
        if len(minimized) == 1:
            bt_level = 0
        else:
            max_i = 1
            max_lvl = self._level[minimized[1] if minimized[1] > 0 else -minimized[1]]
            for i in range(2, len(minimized)):
                lvl = self._level[minimized[i] if minimized[i] > 0 else -minimized[i]]
                if lvl > max_lvl:
                    max_lvl = lvl
                    max_i = i
            minimized[1], minimized[max_i] = minimized[max_i], minimized[1]
            bt_level = max_lvl

        return minimized, bt_level, lbd

    def _analyze_final(self, failing_lit: int) -> List[int]:
        """Extract exact UNSAT core assumptions when assumption `failing_lit` is falsified."""
        core: List[int] = [failing_lit]
        if self.decision_level == 0:
            return core

        seen = self._seen
        to_clear: List[int] = []
        fv = failing_lit if failing_lit > 0 else -failing_lit
        seen[fv] = 1
        to_clear.append(fv)

        start = self._trail_lim[0]
        for i in range(len(self._trail) - 1, start - 1, -1):
            q = self._trail[i]
            v = q if q > 0 else -q
            if not seen[v]:
                continue
            cid = self._reason[v]
            if cid is None:
                core.append(q)
            else:
                c = self._clauses[cid]
                for cl in c.lits:
                    cv = cl if cl > 0 else -cl
                    if self._level[cv] > 0 and not seen[cv]:
                        seen[cv] = 1
                        to_clear.append(cv)

        for v in to_clear:
            seen[v] = 0
        core.reverse()
        return core

    def _reduce_learnt_db(self) -> None:
        """Garbage-collect half of inactive local-tier learnt clauses."""
        locked_cids: Set[int] = set()
        for v in range(1, self._num_vars + 1):
            r = self._reason[v]
            if r is not None:
                locked_cids.add(r)

        candidates: List[int] = []
        for cid, c in enumerate(self._clauses):
            if c.learnt and not c.deleted and c.tier == 2 and cid not in locked_cids:
                candidates.append(cid)

        if len(candidates) < 64:
            return
        # Keep clauses with lower LBD and higher activity; delete worst half
        candidates.sort(key=lambda cid: (-self._clauses[cid].lbd, self._clauses[cid].activity))
        to_delete = len(candidates) // 2
        deleted_any = False
        for cid in candidates[:to_delete]:
            self._clauses[cid].deleted = True
            self._num_learnts -= 1
            deleted_any = True

        if deleted_any:
            for w_idx in range(len(self._watches)):
                self._watches[w_idx] = [
                    cid for cid in self._watches[w_idx] if not self._clauses[cid].deleted
                ]

    def _pick_branch_lit(self) -> Optional[int]:
        """Select next unassigned decision literal using VSIDS + saved phase."""
        while not self._var_heap.empty():
            v = self._var_heap.pop_max()
            if self._assigns[v] == 0:
                return v if self._saved_phase[v] else -v
        return None

    # ------------------------------------------------------------------
    # Solve Entrypoint (Pure SAT & DPLL(T) Theory Integration)
    # ------------------------------------------------------------------

    def solve(
        self,
        assumptions: Sequence[int] = (),
        timeout_ms: Optional[int] = None,
        theory_check: Optional[Callable[[bool], Optional[List[int]]]] = None,
    ) -> SatStatus:
        """Solve CNF formula under optional assumption literals and DPLL(T) callback.

        Args:
            assumptions: Literals assumed true for this query (used for UNSAT core).
            timeout_ms: Optional wall-clock timeout in milliseconds.
            theory_check: Optional DPLL(T) callback `(is_final_model: bool) -> Optional[List[int]]`.
                Returns a conflict clause (falsified under current assignment) or None.
                If it mutates clauses via `add_theory_clause`, returning `[]` or conflict
                signals the CDCL loop to resolve/propagate.
        """
        self._unsat_core = []
        self._model = {}
        self.cancel_until(0)

        if not self._ok:
            return SatStatus.UNSAT
        if self._propagate() is not None:
            self._ok = False
            return SatStatus.UNSAT

        # Combine active incremental scope guards with user assumptions
        all_assumptions: List[int] = list(self._scope_lits) + list(assumptions)
        scope_count = len(self._scope_lits)

        for lit in all_assumptions:
            v = lit if lit > 0 else -lit
            while v > self._num_vars:
                self.new_var()

        t_deadline: Optional[float] = None
        if timeout_ms is not None and timeout_ms > 0:
            t_deadline = time.perf_counter() + (timeout_ms / 1000.0)

        restart_idx = 1
        restart_limit = _luby(restart_idx) * 100
        conflicts_since_restart = 0
        check_counter = 0

        while True:
            confl_cid = self._propagate()
            if confl_cid is not None:
                self._conflicts += 1
                conflicts_since_restart += 1
                self._decay_activities()

                if self.decision_level == 0:
                    self._ok = False
                    return SatStatus.UNSAT

                learnt, bt_level, lbd = self._analyze_conflict(confl_cid)
                self.cancel_until(bt_level)
                if len(learnt) == 1:
                    self._enqueue(learnt[0], None)
                else:
                    cid = self._attach_clause(learnt, learnt=True, lbd=lbd)
                    self._enqueue(learnt[0], cid)
                continue

            # DPLL(T) early/partial theory check if provided
            if theory_check is not None:
                th_conflict = theory_check(False)
                if th_conflict is not None:
                    if len(th_conflict) == 0:
                        if self._qhead < len(self._trail):
                            continue
                    else:
                        cid = self.add_theory_clause(th_conflict)
                        if cid == -1:
                            self.cancel_until(0)
                            return SatStatus.UNSAT
                        if cid is not None:
                            self._conflicts += 1
                            conflicts_since_restart += 1
                            if self.decision_level == 0:
                                self.cancel_until(0)
                                return SatStatus.UNSAT
                            learnt, bt_level, lbd = self._analyze_conflict(cid)
                            self.cancel_until(bt_level)
                            if len(learnt) == 1:
                                self._enqueue(learnt[0], None)
                            else:
                                lcid = self._attach_clause(learnt, learnt=True, lbd=lbd)
                                self._enqueue(learnt[0], lcid)
                            continue
                    if self._qhead < len(self._trail):
                        continue

            # Periodic timeout & learnt DB GC check
            check_counter += 1
            if t_deadline is not None and (check_counter & 63) == 0:
                if time.perf_counter() >= t_deadline:
                    self.cancel_until(0)
                    return SatStatus.UNKNOWN

            if self._num_learnts >= self._gc_threshold + len(self._trail):
                self._reduce_learnt_db()
                self._gc_threshold = int(self._gc_threshold * 1.15)

            # Luby restart check
            if conflicts_since_restart >= restart_limit:
                conflicts_since_restart = 0
                restart_idx += 1
                restart_limit = _luby(restart_idx) * 100
                self.cancel_until(0)
                continue

            # Decide next assumption or VSIDS variable
            next_lit: Optional[int] = None
            while self.decision_level < len(all_assumptions):
                assump = all_assumptions[self.decision_level]
                val = self.lit_val(assump)
                if val == -1:
                    # Assumption falsified -> extract core filtering out internal scope lits
                    raw_core = self._analyze_final(assump)
                    scope_set = set(self._scope_lits)
                    user_assump_set = set(assumptions)
                    core_filtered = [l for l in raw_core if l not in scope_set and l in user_assump_set]
                    # Preserve uniqueness in order
                    seen_c: Set[int] = set()
                    dedup_core: List[int] = []
                    for l in core_filtered:
                        if l not in seen_c:
                            seen_c.add(l)
                            dedup_core.append(l)
                    self._unsat_core = dedup_core
                    self.cancel_until(0)
                    return SatStatus.UNSAT
                if val == 1:
                    # Implied already; push empty decision level marker
                    self._trail_lim.append(len(self._trail))
                else:
                    next_lit = assump
                    break

            if next_lit is None:
                next_lit = self._pick_branch_lit()

            if next_lit is None:
                # Full SAT assignment found! Check final theory consistency if DPLL(T).
                if theory_check is not None:
                    th_conflict = theory_check(True)
                    if th_conflict is not None:
                        if len(th_conflict) == 0:
                            continue
                        cid = self.add_theory_clause(th_conflict)
                        if cid == -1:
                            self.cancel_until(0)
                            return SatStatus.UNSAT
                        if cid is not None:
                            self._conflicts += 1
                            if self.decision_level == 0:
                                self.cancel_until(0)
                                return SatStatus.UNSAT
                            learnt, bt_level, lbd = self._analyze_conflict(cid)
                            self.cancel_until(bt_level)
                            if len(learnt) == 1:
                                self._enqueue(learnt[0], None)
                            else:
                                lcid = self._attach_clause(learnt, learnt=True, lbd=lbd)
                                self._enqueue(learnt[0], lcid)
                            continue
                        if self._qhead < len(self._trail) or not self._var_heap.empty():
                            continue

                # Verify all vars assigned (in case theory added variables dynamically)
                if not self._var_heap.empty():
                    nxt = self._pick_branch_lit()
                    if nxt is not None:
                        self._decisions += 1
                        self._trail_lim.append(len(self._trail))
                        self._enqueue(nxt, None)
                        continue

                self._model = {v: (self._assigns[v] == 1) for v in range(1, self._num_vars + 1)}
                self.cancel_until(0)
                return SatStatus.SAT

            self._decisions += 1
            self._trail_lim.append(len(self._trail))
            self._enqueue(next_lit, None)

    def get_model(self) -> Dict[int, bool]:
        return dict(self._model)

    def get_unsat_core(self) -> List[int]:
        return list(self._unsat_core)


# ---------------------------------------------------------------------------
# Polarity-Optimized Incremental Tseitin CNF Converter
# ---------------------------------------------------------------------------


class TseitinConverter:
    """Converts SymBool DAGs into CNF clauses on a CDCLSatSolver with polarity optimization."""

    def __init__(self, solver: CDCLSatSolver) -> None:
        self.solver = solver
        self._node_to_var: Dict[int, int] = {}
        self._var_to_atom: Dict[int, SymExpr] = {}
        self._atom_to_var: Dict[int, int] = {}
        self._encoded_pos: Set[int] = set()
        self._encoded_neg: Set[int] = set()

        # Root true constant variable
        self._true_var = self.solver.new_var(initial_phase=True, decision_var=False)
        self.solver.add_clause([self._true_var])

    @property
    def true_lit(self) -> int:
        return self._true_var

    @property
    def false_lit(self) -> int:
        return -self._true_var

    def var_for_expr(self, expr: SymExpr) -> int:
        """Get or allocate the SAT variable representing boolean `expr`."""
        nid = expr.node_id
        v = self._node_to_var.get(nid)
        if v is not None:
            return v
        if expr.op == ExprOp.BOOL_CONST:
            return self._true_var if expr.payload else -self._true_var
        if expr.op == ExprOp.LNOT:
            return -self.var_for_expr(expr.children[0])

        v = self.solver.new_var()
        self._node_to_var[nid] = v
        if self._is_theory_atom(expr):
            self._var_to_atom[v] = expr
            self._atom_to_var[nid] = v
        return v

    def atom_for_var(self, var: int) -> Optional[SymExpr]:
        return self._var_to_atom.get(var)

    def all_atoms(self) -> Iterable[Tuple[int, SymExpr]]:
        return self._var_to_atom.items()

    @staticmethod
    def _is_theory_atom(expr: SymExpr) -> bool:
        if expr.sort != BOOL_SORT:
            return False
        if expr.op in (
            ExprOp.BV_ULT,
            ExprOp.BV_ULE,
            ExprOp.BV_SLT,
            ExprOp.BV_SLE,
            ExprOp.INT_LT,
            ExprOp.INT_LE,
            ExprOp.UF_APP,
            ExprOp.SELECT,
        ):
            return True
        if expr.op in (ExprOp.EQ, ExprOp.NEQ):
            return expr.children[0].sort != BOOL_SORT
        return False

    def encode(self, expr: SymBool, need_pos: bool = True, need_neg: bool = False) -> int:
        """Encode `expr` with requested polarity needs and return its SAT literal."""
        # Collect work items iteratively to prevent recursion overflow on deep ASTs
        stack: List[Tuple[SymExpr, bool, bool]] = [(expr, need_pos, need_neg)]
        while stack:
            node, npos, nneg = stack.pop()
            nid = node.node_id

            if node.op == ExprOp.BOOL_CONST:
                continue
            if node.op == ExprOp.LNOT:
                stack.append((node.children[0], nneg, npos))
                continue
            if node.op == ExprOp.BOOL_VAR or self._is_theory_atom(node):
                self.var_for_expr(node)
                continue

            do_pos = npos and (nid not in self._encoded_pos)
            do_neg = nneg and (nid not in self._encoded_neg)
            if not do_pos and not do_neg:
                continue

            if do_pos:
                self._encoded_pos.add(nid)
            if do_neg:
                self._encoded_neg.add(nid)

            g = self.var_for_expr(node)
            op = node.op

            if op == ExprOp.LAND:
                child_lits = [self.var_for_expr(c) for c in node.children]
                if do_pos:
                    for cl in child_lits:
                        self.solver.add_permanent_clause([-g, cl])
                if do_neg:
                    self.solver.add_permanent_clause([g] + [-cl for cl in child_lits])
                for c in node.children:
                    stack.append((c, do_pos, do_neg))

            elif op == ExprOp.LOR:
                child_lits = [self.var_for_expr(c) for c in node.children]
                if do_pos:
                    self.solver.add_permanent_clause([-g] + child_lits)
                if do_neg:
                    for cl in child_lits:
                        self.solver.add_permanent_clause([g, -cl])
                for c in node.children:
                    stack.append((c, do_pos, do_neg))

            elif op == ExprOp.IMPLIES:
                a, b = node.children
                la, lb = self.var_for_expr(a), self.var_for_expr(b)
                if do_pos:
                    self.solver.add_permanent_clause([-g, -la, lb])
                if do_neg:
                    self.solver.add_permanent_clause([g, la])
                    self.solver.add_permanent_clause([g, -lb])
                stack.append((a, do_neg, do_pos))
                stack.append((b, do_pos, do_neg))

            elif op == ExprOp.LXOR:
                a, b = node.children
                la, lb = self.var_for_expr(a), self.var_for_expr(b)
                if do_pos:
                    self.solver.add_permanent_clause([-g, -la, -lb])
                    self.solver.add_permanent_clause([-g, la, lb])
                if do_neg:
                    self.solver.add_permanent_clause([g, -la, lb])
                    self.solver.add_permanent_clause([g, la, -lb])
                stack.append((a, True, True))
                stack.append((b, True, True))

            elif op in (ExprOp.IFF, ExprOp.EQ, ExprOp.NEQ):
                # Bool equality / disequality
                a, b = node.children
                la, lb = self.var_for_expr(a), self.var_for_expr(b)
                if op == ExprOp.NEQ:
                    lb = -lb
                if do_pos:
                    self.solver.add_permanent_clause([-g, -la, lb])
                    self.solver.add_permanent_clause([-g, la, -lb])
                if do_neg:
                    self.solver.add_permanent_clause([g, -la, -lb])
                    self.solver.add_permanent_clause([g, la, lb])
                stack.append((a, True, True))
                stack.append((b, True, True))

            elif op == ExprOp.ITE:
                c, t, e = node.children
                lc, lt, le = self.var_for_expr(c), self.var_for_expr(t), self.var_for_expr(e)
                if do_pos:
                    self.solver.add_permanent_clause([-g, -lc, lt])
                    self.solver.add_permanent_clause([-g, lc, le])
                if do_neg:
                    self.solver.add_permanent_clause([g, -lc, -lt])
                    self.solver.add_permanent_clause([g, lc, -le])
                stack.append((c, True, True))
                stack.append((t, do_pos, do_neg))
                stack.append((e, do_pos, do_neg))

        return self.var_for_expr(expr)

    def assert_formula(self, expr: SymBool, guard_lit: Optional[int] = None) -> None:
        """Encode and assert `expr` (optionally guarded by `guard_lit => expr`)."""
        lit = self.encode(expr, need_pos=True, need_neg=False)
        if guard_lit is None:
            self.solver.add_clause([lit])
        else:
            self.solver.add_clause([-guard_lit, lit])

    def eval_in_model(self, expr: SymBool, model: Dict[int, bool]) -> bool:
        """Evaluate a Boolean AST under a SAT variable assignment."""
        memo: Dict[int, bool] = {}
        for node in _postorder((expr,)):
            nid = node.node_id
            op = node.op
            if op == ExprOp.BOOL_CONST:
                memo[nid] = bool(node.payload)
            elif op == ExprOp.LNOT:
                memo[nid] = not memo[node.children[0].node_id]
            elif op == ExprOp.LAND:
                memo[nid] = all(memo[c.node_id] for c in node.children)
            elif op == ExprOp.LOR:
                memo[nid] = any(memo[c.node_id] for c in node.children)
            elif op == ExprOp.IMPLIES:
                memo[nid] = (not memo[node.children[0].node_id]) or memo[node.children[1].node_id]
            elif op == ExprOp.LXOR:
                memo[nid] = memo[node.children[0].node_id] ^ memo[node.children[1].node_id]
            elif op in (ExprOp.IFF, ExprOp.EQ) and node.children[0].sort == BOOL_SORT:
                memo[nid] = memo[node.children[0].node_id] == memo[node.children[1].node_id]
            elif op == ExprOp.NEQ and node.children[0].sort == BOOL_SORT:
                memo[nid] = memo[node.children[0].node_id] != memo[node.children[1].node_id]
            elif op == ExprOp.ITE:
                c_val = memo[node.children[0].node_id]
                memo[nid] = memo[node.children[1].node_id] if c_val else memo[node.children[2].node_id]
            else:
                v = self._node_to_var.get(nid)
                memo[nid] = model.get(v, False) if v is not None else False
        return memo[expr.node_id]


__all__ = [
    "CDCLSatSolver",
    "Clause",
    "SatStatus",
    "TseitinConverter",
]
