"""Comprehensive unit and integration tests for Expr AST, CDCL SAT, LIA Simplex, UF/Arrays, and DPLL(T) SMT."""

from __future__ import annotations

import unittest
from fractions import Fraction

from memcon_verify.symbolic.expr import (
    BOOL_SORT,
    INT_SORT,
    TRUE,
    FALSE,
    array_var,
    bool_const,
    bool_var,
    bv_add,
    bv_and,
    bv_ashr,
    bv_concat,
    bv_const,
    bv_extract,
    bv_lshr,
    bv_mul,
    bv_neg,
    bv_not,
    bv_or,
    bv_sdiv,
    bv_sext,
    bv_sge,
    bv_sgt,
    bv_shl,
    bv_sle,
    bv_slt,
    bv_sort,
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
    const_array,
    eq,
    expr_size,
    free_vars,
    implies,
    int_add,
    int_const,
    int_ge,
    int_gt,
    int_le,
    int_lt,
    int_mul,
    int_sub,
    int_var,
    ite,
    land,
    lnot,
    lor,
    lxor,
    neq,
    select,
    store,
    substitute,
    to_signed,
    uf_app,
)
from memcon_verify.symbolic.lia_simplex import DeltaRational, LIASimplexSolver
from memcon_verify.symbolic.sat_solver import CDCLSatSolver, SatStatus, TseitinConverter
from memcon_verify.symbolic.smt_solver import SMTSolver, SatResult
from memcon_verify.symbolic.uf_array import CongruenceClosure, UFArraySolver


class TestSymbolicExpr(unittest.TestCase):
    def test_hash_consing_and_constant_folding(self) -> None:
        x = bv_var("x", 32)
        y = bv_var("y", 32)
        e1 = bv_add(x, bv_const(5, 32))
        e2 = bv_add(bv_const(5, 32), x)
        self.assertIs(e1, e2)
        self.assertEqual(hash(e1), hash(e2))

        # (x + 3) - 3 -> x, (x + y) - y -> x
        self.assertIs(bv_sub(bv_add(x, 3), 3), x)
        self.assertIs(bv_sub(bv_add(x, y), y), x)
        self.assertIs(bv_xor(x, x), bv_const(0, 32))
        self.assertIs(bv_and(x, bv_not(x)), bv_const(0, 32))
        self.assertIs(bv_or(x, bv_not(x)), bv_const(0xFFFFFFFF, 32))

        # Signed division/remainder C99 truncation toward zero
        c_neg7 = bv_const(-7, 32)
        c_2 = bv_const(2, 32)
        self.assertEqual(bv_sdiv(c_neg7, c_2).signed_value, -3)
        self.assertEqual(bv_srem(c_neg7, c_2).signed_value, -1)
        self.assertEqual(bv_udiv(bv_const(15, 8), bv_const(4, 8)).bv_value, 3)
        self.assertEqual(bv_urem(bv_const(15, 8), bv_const(4, 8)).bv_value, 3)

    def test_concat_extract_ext_and_substitution(self) -> None:
        a = bv_var("a", 8)
        b = bv_var("b", 8)
        cat = bv_concat(a, b)
        self.assertEqual(cat.width, 16)
        self.assertIs(bv_extract(cat, 15, 8), a)
        self.assertIs(bv_extract(cat, 7, 0), b)

        s8 = bv_const(-5, 8)
        self.assertEqual(bv_sext(s8, 32).signed_value, -5)
        self.assertEqual(bv_zext(s8, 32).bv_value, 0xFB)

        x = bv_var("x", 32)
        y = bv_var("y", 32)
        expr = land(bv_slt(bv_add(x, 1), y), eq(bv_and(x, 0xFF), 4))
        self.assertEqual(free_vars(expr), {x, y})
        sub = substitute(expr, {x: bv_const(4, 32)})
        self.assertEqual(free_vars(sub), {y})
        self.assertGreaterEqual(expr_size(expr), 5)

    def test_bool_and_array_simplifications(self) -> None:
        p = bool_var("p")
        q = bool_var("q")
        self.assertIs(land(p, lnot(p)), FALSE)
        self.assertIs(lor(p, lnot(p)), TRUE)
        self.assertIs(implies(FALSE, q), TRUE)
        self.assertIs(ite(TRUE, p, q), p)
        self.assertIs(ite(p, TRUE, FALSE), p)
        self.assertIs(ite(p, FALSE, TRUE), lnot(p))

        arr = array_var("mem", bv_sort(32), bv_sort(8))
        arr2 = store(store(arr, 10, 0xAA), 10, 0xBB)
        self.assertEqual(select(arr2, 10).bv_value, 0xBB)
        ca = const_array(bv_sort(32), bv_const(0, 8))
        self.assertEqual(select(ca, bv_var("idx", 32)).bv_value, 0)


class TestCDCLSatSolver(unittest.TestCase):
    def test_3sat_and_model_verification(self) -> None:
        solver = CDCLSatSolver()
        v = [solver.new_var() for _ in range(5)]
        clauses = [
            [v[0], v[1], v[2]],
            [-v[0], v[2], v[3]],
            [-v[1], -v[2], v[4]],
            [v[0], -v[3], -v[4]],
            [-v[0], v[1], -v[4]],
            [v[2], v[3], v[4]],
            [-v[1], v[3], -v[4]],
        ]
        for cl in clauses:
            solver.add_clause(cl)
        self.assertEqual(solver.solve(), SatStatus.SAT)
        model = solver.get_model()
        for cl in clauses:
            self.assertTrue(
                any((model[lit] if lit > 0 else not model[-lit]) for lit in cl),
                f"Clause {cl} unsatisfied by {model}",
            )

    def test_pigeonhole_unsat(self) -> None:
        # PHP(4, 3): 4 pigeons into 3 holes -> UNSAT
        solver = CDCLSatSolver()
        pigeons, holes = 4, 3
        p_vars = [[solver.new_var() for _ in range(holes)] for _ in range(pigeons)]
        # Every pigeon in at least one hole
        for i in range(pigeons):
            solver.add_clause([p_vars[i][j] for j in range(holes)])
        # At most one pigeon per hole
        for j in range(holes):
            for i1 in range(pigeons):
                for i2 in range(i1 + 1, pigeons):
                    solver.add_clause([-p_vars[i1][j], -p_vars[i2][j]])
        self.assertEqual(solver.solve(), SatStatus.UNSAT)

    def test_k5_4_coloring_unsat_and_k4_4_coloring_sat(self) -> None:
        def build_graph_coloring(n_nodes: int, edges: list[tuple[int, int]], k: int) -> CDCLSatSolver:
            s = CDCLSatSolver()
            c = [[s.new_var() for _ in range(k)] for _ in range(n_nodes)]
            for u in range(n_nodes):
                s.add_clause(c[u])
                for c1 in range(k):
                    for c2 in range(c1 + 1, k):
                        s.add_clause([-c[u][c1], -c[u][c2]])
            for u, v in edges:
                for col in range(k):
                    s.add_clause([-c[u][col], -c[v][col]])
            return s

        k5_edges = [(i, j) for i in range(5) for j in range(i + 1, 5)]
        self.assertEqual(build_graph_coloring(5, k5_edges, 4).solve(), SatStatus.UNSAT)
        k4_edges = [(i, j) for i in range(4) for j in range(i + 1, 4)]
        self.assertEqual(build_graph_coloring(4, k4_edges, 4).solve(), SatStatus.SAT)

    def test_incremental_push_pop_and_unsat_core(self) -> None:
        solver = CDCLSatSolver()
        a = solver.new_var()
        b = solver.new_var()
        c = solver.new_var()
        d = solver.new_var()

        solver.add_clause([-a, b])
        solver.add_clause([-b, -c])

        # Solve with assumptions [a, c, d]: core should exclude d
        self.assertEqual(solver.solve(assumptions=[a, c, d]), SatStatus.UNSAT)
        core = set(solver.get_unsat_core())
        self.assertEqual(core, {a, c})

        # Incremental push/pop
        solver.push()
        solver.add_clause([a])
        solver.add_clause([c])
        self.assertEqual(solver.solve(), SatStatus.UNSAT)
        solver.pop()

        # After pop, formula must be SAT again
        self.assertEqual(solver.solve(assumptions=[a, d]), SatStatus.SAT)
        self.assertTrue(solver.get_model()[b])

    def test_n_queens_sat_and_php54_unsat(self) -> None:
        # 6-Queens SAT
        n = 6
        sat = CDCLSatSolver()
        q = [[sat.new_var() for _ in range(n)] for _ in range(n)]
        for r in range(n):
            sat.add_clause(q[r])
            for c1 in range(n):
                for c2 in range(c1 + 1, n):
                    sat.add_clause([-q[r][c1], -q[r][c2]])
        for c in range(n):
            for r1 in range(n):
                for r2 in range(r1 + 1, n):
                    sat.add_clause([-q[r1][c], -q[r2][c]])
        for r1 in range(n):
            for c1 in range(n):
                for r2 in range(r1 + 1, n):
                    dr = r2 - r1
                    if c1 + dr < n:
                        sat.add_clause([-q[r1][c1], -q[r2][c1 + dr]])
                    if c1 - dr >= 0:
                        sat.add_clause([-q[r1][c1], -q[r2][c1 - dr]])
        self.assertEqual(sat.solve(), SatStatus.SAT)
        m = sat.get_model()
        queens = [(r, c) for r in range(n) for c in range(n) if m[q[r][c]]]
        self.assertEqual(len(queens), n)
        self.assertEqual(len({c for _, c in queens}), n)

        # PHP(5, 4) UNSAT
        php = CDCLSatSolver()
        pv = [[php.new_var() for _ in range(4)] for _ in range(5)]
        for i in range(5):
            php.add_clause(pv[i])
        for j in range(4):
            for i1 in range(5):
                for i2 in range(i1 + 1, 5):
                    php.add_clause([-pv[i1][j], -pv[i2][j]])
        self.assertEqual(php.solve(), SatStatus.UNSAT)

    def test_tseitin_polarity_encoding(self) -> None:
        sat = CDCLSatSolver()
        ts = TseitinConverter(sat)
        a, b, c = bool_var("a"), bool_var("b"), bool_var("c")
        f = land(implies(a, b), lor(lnot(b), c), lnot(land(a, lnot(c))))
        ts.assert_formula(f)
        self.assertEqual(sat.solve(), SatStatus.SAT)
        model = sat.get_model()
        self.assertTrue(ts.eval_in_model(f, model))


class TestLIASimplexSolver(unittest.TestCase):
    def test_rational_strict_inequalities_and_explanation(self) -> None:
        lia = LIASimplexSolver()
        x = lia.get_or_create_var("x", is_int=False)
        y = lia.get_or_create_var("y", is_int=False)

        # x + y <= 10, x > 5, y >= 5 -> infeasible (x + y > 10)
        self.assertIsNone(lia.add_linear_constraint({x: Fraction(1), y: Fraction(1)}, "<=", Fraction(10), reason=1))
        self.assertIsNone(lia.add_linear_constraint({x: Fraction(1)}, ">", Fraction(5), reason=2))
        self.assertIsNone(lia.add_linear_constraint({y: Fraction(1)}, ">=", Fraction(5), reason=3))
        ok, confl = lia.check_sat(integer_mode=False)
        self.assertFalse(ok)
        self.assertEqual(set(confl or []), {1, 2, 3})

    def test_integer_gomory_cut_and_branch_and_bound(self) -> None:
        # 2x + 2y == 5 has rational solutions, NO integer solutions!
        lia = LIASimplexSolver()
        x = lia.get_or_create_var("x", is_int=True)
        y = lia.get_or_create_var("y", is_int=True)
        lia.add_linear_constraint({x: Fraction(1)}, ">=", Fraction(0), reason=1)
        lia.add_linear_constraint({y: Fraction(1)}, ">=", Fraction(0), reason=2)
        lia.add_linear_constraint({x: Fraction(2), y: Fraction(2)}, "==", Fraction(5), reason=3)
        ok, confl = lia.check_sat(integer_mode=True)
        self.assertFalse(ok)
        self.assertTrue(confl)

        # Feasible MIP requiring B&B: 2x + 3y <= 7, 2x + 3y >= 7, x >= 0, y >= 0 -> (x=2, y=1)
        lia2 = LIASimplexSolver()
        x2 = lia2.get_or_create_var("x", is_int=True)
        y2 = lia2.get_or_create_var("y", is_int=True)
        lia2.add_linear_constraint({x2: Fraction(1)}, ">=", Fraction(0), reason=10)
        lia2.add_linear_constraint({y2: Fraction(1)}, ">=", Fraction(0), reason=11)
        lia2.add_linear_constraint({x2: Fraction(2), y2: Fraction(3)}, "==", Fraction(7), reason=12)
        ok2, _ = lia2.check_sat(integer_mode=True)
        self.assertTrue(ok2)
        m = lia2.get_model()
        self.assertEqual(2 * m["x"] + 3 * m["y"], 7)
        self.assertIsInstance(m["x"], int)
        self.assertIsInstance(m["y"], int)

    def test_incremental_push_pop(self) -> None:
        lia = LIASimplexSolver()
        x = lia.get_or_create_var("x", is_int=True)
        lia.add_linear_constraint({x: Fraction(1)}, ">=", Fraction(0), reason=1)
        lia.add_linear_constraint({x: Fraction(1)}, "<=", Fraction(10), reason=2)

        lia.push()
        lia.add_linear_constraint({x: Fraction(1)}, ">=", Fraction(11), reason=3)
        ok, confl = lia.check_sat(integer_mode=True)
        self.assertFalse(ok)
        self.assertEqual(set(confl or []), {2, 3})
        lia.pop()

        ok2, _ = lia.check_sat(integer_mode=True)
        self.assertTrue(ok2)


class TestUFAndArraySolver(unittest.TestCase):
    def test_congruence_closure_explanation_and_push_pop(self) -> None:
        cc = CongruenceClosure()
        s = bv_sort(32)
        a, b, c = bv_var("a", 32), bv_var("b", 32), bv_var("c", 32)
        fa = uf_app("f", [a], s)
        fb = uf_app("f", [b], s)
        gfa = uf_app("g", [fa], s)
        gc = uf_app("g", [c], s)

        self.assertIsNone(cc.add_equality(a, b, reason_lit=1))
        self.assertIsNone(cc.add_equality(fb, c, reason_lit=2))
        cc.add_term(gfa)
        cc.add_term(gc)

        cc.push()
        confl = cc.add_disequality(gfa, gc, reason_lit=3)
        self.assertIsNotNone(confl)
        self.assertEqual(set(confl or []), {1, 2, 3})
        cc.pop()

        # After pop, disequality was retracted; congruence a == b => f(a) == f(b) == c still holds
        self.assertTrue(cc.are_equal(gfa, gc))
        self.assertIsNone(cc.check_disequalities())


class TestCombinedSMTSolver(unittest.TestCase):
    def test_bv_overflow_bitmasks_and_shifts(self) -> None:
        smt = SMTSolver()
        x = bv_var("x", 16)
        y = bv_var("y", 16)
        # Unsigned overflow: x + y < x with x >= 100, y >= 100
        smt.add(bv_uge(x, 100), "c1")
        smt.add(bv_uge(y, 100), "c2")
        smt.add(bv_ult(bv_add(x, y), x), "overflow")
        self.assertEqual(smt.check_sat(), SatResult.SAT)
        m = smt.get_model()
        xv, yv = m["x"], m["y"]
        self.assertGreaterEqual(xv, 100)
        self.assertGreaterEqual(yv, 100)
        self.assertLess((xv + yv) & 0xFFFF, xv)

        # Bitmask + shift puzzle
        smt2 = SMTSolver()
        z = bv_var("z", 32)
        smt2.add(eq(bv_and(z, 0xFF), 0xA5))
        smt2.add(eq(bv_and(bv_lshr(z, 8), 0xFF), 0x3C))
        smt2.add(bv_ult(z, 0x10000))
        self.assertEqual(smt2.check_sat(), SatResult.SAT)
        self.assertEqual(smt2.get_model()["z"], 0x3CA5)

    def test_bv_division_and_remainder(self) -> None:
        smt = SMTSolver()
        a = bv_var("a", 8)
        b = bv_var("b", 8)
        smt.add(bv_ugt(b, 2))
        smt.add(bv_ult(b, 10))
        smt.add(eq(bv_udiv(a, b), 7))
        smt.add(eq(bv_urem(a, b), 2))
        self.assertEqual(smt.check_sat(), SatResult.SAT)
        m = smt.get_model()
        self.assertEqual(m["a"] // m["b"], 7)
        self.assertEqual(m["a"] % m["b"], 2)

        # Signed division with negative dividend
        smt_s = SMTSolver()
        sa = bv_var("sa", 8)
        smt_s.add(bv_slt(sa, 0))
        smt_s.add(eq(bv_sdiv(sa, bv_const(3, 8)), bv_const(-4, 8)))
        smt_s.add(eq(bv_srem(sa, bv_const(3, 8)), bv_const(-1, 8)))
        self.assertEqual(smt_s.check_sat(), SatResult.SAT)
        self.assertEqual(to_signed(smt_s.get_model()["sa"], 8), -13)

    def test_bv_and_array_theory_combination(self) -> None:
        smt = SMTSolver()
        arr = array_var("mem", bv_sort(8), bv_sort(8))
        i = bv_var("i", 8)
        j = bv_var("j", 8)
        arr2 = store(arr, i, 42)
        # Force i == j via bitwise algebra: (i ^ 0x55) == (j ^ 0x55)
        smt.add(eq(bv_xor(i, 0x55), bv_xor(j, 0x55)), "eq_idx")
        smt.add(neq(select(arr2, j), 42), "bad_read")
        self.assertEqual(smt.check_sat(), SatResult.UNSAT)

        # Now require i != j and read old value
        smt2 = SMTSolver()
        arr3 = store(arr, i, 42)
        smt2.add(neq(i, j))
        smt2.add(eq(select(arr3, j), 99))
        smt2.add(eq(select(arr3, i), 42))
        self.assertEqual(smt2.check_sat(), SatResult.SAT)
        self.assertEqual(smt2.eval_expr(select(arr3, i)), 42)
        self.assertEqual(smt2.eval_expr(select(arr3, j)), 99)

    def test_array_extensionality(self) -> None:
        smt = SMTSolver()
        a = array_var("a", bv_sort(8), bv_sort(8))
        b = array_var("b", bv_sort(8), bv_sort(8))
        k = bv_var("k", 8)
        # If a == store(b, k, 7) and select(b, k) == 7, then a == b; asserting a != b is UNSAT?
        #Wait: extensionality says if a != b, there exists idx where a[idx] != b[idx].
        # For constant arrays: const_array(0) != const_array(1) is SAT, const_array(0) != const_array(0) is UNSAT
        ca0 = const_array(bv_sort(8), bv_const(5, 8))
        smt.add(eq(a, ca0))
        smt.add(eq(b, ca0))
        smt.add(neq(a, b))
        self.assertEqual(smt.check_sat(), SatResult.UNSAT)

    def test_lia_and_uf_combination_and_unsat_core(self) -> None:
        smt = SMTSolver()
        x = int_var("x")
        y = int_var("y")
        z = int_var("z")

        smt.add(int_ge(x, 1), label="x_pos")
        smt.add(int_ge(y, 1), label="y_pos")
        smt.add(eq(int_add(x, y), 5), label="sum_eq")
        smt.add(int_gt(z, 10), label="unrelated_z")

        smt.push()
        smt.add(neq(uf_app("h", [int_add(x, y)], INT_SORT), uf_app("h", [int_const(5)], INT_SORT)), label="uf_conflict")
        self.assertEqual(smt.check_sat(), SatResult.UNSAT)
        core = set(smt.unsat_core())
        self.assertIn("sum_eq", core)
        self.assertIn("uf_conflict", core)
        self.assertNotIn("unrelated_z", core)
        smt.pop()

        self.assertEqual(smt.check_sat(), SatResult.SAT)
        m = smt.get_model()
        self.assertEqual(m["x"] + m["y"], 5)
        self.assertGreater(m["z"], 10)

    def test_push_pop_preserves_bitblaster_definitions(self) -> None:
        smt = SMTSolver()
        x = bv_var("x", 16)
        y = bv_var("y", 16)
        sum_xy = bv_add(x, y)

        smt.push()
        smt.add(eq(sum_xy, 10))
        smt.add(eq(x, 12))
        smt.add(bv_ult(y, 100))
        self.assertEqual(smt.check_sat(), SatResult.UNSAT)
        smt.pop()

        smt.push()
        smt.add(eq(sum_xy, 20))
        smt.add(eq(x, 7))
        self.assertEqual(smt.check_sat(), SatResult.SAT)
        m = smt.get_model()
        self.assertEqual((m["x"] + m["y"]) & 0xFFFF, 20)
        self.assertEqual(m["x"], 7)
        self.assertEqual(m["y"], 13)
        smt.pop()

    def test_word_level_interval_unsat_core_and_signed_ashr_nested_arrays(self) -> None:
        smt = SMTSolver()
        x = bv_var("x", 32)
        y = bv_var("y", 32)
        smt.add(bv_ult(x, 10), label="x_lt_10")
        smt.add(bv_uge(x, 15), label="x_ge_15")
        smt.add(eq(y, 99), label="unrelated_y")
        self.assertEqual(smt.check_sat(), SatResult.UNSAT)
        core = set(smt.unsat_core())
        self.assertEqual(core, {"x_lt_10", "x_ge_15"})

        # Signed ASHR + nested store/select
        smt2 = SMTSolver()
        s = bv_var("s", 16)
        arr = array_var("m", bv_sort(16), bv_sort(16))
        i1 = bv_var("i1", 16)
        i2 = bv_var("i2", 16)
        smt2.add(bv_slt(s, 0))
        smt2.add(eq(bv_ashr(s, bv_const(2, 16)), bv_const(-4, 16)))
        arr2 = store(store(arr, i1, 11), i2, 22)
        smt2.add(neq(i1, i2))
        smt2.add(eq(select(arr2, i1), 11))
        smt2.add(eq(select(arr2, i2), 22))
        self.assertEqual(smt2.check_sat(), SatResult.SAT)
        m2 = smt2.get_model()
        self.assertEqual(to_signed(m2["s"], 16) >> 2, -4)
        self.assertNotEqual(m2["i1"], m2["i2"])

    def test_lia_gomory_diophantine_and_bounds(self) -> None:
        # 2x + 3y == 4 with x == 1 -> 3y == 2 (fractional, infeasible over Z)
        lia = LIASimplexSolver()
        x = lia.get_or_create_var("x", is_int=True)
        y = lia.get_or_create_var("y", is_int=True)
        lia.add_linear_constraint({x: Fraction(1)}, "==", Fraction(1), reason=1)
        lia.add_linear_constraint({x: Fraction(2), y: Fraction(3)}, "==", Fraction(4), reason=2)
        ok, confl = lia.check_sat(integer_mode=True)
        self.assertFalse(ok)
        self.assertEqual(set(confl or []), {1, 2})


if __name__ == "__main__":
    unittest.main()
