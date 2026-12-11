"""Integration and unit tests for SymbolicExecutor & SymbolicMemory over compiled SysC programs."""

from __future__ import annotations

import unittest

from memcon_verify.core.config import SymbolicConfig
from memcon_verify.core.diagnostics import BugCategory, BugSeverity, Confidence, Diagnostic, EngineSource
from memcon_verify.core.source import SourceLocation, SourceSpan
from memcon_verify.frontend import compile_source
from memcon_verify.symbolic import SymbolicExecutor


class TestSymbolicExecutor(unittest.TestCase):
    def _compile(self, code: str, name: str = "test.c"):
        res = compile_source(code, name)
        self.assertEqual(res.diagnostics, [], f"Frontend errors: {[d.message for d in res.diagnostics]}")
        self.assertEqual(res.ir_verification_errors, [], f"IR errors: {res.ir_verification_errors}")
        return res

    def test_branch_guarded_memory_leak_and_witness(self) -> None:
        code = """
#include <stdlib.h>
int process(int flag, int code) {
    int* buf = (int*)malloc(sizeof(int) * 4);
    if (flag > 10 && code == 7) {
        buf[0] = 123;
        return -1;
    }
    free(buf);
    return 0;
}
"""
        res = self._compile(code, "leak_branch.c")
        exe = SymbolicExecutor(SymbolicConfig(search_strategy="coverage_guided", max_paths=64))
        sres = exe.analyze(res.module)
        leaks = [d for d in sres.diagnostics if d.category == BugCategory.MEMORY_LEAK]
        self.assertGreaterEqual(len(leaks), 1)
        leak = leaks[0]
        self.assertEqual(leak.confidence, Confidence.CONFIRMED)
        self.assertIsNotNone(leak.counterexample)
        assert leak.counterexample is not None
        self.assertGreater(leak.counterexample.inputs["flag"], 10)
        self.assertEqual(leak.counterexample.inputs["code"], 7)
        self.assertEqual(leak.counterexample.leaked_bytes, 16)
        self.assertGreaterEqual(len(leak.witness), 2)

    def test_use_after_free_with_concrete_witness(self) -> None:
        code = """
#include <stdlib.h>
int check_uaf(int x) {
    int* p = (int*)malloc(sizeof(int));
    *p = 10;
    if (x == 42) {
        free(p);
    }
    int v = *p;
    if (x != 42) {
        free(p);
    }
    return v;
}
"""
        res = self._compile(code, "uaf.c")
        exe = SymbolicExecutor(SymbolicConfig())
        sres = exe.analyze(res.module)
        uafs = [d for d in sres.diagnostics if d.category == BugCategory.USE_AFTER_FREE]
        self.assertEqual(len(uafs), 1)
        self.assertEqual(uafs[0].confidence, Confidence.CONFIRMED)
        assert uafs[0].counterexample is not None
        self.assertEqual(uafs[0].counterexample.inputs["x"], 42)

    def test_double_free_and_invalid_free(self) -> None:
        code_df = """
#include <stdlib.h>
void check_df(int mode) {
    void* p = malloc(32);
    if (mode == 3) {
        free(p);
    }
    free(p);
}
"""
        res_df = self._compile(code_df, "df.c")
        sres_df = SymbolicExecutor(SymbolicConfig()).analyze(res_df.module)
        dfs = [d for d in sres_df.diagnostics if d.category == BugCategory.DOUBLE_FREE]
        self.assertEqual(len(dfs), 1)
        assert dfs[0].counterexample is not None
        self.assertEqual(dfs[0].counterexample.inputs["mode"], 3)

        code_inv = """
#include <stdlib.h>
void bad_free() {
    int local = 5;
    free(&local);
}
"""
        res_inv = self._compile(code_inv, "inv_free.c")
        sres_inv = SymbolicExecutor(SymbolicConfig()).analyze(res_inv.module)
        invs = [d for d in sres_inv.diagnostics if d.category == BugCategory.INVALID_FREE]
        self.assertEqual(len(invs), 1)

    def test_buffer_overflow_and_underflow(self) -> None:
        code = """
#include <stdlib.h>
int access_arr(int idx) {
    int* arr = (int*)malloc(sizeof(int) * 4);
    arr[0] = 1;
    arr[1] = 2;
    arr[2] = 3;
    arr[3] = 4;
    int val = 0;
    if (idx >= 0 && idx <= 4) {
        val = arr[idx];
    }
    free(arr);
    return val;
}
"""
        res = self._compile(code, "oob.c")
        sres = SymbolicExecutor(SymbolicConfig()).analyze(res.module)
        oobs = [d for d in sres.diagnostics if d.category == BugCategory.BUFFER_OVERFLOW]
        self.assertEqual(len(oobs), 1)
        assert oobs[0].counterexample is not None
        self.assertEqual(oobs[0].counterexample.inputs["idx"], 4)

        code_uf = """
#include <stdlib.h>
int underflow_arr(int idx) {
    int arr[4] = {10, 20, 30, 40};
    if (idx < 0 && idx > -3) {
        return arr[idx];
    }
    return 0;
}
"""
        res_uf = self._compile(code_uf, "uf.c")
        sres_uf = SymbolicExecutor(SymbolicConfig()).analyze(res_uf.module)
        ufs = [d for d in sres_uf.diagnostics if d.category == BugCategory.BUFFER_UNDERFLOW]
        self.assertEqual(len(ufs), 1)
        assert ufs[0].counterexample is not None
        self.assertLess(ufs[0].counterexample.inputs["idx"], 0)

    def test_null_deref_uninit_and_dangling_stack(self) -> None:
        code = """
#include <stdlib.h>
int test_null(int c) {
    int x = 9;
    int* p = (c == 0) ? NULL : &x;
    return *p;
}

int test_uninit() {
    int* p = (int*)malloc(sizeof(int));
    int v = *p;
    free(p);
    return v;
}

int* dangling_ret() {
    int local = 123;
    return &local;
}

int main(int which) {
    if (which == 0) {
        return test_null(0);
    }
    if (which == 1) {
        return test_uninit();
    }
    int* d = dangling_ret();
    return d != NULL;
}
"""
        res = self._compile(code, "safety_combo.c")
        sres = SymbolicExecutor(SymbolicConfig()).analyze(res.module)
        cats = {d.category for d in sres.diagnostics}
        self.assertIn(BugCategory.NULL_DEREFERENCE, cats)
        self.assertIn(BugCategory.UNINITIALIZED_READ, cats)
        self.assertIn(BugCategory.DANGLING_STACK_RETURN, cats)

    def test_nondet_assume_assert_and_div_zero(self) -> None:
        code = """
int __VERIFIER_nondet_int(void);
void __VERIFIER_assume(int cond);
void __VERIFIER_assert(int cond);

int main() {
    int a = __VERIFIER_nondet_int();
    int b = __VERIFIER_nondet_int();
    __VERIFIER_assume(a > 5 && a < 10);
    __VERIFIER_assume(b >= 0 && b <= 2);
    int q = 100 / b;
    __VERIFIER_assert(a + b < 11);
    return q;
}
"""
        res = self._compile(code, "verifier_intrinsics.c")
        sres = SymbolicExecutor(SymbolicConfig()).analyze(res.module)
        dzs = [d for d in sres.diagnostics if d.category == BugCategory.DIVISION_BY_ZERO]
        asserts = [d for d in sres.diagnostics if d.category == BugCategory.ASSERTION_FAILURE]
        self.assertGreaterEqual(len(dzs), 1)
        self.assertGreaterEqual(len(asserts), 1)
        assert asserts[0].counterexample is not None
        vals = list(asserts[0].counterexample.inputs.values())
        self.assertTrue(len(vals) >= 2)

    def test_verify_warning_refutes_unreachable_and_confirms_real(self) -> None:
        code = """
#include <stdlib.h>
int check_paths(int x) {
    int* p = NULL;
    if (x > 20 && x < 10) {
        return *p;
    }
    if (x > 5 && x < 9) {
        return *p;
    }
    return 0;
}
"""
        res = self._compile(code, "refute.c")
        exe = SymbolicExecutor(SymbolicConfig())

        # Line 5 has unreachable NULL dereference (x > 20 && x < 10)
        false_pos = Diagnostic(
            category=BugCategory.NULL_DEREFERENCE,
            severity=BugSeverity.HIGH,
            confidence=Confidence.MEDIUM,
            engine=EngineSource.ABSTRACT_INTERP,
            message="Potential null deref",
            function_name="check_paths",
            span=SourceSpan(
                SourceLocation("refute.c", 6, 1),
                SourceLocation("refute.c", 6, 18),
            ),
        )
        refuted, cex1 = exe.verify_warning(res.module, false_pos)
        self.assertTrue(refuted)
        self.assertIsNone(cex1)

        # Line 9 has real reachable NULL dereference (x > 5 && x < 9)
        true_pos = Diagnostic(
            category=BugCategory.NULL_DEREFERENCE,
            severity=BugSeverity.HIGH,
            confidence=Confidence.MEDIUM,
            engine=EngineSource.ABSTRACT_INTERP,
            message="Potential null deref",
            function_name="check_paths",
            span=SourceSpan(
                SourceLocation("refute.c", 9, 1),
                SourceLocation("refute.c", 9, 18),
            ),
        )
        refuted2, cex2 = exe.verify_warning(res.module, true_pos)
        self.assertFalse(refuted2)
        self.assertIsNotNone(cex2)
        assert cex2 is not None
        self.assertGreater(cex2.inputs["x"], 5)
        self.assertLess(cex2.inputs["x"], 9)

    def test_search_strategies_and_state_merging(self) -> None:
        code = """
void __VERIFIER_assume(int cond);
void __VERIFIER_assert(int cond);
int abs_check(int x, int y) {
    __VERIFIER_assume(x > -1000 && x < 1000);
    int r = (x > 0) ? x : -x;
    if (y > 0) {
        r += 1;
    } else {
        r += 2;
    }
    __VERIFIER_assert(r >= 1);
    return r;
}
"""
        res = self._compile(code, "merge_test.c")
        for strat in ("dfs", "bfs", "random_path", "coverage_guided"):
            cfg = SymbolicConfig(search_strategy=strat, enable_state_merging=(strat == "bfs"))
            sres = SymbolicExecutor(cfg).analyze(res.module)
            self.assertGreaterEqual(sres.paths_explored, 1)
            self.assertEqual(
                [d for d in sres.diagnostics if d.category == BugCategory.ASSERTION_FAILURE],
                [],
                f"Unexpected assertion failure under {strat}",
            )

    def test_structs_calloc_realloc_memcpy_and_interprocedural_ownership(self) -> None:
        code = """
#include <stdlib.h>
#include <string.h>

typedef struct Pair {
    int a;
    int b;
} Pair;

Pair* make_pair(int x, int y) {
    Pair* p = (Pair*)calloc(1, sizeof(Pair));
    p->a = x;
    p->b = y;
    return p;
}

int main(int idx) {
    Pair* p = make_pair(10, 20);
    int sum = p->a + p->b;
    p = (Pair*)realloc(p, sizeof(Pair) * 2);
    p[1].a = sum;
    int dst[2] = {0, 0};
    int src[2] = {5, 6};
    memcpy(dst, src, sizeof(int) * 2);
    free(p);
    if (idx == 99) {
        char* buf = (char*)malloc(4);
        memset(buf, 0, 8);
        free(buf);
    }
    return dst[0] + dst[1];
}
"""
        res = self._compile(code, "structs_mem.c")
        sres = SymbolicExecutor(SymbolicConfig()).analyze(res.module)
        # Returning make_pair() to main and freeing must NOT report leak or uninit read
        leaks = [d for d in sres.diagnostics if d.category == BugCategory.MEMORY_LEAK]
        uninits = [d for d in sres.diagnostics if d.category == BugCategory.UNINITIALIZED_READ]
        oobs = [d for d in sres.diagnostics if d.category == BugCategory.BUFFER_OVERFLOW]
        self.assertEqual(leaks, [])
        self.assertEqual(uninits, [])
        self.assertGreaterEqual(len(oobs), 1)
        assert oobs[0].counterexample is not None
        self.assertEqual(oobs[0].counterexample.inputs["idx"], 99)

    def test_loops_switch_and_indirect_calls(self) -> None:
        code = """
void __VERIFIER_assert(int cond);

int inc_one(int v) { return v + 1; }
int inc_two(int v) { return v + 2; }

int run_switch(int op, int n) {
    int (*fn)(int) = (op == 1) ? inc_one : inc_two;
    int acc = 0;
    for (int i = 0; i < 4; i++) {
        acc = fn(acc);
    }
    switch (op) {
        case 1:
            __VERIFIER_assert(acc == 4);
            break;
        default:
            __VERIFIER_assert(acc == 8);
            break;
    }
    return acc + n * 0;
}
"""
        res = self._compile(code, "switch_icall.c")
        sres = SymbolicExecutor(SymbolicConfig(max_loop_iterations=10)).analyze(res.module)
        fails = [d for d in sres.diagnostics if d.category == BugCategory.ASSERTION_FAILURE]
        self.assertEqual(fails, [])

    def test_calloc_size_overflow_detection(self) -> None:
        code = """
#include <stdlib.h>
#include <stdint.h>

void alloc_matrix(uint64_t rows, uint64_t cols) {
    void* m = calloc(rows, cols);
    free(m);
}
"""
        res = self._compile(code, "calloc_ov.c")
        sres = SymbolicExecutor(SymbolicConfig()).analyze(res.module)
        ovs = [d for d in sres.diagnostics if d.category == BugCategory.ALLOC_SIZE_OVERFLOW]
        self.assertGreaterEqual(len(ovs), 1)
        assert ovs[0].counterexample is not None
        r = ovs[0].counterexample.inputs["rows"]
        c = ovs[0].counterexample.inputs["cols"]
        self.assertGreater(r * c, (1 << 64) - 1)


if __name__ == "__main__":
    unittest.main()
