"""End-to-end tests for the Abstract Interpretation Engine over compiled SysC programs and SSA IR."""

from __future__ import annotations

import unittest

from memcon_verify.abstract_interp import (
    AbstractInterpResult,
    AbstractInterpreter,
    Interval,
)
from memcon_verify.core.config import AbstractInterpConfig
from memcon_verify.core.diagnostics import BugCategory, Confidence
from memcon_verify.frontend import compile_source


def analyze_c(code: str, filename: str = "test.c", config: AbstractInterpConfig | None = None) -> AbstractInterpResult:
    comp = compile_source(code, filename)
    assert comp.ok, f"Compilation failed: {comp.diagnostics} {comp.ir_verification_errors}"
    interp = AbstractInterpreter(config=config)
    return interp.analyze(comp.module)


class TestAbstractInterpCleanPrograms(unittest.TestCase):
    def test_clean_malloc_loop_and_null_check(self) -> None:
        code = """
#include <stdlib.h>
int main() {
    int* buf = (int*)malloc(sizeof(int) * 10);
    if (buf == NULL) {
        return -1;
    }
    for (int i = 0; i < 10; i++) {
        buf[i] = i * 2;
    }
    int sum = buf[0] + buf[9];
    free(buf);
    return sum;
}
"""
        res = analyze_c(code, "clean_loop.c")
        self.assertEqual(res.diagnostics, [], f"Unexpected diagnostics: {[d.to_dict() for d in res.diagnostics]}")
        self.assertIn("main", res.loop_invariants)
        self.assertGreaterEqual(len(res.loop_invariants["main"]), 1)

    def test_clean_relational_octagon_dynamic_buffer(self) -> None:
        code = """
#include <stdlib.h>
int fill(int n) {
    if (n <= 0 || n > 1000) {
        return -1;
    }
    int* arr = (int*)malloc(n * sizeof(int));
    if (arr == NULL) {
        return -1;
    }
    for (int i = 0; i < n; i++) {
        arr[i] = i;
    }
    int last = arr[n - 1];
    free(arr);
    return last;
}
"""
        res = analyze_c(code, "clean_oct.c")
        self.assertEqual(res.diagnostics, [], f"Unexpected diagnostics: {[d.to_dict() for d in res.diagnostics]}")

    def test_clean_trace_partition_correlated_flag(self) -> None:
        code = """
#include <stdlib.h>
int process(int flag) {
    int* p = NULL;
    if (flag != 0) {
        p = (int*)malloc(sizeof(int));
        if (p == NULL) return -1;
    }
    if (flag != 0) {
        *p = 42;
        int v = *p;
        free(p);
        return v;
    }
    return 0;
}
"""
        res = analyze_c(code, "clean_corr.c")
        self.assertEqual(res.diagnostics, [], f"Unexpected diagnostics: {[d.to_dict() for d in res.diagnostics]}")

    def test_clean_interprocedural_ownership_and_struct_fields(self) -> None:
        code = """
#include <stdlib.h>
typedef struct Node {
    int* data;
    int len;
} Node;

Node* create_node(int len) {
    if (len <= 0 || len > 64) return NULL;
    Node* n = (Node*)malloc(sizeof(Node));
    if (n == NULL) return NULL;
    n->data = (int*)calloc((size_t)len, sizeof(int));
    if (n->data == NULL) {
        free(n);
        return NULL;
    }
    n->len = len;
    return n;
}

int main() {
    Node* node = create_node(8);
    if (node == NULL) return 0;
    int first = node->data[0];
    free(node->data);
    free(node);
    return first;
}
"""
        res = analyze_c(code, "clean_interproc.c")
        self.assertEqual(res.diagnostics, [], f"Unexpected diagnostics: {[d.to_dict() for d in res.diagnostics]}")

    def test_clean_concurrent_pthread_and_mutex(self) -> None:
        code = """
#include <pthread.h>
#include <stdlib.h>
#include <stdatomic.h>

typedef struct Box {
    pthread_mutex_t mu;
    atomic_int count;
    int val;
} Box;

void* worker(void* arg) {
    Box* b = (Box*)arg;
    pthread_mutex_lock(&b->mu);
    b->val = 10;
    atomic_fetch_add(&b->count, 1);
    pthread_mutex_unlock(&b->mu);
    return NULL;
}

int main() {
    Box* box = (Box*)malloc(sizeof(Box));
    if (box == NULL) return -1;
    pthread_mutex_init(&box->mu, NULL);
    box->val = 0;
    pthread_t th;
    pthread_create(&th, NULL, worker, (void*)box);
    pthread_join(th, NULL);
    pthread_mutex_destroy(&box->mu);
    free(box);
    return 0;
}
"""
        res = analyze_c(code, "clean_conc.c")
        self.assertEqual(res.diagnostics, [], f"Unexpected diagnostics: {[d.to_dict() for d in res.diagnostics]}")

    def test_clean_bitmask_and_congruence_assertions(self) -> None:
        code = """
#include <verifier.h>
int check(int n) {
    int masked = n & 15;
    __VERIFIER_assert(masked >= 0);
    __VERIFIER_assert(masked <= 15);
    int x = __VERIFIER_nondet_int();
    __VERIFIER_assume(x >= 1 && x <= 10);
    int aligned = x * 4;
    __VERIFIER_assert(aligned >= 4);
    __VERIFIER_assert(aligned <= 40);
    return masked + aligned;
}
"""
        res = analyze_c(code, "clean_assert.c")
        self.assertEqual(res.diagnostics, [], f"Unexpected diagnostics: {[d.to_dict() for d in res.diagnostics]}")


class TestAbstractInterpBugDetection(unittest.TestCase):
    def _cats(self, res: AbstractInterpResult) -> set[BugCategory]:
        return {d.category for d in res.diagnostics}

    def test_memory_leak_direct_and_early_return(self) -> None:
        code = """
#include <stdlib.h>
int direct_leak() {
    int* p = (int*)malloc(sizeof(int) * 4);
    if (p == NULL) return -1;
    p[0] = 7;
    return 0;
}

int early_return_leak(int err) {
    int* q = (int*)malloc(sizeof(int) * 4);
    if (q == NULL) return -1;
    if (err != 0) {
        return -2;
    }
    free(q);
    return 0;
}
"""
        res = analyze_c(code, "leaks.c")
        cats = self._cats(res)
        self.assertIn(BugCategory.MEMORY_LEAK, cats)
        leaks = [d for d in res.diagnostics if d.category == BugCategory.MEMORY_LEAK]
        self.assertGreaterEqual(len(leaks), 2)

    def test_pointer_overwrite_and_potential_leak(self) -> None:
        code = """
#include <stdlib.h>
typedef struct Holder {
    int* ptr;
} Holder;

int overwrite_leak() {
    Holder* h = (Holder*)malloc(sizeof(Holder));
    if (h == NULL) return -1;
    h->ptr = (int*)malloc(sizeof(int));
    h->ptr = (int*)malloc(sizeof(int) * 2);
    free(h->ptr);
    free(h);
    return 0;
}

int conditional_leak(int flag) {
    int* p = (int*)malloc(16);
    if (p == NULL) return -1;
    if (flag > 0) {
        free(p);
    }
    return 0;
}
"""
        res = analyze_c(code, "pot_leak.c")
        cats = self._cats(res)
        self.assertIn(BugCategory.MEMORY_LEAK, cats)
        self.assertIn(BugCategory.POTENTIAL_MEMORY_LEAK, cats)

    def test_use_after_free_and_double_free(self) -> None:
        code = """
#include <stdlib.h>
int uaf_bug() {
    int* p = (int*)malloc(sizeof(int));
    if (p == NULL) return -1;
    *p = 10;
    free(p);
    return *p;
}

int double_free_bug() {
    int* q = (int*)malloc(sizeof(int));
    if (q == NULL) return -1;
    free(q);
    free(q);
    return 0;
}
"""
        res = analyze_c(code, "uaf_df.c")
        cats = self._cats(res)
        self.assertIn(BugCategory.USE_AFTER_FREE, cats)
        self.assertIn(BugCategory.DOUBLE_FREE, cats)

    def test_invalid_free_stack_and_interior(self) -> None:
        code = """
#include <stdlib.h>
int bad_frees(int mode) {
    int local = 5;
    if (mode == 0) {
        free(&local);
        return 0;
    }
    int* arr = (int*)malloc(sizeof(int) * 4);
    if (arr == NULL) return -1;
    int* mid = arr + 1;
    free(mid);
    return 0;
}
"""
        res = analyze_c(code, "inv_free.c")
        inv = [d for d in res.diagnostics if d.category == BugCategory.INVALID_FREE]
        self.assertGreaterEqual(len(inv), 2)

    def test_null_dereference_direct_and_conditional(self) -> None:
        code = """
#include <stdlib.h>
int direct_null() {
    int* p = NULL;
    *p = 42;
    return 0;
}

int maybe_null(int c) {
    int x = 1;
    int* p = (c > 0) ? &x : NULL;
    return *p;
}
"""
        res = analyze_c(code, "null_deref.c")
        nulls = [d for d in res.diagnostics if d.category == BugCategory.NULL_DEREFERENCE]
        self.assertGreaterEqual(len(nulls), 2)
        self.assertTrue(any(d.confidence == Confidence.HIGH for d in nulls))

    def test_buffer_overflow_underflow_and_relational_off_by_one(self) -> None:
        code = """
#include <stdlib.h>
int fixed_oob() {
    int arr[5];
    arr[0] = 1;
    arr[5] = 99;
    return arr[-1];
}

int loop_off_by_one() {
    int* buf = (int*)malloc(sizeof(int) * 8);
    if (buf == NULL) return -1;
    for (int i = 0; i <= 8; i++) {
        buf[i] = i;
    }
    free(buf);
    return 0;
}
"""
        res = analyze_c(code, "buf_oob.c")
        cats = self._cats(res)
        self.assertIn(BugCategory.BUFFER_OVERFLOW, cats)
        self.assertIn(BugCategory.BUFFER_UNDERFLOW, cats)

    def test_alloc_size_overflow_uninit_read_and_dangling_stack(self) -> None:
        code = """
#include <stdlib.h>
int* dangling_stack() {
    int local = 123;
    return &local;
}

int alloc_overflow_and_uninit() {
    void* big = calloc(1000000000000UL, 1000000000UL);
    if (big != NULL) free(big);
    int* p = (int*)malloc(sizeof(int) * 4);
    if (p == NULL) return -1;
    int val = p[0];
    free(p);
    return val;
}
"""
        res = analyze_c(code, "alloc_uninit_stack.c")
        cats = self._cats(res)
        self.assertIn(BugCategory.DANGLING_STACK_RETURN, cats)
        self.assertIn(BugCategory.ALLOC_SIZE_OVERFLOW, cats)
        self.assertIn(BugCategory.UNINITIALIZED_READ, cats)

    def test_div_zero_signed_overflow_assertion_and_unreachable(self) -> None:
        code = """
#include <verifier.h>
int div_bug(int a) {
    int d = 0;
    return a / d;
}

int overflow_and_assert_bug() {
    int big = __VERIFIER_nondet_int();
    __VERIFIER_assume(big >= 2147483640);
    int ov = big + 100;
    int val = __VERIFIER_nondet_int();
    __VERIFIER_assume(val >= 50 && val <= 100);
    __VERIFIER_assert(val < 20);
    return ov;
}

int unreachable_branch(int x) {
    int y = 0;
    if (x > 10) {
        if (x < 5) {
            y = 99;
            y = y + 1;
        }
    }
    return y;
}
"""
        res = analyze_c(code, "arith_unreach.c")
        cats = self._cats(res)
        self.assertIn(BugCategory.DIVISION_BY_ZERO, cats)
        self.assertIn(BugCategory.SIGNED_OVERFLOW, cats)
        self.assertIn(BugCategory.ASSERTION_FAILURE, cats)
        self.assertIn(BugCategory.UNREACHABLE_CODE, cats)
        self.assertGreaterEqual(len(res.unreachable_blocks.get("unreachable_branch", [])), 1)

    def test_interprocedural_kcfa_context_sensitivity(self) -> None:
        code = """
#include <stdlib.h>
int deref_param(int* p) {
    return *p;
}

int main() {
    int x = 10;
    int a = deref_param(&x);
    int* bad = NULL;
    int b = deref_param(bad);
    return a + b;
}
"""
        res = analyze_c(code, "kcfa.c")
        nulls = [d for d in res.diagnostics if d.category == BugCategory.NULL_DEREFERENCE]
        self.assertEqual(len(nulls), 1)
        self.assertEqual(nulls[0].confidence, Confidence.HIGH)
        self.assertGreaterEqual(len(nulls[0].witness), 1)

    def test_concurrency_self_deadlock_and_unlock_without_lock(self) -> None:
        code = """
#include <pthread.h>
pthread_mutex_t m1;
pthread_mutex_t m2;

int main() {
    pthread_mutex_lock(&m1);
    pthread_mutex_lock(&m1);
    pthread_mutex_unlock(&m1);
    pthread_mutex_unlock(&m2);
    return 0;
}
"""
        res = analyze_c(code, "conc_bugs.c")
        cats = self._cats(res)
        self.assertIn(BugCategory.SELF_DEADLOCK, cats)
        self.assertIn(BugCategory.UNLOCK_WITHOUT_LOCK, cats)


if __name__ == "__main__":
    unittest.main()
