"""Comprehensive unit and integration tests for IRVirtualMachine, ShadowHeap, and CoverageConcurrencyFuzzer."""

from __future__ import annotations

import unittest

from memcon_verify.core.config import DynamicConfig
from memcon_verify.core.diagnostics import BugCategory, Confidence, EngineSource
from memcon_verify.frontend import compile_source
from memcon_verify.dynamic import (
    CoverageConcurrencyFuzzer,
    DynamicVerifier,
    DynamicVerifyResult,
    IRVirtualMachine,
    LeakClassification,
    RoundRobinScheduler,
    ShadowHeap,
)


def _compile_ok(source: str, filename: str = "test.c"):
    res = compile_source(source, filename)
    assert res.ok, f"Frontend compilation failed: {res.diagnostics} {res.ir_verification_errors}"
    return res.module


class TestIRVirtualMachineExecution(unittest.TestCase):
    """Tests core SSA IR execution: recursion, structs, arrays, indirect calls, atomics, intrinsics."""

    def test_recursion_and_arithmetic(self) -> None:
        code = """
int fib(int n) {
    if (n <= 1) return n;
    return fib(n - 1) + fib(n - 2);
}

int main() {
    int r = fib(7);
    if (r != 13) {
        __VERIFIER_assert(0);
    }
    return r;
}
"""
        mod = _compile_ok(code, "fib.c")
        vm = IRVirtualMachine()
        run = vm.run(mod, entry="main")
        self.assertEqual(run.exit_code, 13)
        self.assertEqual(run.diagnostics, [])
        self.assertGreater(run.steps_executed, 20)
        self.assertIn(("fib", "entry"), run.covered_blocks)

    def test_indirect_calls_and_null_fn_ptr(self) -> None:
        code = """
int add_pair(int a, int b) { return a + b; }
int mul_pair(int a, int b) { return a * b; }

int main() {
    int (*fn)(int, int) = add_pair;
    int x = (*fn)(3, 4);
    fn = mul_pair;
    int y = (*fn)(x, 5);
    if (y != 35) __VERIFIER_assert(0);
    return y;
}
"""
        mod = _compile_ok(code, "icall.c")
        res = DynamicVerifier().verify(mod)
        self.assertEqual(len(res.diagnostics), 0)
        self.assertEqual(res.run_results[0].exit_code, 35)

        null_fn_code = """
int main() {
    int (*fn)(int) = (int (*)(int))0;
    return (*fn)(10);
}
"""
        null_mod = _compile_ok(null_fn_code, "null_icall.c")
        null_run = IRVirtualMachine().run(null_mod)
        cats = {d.category for d in null_run.diagnostics}
        self.assertIn(BugCategory.NULL_DEREFERENCE, cats)

    def test_structs_arrays_gep_realloc_memcpy_memmove(self) -> None:
        code = """
#include <stdlib.h>
#include <string.h>
#include <verifier.h>

typedef struct Pair {
    int key;
    long val;
} Pair;

int g_nums[4] = {10, 20, 30, 40};

int main() {
    Pair* arr = (Pair*)calloc(2, sizeof(Pair));
    arr[0].key = g_nums[1];
    arr[0].val = 100L;
    arr[1].key = g_nums[3];
    arr[1].val = 200L;

    Pair* grown = (Pair*)realloc(arr, sizeof(Pair) * 3);
    grown[2].key = 50;
    grown[2].val = 300L;

    Pair copy;
    memcpy(&copy, &grown[1], sizeof(Pair));
    __VERIFIER_assert(copy.key == 40 && copy.val == 200L);

    // Overlapping memmove on byte array
    char buf[8];
    memset(buf, 0, 8);
    buf[0] = 65; buf[1] = 66; buf[2] = 67; buf[3] = 0;
    memmove(buf + 1, buf, 4);
    __VERIFIER_assert(buf[0] == 65 && buf[1] == 65 && buf[2] == 66 && buf[3] == 67);

    // Pointer difference
    long diff = &grown[2] - &grown[0];
    __VERIFIER_assert(diff == 2L);

    free(grown);
    return 0;
}
"""
        mod = _compile_ok(code, "structs_mem.c")
        res = DynamicVerifier().verify(mod)
        self.assertEqual(
            list(res.diagnostics),
            [],
            f"Unexpected diagnostics: {[d.message for d in res.diagnostics]}",
        )
        self.assertGreater(res.coverage_ratio, 0.5)
        self.assertEqual(res.heap_summary.total_allocations, 2)
        self.assertEqual(res.heap_summary.total_frees, 2)
        self.assertEqual(res.heap_summary.definitely_lost_bytes, 0)

    def test_switch_goto_division_by_zero_and_assume(self) -> None:
        div0_code = """
int main() {
    int a = 10;
    int b = 0;
    for (int i = 0; i < 2; i++) {
        if (i == 1) b = 0;
        else b = 2;
    }
    return a / b;
}
"""
        mod = _compile_ok(div0_code, "div0.c")
        run = IRVirtualMachine().run(mod)
        self.assertTrue(any(d.category == BugCategory.DIVISION_BY_ZERO for d in run.diagnostics))

        assume_code = """
#include <stdlib.h>
#include <verifier.h>
int main() {
    int* p = (int*)malloc(sizeof(int) * 2);
    __VERIFIER_assume(0);
    p[50] = 1; // unreachable due to assume(0)
    return 0;
}
"""
        amod = _compile_ok(assume_code, "assume.c")
        arun = IRVirtualMachine().run(amod)
        self.assertTrue(arun.aborted_by_assume)
        self.assertEqual(arun.diagnostics, [])


class TestShadowHeapMemorySafety(unittest.TestCase):
    """Tests spatial, temporal, uninitialized, null, and Valgrind-grade leak classification."""

    def test_heap_and_stack_buffer_overflow_and_underflow(self) -> None:
        heap_oob = """
#include <stdlib.h>
int main() {
    int* buf = (int*)malloc(sizeof(int) * 4);
    buf[0] = 1;
    buf[4] = 99; // 4 bytes past end -> hits right redzone
    free(buf);
    return 0;
}
"""
        run1 = IRVirtualMachine().run(_compile_ok(heap_oob, "heap_oob.c"))
        self.assertTrue(any(d.category == BugCategory.BUFFER_OVERFLOW for d in run1.diagnostics))

        large_oob = """
#include <stdlib.h>
int main() {
    int* buf = (int*)malloc(sizeof(int) * 4);
    buf[100] = 7; // leaps past 16-byte redzone -> caught via provenance
    free(buf);
    return 0;
}
"""
        run2 = IRVirtualMachine().run(_compile_ok(large_oob, "large_oob.c"))
        self.assertTrue(any(d.category == BugCategory.BUFFER_OVERFLOW for d in run2.diagnostics))

        underflow = """
#include <stdlib.h>
int main() {
    int* buf = (int*)malloc(sizeof(int) * 4);
    int* p = buf - 1;
    *p = 5;
    free(buf);
    return 0;
}
"""
        run3 = IRVirtualMachine().run(_compile_ok(underflow, "underflow.c"))
        self.assertTrue(any(d.category == BugCategory.BUFFER_UNDERFLOW for d in run3.diagnostics))

        stack_oob = """
int main() {
    int arr[3] = {1, 2, 3};
    int s = 0;
    for (int i = 0; i <= 3; i++) {
        s += arr[i];
    }
    return s;
}
"""
        run4 = IRVirtualMachine().run(_compile_ok(stack_oob, "stack_oob.c"))
        self.assertTrue(any(d.category == BugCategory.BUFFER_OVERFLOW for d in run4.diagnostics))

    def test_quarantine_use_after_free_double_free_and_invalid_free(self) -> None:
        uaf_code = """
#include <stdlib.h>
int main() {
    int* p = (int*)malloc(sizeof(int) * 4);
    p[0] = 123;
    free(p);
    int v = p[0]; // UAF read in quarantine
    p[1] = v + 1; // UAF write in quarantine
    return v;
}
"""
        uaf_run = IRVirtualMachine().run(_compile_ok(uaf_code, "uaf.c"))
        uaf_diags = [d for d in uaf_run.diagnostics if d.category == BugCategory.USE_AFTER_FREE]
        self.assertGreaterEqual(len(uaf_diags), 2)
        self.assertEqual(uaf_diags[0].confidence, Confidence.CONFIRMED)
        self.assertTrue(any("freed in" in lbl for lbl, _ in uaf_diags[0].secondary_spans))

        df_code = """
#include <stdlib.h>
int main() {
    char* p = (char*)malloc(32);
    free(p);
    free(p);
    return 0;
}
"""
        df_run = IRVirtualMachine().run(_compile_ok(df_code, "df.c"))
        self.assertTrue(any(d.category == BugCategory.DOUBLE_FREE for d in df_run.diagnostics))

        inv_free_code = """
#include <stdlib.h>
int main() {
    int local_var = 10;
    free(&local_var);
    free((void*)0); // free(NULL) is valid and must not fail
    return 0;
}
"""
        inv_run = IRVirtualMachine().run(_compile_ok(inv_free_code, "inv_free.c"))
        inv_diags = [d for d in inv_run.diagnostics if d.category == BugCategory.INVALID_FREE]
        self.assertEqual(len(inv_diags), 1)

        interior_free_code = """
#include <stdlib.h>
int main() {
    char* p = (char*)malloc(16);
    free(p + 4);
    return 0;
}
"""
        int_run = IRVirtualMachine().run(_compile_ok(interior_free_code, "interior_free.c"))
        self.assertTrue(any(d.category == BugCategory.INVALID_FREE for d in int_run.diagnostics))

    def test_null_dereference_uninitialized_read_and_dangling_stack(self) -> None:
        null_struct = """
typedef struct Node { int a; int b; } Node;
int main() {
    Node* n = (Node*)0;
    return n->b; // offset +4 -> caught by NULL guard limit
}
"""
        n_run = IRVirtualMachine().run(_compile_ok(null_struct, "null_struct.c"))
        self.assertTrue(any(d.category == BugCategory.NULL_DEREFERENCE for d in n_run.diagnostics))

        uninit_heap = """
#include <stdlib.h>
int main() {
    int* buf = (int*)malloc(sizeof(int) * 2);
    buf[0] = 10;
    int x = buf[1]; // buf[1] never initialized
    free(buf);
    return x;
}
"""
        uh_run = IRVirtualMachine().run(_compile_ok(uninit_heap, "uninit_heap.c"))
        self.assertTrue(any(d.category == BugCategory.UNINITIALIZED_READ for d in uh_run.diagnostics))

        uninit_ssa = """
int main() {
    int x;
    int y = x + 5;
    return y;
}
"""
        us_run = IRVirtualMachine().run(_compile_ok(uninit_ssa, "uninit_ssa.c"))
        self.assertTrue(any(d.category == BugCategory.UNINITIALIZED_READ for d in us_run.diagnostics))

        dangling_stack = """
int* get_dangling() {
    int local = 42;
    return &local;
}
int main() {
    int* p = get_dangling();
    return *p;
}
"""
        ds_run = IRVirtualMachine().run(_compile_ok(dangling_stack, "dangling.c"))
        self.assertTrue(any(d.category == BugCategory.DANGLING_STACK_RETURN for d in ds_run.diagnostics))

    def test_leak_classification_definite_indirect_possibly_and_still_reachable(self) -> None:
        code = """
#include <stdlib.h>

typedef struct ListNode {
    int value;
    struct ListNode* next;
} ListNode;

void* g_reachable = NULL;
char* g_interior = NULL;

void allocate_nested_leak() {
    ListNode* head = (ListNode*)malloc(sizeof(ListNode)); // 16 bytes -> definitely lost
    ListNode* tail = (ListNode*)malloc(sizeof(ListNode)); // 16 bytes -> indirectly lost
    head->value = 1;
    head->next = tail;
    tail->value = 2;
    tail->next = NULL;
}

void setup_global_roots() {
    g_reachable = malloc(64);                              // 64 bytes -> still reachable
    g_interior = (char*)malloc(32) + 8;                    // 32 bytes -> possibly lost (interior ptr)
}

int main() {
    allocate_nested_leak();
    setup_global_roots();
    return 0;
}
"""
        mod = _compile_ok(code, "leaks.c")
        res = DynamicVerifier().verify(mod)
        summary = res.heap_summary

        self.assertEqual(summary.definitely_lost_blocks, 1)
        self.assertEqual(summary.definitely_lost_bytes, 16)
        self.assertEqual(summary.indirectly_lost_blocks, 1)
        self.assertEqual(summary.indirectly_lost_bytes, 16)
        self.assertEqual(summary.possibly_lost_blocks, 1)
        self.assertEqual(summary.possibly_lost_bytes, 32)
        self.assertEqual(summary.still_reachable_blocks, 1)
        self.assertEqual(summary.still_reachable_bytes, 64)

        mem_leaks = res.diagnostics.filter_by_category(BugCategory.MEMORY_LEAK)
        pot_leaks = res.diagnostics.filter_by_category(BugCategory.POTENTIAL_MEMORY_LEAK)
        self.assertEqual(len(mem_leaks), 2)
        self.assertEqual(len(pot_leaks), 1)

        classifications = {d.metadata["leak_classification"] for d in mem_leaks}
        self.assertEqual(classifications, {"definitely_lost", "indirectly_lost"})
        # Verify call stack preservation includes caller ("main") -> callee ("allocate_nested_leak")
        def_leak = [d for d in mem_leaks if d.metadata["leak_classification"] == "definitely_lost"][0]
        stack_entries = def_leak.metadata["alloc_call_stack"]
        self.assertGreaterEqual(len(stack_entries), 2)
        self.assertIn("main", stack_entries[0])
        self.assertIn("allocate_nested_leak", stack_entries[1])
        self.assertEqual(def_leak.counterexample.leaked_bytes, 16)

    def test_shadow_heap_cyclic_leak_classification(self) -> None:
        heap = ShadowHeap(redzone_bytes=16, quarantine_size=8)
        a_addr, _ = heap.malloc(24, thread_name="main", func_name="make_cycle")
        b_addr, _ = heap.malloc(24, thread_name="main", func_name="make_cycle")
        heap.write_int(a_addr, b_addr, 8, is_pointer_write=True)
        heap.write_int(b_addr, a_addr, 8, is_pointer_write=True)
        report = heap.analyze_leaks()
        cls_counts = {}
        for rec in report.records:
            cls_counts[rec.classification] = cls_counts.get(rec.classification, 0) + 1
        self.assertEqual(cls_counts.get(LeakClassification.DEFINITELY_LOST), 1)
        self.assertEqual(cls_counts.get(LeakClassification.INDIRECTLY_LOST), 1)
        self.assertEqual(report.summary.total_leaked_bytes, 48)


class TestCoverageGuidedFuzzer(unittest.TestCase):
    """Tests CoverageConcurrencyFuzzer discovering deep input-guarded memory/assertion bugs."""

    def test_fuzzer_finds_magic_input_guarded_overflow_and_leak(self) -> None:
        code = """
#include <stdlib.h>
#include <verifier.h>

int main() {
    int magic = __VERIFIER_nondet_int();
    int idx = __VERIFIER_nondet_int();
    int* buf = (int*)malloc(sizeof(int) * 4);
    buf[0] = 1;
    if (magic == 4242) {
        if (idx == 9) {
            buf[idx] = 99; // Input-guarded buffer overflow
        } else {
            return 1; // Input-guarded definite memory leak (16 bytes)
        }
    }
    free(buf);
    return 0;
}
"""
        mod = _compile_ok(code, "fuzz_magic.c")
        cfg = DynamicConfig(fuzz_iterations=40, fuzz_seed=77, pct_num_runs=0)
        res = DynamicVerifier(config=cfg).verify(mod)

        self.assertIsInstance(res, DynamicVerifyResult)
        self.assertGreater(res.runs_executed, 1)
        self.assertEqual(res.coverage_ratio, 1.0)
        cats = {d.category for d in res.diagnostics}
        self.assertIn(BugCategory.BUFFER_OVERFLOW, cats)
        self.assertIn(BugCategory.MEMORY_LEAK, cats)

        oob_diag = res.diagnostics.filter_by_category(BugCategory.BUFFER_OVERFLOW)[0]
        self.assertIsNotNone(oob_diag.counterexample)
        self.assertEqual(oob_diag.engine, EngineSource.DYNAMIC_VM)
        self.assertGreater(len(oob_diag.witness), 0)

    def test_fuzzer_finds_switch_guarded_uaf(self) -> None:
        code = """
#include <stdlib.h>
#include <verifier.h>

int main() {
    int cmd = __VERIFIER_nondet_int();
    int flag = __VERIFIER_nondet_int();
    int* ptr = (int*)malloc(sizeof(int) * 2);
    ptr[0] = 10;
    switch (cmd) {
        case 17:
            free(ptr);
            if (flag == 31) {
                return ptr[0]; // Deep switch + flag guarded UAF
            }
            return 0;
        default:
            free(ptr);
            break;
    }
    return 1;
}
"""
        mod = _compile_ok(code, "fuzz_switch.c")
        cfg = DynamicConfig(fuzz_iterations=48, fuzz_seed=123, pct_num_runs=0)
        fuzzer = CoverageConcurrencyFuzzer(config=cfg)
        fuzz_res = fuzzer.fuzz(mod)
        cats = {d.category for d in fuzz_res.diagnostics}
        self.assertIn(BugCategory.USE_AFTER_FREE, cats)
        self.assertGreater(fuzz_res.corpus_size, 1)

    def test_alloc_size_overflow_string_builtins_float_and_result_serialization(self) -> None:
        code = """
#include <stdlib.h>
#include <string.h>
#include <verifier.h>

int main() {
    double a = 3.5;
    double b = 2.0;
    double prod = a * b;
    __VERIFIER_assert(prod > 6.9 && prod < 7.1);

    char* s = (char*)malloc(8);
    s[0] = 'h'; s[1] = 'i'; s[2] = 0;
    __VERIFIER_assert(strlen(s) == 2);
    char* s2 = (char*)realloc(NULL, 8);
    memcpy(s2, s, 3);
    __VERIFIER_assert(memcmp(s, s2, 3) == 0);
    free(s);
    s2 = (char*)realloc(s2, 0); // frees s2 and returns NULL

    void* bad = malloc((size_t)-16);
    if (bad != NULL) free(bad);
    return 0;
}
"""
        mod = _compile_ok(code, "builtins_float.c")
        res = DynamicVerifier().verify(mod)
        cats = {d.category for d in res.diagnostics}
        self.assertIn(BugCategory.ALLOC_SIZE_OVERFLOW, cats)
        self.assertNotIn(BugCategory.ASSERTION_FAILURE, cats)
        self.assertNotIn(BugCategory.MEMORY_LEAK, cats)

        # Verify DynamicVerifyResult & HeapSummary dictionary/serialization APIs
        payload = res.to_dict()
        self.assertIn("diagnostics", payload)
        self.assertIn("coverage_ratio", payload)
        self.assertIn("heap_summary", payload)
        self.assertIn("definitely_lost_bytes", res.heap_summary)
        self.assertEqual(res.heap_summary["definitely_lost_bytes"], 0)
        self.assertGreater(res.metrics.total_duration_seconds, 0.0)


if __name__ == "__main__":
    unittest.main()
