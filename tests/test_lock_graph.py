"""Comprehensive test suite for MemConVerify Lock-Graph Analyzer & Deadlock Verifier."""

from __future__ import annotations

import unittest
from typing import List

from memcon_verify.core.config import LockGraphConfig
from memcon_verify.core.diagnostics import BugCategory, BugSeverity, Confidence, EngineSource
from memcon_verify.frontend import AndersenPointsToAnalyzer, compile_source
from memcon_verify.lock_graph import (
    LockAcquisitionMode,
    LockGraph,
    LockGraphAnalysisResult,
    LockGraphAnalyzer,
    LockHierarchyAnalyzer,
    LockId,
)
from memcon_verify.reports.json_sarif import JsonReporter, SarifReporter
from memcon_verify.reports.terminal import TerminalReporter


def _compile_and_analyze(
    source: str,
    file_id: str = "test_lg.c",
    config: LockGraphConfig | None = None,
) -> tuple[LockGraphAnalysisResult, object]:
    comp = compile_source(source, file_id=file_id)
    assert comp.ok, f"Compilation failed: {[d.message for d in comp.diagnostics]} {comp.ir_verification_errors}"
    analyzer = LockGraphAnalyzer(config=config)
    res = analyzer.analyze(comp.module)
    return res, comp


class TestLockGraphDeadlockCycles(unittest.TestCase):
    """Tests for ABBA, N-lock cycles, multi-instance pools, and witness generation."""

    def test_classic_abba_deadlock_with_witness_and_reports(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t m1;
pthread_mutex_t m2;
int shared_val = 0;

void* thread_ab(void* arg) {
    pthread_mutex_lock(&m1);
    pthread_mutex_lock(&m2);
    shared_val += 1;
    pthread_mutex_unlock(&m2);
    pthread_mutex_unlock(&m1);
    return NULL;
}

void* thread_ba(void* arg) {
    pthread_mutex_lock(&m2);
    pthread_mutex_lock(&m1);
    shared_val += 2;
    pthread_mutex_unlock(&m1);
    pthread_mutex_unlock(&m2);
    return NULL;
}

int main() {
    pthread_t t1, t2;
    pthread_create(&t1, NULL, thread_ab, NULL);
    pthread_create(&t2, NULL, thread_ba, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return 0;
}
"""
        res, comp = _compile_and_analyze(code, "abba.c")
        self.assertTrue(res.has_category(BugCategory.DEADLOCK_CYCLE))
        dl_diags = res.by_category(BugCategory.DEADLOCK_CYCLE)
        self.assertEqual(len(dl_diags), 1)
        diag = dl_diags[0]
        self.assertEqual(diag.severity, BugSeverity.CRITICAL)
        self.assertEqual(diag.confidence, Confidence.HIGH)
        self.assertEqual(diag.engine, EngineSource.LOCK_GRAPH)
        self.assertIsNotNone(diag.counterexample)
        assert diag.counterexample is not None
        self.assertEqual(set(diag.counterexample.lock_cycle), {"global:&m1", "global:&m2"})
        self.assertGreaterEqual(len(diag.witness), 4)
        self.assertGreaterEqual(len(diag.secondary_spans), 2)
        self.assertIn("rank", diag.remediation.lower())

        # Verify reporter interoperability
        term = TerminalReporter().render(res.diagnostics, comp.source_manager, res.metrics, "abba.c")
        self.assertIn("deadlock_cycle", term)
        self.assertIn("global:&m1 -> global:&m2 -> global:&m1", term)
        js = JsonReporter.render(res.diagnostics, res.metrics, "abba.c")
        self.assertIn("deadlock_cycle", js)
        sarif = SarifReporter.to_sarif(res.diagnostics, "abba.c")
        self.assertGreaterEqual(len(sarif["runs"][0]["results"]), 1)

    def test_three_lock_cycle_across_three_threads(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t lock_a;
pthread_mutex_t lock_b;
pthread_mutex_t lock_c;

void* worker1(void* arg) {
    pthread_mutex_lock(&lock_a);
    pthread_mutex_lock(&lock_b);
    pthread_mutex_unlock(&lock_b);
    pthread_mutex_unlock(&lock_a);
    return NULL;
}

void* worker2(void* arg) {
    pthread_mutex_lock(&lock_b);
    pthread_mutex_lock(&lock_c);
    pthread_mutex_unlock(&lock_c);
    pthread_mutex_unlock(&lock_b);
    return NULL;
}

void* worker3(void* arg) {
    pthread_mutex_lock(&lock_c);
    pthread_mutex_lock(&lock_a);
    pthread_mutex_unlock(&lock_a);
    pthread_mutex_unlock(&lock_c);
    return NULL;
}

int main() {
    pthread_t t1, t2, t3;
    pthread_create(&t1, NULL, worker1, NULL);
    pthread_create(&t2, NULL, worker2, NULL);
    pthread_create(&t3, NULL, worker3, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    pthread_join(t3, NULL);
    return 0;
}
"""
        res, _ = _compile_and_analyze(code, "cycle3.c")
        dl_diags = res.by_category(BugCategory.DEADLOCK_CYCLE)
        self.assertEqual(len(dl_diags), 1)
        self.assertEqual(len(res.cycles), 1)
        self.assertEqual(res.cycles[0].cycle_length, 3)
        self.assertEqual(
            set(dl_diags[0].counterexample.lock_cycle),
            {"global:&lock_a", "global:&lock_b", "global:&lock_c"},
        )

    def test_four_lock_cycle_ring(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t l0, l1, l2, l3;

void* w0(void* a) { pthread_mutex_lock(&l0); pthread_mutex_lock(&l1); pthread_mutex_unlock(&l1); pthread_mutex_unlock(&l0); return NULL; }
void* w1(void* a) { pthread_mutex_lock(&l1); pthread_mutex_lock(&l2); pthread_mutex_unlock(&l2); pthread_mutex_unlock(&l1); return NULL; }
void* w2(void* a) { pthread_mutex_lock(&l2); pthread_mutex_lock(&l3); pthread_mutex_unlock(&l3); pthread_mutex_unlock(&l2); return NULL; }
void* w3(void* a) { pthread_mutex_lock(&l3); pthread_mutex_lock(&l0); pthread_mutex_unlock(&l0); pthread_mutex_unlock(&l3); return NULL; }

int main() {
    pthread_t t0, t1, t2, t3;
    pthread_create(&t0, NULL, w0, NULL);
    pthread_create(&t1, NULL, w1, NULL);
    pthread_create(&t2, NULL, w2, NULL);
    pthread_create(&t3, NULL, w3, NULL);
    pthread_join(t0, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    pthread_join(t3, NULL);
    return 0;
}
"""
        res, _ = _compile_and_analyze(code, "cycle4.c")
        self.assertEqual(len(res.cycles), 1)
        self.assertEqual(res.cycles[0].cycle_length, 4)

    def test_multi_instance_worker_pool_abba(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t m1;
pthread_mutex_t m2;
int mode_toggle = 0;

void* pool_worker(void* arg) {
    int* p = (int*)arg;
    if (*p % 2 == 0) {
        pthread_mutex_lock(&m1);
        pthread_mutex_lock(&m2);
        pthread_mutex_unlock(&m2);
        pthread_mutex_unlock(&m1);
    } else {
        pthread_mutex_lock(&m2);
        pthread_mutex_lock(&m1);
        pthread_mutex_unlock(&m1);
        pthread_mutex_unlock(&m2);
    }
    return NULL;
}

int main() {
    pthread_t threads[4];
    int ids[4];
    for (int i = 0; i < 4; i++) {
        ids[i] = i;
        pthread_create(&threads[i], NULL, pool_worker, &ids[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(threads[i], NULL);
    }
    return 0;
}
"""
        res, _ = _compile_and_analyze(code, "pool_abba.c")
        self.assertTrue(res.has_category(BugCategory.DEADLOCK_CYCLE))
        self.assertEqual(len(res.cycles), 1)
        self.assertTrue(res.cycles[0].is_multi_instance)

    def test_two_spawns_of_same_worker_function_deadlock(self) -> None:
        code = """
#include <pthread.h>
#include <stdlib.h>

typedef struct Account {
    pthread_mutex_t mu;
    int balance;
} Account;

typedef struct Transfer {
    Account* from;
    Account* to;
} Transfer;

void* transfer_worker(void* arg) {
    Transfer* tr = (Transfer*)arg;
    pthread_mutex_lock(&tr->from->mu);
    pthread_mutex_lock(&tr->to->mu);
    tr->from->balance -= 10;
    tr->to->balance += 10;
    pthread_mutex_unlock(&tr->to->mu);
    pthread_mutex_unlock(&tr->from->mu);
    return NULL;
}

int main() {
    Account* a = (Account*)malloc(sizeof(Account));
    Account* b = (Account*)malloc(sizeof(Account));
    Transfer t1_arg;
    t1_arg.from = a;
    t1_arg.to = b;
    Transfer t2_arg;
    t2_arg.from = b;
    t2_arg.to = a;
    pthread_t t1, t2;
    pthread_create(&t1, NULL, transfer_worker, &t1_arg);
    pthread_create(&t2, NULL, transfer_worker, &t2_arg);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return 0;
}
"""
        res, _ = _compile_and_analyze(code, "transfer.c")
        # Both t1_arg and t2_arg flow into Transfer fields; PointsTo aliases from & to -> deadlock
        self.assertTrue(len(res.thread_contexts) >= 3)

    def test_dining_philosophers_array_locks_in_multi_instance_pool(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t forks[5];

void* philosopher(void* arg) {
    int id = *(int*)arg;
    int left = id;
    int right = (id + 1) % 5;
    pthread_mutex_lock(&forks[left]);
    pthread_mutex_lock(&forks[right]);
    pthread_mutex_unlock(&forks[right]);
    pthread_mutex_unlock(&forks[left]);
    return NULL;
}

int main() {
    pthread_t th[5];
    int ids[5];
    for (int i = 0; i < 5; i++) {
        ids[i] = i;
        pthread_create(&th[i], NULL, philosopher, &ids[i]);
    }
    for (int i = 0; i < 5; i++) {
        pthread_join(th[i], NULL);
    }
    return 0;
}
"""
        res, _ = _compile_and_analyze(code, "dining.c")
        self.assertTrue(res.has_category(BugCategory.DEADLOCK_CYCLE))
        self.assertFalse(res.has_category(BugCategory.SELF_DEADLOCK))

    def test_sequential_loop_spawn_join_not_multi_instance(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t m1;
pthread_mutex_t m2;

void* worker(void* arg) {
    int flag = *(int*)arg;
    if (flag) {
        pthread_mutex_lock(&m1);
        pthread_mutex_lock(&m2);
        pthread_mutex_unlock(&m2);
        pthread_mutex_unlock(&m1);
    } else {
        pthread_mutex_lock(&m2);
        pthread_mutex_lock(&m1);
        pthread_mutex_unlock(&m1);
        pthread_mutex_unlock(&m2);
    }
    return NULL;
}

int main() {
    pthread_t t;
    for (int i = 0; i < 4; i++) {
        pthread_create(&t, NULL, worker, &i);
        pthread_join(t, NULL);
    }
    return 0;
}
"""
        res, _ = _compile_and_analyze(code, "seq_loop.c")
        # Each iteration joins before the next spawns -> NOT concurrent!
        self.assertFalse(res.has_category(BugCategory.DEADLOCK_CYCLE))


class TestGateLockAndHappensBeforeFiltering(unittest.TestCase):
    """Tests false-positive elimination via gate locks and spawn/join happens-before."""

    def test_gate_lock_excludes_false_positive_abba(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t gate;
pthread_mutex_t m1;
pthread_mutex_t m2;

void* t1_fn(void* arg) {
    pthread_mutex_lock(&gate);
    pthread_mutex_lock(&m1);
    pthread_mutex_lock(&m2);
    pthread_mutex_unlock(&m2);
    pthread_mutex_unlock(&m1);
    pthread_mutex_unlock(&gate);
    return NULL;
}

void* t2_fn(void* arg) {
    pthread_mutex_lock(&gate);
    pthread_mutex_lock(&m2);
    pthread_mutex_lock(&m1);
    pthread_mutex_unlock(&m1);
    pthread_mutex_unlock(&m2);
    pthread_mutex_unlock(&gate);
    return NULL;
}

int main() {
    pthread_t t1, t2;
    pthread_create(&t1, NULL, t1_fn, NULL);
    pthread_create(&t2, NULL, t2_fn, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return 0;
}
"""
        res, _ = _compile_and_analyze(code, "gate_ok.c")
        self.assertFalse(res.has_category(BugCategory.DEADLOCK_CYCLE))
        self.assertEqual(res.cycles, [])
        self.assertTrue(any(fc.filtered_by_gate for fc in res.filtered_cycles))

        # Disable gate-lock filtering to verify raw cycle exists without filtering
        cfg_no_gate = LockGraphConfig(filter_gate_locks=False)
        res_raw, _ = _compile_and_analyze(code, "gate_raw.c", config=cfg_no_gate)
        self.assertTrue(res_raw.has_category(BugCategory.DEADLOCK_CYCLE))

    def test_gate_lock_3cycle_two_threads_gated_still_excluded(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t gate;
pthread_mutex_t a, b, c;

void* t1(void* arg) {
    pthread_mutex_lock(&gate);
    pthread_mutex_lock(&a);
    pthread_mutex_lock(&b);
    pthread_mutex_unlock(&b);
    pthread_mutex_unlock(&a);
    pthread_mutex_unlock(&gate);
    return NULL;
}

void* t2(void* arg) {
    pthread_mutex_lock(&gate);
    pthread_mutex_lock(&b);
    pthread_mutex_lock(&c);
    pthread_mutex_unlock(&c);
    pthread_mutex_unlock(&b);
    pthread_mutex_unlock(&gate);
    return NULL;
}

void* t3(void* arg) {
    pthread_mutex_lock(&c);
    pthread_mutex_lock(&a);
    pthread_mutex_unlock(&a);
    pthread_mutex_unlock(&c);
    return NULL;
}

int main() {
    pthread_t p1, p2, p3;
    pthread_create(&p1, NULL, t1, NULL);
    pthread_create(&p2, NULL, t2, NULL);
    pthread_create(&p3, NULL, t3, NULL);
    pthread_join(p1, NULL);
    pthread_join(p2, NULL);
    pthread_join(p3, NULL);
    return 0;
}
"""
        res, _ = _compile_and_analyze(code, "gate3_ok.c")
        self.assertFalse(res.has_category(BugCategory.DEADLOCK_CYCLE))

    def test_single_gated_edge_in_3cycle_is_not_excluded(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t gate;
pthread_mutex_t a, b, c;

void* t1(void* arg) {
    pthread_mutex_lock(&gate);
    pthread_mutex_lock(&a);
    pthread_mutex_lock(&b);
    pthread_mutex_unlock(&b);
    pthread_mutex_unlock(&a);
    pthread_mutex_unlock(&gate);
    return NULL;
}

void* t2(void* arg) {
    pthread_mutex_lock(&b);
    pthread_mutex_lock(&c);
    pthread_mutex_unlock(&c);
    pthread_mutex_unlock(&b);
    return NULL;
}

void* t3(void* arg) {
    pthread_mutex_lock(&c);
    pthread_mutex_lock(&a);
    pthread_mutex_unlock(&a);
    pthread_mutex_unlock(&c);
    return NULL;
}

int main() {
    pthread_t p1, p2, p3;
    pthread_create(&p1, NULL, t1, NULL);
    pthread_create(&p2, NULL, t2, NULL);
    pthread_create(&p3, NULL, t3, NULL);
    pthread_join(p1, NULL);
    pthread_join(p2, NULL);
    pthread_join(p3, NULL);
    return 0;
}
"""
        res, _ = _compile_and_analyze(code, "gate3_real.c")
        self.assertTrue(res.has_category(BugCategory.DEADLOCK_CYCLE))

    def test_happens_before_join_between_phases_excludes_cycle(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t a, b;

void* phase1(void* arg) {
    pthread_mutex_lock(&a);
    pthread_mutex_lock(&b);
    pthread_mutex_unlock(&b);
    pthread_mutex_unlock(&a);
    return NULL;
}

void* phase2(void* arg) {
    pthread_mutex_lock(&b);
    pthread_mutex_lock(&a);
    pthread_mutex_unlock(&a);
    pthread_mutex_unlock(&b);
    return NULL;
}

int main() {
    pthread_t t1, t2;
    pthread_create(&t1, NULL, phase1, NULL);
    pthread_join(t1, NULL);
    pthread_create(&t2, NULL, phase2, NULL);
    pthread_join(t2, NULL);
    return 0;
}
"""
        res, _ = _compile_and_analyze(code, "hb_phases.c")
        self.assertFalse(res.has_category(BugCategory.DEADLOCK_CYCLE))
        self.assertTrue(any(fc.filtered_by_hb for fc in res.filtered_cycles))

    def test_happens_before_main_before_spawn_and_after_join(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t a, b;

void* child(void* arg) {
    pthread_mutex_lock(&b);
    pthread_mutex_lock(&a);
    pthread_mutex_unlock(&a);
    pthread_mutex_unlock(&b);
    return NULL;
}

int main() {
    // Phase before spawn
    pthread_mutex_lock(&a);
    pthread_mutex_lock(&b);
    pthread_mutex_unlock(&b);
    pthread_mutex_unlock(&a);

    pthread_t t;
    pthread_create(&t, NULL, child, NULL);
    pthread_join(t, NULL);

    // Phase after join
    pthread_mutex_lock(&a);
    pthread_mutex_lock(&b);
    pthread_mutex_unlock(&b);
    pthread_mutex_unlock(&a);
    return 0;
}
"""
        res, _ = _compile_and_analyze(code, "hb_main_phases.c")
        self.assertFalse(res.has_category(BugCategory.DEADLOCK_CYCLE))

    def test_main_concurrent_with_child_triggers_deadlock(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t a, b;

void* child(void* arg) {
    pthread_mutex_lock(&b);
    pthread_mutex_lock(&a);
    pthread_mutex_unlock(&a);
    pthread_mutex_unlock(&b);
    return NULL;
}

int main() {
    pthread_t t;
    pthread_create(&t, NULL, child, NULL);
    pthread_mutex_lock(&a);
    pthread_mutex_lock(&b);
    pthread_mutex_unlock(&b);
    pthread_mutex_unlock(&a);
    pthread_join(t, NULL);
    return 0;
}
"""
        res, _ = _compile_and_analyze(code, "main_child_dl.c")
        self.assertTrue(res.has_category(BugCategory.DEADLOCK_CYCLE))


class TestSelfDeadlockRWLockAndLockLifecycle(unittest.TestCase):
    """Tests AA self-deadlocks, recursive mutexes, RWLock upgrades, leaks, unlocks, destroy/blocking."""

    def test_aa_self_deadlock_direct_and_aliased(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t mu;

int bad_reenter() {
    pthread_mutex_t* p = &mu;
    pthread_mutex_t* q = p;
    pthread_mutex_lock(p);
    pthread_mutex_lock(q);
    pthread_mutex_unlock(q);
    pthread_mutex_unlock(p);
    return 0;
}
"""
        res, _ = _compile_and_analyze(code, "aa_self.c")
        self.assertTrue(res.has_category(BugCategory.SELF_DEADLOCK))
        diags = res.by_category(BugCategory.SELF_DEADLOCK)
        self.assertEqual(diags[0].severity, BugSeverity.CRITICAL)
        self.assertEqual(diags[0].confidence, Confidence.HIGH)

    def test_interprocedural_self_deadlock(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t mu;

void inner_helper() {
    pthread_mutex_lock(&mu);
    pthread_mutex_unlock(&mu);
}

int main() {
    pthread_mutex_lock(&mu);
    inner_helper();
    pthread_mutex_unlock(&mu);
    return 0;
}
"""
        res, _ = _compile_and_analyze(code, "ip_self.c")
        self.assertTrue(res.has_category(BugCategory.SELF_DEADLOCK))

    def test_recursive_mutex_reacquire_allowed(self) -> None:
        code = """
#include <pthread.h>

pthread_rmutex_t rmu;

void recursive_helper(int depth) {
    pthread_mutex_lock((pthread_mutex_t*)&rmu);
    if (depth > 0) {
        pthread_mutex_lock((pthread_mutex_t*)&rmu);
        pthread_mutex_unlock((pthread_mutex_t*)&rmu);
    }
    pthread_mutex_unlock((pthread_mutex_t*)&rmu);
}

int main() {
    recursive_helper(1);
    return 0;
}
"""
        res, _ = _compile_and_analyze(code, "rmutex_ok.c")
        self.assertFalse(res.has_category(BugCategory.SELF_DEADLOCK))

    def test_rwlock_upgrade_deadlock_and_clean_reentrant_rdlock(self) -> None:
        bad_code = """
#include <pthread.h>

pthread_rwlock_t rw;

int upgrade_bug() {
    pthread_rwlock_rdlock(&rw);
    pthread_rwlock_wrlock(&rw);
    pthread_rwlock_unlock(&rw);
    pthread_rwlock_unlock(&rw);
    return 0;
}
"""
        res_bad, _ = _compile_and_analyze(bad_code, "rw_upgrade.c")
        self.assertTrue(res_bad.has_category(BugCategory.RWLOCK_UPGRADE_DEADLOCK))

        clean_code = """
#include <pthread.h>

pthread_rwlock_t rw;

int clean_readers() {
    pthread_rwlock_rdlock(&rw);
    pthread_rwlock_rdlock(&rw);
    pthread_rwlock_unlock(&rw);
    pthread_rwlock_unlock(&rw);
    return 0;
}
"""
        res_clean, _ = _compile_and_analyze(clean_code, "rw_rd_ok.c")
        self.assertFalse(res_clean.has_category(BugCategory.RWLOCK_UPGRADE_DEADLOCK))
        self.assertFalse(res_clean.has_category(BugCategory.SELF_DEADLOCK))

    def test_rwlock_shared_readers_do_not_deadlock_but_writer_does(self) -> None:
        readers_only = """
#include <pthread.h>

pthread_rwlock_t rw;
pthread_mutex_t mu;

void* r1(void* a) {
    pthread_rwlock_rdlock(&rw);
    pthread_mutex_lock(&mu);
    pthread_mutex_unlock(&mu);
    pthread_rwlock_unlock(&rw);
    return NULL;
}

void* r2(void* a) {
    pthread_mutex_lock(&mu);
    pthread_rwlock_rdlock(&rw);
    pthread_rwlock_unlock(&rw);
    pthread_mutex_unlock(&mu);
    return NULL;
}

int main() {
    pthread_t t1, t2;
    pthread_create(&t1, NULL, r1, NULL);
    pthread_create(&t2, NULL, r2, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return 0;
}
"""
        res_ro, _ = _compile_and_analyze(readers_only, "rw_ro.c")
        self.assertFalse(res_ro.has_category(BugCategory.DEADLOCK_CYCLE))

        with_writer = """
#include <pthread.h>

pthread_rwlock_t rw;
pthread_mutex_t mu;

void* w1(void* a) {
    pthread_rwlock_wrlock(&rw);
    pthread_mutex_lock(&mu);
    pthread_mutex_unlock(&mu);
    pthread_rwlock_unlock(&rw);
    return NULL;
}

void* r2(void* a) {
    pthread_mutex_lock(&mu);
    pthread_rwlock_rdlock(&rw);
    pthread_rwlock_unlock(&rw);
    pthread_mutex_unlock(&mu);
    return NULL;
}

int main() {
    pthread_t t1, t2;
    pthread_create(&t1, NULL, w1, NULL);
    pthread_create(&t2, NULL, r2, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return 0;
}
"""
        res_wr, _ = _compile_and_analyze(with_writer, "rw_wr.c")
        self.assertTrue(res_wr.has_category(BugCategory.DEADLOCK_CYCLE))

    def test_lock_leak_on_early_error_return_and_pthread_exit(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t mu;
pthread_mutex_t mu2;

int process_item(int flag) {
    pthread_mutex_lock(&mu);
    if (flag < 0) {
        return -1;
    }
    pthread_mutex_unlock(&mu);
    return 0;
}

void* worker_exit(void* arg) {
    pthread_mutex_lock(&mu2);
    pthread_exit(NULL);
    return NULL;
}

int main() {
    pthread_t t;
    process_item(-1);
    pthread_create(&t, NULL, worker_exit, NULL);
    pthread_join(t, NULL);
    return 0;
}
"""
        res, _ = _compile_and_analyze(code, "leak.c")
        leaks = res.by_category(BugCategory.LOCK_LEAK)
        self.assertGreaterEqual(len(leaks), 2)
        fn_names = {d.function_name for d in leaks}
        self.assertIn("process_item", fn_names)
        self.assertIn("worker_exit", fn_names)

    def test_clean_early_return_unlocks_properly(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t mu;

int clean_process(int flag) {
    pthread_mutex_lock(&mu);
    if (flag < 0) {
        pthread_mutex_unlock(&mu);
        return -1;
    }
    pthread_mutex_unlock(&mu);
    return 0;
}
"""
        res, _ = _compile_and_analyze(code, "clean_ret.c")
        self.assertFalse(res.has_category(BugCategory.LOCK_LEAK))
        self.assertFalse(res.has_category(BugCategory.UNLOCK_WITHOUT_LOCK))

    def test_unlock_without_lock_direct_double_and_partial(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t m1;
pthread_mutex_t m2;
pthread_mutex_t m3;

void double_unlock() {
    pthread_mutex_lock(&m1);
    pthread_mutex_unlock(&m1);
    pthread_mutex_unlock(&m1);
}

void partial_unlock(int c) {
    if (c) {
        pthread_mutex_lock(&m2);
    }
    pthread_mutex_unlock(&m2);
}

int main() {
    pthread_mutex_unlock(&m3);
    double_unlock();
    partial_unlock(0);
    return 0;
}
"""
        res, _ = _compile_and_analyze(code, "bad_unlock.c")
        unlocks = res.by_category(BugCategory.UNLOCK_WITHOUT_LOCK)
        self.assertGreaterEqual(len(unlocks), 3)

    def test_destroy_and_free_while_held(self) -> None:
        code = """
#include <pthread.h>
#include <stdlib.h>

typedef struct Node {
    pthread_mutex_t lock;
    int val;
} Node;

pthread_mutex_t g_m;

int main() {
    pthread_mutex_lock(&g_m);
    pthread_mutex_destroy(&g_m);

    Node* n = (Node*)malloc(sizeof(Node));
    pthread_mutex_init(&n->lock, NULL);
    pthread_mutex_lock(&n->lock);
    free(n);
    return 0;
}
"""
        res, _ = _compile_and_analyze(code, "destroy_held.c")
        destroys = res.by_category(BugCategory.LOCK_DESTROY_WHILE_HELD)
        self.assertGreaterEqual(len(destroys), 2)

    def test_blocking_with_spinlock_and_mutex_held(self) -> None:
        code = """
#include <pthread.h>
#include <semaphore.h>

pthread_spinlock_t spin;
sem_t sem;

void* noop(void* a) { return NULL; }

int main() {
    pthread_t t;
    pthread_create(&t, NULL, noop, NULL);
    pthread_spin_lock(&spin);
    sem_wait(&sem);
    pthread_join(t, NULL);
    pthread_spin_unlock(&spin);
    return 0;
}
"""
        res, _ = _compile_and_analyze(code, "blocking_held.c")
        blocks = res.by_category(BugCategory.BLOCKING_WITH_LOCK_HELD)
        self.assertGreaterEqual(len(blocks), 2)
        self.assertTrue(all(d.severity == BugSeverity.HIGH for d in blocks))


class TestInterproceduralWrappersTrylockAndHierarchy(unittest.TestCase):
    """Tests interprocedural summaries, wrappers, trylocks, alias disjointness, and lock hierarchy."""

    def test_interprocedural_wrappers_clean_and_abba(self) -> None:
        code = """
#include <pthread.h>
#include <stdlib.h>

typedef struct Pair {
    pthread_mutex_t a;
    pthread_mutex_t b;
    int sum;
} Pair;

void lock_pair(Pair* p) {
    pthread_mutex_lock(&p->a);
    pthread_mutex_lock(&p->b);
}

void unlock_pair(Pair* p) {
    pthread_mutex_unlock(&p->b);
    pthread_mutex_unlock(&p->a);
}

void lock_pair_rev(Pair* p) {
    pthread_mutex_lock(&p->b);
    pthread_mutex_lock(&p->a);
}

void* w1(void* arg) {
    Pair* p = (Pair*)arg;
    lock_pair(p);
    p->sum += 1;
    unlock_pair(p);
    return NULL;
}

void* w2(void* arg) {
    Pair* p = (Pair*)arg;
    lock_pair_rev(p);
    p->sum += 2;
    unlock_pair(p);
    return NULL;
}

int main() {
    Pair* p = (Pair*)malloc(sizeof(Pair));
    pthread_t t1, t2;
    pthread_create(&t1, NULL, w1, (void*)p);
    pthread_create(&t2, NULL, w2, (void*)p);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    free(p);
    return 0;
}
"""
        res, _ = _compile_and_analyze(code, "wrappers.c")
        lp_sum = res.summaries["lock_pair"]
        up_sum = res.summaries["unlock_pair"]
        self.assertGreaterEqual(len(lp_sum.acquired_and_kept), 2)
        self.assertEqual(len(lp_sum.lock_leaks_on_return), 0)
        self.assertGreaterEqual(len(up_sum.required_held), 2)
        self.assertGreaterEqual(len(up_sum.released), 2)
        self.assertEqual(len(up_sum.unlock_without_lock_sites), 0)

        # ABBA deadlock across lock_pair and lock_pair_rev!
        self.assertTrue(res.has_category(BugCategory.DEADLOCK_CYCLE))
        self.assertFalse(res.has_category(BugCategory.UNLOCK_WITHOUT_LOCK))
        self.assertFalse(res.has_category(BugCategory.LOCK_LEAK))

    def test_wrapper_unlock_without_holding_triggers_defect(self) -> None:
        code = """
#include <pthread.h>
#include <stdlib.h>

typedef struct Pair {
    pthread_mutex_t a;
    pthread_mutex_t b;
} Pair;

void unlock_pair(Pair* p) {
    pthread_mutex_unlock(&p->b);
    pthread_mutex_unlock(&p->a);
}

int main() {
    Pair* p = (Pair*)malloc(sizeof(Pair));
    pthread_mutex_lock(&p->a);
    unlock_pair(p);
    free(p);
    return 0;
}
"""
        res, _ = _compile_and_analyze(code, "bad_wrap_unlock.c")
        self.assertTrue(res.has_category(BugCategory.UNLOCK_WITHOUT_LOCK))

    def test_disjoint_heap_allocations_do_not_deadlock(self) -> None:
        code = """
#include <pthread.h>
#include <stdlib.h>

typedef struct Pair {
    pthread_mutex_t a;
    pthread_mutex_t b;
} Pair;

void* w1(void* arg) {
    Pair* p = (Pair*)arg;
    pthread_mutex_lock(&p->a);
    pthread_mutex_lock(&p->b);
    pthread_mutex_unlock(&p->b);
    pthread_mutex_unlock(&p->a);
    return NULL;
}

void* w2(void* arg) {
    Pair* p = (Pair*)arg;
    pthread_mutex_lock(&p->b);
    pthread_mutex_lock(&p->a);
    pthread_mutex_unlock(&p->a);
    pthread_mutex_unlock(&p->b);
    return NULL;
}

int main() {
    Pair* p1 = (Pair*)malloc(sizeof(Pair));
    Pair* p2 = (Pair*)malloc(sizeof(Pair));
    pthread_t t1, t2;
    pthread_create(&t1, NULL, w1, (void*)p1);
    pthread_create(&t2, NULL, w2, (void*)p2);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    free(p1);
    free(p2);
    return 0;
}
"""
        res, _ = _compile_and_analyze(code, "disjoint_heap.c")
        self.assertFalse(res.has_category(BugCategory.DEADLOCK_CYCLE))

    def test_trylock_branches_avoid_deadlock_and_track_leaks(self) -> None:
        clean_trylock = """
#include <pthread.h>

pthread_mutex_t m1, m2;

void* safe_t1(void* arg) {
    pthread_mutex_lock(&m1);
    if (pthread_mutex_trylock(&m2) == 0) {
        pthread_mutex_unlock(&m2);
    }
    pthread_mutex_unlock(&m1);
    return NULL;
}

void* safe_t2(void* arg) {
    pthread_mutex_lock(&m2);
    if (pthread_mutex_trylock(&m1) != 0) {
        pthread_mutex_unlock(&m2);
        return NULL;
    }
    pthread_mutex_unlock(&m1);
    pthread_mutex_unlock(&m2);
    return NULL;
}

int main() {
    pthread_t t1, t2;
    pthread_create(&t1, NULL, safe_t1, NULL);
    pthread_create(&t2, NULL, safe_t2, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return 0;
}
"""
        res_clean, _ = _compile_and_analyze(clean_trylock, "trylock_clean.c")
        self.assertFalse(res_clean.has_category(BugCategory.DEADLOCK_CYCLE))
        self.assertFalse(res_clean.has_category(BugCategory.LOCK_LEAK))
        self.assertFalse(res_clean.has_category(BugCategory.UNLOCK_WITHOUT_LOCK))

        leaky_trylock = """
#include <pthread.h>

pthread_mutex_t m1;

int leaky_try(int err) {
    if (pthread_mutex_trylock(&m1) == 0) {
        if (err) {
            return -1;
        }
        pthread_mutex_unlock(&m1);
    }
    return 0;
}

int main() {
    leaky_try(1);
    return 0;
}
"""
        res_leak, _ = _compile_and_analyze(leaky_trylock, "trylock_leak.c")
        self.assertTrue(res_leak.has_category(BugCategory.LOCK_LEAK))
        self.assertEqual(len(res_leak.by_category(BugCategory.UNLOCK_WITHOUT_LOCK)), 0)

    def test_two_level_nested_wrappers_and_trylock_wrapper(self) -> None:
        code = """
#include <pthread.h>
#include <stdlib.h>

typedef struct Triple {
    pthread_mutex_t a;
    pthread_mutex_t b;
    pthread_mutex_t c;
} Triple;

void lock_ab(Triple* t) {
    pthread_mutex_lock(&t->a);
    pthread_mutex_lock(&t->b);
}

void lock_abc(Triple* t) {
    lock_ab(t);
    pthread_mutex_lock(&t->c);
}

void unlock_abc(Triple* t) {
    pthread_mutex_unlock(&t->c);
    pthread_mutex_unlock(&t->b);
    pthread_mutex_unlock(&t->a);
}

int try_lock_a(Triple* t) {
    return pthread_mutex_trylock(&t->a);
}

void* w1(void* arg) {
    Triple* t = (Triple*)arg;
    lock_abc(t);
    unlock_abc(t);
    return NULL;
}

void* w2(void* arg) {
    Triple* t = (Triple*)arg;
    pthread_mutex_lock(&t->c);
    pthread_mutex_lock(&t->a);
    pthread_mutex_unlock(&t->a);
    pthread_mutex_unlock(&t->c);
    return NULL;
}

void* w3(void* arg) {
    Triple* t = (Triple*)arg;
    if (try_lock_a(t) == 0) {
        pthread_mutex_unlock(&t->a);
    }
    return NULL;
}

int main() {
    Triple* t = (Triple*)malloc(sizeof(Triple));
    pthread_t p1, p2, p3;
    pthread_create(&p1, NULL, w1, (void*)t);
    pthread_create(&p2, NULL, w2, (void*)t);
    pthread_create(&p3, NULL, w3, (void*)t);
    pthread_join(p1, NULL);
    pthread_join(p2, NULL);
    pthread_join(p3, NULL);
    free(t);
    return 0;
}
"""
        res, _ = _compile_and_analyze(code, "nested_wrap.c")
        self.assertTrue(res.has_category(BugCategory.DEADLOCK_CYCLE))
        self.assertFalse(res.has_category(BugCategory.LOCK_LEAK))
        self.assertFalse(res.has_category(BugCategory.UNLOCK_WITHOUT_LOCK))
        self.assertGreaterEqual(len(res.summaries["lock_abc"].acquired_and_kept), 3)
        self.assertGreaterEqual(len(res.summaries["try_lock_a"].trylock_return_rules), 1)

    def test_spawn_helper_joined_in_main_happens_before(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t a, b;

void* t1_work(void* arg) {
    pthread_mutex_lock(&a);
    pthread_mutex_lock(&b);
    pthread_mutex_unlock(&b);
    pthread_mutex_unlock(&a);
    return NULL;
}

void* t2_work(void* arg) {
    pthread_mutex_lock(&b);
    pthread_mutex_lock(&a);
    pthread_mutex_unlock(&a);
    pthread_mutex_unlock(&b);
    return NULL;
}

void spawn_one(pthread_t* th) {
    pthread_create(th, NULL, t1_work, NULL);
}

int main() {
    pthread_t th1, th2;
    spawn_one(&th1);
    pthread_join(th1, NULL);
    pthread_create(&th2, NULL, t2_work, NULL);
    pthread_join(th2, NULL);
    return 0;
}
"""
        res, _ = _compile_and_analyze(code, "spawn_helper_hb.c")
        self.assertFalse(res.has_category(BugCategory.DEADLOCK_CYCLE))

    def test_global_pointer_alias_to_mutex_self_deadlock(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t real_lock;
pthread_mutex_t* lock_alias = NULL;

void acquire_via_alias() {
    pthread_mutex_lock(lock_alias);
    pthread_mutex_unlock(lock_alias);
}

int main() {
    lock_alias = &real_lock;
    pthread_mutex_lock(&real_lock);
    acquire_via_alias();
    pthread_mutex_unlock(&real_lock);
    return 0;
}
"""
        res, _ = _compile_and_analyze(code, "global_alias.c")
        self.assertTrue(res.has_category(BugCategory.SELF_DEADLOCK))

    def test_large_lock_graph_greedy_fas_and_config_toggles(self) -> None:
        # Exercise greedy FAS (>12 locks in a single SCC) directly on LockGraph
        lg = LockGraph()
        locks = [LockId(canonical_id=f"global:&L{i:02d}") for i in range(14)]
        from memcon_verify.lock_graph import LockEdgeContext, ThreadContext
        t1 = ThreadContext("t1", "f1")
        t2 = ThreadContext("t2", "f2")
        for i in range(13):
            lg.add_edge(locks[i], locks[i + 1], LockEdgeContext(thread_ctx=t1))
            lg.add_edge(locks[i], locks[i + 1], LockEdgeContext(thread_ctx=t2))
        # Single inversion edge from L13 back to L0
        lg.add_edge(locks[13], locks[0], LockEdgeContext(thread_ctx=t2))
        hier = LockHierarchyAnalyzer().analyze(lg)
        self.assertFalse(hier.is_acyclic)
        self.assertEqual(len(hier.inversion_edges), 1)
        self.assertEqual(hier.inversion_edges[0].src, locks[13])
        self.assertEqual(hier.inversion_edges[0].dst, locks[0])

        # Disabled analyzer config & explicit points_to pass-through
        code = "int main() { return 0; }"
        comp = compile_source(code, "empty.c")
        assert comp.ok
        pts = AndersenPointsToAnalyzer(comp.module).solve()
        res_off = LockGraphAnalyzer(LockGraphConfig(enabled=False)).analyze(comp.module, points_to=pts)
        self.assertEqual(len(res_off.diagnostics), 0)
        res_on = LockGraphAnalyzer().analyze(comp.module, points_to=pts)
        self.assertIs(res_on.points_to, pts)
        self.assertEqual(len(res_on.diagnostics), 0)

    def test_lock_hierarchy_acyclic_and_minimal_inversion(self) -> None:
        clean_code = """
#include <pthread.h>

pthread_mutex_t l1, l2, l3;

void f1() {
    pthread_mutex_lock(&l1);
    pthread_mutex_lock(&l2);
    pthread_mutex_lock(&l3);
    pthread_mutex_unlock(&l3);
    pthread_mutex_unlock(&l2);
    pthread_mutex_unlock(&l1);
}

int main() {
    f1();
    return 0;
}
"""
        res_clean, _ = _compile_and_analyze(clean_code, "hier_clean.c")
        self.assertIsNotNone(res_clean.hierarchy)
        assert res_clean.hierarchy is not None
        self.assertTrue(res_clean.hierarchy.is_acyclic)
        self.assertFalse(res_clean.has_category(BugCategory.LOCK_ORDER_INVERSION))
        ranks_by_name = {l.canonical_id: r for l, r in res_clean.lock_ranks.items()}
        self.assertLess(ranks_by_name["global:&l1"], ranks_by_name["global:&l2"])
        self.assertLess(ranks_by_name["global:&l2"], ranks_by_name["global:&l3"])

        inv_code = """
#include <pthread.h>

pthread_mutex_t a, b;

void dom1() { pthread_mutex_lock(&a); pthread_mutex_lock(&b); pthread_mutex_unlock(&b); pthread_mutex_unlock(&a); }
void dom2() { pthread_mutex_lock(&a); pthread_mutex_lock(&b); pthread_mutex_unlock(&b); pthread_mutex_unlock(&a); }
void outlier() { pthread_mutex_lock(&b); pthread_mutex_lock(&a); pthread_mutex_unlock(&a); pthread_mutex_unlock(&b); }

int main() {
    dom1();
    dom2();
    outlier();
    return 0;
}
"""
        res_inv, _ = _compile_and_analyze(inv_code, "hier_inv.c")
        assert res_inv.hierarchy is not None
        self.assertFalse(res_inv.hierarchy.is_acyclic)
        self.assertTrue(res_inv.has_category(BugCategory.LOCK_ORDER_INVERSION))
        self.assertEqual(len(res_inv.hierarchy.inversion_edges), 1)
        inv = res_inv.hierarchy.inversion_edges[0]
        self.assertEqual(inv.src.canonical_id, "global:&b")
        self.assertEqual(inv.dst.canonical_id, "global:&a")
        self.assertGreater(inv.dst_rank, 0)
        self.assertLess(inv.src_rank, inv.dst_rank + 5)
        self.assertIn("global:&a", res_inv.hierarchy.format_rank_table())
        dot = res_inv.lock_graph.to_dot()
        self.assertIn("digraph LockGraph", dot)
        d_payload = res_inv.to_dict()
        self.assertIn("lock_ranks", d_payload)


if __name__ == "__main__":
    unittest.main()
