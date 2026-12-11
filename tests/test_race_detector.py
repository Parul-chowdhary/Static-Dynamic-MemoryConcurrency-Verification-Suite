"""Comprehensive test suite for Static Data-Race, Atomicity, Order, and CondVar Analysis."""

from __future__ import annotations

import unittest

from memcon_verify.core.diagnostics import BugCategory, BugSeverity, Confidence, EngineSource
from memcon_verify.frontend import compile_source
from memcon_verify.lock_graph import LockGraphAnalysisResult, LockGraphAnalyzer


def _compile_and_analyze(source: str, file_id: str = "test_race.c") -> LockGraphAnalysisResult:
    comp = compile_source(source, file_id=file_id)
    assert comp.ok, f"Compilation failed: {[d.message for d in comp.diagnostics]} {comp.ir_verification_errors}"
    return LockGraphAnalyzer().analyze(comp.module)


class TestStaticDataRaceDetection(unittest.TestCase):
    """Tests for lockset intersection, RWLock modes, field sensitivity, HB exclusion, and atomics."""

    def test_unsynchronized_global_data_race_vs_clean_read_only(self) -> None:
        racy_code = """
#include <pthread.h>

int g_counter = 0;

void* writer1(void* arg) {
    g_counter += 1;
    return NULL;
}

void* reader2(void* arg) {
    int local = g_counter;
    return NULL;
}

int main() {
    pthread_t t1, t2;
    pthread_create(&t1, NULL, writer1, NULL);
    pthread_create(&t2, NULL, reader2, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return 0;
}
"""
        res = _compile_and_analyze(racy_code, "race_wr.c")
        self.assertTrue(res.has_category(BugCategory.DATA_RACE))
        races = res.by_category(BugCategory.DATA_RACE)
        self.assertEqual(len(races), 1)
        self.assertEqual(races[0].severity, BugSeverity.HIGH)
        self.assertEqual(races[0].confidence, Confidence.HIGH)
        self.assertEqual(races[0].engine, EngineSource.LOCK_GRAPH)
        self.assertGreaterEqual(len(races[0].witness), 2)
        self.assertGreaterEqual(len(races[0].secondary_spans), 1)

        read_only_code = """
#include <pthread.h>

int g_config = 42;

void* reader_a(void* arg) {
    int a = g_config + 1;
    return NULL;
}

void* reader_b(void* arg) {
    int b = g_config + 2;
    return NULL;
}

int main() {
    pthread_t t1, t2;
    pthread_create(&t1, NULL, reader_a, NULL);
    pthread_create(&t2, NULL, reader_b, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return 0;
}
"""
        res_ro = _compile_and_analyze(read_only_code, "ro_clean.c")
        self.assertFalse(res_ro.has_category(BugCategory.DATA_RACE))

    def test_mutex_protected_code_and_wrapper_protection_are_clean(self) -> None:
        code = """
#include <pthread.h>
#include <stdlib.h>

typedef struct SharedBox {
    pthread_mutex_t mu;
    int value;
} SharedBox;

void lock_box(SharedBox* b) {
    pthread_mutex_lock(&b->mu);
}

void unlock_box(SharedBox* b) {
    pthread_mutex_unlock(&b->mu);
}

void* worker(void* arg) {
    SharedBox* b = (SharedBox*)arg;
    lock_box(b);
    b->value += 1;
    unlock_box(b);
    return NULL;
}

int main() {
    SharedBox* box = (SharedBox*)malloc(sizeof(SharedBox));
    box->value = 0;
    pthread_t t1, t2;
    pthread_create(&t1, NULL, worker, (void*)box);
    pthread_create(&t2, NULL, worker, (void*)box);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    int final_val = box->value;
    free(box);
    return final_val;
}
"""
        res = _compile_and_analyze(code, "protected_box.c")
        self.assertFalse(res.has_category(BugCategory.DATA_RACE))
        self.assertFalse(res.has_category(BugCategory.DEADLOCK_CYCLE))
        self.assertTrue(any(rc.status == "protected_by_lock" for rc in res.race_candidates))

    def test_disjoint_struct_fields_and_thread_private_locals_no_race(self) -> None:
        code = """
#include <pthread.h>
#include <stdlib.h>

typedef struct SplitState {
    int left_sum;
    int right_sum;
} SplitState;

void* left_worker(void* arg) {
    SplitState* s = (SplitState*)arg;
    int* scratch = (int*)malloc(sizeof(int) * 4);
    scratch[0] = 10;
    s->left_sum = scratch[0];
    free(scratch);
    return NULL;
}

void* right_worker(void* arg) {
    SplitState* s = (SplitState*)arg;
    int* scratch = (int*)malloc(sizeof(int) * 4);
    scratch[0] = 20;
    s->right_sum = scratch[0];
    free(scratch);
    return NULL;
}

int main() {
    SplitState* st = (SplitState*)malloc(sizeof(SplitState));
    st->left_sum = 0;
    st->right_sum = 0;
    pthread_t t1, t2;
    pthread_create(&t1, NULL, left_worker, (void*)st);
    pthread_create(&t2, NULL, right_worker, (void*)st);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    int total = st->left_sum + st->right_sum;
    free(st);
    return total;
}
"""
        res = _compile_and_analyze(code, "disjoint_fields.c")
        self.assertFalse(res.has_category(BugCategory.DATA_RACE))

    def test_multi_instance_worker_pool_race_vs_private_alloc(self) -> None:
        racy_pool = """
#include <pthread.h>
#include <stdlib.h>

int pool_total = 0;

void* pool_task(void* arg) {
    int* local_tmp = (int*)malloc(sizeof(int));
    *local_tmp = 1;
    pool_total += *local_tmp;
    free(local_tmp);
    return NULL;
}

int main() {
    pthread_t th[4];
    for (int i = 0; i < 4; i++) {
        pthread_create(&th[i], NULL, pool_task, NULL);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
    }
    return pool_total;
}
"""
        res = _compile_and_analyze(racy_pool, "pool_race.c")
        self.assertTrue(res.has_category(BugCategory.DATA_RACE))
        races = res.by_category(BugCategory.DATA_RACE)
        self.assertEqual(len(races), 1)
        self.assertIn("global:&pool_total", races[0].message)

    def test_rwlock_wrlock_protects_rdlock_but_write_under_rdlock_races(self) -> None:
        clean_rw = """
#include <pthread.h>

pthread_rwlock_t rw;
int shared_record = 0;

void* writer(void* arg) {
    pthread_rwlock_wrlock(&rw);
    shared_record = 99;
    pthread_rwlock_unlock(&rw);
    return NULL;
}

void* reader(void* arg) {
    pthread_rwlock_rdlock(&rw);
    int v = shared_record;
    pthread_rwlock_unlock(&rw);
    return NULL;
}

int main() {
    pthread_t t1, t2;
    pthread_create(&t1, NULL, writer, NULL);
    pthread_create(&t2, NULL, reader, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return 0;
}
"""
        res_clean = _compile_and_analyze(clean_rw, "rw_clean.c")
        self.assertFalse(res_clean.has_category(BugCategory.DATA_RACE))

        buggy_rw = """
#include <pthread.h>

pthread_rwlock_t rw;
int shared_record = 0;

void* bad_writer(void* arg) {
    pthread_rwlock_rdlock(&rw);
    shared_record = 99;
    pthread_rwlock_unlock(&rw);
    return NULL;
}

void* reader(void* arg) {
    pthread_rwlock_rdlock(&rw);
    int v = shared_record;
    pthread_rwlock_unlock(&rw);
    return NULL;
}

int main() {
    pthread_t t1, t2;
    pthread_create(&t1, NULL, bad_writer, NULL);
    pthread_create(&t2, NULL, reader, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return 0;
}
"""
        res_buggy = _compile_and_analyze(buggy_rw, "rw_bad_write.c")
        self.assertTrue(res_buggy.has_category(BugCategory.DATA_RACE))
        self.assertTrue(res_buggy.by_category(BugCategory.DATA_RACE)[0].metadata.get("rwlock_rdlock_write"))

    def test_happens_before_init_before_spawn_and_read_after_join(self) -> None:
        code = """
#include <pthread.h>

int g_val = 0;

void* worker1(void* arg) {
    g_val = 100;
    return NULL;
}

void* worker2(void* arg) {
    g_val = 200;
    return NULL;
}

int main() {
    g_val = 10;  // init before spawn
    pthread_t t1, t2;
    pthread_create(&t1, NULL, worker1, NULL);
    pthread_join(t1, NULL);
    // Ordered phase between joins
    int mid = g_val;
    pthread_create(&t2, NULL, worker2, NULL);
    pthread_join(t2, NULL);
    return mid + g_val;
}
"""
        res = _compile_and_analyze(code, "hb_clean.c")
        self.assertFalse(res.has_category(BugCategory.DATA_RACE))
        self.assertTrue(any(rc.status == "ordered_by_hb" for rc in res.race_candidates))

    def test_atomic_ops_clean_vs_mixed_atomic_nonatomic_race(self) -> None:
        atomic_clean = """
#include <pthread.h>
#include <stdatomic.h>

atomic_int a_cnt;

void* inc(void* arg) {
    atomic_fetch_add(&a_cnt, 1);
    return NULL;
}

int main() {
    pthread_t t1, t2;
    pthread_create(&t1, NULL, inc, NULL);
    pthread_create(&t2, NULL, inc, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return atomic_load(&a_cnt);
}
"""
        res_clean = _compile_and_analyze(atomic_clean, "atomic_ok.c")
        self.assertFalse(res_clean.has_category(BugCategory.DATA_RACE))

        mixed_bad = """
#include <pthread.h>
#include <stdatomic.h>

int mixed_x = 0;

void* t_atomic(void* arg) {
    atomic_store(&mixed_x, 5);
    return NULL;
}

void* t_plain(void* arg) {
    int y = mixed_x;
    return NULL;
}

int main() {
    pthread_t t1, t2;
    pthread_create(&t1, NULL, t_atomic, NULL);
    pthread_create(&t2, NULL, t_plain, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return 0;
}
"""
        res_mixed = _compile_and_analyze(mixed_bad, "mixed_race.c")
        self.assertTrue(res_mixed.has_category(BugCategory.DATA_RACE))

    def test_drop_lock_reacquire_helper_detects_unlocked_window_race(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t mu;
int shared_num = 0;

void helper_with_gap() {
    shared_num = 1;           // mu is held here from caller
    pthread_mutex_unlock(&mu);
    shared_num = 2;           // mu is NOT held here -> race!
    pthread_mutex_lock(&mu);
    shared_num = 3;           // mu is held again
}

void* t1(void* a) {
    pthread_mutex_lock(&mu);
    helper_with_gap();
    pthread_mutex_unlock(&mu);
    return NULL;
}

void* t2(void* a) {
    pthread_mutex_lock(&mu);
    int x = shared_num;
    pthread_mutex_unlock(&mu);
    return NULL;
}

int main() {
    pthread_t p1, p2;
    pthread_create(&p1, NULL, t1, NULL);
    pthread_create(&p2, NULL, t2, NULL);
    pthread_join(p1, NULL);
    pthread_join(p2, NULL);
    return 0;
}
"""
        res = _compile_and_analyze(code, "gap_helper.c")
        races = res.by_category(BugCategory.DATA_RACE)
        self.assertEqual(len(races), 1)
        # Only line with `shared_num = 2;` should race!
        self.assertEqual(races[0].span.start.line, 10)


class TestAtomicityOrderAndCondVarChecks(unittest.TestCase):
    """Tests atomicity violations, thread ordering violations, and condvar misuse."""

    def test_split_critical_section_rmw_atomicity_violation(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t mu;
int balance = 100;

void* deposit(void* arg) {
    pthread_mutex_lock(&mu);
    int cur = balance;
    pthread_mutex_unlock(&mu);

    pthread_mutex_lock(&mu);
    balance = cur + 50;
    pthread_mutex_unlock(&mu);
    return NULL;
}

void* auditor(void* arg) {
    pthread_mutex_lock(&mu);
    balance += 10;
    pthread_mutex_unlock(&mu);
    return NULL;
}

int main() {
    pthread_t t1, t2;
    pthread_create(&t1, NULL, deposit, NULL);
    pthread_create(&t2, NULL, auditor, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return 0;
}
"""
        res = _compile_and_analyze(code, "atom_split.c")
        self.assertFalse(res.has_category(BugCategory.DATA_RACE))
        self.assertTrue(res.has_category(BugCategory.ATOMICITY_VIOLATION))
        atom = res.by_category(BugCategory.ATOMICITY_VIOLATION)[0]
        self.assertEqual(atom.metadata.get("pattern"), "split_critical_section")

    def test_toctou_check_then_act_atomicity_violation_vs_double_checked(self) -> None:
        toctou_code = """
#include <pthread.h>

pthread_mutex_t mu;
int stock = 5;

void* buyer(void* arg) {
    pthread_mutex_lock(&mu);
    int available = (stock > 0);
    pthread_mutex_unlock(&mu);

    if (available) {
        pthread_mutex_lock(&mu);
        stock = stock - 1;
        pthread_mutex_unlock(&mu);
    }
    return NULL;
}

int main() {
    pthread_t th[2];
    for (int i = 0; i < 2; i++) {
        pthread_create(&th[i], NULL, buyer, NULL);
    }
    for (int i = 0; i < 2; i++) {
        pthread_join(th[i], NULL);
    }
    return 0;
}
"""
        res_toctou = _compile_and_analyze(toctou_code, "toctou.c")
        self.assertTrue(res_toctou.has_category(BugCategory.ATOMICITY_VIOLATION))

        dcl_code = """
#include <pthread.h>

pthread_mutex_t mu;
int initialized = 0;

void* init_once(void* arg) {
    if (!initialized) {
        pthread_mutex_lock(&mu);
        if (!initialized) {
            initialized = 1;
        }
        pthread_mutex_unlock(&mu);
    }
    return NULL;
}

int main() {
    pthread_t t1, t2;
    pthread_create(&t1, NULL, init_once, NULL);
    pthread_create(&t2, NULL, init_once, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return 0;
}
"""
        res_dcl = _compile_and_analyze(dcl_code, "dcl.c")
        self.assertFalse(res_dcl.has_category(BugCategory.ATOMICITY_VIOLATION))

    def test_nonatomic_atomic_load_then_store_rmw(self) -> None:
        code = """
#include <pthread.h>
#include <stdatomic.h>

atomic_int seq;

void* bump(void* arg) {
    int cur = atomic_load(&seq);
    atomic_store(&seq, cur + 1);
    return NULL;
}

int main() {
    pthread_t t1, t2;
    pthread_create(&t1, NULL, bump, NULL);
    pthread_create(&t2, NULL, bump, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return 0;
}
"""
        res = _compile_and_analyze(code, "atomic_rmw_bug.c")
        self.assertFalse(res.has_category(BugCategory.DATA_RACE))
        self.assertTrue(res.has_category(BugCategory.ATOMICITY_VIOLATION))
        self.assertEqual(
            res.by_category(BugCategory.ATOMICITY_VIOLATION)[0].metadata.get("pattern"),
            "nonatomic_atomic_rmw",
        )

    def test_order_violation_pre_join_free_and_post_spawn_init(self) -> None:
        pre_join_free = """
#include <pthread.h>
#include <stdlib.h>

typedef struct Job {
    int payload;
} Job;

void* run_job(void* arg) {
    Job* j = (Job*)arg;
    j->payload = 77;
    return NULL;
}

int main() {
    Job* j = (Job*)malloc(sizeof(Job));
    pthread_t t;
    pthread_create(&t, NULL, run_job, (void*)j);
    free(j);
    pthread_join(t, NULL);
    return 0;
}
"""
        res_free = _compile_and_analyze(pre_join_free, "pre_join_free.c")
        self.assertTrue(res_free.has_category(BugCategory.ORDER_VIOLATION))

        post_spawn_init = """
#include <pthread.h>
#include <stdlib.h>

typedef struct Context {
    int* buf;
} Context;

void* reader_worker(void* arg) {
    Context* c = (Context*)arg;
    int* p = c->buf;
    if (p != NULL) {
        *p = 1;
    }
    return NULL;
}

int main() {
    Context* c = (Context*)malloc(sizeof(Context));
    pthread_t t;
    pthread_create(&t, NULL, reader_worker, (void*)c);
    c->buf = (int*)malloc(sizeof(int));
    pthread_join(t, NULL);
    free(c->buf);
    free(c);
    return 0;
}
"""
        res_init = _compile_and_analyze(post_spawn_init, "post_spawn_init.c")
        self.assertTrue(res_init.has_category(BugCategory.ORDER_VIOLATION))

    def test_condvar_wait_without_mutex_and_outside_loop(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t mu;
pthread_cond_t cv;
int ready = 0;

void* bad_wait_no_lock(void* arg) {
    while (!ready) {
        pthread_cond_wait(&cv, &mu);
    }
    return NULL;
}

void* bad_wait_if_only(void* arg) {
    pthread_mutex_lock(&mu);
    if (!ready) {
        pthread_cond_wait(&cv, &mu);
    }
    pthread_mutex_unlock(&mu);
    return NULL;
}

int main() {
    pthread_t t1, t2;
    pthread_create(&t1, NULL, bad_wait_no_lock, NULL);
    pthread_create(&t2, NULL, bad_wait_if_only, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return 0;
}
"""
        res = _compile_and_analyze(code, "condvar_bad.c")
        cv_diags = res.by_category(BugCategory.CONDVAR_MISUSE)
        self.assertGreaterEqual(len(cv_diags), 2)
        msgs = "\n".join(d.message for d in cv_diags)
        self.assertIn("without exclusively holding mutex", msgs)
        self.assertIn("not enclosed in a predicate-checking while loop", msgs)

    def test_condvar_signal_without_mutex_lost_wakeup(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t mu;
pthread_cond_t cv;
int ready = 0;

void* waiter(void* arg) {
    pthread_mutex_lock(&mu);
    while (!ready) {
        pthread_cond_wait(&cv, &mu);
    }
    pthread_mutex_unlock(&mu);
    return NULL;
}

void* bad_signaler(void* arg) {
    ready = 1;
    pthread_cond_signal(&cv);
    return NULL;
}

int main() {
    pthread_t t1, t2;
    pthread_create(&t1, NULL, waiter, NULL);
    pthread_create(&t2, NULL, bad_signaler, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return 0;
}
"""
        res = _compile_and_analyze(code, "lost_wakeup.c")
        self.assertTrue(res.has_category(BugCategory.LOST_WAKEUP))
        self.assertFalse(res.has_category(BugCategory.CONDVAR_MISUSE))

    def test_clean_condvar_producer_consumer_and_helper_wrapper(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t mu;
pthread_cond_t cv;
int ready = 0;

void wait_once() {
    pthread_cond_wait(&cv, &mu);
}

void* consumer(void* arg) {
    pthread_mutex_lock(&mu);
    while (!ready) {
        wait_once();
    }
    int v = ready;
    pthread_mutex_unlock(&mu);
    return NULL;
}

void* producer(void* arg) {
    pthread_mutex_lock(&mu);
    ready = 1;
    pthread_cond_signal(&cv);
    pthread_mutex_unlock(&mu);
    return NULL;
}

int main() {
    pthread_t t1, t2;
    pthread_create(&t1, NULL, consumer, NULL);
    pthread_create(&t2, NULL, producer, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return 0;
}
"""
        res = _compile_and_analyze(code, "condvar_clean.c")
        self.assertFalse(res.has_category(BugCategory.CONDVAR_MISUSE))
        self.assertFalse(res.has_category(BugCategory.LOST_WAKEUP))
        self.assertFalse(res.has_category(BugCategory.DATA_RACE))
        self.assertFalse(res.has_category(BugCategory.DEADLOCK_CYCLE))

    def test_cross_lock_atomicity_violation_and_verifier_atomic(self) -> None:
        cross_code = """
#include <pthread.h>

pthread_mutex_t m_read;
pthread_mutex_t m_write;
int shared_v = 0;

void* cross_updater(void* arg) {
    pthread_mutex_lock(&m_read);
    int val = shared_v;
    pthread_mutex_unlock(&m_read);

    pthread_mutex_lock(&m_write);
    shared_v = val + 1;
    pthread_mutex_unlock(&m_write);
    return NULL;
}

void* concurrent_writer(void* arg) {
    pthread_mutex_lock(&m_write);
    shared_v += 5;
    pthread_mutex_unlock(&m_write);
    return NULL;
}

int main() {
    pthread_t t1, t2;
    pthread_create(&t1, NULL, cross_updater, NULL);
    pthread_create(&t2, NULL, concurrent_writer, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return 0;
}
"""
        res_cross = _compile_and_analyze(cross_code, "cross_atom.c")
        self.assertTrue(res_cross.has_category(BugCategory.ATOMICITY_VIOLATION))

        verifier_atomic_code = """
#include <pthread.h>
#include <verifier.h>

int g_val = 0;

void* safe_atomic(void* arg) {
    __VERIFIER_atomic_begin();
    int cur = g_val;
    g_val = cur + 1;
    __VERIFIER_atomic_end();
    return NULL;
}

int main() {
    pthread_t t1, t2;
    pthread_create(&t1, NULL, safe_atomic, NULL);
    pthread_create(&t2, NULL, safe_atomic, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return 0;
}
"""
        res_va = _compile_and_analyze(verifier_atomic_code, "vatomic.c")
        self.assertFalse(res_va.has_category(BugCategory.DATA_RACE))
        self.assertFalse(res_va.has_category(BugCategory.ATOMICITY_VIOLATION))

    def test_condvar_helper_outside_loop_and_multi_mutex_misuse(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t mu1, mu2;
pthread_cond_t cv;
int ready = 0;

void wait_once() {
    pthread_cond_wait(&cv, &mu1);
}

void* bad_if_helper(void* arg) {
    pthread_mutex_lock(&mu1);
    if (!ready) {
        wait_once();
    }
    pthread_mutex_unlock(&mu1);
    return NULL;
}

void* second_mutex_waiter(void* arg) {
    pthread_mutex_lock(&mu2);
    while (!ready) {
        pthread_cond_wait(&cv, &mu2);
    }
    pthread_mutex_unlock(&mu2);
    return NULL;
}

int main() {
    pthread_t t1, t2;
    pthread_create(&t1, NULL, bad_if_helper, NULL);
    pthread_create(&t2, NULL, second_mutex_waiter, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return 0;
}
"""
        res = _compile_and_analyze(code, "cv_multi.c")
        cv_msgs = "\n".join(d.message for d in res.by_category(BugCategory.CONDVAR_MISUSE))
        self.assertIn("not enclosed in a predicate-checking while loop", cv_msgs)
        self.assertIn("multiple distinct mutexes", cv_msgs)


if __name__ == "__main__":
    unittest.main()
