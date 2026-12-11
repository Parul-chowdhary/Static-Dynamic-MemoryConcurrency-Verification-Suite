"""Comprehensive unit and integration tests for FastTrack, Goodlock, VM Deadlock, and PCT Scheduler."""

from __future__ import annotations

import unittest

from memcon_verify.core.config import DynamicConfig
from memcon_verify.core.diagnostics import BugCategory, Confidence
from memcon_verify.core.source import SourceLocation, SourceSpan
from memcon_verify.frontend import compile_source
from memcon_verify.dynamic import (
    DynamicVerifier,
    IRVirtualMachine,
    LockMode,
    PCTScheduler,
    RandomYieldScheduler,
    RoundRobinScheduler,
    TraceChecker,
    VectorClock,
)


def _compile_ok(source: str, filename: str = "conc_test.c"):
    res = compile_source(source, filename)
    assert res.ok, f"Frontend compilation failed: {res.diagnostics} {res.ir_verification_errors}"
    return res.module


class TestFastTrackDataRace(unittest.TestCase):
    """Tests VectorClock, FastTrack epoch optimization, and happens-before synchronization."""

    def test_fasttrack_unit_epoch_and_shared_read_vc_promotion(self) -> None:
        tc = TraceChecker(enable_fasttrack=True, enable_goodlock=False)
        addr = 0x6000_0000_2000
        tc.on_memory_init(addr, 4, tid=0, record_write=True)
        tc.on_thread_spawn(0, 1, "t1")
        tc.on_thread_spawn(0, 2, "t2")
        sp1 = SourceSpan.from_point(SourceLocation("ft.c", 10, 1))
        sp2 = SourceSpan.from_point(SourceLocation("ft.c", 20, 1))
        sp3 = SourceSpan.from_point(SourceLocation("ft.c", 30, 1))

        # Concurrent reads by t1 and t2 must promote VarState from single epoch to shared VectorClock without racing
        self.assertIsNone(tc.on_read(addr, 4, tid=1, func_name="r1", span=sp1))
        self.assertIsNone(tc.on_read(addr, 4, tid=2, func_name="r2", span=sp2))

        # Write by t0 (concurrent with t1 & t2 reads) MUST detect read-write DATA_RACE
        vio = tc.on_write(addr, 4, tid=0, func_name="w0", span=sp3)
        self.assertIsNotNone(vio)
        assert vio is not None
        self.assertEqual(vio.category, BugCategory.DATA_RACE)

    def test_unsynchronized_write_write_and_read_write_races(self) -> None:
        race_code = """
#include <pthread.h>

int g_shared = 0;

void* worker(void* arg) {
    g_shared = g_shared + 1;
    return NULL;
}

int main() {
    pthread_t t1, t2;
    pthread_create(&t1, NULL, worker, NULL);
    pthread_create(&t2, NULL, worker, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return g_shared;
}
"""
        mod = _compile_ok(race_code, "race.c")
        vm = IRVirtualMachine()
        run = vm.run(mod, scheduler=RoundRobinScheduler(quantum=1))
        races = [d for d in run.diagnostics if d.category == BugCategory.DATA_RACE]
        self.assertGreaterEqual(len(races), 1)
        self.assertEqual(races[0].confidence, Confidence.CONFIRMED)

    def test_clean_mutex_and_atomic_release_acquire_have_no_races(self) -> None:
        mutex_clean = """
#include <pthread.h>

pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
int g_counter = 0;

void* worker(void* arg) {
    for (int i = 0; i < 4; i++) {
        pthread_mutex_lock(&g_mu);
        g_counter += 1;
        pthread_mutex_unlock(&g_mu);
    }
    return NULL;
}

int main() {
    pthread_t t1, t2;
    pthread_create(&t1, NULL, worker, NULL);
    pthread_create(&t2, NULL, worker, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return g_counter;
}
"""
        mod_mu = _compile_ok(mutex_clean, "clean_mu.c")
        res_mu = DynamicVerifier(DynamicConfig(pct_num_runs=4, fuzz_iterations=0)).verify(mod_mu)
        self.assertEqual(
            list(res_mu.diagnostics),
            [],
            f"False positive diagnostics in clean mutex code: {[d.message for d in res_mu.diagnostics]}",
        )

        # C11 release-acquire publication of non-atomic payload
        rel_acq_clean = """
#include <pthread.h>
#include <stdatomic.h>

int g_payload = 0;
atomic_int g_ready;

void* producer(void* arg) {
    g_payload = 777;
    atomic_store_explicit(&g_ready, 1, memory_order_release);
    return NULL;
}

void* consumer(void* arg) {
    int seen = 0;
    while (seen == 0) {
        seen = atomic_load_explicit(&g_ready, memory_order_acquire);
    }
    int v = g_payload; // Safe via release -> acquire HB edge
    if (v != 777) return (void*)1;
    return NULL;
}

int main() {
    pthread_t p, c;
    pthread_create(&p, NULL, producer, NULL);
    pthread_create(&c, NULL, consumer, NULL);
    pthread_join(p, NULL);
    pthread_join(c, NULL);
    return 0;
}
"""
        mod_ra = _compile_ok(rel_acq_clean, "rel_acq.c")
        run_ra = IRVirtualMachine().run(mod_ra, scheduler=RoundRobinScheduler(quantum=1))
        self.assertEqual(
            run_ra.diagnostics,
            [],
            f"Unexpected diagnostic on release-acquire sync: {[d.message for d in run_ra.diagnostics]}",
        )

    def test_rwlock_concurrent_readers_clean_vs_racy_write(self) -> None:
        clean_rw = """
#include <pthread.h>

pthread_rwlock_t g_rw = PTHREAD_RWLOCK_INITIALIZER;
int g_data = 42;

void* reader(void* arg) {
    pthread_rwlock_rdlock(&g_rw);
    int v = g_data;
    pthread_rwlock_unlock(&g_rw);
    return (void*)(long)v;
}

int main() {
    pthread_rwlock_init(&g_rw, NULL);
    pthread_t r1, r2;
    pthread_create(&r1, NULL, reader, NULL);
    pthread_create(&r2, NULL, reader, NULL);
    pthread_join(r1, NULL);
    pthread_join(r2, NULL);
    pthread_rwlock_destroy(&g_rw);
    return 0;
}
"""
        mod_clean = _compile_ok(clean_rw, "rw_clean.c")
        run_clean = IRVirtualMachine().run(mod_clean, scheduler=RoundRobinScheduler(quantum=1))
        self.assertEqual(run_clean.diagnostics, [])

        racy_rw = """
#include <pthread.h>

pthread_rwlock_t g_rw = PTHREAD_RWLOCK_INITIALIZER;
int g_data = 0;

void* bad_reader_writer(void* arg) {
    pthread_rwlock_rdlock(&g_rw);
    g_data += 1; // Writing under shared rdlock races across concurrent readers!
    pthread_rwlock_unlock(&g_rw);
    return NULL;
}

int main() {
    pthread_rwlock_init(&g_rw, NULL);
    pthread_t r1, r2;
    pthread_create(&r1, NULL, bad_reader_writer, NULL);
    pthread_create(&r2, NULL, bad_reader_writer, NULL);
    pthread_join(r1, NULL);
    pthread_join(r2, NULL);
    return 0;
}
"""
        mod_racy = _compile_ok(racy_rw, "rw_racy.c")
        run_racy = IRVirtualMachine().run(mod_racy, scheduler=RoundRobinScheduler(quantum=1))
        self.assertTrue(any(d.category == BugCategory.DATA_RACE for d in run_racy.diagnostics))


class TestGoodlockAndSyncViolations(unittest.TestCase):
    """Tests Goodlock potential cycles, gate-lock filtering, and synchronization protocol errors."""

    def test_goodlock_detects_potential_abba_from_non_deadlocking_trace(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t lockA = PTHREAD_MUTEX_INITIALIZER;
pthread_mutex_t lockB = PTHREAD_MUTEX_INITIALIZER;

void* thread_ab(void* arg) {
    pthread_mutex_lock(&lockA);
    pthread_mutex_lock(&lockB);
    pthread_mutex_unlock(&lockB);
    pthread_mutex_unlock(&lockA);
    return NULL;
}

void* thread_ba(void* arg) {
    pthread_mutex_lock(&lockB);
    pthread_mutex_lock(&lockA);
    pthread_mutex_unlock(&lockA);
    pthread_mutex_unlock(&lockB);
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
        mod = _compile_ok(code, "goodlock_abba.c")
        # Coarse quantum ensures t1 finishes completely before t2 acquires locks -> NO runtime deadlock
        run = IRVirtualMachine().run(mod, scheduler=RoundRobinScheduler(quantum=5000))
        self.assertFalse(run.deadlocked)
        inversions = [d for d in run.diagnostics if d.category == BugCategory.LOCK_ORDER_INVERSION]
        self.assertEqual(len(inversions), 1)
        self.assertIsNotNone(inversions[0].counterexample)
        assert inversions[0].counterexample is not None
        self.assertEqual(set(inversions[0].counterexample.lock_cycle), {"lockA", "lockB"})

    def test_goodlock_three_lock_cycle_from_non_deadlocking_trace(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t m1 = PTHREAD_MUTEX_INITIALIZER;
pthread_mutex_t m2 = PTHREAD_MUTEX_INITIALIZER;
pthread_mutex_t m3 = PTHREAD_MUTEX_INITIALIZER;

void* f1(void* a) { pthread_mutex_lock(&m1); pthread_mutex_lock(&m2); pthread_mutex_unlock(&m2); pthread_mutex_unlock(&m1); return NULL; }
void* f2(void* a) { pthread_mutex_lock(&m2); pthread_mutex_lock(&m3); pthread_mutex_unlock(&m3); pthread_mutex_unlock(&m2); return NULL; }
void* f3(void* a) { pthread_mutex_lock(&m3); pthread_mutex_lock(&m1); pthread_mutex_unlock(&m1); pthread_mutex_unlock(&m3); return NULL; }

int main() {
    pthread_t t1, t2, t3;
    pthread_create(&t1, NULL, f1, NULL);
    pthread_create(&t2, NULL, f2, NULL);
    pthread_create(&t3, NULL, f3, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    pthread_join(t3, NULL);
    return 0;
}
"""
        mod = _compile_ok(code, "goodlock_3cycle.c")
        run = IRVirtualMachine().run(mod, scheduler=RoundRobinScheduler(quantum=5000))
        self.assertFalse(run.deadlocked)
        inversions = [d for d in run.diagnostics if d.category == BugCategory.LOCK_ORDER_INVERSION]
        self.assertEqual(len(inversions), 1)
        assert inversions[0].counterexample is not None
        self.assertEqual(set(inversions[0].counterexample.lock_cycle), {"m1", "m2", "m3"})

    def test_goodlock_gate_lock_and_fork_join_filtering(self) -> None:
        gate_guarded = """
#include <pthread.h>

pthread_mutex_t gate = PTHREAD_MUTEX_INITIALIZER;
pthread_mutex_t lockA = PTHREAD_MUTEX_INITIALIZER;
pthread_mutex_t lockB = PTHREAD_MUTEX_INITIALIZER;

void* t1_fn(void* arg) {
    pthread_mutex_lock(&gate);
    pthread_mutex_lock(&lockA);
    pthread_mutex_lock(&lockB);
    pthread_mutex_unlock(&lockB);
    pthread_mutex_unlock(&lockA);
    pthread_mutex_unlock(&gate);
    return NULL;
}

void* t2_fn(void* arg) {
    pthread_mutex_lock(&gate);
    pthread_mutex_lock(&lockB);
    pthread_mutex_lock(&lockA);
    pthread_mutex_unlock(&lockA);
    pthread_mutex_unlock(&lockB);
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
        mod_gate = _compile_ok(gate_guarded, "gate_lock.c")
        res_gate = DynamicVerifier(DynamicConfig(pct_num_runs=4, fuzz_iterations=0)).verify(mod_gate)
        self.assertEqual(
            list(res_gate.diagnostics),
            [],
            f"Gate-locked inversion should be filtered: {[d.message for d in res_gate.diagnostics]}",
        )

        fork_join_ordered = """
#include <pthread.h>

pthread_mutex_t lockA = PTHREAD_MUTEX_INITIALIZER;
pthread_mutex_t lockB = PTHREAD_MUTEX_INITIALIZER;

void* child(void* arg) {
    pthread_mutex_lock(&lockB);
    pthread_mutex_lock(&lockA);
    pthread_mutex_unlock(&lockA);
    pthread_mutex_unlock(&lockB);
    return NULL;
}

int main() {
    pthread_mutex_lock(&lockA);
    pthread_mutex_lock(&lockB);
    pthread_mutex_unlock(&lockB);
    pthread_mutex_unlock(&lockA);

    // Child spawned strictly AFTER main released A & B -> structurally non-concurrent
    pthread_t t;
    pthread_create(&t, NULL, child, NULL);
    pthread_join(t, NULL);
    return 0;
}
"""
        mod_fj = _compile_ok(fork_join_ordered, "fj_ordered.c")
        res_fj = DynamicVerifier(DynamicConfig(pct_num_runs=2, fuzz_iterations=0)).verify(mod_fj)
        self.assertEqual(list(res_fj.diagnostics), [])

    def test_self_deadlock_rwlock_upgrade_unlock_without_lock_and_lock_leak(self) -> None:
        self_dl = """
#include <pthread.h>
pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
int main() {
    pthread_mutex_lock(&mu);
    pthread_mutex_lock(&mu);
    return 0;
}
"""
        r1 = IRVirtualMachine().run(_compile_ok(self_dl, "self_dl.c"))
        self.assertTrue(any(d.category == BugCategory.SELF_DEADLOCK for d in r1.diagnostics))

        rw_upgrade = """
#include <pthread.h>
pthread_rwlock_t rw = PTHREAD_RWLOCK_INITIALIZER;
int main() {
    pthread_rwlock_init(&rw, NULL);
    pthread_rwlock_rdlock(&rw);
    pthread_rwlock_wrlock(&rw);
    return 0;
}
"""
        r2 = IRVirtualMachine().run(_compile_ok(rw_upgrade, "rw_upgrade.c"))
        self.assertTrue(any(d.category == BugCategory.RWLOCK_UPGRADE_DEADLOCK for d in r2.diagnostics))

        unlock_bad = """
#include <pthread.h>
pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
int main() {
    pthread_mutex_unlock(&mu);
    return 0;
}
"""
        r3 = IRVirtualMachine().run(_compile_ok(unlock_bad, "unlock_bad.c"))
        self.assertTrue(any(d.category == BugCategory.UNLOCK_WITHOUT_LOCK for d in r3.diagnostics))

        lock_leak = """
#include <pthread.h>
pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
void* helper(void* a) {
    pthread_mutex_lock(&mu);
    return NULL; // forgets to unlock
}
int main() {
    pthread_t t;
    pthread_create(&t, NULL, helper, NULL);
    pthread_join(t, NULL);
    return 0;
}
"""
        r4 = IRVirtualMachine().run(_compile_ok(lock_leak, "lock_leak.c"))
        self.assertTrue(any(d.category == BugCategory.LOCK_LEAK for d in r4.diagnostics))

    def test_lock_destroy_while_held_condvar_misuse_and_thread_leak(self) -> None:
        destroy_held = """
#include <pthread.h>
#include <stdlib.h>

typedef struct Box {
    pthread_mutex_t lock;
    int v;
} Box;

int main() {
    Box* b = (Box*)malloc(sizeof(Box));
    pthread_mutex_init(&b->lock, NULL);
    pthread_mutex_lock(&b->lock);
    free(b); // freeing heap struct while embedded mutex is held!
    return 0;
}
"""
        r1 = IRVirtualMachine().run(_compile_ok(destroy_held, "destroy_held.c"))
        self.assertTrue(any(d.category == BugCategory.LOCK_DESTROY_WHILE_HELD for d in r1.diagnostics))

        cond_misuse = """
#include <pthread.h>
pthread_cond_t c = PTHREAD_COND_INITIALIZER;
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
int main() {
    pthread_cond_init(&c, NULL);
    pthread_cond_wait(&c, &m); // m is not locked!
    return 0;
}
"""
        r2 = IRVirtualMachine().run(_compile_ok(cond_misuse, "cond_misuse.c"))
        self.assertTrue(any(d.category == BugCategory.CONDVAR_MISUSE for d in r2.diagnostics))

        thread_leak = """
#include <pthread.h>
void* task(void* a) { return NULL; }
int main() {
    pthread_t t;
    pthread_create(&t, NULL, task, NULL);
    return 0; // forgot pthread_join or pthread_detach
}
"""
        r3 = IRVirtualMachine().run(_compile_ok(thread_leak, "thread_leak.c"))
        self.assertTrue(any(d.category == BugCategory.THREAD_LEAK for d in r3.diagnostics))

        detach_clean = """
#include <pthread.h>
void* task(void* a) { return NULL; }
int main() {
    pthread_t t;
    pthread_create(&t, NULL, task, NULL);
    pthread_detach(t);
    return 0;
}
"""
        r4 = IRVirtualMachine().run(_compile_ok(detach_clean, "detach_clean.c"))
        self.assertFalse(any(d.category == BugCategory.THREAD_LEAK for d in r4.diagnostics))


class TestVMDeadlockAndPCTDiscovery(unittest.TestCase):
    """Tests actual runtime deadlock detection, barrier/condvar/sem sync, and PCT scheduling."""

    def test_actual_runtime_deadlock_detection(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t lock1 = PTHREAD_MUTEX_INITIALIZER;
pthread_mutex_t lock2 = PTHREAD_MUTEX_INITIALIZER;

void* worker1(void* arg) {
    pthread_mutex_lock(&lock1);
    int w = 0;
    for (int i = 0; i < 4; i++) w += i;
    pthread_mutex_lock(&lock2);
    pthread_mutex_unlock(&lock2);
    pthread_mutex_unlock(&lock1);
    return (void*)(long)w;
}

void* worker2(void* arg) {
    pthread_mutex_lock(&lock2);
    int w = 0;
    for (int i = 0; i < 4; i++) w += i;
    pthread_mutex_lock(&lock1);
    pthread_mutex_unlock(&lock1);
    pthread_mutex_unlock(&lock2);
    return (void*)(long)w;
}

int main() {
    pthread_t t1, t2;
    pthread_create(&t1, NULL, worker1, NULL);
    pthread_create(&t2, NULL, worker2, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return 0;
}
"""
        mod = _compile_ok(code, "actual_deadlock.c")
        # Fine-grained RoundRobin interleaving triggers the ABBA deadlock directly
        run = IRVirtualMachine().run(mod, scheduler=RoundRobinScheduler(quantum=1))
        self.assertTrue(run.deadlocked)
        dl_diags = [d for d in run.diagnostics if d.category == BugCategory.DEADLOCK_CYCLE]
        self.assertEqual(len(dl_diags), 1)
        self.assertEqual(dl_diags[0].confidence, Confidence.CONFIRMED)
        self.assertIsNotNone(dl_diags[0].counterexample)
        assert dl_diags[0].counterexample is not None
        self.assertTrue(len(dl_diags[0].counterexample.lock_cycle) >= 2)
        self.assertGreater(len(dl_diags[0].witness), 0)

        # Also verify PCTScheduler finds the tight zero-work ABBA deadlock
        tight_code = """
#include <pthread.h>
pthread_mutex_t l1 = PTHREAD_MUTEX_INITIALIZER;
pthread_mutex_t l2 = PTHREAD_MUTEX_INITIALIZER;
void* w1(void* a) { pthread_mutex_lock(&l1); pthread_mutex_lock(&l2); pthread_mutex_unlock(&l2); pthread_mutex_unlock(&l1); return NULL; }
void* w2(void* a) { pthread_mutex_lock(&l2); pthread_mutex_lock(&l1); pthread_mutex_unlock(&l1); pthread_mutex_unlock(&l2); return NULL; }
int main() {
    pthread_t a, b;
    pthread_create(&a, NULL, w1, NULL);
    pthread_create(&b, NULL, w2, NULL);
    pthread_join(a, NULL);
    pthread_join(b, NULL);
    return 0;
}
"""
        tight_mod = _compile_ok(tight_code, "tight_dl.c")
        res = DynamicVerifier(DynamicConfig(pct_num_runs=16, pct_depth_bound=3, fuzz_iterations=0)).verify(tight_mod)
        cats = {d.category for d in res.diagnostics}
        self.assertTrue(
            BugCategory.DEADLOCK_CYCLE in cats or BugCategory.LOCK_ORDER_INVERSION in cats
        )

    def test_condvar_barrier_and_semaphore_coordination(self) -> None:
        code = """
#include <pthread.h>
#include <semaphore.h>
#include <verifier.h>

pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
pthread_cond_t cv = PTHREAD_COND_INITIALIZER;
pthread_barrier_t bar;
sem_t sem;

int g_ready = 0;
int g_item = 0;
int g_phase1[2] = {0, 0};

void* consumer(void* arg) {
    pthread_mutex_lock(&mu);
    while (g_ready == 0) {
        pthread_cond_wait(&cv, &mu);
    }
    __VERIFIER_assert(g_item == 99);
    pthread_mutex_unlock(&mu);

    g_phase1[0] = 10;
    pthread_barrier_wait(&bar);
    __VERIFIER_assert(g_phase1[1] == 20);
    sem_post(&sem);
    return NULL;
}

void* producer(void* arg) {
    pthread_mutex_lock(&mu);
    g_item = 99;
    g_ready = 1;
    pthread_cond_signal(&cv);
    pthread_mutex_unlock(&mu);

    g_phase1[1] = 20;
    pthread_barrier_wait(&bar);
    __VERIFIER_assert(g_phase1[0] == 10);
    sem_wait(&sem);
    return NULL;
}

int main() {
    pthread_cond_init(&cv, NULL);
    pthread_barrier_init(&bar, NULL, 2);
    sem_init(&sem, 0, 0);

    pthread_t c, p;
    pthread_create(&c, NULL, consumer, NULL);
    pthread_create(&p, NULL, producer, NULL);
    pthread_join(c, NULL);
    pthread_join(p, NULL);

    pthread_cond_destroy(&cv);
    sem_destroy(&sem);
    return 0;
}
"""
        mod = _compile_ok(code, "sync_primitives.c")
        cfg = DynamicConfig(pct_num_runs=6, pct_depth_bound=3, fuzz_iterations=0)
        res = DynamicVerifier(config=cfg).verify(mod)
        self.assertEqual(
            list(res.diagnostics),
            [],
            f"Unexpected diagnostics in valid sync test: {[d.message for d in res.diagnostics]}",
        )

    def test_pct_scheduler_discovers_atomicity_interleaving_bug(self) -> None:
        # Synchronized via mutex (no FastTrack data race), yet an intermediate state g_state == 1
        # is exposed across threads when preempted between two critical sections!
        code = """
#include <pthread.h>
#include <verifier.h>

pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
int g_state = 0;

void* writer_thread(void* arg) {
    pthread_mutex_lock(&mu);
    g_state = 1;
    pthread_mutex_unlock(&mu);

    // Non-critical work creating a window for preemption
    int acc = 0;
    for (int i = 0; i < 6; i++) {
        acc += i;
    }

    pthread_mutex_lock(&mu);
    g_state = 2;
    pthread_mutex_unlock(&mu);
    return (void*)(long)acc;
}

void* checker_thread(void* arg) {
    pthread_mutex_lock(&mu);
    if (g_state == 1) {
        __VERIFIER_assert(0); // Atomicity bug: observed transient g_state == 1!
    }
    pthread_mutex_unlock(&mu);
    return NULL;
}

int main() {
    pthread_t t1, t2;
    pthread_create(&t1, NULL, writer_thread, NULL);
    pthread_create(&t2, NULL, checker_thread, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return 0;
}
"""
        mod = _compile_ok(code, "pct_atomicity.c")
        # Coarse sequential run misses the interleaving bug completely
        coarse = IRVirtualMachine().run(mod, scheduler=RoundRobinScheduler(quantum=1000))
        self.assertFalse(any(d.category == BugCategory.ASSERTION_FAILURE for d in coarse.diagnostics))

        # DynamicVerifier with PCT exploration finds the interleaving bug reliably
        cfg = DynamicConfig(pct_num_runs=12, pct_depth_bound=3, fuzz_iterations=0, fuzz_seed=42)
        res = DynamicVerifier(config=cfg).verify(mod)
        failures = res.diagnostics.filter_by_category(BugCategory.ASSERTION_FAILURE)
        self.assertGreaterEqual(len(failures), 1)
        self.assertIsNotNone(failures[0].counterexample)
        self.assertGreater(len(failures[0].counterexample.thread_schedule), 1)

        # Also test direct PCTScheduler invocation
        found_pct = False
        for s in range(16):
            pct = PCTScheduler(seed=s, max_threads=8, depth_bound=3, estimated_steps=coarse.concurrent_steps or 40)
            r = IRVirtualMachine().run(mod, scheduler=pct)
            if any(d.category == BugCategory.ASSERTION_FAILURE for d in r.diagnostics):
                found_pct = True
                break
        self.assertTrue(found_pct, "PCTScheduler failed to trigger depth-2 interleaving bug across 16 seeds")

    def test_random_yield_scheduler_atomic_cas_and_main_pthread_exit(self) -> None:
        code = """
#include <pthread.h>
#include <stdatomic.h>
#include <verifier.h>

atomic_int g_cas_val;
int g_done_payload = 0;

void* cas_worker(void* arg) {
    int expected = 0;
    if (atomic_compare_exchange_strong(&g_cas_val, &expected, 1)) {
        g_done_payload += 100;
    }
    return NULL;
}

int main() {
    pthread_t t1, t2;
    pthread_create(&t1, NULL, cas_worker, NULL);
    pthread_create(&t2, NULL, cas_worker, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    __VERIFIER_assert(atomic_load(&g_cas_val) == 1 && g_done_payload == 100);
    return 0;
}
"""
        mod = _compile_ok(code, "cas_test.c")
        r1 = IRVirtualMachine().run(mod, scheduler=RandomYieldScheduler(seed=99))
        r2 = IRVirtualMachine().run(mod, scheduler=RandomYieldScheduler(seed=99))
        self.assertEqual(r1.diagnostics, [])
        self.assertEqual(r1.thread_schedule, r2.thread_schedule)

        # main calling pthread_exit must let detached child finish cleanly
        exit_main_code = """
#include <pthread.h>
int g_flag = 0;
void* bg_worker(void* a) {
    g_flag = 1;
    return NULL;
}
int main() {
    pthread_t t;
    pthread_create(&t, NULL, bg_worker, NULL);
    pthread_detach(t);
    pthread_exit(NULL);
    return 0;
}
"""
        mod_em = _compile_ok(exit_main_code, "main_exit.c")
        r_em = IRVirtualMachine().run(mod_em, scheduler=RoundRobinScheduler(quantum=1))
        self.assertEqual(r_em.diagnostics, [])


if __name__ == "__main__":
    unittest.main()
