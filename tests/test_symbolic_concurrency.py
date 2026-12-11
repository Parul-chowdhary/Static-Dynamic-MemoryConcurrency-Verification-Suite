"""Unit and integration tests for ConcurrentSymbolicExplorer (Source-DPOR + Sleep Sets)."""

from __future__ import annotations

import unittest

from memcon_verify.core.config import SymbolicConfig
from memcon_verify.core.diagnostics import BugCategory, Confidence
from memcon_verify.frontend import compile_source
from memcon_verify.symbolic import ConcurrentSymbolicExplorer


class TestSymbolicConcurrency(unittest.TestCase):
    def _compile(self, code: str, name: str = "conc.c"):
        res = compile_source(code, name)
        self.assertEqual(res.diagnostics, [], f"Frontend errors: {[d.message for d in res.diagnostics]}")
        self.assertEqual(res.ir_verification_errors, [], f"IR errors: {res.ir_verification_errors}")
        return res

    def test_data_race_detection_and_schedule(self) -> None:
        code = """
#include <pthread.h>
#include <stdlib.h>

typedef struct Shared {
    int count;
    pthread_mutex_t mu;
} Shared;

void* worker1(void* arg) {
    Shared* s = (Shared*)arg;
    s->count = 10;
    return NULL;
}

void* worker2(void* arg) {
    Shared* s = (Shared*)arg;
    s->count = 20;
    return NULL;
}

int main() {
    Shared* s = (Shared*)malloc(sizeof(Shared));
    s->count = 0;
    pthread_mutex_init(&s->mu, NULL);
    pthread_t t1;
    pthread_t t2;
    pthread_create(&t1, NULL, worker1, (void*)s);
    pthread_create(&t2, NULL, worker2, (void*)s);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    pthread_mutex_destroy(&s->mu);
    free(s);
    return 0;
}
"""
        res = self._compile(code, "race.c")
        explorer = ConcurrentSymbolicExplorer(SymbolicConfig(max_context_switches=4, max_paths=64))
        cres = explorer.explore(res.module)
        races = [d for d in cres.diagnostics if d.category == BugCategory.DATA_RACE]
        self.assertGreaterEqual(len(races), 1)
        race = races[0]
        self.assertEqual(race.confidence, Confidence.CONFIRMED)
        self.assertIsNotNone(race.counterexample)
        assert race.counterexample is not None
        self.assertGreaterEqual(len(race.counterexample.thread_schedule), 2)

    def test_mutex_and_atomic_eliminate_data_race(self) -> None:
        code = """
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>

typedef struct SafeShared {
    pthread_mutex_t mu;
    int guarded;
    atomic_int atom_cnt;
} SafeShared;

void* safe_worker(void* arg) {
    SafeShared* s = (SafeShared*)arg;
    pthread_mutex_lock(&s->mu);
    s->guarded += 1;
    pthread_mutex_unlock(&s->mu);
    atomic_fetch_add(&s->atom_cnt, 1);
    return NULL;
}

int main() {
    SafeShared* s = (SafeShared*)malloc(sizeof(SafeShared));
    s->guarded = 0;
    pthread_mutex_init(&s->mu, NULL);
    pthread_t t1;
    pthread_t t2;
    pthread_create(&t1, NULL, safe_worker, (void*)s);
    pthread_create(&t2, NULL, safe_worker, (void*)s);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    pthread_mutex_destroy(&s->mu);
    free(s);
    return 0;
}
"""
        res = self._compile(code, "safe_conc.c")
        explorer = ConcurrentSymbolicExplorer(SymbolicConfig(max_context_switches=4, max_paths=64))
        cres = explorer.explore(res.module)
        races = [d for d in cres.diagnostics if d.category == BugCategory.DATA_RACE]
        deadlocks = [d for d in cres.diagnostics if d.category == BugCategory.DEADLOCK_CYCLE]
        self.assertEqual(races, [])
        self.assertEqual(deadlocks, [])
        self.assertGreaterEqual(cres.interleavings_explored, 1)

    def test_abba_deadlock_cycle_with_dpor(self) -> None:
        code = """
#include <pthread.h>
#include <stdlib.h>

typedef struct Locks {
    pthread_mutex_t m1;
    pthread_mutex_t m2;
    int data;
} Locks;

void* thread_ab(void* arg) {
    Locks* l = (Locks*)arg;
    pthread_mutex_lock(&l->m1);
    pthread_mutex_lock(&l->m2);
    l->data += 1;
    pthread_mutex_unlock(&l->m2);
    pthread_mutex_unlock(&l->m1);
    return NULL;
}

void* thread_ba(void* arg) {
    Locks* l = (Locks*)arg;
    pthread_mutex_lock(&l->m2);
    pthread_mutex_lock(&l->m1);
    l->data += 2;
    pthread_mutex_unlock(&l->m1);
    pthread_mutex_unlock(&l->m2);
    return NULL;
}

int main() {
    Locks* l = (Locks*)malloc(sizeof(Locks));
    l->data = 0;
    pthread_mutex_init(&l->m1, NULL);
    pthread_mutex_init(&l->m2, NULL);
    pthread_t t1;
    pthread_t t2;
    pthread_create(&t1, NULL, thread_ab, (void*)l);
    pthread_create(&t2, NULL, thread_ba, (void*)l);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    pthread_mutex_destroy(&l->m1);
    pthread_mutex_destroy(&l->m2);
    free(l);
    return 0;
}
"""
        res = self._compile(code, "deadlock.c")
        explorer = ConcurrentSymbolicExplorer(SymbolicConfig(max_context_switches=4, max_paths=64))
        cres = explorer.explore(res.module)
        dls = [d for d in cres.diagnostics if d.category == BugCategory.DEADLOCK_CYCLE]
        self.assertGreaterEqual(len(dls), 1)
        assert dls[0].counterexample is not None
        self.assertGreaterEqual(len(dls[0].counterexample.lock_cycle), 2)
        self.assertGreaterEqual(len(dls[0].counterexample.thread_schedule), 2)

    def test_symbolic_input_plus_interleaving_assertion_failure(self) -> None:
        code = """
#include <pthread.h>
#include <stdlib.h>

int __VERIFIER_nondet_int(void);
void __VERIFIER_assert(int cond);

typedef struct State {
    int shared;
    int trigger;
    pthread_mutex_t mu;
} State;

void* setter(void* arg) {
    State* st = (State*)arg;
    pthread_mutex_lock(&st->mu);
    if (st->trigger == 77) {
        st->shared = 1;
    }
    pthread_mutex_unlock(&st->mu);
    return NULL;
}

void* checker(void* arg) {
    State* st = (State*)arg;
    pthread_mutex_lock(&st->mu);
    __VERIFIER_assert(st->shared == 0);
    pthread_mutex_unlock(&st->mu);
    return NULL;
}

int main() {
    State* st = (State*)malloc(sizeof(State));
    st->shared = 0;
    st->trigger = __VERIFIER_nondet_int();
    pthread_mutex_init(&st->mu, NULL);
    pthread_t t1;
    pthread_t t2;
    pthread_create(&t1, NULL, setter, (void*)st);
    pthread_create(&t2, NULL, checker, (void*)st);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    pthread_mutex_destroy(&st->mu);
    free(st);
    return 0;
}
"""
        res = self._compile(code, "sym_conc_assert.c")
        explorer = ConcurrentSymbolicExplorer(SymbolicConfig(max_context_switches=4, max_paths=64))
        cres = explorer.explore(res.module)
        asserts = [d for d in cres.diagnostics if d.category == BugCategory.ASSERTION_FAILURE]
        self.assertGreaterEqual(len(asserts), 1)
        cex = asserts[0].counterexample
        assert cex is not None
        self.assertTrue(any(v == 77 for v in cex.inputs.values()))
        self.assertGreaterEqual(len(cex.thread_schedule), 2)

    def test_self_deadlock_unlock_without_lock_and_thread_leak(self) -> None:
        code = """
#include <pthread.h>

pthread_mutex_t g_mu;

void* unjoined_worker(void* arg) {
    pthread_mutex_lock(&g_mu);
    pthread_mutex_lock(&g_mu);
    return NULL;
}

int main() {
    pthread_mutex_init(&g_mu, NULL);
    pthread_t th;
    pthread_create(&th, NULL, unjoined_worker, NULL);
    return 0;
}
"""
        res = self._compile(code, "sync_errors.c")
        explorer = ConcurrentSymbolicExplorer(SymbolicConfig(max_context_switches=4, max_paths=32))
        cres = explorer.explore(res.module)
        cats = {d.category for d in cres.diagnostics}
        self.assertIn(BugCategory.THREAD_LEAK, cats)
        self.assertIn(BugCategory.SELF_DEADLOCK, cats)

    def test_rwlock_upgrade_deadlock_and_concurrent_readers_safe(self) -> None:
        code_ok = """
#include <pthread.h>

pthread_rwlock_t rw;
int shared_val;

void* reader(void* arg) {
    pthread_rwlock_rdlock(&rw);
    int v = shared_val;
    pthread_rwlock_unlock(&rw);
    return NULL;
}

int main() {
    shared_val = 42;
    pthread_rwlock_init(&rw, NULL);
    pthread_t t1;
    pthread_t t2;
    pthread_create(&t1, NULL, reader, NULL);
    pthread_create(&t2, NULL, reader, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    pthread_rwlock_destroy(&rw);
    return 0;
}
"""
        res_ok = self._compile(code_ok, "rw_ok.c")
        cres_ok = ConcurrentSymbolicExplorer(SymbolicConfig()).explore(res_ok.module)
        self.assertEqual([d for d in cres_ok.diagnostics if d.category == BugCategory.DATA_RACE], [])

        code_up = """
#include <pthread.h>

pthread_rwlock_t rw2;

void* bad_upgrader(void* arg) {
    pthread_rwlock_rdlock(&rw2);
    pthread_rwlock_wrlock(&rw2);
    pthread_rwlock_unlock(&rw2);
    pthread_rwlock_unlock(&rw2);
    return NULL;
}

int main() {
    pthread_rwlock_init(&rw2, NULL);
    pthread_t t;
    pthread_create(&t, NULL, bad_upgrader, NULL);
    pthread_join(t, NULL);
    return 0;
}
"""
        res_up = self._compile(code_up, "rw_upgrade.c")
        cres_up = ConcurrentSymbolicExplorer(SymbolicConfig()).explore(res_up.module)
        cats_up = {d.category for d in cres_up.diagnostics}
        self.assertIn(BugCategory.RWLOCK_UPGRADE_DEADLOCK, cats_up)

    def test_semaphore_happens_before_and_unlock_without_lock(self) -> None:
        code = """
#include <pthread.h>
#include <semaphore.h>

sem_t sem;
int payload;

void* producer(void* arg) {
    payload = 123;
    sem_post(&sem);
    return NULL;
}

void* consumer(void* arg) {
    sem_wait(&sem);
    int r = payload;
    return NULL;
}

int main() {
    sem_init(&sem, 0, 0);
    pthread_t tp;
    pthread_t tc;
    pthread_create(&tp, NULL, producer, NULL);
    pthread_create(&tc, NULL, consumer, NULL);
    pthread_join(tp, NULL);
    pthread_join(tc, NULL);
    sem_destroy(&sem);
    return 0;
}
"""
        res = self._compile(code, "sem_hb.c")
        cres = ConcurrentSymbolicExplorer(SymbolicConfig(max_context_switches=4)).explore(res.module)
        races = [d for d in cres.diagnostics if d.category == BugCategory.DATA_RACE]
        self.assertEqual(races, [])

        code_ul = """
#include <pthread.h>
pthread_mutex_t m;
void* bad(void* arg) {
    pthread_mutex_unlock(&m);
    return NULL;
}
int main() {
    pthread_mutex_init(&m, NULL);
    pthread_t t;
    pthread_create(&t, NULL, bad, NULL);
    pthread_join(t, NULL);
    return 0;
}
"""
        res_ul = self._compile(code_ul, "unlock_err.c")
        cres_ul = ConcurrentSymbolicExplorer(SymbolicConfig()).explore(res_ul.module)
        self.assertIn(BugCategory.UNLOCK_WITHOUT_LOCK, {d.category for d in cres_ul.diagnostics})


if __name__ == "__main__":
    unittest.main()
