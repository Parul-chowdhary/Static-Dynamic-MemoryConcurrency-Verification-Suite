#include <pthread.h>
#include <stdlib.h>

pthread_rwlock_t db_rwlock;
int shared_record = 0;

int tx_upgrade_bug(int should_write, int early_abort) {
    pthread_rwlock_rdlock(&db_rwlock);
    int cur = shared_record;
    if (early_abort) {
        /* BUG: Lock leak on early return */
        return -1;
    }
    if (should_write && cur >= 0) {
        /* BUG: RWLock upgrade deadlock - acquiring wrlock while holding rdlock */
        pthread_rwlock_wrlock(&db_rwlock);
        shared_record = cur + 1;
        pthread_rwlock_unlock(&db_rwlock);
    }
    pthread_rwlock_unlock(&db_rwlock);
    return 0;
}

int main() {
    pthread_rwlock_init(&db_rwlock, NULL);
    int r = tx_upgrade_bug(1, 0);
    pthread_rwlock_destroy(&db_rwlock);
    return r;
}
