#include <pthread.h>
#include <stdlib.h>

typedef struct GuardedCache {
    pthread_mutex_t gate_lock;
    pthread_mutex_t table_lock;
    pthread_mutex_t list_lock;
    int entries;
} GuardedCache;

void* safe_insert(void* arg) {
    GuardedCache* c = (GuardedCache*)arg;
    pthread_mutex_lock(&c->gate_lock);
    pthread_mutex_lock(&c->table_lock);
    pthread_mutex_lock(&c->list_lock);
    c->entries += 1;
    pthread_mutex_unlock(&c->list_lock);
    pthread_mutex_unlock(&c->table_lock);
    pthread_mutex_unlock(&c->gate_lock);
    return NULL;
}

void* safe_evict(void* arg) {
    GuardedCache* c = (GuardedCache*)arg;
    /* Protected by common outer gate_lock: cannot ABBA deadlock */
    pthread_mutex_lock(&c->gate_lock);
    pthread_mutex_lock(&c->list_lock);
    pthread_mutex_lock(&c->table_lock);
    c->entries -= 1;
    pthread_mutex_unlock(&c->table_lock);
    pthread_mutex_unlock(&c->list_lock);
    pthread_mutex_unlock(&c->gate_lock);
    return NULL;
}

int main() {
    GuardedCache* c = (GuardedCache*)malloc(sizeof(GuardedCache));
    pthread_mutex_init(&c->gate_lock, NULL);
    pthread_mutex_init(&c->table_lock, NULL);
    pthread_mutex_init(&c->list_lock, NULL);
    c->entries = 10;

    pthread_t t1;
    pthread_t t2;
    pthread_create(&t1, NULL, safe_insert, (void*)c);
    pthread_create(&t2, NULL, safe_evict, (void*)c);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);

    pthread_mutex_destroy(&c->gate_lock);
    pthread_mutex_destroy(&c->table_lock);
    pthread_mutex_destroy(&c->list_lock);
    free(c);
    return 0;
}
