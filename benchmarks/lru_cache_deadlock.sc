#include <pthread.h>
#include <stdlib.h>

typedef struct LRUCache {
    pthread_mutex_t table_lock;
    pthread_mutex_t list_lock;
    int entries;
    int evictions;
} LRUCache;

void* insert_worker(void* arg) {
    LRUCache* cache = (LRUCache*)arg;
    pthread_mutex_lock(&cache->table_lock);
    pthread_mutex_lock(&cache->list_lock);
    cache->entries += 1;
    pthread_mutex_unlock(&cache->list_lock);
    pthread_mutex_unlock(&cache->table_lock);
    return NULL;
}

void* evict_worker(void* arg) {
    LRUCache* cache = (LRUCache*)arg;
    /* BUG: Inverted lock order list_lock -> table_lock causes ABBA deadlock */
    pthread_mutex_lock(&cache->list_lock);
    pthread_mutex_lock(&cache->table_lock);
    cache->evictions += 1;
    pthread_mutex_unlock(&cache->table_lock);
    pthread_mutex_unlock(&cache->list_lock);
    return NULL;
}

int main() {
    LRUCache* cache = (LRUCache*)malloc(sizeof(LRUCache));
    pthread_mutex_init(&cache->table_lock, NULL);
    pthread_mutex_init(&cache->list_lock, NULL);
    cache->entries = 0;
    cache->evictions = 0;

    pthread_t t1;
    pthread_t t2;
    pthread_create(&t1, NULL, insert_worker, (void*)cache);
    pthread_create(&t2, NULL, evict_worker, (void*)cache);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);

    pthread_mutex_destroy(&cache->table_lock);
    pthread_mutex_destroy(&cache->list_lock);
    free(cache);
    return 0;
}
