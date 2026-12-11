#include <pthread.h>
#include <stdlib.h>

typedef struct SafeRingBuffer {
    pthread_mutex_t mu;
    int buf[8];
    int head;
    int tail;
    int count;
} SafeRingBuffer;

void* safe_producer(void* arg) {
    SafeRingBuffer* rb = (SafeRingBuffer*)arg;
    pthread_mutex_lock(&rb->mu);
    rb->buf[rb->tail] = 123;
    rb->tail = (rb->tail + 1) % 8;
    rb->count += 1;
    pthread_mutex_unlock(&rb->mu);
    return NULL;
}

void* safe_consumer(void* arg) {
    SafeRingBuffer* rb = (SafeRingBuffer*)arg;
    pthread_mutex_lock(&rb->mu);
    if (rb->count > 0) {
        rb->head = (rb->head + 1) % 8;
        rb->count -= 1;
    }
    pthread_mutex_unlock(&rb->mu);
    return NULL;
}

int main() {
    SafeRingBuffer* rb = (SafeRingBuffer*)malloc(sizeof(SafeRingBuffer));
    pthread_mutex_init(&rb->mu, NULL);
    rb->head = 0;
    rb->tail = 0;
    rb->count = 0;

    pthread_t p;
    pthread_t c;
    pthread_create(&p, NULL, safe_producer, (void*)rb);
    pthread_create(&c, NULL, safe_consumer, (void*)rb);
    pthread_join(p, NULL);
    pthread_join(c, NULL);

    pthread_mutex_destroy(&rb->mu);
    free(rb);
    return 0;
}
