#include <pthread.h>
#include <stdlib.h>

typedef struct RingBuffer {
    pthread_mutex_t mu;
    pthread_cond_t not_empty;
    int buf[8];
    int head;
    int tail;
    int count;
} RingBuffer;

void* producer(void* arg) {
    RingBuffer* rb = (RingBuffer*)arg;
    /* BUG: Data race - modifies rb->count & rb->buf without holding rb->mu */
    rb->buf[rb->tail] = 123;
    rb->tail = (rb->tail + 1) % 8;
    rb->count += 1;
    /* BUG: Condvar signaled without holding associated mutex */
    pthread_cond_signal(&rb->not_empty);
    return NULL;
}

void* consumer(void* arg) {
    RingBuffer* rb = (RingBuffer*)arg;
    pthread_mutex_lock(&rb->mu);
    if (rb->count == 0) {
        pthread_cond_wait(&rb->not_empty, &rb->mu);
    }
    int v = rb->buf[rb->head];
    rb->head = (rb->head + 1) % 8;
    rb->count -= 1;
    pthread_mutex_unlock(&rb->mu);
    return NULL;
}

int main() {
    RingBuffer* rb = (RingBuffer*)malloc(sizeof(RingBuffer));
    pthread_mutex_init(&rb->mu, NULL);
    pthread_cond_init(&rb->not_empty, NULL);
    rb->head = 0;
    rb->tail = 0;
    rb->count = 0;

    pthread_t p;
    pthread_t c;
    pthread_create(&p, NULL, producer, (void*)rb);
    pthread_create(&c, NULL, consumer, (void*)rb);
    pthread_join(p, NULL);
    pthread_join(c, NULL);

    pthread_cond_destroy(&rb->not_empty);
    pthread_mutex_destroy(&rb->mu);
    free(rb);
    return 0;
}
