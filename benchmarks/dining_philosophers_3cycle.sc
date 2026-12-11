#include <pthread.h>

pthread_mutex_t lock_a;
pthread_mutex_t lock_b;
pthread_mutex_t lock_c;
int g_counter = 0;

void* philo_1(void* arg) {
    pthread_mutex_lock(&lock_a);
    pthread_mutex_lock(&lock_b);
    g_counter += 1;
    pthread_mutex_unlock(&lock_b);
    pthread_mutex_unlock(&lock_a);
    return NULL;
}

void* philo_2(void* arg) {
    pthread_mutex_lock(&lock_b);
    pthread_mutex_lock(&lock_c);
    g_counter += 1;
    pthread_mutex_unlock(&lock_c);
    pthread_mutex_unlock(&lock_b);
    return NULL;
}

void* philo_3(void* arg) {
    pthread_mutex_lock(&lock_c);
    pthread_mutex_lock(&lock_a);
    g_counter += 1;
    pthread_mutex_unlock(&lock_a);
    pthread_mutex_unlock(&lock_c);
    return NULL;
}

int main() {
    pthread_mutex_init(&lock_a, NULL);
    pthread_mutex_init(&lock_b, NULL);
    pthread_mutex_init(&lock_c, NULL);

    pthread_t t1;
    pthread_t t2;
    pthread_t t3;
    pthread_create(&t1, NULL, philo_1, NULL);
    pthread_create(&t2, NULL, philo_2, NULL);
    pthread_create(&t3, NULL, philo_3, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    pthread_join(t3, NULL);

    pthread_mutex_destroy(&lock_a);
    pthread_mutex_destroy(&lock_b);
    pthread_mutex_destroy(&lock_c);
    return 0;
}
