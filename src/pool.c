#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>

#include "pool.h"

#define MAX_POOL_THREADS 256
/* Roughly tens of microseconds of spinning before a worker sleeps. */
#define SPIN_LIMIT (1 << 16)

typedef struct {
    q4_pool_t *pool;
    int ith;
} worker_t;

struct q4_pool {
    int nthreads;
    pthread_t *threads;
    worker_t *workers;

    q4_pool_fn fn;
    void *arg;

    atomic_uint gen;
    atomic_int pending;
    atomic_int sleepers;
    atomic_int stop;

    pthread_mutex_t mu;
    pthread_cond_t cv;
};

static inline void cpu_relax(void) { __asm__ __volatile__("yield"); }

static void *worker_main(void *p) {
    worker_t *self = p;
    q4_pool_t *pool = self->pool;
    unsigned seen = 0;

    for (;;) {
        unsigned g;
        int spins = 0;
        while ((g = atomic_load_explicit(&pool->gen, memory_order_acquire)) == seen &&
               !atomic_load_explicit(&pool->stop, memory_order_relaxed) &&
               spins < SPIN_LIMIT) {
            cpu_relax();
            spins++;
        }
        if (g == seen && !atomic_load(&pool->stop)) {
            /*
             * sleepers++ then re-check gen pairs with run's gen++ then
             * check sleepers (all seq_cst): either we see the new gen, or
             * run sees us asleep and broadcasts under the mutex.
             */
            pthread_mutex_lock(&pool->mu);
            atomic_fetch_add(&pool->sleepers, 1);
            while ((g = atomic_load(&pool->gen)) == seen && !atomic_load(&pool->stop)) {
                pthread_cond_wait(&pool->cv, &pool->mu);
            }
            atomic_fetch_sub(&pool->sleepers, 1);
            pthread_mutex_unlock(&pool->mu);
        }
        if (atomic_load(&pool->stop)) return NULL;

        seen = g;
        pool->fn(pool->arg, self->ith, pool->nthreads);
        atomic_fetch_sub_explicit(&pool->pending, 1, memory_order_release);
    }
}

q4_pool_t *q4_pool_create(int nthreads) {
    if (nthreads < 1) nthreads = 1;
    if (nthreads > MAX_POOL_THREADS) nthreads = MAX_POOL_THREADS;

    q4_pool_t *pool = calloc(1, sizeof(*pool));
    if (!pool) return NULL;
    pool->threads = calloc((size_t)nthreads, sizeof(pthread_t));
    pool->workers = calloc((size_t)nthreads, sizeof(worker_t));
    if (!pool->threads || !pool->workers) {
        free(pool->threads);
        free(pool->workers);
        free(pool);
        return NULL;
    }
    pthread_mutex_init(&pool->mu, NULL);
    pthread_cond_init(&pool->cv, NULL);
    atomic_init(&pool->gen, 0);
    atomic_init(&pool->pending, 0);
    atomic_init(&pool->sleepers, 0);
    atomic_init(&pool->stop, 0);

    /* If a spawn fails, run with the threads that did start. */
    pool->nthreads = 1;
    for (int i = 1; i < nthreads; i++) {
        pool->workers[i] = (worker_t){pool, i};
        if (pthread_create(&pool->threads[i], NULL, worker_main, &pool->workers[i]) != 0) break;
        pool->nthreads = i + 1;
    }
    return pool;
}

void q4_pool_destroy(q4_pool_t *pool) {
    if (!pool) return;
    pthread_mutex_lock(&pool->mu);
    atomic_store(&pool->stop, 1);
    pthread_cond_broadcast(&pool->cv);
    pthread_mutex_unlock(&pool->mu);
    for (int i = 1; i < pool->nthreads; i++) pthread_join(pool->threads[i], NULL);
    pthread_cond_destroy(&pool->cv);
    pthread_mutex_destroy(&pool->mu);
    free(pool->threads);
    free(pool->workers);
    free(pool);
}

int q4_pool_size(const q4_pool_t *pool) { return pool ? pool->nthreads : 1; }

void q4_pool_run(q4_pool_t *pool, q4_pool_fn fn, void *arg) {
    if (!pool || pool->nthreads == 1) {
        fn(arg, 0, 1);
        return;
    }
    pool->fn = fn;
    pool->arg = arg;
    atomic_store_explicit(&pool->pending, pool->nthreads - 1, memory_order_relaxed);
    atomic_fetch_add(&pool->gen, 1);
    if (atomic_load(&pool->sleepers) > 0) {
        pthread_mutex_lock(&pool->mu);
        pthread_cond_broadcast(&pool->cv);
        pthread_mutex_unlock(&pool->mu);
    }

    fn(arg, 0, pool->nthreads);
    while (atomic_load_explicit(&pool->pending, memory_order_acquire) != 0) cpu_relax();
}
