#ifndef NEONCODER_POOL_H
#define NEONCODER_POOL_H

/*
 * Persistent worker pool. The calling thread acts as worker 0, so a pool of
 * size N starts N-1 threads. Not reentrant: one q4_pool_run at a time.
 */
typedef struct q4_pool q4_pool_t;

typedef void (*q4_pool_fn)(void *arg, int ith, int nth);

/* nthreads is clamped to [1, 256]; returns NULL only on allocation failure. */
q4_pool_t *q4_pool_create(int nthreads);
void q4_pool_destroy(q4_pool_t *pool);
int q4_pool_size(const q4_pool_t *pool);

/* Runs fn(arg, ith, nth) once for every ith in [0, nth) and waits for all of them. */
void q4_pool_run(q4_pool_t *pool, q4_pool_fn fn, void *arg);

#endif
