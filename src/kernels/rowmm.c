#include <stdatomic.h>

#include "rowmm.h"

/* Rows per tile: each tile's weights are reused across all n tokens. */
#define ROW_TILE 16

typedef struct {
    const unsigned char *w, *x;
    size_t w_row_bytes, x_row_bytes;
    int rows, nblocks, n;
    float *y;
    row_dot_fn dot;
    tile_fn tile;
    int tile_tokens;
    atomic_int next_tile;
} job_t;

static void worker(void *arg, int ith, int nth) {
    (void)ith;
    (void)nth;
    job_t *j = arg;
    int ntiles = (j->rows + ROW_TILE - 1) / ROW_TILE;
    for (;;) {
        int tile = atomic_fetch_add_explicit(&j->next_tile, 1, memory_order_relaxed);
        if (tile >= ntiles) return;
        int r0 = tile * ROW_TILE;
        int r1 = r0 + ROW_TILE < j->rows ? r0 + ROW_TILE : j->rows;
        int t = 0;
        if (j->tile) {
            for (; t + j->tile_tokens <= j->n; t += j->tile_tokens) {
                const unsigned char *xt = j->x + (size_t)t * j->x_row_bytes;
                float *yt = j->y + (size_t)t * j->rows;
                for (int r = r0; r < r1; r++)
                    j->tile(j->w + (size_t)r * j->w_row_bytes, xt, j->x_row_bytes, j->nblocks, yt + r,
                            (size_t)j->rows);
            }
        }
        for (; t < j->n; t++) {
            const unsigned char *xt = j->x + (size_t)t * j->x_row_bytes;
            float *yt = j->y + (size_t)t * j->rows;
            for (int r = r0; r < r1; r++) yt[r] = j->dot(j->w + (size_t)r * j->w_row_bytes, xt, j->nblocks);
        }
    }
}

void rowmm_run_tiled(const void *w, size_t w_row_bytes, int rows, int cols, const void *x,
                     size_t x_row_bytes, int n, float *y, q4_pool_t *pool, row_dot_fn dot,
                     tile_fn tile, int tile_tokens) {
    job_t job = {w, x, w_row_bytes, x_row_bytes, rows, cols / Q4_BLOCK_WEIGHTS, n, y, dot,
                 n >= tile_tokens ? tile : NULL, tile_tokens, 0};
    atomic_init(&job.next_tile, 0);
    q4_pool_run(pool, worker, &job);
}

void rowmm_run(const void *w, size_t w_row_bytes, int rows, int cols, const void *x,
               size_t x_row_bytes, int n, float *y, q4_pool_t *pool, row_dot_fn dot) {
    rowmm_run_tiled(w, w_row_bytes, rows, cols, x, x_row_bytes, n, y, pool, dot, NULL, 1);
}
