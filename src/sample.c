#include <math.h>
#include <stdlib.h>

#include "sample.h"

typedef struct {
    float p;
    int32_t id;
} cand_t;

struct nc_sampler {
    int n_vocab;
    uint64_t rng;
    cand_t *cand;
};

nc_sampler_t *nc_sampler_create(int n_vocab) {
    nc_sampler_t *s = calloc(1, sizeof(*s));
    if (!s) return NULL;
    s->n_vocab = n_vocab;
    s->cand = malloc(sizeof(cand_t) * (size_t)n_vocab);
    if (!s->cand) {
        free(s);
        return NULL;
    }
    nc_sampler_seed(s, 42);
    return s;
}

void nc_sampler_free(nc_sampler_t *s) {
    if (!s) return;
    free(s->cand);
    free(s);
}

void nc_sampler_seed(nc_sampler_t *s, uint64_t seed) { s->rng = seed ? seed : 0x9E3779B97F4A7C15ull; }

static double rng_uniform(nc_sampler_t *s) {
    s->rng ^= s->rng >> 12;
    s->rng ^= s->rng << 25;
    s->rng ^= s->rng >> 27;
    return (double)((s->rng * 0x2545F4914F6CDD1Dull) >> 11) / 9007199254740992.0;
}

static int cand_desc(const void *a, const void *b) {
    const cand_t *ca = a, *cb = b;
    int cmp = (ca->p < cb->p) - (ca->p > cb->p);
    if (cmp) return cmp;
    if (ca->p == cb->p) return (ca->id > cb->id) - (ca->id < cb->id);
    return 0;
}

static inline int cand_less(cand_t a, cand_t b) {
    return a.p < b.p || (a.p == b.p && a.id > b.id);
}

static void heap_sift_down(cand_t *h, int k, int idx) {
    cand_t v = h[idx];
    for (;;) {
        int left = 2 * idx + 1;
        if (left >= k) break;
        int smallest = left;
        int right = left + 1;
        if (right < k && cand_less(h[right], h[left])) smallest = right;
        if (!cand_less(h[smallest], v)) break;
        h[idx] = h[smallest];
        idx = smallest;
    }
    h[idx] = v;
}

int32_t nc_sample(nc_sampler_t *s, const float *logits, float temp, int top_k, float top_p) {
    int n_vocab = s->n_vocab;
    int32_t best = 0;
    for (int i = 1; i < n_vocab; i++)
        if (logits[i] > logits[best]) best = i;
    if (temp <= 0.0f) return best;

    /* Keep the top_k logits with a size-k min-heap (or all logits directly), then softmax and nucleus-cut. */
    cand_t *cand = s->cand;
    int k = top_k > 0 && top_k < n_vocab ? top_k : n_vocab;
    if (k == n_vocab) {
        for (int i = 0; i < n_vocab; i++) cand[i] = (cand_t){logits[i], i};
    } else {
        for (int i = 0; i < k; i++) cand[i] = (cand_t){logits[i], i};
        for (int i = k / 2 - 1; i >= 0; i--) heap_sift_down(cand, k, i);
        for (int i = k; i < n_vocab; i++) {
            if (logits[i] > cand[0].p) {
                cand[0] = (cand_t){logits[i], i};
                heap_sift_down(cand, k, 0);
            }
        }
    }
    qsort(cand, (size_t)k, sizeof(cand_t), cand_desc);
    double sum = 0.0, mx = cand[0].p;
    for (int i = 0; i < k; i++) sum += (cand[i].p = (float)exp((cand[i].p - mx) / temp));
    double cum = 0.0;
    int keep = k;
    for (int i = 0; i < k; i++) {
        cum += cand[i].p / sum;
        if (cum >= top_p) {
            keep = i + 1;
            break;
        }
    }
    double total = 0.0;
    for (int i = 0; i < keep; i++) total += cand[i].p;
    double r = rng_uniform(s) * total;
    for (int i = 0; i < keep; i++) {
        r -= cand[i].p;
        if (r <= 0.0) return cand[i].id;
    }
    return cand[keep - 1].id;
}
