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
    float x = ((const cand_t *)a)->p, y = ((const cand_t *)b)->p;
    return (x < y) - (x > y);
}

int32_t nc_sample(nc_sampler_t *s, const float *logits, float temp, int top_k, float top_p) {
    int n_vocab = s->n_vocab;
    int32_t best = 0;
    for (int i = 1; i < n_vocab; i++)
        if (logits[i] > logits[best]) best = i;
    if (temp <= 0.0f) return best;

    /* Keep the top_k logits (partial selection is enough), then softmax and nucleus-cut. */
    cand_t *cand = s->cand;
    int k = top_k > 0 && top_k < n_vocab ? top_k : n_vocab;
    int n = 0;
    for (int i = 0; i < n_vocab; i++) {
        if (n < k) {
            cand[n++] = (cand_t){logits[i], i};
            if (n == k) qsort(cand, (size_t)n, sizeof(cand_t), cand_desc);
        } else if (logits[i] > cand[k - 1].p) {
            int j = k - 1;
            while (j > 0 && cand[j - 1].p < logits[i]) {
                cand[j] = cand[j - 1];
                j--;
            }
            cand[j] = (cand_t){logits[i], i};
        }
    }
    if (n < k) qsort(cand, (size_t)n, sizeof(cand_t), cand_desc);
    double sum = 0.0, mx = cand[0].p;
    for (int i = 0; i < n; i++) sum += (cand[i].p = (float)exp((cand[i].p - mx) / temp));
    double cum = 0.0;
    int keep = n;
    for (int i = 0; i < n; i++) {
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
