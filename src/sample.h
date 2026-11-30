#ifndef NEONCODER_SAMPLE_H
#define NEONCODER_SAMPLE_H

#include <stdint.h>

/*
 * Token sampler: greedy when temp <= 0, otherwise top-k, then softmax at
 * temp, then nucleus (top-p) cut, then a draw from a seeded xorshift RNG.
 * top_k <= 0 means the whole vocabulary.
 */
typedef struct nc_sampler nc_sampler_t;

nc_sampler_t *nc_sampler_create(int n_vocab);
void nc_sampler_free(nc_sampler_t *s);
void nc_sampler_seed(nc_sampler_t *s, uint64_t seed);
int32_t nc_sample(nc_sampler_t *s, const float *logits, float temp, int top_k, float top_p);

#endif
