#ifndef NEONCODER_SPEC_H
#define NEONCODER_SPEC_H

#include <stdint.h>

#include "model.h"

/*
 * Greedy speculative decoding: a small draft model proposes k tokens, the
 * target checks them in one batch and keeps the prefix it agrees with plus
 * its own next token. Because batched and token-by-token evaluation give
 * bitwise identical logits, the output equals plain greedy decoding of the
 * target. Both contexts must already hold the same prompt, and the target's
 * logits for the next token must be current (nc_eval of the prompt). If the
 * caches can't be kept in step (different n_ctx, or the target picks an id
 * outside the draft's vocabulary) the rest is decoded without the draft. On
 * return the target cache holds the prompt plus the emitted tokens except
 * possibly the last one.
 */
typedef struct {
    int rounds, proposed, accepted;
} nc_spec_stats_t;

/* Called for each generated token; return nonzero to stop. */
typedef int (*nc_spec_emit_fn)(void *user, int32_t id);

/* Same token strings for every id the draft can produce (the target may have extra padding entries). */
int nc_same_vocab(const nc_model_t *target, const nc_model_t *draft);

/*
 * k: most tokens proposed per round. p_min: the draft stops proposing once its
 * most likely token has probability below this (0 = always propose k). It only
 * affects speed; the output is plain greedy decoding of the target either way.
 * Generates up to max_tokens (stopping on any id in stop); returns the count, or -1 on an eval error. */
int nc_spec_generate(nc_ctx_t *target, nc_ctx_t *draft, int k, float p_min, int max_tokens, const int32_t *stop,
                     int n_stop, nc_spec_emit_fn emit, void *user, nc_spec_stats_t *stats);

#endif
