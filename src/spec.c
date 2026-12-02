#include <stdlib.h>

#include "spec.h"

#define MAX_DRAFT 16

static int32_t argmax(const float *v, int n) {
    int32_t best = 0;
    for (int i = 1; i < n; i++)
        if (v[i] > v[best]) best = i;
    return best;
}

static int is_stop(int32_t id, const int32_t *stop, int n_stop) {
    for (int i = 0; i < n_stop; i++)
        if (id == stop[i]) return 1;
    return 0;
}

int nc_spec_generate(nc_ctx_t *target, nc_ctx_t *draft, int k, int max_tokens, const int32_t *stop,
                     int n_stop, nc_spec_emit_fn emit, void *user, nc_spec_stats_t *stats) {
    const nc_model_t *tm = nc_ctx_model(target), *dm = nc_ctx_model(draft);
    if (k < 1) k = 1;
    if (k > MAX_DRAFT) k = MAX_DRAFT;
    nc_spec_stats_t st = {0, 0, 0};
    int produced = 0;
    /* Drafting needs both caches in step; it is dropped (plain decoding continues) if they can't stay so. */
    int use_draft = nc_ctx_size(draft) == nc_ctx_size(target) && nc_pos(draft) == nc_pos(target);
    /* `next` is the target's choice: accepted, emitted, but not yet evaluated by either model. */
    int32_t next = argmax(nc_logits(target), tm->n_vocab);
    for (;;) {
        if (produced >= max_tokens || is_stop(next, stop, n_stop)) break;
        produced++;
        if (emit(user, next) || produced >= max_tokens) break;
        /* Like plain decoding, stop once the context is full rather than fail. */
        if (nc_pos(target) >= nc_ctx_size(target)) break;

        /* The draft can't take ids beyond its vocabulary (e.g. the target's padding entries). */
        if (next >= dm->n_vocab) use_draft = 0;
        /* Keep both caches within n_ctx: the batch below appends at most k + 1 tokens. */
        int room = nc_ctx_size(target) - nc_pos(target) - 1;
        int kk = k < room ? k : room;
        if (!use_draft || kk < 1) {
            if (nc_eval(target, &next, 1, 0)) return -1;
            next = argmax(nc_logits(target), tm->n_vocab);
            continue;
        }

        int32_t batch[MAX_DRAFT + 1];
        batch[0] = next;
        int dbase = nc_pos(draft);
        int32_t cur = next;
        for (int i = 1; i <= kk; i++) {
            if (nc_eval(draft, &cur, 1, 0)) return -1;
            cur = argmax(nc_logits(draft), dm->n_vocab);
            batch[i] = cur;
        }
        int tbase = nc_pos(target);
        if (nc_eval(target, batch, kk + 1, 1)) return -1;
        const float *lg = nc_logits(target);
        int32_t choice[MAX_DRAFT + 1];
        for (int i = 0; i <= kk; i++) choice[i] = argmax(lg + (size_t)i * tm->n_vocab, tm->n_vocab);

        int j = 0;
        while (j < kk && batch[j + 1] == choice[j]) j++;
        st.rounds++;
        st.proposed += kk;
        st.accepted += j;

        int stopped = 0, emitted = 0;
        for (int i = 1; i <= j && !stopped; i++) {
            if (is_stop(batch[i], stop, n_stop)) {
                stopped = 1;
                break;
            }
            produced++;
            emitted++;
            if (emit(user, batch[i]) || produced >= max_tokens) stopped = 1;
        }
        if (stopped) {
            /* Leave both caches holding exactly what was emitted (the draft never evaluated its last proposal). */
            nc_truncate(target, tbase + 1 + emitted);
            nc_truncate(draft, dbase + (1 + emitted < kk ? 1 + emitted : kk));
            break;
        }

        /* Drop the rejected positions from both caches. The draft never evaluated its last proposal. */
        nc_truncate(target, tbase + 1 + j);
        if (j == kk) {
            nc_truncate(draft, dbase + kk);
            if (nc_eval(draft, &batch[kk], 1, 0)) return -1;
        } else {
            nc_truncate(draft, dbase + 1 + j);
        }
        next = choice[j];
    }
    if (stats) *stats = st;
    return produced;
}
