#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "spec.h"

#define MAX_DRAFT 16

int nc_same_vocab(const nc_model_t *target, const nc_model_t *draft) {
    if (!target || !draft || !target->gguf || !draft->gguf) return 0;
    const gguf_kv_t *a = gguf_find_kv(target->gguf, "tokenizer.ggml.tokens");
    const gguf_kv_t *b = gguf_find_kv(draft->gguf, "tokenizer.ggml.tokens");
    if (!a || !b || !a->strs || !b->strs || b->count > a->count || draft->n_vocab > target->n_vocab) return 0;
    for (uint64_t i = 0; i < b->count; i++)
        if (a->strs[i].len != b->strs[i].len || memcmp(a->strs[i].ptr, b->strs[i].ptr, a->strs[i].len)) return 0;
    return 1;
}

static int32_t argmax(const float *v, int n) {
    int32_t best = 0;
    for (int i = 1; i < n; i++)
        if (v[i] > v[best]) best = i;
    return best;
}

/* Probability softmax gives v[best] (the maximum), without forming the distribution. */
static float top_prob(const float *v, int n, int32_t best) {
    float m = v[best], sum = 0.0f;
    for (int i = 0; i < n; i++) sum += expf(v[i] - m);
    return 1.0f / sum;
}

static int is_stop(int32_t id, const int32_t *stop, int n_stop) {
    for (int i = 0; i < n_stop; i++)
        if (id == stop[i]) return 1;
    return 0;
}

int nc_spec_generate(nc_ctx_t *target, nc_ctx_t *draft, int k, float p_min, int max_tokens, const int32_t *stop,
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
        /* n proposals; the draft has evaluated `dev` tokens of this round (n, or n + 1 if it stopped early). */
        int n = 0, dev = 0;
        int32_t cur = next;
        while (n < kk) {
            if (nc_eval(draft, &cur, 1, 0)) return -1;
            dev++;
            const float *dl = nc_logits(draft);
            cur = argmax(dl, dm->n_vocab);
            /* An unsure draft is usually wrong: stop proposing rather than make the target check a likely miss. */
            if (p_min > 0.0f && top_prob(dl, dm->n_vocab, cur) < p_min) break;
            batch[++n] = cur;
        }
        int tbase = nc_pos(target);
        if (nc_eval(target, batch, n + 1, 1)) return -1;
        const float *lg = nc_logits(target);
        int32_t choice[MAX_DRAFT + 1];
        for (int i = 0; i <= n; i++) choice[i] = argmax(lg + (size_t)i * tm->n_vocab, tm->n_vocab);

        int j = 0;
        while (j < n && batch[j + 1] == choice[j]) j++;
        st.rounds++;
        st.proposed += n;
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
            /* Leave both caches holding at most what was emitted. */
            nc_truncate(target, tbase + 1 + emitted);
            nc_truncate(draft, dbase + (1 + emitted < dev ? 1 + emitted : dev));
            break;
        }

        /* Both caches must now hold batch[0..j]: drop rejected positions, or catch the draft up by one. */
        nc_truncate(target, tbase + 1 + j);
        if (dev >= 1 + j) {
            nc_truncate(draft, dbase + 1 + j);
        } else if (nc_eval(draft, &batch[j], 1, 0)) {
            return -1;
        }
        next = choice[j];
    }
    if (stats) *stats = st;
    return produced;
}
