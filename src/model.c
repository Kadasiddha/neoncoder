#include <arm_neon.h>
#include <math.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "kernels/q4_matmul.h"
#include "kernels/qk.h"
#include "kernels/q4q8.h"
#include "kernels/q41.h"
#include "kernels/q4x4.h"
#include "kernels/qkx4.h"
#include "kernels/q6k.h"
#include "kernels/q8q8.h"
#include "model.h"

/* Tokens per internal batch: bounds scratch memory independent of prompt length. */
#define BATCH 64
/* Query tokens per attention work item during prompt processing; GQA groups up to 64 heads. */
#define ATTN_TB 8
/* Batches of at most this many tokens (decode, speculative checks) split attention by chunk instead. */
#define ATTN_SPLIT 8
_Static_assert(ATTN_SPLIT <= ATTN_TB, "attention scratch is sized by ATTN_TB");
/* Attention is computed in fixed chunks of positions whose partial results are merged in order. */
#define ATTN_CH 64
#define MAX_HEAD_DIM 256

__attribute__((format(printf, 3, 4)))
static void set_err(char *err, size_t errlen, const char *fmt, ...) {
    if (!err || !errlen) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
}

static int get_int(const gguf_t *g, const char *arch, const char *suffix, int *out) {
    char key[128];
    snprintf(key, sizeof(key), "%s.%s", arch, suffix);
    uint64_t v;
    if (!gguf_get_u64(g, key, &v) || v == 0 || v > (1u << 30)) return 0;
    *out = (int)v;
    return 1;
}

static int get_float(const gguf_t *g, const char *arch, const char *suffix, float *out) {
    char key[128];
    snprintf(key, sizeof(key), "%s.%s", arch, suffix);
    double v;
    if (!gguf_get_f64(g, key, &v)) return 0;
    *out = (float)v;
    return 1;
}

/* Finds a tensor and checks its shape; ne1 == 0 means 1-D. */
static const gguf_tensor_t *want(const gguf_t *g, const char *name, uint64_t ne0, uint64_t ne1,
                                 int optional, char *err, size_t errlen) {
    const gguf_tensor_t *t = gguf_find_tensor(g, name);
    if (!t) {
        if (!optional) set_err(err, errlen, "missing tensor '%s'", name);
        return NULL;
    }
    int dims = ne1 ? 2 : 1;
    if ((int)t->n_dims != dims || t->ne[0] != ne0 || (ne1 && t->ne[1] != ne1) || !t->data) {
        set_err(err, errlen, "tensor '%s' has shape [%llu, %llu] type %s, expected [%llu, %llu]",
                name, (unsigned long long)t->ne[0], (unsigned long long)t->ne[1],
                gguf_type_name(t->type), (unsigned long long)ne0, (unsigned long long)ne1);
        return NULL;
    }
    return t;
}

static const float *want_f32(const gguf_t *g, const char *name, uint64_t ne0, int optional,
                             char *err, size_t errlen) {
    const gguf_tensor_t *t = want(g, name, ne0, 0, optional, err, errlen);
    if (t && t->type != GGUF_TYPE_F32) {
        set_err(err, errlen, "tensor '%s' is %s, expected F32", name, gguf_type_name(t->type));
        return NULL;
    }
    return t ? t->data : NULL;
}

static int want_matrix(const gguf_t *g, const char *name, int cols, int rows, nc_weight_t *w,
                       char *err, size_t errlen) {
    const gguf_tensor_t *t = want(g, name, (uint64_t)cols, (uint64_t)rows, 0, err, errlen);
    if (!t) return 0;
    if (t->type != GGUF_TYPE_Q4_0 && t->type != GGUF_TYPE_Q4_1 && t->type != GGUF_TYPE_Q8_0 &&
        t->type != GGUF_TYPE_Q2_K && t->type != GGUF_TYPE_Q3_K &&
        t->type != GGUF_TYPE_Q6_K && t->type != GGUF_TYPE_Q4_K && t->type != GGUF_TYPE_Q5_K) {
        set_err(err, errlen,
                "tensor '%s' is %s; only Q4_0, Q4_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K and Q6_K matrices are supported",
                name, gguf_type_name(t->type));
        return 0;
    }
    if ((t->type == GGUF_TYPE_Q2_K || t->type == GGUF_TYPE_Q3_K ||
         t->type == GGUF_TYPE_Q4_K || t->type == GGUF_TYPE_Q5_K) && cols % QK_WEIGHTS) {
        set_err(err, errlen, "tensor '%s': %s rows must be a multiple of %d weights", name,
                gguf_type_name(t->type), QK_WEIGHTS);
        return 0;
    }
    *w = (nc_weight_t){t->type, t->data, rows, cols, NULL};
    return 1;
}

nc_model_t *nc_model_load(const char *path, char *err, size_t errlen) {
    gguf_t *g = gguf_open(path, err, errlen);
    if (!g) return NULL;
    nc_model_t *m = calloc(1, sizeof(*m));
    if (!m) {
        gguf_close(g);
        set_err(err, errlen, "out of memory");
        return NULL;
    }
    m->gguf = g;

    gguf_str_t arch_s = {NULL, 0};
    const char *arch = NULL;
    if (gguf_get_str(g, "general.architecture", &arch_s)) {
        if (gguf_str_eq(arch_s, "qwen2")) arch = "qwen2";
        else if (gguf_str_eq(arch_s, "llama")) arch = "llama";
        else if (gguf_str_eq(arch_s, "glm4")) arch = "glm4";
        else if (gguf_str_eq(arch_s, "qwen3")) arch = "qwen3";
        else if (gguf_str_eq(arch_s, "phi3")) arch = "phi3";
    }
    if (!arch) {
        set_err(err, errlen, "unsupported architecture '%.*s' (supported: qwen2, qwen3, llama, glm4, phi3)",
                arch_s.ptr ? (int)(arch_s.len > 64 ? 64 : arch_s.len) : 0, arch_s.ptr ? arch_s.ptr : "");
        goto fail;
    }
    m->rope_neox = arch[0] == 'q' || !strcmp(arch, "phi3");
    if (!get_int(g, arch, "block_count", &m->n_layer) ||
        !get_int(g, arch, "embedding_length", &m->d_model) ||
        !get_int(g, arch, "feed_forward_length", &m->d_ff) ||
        !get_int(g, arch, "attention.head_count", &m->n_head) ||
        !get_int(g, arch, "context_length", &m->n_ctx_train) ||
        !get_float(g, arch, "attention.layer_norm_rms_epsilon", &m->norm_eps)) {
        set_err(err, errlen, "missing or invalid %s hyperparameters", arch);
        goto fail;
    }
    if (!get_int(g, arch, "attention.head_count_kv", &m->n_head_kv)) m->n_head_kv = m->n_head;
    if (!get_float(g, arch, "rope.freq_base", &m->rope_base)) m->rope_base = 10000.0f;
    m->rope_pos_scale = 1.0f;
    m->rope_attn_factor = 1.0f;
    {
        char key[96];
        gguf_str_t st = {NULL, 0};
        float factor = 0.0f;
        snprintf(key, sizeof(key), "%s.rope.scaling.type", arch);
        int has_type = gguf_get_str(g, key, &st);
        if (has_type && !gguf_str_eq(st, "linear") && !gguf_str_eq(st, "none") && !gguf_str_eq(st, "longrope")) {
            set_err(err, errlen, "unsupported rope scaling '%.*s' (only linear)", (int)(st.len > 32 ? 32 : st.len), st.ptr);
            goto fail;
        }
        if ((has_type && gguf_str_eq(st, "linear") && get_float(g, arch, "rope.scaling.factor", &factor)) ||
            get_float(g, arch, "rope.scale_linear", &factor)) {
            if (!(factor > 0.0f)) {
                set_err(err, errlen, "invalid rope scaling factor");
                goto fail;
            }
            m->rope_pos_scale = 1.0f / factor;
        }
        if (get_float(g, arch, "rope.scaling.attn_factor", &m->rope_attn_factor) &&
            !(m->rope_attn_factor > 0.0f)) {
            set_err(err, errlen, "invalid rope attention factor");
            goto fail;
        }
    }
    if (m->n_head < 1 || m->n_head_kv < 1 || m->n_head % m->n_head_kv || m->n_head / m->n_head_kv > 64) {
        set_err(err, errlen, "inconsistent or unsupported head counts");
        goto fail;
    }
    /* Qwen3 sets the head size explicitly (n_head * head_dim may differ from d_model); others derive it. */
    int key_len = 0, value_len = 0;
    if (get_int(g, arch, "attention.key_length", &key_len)) {
        if (!get_int(g, arch, "attention.value_length", &value_len)) value_len = key_len;
        if (key_len < 1 || value_len != key_len) {
            set_err(err, errlen, "unsupported attention key/value lengths %d/%d", key_len, value_len);
            goto fail;
        }
        m->head_dim = key_len;
    } else {
        if (m->d_model % m->n_head) {
            set_err(err, errlen, "inconsistent or unsupported head counts");
            goto fail;
        }
        m->head_dim = m->d_model / m->n_head;
    }
    m->q_dim = m->n_head * m->head_dim;
    if (!get_int(g, arch, "rope.dimension_count", &m->rope_dims)) m->rope_dims = m->head_dim;
    if (m->rope_dims > m->head_dim || m->rope_dims % 8) {
        set_err(err, errlen, "unsupported rope dimension count %d (head_dim %d)", m->rope_dims, m->head_dim);
        goto fail;
    }
    if (m->head_dim % 16 || m->head_dim > MAX_HEAD_DIM || m->d_model % 32 || m->d_ff % 32 || m->q_dim % 32) {
        set_err(err, errlen, "unsupported dimensions (head_dim %d, d_model %d, d_ff %d)",
                m->head_dim, m->d_model, m->d_ff);
        goto fail;
    }

    const gguf_tensor_t *emb = gguf_find_tensor(g, "token_embd.weight");
    if (!emb || emb->n_dims != 2 || emb->ne[0] != (uint64_t)m->d_model || emb->ne[1] > (1u << 24)) {
        set_err(err, errlen, "missing or malformed token_embd.weight");
        goto fail;
    }
    m->n_vocab = (int)emb->ne[1];
    if (!want_matrix(g, "token_embd.weight", m->d_model, m->n_vocab, &m->tok_embd, err, errlen))
        goto fail;
    if (gguf_find_tensor(g, "output.weight")) {
        if (!want_matrix(g, "output.weight", m->d_model, m->n_vocab, &m->output, err, errlen))
            goto fail;
    } else {
        m->output = m->tok_embd;
    }
    if (!(m->output_norm = want_f32(g, "output_norm.weight", (uint64_t)m->d_model, 0, err, errlen)))
        goto fail;
    {
        char rerr[256] = "";
        m->rope_factors = want_f32(g, "rope_factors.weight", (uint64_t)(m->rope_dims / 2), 1, rerr, sizeof(rerr));
        if (rerr[0]) {
            set_err(err, errlen, "%s", rerr);
            goto fail;
        }
        if (m->rope_factors) {
            for (int i = 0; i < m->rope_dims / 2; i++) {
                if (!(m->rope_factors[i] > 0.0f && isfinite(m->rope_factors[i]))) {
                    set_err(err, errlen, "invalid rope_factors.weight[%d]", i);
                    goto fail;
                }
            }
        }
    }

    int kvd = m->n_head_kv * m->head_dim;
    m->layers = calloc((size_t)m->n_layer, sizeof(nc_layer_t));
    if (!m->layers) {
        set_err(err, errlen, "out of memory");
        goto fail;
    }
    for (int i = 0; i < m->n_layer; i++) {
        nc_layer_t *L = &m->layers[i];
        char n[96];
#define NAME(s) (snprintf(n, sizeof(n), "blk.%d.%s", i, s), n)
        if (!(L->attn_norm = want_f32(g, NAME("attn_norm.weight"), (uint64_t)m->d_model, 0, err, errlen)) ||
            !(L->ffn_norm = want_f32(g, NAME("ffn_norm.weight"), (uint64_t)m->d_model, 0, err, errlen)) ||
            !want_matrix(g, NAME("attn_output.weight"), m->q_dim, m->d_model, &L->wo, err, errlen) ||
            !want_matrix(g, NAME("ffn_down.weight"), m->d_ff, m->d_model, &L->w_down, err, errlen))
            goto fail;
        /* Phi-3 stores Q, K, V as one [q; k; v] matrix. */
        L->fused_qkv = !gguf_find_tensor(g, NAME("attn_q.weight"));
        if (L->fused_qkv) {
            if (!want_matrix(g, NAME("attn_qkv.weight"), m->d_model, m->q_dim + 2 * kvd, &L->wq, err, errlen)) goto fail;
        } else if (!want_matrix(g, NAME("attn_q.weight"), m->d_model, m->q_dim, &L->wq, err, errlen) ||
                   !want_matrix(g, NAME("attn_k.weight"), m->d_model, kvd, &L->wk, err, errlen) ||
                   !want_matrix(g, NAME("attn_v.weight"), m->d_model, kvd, &L->wv, err, errlen)) {
            goto fail;
        }
        /* GLM-4 stores gate and up as one [gate; up] matrix. */
        L->fused_gate_up = !gguf_find_tensor(g, NAME("ffn_gate.weight"));
        if (L->fused_gate_up) {
            if (!want_matrix(g, NAME("ffn_up.weight"), m->d_model, 2 * m->d_ff, &L->w_up, err, errlen)) goto fail;
        } else if (!want_matrix(g, NAME("ffn_gate.weight"), m->d_model, m->d_ff, &L->w_gate, err, errlen) ||
                   !want_matrix(g, NAME("ffn_up.weight"), m->d_model, m->d_ff, &L->w_up, err, errlen)) {
            goto fail;
        }
        /* Qwen2 has q/k/v biases; tolerate their absence but not a wrong shape. */
        char berr[256] = "";
        L->bq = want_f32(g, NAME("attn_q.bias"), (uint64_t)m->q_dim, 1, berr, sizeof(berr));
        L->bk = want_f32(g, NAME("attn_k.bias"), (uint64_t)kvd, 1, berr, sizeof(berr));
        L->bv = want_f32(g, NAME("attn_v.bias"), (uint64_t)kvd, 1, berr, sizeof(berr));
        L->q_norm = want_f32(g, NAME("attn_q_norm.weight"), (uint64_t)m->head_dim, 1, berr, sizeof(berr));
        L->k_norm = want_f32(g, NAME("attn_k_norm.weight"), (uint64_t)m->head_dim, 1, berr, sizeof(berr));
        L->attn_post_norm = want_f32(g, NAME("post_attention_norm.weight"), (uint64_t)m->d_model, 1, berr, sizeof(berr));
        L->ffn_post_norm = want_f32(g, NAME("post_ffw_norm.weight"), (uint64_t)m->d_model, 1, berr, sizeof(berr));
        if (berr[0]) {
            set_err(err, errlen, "%s", berr);
            goto fail;
        }
#undef NAME
    }
    return m;

fail:
    nc_model_free(m);
    return NULL;
}

static nc_weight_t *model_weights(nc_model_t *m, int i) {
    nc_layer_t *L = &m->layers[i / 7];
    nc_weight_t *w[7] = {&L->wq, &L->wk, &L->wv, &L->wo, &L->w_gate, &L->w_up, &L->w_down};
    return w[i % 7];
}

void nc_model_free(nc_model_t *m) {
    if (!m) return;
    free(m->layers);
    gguf_close(m->gguf);
    free(m);
}

struct nc_ctx {
    const nc_model_t *m;
    int n_ctx, pos, precise;
    q4_pool_t *pool;
    void *k_cache, *v_cache;  /* [layer][pos][kvd]: fp32 for precise contexts, else fp16 */
    int kv16;                 /* K/V cache entries are fp16 (int8 contexts) */
    float *x, *h, *q, *k, *v, *qkv, *att, *gate, *up;
    q8_block_t *xq;
    float *xsum;                /* per block of xq: scale * sum(qs), for repacked Q4_K / Q5_K */
    int xsum_ready;             /* whether xsum matches the current activations in xq */
    float *rope_cos, *rope_sin; /* [n_ctx][head_dim / 2] */
    int attn_q;                 /* max queries per attention item: ATTN_TB * GQA group */
    int attn_chunks;            /* ceil(n_ctx / ATTN_CH) */
    float *scores;              /* per worker: attn_q * ATTN_CH */
    float *kv_tile;             /* per worker: 2 * ATTN_CH * head_dim (one chunk's K and V rows as fp32) */
    float *attn_acc;            /* per worker: 2 * attn_q * head_dim (running state, chunk partial) */
    float *attn_ms;             /* per worker: 4 * attn_q (running max/sum, chunk max/sum) */
    float *part_a;              /* decode split: [ATTN_SPLIT * n_head][attn_chunks][head_dim] */
    float *part_ms;             /* decode split: [ATTN_SPLIT * n_head][attn_chunks][2] */
    float *logits;
    int logits_rows;
};

typedef struct {
    const nc_weight_t *w;
    void **tmp; /* one group-sized buffer per pool thread, allocated before anything is rewritten */
    atomic_int next;
} repack_job_t;

/* Bytes of one row of a matrix in its file format (only the repackable types). */
static size_t row_bytes(const nc_weight_t *w) {
    switch (w->type) {
    case GGUF_TYPE_Q4_0: return sizeof(q4_block_t) * (size_t)(w->cols / 32);
    case GGUF_TYPE_Q4_1: return sizeof(q41_block_t) * (size_t)(w->cols / 32);
    case GGUF_TYPE_Q8_0: return sizeof(q8_0_block_t) * (size_t)(w->cols / 32);
    case GGUF_TYPE_Q4_K: return sizeof(q4k_block_t) * (size_t)(w->cols / QK_WEIGHTS);
    case GGUF_TYPE_Q5_K: return sizeof(q5k_block_t) * (size_t)(w->cols / QK_WEIGHTS);
    default: return sizeof(q6k_block_t) * (size_t)(w->cols / Q6K_WEIGHTS);
    }
}

/*
 * Repacks 4-row groups in place: every repacked layout has exactly the size
 * of the original 4 rows, so each group is copied to a small buffer and
 * written back interleaved. The written pages become private copies of the
 * file mapping, so memory holds one copy.
 */
static void repack_worker(void *arg, int ith, int nth) {
    (void)nth;
    repack_job_t *j = arg;
    const nc_weight_t *w = j->w;
    size_t group = 4 * row_bytes(w);
    void *tmp = j->tmp[ith];
    const int chunk = 16;
    for (;;) {
        int g0 = atomic_fetch_add_explicit(&j->next, chunk, memory_order_relaxed);
        if (g0 >= w->rows / 4) break;
        int g1 = g0 + chunk < w->rows / 4 ? g0 + chunk : w->rows / 4;
        for (int g = g0; g < g1; g++) {
            unsigned char *p = (unsigned char *)w->packed + (size_t)g * group;
            memcpy(tmp, p, group);
            switch (w->type) {
            case GGUF_TYPE_Q4_0: q4x4_repack(tmp, 4, w->cols, (q4x4_block_t *)p, 0, 4); break;
            case GGUF_TYPE_Q4_1: q41x4_repack(tmp, 4, w->cols, (q41x4_block_t *)p, 0, 4); break;
            case GGUF_TYPE_Q8_0: q8x4_repack(tmp, 4, w->cols, (q8x4_block_t *)p, 0, 4); break;
            case GGUF_TYPE_Q4_K: q4kx4_repack(tmp, 4, w->cols, (q4kx4_block_t *)p, 0, 4); break;
            case GGUF_TYPE_Q5_K: q5kx4_repack(tmp, 4, w->cols, (q5kx4_block_t *)p, 0, 4); break;
            default: q6kx4_repack(tmp, 4, w->cols, (q6kx4_block_t *)p, 0, 4); break;
            }
        }
    }
}

/*
 * Repacks a Q4_0 / Q8_0 / Q4_K / Q5_K / Q6_K matrix (rows a multiple of 4; other
 * matrices keep their format and the row kernels) for the int8 kernels.
 * Returns 0 on failure.
 */
static int pack_weight(nc_weight_t *w, q4_pool_t *pool) {
    if (w->packed || w->rows % 4) return 1;
    if (w->type != GGUF_TYPE_Q4_0 && w->type != GGUF_TYPE_Q4_1 && w->type != GGUF_TYPE_Q8_0 &&
        w->type != GGUF_TYPE_Q4_K && w->type != GGUF_TYPE_Q5_K && w->type != GGUF_TYPE_Q6_K)
        return 1;
    size_t bytes = row_bytes(w) * (size_t)w->rows;
    long page = sysconf(_SC_PAGESIZE);
    uintptr_t a = (uintptr_t)w->data & ~((uintptr_t)page - 1);
    uintptr_t e = ((uintptr_t)w->data + bytes + (uintptr_t)page - 1) & ~((uintptr_t)page - 1);
    int nth = q4_pool_size(pool);
    size_t group = 4 * row_bytes(w);
    void *tmp[256] = {0};
    int ok = 1;
    for (int i = 0; i < nth && ok; i++) ok = (tmp[i] = malloc(group)) != NULL;
    /* The mapping is private, so writes never reach the file. */
    if (ok && mprotect((void *)a, e - a, PROT_READ | PROT_WRITE)) ok = 0;
    if (ok) {
        w->packed = (void *)w->data;
        repack_job_t job = {w, tmp, 0};
        atomic_init(&job.next, 0);
        q4_pool_run(pool, repack_worker, &job);
    }
    for (int i = 0; i < nth; i++) free(tmp[i]);
    return ok;
}

nc_ctx_t *nc_ctx_create(const nc_model_t *m, int n_ctx, int n_threads, int precise, char *err,
                        size_t errlen) {
    if (n_ctx < 1) {
        set_err(err, errlen, "n_ctx must be positive");
        return NULL;
    }
    nc_ctx_t *c = calloc(1, sizeof(*c));
    if (!c) return NULL;
    c->m = m;
    c->n_ctx = n_ctx;
    c->precise = precise;
    c->pool = q4_pool_create(n_threads);
    int d = m->d_model, f = m->d_ff, kvd = m->n_head_kv * m->head_dim;
    size_t cache = (size_t)m->n_layer * n_ctx * kvd;
    int nth = q4_pool_size(c->pool);
    c->kv16 = !precise;
    size_t kv_elt = c->kv16 ? sizeof(float16_t) : sizeof(float);
    c->k_cache = malloc(kv_elt * cache);
    c->v_cache = malloc(kv_elt * cache);
    c->x = malloc(sizeof(float) * BATCH * d);
    c->h = malloc(sizeof(float) * BATCH * d);
    c->q = malloc(sizeof(float) * BATCH * m->q_dim);
    c->k = malloc(sizeof(float) * BATCH * kvd);
    c->v = malloc(sizeof(float) * BATCH * kvd);
    c->qkv = malloc(sizeof(float) * BATCH * (size_t)(m->q_dim + 2 * kvd));
    c->att = malloc(sizeof(float) * BATCH * m->q_dim);
    c->gate = malloc(sizeof(float) * BATCH * 2 * f); /* fused gate+up writes 2 * d_ff per token */
    c->up = malloc(sizeof(float) * BATCH * f);
    int widest = f > d ? f : d;
    if (m->q_dim > widest) widest = m->q_dim;
    c->xq = malloc(sizeof(q8_block_t) * BATCH * (size_t)(widest / 32));
    c->xsum = malloc(sizeof(float) * BATCH * (size_t)(widest / 32));
    size_t rope = (size_t)n_ctx * (size_t)(m->head_dim / 2);
    c->rope_cos = malloc(sizeof(float) * rope);
    c->rope_sin = malloc(sizeof(float) * rope);
    c->attn_q = ATTN_TB * (m->n_head / m->n_head_kv);
    c->attn_chunks = (n_ctx + ATTN_CH - 1) / ATTN_CH;
    size_t split_q = (size_t)ATTN_SPLIT * m->n_head * c->attn_chunks;
    c->scores = malloc(sizeof(float) * (size_t)nth * c->attn_q * ATTN_CH);
    c->kv_tile = malloc(sizeof(float) * (size_t)nth * 2 * ATTN_CH * m->head_dim);
    c->attn_acc = malloc(sizeof(float) * (size_t)nth * 2 * c->attn_q * m->head_dim);
    c->attn_ms = malloc(sizeof(float) * (size_t)nth * 4 * c->attn_q);
    c->part_a = malloc(sizeof(float) * split_q * m->head_dim);
    c->part_ms = malloc(sizeof(float) * split_q * 2);
    c->logits = malloc(sizeof(float) * (size_t)m->n_vocab);
    c->logits_rows = 1;
    if (!c->pool || !c->k_cache || !c->v_cache || !c->x || !c->h || !c->q || !c->k || !c->v || !c->qkv ||
        !c->att || !c->gate || !c->up || !c->xq || !c->xsum || !c->rope_cos || !c->rope_sin || !c->scores ||
        !c->kv_tile || !c->attn_acc || !c->attn_ms || !c->part_a || !c->part_ms || !c->logits) {
        set_err(err, errlen, "out of memory (KV cache needs %.1f MB for n_ctx %d)",
                2.0 * (double)kv_elt * (double)cache / 1e6, n_ctx);
        nc_ctx_free(c);
        return NULL;
    }
    int half = m->rope_dims / 2;
    for (int i = 0; i < half; i++) {
        float inv_freq = (float)pow((double)m->rope_base, -2.0 * i / m->rope_dims);
        if (m->rope_factors) inv_freq /= m->rope_factors[i];
        for (int pos = 0; pos < n_ctx; pos++) {
            float theta = (float)pos * m->rope_pos_scale * inv_freq;
            c->rope_cos[(size_t)pos * half + i] = cosf(theta) * m->rope_attn_factor;
            c->rope_sin[(size_t)pos * half + i] = sinf(theta) * m->rope_attn_factor;
        }
    }
    if (precise && m->repacked) {
        set_err(err, errlen, "this model was repacked for int8 contexts; load it again for a precise one");
        nc_ctx_free(c);
        return NULL;
    }
    if (!precise) {
        nc_model_t *mm = (nc_model_t *)m;
        mm->repacked = 1;
        int ok = 1;
        for (int i = 0; ok && i < 7 * m->n_layer; i++) ok = pack_weight(model_weights(mm, i), c->pool);
        if (ok && m->output.data != m->tok_embd.data) ok = pack_weight(&mm->output, c->pool);
        if (!ok) {
            set_err(err, errlen, "out of memory repacking weights");
            nc_ctx_free(c);
            return NULL;
        }
    }
    return c;
}

void nc_ctx_free(nc_ctx_t *c) {
    if (!c) return;
    q4_pool_destroy(c->pool);
    free(c->k_cache); free(c->v_cache); free(c->x); free(c->h); free(c->q); free(c->k);
    free(c->v); free(c->qkv); free(c->att); free(c->gate); free(c->up); free(c->xq); free(c->xsum); free(c->rope_cos);
    free(c->rope_sin); free(c->scores); free(c->kv_tile); free(c->attn_acc);
    free(c->attn_ms); free(c->part_a); free(c->part_ms); free(c->logits);
    free(c);
}

const float *nc_logits(const nc_ctx_t *c) { return c->logits; }
int nc_pos(const nc_ctx_t *c) { return c->pos; }
void nc_reset(nc_ctx_t *c) { c->pos = 0; }
void nc_truncate(nc_ctx_t *c, int pos) {
    if (pos >= 0 && pos < c->pos) c->pos = pos;
}
int nc_ctx_size(const nc_ctx_t *c) { return c->n_ctx; }
const nc_model_t *nc_ctx_model(const nc_ctx_t *c) { return c->m; }

static float dot_f32(const float *a, const float *b, int n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float s = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

/*
 * exp(x) as 2^k * e^r with |r| <= ln2/2 and a degree-6 polynomial (~1 ulp),
 * for x in [-87, 88]. exp_f32 clamps its inputs to that range so the
 * exponent stays in range; NaN propagates.
 */
static inline float32x4_t exp_f32_unclamped(float32x4_t x) {
    float32x4_t k = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f));
    float32x4_t r = vfmsq_f32(x, k, vdupq_n_f32(0.693145751953125f));
    r = vfmsq_f32(r, k, vdupq_n_f32(1.42860682030941723e-06f));
    float32x4_t p = vdupq_n_f32(1.0f / 720.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t e = vshlq_n_s32(vcvtq_s32_f32(k), 23);
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), e));
}

static inline float32x4_t exp_f32(float32x4_t x) {
    return exp_f32_unclamped(vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0f)), vdupq_n_f32(-87.0f)));
}

/* exp_f32 for x <= 0 (or NaN), where the upper clamp never applies: same results, one op less. */
static inline float32x4_t exp_f32_nonpos(float32x4_t x) {
    return exp_f32_unclamped(vmaxq_f32(x, vdupq_n_f32(-87.0f)));
}

static void rmsnorm(float *out, const float *x, const float *w, int n, float eps) {
    float ss = dot_f32(x, x, n);
    float scale = 1.0f / sqrtf(ss / (float)n + eps);
    float32x4_t s = vdupq_n_f32(scale);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t xv = vld1q_f32(x + i);
        float32x4_t wv = vld1q_f32(w + i);
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(xv, s), wv));
    }
    for (; i < n; i++) out[i] = x[i] * scale * w[i];
}

/* Dequantizes one embedding row into out. */
static void embed_row(const nc_weight_t *w, int row, float *out) {
    int nb = w->cols / 32;
    if (w->type == GGUF_TYPE_Q4_0) {
        const q4_block_t *b = (const q4_block_t *)w->data + (size_t)row * nb;
        for (int k = 0; k < nb; k++) {
            float s = (float)b[k].scale;
            for (int i = 0; i < 16; i++) {
                out[k * 32 + i] = (float)((b[k].qs[i] & 0x0F) - 8) * s;
                out[k * 32 + 16 + i] = (float)((b[k].qs[i] >> 4) - 8) * s;
            }
        }
    } else if (w->type == GGUF_TYPE_Q4_1) {
        q41_dequant_row((const q41_block_t *)w->data + (size_t)row * nb, w->cols, out);
    } else if (w->type == GGUF_TYPE_Q2_K) {
        q2k_dequant_row((const q2k_block_t *)w->data + (size_t)row * (w->cols / QK_WEIGHTS), w->cols, out);
    } else if (w->type == GGUF_TYPE_Q3_K) {
        q3k_dequant_row((const q3k_block_t *)w->data + (size_t)row * (w->cols / QK_WEIGHTS), w->cols, out);
    } else if (w->type == GGUF_TYPE_Q6_K) {
        q6k_dequant_row((const q6k_block_t *)w->data + (size_t)row * (w->cols / Q6K_WEIGHTS), w->cols, out);
    } else if (w->type == GGUF_TYPE_Q4_K) {
        q4k_dequant_row((const q4k_block_t *)w->data + (size_t)row * (w->cols / QK_WEIGHTS), w->cols, out);
    } else if (w->type == GGUF_TYPE_Q5_K) {
        q5k_dequant_row((const q5k_block_t *)w->data + (size_t)row * (w->cols / QK_WEIGHTS), w->cols, out);
    } else {
        const q8_0_block_t *b = (const q8_0_block_t *)w->data + (size_t)row * nb;
        for (int k = 0; k < nb; k++)
            for (int i = 0; i < 32; i++) out[k * 32 + i] = (float)b[k].qs[i] * (float)b[k].scale;
    }
}

static void quantize_input(nc_ctx_t *c, const float *x, int n, int cols, int need_sums) {
    if (need_sums) q8_quantize_sums_neon(x, n, cols, c->xq, c->xsum);
    else q8_quantize_neon(x, n, cols, c->xq);
    c->xsum_ready = need_sums;
}

/* Repacked matrices of one type sharing the quantized input in c->xq, in one pool dispatch. */
static void packed_multi(nc_ctx_t *c, int k, const nc_weight_t *const *w, float *const *y, int n) {
    const void *p[4];
    int rows[4];
    for (int i = 0; i < k; i++) {
        p[i] = w[i]->packed;
        rows[i] = w[i]->rows;
    }
    int cols = w[0]->cols;
    switch (w[0]->type) {
    case GGUF_TYPE_Q4_0: q4x4q8_matmul_multi(k, (const q4x4_block_t *const *)p, rows, cols, c->xq, n, y, c->pool); break;
    case GGUF_TYPE_Q8_0: q8x4q8_matmul_multi(k, (const q8x4_block_t *const *)p, rows, cols, c->xq, n, y, c->pool); break;
    case GGUF_TYPE_Q4_1:
    case GGUF_TYPE_Q4_K:
    case GGUF_TYPE_Q5_K:
        if (!c->xsum_ready) {
            q8_block_sums(c->xq, (size_t)n * (size_t)(cols / 32), c->xsum);
            c->xsum_ready = 1;
        }
        if (w[0]->type == GGUF_TYPE_Q4_1)
            q41x4q8_matmul_multi(k, (const q41x4_block_t *const *)p, rows, cols, c->xq, c->xsum, n, y, c->pool);
        else if (w[0]->type == GGUF_TYPE_Q4_K)
            q4kx4q8_matmul_multi(k, (const q4kx4_block_t *const *)p, rows, cols, c->xq, c->xsum, n, y, c->pool);
        else
            q5kx4q8_matmul_multi(k, (const q5kx4_block_t *const *)p, rows, cols, c->xq, c->xsum, n, y, c->pool);
        break;
    default: q6kx4q8_matmul_multi(k, (const q6kx4_block_t *const *)p, rows, cols, c->xq, n, y, c->pool); break;
    }
}

static int same_packed(const nc_weight_t *a, const nc_weight_t *b) {
    return a->packed && b->packed && a->type == b->type;
}

/*
 * y = W x for n tokens. In int8 mode x is quantized into c->xq first, unless
 * `quantized` says it already holds x (Q/K/V share one quantized input).
 */
static void matmul(nc_ctx_t *c, const nc_weight_t *w, const float *x, int n, float *y, int quantized) {
    if (c->precise) {
        if (w->type == GGUF_TYPE_Q4_0) q4_matmul_neon(w->data, w->rows, w->cols, x, n, y, c->pool);
        else if (w->type == GGUF_TYPE_Q2_K) q2kf_matmul_neon(w->data, w->rows, w->cols, x, n, y, c->pool);
        else if (w->type == GGUF_TYPE_Q3_K) q3kf_matmul_neon(w->data, w->rows, w->cols, x, n, y, c->pool);
        else if (w->type == GGUF_TYPE_Q6_K) q6kf_matmul_neon(w->data, w->rows, w->cols, x, n, y, c->pool);
        else if (w->type == GGUF_TYPE_Q4_K) q4kf_matmul_neon(w->data, w->rows, w->cols, x, n, y, c->pool);
        else if (w->type == GGUF_TYPE_Q5_K) q5kf_matmul_neon(w->data, w->rows, w->cols, x, n, y, c->pool);
        else if (w->type == GGUF_TYPE_Q4_1) q41f_matmul_neon(w->data, w->rows, w->cols, x, n, y, c->pool);
        else q8f_matmul_neon(w->data, w->rows, w->cols, x, n, y, c->pool);
        return;
    }
    if (!quantized)
        quantize_input(c, x, n, w->cols,
                       w->packed &&
                           (w->type == GGUF_TYPE_Q4_1 || w->type == GGUF_TYPE_Q4_K || w->type == GGUF_TYPE_Q5_K));
    if (w->packed) packed_multi(c, 1, &w, &y, n);
    else if (w->type == GGUF_TYPE_Q4_0) q4q8_matmul_neon(w->data, w->rows, w->cols, c->xq, n, y, c->pool);
    else if (w->type == GGUF_TYPE_Q2_K) q2k8_matmul_neon(w->data, w->rows, w->cols, c->xq, n, y, c->pool);
    else if (w->type == GGUF_TYPE_Q3_K) q3k8_matmul_neon(w->data, w->rows, w->cols, c->xq, n, y, c->pool);
    else if (w->type == GGUF_TYPE_Q6_K) q6k8_matmul_neon(w->data, w->rows, w->cols, c->xq, n, y, c->pool);
    else if (w->type == GGUF_TYPE_Q4_K) q4k8_matmul_neon(w->data, w->rows, w->cols, c->xq, n, y, c->pool);
    else if (w->type == GGUF_TYPE_Q5_K) q5k8_matmul_neon(w->data, w->rows, w->cols, c->xq, n, y, c->pool);
    else if (w->type == GGUF_TYPE_Q4_1) q41q8_matmul_neon(w->data, w->rows, w->cols, c->xq, n, y, c->pool);
    else q8q8_matmul_neon(w->data, w->rows, w->cols, c->xq, n, y, c->pool);
}

/*
 * Rotary embedding over the first rope_dims values of each head, rotating by
 * pos * inv_freq[i]. NEOX (qwen2) pairs value i with i + rope_dims/2; the
 * original style (llama) pairs 2i with 2i+1. Values past rope_dims are untouched.
 */
static void rope(const nc_ctx_t *c, float *v, int n_heads, int pos) {
    int hd = c->m->head_dim, half = c->m->rope_dims / 2;
    const float *cs = c->rope_cos + (size_t)pos * half, *sn = c->rope_sin + (size_t)pos * half;
    for (int h = 0; h < n_heads; h++) {
        float *p = v + h * hd;
        if (c->m->rope_neox) {
            for (int i = 0; i < half; i += 4) {
                float32x4_t a = vld1q_f32(p + i), b = vld1q_f32(p + half + i);
                float32x4_t c4 = vld1q_f32(cs + i), s4 = vld1q_f32(sn + i);
                vst1q_f32(p + i, vfmsq_f32(vmulq_f32(a, c4), b, s4));
                vst1q_f32(p + half + i, vfmaq_f32(vmulq_f32(a, s4), b, c4));
            }
        } else {
            for (int i = 0; i < half; i += 4) {
                float32x4x2_t ab = vld2q_f32(p + 2 * i);
                float32x4_t c4 = vld1q_f32(cs + i), s4 = vld1q_f32(sn + i);
                float32x4x2_t r;
                r.val[0] = vfmsq_f32(vmulq_f32(ab.val[0], c4), ab.val[1], s4);
                r.val[1] = vfmaq_f32(vmulq_f32(ab.val[0], s4), ab.val[1], c4);
                vst2q_f32(p + 2 * i, r);
            }
        }
    }
}

/*
 * In place s[p] = exp(s[p] - mx) over len scores, mx being their maximum;
 * reports the sum. Every s[p] - mx is <= 0, so exp_f32_nonpos applies.
 */
static float softmax_exp(float *s, int len, float mx) {
    float32x4_t sum = vdupq_n_f32(0.0f), m4 = vdupq_n_f32(mx);
    int p = 0;
    for (; p + 4 <= len; p += 4) {
        float32x4_t e = exp_f32_nonpos(vsubq_f32(vld1q_f32(s + p), m4));
        vst1q_f32(s + p, e);
        sum = vaddq_f32(sum, e);
    }
    float tot = vaddvq_f32(sum);
    if (p < len) {
        float tmp[4] = {0, 0, 0, 0}, out[4];
        for (int i = 0; p + i < len; i++) tmp[i] = s[p + i];
        vst1q_f32(out, exp_f32_nonpos(vsubq_f32(vld1q_f32(tmp), m4)));
        for (int i = 0; p + i < len; i++) {
            s[p + i] = out[i];
            tot += out[i];
        }
    }
    return tot;
}

static inline float exp1(float x) { return vgetq_lane_f32(exp_f32(vdupq_n_f32(x)), 0); }

/*
 * K/V cache access. Int8 contexts store the cache as fp16 (half the memory
 * and bandwidth); precise contexts keep fp32. Attention always computes in
 * fp32: fp16 entries are widened on load. Every function taking `f16` is
 * always inlined with a constant flag, so each cache type gets its own code
 * and the fp32 path compiles to exactly the plain loads.
 */
#define KV_INLINE static inline __attribute__((always_inline))

/* Address of element i of a cache array. */
KV_INLINE const void *kv_at(const void *p, size_t i, int f16) {
    return (const char *)p + i * (f16 ? sizeof(float16_t) : sizeof(float));
}

/* Stores n fp32 values (n a multiple of 8) at element `base` of a cache array, rounding to nearest for fp16. */
static void kv_store(void *cache, size_t base, const float *src, size_t n, int f16) {
    if (!f16) {
        memcpy((float *)cache + base, src, sizeof(float) * n);
        return;
    }
    float16_t *d = (float16_t *)cache + base;
    for (size_t i = 0; i < n; i += 8)
        vst1q_f16(d + i, vcvt_high_f16_f32(vcvt_f16_f32(vld1q_f32(src + i)), vld1q_f32(src + i + 4)));
}

/*
 * Widens cache rows [0, n) (row stride kvd) to fp32 rows of stride hd in t,
 * zero-filling rows [n, round4(n)) so 4-row tiles never read stale data.
 */
KV_INLINE void kv_tile_load(float *t, const void *src, int n, int kvd, int hd, int f16) {
    for (int r = 0; r < n; r++) {
        float *d = t + (size_t)r * hd;
        if (f16) {
            const float16_t *h = (const float16_t *)src + (size_t)r * kvd;
            for (int i = 0; i < hd; i += 8) {
                float16x8_t x = vld1q_f16(h + i);
                vst1q_f32(d + i, vcvt_f32_f16(vget_low_f16(x)));
                vst1q_f32(d + i + 4, vcvt_high_f32_f16(x));
            }
        } else {
            memcpy(d, (const float *)src + (size_t)r * kvd, sizeof(float) * (size_t)hd);
        }
    }
    int n4 = (n + 3) & ~3;
    if (n4 > n) memset(t + (size_t)n * hd, 0, sizeof(float) * (size_t)(n4 - n) * hd);
}

/* Horizontal sums of four vectors, each (l0 + l1) + (l2 + l3): lane j is the sum of vector j. */
static inline float32x4_t hsum4(float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d) {
    return vpaddq_f32(vpaddq_f32(a, b), vpaddq_f32(c, d));
}

/*
 * Scores of 4 queries against 4 consecutive K rows (stride hd). Every
 * (query, position) pair is one float32x4 accumulator over head_dim in
 * ascending order, then hsum4, so a score never depends on how pairs are
 * tiled; out[x] = query x's four scores times scale.
 */
static inline void qk4x4(const float *const q[4], const float *k, int hd, float scale, float32x4_t out[4]) {
    float32x4_t s[4][4];
    for (int a = 0; a < 4; a++)
        for (int b = 0; b < 4; b++) s[a][b] = vdupq_n_f32(0.0f);
    for (int i = 0; i < hd; i += 4) {
        float32x4_t kv[4] = {vld1q_f32(k + i), vld1q_f32(k + hd + i), vld1q_f32(k + 2 * hd + i),
                             vld1q_f32(k + 3 * hd + i)};
        for (int a = 0; a < 4; a++) {
            float32x4_t qv = vld1q_f32(q[a] + i);
            for (int b = 0; b < 4; b++) s[a][b] = vfmaq_f32(s[a][b], qv, kv[b]);
        }
    }
    for (int a = 0; a < 4; a++) out[a] = vmulq_n_f32(hsum4(s[a][0], s[a][1], s[a][2], s[a][3]), scale);
}

/*
 * Partial attention of nq queries sharing one KV head over positions
 * [p0, p1): query k sees positions below len[k] (len never decreases with k).
 * For each query with len[k] > p0 writes ms[2k] = max score, ms[2k+1] =
 * sum of exp(score - max) and a[k] = that-weighted sum of V rows, each
 * output element accumulated by one fma per position in ascending order
 * starting from zero. The chunk's K/V rows are widened once into kt (2 *
 * ATTN_CH * hd floats) and shared by all queries. Each (query, position)
 * pair and each output element is computed the same way however queries
 * are grouped, so results don't depend on the work split.
 */
KV_INLINE void attn_partial_kv(const float *const *q, const int *len, int nq, const void *kc,
                               const void *vc, int kvd, int hd, float scale, int p0, int p1, float *sc,
                               float *ms, float *a, float *kt, int f16) {
    int kf = 0;
    while (kf < nq && len[kf] <= p0) kf++;
    if (kf == nq) return;
    int nrow = (len[nq - 1] < p1 ? len[nq - 1] : p1) - p0;
    float *vt = kt + (size_t)ATTN_CH * hd;
    kv_tile_load(kt, kv_at(kc, (size_t)p0 * kvd, f16), nrow, kvd, hd, f16);
    kv_tile_load(vt, kv_at(vc, (size_t)p0 * kvd, f16), nrow, kvd, hd, f16);
    for (int k0 = kf; k0 < nq; k0 += 4) {
        int kn = nq - k0 < 4 ? nq - k0 : 4, pe[4];
        for (int x = 0; x < kn; x++) pe[x] = (len[k0 + x] < p1 ? len[k0 + x] : p1) - p0;
        int lmax = pe[kn - 1], lmin = pe[0];
        /* A partial tile repeats its first query and drops the extra results. */
        const float *qq[4];
        const float *w[4];
        for (int x = 0; x < 4; x++) {
            qq[x] = q[k0 + (x < kn ? x : 0)];
            w[x] = sc + (size_t)(k0 + (x < kn ? x : 0)) * ATTN_CH;
        }
        /* Scores for whole 4-row tiles (entries past a query's length are never read), with
         * each query's running max over its complete groups of 4. */
        float32x4_t mv[4];
        for (int x = 0; x < 4; x++) mv[x] = vdupq_n_f32(-INFINITY);
        for (int p = 0; p < lmax; p += 4) {
            float32x4_t o[4];
            qk4x4(qq, kt + (size_t)p * hd, hd, scale, o);
            for (int x = 0; x < kn; x++) {
                vst1q_f32(sc + (size_t)(k0 + x) * ATTN_CH + p, o[x]);
                if (p + 4 <= pe[x]) mv[x] = vmaxq_f32(mv[x], o[x]);
            }
        }
        for (int x = 0; x < kn; x++) {
            float *s = sc + (size_t)(k0 + x) * ATTN_CH, mx = vmaxvq_f32(mv[x]);
            for (int p = pe[x] & ~3; p < pe[x]; p++) mx = s[p] > mx ? s[p] : mx;
            ms[2 * (k0 + x)] = mx;
            ms[2 * (k0 + x) + 1] = softmax_exp(s, pe[x], mx);
        }

        /* V over the positions all queries of the tile see: 4 queries x 16 dims in registers. */
        for (int i = 0; i < hd; i += 16) {
            float32x4_t r[4][4];
            for (int x = 0; x < 4; x++)
                for (int b = 0; b < 4; b++) r[x][b] = vdupq_n_f32(0.0f);
            int pp = 0;
            for (; pp + 4 <= lmin; pp += 4) {
                float32x4_t wv[4] = {vld1q_f32(w[0] + pp), vld1q_f32(w[1] + pp), vld1q_f32(w[2] + pp),
                                     vld1q_f32(w[3] + pp)};
                const float *vr = vt + (size_t)pp * hd + i;
#define ATTN_V_ROW(j)                                                                      \
    do {                                                                                   \
        float32x4_t v0 = vld1q_f32(vr + (j) * hd), v1 = vld1q_f32(vr + (j) * hd + 4);      \
        float32x4_t v2 = vld1q_f32(vr + (j) * hd + 8), v3 = vld1q_f32(vr + (j) * hd + 12); \
        for (int x = 0; x < 4; x++) {                                                      \
            r[x][0] = vfmaq_laneq_f32(r[x][0], v0, wv[x], j);                              \
            r[x][1] = vfmaq_laneq_f32(r[x][1], v1, wv[x], j);                              \
            r[x][2] = vfmaq_laneq_f32(r[x][2], v2, wv[x], j);                              \
            r[x][3] = vfmaq_laneq_f32(r[x][3], v3, wv[x], j);                              \
        }                                                                                  \
    } while (0)
                ATTN_V_ROW(0);
                ATTN_V_ROW(1);
                ATTN_V_ROW(2);
                ATTN_V_ROW(3);
#undef ATTN_V_ROW
            }
            for (; pp < lmin; pp++) {
                const float *vr = vt + (size_t)pp * hd + i;
                float32x4_t v0 = vld1q_f32(vr), v1 = vld1q_f32(vr + 4), v2 = vld1q_f32(vr + 8), v3 = vld1q_f32(vr + 12);
                for (int x = 0; x < 4; x++) {
                    float wx = w[x][pp];
                    r[x][0] = vfmaq_n_f32(r[x][0], v0, wx);
                    r[x][1] = vfmaq_n_f32(r[x][1], v1, wx);
                    r[x][2] = vfmaq_n_f32(r[x][2], v2, wx);
                    r[x][3] = vfmaq_n_f32(r[x][3], v3, wx);
                }
            }
            for (int x = 0; x < kn; x++)
                for (int b = 0; b < 4; b++) vst1q_f32(a + (size_t)(k0 + x) * hd + i + 4 * b, r[x][b]);
        }
        /* Positions only the later queries of the tile see (last chunk only). */
        for (int x = 1; x < kn; x++) {
            float *dst = a + (size_t)(k0 + x) * hd;
            for (int pp = lmin; pp < pe[x]; pp++) {
                const float *vr = vt + (size_t)pp * hd;
                float wx = w[x][pp];
                for (int i = 0; i < hd; i += 4) vst1q_f32(dst + i, vfmaq_n_f32(vld1q_f32(dst + i), vld1q_f32(vr + i), wx));
            }
        }
    }
}

static void attn_partial_f32(const float *const *q, const int *len, int nq, const void *kc, const void *vc,
                             int kvd, int hd, float scale, int p0, int p1, float *sc, float *ms, float *a,
                             float *kt) {
    attn_partial_kv(q, len, nq, kc, vc, kvd, hd, scale, p0, p1, sc, ms, a, kt, 0);
}

static void attn_partial_f16(const float *const *q, const int *len, int nq, const void *kc, const void *vc,
                             int kvd, int hd, float scale, int p0, int p1, float *sc, float *ms, float *a,
                             float *kt) {
    attn_partial_kv(q, len, nq, kc, vc, kvd, hd, scale, p0, p1, sc, ms, a, kt, 1);
}

/* attn_partial_kv for the context's cache type; kc/vc point at the item's first K/V element. */
static void attn_partial(const nc_ctx_t *c, const float *const *q, const int *len, int nq, const void *kc,
                         const void *vc, int kvd, int hd, float scale, int p0, int p1, float *sc, float *ms,
                         float *a, float *kt) {
    (c->kv16 ? attn_partial_f16 : attn_partial_f32)(q, len, nq, kc, vc, kvd, hd, scale, p0, p1, sc, ms, a, kt);
}

/* Folds one chunk's partial (pm, ps, pa) into the running (M, S, A); `first` initializes it. */
static void attn_merge(float *M, float *S, float *A, float pm, float ps, const float *pa, int hd, int first) {
    if (first) {
        *M = pm;
        *S = ps;
        memcpy(A, pa, sizeof(float) * (size_t)hd);
        return;
    }
    float nm = pm > *M ? pm : *M;
    float fo = exp1(*M - nm), fn = exp1(pm - nm);
    *S = *S * fo + ps * fn;
    for (int i = 0; i < hd; i += 4)
        vst1q_f32(A + i, vfmaq_n_f32(vmulq_n_f32(vld1q_f32(A + i), fo), vld1q_f32(pa + i), fn));
    *M = nm;
}

typedef struct {
    nc_ctx_t *c;
    int layer, n, pos0;
    int heads_per_item; /* 1, or the whole GQA group when there are enough token blocks */
    atomic_int next;
} attn_job_t;

/* Query list of one item: tokens [t0, t0+nt) x heads [h0, h0+hpi), ordered by token. */
static int attn_queries(const attn_job_t *j, int t0, int nt, int h0, int hpi, const float **q, int *len) {
    const nc_model_t *m = j->c->m;
    int nq = nt * hpi;
    for (int k = 0; k < nq; k++) {
        int t = t0 + k / hpi, h = h0 + k % hpi;
        len[k] = j->pos0 + t + 1;
        q[k] = j->c->q + (size_t)t * m->q_dim + h * m->head_dim;
    }
    return nq;
}

/*
 * Prompt processing: one item = a block of up to ATTN_TB tokens x
 * heads_per_item heads sharing a KV head; chunks are processed in order and
 * merged into a running state, then normalized.
 */
static void attn_worker(void *arg, int ith, int nth) {
    (void)nth;
    attn_job_t *j = arg;
    nc_ctx_t *c = j->c;
    const nc_model_t *m = c->m;
    int hd = m->head_dim, kvd = m->n_head_kv * hd, group = m->n_head / m->n_head_kv;
    int hpi = j->heads_per_item, chunks = m->n_head / hpi;
    float scale = 1.0f / sqrtf((float)hd);
    float *sc = c->scores + (size_t)ith * c->attn_q * ATTN_CH;
    float *kt = c->kv_tile + (size_t)ith * 2 * ATTN_CH * hd;
    float *st = c->attn_acc + (size_t)ith * 2 * c->attn_q * hd, *pa = st + (size_t)c->attn_q * hd;
    float *sm = c->attn_ms + (size_t)ith * 4 * c->attn_q, *pms = sm + 2 * c->attn_q;
    int total = (j->n + ATTN_TB - 1) / ATTN_TB * chunks;
    for (;;) {
        int item = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed);
        if (item >= total) return;
        int t0 = item / chunks * ATTN_TB, h0 = item % chunks * hpi;
        int nt = j->n - t0 < ATTN_TB ? j->n - t0 : ATTN_TB;
        const float *q[ATTN_TB * 64];
        int len[ATTN_TB * 64];
        int nq = attn_queries(j, t0, nt, h0, hpi, q, len);
        size_t off = (size_t)j->layer * c->n_ctx * kvd + (size_t)(h0 / group) * hd;
        const void *kc = kv_at(c->k_cache, off, c->kv16), *vc = kv_at(c->v_cache, off, c->kv16);
        for (int p0 = 0; p0 < len[nq - 1]; p0 += ATTN_CH) {
            attn_partial(c, q, len, nq, kc, vc, kvd, hd, scale, p0, p0 + ATTN_CH, sc, pms, pa, kt);
            for (int k = 0; k < nq; k++)
                if (len[k] > p0)
                    attn_merge(&sm[2 * k], &sm[2 * k + 1], st + (size_t)k * hd, pms[2 * k], pms[2 * k + 1],
                               pa + (size_t)k * hd, hd, p0 == 0);
        }
        for (int k = 0; k < nq; k++) {
            int t = t0 + k / hpi, h = h0 + k % hpi;
            float *out = c->att + (size_t)t * m->q_dim + h * hd;
            float inv = 1.0f / sm[2 * k + 1];
            for (int i = 0; i < hd; i += 4) vst1q_f32(out + i, vmulq_n_f32(vld1q_f32(st + (size_t)k * hd + i), inv));
        }
    }
}

/*
 * Few tokens (decode): one item = (KV head, chunk) for all its query heads,
 * so each K/V chunk is read once and long contexts spread over all threads.
 * When everything fits in one chunk (nch == 1), normalize directly into
 * c->att; otherwise write partials to part_ms/part_a for attn_merge_worker.
 */
static void attn_split_worker(void *arg, int ith, int nth) {
    (void)nth;
    attn_job_t *j = arg;
    nc_ctx_t *c = j->c;
    const nc_model_t *m = c->m;
    int hd = m->head_dim, kvd = m->n_head_kv * hd, group = m->n_head / m->n_head_kv;
    float scale = 1.0f / sqrtf((float)hd);
    float *sc = c->scores + (size_t)ith * c->attn_q * ATTN_CH;
    float *kt = c->kv_tile + (size_t)ith * 2 * ATTN_CH * hd;
    float *pa = c->attn_acc + (size_t)ith * 2 * c->attn_q * hd;
    float *pms = c->attn_ms + (size_t)ith * 4 * c->attn_q;
    int nch = (j->pos0 + j->n + ATTN_CH - 1) / ATTN_CH;
    int total = m->n_head_kv * nch;
    for (;;) {
        int item = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed);
        if (item >= total) return;
        int kvh = item / nch, ch = item % nch, h0 = kvh * group;
        const float *q[ATTN_SPLIT * 64];
        int len[ATTN_SPLIT * 64];
        int nq = attn_queries(j, 0, j->n, h0, group, q, len);
        size_t off = (size_t)j->layer * c->n_ctx * kvd + (size_t)kvh * hd;
        const void *kc = kv_at(c->k_cache, off, c->kv16), *vc = kv_at(c->v_cache, off, c->kv16);
        int p0 = ch * ATTN_CH;
        attn_partial(c, q, len, nq, kc, vc, kvd, hd, scale, p0, p0 + ATTN_CH, sc, pms, pa, kt);
        for (int k = 0; k < nq; k++) {
            if (len[k] <= p0) continue;
            if (nch == 1) {
                int t = k / group, h = h0 + k % group;
                float *out = c->att + (size_t)t * m->q_dim + h * hd;
                float inv = 1.0f / pms[2 * k + 1];
                for (int i = 0; i < hd; i += 4)
                    vst1q_f32(out + i, vmulq_n_f32(vld1q_f32(pa + (size_t)k * hd + i), inv));
            } else {
                int gq = (k / group) * m->n_head + h0 + k % group;
                size_t slot = (size_t)gq * c->attn_chunks + ch;
                c->part_ms[2 * slot] = pms[2 * k];
                c->part_ms[2 * slot + 1] = pms[2 * k + 1];
                memcpy(c->part_a + slot * hd, pa + (size_t)k * hd, sizeof(float) * (size_t)hd);
            }
        }
    }
}

static void attn_merge_worker(void *arg, int ith, int nth) {
    (void)ith;
    (void)nth;
    attn_job_t *j = arg;
    nc_ctx_t *c = j->c;
    const nc_model_t *m = c->m;
    int hd = m->head_dim;
    float st[MAX_HEAD_DIM];
    for (;;) {
        int gq = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed);
        if (gq >= j->n * m->n_head) return;
        int t = gq / m->n_head, h = gq % m->n_head, len = j->pos0 + t + 1;
        float M = 0, S = 0;
        for (int ch = 0; ch * ATTN_CH < len; ch++) {
            size_t slot = (size_t)gq * c->attn_chunks + ch;
            attn_merge(&M, &S, st, c->part_ms[2 * slot], c->part_ms[2 * slot + 1], c->part_a + slot * hd, hd, ch == 0);
        }
        float *out = c->att + (size_t)t * m->q_dim + h * hd;
        float inv = 1.0f / S;
        for (int i = 0; i < hd; i += 4) vst1q_f32(out + i, vmulq_n_f32(vld1q_f32(st + i), inv));
    }
}

static void add_bias(float *y, const float *b, int n, int dim) {
    if (!b) return;
    for (int t = 0; t < n; t++)
        for (int i = 0; i < dim; i++) y[(size_t)t * dim + i] += b[i];
}

static void eval_batch(nc_ctx_t *c, const int32_t *tok, int n) {
    const nc_model_t *m = c->m;
    int d = m->d_model, f = m->d_ff, hd = m->head_dim, kvd = m->n_head_kv * hd, qd = m->q_dim;
    for (int t = 0; t < n; t++) embed_row(&m->tok_embd, tok[t], c->x + (size_t)t * d);

    for (int l = 0; l < m->n_layer; l++) {
        const nc_layer_t *L = &m->layers[l];
        for (int t = 0; t < n; t++) rmsnorm(c->h + (size_t)t * d, c->x + (size_t)t * d, L->attn_norm, d, m->norm_eps);
        if (L->fused_qkv) {
            matmul(c, &L->wq, c->h, n, c->qkv, 0);
            for (int t = 0; t < n; t++) {
                const float *src = c->qkv + (size_t)t * (qd + 2 * kvd);
                memcpy(c->q + (size_t)t * qd, src, (size_t)qd * sizeof(float));
                memcpy(c->k + (size_t)t * kvd, src + qd, (size_t)kvd * sizeof(float));
                memcpy(c->v + (size_t)t * kvd, src + qd + kvd, (size_t)kvd * sizeof(float));
            }
        } else if (!c->precise && same_packed(&L->wq, &L->wk) && same_packed(&L->wq, &L->wv)) {
            quantize_input(c, c->h, n, d,
                           L->wq.type == GGUF_TYPE_Q4_1 || L->wq.type == GGUF_TYPE_Q4_K || L->wq.type == GGUF_TYPE_Q5_K);
            const nc_weight_t *w3[3] = {&L->wq, &L->wk, &L->wv};
            float *const y3[3] = {c->q, c->k, c->v};
            packed_multi(c, 3, w3, y3, n);
        } else {
            matmul(c, &L->wq, c->h, n, c->q, 0);
            matmul(c, &L->wk, c->h, n, c->k, 1);
            matmul(c, &L->wv, c->h, n, c->v, 1);
        }
        add_bias(c->q, L->bq, n, qd);
        add_bias(c->k, L->bk, n, kvd);
        add_bias(c->v, L->bv, n, kvd);
        if (L->q_norm) /* Qwen3: normalize each head's query and key before rotating them */
            for (int i = 0; i < n * m->n_head; i++) rmsnorm(c->q + (size_t)i * hd, c->q + (size_t)i * hd, L->q_norm, hd, m->norm_eps);
        if (L->k_norm)
            for (int i = 0; i < n * m->n_head_kv; i++) rmsnorm(c->k + (size_t)i * hd, c->k + (size_t)i * hd, L->k_norm, hd, m->norm_eps);
        for (int t = 0; t < n; t++) {
            rope(c, c->q + (size_t)t * qd, m->n_head, c->pos + t);
            rope(c, c->k + (size_t)t * kvd, m->n_head_kv, c->pos + t);
        }
        size_t base = ((size_t)l * c->n_ctx + c->pos) * kvd;
        /* Attention reads this batch's K/V back from the cache (never c->k / c->v), so batched and
         * token-by-token evaluation see the same rounded values. kvd is a multiple of 16. */
        kv_store(c->k_cache, base, c->k, (size_t)n * kvd, c->kv16);
        kv_store(c->v_cache, base, c->v, (size_t)n * kvd, c->kv16);

        if (n <= ATTN_SPLIT) {
            attn_job_t job = {c, l, n, c->pos, m->n_head / m->n_head_kv, 0};
            atomic_init(&job.next, 0);
            q4_pool_run(c->pool, attn_split_worker, &job);
            if (c->pos + n > ATTN_CH) {
                atomic_store(&job.next, 0);
                q4_pool_run(c->pool, attn_merge_worker, &job);
            }
        } else {
            /* Group heads per item only when token blocks alone give every thread work. */
            int nblk = (n + ATTN_TB - 1) / ATTN_TB;
            int hpi = nblk * m->n_head_kv >= 2 * q4_pool_size(c->pool) ? m->n_head / m->n_head_kv : 1;
            attn_job_t job = {c, l, n, c->pos, hpi, 0};
            atomic_init(&job.next, 0);
            q4_pool_run(c->pool, attn_worker, &job);
        }

        matmul(c, &L->wo, c->att, n, c->h, 0);
        if (L->attn_post_norm)
            for (int t = 0; t < n; t++) rmsnorm(c->h + (size_t)t * d, c->h + (size_t)t * d, L->attn_post_norm, d, m->norm_eps);
        for (size_t i = 0; i < (size_t)n * d; i++) c->x[i] += c->h[i];

        for (int t = 0; t < n; t++) rmsnorm(c->h + (size_t)t * d, c->x + (size_t)t * d, L->ffn_norm, d, m->norm_eps);
        if (L->fused_gate_up) {
            /* Token t's [gate | up] sits at gate + 2*f*t; the product is packed to gate + f*t (never ahead of a read). */
            matmul(c, &L->w_up, c->h, n, c->gate, 0);
            for (int t = 0; t < n; t++) {
                const float *gt = c->gate + (size_t)t * 2 * f, *ut = gt + f;
                float *o = c->gate + (size_t)t * f;
                for (int i = 0; i < f; i += 4) {
                    float32x4_t g = vld1q_f32(gt + i), u = vld1q_f32(ut + i);
                    float32x4_t sg = vdivq_f32(g, vaddq_f32(vdupq_n_f32(1.0f), exp_f32(vnegq_f32(g))));
                    vst1q_f32(o + i, vmulq_f32(sg, u));
                }
            }
        } else {
            if (!c->precise && same_packed(&L->w_gate, &L->w_up)) {
                quantize_input(c, c->h, n, d,
                               L->w_gate.type == GGUF_TYPE_Q4_1 || L->w_gate.type == GGUF_TYPE_Q4_K ||
                                   L->w_gate.type == GGUF_TYPE_Q5_K);
                const nc_weight_t *w2[2] = {&L->w_gate, &L->w_up};
                float *const y2[2] = {c->gate, c->up};
                packed_multi(c, 2, w2, y2, n);
            } else {
                matmul(c, &L->w_gate, c->h, n, c->gate, 0);
                matmul(c, &L->w_up, c->h, n, c->up, 1);
            }
            for (size_t i = 0; i < (size_t)n * f; i += 4) {
                float32x4_t g = vld1q_f32(c->gate + i);
                float32x4_t sg = vdivq_f32(g, vaddq_f32(vdupq_n_f32(1.0f), exp_f32(vnegq_f32(g))));
                vst1q_f32(c->gate + i, vmulq_f32(sg, vld1q_f32(c->up + i)));
            }
        }
        matmul(c, &L->w_down, c->gate, n, c->h, 0);
        if (L->ffn_post_norm)
            for (int t = 0; t < n; t++) rmsnorm(c->h + (size_t)t * d, c->h + (size_t)t * d, L->ffn_post_norm, d, m->norm_eps);
        for (size_t i = 0; i < (size_t)n * d; i++) c->x[i] += c->h[i];
    }
    c->pos += n;
}

/* Final norm + output projection for `rows` tokens of the last batch, written to out. */
static void project(nc_ctx_t *c, int first, int rows, float *out) {
    const nc_model_t *m = c->m;
    int d = m->d_model;
    for (int t = 0; t < rows; t++)
        rmsnorm(c->h + (size_t)t * d, c->x + (size_t)(first + t) * d, m->output_norm, d, m->norm_eps);
    matmul(c, &m->output, c->h, rows, out, 0);
}

int nc_eval(nc_ctx_t *c, const int32_t *tokens, int n, int all_logits) {
    const nc_model_t *m = c->m;
    if (n < 1 || c->pos + n > c->n_ctx) return -1;
    for (int i = 0; i < n; i++)
        if (tokens[i] < 0 || tokens[i] >= m->n_vocab) return -1;
    if (all_logits && n > c->logits_rows) {
        float *p = realloc(c->logits, sizeof(float) * (size_t)n * m->n_vocab);
        if (!p) return -1;
        c->logits = p;
        c->logits_rows = n;
    }
    for (int done = 0; done < n; done += BATCH) {
        int b = n - done < BATCH ? n - done : BATCH;
        eval_batch(c, tokens + done, b);
        if (all_logits) project(c, 0, b, c->logits + (size_t)done * m->n_vocab);
        else if (done + b == n) project(c, b - 1, 1, c->logits);
    }
    return 0;
}
