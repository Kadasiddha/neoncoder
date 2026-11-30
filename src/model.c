#include <arm_neon.h>
#include <math.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kernels/q4_matmul.h"
#include "kernels/q4q8.h"
#include "kernels/q6k.h"
#include "kernels/q8q8.h"
#include "model.h"

/* Tokens per internal batch: bounds scratch memory independent of prompt length. */
#define BATCH 64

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
    if (t->type != GGUF_TYPE_Q4_0 && t->type != GGUF_TYPE_Q8_0 && t->type != GGUF_TYPE_Q6_K) {
        set_err(err, errlen, "tensor '%s' is %s; only Q4_0, Q8_0 and Q6_K matrices are supported",
                name, gguf_type_name(t->type));
        return 0;
    }
    *w = (nc_weight_t){t->type, t->data, rows, cols};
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
    if (!gguf_get_str(g, "general.architecture", &arch_s) || !gguf_str_eq(arch_s, "qwen2")) {
        set_err(err, errlen, "unsupported architecture '%.*s' (only qwen2 for now)",
                arch_s.ptr ? (int)(arch_s.len > 64 ? 64 : arch_s.len) : 0, arch_s.ptr ? arch_s.ptr : "");
        goto fail;
    }
    const char *arch = "qwen2";
    if (!get_int(g, arch, "block_count", &m->n_layer) ||
        !get_int(g, arch, "embedding_length", &m->d_model) ||
        !get_int(g, arch, "feed_forward_length", &m->d_ff) ||
        !get_int(g, arch, "attention.head_count", &m->n_head) ||
        !get_int(g, arch, "context_length", &m->n_ctx_train) ||
        !get_float(g, arch, "attention.layer_norm_rms_epsilon", &m->norm_eps)) {
        set_err(err, errlen, "missing or invalid qwen2 hyperparameters");
        goto fail;
    }
    if (!get_int(g, arch, "attention.head_count_kv", &m->n_head_kv)) m->n_head_kv = m->n_head;
    if (!get_float(g, arch, "rope.freq_base", &m->rope_base)) m->rope_base = 10000.0f;
    if (m->d_model % m->n_head || m->n_head % m->n_head_kv) {
        set_err(err, errlen, "inconsistent head counts");
        goto fail;
    }
    m->head_dim = m->d_model / m->n_head;
    if (m->head_dim % 8 || m->d_model % 32 || m->d_ff % 32) {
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
            !want_matrix(g, NAME("attn_q.weight"), m->d_model, m->d_model, &L->wq, err, errlen) ||
            !want_matrix(g, NAME("attn_k.weight"), m->d_model, kvd, &L->wk, err, errlen) ||
            !want_matrix(g, NAME("attn_v.weight"), m->d_model, kvd, &L->wv, err, errlen) ||
            !want_matrix(g, NAME("attn_output.weight"), m->d_model, m->d_model, &L->wo, err, errlen) ||
            !want_matrix(g, NAME("ffn_gate.weight"), m->d_model, m->d_ff, &L->w_gate, err, errlen) ||
            !want_matrix(g, NAME("ffn_up.weight"), m->d_model, m->d_ff, &L->w_up, err, errlen) ||
            !want_matrix(g, NAME("ffn_down.weight"), m->d_ff, m->d_model, &L->w_down, err, errlen))
            goto fail;
        /* Qwen2 has q/k/v biases; tolerate their absence but not a wrong shape. */
        char berr[256] = "";
        L->bq = want_f32(g, NAME("attn_q.bias"), (uint64_t)m->d_model, 1, berr, sizeof(berr));
        L->bk = want_f32(g, NAME("attn_k.bias"), (uint64_t)kvd, 1, berr, sizeof(berr));
        L->bv = want_f32(g, NAME("attn_v.bias"), (uint64_t)kvd, 1, berr, sizeof(berr));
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
    float *k_cache, *v_cache; /* [layer][pos][kvd] */
    float *x, *h, *q, *k, *v, *att, *gate, *up;
    q8_block_t *xq;
    float *rope_inv_freq;
    float *scores; /* per worker: n_ctx floats */
    float *logits;
    int logits_rows;
};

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
    c->k_cache = malloc(sizeof(float) * cache);
    c->v_cache = malloc(sizeof(float) * cache);
    c->x = malloc(sizeof(float) * BATCH * d);
    c->h = malloc(sizeof(float) * BATCH * d);
    c->q = malloc(sizeof(float) * BATCH * d);
    c->k = malloc(sizeof(float) * BATCH * kvd);
    c->v = malloc(sizeof(float) * BATCH * kvd);
    c->att = malloc(sizeof(float) * BATCH * d);
    c->gate = malloc(sizeof(float) * BATCH * f);
    c->up = malloc(sizeof(float) * BATCH * f);
    c->xq = malloc(sizeof(q8_block_t) * BATCH * (size_t)((f > d ? f : d) / 32));
    c->rope_inv_freq = malloc(sizeof(float) * (size_t)(m->head_dim / 2));
    c->scores = malloc(sizeof(float) * (size_t)nth * n_ctx);
    c->logits = malloc(sizeof(float) * (size_t)m->n_vocab);
    c->logits_rows = 1;
    if (!c->pool || !c->k_cache || !c->v_cache || !c->x || !c->h || !c->q || !c->k || !c->v ||
        !c->att || !c->gate || !c->up || !c->xq || !c->rope_inv_freq || !c->scores || !c->logits) {
        set_err(err, errlen, "out of memory (KV cache needs %.1f MB for n_ctx %d)",
                2.0 * sizeof(float) * (double)cache / 1e6, n_ctx);
        nc_ctx_free(c);
        return NULL;
    }
    for (int i = 0; i < m->head_dim / 2; i++)
        c->rope_inv_freq[i] = (float)pow((double)m->rope_base, -2.0 * i / m->head_dim);
    return c;
}

void nc_ctx_free(nc_ctx_t *c) {
    if (!c) return;
    q4_pool_destroy(c->pool);
    free(c->k_cache); free(c->v_cache); free(c->x); free(c->h); free(c->q); free(c->k);
    free(c->v); free(c->att); free(c->gate); free(c->up); free(c->xq); free(c->rope_inv_freq);
    free(c->scores); free(c->logits);
    free(c);
}

const float *nc_logits(const nc_ctx_t *c) { return c->logits; }
int nc_pos(const nc_ctx_t *c) { return c->pos; }
void nc_reset(nc_ctx_t *c) { c->pos = 0; }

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

static void rmsnorm(float *out, const float *x, const float *w, int n, float eps) {
    float ss = dot_f32(x, x, n);
    float scale = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * scale * w[i];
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
    } else if (w->type == GGUF_TYPE_Q6_K) {
        q6k_dequant_row((const q6k_block_t *)w->data + (size_t)row * (w->cols / Q6K_WEIGHTS), w->cols, out);
    } else {
        const q8_0_block_t *b = (const q8_0_block_t *)w->data + (size_t)row * nb;
        for (int k = 0; k < nb; k++)
            for (int i = 0; i < 32; i++) out[k * 32 + i] = (float)b[k].qs[i] * (float)b[k].scale;
    }
}

/*
 * y = W x for n tokens. In int8 mode x is quantized into c->xq first, unless
 * `quantized` says it already holds x (Q/K/V share one quantized input).
 */
static void matmul(nc_ctx_t *c, const nc_weight_t *w, const float *x, int n, float *y, int quantized) {
    if (c->precise) {
        if (w->type == GGUF_TYPE_Q4_0) q4_matmul_neon(w->data, w->rows, w->cols, x, n, y, c->pool);
        else if (w->type == GGUF_TYPE_Q6_K) q6kf_matmul_neon(w->data, w->rows, w->cols, x, n, y, c->pool);
        else q8f_matmul_neon(w->data, w->rows, w->cols, x, n, y, c->pool);
        return;
    }
    if (!quantized) q8_quantize_neon(x, n, w->cols, c->xq);
    if (w->type == GGUF_TYPE_Q4_0) q4q8_matmul_neon(w->data, w->rows, w->cols, c->xq, n, y, c->pool);
    else if (w->type == GGUF_TYPE_Q6_K) q6k8_matmul_neon(w->data, w->rows, w->cols, c->xq, n, y, c->pool);
    else q8q8_matmul_neon(w->data, w->rows, w->cols, c->xq, n, y, c->pool);
}

/* NEOX-style rotary embedding (Qwen2): pairs (i, i + head_dim/2) rotate by pos * inv_freq[i]. */
static void rope(const nc_ctx_t *c, float *v, int n_heads, int pos) {
    int hd = c->m->head_dim, half = hd / 2;
    for (int i = 0; i < half; i++) {
        float theta = (float)pos * c->rope_inv_freq[i];
        float cs = cosf(theta), sn = sinf(theta);
        for (int h = 0; h < n_heads; h++) {
            float *p = v + h * hd;
            float a = p[i], b = p[i + half];
            p[i] = a * cs - b * sn;
            p[i + half] = a * sn + b * cs;
        }
    }
}

typedef struct {
    nc_ctx_t *c;
    int layer, n, pos0;
    atomic_int next;
} attn_job_t;

/* One (token, head) per claim: causal softmax attention over the cache, GQA head sharing. */
static void attn_worker(void *arg, int ith, int nth) {
    (void)nth;
    attn_job_t *j = arg;
    nc_ctx_t *c = j->c;
    const nc_model_t *m = c->m;
    int hd = m->head_dim, kvd = m->n_head_kv * hd, group = m->n_head / m->n_head_kv;
    float scale = 1.0f / sqrtf((float)hd);
    const float *kc = c->k_cache + (size_t)j->layer * c->n_ctx * kvd;
    const float *vc = c->v_cache + (size_t)j->layer * c->n_ctx * kvd;
    float *scores = c->scores + (size_t)ith * c->n_ctx;
    int total = j->n * m->n_head;
    for (;;) {
        int item = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed);
        if (item >= total) return;
        int t = item / m->n_head, h = item % m->n_head, kvh = h / group;
        int len = j->pos0 + t + 1;
        const float *q = c->q + (size_t)t * m->d_model + h * hd;
        float mx = -INFINITY;
        for (int p = 0; p < len; p++) {
            float s = dot_f32(q, kc + (size_t)p * kvd + kvh * hd, hd) * scale;
            scores[p] = s;
            if (s > mx) mx = s;
        }
        float sum = 0.0f;
        for (int p = 0; p < len; p++) {
            scores[p] = expf(scores[p] - mx);
            sum += scores[p];
        }
        float inv = 1.0f / sum;
        float *out = c->att + (size_t)t * m->d_model + h * hd;
        for (int i = 0; i < hd; i += 4) {
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (int p = 0; p < len; p++)
                acc = vfmaq_n_f32(acc, vld1q_f32(vc + (size_t)p * kvd + kvh * hd + i), scores[p]);
            vst1q_f32(out + i, vmulq_n_f32(acc, inv));
        }
    }
}

static void add_bias(float *y, const float *b, int n, int dim) {
    if (!b) return;
    for (int t = 0; t < n; t++)
        for (int i = 0; i < dim; i++) y[(size_t)t * dim + i] += b[i];
}

static void eval_batch(nc_ctx_t *c, const int32_t *tok, int n) {
    const nc_model_t *m = c->m;
    int d = m->d_model, f = m->d_ff, hd = m->head_dim, kvd = m->n_head_kv * hd;
    for (int t = 0; t < n; t++) embed_row(&m->tok_embd, tok[t], c->x + (size_t)t * d);

    for (int l = 0; l < m->n_layer; l++) {
        const nc_layer_t *L = &m->layers[l];
        for (int t = 0; t < n; t++) rmsnorm(c->h + (size_t)t * d, c->x + (size_t)t * d, L->attn_norm, d, m->norm_eps);
        matmul(c, &L->wq, c->h, n, c->q, 0);
        matmul(c, &L->wk, c->h, n, c->k, 1);
        matmul(c, &L->wv, c->h, n, c->v, 1);
        add_bias(c->q, L->bq, n, d);
        add_bias(c->k, L->bk, n, kvd);
        add_bias(c->v, L->bv, n, kvd);
        for (int t = 0; t < n; t++) {
            rope(c, c->q + (size_t)t * d, m->n_head, c->pos + t);
            rope(c, c->k + (size_t)t * kvd, m->n_head_kv, c->pos + t);
        }
        size_t base = ((size_t)l * c->n_ctx + c->pos) * kvd;
        memcpy(c->k_cache + base, c->k, sizeof(float) * (size_t)n * kvd);
        memcpy(c->v_cache + base, c->v, sizeof(float) * (size_t)n * kvd);

        attn_job_t job = {c, l, n, c->pos, 0};
        atomic_init(&job.next, 0);
        q4_pool_run(c->pool, attn_worker, &job);

        matmul(c, &L->wo, c->att, n, c->h, 0);
        for (size_t i = 0; i < (size_t)n * d; i++) c->x[i] += c->h[i];

        for (int t = 0; t < n; t++) rmsnorm(c->h + (size_t)t * d, c->x + (size_t)t * d, L->ffn_norm, d, m->norm_eps);
        matmul(c, &L->w_gate, c->h, n, c->gate, 0);
        matmul(c, &L->w_up, c->h, n, c->up, 1);
        for (size_t i = 0; i < (size_t)n * f; i++) {
            float g = c->gate[i];
            c->gate[i] = g / (1.0f + expf(-g)) * c->up[i];
        }
        matmul(c, &L->w_down, c->gate, n, c->h, 0);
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
