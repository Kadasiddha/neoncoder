#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "../src/kernels/q4_dot.h"
#include "../src/kernels/q41.h"
#include "../src/kernels/q8q8.h"
#include "../src/model.h"
#include "../src/spec.h"

static int failures = 0;
static int checks = 0;

#define EXPECT(cond, ...)                 \
    do {                                  \
        checks++;                         \
        if (!(cond)) {                    \
            failures++;                   \
            printf("FAIL: " __VA_ARGS__); \
            printf("\n");                 \
        }                                 \
    } while (0)

/* Tiny qwen2 model: 2 layers, d_model 64, 4 query heads sharing 2 KV heads (head_dim 16). */
enum { L = 2, D = 64, F = 128, H = 4, HKV = 2, HD = D / H, KVD = HKV * HD, V = 96, CTX = 512 };
/*
 * Qwen3 variant: head_dim set explicitly (HD3), so the query width H * HD3
 * differs from d_model; per-head q/k norms and no biases. The g_* values are
 * the shapes of the model currently being built and checked.
 */
enum { HD3 = 32, HDK = 64, QMAX = H * HDK, KVMAX = HKV * HDK };
/*
 * K-quant variant (g_kquant): Qwen3 with head_dim HDK, so attn_output has 256
 * columns and is stored as Q4_K / Q6_K (g_kquant == 1) or Q5_K (g_kquant == 2),
 * which int8 contexts repack into 4-row groups.
 */
static int g_qwen3 = 0, g_phi3 = 0, g_hd = HD, g_qd = D, g_kvd = KVD, g_kquant = 0, g_embd_type = 2;
static void set_qwen3(int hd) {
    g_qwen3 = hd != 0;
    g_hd = hd ? hd : HD;
    g_qd = H * g_hd;
    g_kvd = HKV * g_hd;
}

typedef struct {
    uint8_t *p;
    size_t len, cap;
} buf_t;

static void put(buf_t *b, const void *d, size_t n) {
    if (b->len + n > b->cap) {
        b->cap = (b->len + n) * 2 + 64;
        b->p = realloc(b->p, b->cap);
    }
    memcpy(b->p + b->len, d, n);
    b->len += n;
}
static void u32(buf_t *b, uint32_t v) { put(b, &v, 4); }
static void u64(buf_t *b, uint64_t v) { put(b, &v, 8); }
static void str(buf_t *b, const char *s) { u64(b, strlen(s)); put(b, s, strlen(s)); }
static void kv_u32(buf_t *b, const char *k, uint32_t v) { str(b, k); u32(b, 4); u32(b, v); }
static void kv_f32(buf_t *b, const char *k, float v) { str(b, k); u32(b, 6); put(b, &v, 4); }

typedef struct {
    char name[64];
    uint32_t type; /* 0 = F32, 2 = Q4_0, 8 = Q8_0, 12 = Q4_K, 13 = Q5_K, 14 = Q6_K, 1 = F16 (unsupported for matrices) */
    uint64_t ne0, ne1;
    void *data;
    size_t nbytes;
} tensor_t;

static tensor_t tensors[64];
static int n_tensors;

static float frand(void) { return (float)rand() / (float)RAND_MAX * 2.0f - 1.0f; }

static void add_f32(const char *name, uint64_t n, float base, float noise) {
    tensor_t *t = &tensors[n_tensors++];
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->type = 0;
    t->ne0 = n;
    t->ne1 = 0;
    t->nbytes = n * 4;
    float *d = malloc(t->nbytes);
    for (uint64_t i = 0; i < n; i++) d[i] = base + noise * frand();
    t->data = d;
}

static void add_matrix(const char *name, uint32_t type, uint64_t cols, uint64_t rows) {
    tensor_t *t = &tensors[n_tensors++];
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->type = type;
    t->ne0 = cols;
    t->ne1 = rows;
    size_t nb = cols / 32 * rows;
    if (type == 2) {
        q4_block_t *b = malloc(nb * sizeof(*b));
        for (size_t i = 0; i < nb; i++) {
            for (int k = 0; k < 16; k++) b[i].qs[k] = (uint8_t)rand();
            b[i].scale = (__fp16)(0.02f + 0.05f * (float)rand() / (float)RAND_MAX);
        }
        t->data = b;
        t->nbytes = nb * sizeof(*b);
    } else if (type == 3) {
        q41_block_t *b = malloc(nb * sizeof(*b));
        for (size_t i = 0; i < nb; i++) {
            for (int k = 0; k < 16; k++) b[i].qs[k] = (uint8_t)rand();
            b[i].scale = (__fp16)(0.02f + 0.05f * (float)rand() / (float)RAND_MAX);
            b[i].min = (__fp16)(-0.4f + 0.8f * (float)rand() / (float)RAND_MAX);
        }
        t->data = b;
        t->nbytes = nb * sizeof(*b);
    } else if (type == 8) {
        q8_0_block_t *b = malloc(nb * sizeof(*b));
        for (size_t i = 0; i < nb; i++) {
            for (int k = 0; k < 32; k++) b[i].qs[k] = (int8_t)(rand() % 255 - 127);
            b[i].scale = (__fp16)(0.002f + 0.004f * (float)rand() / (float)RAND_MAX);
        }
        t->data = b;
        t->nbytes = nb * sizeof(*b);
    } else if (type == 12 || type == 13 || type == 14) {
        /* Random bytes with finite scales; weights up to ~0.5 like the Q4_0 matrices. */
        size_t blk = type == 12 ? 144 : type == 13 ? 176 : 210, nsb = cols / 256 * rows;
        uint8_t *b = malloc(nsb * blk);
        for (size_t i = 0; i < nsb * blk; i++) b[i] = (uint8_t)rand();
        for (size_t i = 0; i < nsb; i++) {
            if (type == 12 || type == 13) {
                __fp16 d = (__fp16)(0.0002f + 0.0003f * (float)rand() / (float)RAND_MAX);
                __fp16 dmin = (__fp16)(0.004f * (float)rand() / (float)RAND_MAX);
                memcpy(b + i * blk, &d, 2);
                memcpy(b + i * blk + 2, &dmin, 2);
            } else {
                __fp16 d = (__fp16)(0.00005f + 0.00005f * (float)rand() / (float)RAND_MAX);
                memcpy(b + i * blk + 208, &d, 2);
            }
        }
        t->data = b;
        t->nbytes = nsb * blk;
    } else {
        t->nbytes = cols * rows * 2;
        t->data = calloc(1, t->nbytes);
    }
}

static void build_tensors_seed(unsigned seed) {
    srand(seed);
    n_tensors = 0;
    add_matrix("token_embd.weight", (uint32_t)g_embd_type, D, V);
    add_matrix("output.weight", 8, D, V);
    add_f32("output_norm.weight", D, 1.0f, 0.1f);
    if (g_phi3) add_f32("rope_factors.weight", (uint64_t)(g_hd / 4), 2.0f, 0.5f);
    for (int l = 0; l < L; l++) {
        char n[64];
#define T(s) (snprintf(n, sizeof(n), "blk.%d.%s", l, s), n)
        add_f32(T("attn_norm.weight"), D, 1.0f, 0.1f);
        add_f32(T("ffn_norm.weight"), D, 1.0f, 0.1f);
        if (g_phi3) {
            add_matrix(T("attn_qkv.weight"), 2, D, (uint64_t)(g_qd + 2 * g_kvd));
        } else {
            add_matrix(T("attn_q.weight"), 2, D, (uint64_t)g_qd);
            add_matrix(T("attn_k.weight"), 2, D, (uint64_t)g_kvd);
            add_matrix(T("attn_v.weight"), 2, D, (uint64_t)g_kvd);
        }
        uint32_t wo_type = g_kquant == 1 ? (l == 0 ? 12 : 14) : g_kquant == 2 ? 13 : g_kquant == 3 ? 3 : g_kquant == 4 ? 10 : g_kquant == 5 ? 11 : 2;
        add_matrix(T("attn_output.weight"), wo_type, (uint64_t)g_qd, D);
        if (g_phi3) {
            add_matrix(T("ffn_up.weight"), 2, D, 2 * F);
        } else {
            add_matrix(T("ffn_gate.weight"), 2, D, F);
            add_matrix(T("ffn_up.weight"), 2, D, F);
        }
        add_matrix(T("ffn_down.weight"), 8, F, D);
        if (g_qwen3) {
            add_f32(T("attn_q_norm.weight"), (uint64_t)g_hd, 1.0f, 0.2f);
            add_f32(T("attn_k_norm.weight"), (uint64_t)g_hd, 1.0f, 0.2f);
        } else if (!g_phi3) {
            add_f32(T("attn_q.bias"), D, 0.0f, 0.1f);
            add_f32(T("attn_k.bias"), KVD, 0.0f, 0.1f);
            add_f32(T("attn_v.bias"), KVD, 0.0f, 0.1f);
        }
#undef T
    }
}

static void build_tensors(void) { build_tensors_seed(77); }

/* Writes a GGUF file; `skip`/`override` let callers produce broken variants. */
/* RoPE settings for the next write_model and for the reference: 0 = omit the key. */
static int w_rope_dims = 0;
static float w_rope_factor = 0.0f;
static float w_rope_attn_factor = 0.0f;
static int w_longrope = 0;

static char *write_model(const char *arch, const char *skip, const char *override_name,
                         uint32_t override_type, uint64_t override_rows, uint32_t head_count) {
    buf_t b = {0};
    int count = 0;
    for (int i = 0; i < n_tensors; i++) count += !(skip && !strcmp(tensors[i].name, skip));
    u32(&b, 0x46554747u);
    u32(&b, 3);
    u64(&b, (uint64_t)count);
    u64(&b, 9 + (w_rope_dims ? 1 : 0) + (w_rope_factor > 0 ? 2 : 0) + (w_longrope ? 1 : 0) +
                (w_rope_attn_factor != 0.0f ? 1 : 0) + (g_qwen3 ? 2 : 0));
    char key[96];
    str(&b, "general.architecture"); u32(&b, 8); str(&b, arch);
#define K(s) (snprintf(key, sizeof(key), "%s.%s", arch, s), key)
    kv_u32(&b, K("block_count"), L);
    kv_u32(&b, K("embedding_length"), D);
    kv_u32(&b, K("feed_forward_length"), F);
    kv_u32(&b, K("attention.head_count"), head_count);
    kv_u32(&b, K("attention.head_count_kv"), HKV);
    kv_u32(&b, K("context_length"), CTX);
    kv_f32(&b, K("attention.layer_norm_rms_epsilon"), 1e-6f);
    kv_f32(&b, K("rope.freq_base"), 10000.0f);
    if (g_qwen3) {
        kv_u32(&b, K("attention.key_length"), (uint32_t)g_hd);
        kv_u32(&b, K("attention.value_length"), (uint32_t)g_hd);
    }
    if (w_rope_dims) kv_u32(&b, K("rope.dimension_count"), (uint32_t)w_rope_dims);
    if (w_rope_factor > 0) {
        str(&b, K("rope.scaling.type")); u32(&b, 8); str(&b, "linear");
        kv_f32(&b, K("rope.scaling.factor"), w_rope_factor);
    } else if (w_longrope) {
        str(&b, K("rope.scaling.type")); u32(&b, 8); str(&b, "longrope");
    }
    if (w_rope_attn_factor != 0.0f) kv_f32(&b, K("rope.scaling.attn_factor"), w_rope_attn_factor);
#undef K

    uint64_t off = 0;
    size_t sizes[64];
    for (int i = 0; i < n_tensors; i++) {
        tensor_t *t = &tensors[i];
        if (skip && !strcmp(t->name, skip)) continue;
        int ov = override_name && !strcmp(t->name, override_name);
        uint32_t type = ov && override_type != 999 ? override_type : t->type;
        uint64_t rows = ov && override_rows ? override_rows : t->ne1;
        str(&b, t->name);
        u32(&b, t->ne1 ? 2 : 1);
        u64(&b, t->ne0);
        if (t->ne1) u64(&b, rows);
        u32(&b, type);
        u64(&b, off);
        size_t per_row = t->ne1 ? t->nbytes / t->ne1 : t->nbytes;
        if (type != t->type) per_row = (size_t)t->ne0 * 2;
        sizes[i] = t->ne1 ? per_row * rows : t->nbytes;
        off += (sizes[i] + 31) / 32 * 32;
    }
    while (b.len % 32) put(&b, "\0", 1);
    for (int i = 0; i < n_tensors; i++) {
        tensor_t *t = &tensors[i];
        if (skip && !strcmp(t->name, skip)) continue;
        size_t n = sizes[i];
        size_t have = t->nbytes < n ? t->nbytes : n;
        put(&b, t->data, have);
        for (size_t z = have; z < n; z++) put(&b, "\0", 1);
        while (b.len % 32) put(&b, "\0", 1);
    }

    const char *tmpdir = getenv("TMPDIR");
    char *path = malloc(512);
    snprintf(path, 512, "%s/neoncoder_model_XXXXXX", tmpdir && *tmpdir ? tmpdir : "/tmp");
    int fd = mkstemp(path);
    if (fd < 0 || write(fd, b.p, b.len) != (ssize_t)b.len) {
        printf("cannot write temp model\n");
        exit(1);
    }
    close(fd);
    free(b.p);
    return path;
}

static const tensor_t *find(const char *name) {
    for (int i = 0; i < n_tensors; i++)
        if (!strcmp(tensors[i].name, name)) return &tensors[i];
    return NULL;
}

/*
 * One 256-weight Q4_K, Q5_K or Q6_K super-block in double, from the GGUF format
 * description. Q4_K: d, dmin, 12 bytes of 6-bit scales/mins, then 4 x 32
 * bytes whose low nibbles are weights 64g + l and high nibbles 64g + 32 + l.
 * Q5_K inserts qh[32] before qs: bit 2g of qh[l] is bit 4 of weight 64g + l,
 * bit 2g + 1 that of weight 64g + 32 + l.
 * Q6_K: ql[128], qh[64], int8 scales[16] (one per 16 weights), d; per
 * 128-weight half, weight l / 32+l / 64+l / 96+l take the low nibble of ql[l],
 * the low nibble of ql[32+l], the high nibble of ql[l], the high nibble of
 * ql[32+l], and qh[l] bits 0-1 / 2-3 / 4-5 / 6-7 as their top 2 bits.
 */
static void dequant_k(uint32_t type, const uint8_t *b, double *o) {
    if (type == 12 || type == 13) {
        int five = type == 13;
        __fp16 dh, mh;
        memcpy(&dh, b, 2);
        memcpy(&mh, b + 2, 2);
        const uint8_t *s = b + 4, *qh = b + 16, *qs = b + (five ? 48 : 16);
        for (int j = 0; j < 8; j++) {
            int sc = j < 4 ? s[j] & 63 : (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
            int m = j < 4 ? s[j + 4] & 63 : (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
            for (int i = 0; i < 32; i++) {
                int w = 32 * j + i, g = w / 64, byte = qs[32 * g + w % 32];
                int q = w % 64 < 32 ? byte & 15 : byte >> 4;
                if (five) q |= ((qh[i] >> (2 * g + (w % 64 >= 32))) & 1) << 4;
                o[w] = (double)dh * sc * q - (double)mh * m;
            }
        }
    } else {
        __fp16 dh;
        memcpy(&dh, b + 208, 2);
        const uint8_t *ql = b, *qh = b + 128;
        const int8_t *sc = (const int8_t *)(b + 192);
        for (int w = 0; w < 256; w++) {
            int half = w / 128, k = w % 128, l = k % 32, quarter = k / 32;
            int lowbyte = ql[64 * half + (quarter % 2) * 32 + l];
            int lo = quarter < 2 ? lowbyte & 15 : lowbyte >> 4;
            int hi = (qh[32 * half + l] >> (2 * quarter)) & 3;
            o[w] = (double)dh * sc[w / 16] * ((lo | hi << 4) - 32);
        }
    }
}

/* Dequantized matrix [rows][cols] in double, straight from the block format. */
static double *dequant(const tensor_t *t) {
    double *w = malloc(sizeof(double) * t->ne0 * t->ne1);
    if (t->type == 12 || t->type == 13 || t->type == 14) {
        size_t blk = t->type == 12 ? 144 : t->type == 13 ? 176 : 210;
        for (size_t i = 0; i < t->ne0 / 256 * t->ne1; i++) dequant_k(t->type, (const uint8_t *)t->data + i * blk, w + i * 256);
        return w;
    }
    size_t nb = t->ne0 / 32 * t->ne1;
    for (size_t i = 0; i < nb; i++) {
        double *o = w + i * 32;
        if (t->type == 2) {
            const q4_block_t *b = (const q4_block_t *)t->data + i;
            for (int k = 0; k < 16; k++) {
                o[k] = ((b->qs[k] & 0x0F) - 8) * (double)b->scale;
                o[16 + k] = ((b->qs[k] >> 4) - 8) * (double)b->scale;
            }
        } else if (t->type == 3) {
            const q41_block_t *b = (const q41_block_t *)t->data + i;
            for (int k = 0; k < 16; k++) {
                o[k] = (b->qs[k] & 0x0F) * (double)b->scale + (double)b->min;
                o[16 + k] = (b->qs[k] >> 4) * (double)b->scale + (double)b->min;
            }
        } else {
            const q8_0_block_t *b = (const q8_0_block_t *)t->data + i;
            for (int k = 0; k < 32; k++) o[k] = b->qs[k] * (double)b->scale;
        }
    }
    return w;
}

static void matvec(const tensor_t *t, const double *x, double *y) {
    double *w = dequant(t);
    for (uint64_t r = 0; r < t->ne1; r++) {
        double s = 0;
        for (uint64_t c = 0; c < t->ne0; c++) s += w[r * t->ne0 + c] * x[c];
        y[r] = s;
    }
    free(w);
}

static void rms(const double *x, const float *w, double *out, int n) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    double sc = 1.0 / sqrt(ss / n + 1e-6);
    for (int i = 0; i < n; i++) out[i] = x[i] * sc * w[i];
}

static int ref_neox = 1, ref_dims = HD;
static double ref_pos_scale = 1.0;
static double ref_attn_factor = 1.0;

/* NEOX pairs (i, i + dims/2); the original style pairs (2i, 2i+1); dims past ref_dims are not rotated. */
static void rope(double *v, int heads, int pos) {
    const tensor_t *rf = find("rope_factors.weight");
    for (int h = 0; h < heads; h++)
        for (int i = 0; i < ref_dims / 2; i++) {
            double inv_freq = pow(10000.0, -2.0 * i / ref_dims);
            if (rf) inv_freq /= ((const float *)rf->data)[i];
            double th = pos * ref_pos_scale * inv_freq;
            int ia = ref_neox ? i : 2 * i, ib = ref_neox ? i + ref_dims / 2 : 2 * i + 1;
            double a = v[h * g_hd + ia], b = v[h * g_hd + ib];
            double cs = cos(th) * ref_attn_factor, sn = sin(th) * ref_attn_factor;
            v[h * g_hd + ia] = a * cs - b * sn;
            v[h * g_hd + ib] = a * sn + b * cs;
        }
}

/* Independent double-precision forward pass over all tokens; logits [n][V]. */
static double *reference(const int32_t *ids, int n) {
    int hd = g_hd, qd = g_qd, kvd = g_kvd;
    double *x = calloc((size_t)n * D, sizeof(double)), *kc = calloc((size_t)L * n * kvd, sizeof(double));
    double *vc = calloc((size_t)L * n * kvd, sizeof(double)), *logits = malloc(sizeof(double) * n * V);
    double *emb = dequant(find("token_embd.weight"));
    for (int t = 0; t < n; t++) memcpy(x + (size_t)t * D, emb + (size_t)ids[t] * D, sizeof(double) * D);
    free(emb);
    char nm[64];
    for (int l = 0; l < L; l++) {
#define T(s) (snprintf(nm, sizeof(nm), "blk.%d.%s", l, s), find(nm))
        for (int t = 0; t < n; t++) {
            double h[D], q[QMAX], k[KVMAX], v[KVMAX], att[QMAX], o[D];
            rms(x + (size_t)t * D, T("attn_norm.weight")->data, h, D);
            if (T("attn_qkv.weight")) {
                double qkv[QMAX + 2 * KVMAX];
                matvec(T("attn_qkv.weight"), h, qkv);
                memcpy(q, qkv, sizeof(double) * qd);
                memcpy(k, qkv + qd, sizeof(double) * kvd);
                memcpy(v, qkv + qd + kvd, sizeof(double) * kvd);
            } else {
                matvec(T("attn_q.weight"), h, q);
                matvec(T("attn_k.weight"), h, k);
                matvec(T("attn_v.weight"), h, v);
            }
            if (T("attn_q.bias")) {
                const float *bq = T("attn_q.bias")->data, *bk = T("attn_k.bias")->data, *bv = T("attn_v.bias")->data;
                for (int i = 0; i < qd; i++) q[i] += bq[i];
                for (int i = 0; i < kvd; i++) k[i] += bk[i], v[i] += bv[i];
            }
            if (T("attn_q_norm.weight")) { /* Qwen3: RMSNorm over each head before RoPE */
                for (int hh = 0; hh < H; hh++) rms(q + hh * hd, T("attn_q_norm.weight")->data, q + hh * hd, hd);
                for (int hh = 0; hh < HKV; hh++) rms(k + hh * hd, T("attn_k_norm.weight")->data, k + hh * hd, hd);
            }
            rope(q, H, t);
            rope(k, HKV, t);
            memcpy(kc + ((size_t)l * n + t) * kvd, k, sizeof(double) * kvd);
            memcpy(vc + ((size_t)l * n + t) * kvd, v, sizeof(double) * kvd);
            for (int hh = 0; hh < H; hh++) {
                int kvh = hh / (H / HKV);
                double *sc = malloc(sizeof(double) * (t + 1)), mx = -1e300, sum = 0;
                for (int p = 0; p <= t; p++) {
                    double s = 0;
                    for (int i = 0; i < hd; i++) s += q[hh * hd + i] * kc[((size_t)l * n + p) * kvd + kvh * hd + i];
                    sc[p] = s / sqrt((double)hd);
                    if (sc[p] > mx) mx = sc[p];
                }
                for (int p = 0; p <= t; p++) sum += (sc[p] = exp(sc[p] - mx));
                for (int i = 0; i < hd; i++) {
                    double a = 0;
                    for (int p = 0; p <= t; p++) a += sc[p] * vc[((size_t)l * n + p) * kvd + kvh * hd + i];
                    att[hh * hd + i] = a / sum;
                }
                free(sc);
            }
            matvec(T("attn_output.weight"), att, o);
            for (int i = 0; i < D; i++) x[(size_t)t * D + i] += o[i];
            double g[F], u[F];
            rms(x + (size_t)t * D, T("ffn_norm.weight")->data, h, D);
            if (T("ffn_gate.weight")) {
                matvec(T("ffn_gate.weight"), h, g);
                matvec(T("ffn_up.weight"), h, u);
            } else {
                double gu[2 * F];
                matvec(T("ffn_up.weight"), h, gu);
                memcpy(g, gu, sizeof(double) * F);
                memcpy(u, gu + F, sizeof(double) * F);
            }
            for (int i = 0; i < F; i++) g[i] = g[i] / (1 + exp(-g[i])) * u[i];
            matvec(T("ffn_down.weight"), g, o);
            for (int i = 0; i < D; i++) x[(size_t)t * D + i] += o[i];
        }
#undef T
    }
    for (int t = 0; t < n; t++) {
        double h[D];
        rms(x + (size_t)t * D, find("output_norm.weight")->data, h, D);
        matvec(find("output.weight"), h, logits + (size_t)t * V);
    }
    free(x); free(kc); free(vc);
    return logits;
}

static double rel_rms(const float *a, const double *ref, size_t n) {
    double se = 0, ss = 0;
    for (size_t i = 0; i < n; i++) {
        se += (a[i] - ref[i]) * (a[i] - ref[i]);
        ss += ref[i] * ref[i];
    }
    return sqrt(se / ss);
}

/* All logits for ids, either in one call or in steps of `step` tokens. */
static float *run(nc_model_t *m, const int32_t *ids, int n, int threads, int precise, int step) {
    char err[256];
    nc_ctx_t *c = nc_ctx_create(m, CTX, threads, precise, err, sizeof(err));
    float *out = malloc(sizeof(float) * (size_t)n * V);
    if (step > 0) {
        for (int t = 0; t < n; t += step) {
            int b = n - t < step ? n - t : step;
            nc_eval(c, ids + t, b, 1);
            memcpy(out + (size_t)t * V, nc_logits(c), sizeof(float) * (size_t)b * V);
        }
    } else {
        nc_eval(c, ids, n, 1);
        memcpy(out, nc_logits(c), sizeof(float) * (size_t)n * V);
    }
    nc_ctx_free(c);
    return out;
}

static void expect_load_error(const char *what, char *path, const char *needle) {
    char err[256] = "";
    nc_model_t *m = nc_model_load(path, err, sizeof(err));
    EXPECT(m == NULL && strstr(err, needle), "%s: expected error containing '%s', got '%s'", what,
           needle, m ? "(loaded)" : err);
    nc_model_free(m);
    unlink(path);
    free(path);
}

/* Loads a synthetic model with the given RoPE variant and checks it against the double reference. */
static void check_model(const char *arch, int rope_dims, float factor, int full) {
    w_rope_dims = rope_dims == g_hd ? 0 : rope_dims;
    w_rope_factor = factor;
    ref_neox = !strcmp(arch, "qwen2") || !strcmp(arch, "qwen3") || !strcmp(arch, "phi3");
    ref_dims = rope_dims;
    ref_pos_scale = factor > 0 ? 1.0 / factor : 1.0;
    printf("-- %s, rope over %d of %d dims, linear scaling %g\n", arch, rope_dims, g_hd, factor > 0 ? factor : 1.0);
    char *path = write_model(arch, NULL, NULL, 999, 0, H);
    w_rope_dims = 0;
    w_rope_factor = 0;
    char err[256];
    nc_model_t *m = nc_model_load(path, err, sizeof(err));
    /* int8 contexts repack the model in place, so precise runs use their own load. */
    nc_model_t *mp = nc_model_load(path, err, sizeof(err));
    EXPECT(m != NULL && mp != NULL, "%s load: %s", arch, err);
    if (!m || !mp) return;
    EXPECT(m->n_layer == L && m->d_model == D && m->n_head == H && m->n_head_kv == HKV &&
               m->head_dim == g_hd && m->q_dim == g_qd && m->n_vocab == V && m->output.type == 8,
           "hyperparameters");

    /* 150 tokens: crosses the 64-token batch and 64-position attention chunk boundaries. */
    enum { N = 150 };
    int32_t ids[N];
    srand(5);
    for (int i = 0; i < N; i++) ids[i] = rand() % V;
    double *ref = reference(ids, N);

    float *base[2];
    for (int precise = 0; precise <= 1; precise++) {
        base[precise] = run(precise ? mp : m, ids, N, 4, precise, 0);
        if (g_kquant >= 1 && g_kquant <= 3 && !precise) {
            uint32_t t0 = g_kquant == 1 ? 12 : g_kquant == 2 ? 13 : 3, t1 = g_kquant == 1 ? 14 : g_kquant == 2 ? 13 : 3;
            EXPECT(m->layers[0].wo.type == t0 && m->layers[0].wo.packed && m->layers[1].wo.type == t1 &&
                       m->layers[1].wo.packed && !mp->layers[0].wo.packed,
                   "Q4_K / Q5_K / Q6_K attn_output must be repacked by int8 contexts only");
        }
        double e = rel_rms(base[precise], ref, (size_t)N * V);
        /* The precise limit also catches an fp16 KV cache leaking into precise contexts. */
        double limit = precise ? 1e-5 : 5e-2;
        EXPECT(e < limit, "%s vs double reference: rel RMS %.2e (limit %.0e)", precise ? "precise" : "int8", e, limit);
        printf("%-7s vs double reference: rel RMS %.2e\n", precise ? "precise" : "int8", e);
        const int threads[] = {1, 3, 4, 8};
        for (int ti = 0; ti < 4; ti++)
            for (int obo = 0; obo <= 1; obo++) {
                if ((threads[ti] == 4 && !obo) || (!full && threads[ti] != 4)) continue;
                float *o = run(precise ? mp : m, ids, N, threads[ti], precise, obo);
                EXPECT(!memcmp(o, base[precise], sizeof(float) * N * V),
                       "%s, %d threads, %s: not bitwise equal to batched 4-thread run",
                       precise ? "precise" : "int8", threads[ti], obo ? "one token at a time" : "batched");
                free(o);
            }
        if (full) {
            /* Decode split (n <= ATTN_SPLIT) with n > 1 across nch == 1, pos+n == 64, straddling 64, and nch > 1. */
            const int steps[] = {4, 5};
            for (int si = 0; si < 2; si++) {
                float *o = run(precise ? mp : m, ids, N, 4, precise, steps[si]);
                EXPECT(!memcmp(o, base[precise], sizeof(float) * N * V),
                       "%s, 4 threads, step=%d: not bitwise equal to batched 4-thread run",
                       precise ? "precise" : "int8", steps[si]);
                free(o);
            }
        }
    }

    if (!full) {
        free(base[0]);
        free(base[1]);
        free(ref);
        nc_model_free(m);
        nc_model_free(mp);
        unlink(path);
        free(path);
        return;
    }
    nc_ctx_t *c = nc_ctx_create(m, 16, 2, 0, err, sizeof(err));
    int32_t bad[2] = {V, 0}, neg = -1;
    EXPECT(nc_eval(c, bad, 1, 0) == -1 && nc_eval(c, &neg, 1, 0) == -1 && nc_pos(c) == 0,
           "out-of-range token ids must fail without advancing");
    EXPECT(nc_eval(c, ids, 0, 0) == -1, "n = 0 must fail");
    EXPECT(nc_eval(c, ids, 17, 0) == -1 && nc_pos(c) == 0, "prompt longer than n_ctx must fail");
    EXPECT(nc_eval(c, ids, 16, 0) == 0 && nc_pos(c) == 16 && nc_eval(c, ids, 1, 0) == -1,
           "context full must fail");
    float first[V];
    nc_reset(c);
    nc_eval(c, ids, 10, 0);
    memcpy(first, nc_logits(c), sizeof(first));
    nc_reset(c);
    EXPECT(nc_pos(c) == 0 && nc_eval(c, ids, 10, 0) == 0 && !memcmp(first, nc_logits(c), sizeof(first)),
           "reset then re-evaluating gives identical logits");
    /* Truncating then re-evaluating overwrites the (fp16) cache entries after the cut. */
    nc_truncate(c, 6);
    EXPECT(nc_pos(c) == 6 && nc_eval(c, ids + 6, 4, 0) == 0 && !memcmp(first, nc_logits(c), sizeof(first)),
           "truncate then re-evaluating gives identical logits");
    nc_ctx_free(c);

    char perr[256] = "";
    nc_ctx_t *pc = nc_ctx_create(m, 16, 2, 1, perr, sizeof(perr));
    EXPECT(!pc && strstr(perr, "repacked"), "precise context on a repacked model must be refused (got '%s')", perr);
    nc_ctx_free(pc);

    free(base[0]);
    free(base[1]);
    free(ref);
    nc_model_free(m);
    nc_model_free(mp);
    unlink(path);
    free(path);
}

typedef struct {
    int32_t ids[256];
    int n;
} collect_t;

static int collect(void *user, int32_t id) {
    collect_t *c = user;
    if (c->n < 256) c->ids[c->n++] = id;
    return 0;
}

static int32_t argmax_v(const float *v) {
    int32_t b = 0;
    for (int i = 1; i < V; i++)
        if (v[i] > v[b]) b = i;
    return b;
}

/* Greedy decoding of the target, one token at a time: the result speculative decoding must reproduce. */
static int greedy_ref(nc_model_t *m, const int32_t *prompt, int np, int n_ctx, int max, int32_t *out) {
    char err[256];
    nc_ctx_t *c = nc_ctx_create(m, n_ctx, 2, 0, err, sizeof(err));
    int n = 0;
    if (c && !nc_eval(c, prompt, np, 0)) {
        while (n < max) {
            int32_t id = argmax_v(nc_logits(c));
            out[n++] = id;
            if (n == max || nc_pos(c) >= n_ctx || nc_eval(c, &id, 1, 0)) break;
        }
    }
    nc_ctx_free(c);
    return n;
}

static void check_speculative(void) {
    build_tensors_seed(77);
    char *tp = write_model("qwen2", NULL, NULL, 999, 0, H);
    for (int i = 0; i < n_tensors; i++) free(tensors[i].data);
    build_tensors_seed(1234); /* a different model with the same vocabulary: proposals are often rejected */
    char *dp = write_model("qwen2", NULL, NULL, 999, 0, H);
    for (int i = 0; i < n_tensors; i++) free(tensors[i].data);
    char err[256];
    nc_model_t *tm = nc_model_load(tp, err, sizeof(err)), *dm = nc_model_load(dp, err, sizeof(err));
    EXPECT(tm && dm, "speculative: load models: %s", err);
    if (!tm || !dm) return;
    const int32_t prompt[5] = {3, 17, 42, 5, 88};
    /* p_min > 0 makes the draft stop proposing early on some steps (0.99: on every step). */
    const struct { int n_ctx, max, k, self; float p_min; } cases[] = {
        {128, 60, 4, 0, 0}, {128, 60, 1, 0, 0}, {128, 60, 7, 0, 0}, {128, 60, 4, 1, 0}, {24, 40, 6, 0, 0},
        {12, 40, 5, 1, 0}, {128, 60, 6, 1, 0.3f}, {128, 60, 6, 1, 0.9f}, {128, 60, 4, 0, 0.3f},
        {24, 40, 6, 1, 0.3f}, {12, 40, 5, 1, 0.3f}, {128, 60, 4, 1, 0.99f}};
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        int32_t ref[256];
        int nref = greedy_ref(tm, prompt, 5, cases[ci].n_ctx, cases[ci].max, ref);
        nc_ctx_t *tc = nc_ctx_create(tm, cases[ci].n_ctx, 3, 0, err, sizeof(err));
        nc_ctx_t *dc = nc_ctx_create(cases[ci].self ? tm : dm, cases[ci].n_ctx, 2, 0, err, sizeof(err));
        collect_t got = {{0}, 0};
        nc_spec_stats_t st;
        int n = -2;
        if (tc && dc && !nc_eval(tc, prompt, 5, 0) && !nc_eval(dc, prompt, 5, 0))
            n = nc_spec_generate(tc, dc, cases[ci].k, cases[ci].p_min, cases[ci].max, NULL, 0, collect, &got, &st);
        EXPECT(n == nref && got.n == nref && !memcmp(got.ids, ref, sizeof(int32_t) * (size_t)nref),
               "speculative (n_ctx %d, k %d, %s draft): %d tokens vs %d greedy, or different tokens",
               cases[ci].n_ctx, cases[ci].k, cases[ci].self ? "same-model" : "other-model", n, nref);
        if (cases[ci].self && st.proposed)
            EXPECT(st.accepted == st.proposed, "same-model draft: %d of %d accepted", st.accepted, st.proposed);
        printf("speculative n_ctx %-3d k=%d p_min %.3f %-11s draft: %d tokens, %d rounds, %d of %d proposals accepted, identical to greedy: %s\n",
               cases[ci].n_ctx, cases[ci].k, cases[ci].p_min, cases[ci].self ? "same-model" : "other-model", n, st.rounds,
               st.accepted, st.proposed,
               n == nref && !memcmp(got.ids, ref, sizeof(int32_t) * (size_t)nref) ? "yes" : "NO");
        nc_ctx_free(tc);
        nc_ctx_free(dc);
    }
    nc_model_free(tm);
    nc_model_free(dm);
    unlink(tp);
    unlink(dp);
    free(tp);
    free(dp);
}

int main(void) {
    build_tensors();
    check_model("qwen2", HD, 0, 1);
    check_model("llama", HD, 4.0f, 0);
    check_model("qwen2", HD / 2, 0, 0);
    check_model("llama", HD / 2, 0, 0);

    expect_load_error("wrong architecture", write_model("gemma", NULL, NULL, 999, 0, H), "unsupported architecture");
    expect_load_error("missing tensor", write_model("qwen2", "blk.1.ffn_up.weight", NULL, 999, 0, H), "missing tensor 'blk.1.ffn_up.weight'");
    expect_load_error("wrong shape", write_model("qwen2", NULL, "blk.0.attn_k.weight", 999, 3 * KVD, H), "blk.0.attn_k.weight");
    expect_load_error("unsupported matrix type", write_model("qwen2", NULL, "blk.0.attn_q.weight", 1, 0, H), "only Q4_0, Q4_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K and Q6_K");
    expect_load_error("head counts", write_model("qwen2", NULL, NULL, 999, 0, 3), "head counts");

    for (int i = 0; i < n_tensors; i++) free(tensors[i].data);
    check_speculative();

    /* Qwen3: explicit head_dim (query width 128 vs d_model 64), per-head q/k norms, no biases.
     * (check_speculative already freed the previous tensors.) */
    set_qwen3(HD3);
    build_tensors_seed(77);
    check_model("qwen3", HD3, 0, 1);
    expect_load_error("q_norm stored as f16, not f32",
                      write_model("qwen3", NULL, "blk.0.attn_q_norm.weight", 1, 0, H), "attn_q_norm");
    for (int i = 0; i < n_tensors; i++) free(tensors[i].data);

    /* Qwen3 with K-quant attn_output (Q4_K / Q6_K, Q5_K, Q2_K, Q3_K): repacked/unpacked int8 path vs reference, batched vs one by one. */
    set_qwen3(HDK);
    for (int kq = 1; kq <= 5; kq++) {
        g_kquant = kq;
        build_tensors_seed(77 + (unsigned)kq);
        check_model("qwen3", HDK, 0, kq == 1);
        for (int i = 0; i < n_tensors; i++) free(tensors[i].data);
    }
    g_kquant = 0;
    set_qwen3(0);

    /* Q4_1 token embeddings: embed_row must dequantize Q4_1 instead of falling through to Q8_0. */
    g_embd_type = 3;
    build_tensors_seed(79);
    check_model("qwen2", HD, 0, 0);
    for (int i = 0; i < n_tensors; i++) free(tensors[i].data);
    g_embd_type = 2;

    /* Phi-3: fused attn_qkv.weight, fused ffn_up.weight, partial NEOX RoPE, and LongRoPE rope_factors.weight. */
    g_phi3 = 1;
    w_longrope = 1;
    w_rope_attn_factor = 1.190238f;
    ref_attn_factor = (double)w_rope_attn_factor;
    build_tensors_seed(80);
    check_model("phi3", HD / 2, 0, 1);
    ref_attn_factor = 1.0;
    w_rope_attn_factor = -0.5f;
    w_rope_dims = HD / 2;
    expect_load_error("phi3 rope attn_factor non-positive",
                      write_model("phi3", NULL, NULL, 999, 0, H),
                      "invalid rope attention factor");
    w_rope_attn_factor = 0.0f;

    w_rope_dims = HD / 2;
    expect_load_error("phi3 attn_qkv wrong row count",
                      write_model("phi3", NULL, "blk.0.attn_qkv.weight", 999, (uint64_t)(g_qd + g_kvd), H),
                      "blk.0.attn_qkv.weight");
    expect_load_error("phi3 missing attn_qkv",
                      write_model("phi3", "blk.0.attn_qkv.weight", NULL, 999, 0, H),
                      "blk.0.attn_qkv.weight");
    expect_load_error("phi3 rope_factors stored as f16",
                      write_model("phi3", NULL, "rope_factors.weight", 1, 0, H),
                      "rope_factors.weight");
    for (int i = 0; i < n_tensors; i++) {
        if (!strcmp(tensors[i].name, "rope_factors.weight")) {
            tensors[i].ne0 = HD / 2;
            tensors[i].nbytes = (size_t)tensors[i].ne0 * 4;
            tensors[i].data = realloc(tensors[i].data, tensors[i].nbytes);
            for (uint64_t j = 0; j < tensors[i].ne0; j++) ((float *)tensors[i].data)[j] = 1.0f;
            expect_load_error("phi3 rope_factors wrong length",
                              write_model("phi3", NULL, NULL, 999, 0, H),
                              "rope_factors.weight");
            tensors[i].ne0 = HD / 4;
            tensors[i].nbytes = (size_t)tensors[i].ne0 * 4;
            ((float *)tensors[i].data)[0] = 0.0f;
            expect_load_error("phi3 rope_factors non-positive",
                              write_model("phi3", NULL, NULL, 999, 0, H),
                              "invalid rope_factors.weight");
            break;
        }
    }
    w_rope_dims = 0;

    for (int i = 0; i < n_tensors; i++) free(tensors[i].data);
    g_phi3 = 0;
    w_longrope = 0;

    printf("%d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
