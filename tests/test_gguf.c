#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "../src/gguf.h"
#include "../src/kernels/q4_matmul.h"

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

/* Minimal GGUF writer for building test files in memory. */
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
static void pad_to(buf_t *b, size_t align) {
    while (b->len % align) put(b, "\0", 1);
}

typedef struct {
    const char *name;
    uint32_t n_dims;
    uint64_t ne[4];
    uint32_t type;
    size_t nbytes;
} spec_t;

/* Known-size tensor last, so truncating its data is detectable (an unknown type has no size). */
/* The 3-D tensor mirrors MoE expert stacks: [cols, rows, n_experts]. */
#define N_SPECS 4
static const spec_t specs[N_SPECS] = {
    {"norm.weight", 1, {8, 1, 1, 1}, GGUF_TYPE_F32, 8 * 4},
    {"exotic", 1, {16, 1, 1, 1}, 999, 16},
    {"blk.0.ffn_up_exps.weight", 3, {32, 2, 3, 1}, GGUF_TYPE_Q4_0, 3 * 2 * 18},
    {"blk.0.ffn_up.weight", 2, {64, 3, 1, 1}, GGUF_TYPE_Q4_0, 3 * 2 * 18},
};

/* Builds a valid v3 file with every metadata kind, the tensors above, and the given alignment. */
static buf_t build_valid(uint32_t alignment) {
    buf_t b = {0};
    u32(&b, 0x46554747u);
    u32(&b, 3);
    u64(&b, N_SPECS);
    u64(&b, 10);

    str(&b, "general.architecture"); u32(&b, GGUF_VAL_STRING); str(&b, "qwen2");
    str(&b, "general.alignment"); u32(&b, GGUF_VAL_UINT32); u32(&b, alignment);
    str(&b, "qwen2.block_count"); u32(&b, GGUF_VAL_UINT32); u32(&b, 28);
    str(&b, "neg"); u32(&b, GGUF_VAL_INT32); u32(&b, (uint32_t)-5);
    str(&b, "eps"); u32(&b, GGUF_VAL_FLOAT32); { float f = 1e-6f; put(&b, &f, 4); }
    str(&b, "theta"); u32(&b, GGUF_VAL_FLOAT64); { double d = 1e6; put(&b, &d, 8); }
    str(&b, "flag"); u32(&b, GGUF_VAL_BOOL); put(&b, "\1", 1);
    str(&b, "tokens"); u32(&b, GGUF_VAL_ARRAY); u32(&b, GGUF_VAL_STRING); u64(&b, 3);
    str(&b, "a"); str(&b, ""); str(&b, "hello world");
    str(&b, "types"); u32(&b, GGUF_VAL_ARRAY); u32(&b, GGUF_VAL_INT32); u64(&b, 4);
    for (int32_t i = 0; i < 4; i++) { int32_t v = i * 10 - 1; put(&b, &v, 4); }
    str(&b, "nested"); u32(&b, GGUF_VAL_ARRAY); u32(&b, GGUF_VAL_ARRAY); u64(&b, 2);
    u32(&b, GGUF_VAL_UINT8); u64(&b, 2); put(&b, "\1\2", 2);
    u32(&b, GGUF_VAL_STRING); u64(&b, 1); str(&b, "x");

    uint64_t off = 0;
    for (int i = 0; i < N_SPECS; i++) {
        str(&b, specs[i].name);
        u32(&b, specs[i].n_dims);
        for (uint32_t d = 0; d < specs[i].n_dims; d++) u64(&b, specs[i].ne[d]);
        u32(&b, specs[i].type);
        u64(&b, off);
        off += (specs[i].nbytes + alignment - 1) / alignment * alignment;
    }
    pad_to(&b, alignment);
    for (int i = 0; i < N_SPECS; i++) {
        for (size_t k = 0; k < specs[i].nbytes; k++) {
            uint8_t v = (uint8_t)(i * 37 + k * 11);
            put(&b, &v, 1);
        }
        if (i + 1 < N_SPECS) pad_to(&b, alignment);
    }
    return b;
}

/* Exact-size heap copy, so ASan flags any read even one byte past the end. */
static gguf_t *open_copy(const uint8_t *p, size_t n, uint8_t **owned, char *err) {
    *owned = malloc(n ? n : 1);
    memcpy(*owned, p, n);
    return gguf_open_memory(*owned, n, err, 256);
}

static void check_valid(uint32_t alignment) {
    buf_t b = build_valid(alignment);
    char err[256] = "";
    uint8_t *copy;
    gguf_t *g = open_copy(b.p, b.len, &copy, err);
    EXPECT(g != NULL, "valid file (alignment %u) rejected: %s", alignment, err);
    if (!g) { free(copy); free(b.p); return; }

    EXPECT(g->version == 3 && g->n_kv == 10 && g->n_tensors == N_SPECS && g->alignment == alignment,
           "header fields wrong");
    gguf_str_t s;
    EXPECT(gguf_get_str(g, "general.architecture", &s) && gguf_str_eq(s, "qwen2"), "architecture");
    uint64_t u;
    EXPECT(gguf_get_u64(g, "qwen2.block_count", &u) && u == 28, "block_count");
    EXPECT(!gguf_get_u64(g, "neg", &u), "negative int must not read as unsigned");
    EXPECT(!gguf_get_u64(g, "missing", &u) && !gguf_get_str(g, "qwen2.block_count", &s),
           "missing key / wrong type must fail");
    double d;
    EXPECT(gguf_get_f64(g, "eps", &d) && fabs(d - 1e-6) < 1e-12, "float32 value");
    EXPECT(gguf_get_f64(g, "theta", &d) && d == 1e6, "float64 value");

    const gguf_kv_t *kv = gguf_find_kv(g, "tokens");
    EXPECT(kv && kv->type == GGUF_VAL_ARRAY && kv->arr_type == GGUF_VAL_STRING && kv->count == 3 &&
               gguf_str_eq(kv->strs[0], "a") && kv->strs[1].len == 0 &&
               gguf_str_eq(kv->strs[2], "hello world"),
           "string array");
    kv = gguf_find_kv(g, "types");
    int32_t vals[4] = {0};
    if (kv && kv->count == 4) memcpy(vals, kv->data, sizeof(vals));
    EXPECT(kv && kv->arr_type == GGUF_VAL_INT32 && vals[0] == -1 && vals[3] == 29, "int32 array");
    kv = gguf_find_kv(g, "nested");
    EXPECT(kv && kv->arr_type == GGUF_VAL_ARRAY && kv->count == 2 && kv->data == NULL,
           "nested array parsed and skipped");

    for (int i = 0; i < N_SPECS; i++) {
        const gguf_tensor_t *t = gguf_find_tensor(g, specs[i].name);
        int known = specs[i].type != 999;
        int ok = t && t->type == specs[i].type && t->n_dims == specs[i].n_dims &&
                 t->ne[0] == specs[i].ne[0] && t->ne[1] == specs[i].ne[1] &&
                 t->ne[2] == specs[i].ne[2] && t->ne[3] == 1;
        if (ok && known) {
            ok = t->nbytes == specs[i].nbytes && t->data &&
                 ((const uint8_t *)t->data - g->base) % alignment == 0;
            for (size_t k = 0; ok && k < specs[i].nbytes; k++)
                ok = ((const uint8_t *)t->data)[k] == (uint8_t)(i * 37 + k * 11);
        }
        if (ok && !known) ok = t->data == NULL && t->nbytes == 0;
        EXPECT(ok, "tensor %s (alignment %u)", specs[i].name, alignment);
    }
    EXPECT(gguf_find_tensor(g, "nope") == NULL, "missing tensor");

    /* A Q4_0 tensor can be handed straight to the matmul kernel. */
    const gguf_tensor_t *w = gguf_find_tensor(g, "blk.0.ffn_up.weight");
    if (w && w->data) {
        const q4_block_t *blk = w->data;
        float x[64], y[3], ref[3];
        for (int i = 0; i < 64; i++) x[i] = (float)(i % 7) - 3.0f;
        q4_matmul_neon(blk, (int)w->ne[1], (int)w->ne[0], x, 1, y, NULL);
        q4_matmul_scalar(blk, (int)w->ne[1], (int)w->ne[0], x, 1, ref);
        int same = 1;
        for (int r = 0; r < 3; r++) same &= fabsf(y[r] - ref[r]) <= 1e-3f * (1 + fabsf(ref[r]));
        EXPECT(same, "matmul on mapped Q4_0 tensor");
    }
    gguf_close(g);
    free(copy);
    free(b.p);
}

static void expect_reject(const char *what, const buf_t *b, const char *expect_in_msg) {
    char err[256] = "";
    uint8_t *copy;
    gguf_t *g = open_copy(b->p, b->len, &copy, err);
    EXPECT(g == NULL, "%s: should be rejected", what);
    if (expect_in_msg)
        EXPECT(strstr(err, expect_in_msg) != NULL, "%s: message '%s' lacks '%s'", what, err,
               expect_in_msg);
    gguf_close(g);
    free(copy);
}

/* File offset of tensor k's n_dims field (right after its name) in a valid file. */
static size_t tensor_ndims_offset(const buf_t *b, int k) {
    char err[256];
    gguf_t *g = gguf_open_memory(b->p, b->len, err, sizeof(err));
    size_t off = (size_t)((const uint8_t *)g->tensors[k].name.ptr - b->p) + g->tensors[k].name.len;
    gguf_close(g);
    return off;
}

static void check_rejections(void) {
    buf_t v = build_valid(32);
    buf_t b = {0};

#define MUTATED(stmt)                         \
    do {                                      \
        b.len = 0;                            \
        put(&b, v.p, v.len);                  \
        stmt;                                 \
    } while (0)

    MUTATED(b.p[0] = 'X');
    expect_reject("bad magic", &b, "magic");
    MUTATED(b.p[4] = 1);
    expect_reject("version 1", &b, "version");
    MUTATED(b.p[4] = 4);
    expect_reject("version 4", &b, "version");
    MUTATED({ uint64_t n = UINT64_MAX / 2; memcpy(b.p + 16, &n, 8); });
    expect_reject("huge kv count", &b, "counts");
    MUTATED({ uint64_t n = 1ull << 40; memcpy(b.p + 8, &n, 8); });
    expect_reject("huge tensor count", &b, "counts");
    MUTATED({ uint64_t n = UINT64_MAX - 3; memcpy(b.p + 24, &n, 8); });
    expect_reject("huge key length", &b, NULL);

    {
        buf_t d = {0};
        u32(&d, 0x46554747u); u32(&d, 3); u64(&d, 0); u64(&d, 2);
        str(&d, "k"); u32(&d, GGUF_VAL_UINT8); put(&d, "\1", 1);
        str(&d, "k"); u32(&d, GGUF_VAL_UINT8); put(&d, "\2", 1);
        expect_reject("duplicate key", &d, "duplicate metadata");
        free(d.p);
    }

    {
        buf_t d = {0};
        u32(&d, 0x46554747u); u32(&d, 3); u64(&d, 2); u64(&d, 0);
        for (int i = 0; i < 2; i++) { str(&d, "t"); u32(&d, 1); u64(&d, 4); u32(&d, GGUF_TYPE_F32); u64(&d, (uint64_t)i * 32); }
        pad_to(&d, 32);
        for (int i = 0; i < 48; i++) put(&d, "\0", 1);
        expect_reject("duplicate tensor", &d, "duplicate tensor");
        free(d.p);
    }
    size_t first_ndims = tensor_ndims_offset(&v, 0);
    MUTATED(memset(b.p + first_ndims, 0, 4));
    expect_reject("0 dims", &b, "dimensions");
    MUTATED({ uint32_t n = 5; memcpy(b.p + first_ndims, &n, 4); });
    expect_reject("5 dims", &b, "dimensions");
    MUTATED(memset(b.p + first_ndims + 4, 0, 8));
    expect_reject("zero-size dim", &b, "shape");
    size_t first_offset = first_ndims + 4 + 8 + 4;
    MUTATED(b.p[first_offset] = 4);
    expect_reject("misaligned tensor offset", &b, "aligned");
    MUTATED({ uint64_t o = 1ull << 50; memcpy(b.p + first_offset, &o, 8); });
    expect_reject("tensor offset past EOF", &b, "past end");
    size_t q4_ne0 = tensor_ndims_offset(&v, 3) + 4;
    MUTATED({ uint64_t n = 48; memcpy(b.p + q4_ne0, &n, 8); });
    expect_reject("Q4_0 row not multiple of 32", &b, "multiple");
    MUTATED({ uint64_t n = 1ull << 62; memcpy(b.p + q4_ne0, &n, 8); memcpy(b.p + q4_ne0 + 8, &n, 8); });
    expect_reject("shape overflow", &b, NULL);
    /* Alignment 1 is legal GGUF, but here it puts fp16-scaled Q4_0 blocks at an odd address. */
    buf_t a1 = build_valid(1);
    expect_reject("alignment 1 with misaligned Q4_0 data", &a1, "aligned in memory");
    free(a1.p);

    buf_t a = build_valid(48);
    expect_reject("alignment 48", &a, "power of two");
    free(a.p);
    /* Alignment is the 2nd key: "general.architecture" kv is 8+20+4+8+5 bytes after the 24-byte header. */
    MUTATED(memset(b.p + 24 + 45 + 8 + 17 + 4, 0, 4));
    expect_reject("alignment 0", &b, "power of two");
    {
        buf_t d = {0};
        u32(&d, 0x46554747u); u32(&d, 3); u64(&d, 0); u64(&d, 1);
        str(&d, "general.alignment"); u32(&d, GGUF_VAL_UINT64); u64(&d, 32);
        expect_reject("alignment wrong type", &d, "uint32");
        free(d.p);
    }

    /* Every truncation of a valid file must fail cleanly (the last tensor ends at EOF). */
    int accepted = 0;
    for (size_t n = 0; n < v.len; n++) {
        uint8_t *copy;
        char err[256];
        gguf_t *g = open_copy(v.p, n, &copy, err);
        accepted += g != NULL;
        gguf_close(g);
        free(copy);
    }
    EXPECT(accepted == 0, "truncation: %d of %zu truncated files were accepted", accepted, v.len);
    free(b.p);
    free(v.p);
}

/* Random byte damage: must never crash or read out of bounds; accepted files must be self-consistent. */
static void check_fuzz(int rounds) {
    buf_t v = build_valid(32);
    srand(4242);
    int opened = 0;
    for (int r = 0; r < rounds; r++) {
        uint8_t *m = malloc(v.len);
        memcpy(m, v.p, v.len);
        int edits = 1 + rand() % 4;
        for (int e = 0; e < edits; e++) {
            size_t at = (size_t)rand() % v.len;
            switch (rand() % 3) {
            case 0: m[at] = (uint8_t)rand(); break;
            case 1: m[at] ^= (uint8_t)(1u << (rand() % 8)); break;
            default: m[at] = (uint8_t)(rand() % 2 ? 0xFF : 0x00); break;
            }
        }
        size_t len = rand() % 8 ? v.len : (size_t)rand() % v.len;
        char err[256];
        gguf_t *g = gguf_open_memory(m, len, err, sizeof(err));
        if (g) {
            opened++;
            volatile uint8_t sink = 0;
            for (uint64_t i = 0; i < g->n_kv; i++) {
                const gguf_kv_t *kv = &g->kv[i];
                if (kv->key.len) sink ^= (uint8_t)kv->key.ptr[kv->key.len - 1];
                if (kv->strs)
                    for (uint64_t k = 0; k < kv->count; k++)
                        if (kv->strs[k].len) sink ^= (uint8_t)kv->strs[k].ptr[kv->strs[k].len - 1];
            }
            for (uint64_t i = 0; i < g->n_tensors; i++) {
                const gguf_tensor_t *t = &g->tensors[i];
                if (t->data && t->nbytes) {
                    sink ^= ((const uint8_t *)t->data)[0];
                    sink ^= ((const uint8_t *)t->data)[t->nbytes - 1];
                }
            }
            (void)sink;
            gguf_close(g);
        }
        free(m);
    }
    printf("fuzz: %d rounds, %d damaged files still parsed (all bounds-checked)\n", rounds, opened);
    free(v.p);
}

static void check_files(void) {
    char err[256] = "";
    EXPECT(gguf_open("/nonexistent/model.gguf", err, sizeof(err)) == NULL && strstr(err, "No such"),
           "missing file: '%s'", err);
    EXPECT(gguf_open("/", err, sizeof(err)) == NULL, "directory should be rejected");

    const char *tmpdir = getenv("TMPDIR");
    char path[512];
    snprintf(path, sizeof(path), "%s/neoncoder_test_XXXXXX", tmpdir && *tmpdir ? tmpdir : "/tmp");
    int fd = mkstemp(path);
    EXPECT(fd >= 0, "mkstemp");
    if (fd < 0) return;
    EXPECT(gguf_open(path, err, sizeof(err)) == NULL, "empty file should be rejected");
    buf_t v = build_valid(32);
    EXPECT(write(fd, v.p, v.len) == (ssize_t)v.len, "write temp file");
    close(fd);
    gguf_t *g = gguf_open(path, err, sizeof(err));
    const gguf_tensor_t *t = g ? gguf_find_tensor(g, "norm.weight") : NULL;
    EXPECT(g && g->mapped && t && ((const uint8_t *)t->data)[1] == 11, "mmap open: %s", err);
    gguf_close(g);
    unlink(path);
    free(v.p);
}

int main(int argc, char **argv) {
    int rounds = argc > 1 ? atoi(argv[1]) : 20000;
    check_valid(32);
    check_valid(64);
    check_valid(4);
    check_rejections();
    check_files();
    check_fuzz(rounds);
    printf("%d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
