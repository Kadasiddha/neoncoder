#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "gguf.h"

#define GGUF_MAGIC 0x46554747u /* "GGUF" little-endian */
#define DEFAULT_ALIGNMENT 32
#define MAX_ARRAY_DEPTH 4

typedef struct {
    const uint8_t *p, *end;
    int ok;
} cursor_t;

static uint64_t remaining(const cursor_t *c) { return (uint64_t)(c->end - c->p); }

static int take(cursor_t *c, uint64_t n, const uint8_t **out) {
    if (!c->ok || remaining(c) < n) {
        c->ok = 0;
        return 0;
    }
    if (out) *out = c->p;
    c->p += n;
    return 1;
}

static uint32_t rd_u32(cursor_t *c) {
    const uint8_t *p;
    uint32_t v = 0;
    if (take(c, 4, &p)) memcpy(&v, p, 4);
    return v;
}

static uint64_t rd_u64(cursor_t *c) {
    const uint8_t *p;
    uint64_t v = 0;
    if (take(c, 8, &p)) memcpy(&v, p, 8);
    return v;
}

static gguf_str_t rd_str(cursor_t *c) {
    gguf_str_t s = {NULL, 0};
    uint64_t n = rd_u64(c);
    const uint8_t *p;
    if (take(c, n, &p)) {
        s.ptr = (const char *)p;
        s.len = n;
    }
    return s;
}

static uint32_t scalar_size(uint32_t t) {
    switch (t) {
    case GGUF_VAL_UINT8: case GGUF_VAL_INT8: case GGUF_VAL_BOOL: return 1;
    case GGUF_VAL_UINT16: case GGUF_VAL_INT16: return 2;
    case GGUF_VAL_UINT32: case GGUF_VAL_INT32: case GGUF_VAL_FLOAT32: return 4;
    case GGUF_VAL_UINT64: case GGUF_VAL_INT64: case GGUF_VAL_FLOAT64: return 8;
    default: return 0;
    }
}

/* Printable length for names in messages: lengths come from the file and may not fit in int. */
static int plen(uint64_t n) { return n > 200 ? 200 : (int)n; }

__attribute__((format(printf, 3, 4)))
static void set_err(char *err, size_t errlen, const char *fmt, ...) {
    if (!err || !errlen) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
}

/* Skips one value of type t; used for nested arrays, whose contents we don't expose. */
static int skip_value(cursor_t *c, uint32_t t, int depth) {
    uint32_t sz = scalar_size(t);
    if (sz) return take(c, sz, NULL);
    if (t == GGUF_VAL_STRING) {
        uint64_t n = rd_u64(c);
        return take(c, n, NULL);
    }
    if (t == GGUF_VAL_ARRAY) {
        if (depth >= MAX_ARRAY_DEPTH) return c->ok = 0;
        uint32_t et = rd_u32(c);
        uint64_t n = rd_u64(c);
        uint32_t esz = scalar_size(et);
        if (esz) return n <= remaining(c) / esz && take(c, n * esz, NULL);
        if (et != GGUF_VAL_STRING && et != GGUF_VAL_ARRAY) return c->ok = 0;
        /* Each string or array element takes at least 8 bytes, which bounds the loop. */
        if (n > remaining(c) / 8) return c->ok = 0;
        for (uint64_t i = 0; i < n && c->ok; i++) skip_value(c, et, depth + 1);
        return c->ok;
    }
    return c->ok = 0;
}

static int parse_kv(cursor_t *c, gguf_kv_t *kv, char *err, size_t errlen) {
    kv->key = rd_str(c);
    kv->type = rd_u32(c);
    kv->count = 1;
    if (!c->ok) return 0;

    uint32_t sz = scalar_size(kv->type);
    if (sz) return take(c, sz, &kv->data);
    if (kv->type == GGUF_VAL_STRING) {
        kv->str = rd_str(c);
        kv->data = (const uint8_t *)kv->str.ptr;
        return c->ok;
    }
    if (kv->type != GGUF_VAL_ARRAY) {
        set_err(err, errlen, "key '%.*s': unknown value type %u", plen(kv->key.len), kv->key.ptr,
                kv->type);
        return c->ok = 0;
    }

    kv->arr_type = rd_u32(c);
    kv->count = rd_u64(c);
    if (!c->ok) return 0;
    uint32_t esz = scalar_size(kv->arr_type);
    if (esz) {
        if (kv->count > remaining(c) / esz) return c->ok = 0;
        return take(c, kv->count * esz, &kv->data);
    }
    if (kv->arr_type == GGUF_VAL_STRING) {
        if (kv->count > remaining(c) / 8) return c->ok = 0;
        kv->strs = malloc(sizeof(gguf_str_t) * (kv->count ? kv->count : 1));
        if (!kv->strs) {
            set_err(err, errlen, "out of memory");
            return c->ok = 0;
        }
        kv->data = c->p;
        for (uint64_t i = 0; i < kv->count && c->ok; i++) kv->strs[i] = rd_str(c);
        return c->ok;
    }
    if (kv->arr_type == GGUF_VAL_ARRAY) {
        if (kv->count > remaining(c) / 12) return c->ok = 0;
        for (uint64_t i = 0; i < kv->count && c->ok; i++) skip_value(c, GGUF_VAL_ARRAY, 1);
        return c->ok;
    }
    set_err(err, errlen, "key '%.*s': unknown array element type %u", plen(kv->key.len),
            kv->key.ptr, kv->arr_type);
    return c->ok = 0;
}

typedef struct {
    uint32_t block, bytes;
    uint32_t align; /* alignment of the block's first field */
    const char *name;
} type_info_t;

static type_info_t type_info(uint32_t t) {
    switch (t) {
    case GGUF_TYPE_F32: return (type_info_t){1, 4, 4, "F32"};
    case GGUF_TYPE_F16: return (type_info_t){1, 2, 2, "F16"};
    case GGUF_TYPE_BF16: return (type_info_t){1, 2, 2, "BF16"};
    case GGUF_TYPE_Q4_0: return (type_info_t){32, 18, 2, "Q4_0"};
    case GGUF_TYPE_Q4_1: return (type_info_t){32, 20, 2, "Q4_1"};
    case GGUF_TYPE_Q5_0: return (type_info_t){32, 22, 2, "Q5_0"};
    case GGUF_TYPE_Q5_1: return (type_info_t){32, 24, 2, "Q5_1"};
    case GGUF_TYPE_Q8_0: return (type_info_t){32, 34, 2, "Q8_0"};
    case GGUF_TYPE_Q2_K: return (type_info_t){256, 84, 2, "Q2_K"};
    case GGUF_TYPE_Q3_K: return (type_info_t){256, 110, 2, "Q3_K"};
    case GGUF_TYPE_Q4_K: return (type_info_t){256, 144, 2, "Q4_K"};
    case GGUF_TYPE_Q5_K: return (type_info_t){256, 176, 2, "Q5_K"};
    case GGUF_TYPE_Q6_K: return (type_info_t){256, 210, 2, "Q6_K"};
    case GGUF_TYPE_Q8_K: return (type_info_t){256, 292, 4, "Q8_K"};
    default: return (type_info_t){0, 0, 0, "unknown"};
    }
}

const char *gguf_type_name(uint32_t t) { return type_info(t).name; }
uint32_t gguf_type_block(uint32_t t) { return type_info(t).block; }
uint32_t gguf_type_bytes(uint32_t t) { return type_info(t).bytes; }

int gguf_str_eq(gguf_str_t s, const char *c) {
    size_t n = strlen(c);
    return s.len == n && memcmp(s.ptr, c, n) == 0;
}

static int str_cmp(gguf_str_t a, gguf_str_t b) {
    uint64_t n = a.len < b.len ? a.len : b.len;
    int r = n ? memcmp(a.ptr, b.ptr, n) : 0;
    if (r) return r;
    return a.len < b.len ? -1 : a.len > b.len;
}

static int cmp_strp(const void *a, const void *b) {
    return str_cmp(**(const gguf_str_t *const *)a, **(const gguf_str_t *const *)b);
}

/* Returns the first duplicated string among n (stride-separated) entries, or NULL. */
static const gguf_str_t *find_duplicate(const void *items, uint64_t n, size_t stride) {
    if (n < 2) return NULL;
    const gguf_str_t **v = malloc(sizeof(*v) * n);
    if (!v) return NULL;
    /* items are kv/tensor structs whose first member is the string, so each entry is aligned. */
    for (uint64_t i = 0; i < n; i++)
        v[i] = (const gguf_str_t *)(const void *)((const char *)items + i * stride);
    qsort(v, n, sizeof(*v), cmp_strp);
    const gguf_str_t *dup = NULL;
    for (uint64_t i = 1; i < n && !dup; i++)
        if (str_cmp(*v[i - 1], *v[i]) == 0) dup = v[i];
    free(v);
    return dup;
}

static void free_parsed(gguf_t *g) {
    if (g->kv)
        for (uint64_t i = 0; i < g->n_kv; i++) free(g->kv[i].strs);
    free(g->kv);
    free(g->tensors);
}

static int parse(gguf_t *g, char *err, size_t errlen) {
    cursor_t c = {g->base, g->base + g->size, 1};
    if (rd_u32(&c) != GGUF_MAGIC) {
        set_err(err, errlen, "not a GGUF file (bad magic)");
        return 0;
    }
    g->version = rd_u32(&c);
    if (g->version != 2 && g->version != 3) {
        set_err(err, errlen, "unsupported GGUF version %u (need 2 or 3)", g->version);
        return 0;
    }
    g->n_tensors = rd_u64(&c);
    g->n_kv = rd_u64(&c);
    /* Smallest possible kv is 8+4+1 bytes, tensor info 8+4+8+4+8; reject counts the file can't hold. */
    if (!c.ok || g->n_kv > remaining(&c) / 13 || g->n_tensors > remaining(&c) / 32) {
        set_err(err, errlen, "header counts exceed file size");
        return 0;
    }

    g->kv = calloc(g->n_kv ? g->n_kv : 1, sizeof(gguf_kv_t));
    g->tensors = calloc(g->n_tensors ? g->n_tensors : 1, sizeof(gguf_tensor_t));
    if (!g->kv || !g->tensors) {
        set_err(err, errlen, "out of memory");
        return 0;
    }
    if (err && errlen) err[0] = 0;
    for (uint64_t i = 0; i < g->n_kv; i++) {
        if (!parse_kv(&c, &g->kv[i], err, errlen)) {
            if (!err || !errlen || !err[0]) set_err(err, errlen, "metadata entry %llu truncated or malformed", (unsigned long long)i);
            return 0;
        }
    }
    const gguf_str_t *dup = find_duplicate(g->kv, g->n_kv, sizeof(gguf_kv_t));
    if (dup) {
        set_err(err, errlen, "duplicate metadata key '%.*s'", plen(dup->len), dup->ptr);
        return 0;
    }

    g->alignment = DEFAULT_ALIGNMENT;
    const gguf_kv_t *al = gguf_find_kv(g, "general.alignment");
    if (al) {
        uint32_t a = 0;
        if (al->type != GGUF_VAL_UINT32) {
            set_err(err, errlen, "general.alignment must be uint32");
            return 0;
        }
        memcpy(&a, al->data, 4);
        if (a == 0 || (a & (a - 1))) {
            set_err(err, errlen, "general.alignment %u is not a power of two", a);
            return 0;
        }
        g->alignment = a;
    }

    for (uint64_t i = 0; i < g->n_tensors; i++) {
        gguf_tensor_t *t = &g->tensors[i];
        t->name = rd_str(&c);
        t->n_dims = rd_u32(&c);
        if (c.ok && (t->n_dims < 1 || t->n_dims > GGUF_MAX_DIMS)) {
            set_err(err, errlen, "tensor '%.*s': %u dimensions", plen(t->name.len), t->name.ptr, t->n_dims);
            return 0;
        }
        for (int d = 0; d < GGUF_MAX_DIMS; d++) t->ne[d] = (uint32_t)d < t->n_dims ? rd_u64(&c) : 1;
        t->type = rd_u32(&c);
        t->offset = rd_u64(&c);
        if (!c.ok) {
            set_err(err, errlen, "tensor info %llu truncated", (unsigned long long)i);
            return 0;
        }
    }
    dup = find_duplicate(g->tensors, g->n_tensors, sizeof(gguf_tensor_t));
    if (dup) {
        set_err(err, errlen, "duplicate tensor name '%.*s'", plen(dup->len), dup->ptr);
        return 0;
    }

    uint64_t pos = (uint64_t)(c.p - g->base);
    g->data_offset = (pos + g->alignment - 1) / g->alignment * g->alignment;
    if (g->data_offset > g->size) {
        set_err(err, errlen, "data section starts past end of file");
        return 0;
    }
    uint64_t data_size = g->size - g->data_offset;

    for (uint64_t i = 0; i < g->n_tensors; i++) {
        gguf_tensor_t *t = &g->tensors[i];
        int nl = plen(t->name.len);
        uint64_t nelem = 1;
        for (int d = 0; d < GGUF_MAX_DIMS; d++) {
            if (t->ne[d] == 0 || nelem > UINT64_MAX / t->ne[d]) {
                set_err(err, errlen, "tensor '%.*s': invalid shape", nl, t->name.ptr);
                return 0;
            }
            nelem *= t->ne[d];
        }
        if (t->offset % g->alignment) {
            set_err(err, errlen, "tensor '%.*s': offset not aligned", nl, t->name.ptr);
            return 0;
        }
        type_info_t ti = type_info(t->type);
        if (!ti.block) continue; /* unknown type: keep metadata, expose no data */
        if (t->ne[0] % ti.block) {
            set_err(err, errlen, "tensor '%.*s': row of %llu not a multiple of %s block %u", nl,
                    t->name.ptr, (unsigned long long)t->ne[0], ti.name, ti.block);
            return 0;
        }
        uint64_t nblocks = nelem / ti.block;
        if (nblocks > UINT64_MAX / ti.bytes) {
            set_err(err, errlen, "tensor '%.*s': size overflows", nl, t->name.ptr);
            return 0;
        }
        t->nbytes = nblocks * ti.bytes;
        if (t->offset > data_size || t->nbytes > data_size - t->offset) {
            set_err(err, errlen, "tensor '%.*s': data extends past end of file", nl, t->name.ptr);
            return 0;
        }
        const uint8_t *data = g->base + g->data_offset + t->offset;
        /* GGUF permits any alignment, but kernels read fp16/fp32 fields in place. */
        if ((uintptr_t)data % ti.align) {
            set_err(err, errlen, "tensor '%.*s': %s data not %u-byte aligned in memory", nl,
                    t->name.ptr, ti.name, ti.align);
            return 0;
        }
        t->data = data;
    }
    return 1;
}

gguf_t *gguf_open_memory(const void *buf, size_t len, char *err, size_t errlen) {
    gguf_t *g = calloc(1, sizeof(*g));
    if (!g) {
        set_err(err, errlen, "out of memory");
        return NULL;
    }
    g->base = buf;
    g->size = len;
    if (!parse(g, err, errlen)) {
        free_parsed(g);
        free(g);
        return NULL;
    }
    return g;
}

gguf_t *gguf_open(const char *path, char *err, size_t errlen) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        set_err(err, errlen, "%s: %s", path, strerror(errno));
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size == 0) {
        set_err(err, errlen, "%s: not a regular non-empty file", path);
        close(fd);
        return NULL;
    }
    void *m = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) {
        set_err(err, errlen, "%s: mmap failed: %s", path, strerror(errno));
        return NULL;
    }
    gguf_t *g = gguf_open_memory(m, (size_t)st.st_size, err, errlen);
    if (!g) {
        munmap(m, (size_t)st.st_size);
        return NULL;
    }
    g->mapped = 1;
    return g;
}

void gguf_close(gguf_t *g) {
    if (!g) return;
    if (g->mapped) munmap((void *)g->base, g->size);
    free_parsed(g);
    free(g);
}

const gguf_kv_t *gguf_find_kv(const gguf_t *g, const char *key) {
    for (uint64_t i = 0; i < g->n_kv; i++)
        if (gguf_str_eq(g->kv[i].key, key)) return &g->kv[i];
    return NULL;
}

const gguf_tensor_t *gguf_find_tensor(const gguf_t *g, const char *name) {
    for (uint64_t i = 0; i < g->n_tensors; i++)
        if (gguf_str_eq(g->tensors[i].name, name)) return &g->tensors[i];
    return NULL;
}

int gguf_get_u64(const gguf_t *g, const char *key, uint64_t *out) {
    const gguf_kv_t *kv = gguf_find_kv(g, key);
    if (!kv) return 0;
    switch (kv->type) {
    case GGUF_VAL_UINT8: { uint8_t v; memcpy(&v, kv->data, 1); *out = v; return 1; }
    case GGUF_VAL_UINT16: { uint16_t v; memcpy(&v, kv->data, 2); *out = v; return 1; }
    case GGUF_VAL_UINT32: { uint32_t v; memcpy(&v, kv->data, 4); *out = v; return 1; }
    case GGUF_VAL_UINT64: { memcpy(out, kv->data, 8); return 1; }
    case GGUF_VAL_INT8: { int8_t v; memcpy(&v, kv->data, 1); if (v < 0) return 0; *out = (uint64_t)v; return 1; }
    case GGUF_VAL_INT16: { int16_t v; memcpy(&v, kv->data, 2); if (v < 0) return 0; *out = (uint64_t)v; return 1; }
    case GGUF_VAL_INT32: { int32_t v; memcpy(&v, kv->data, 4); if (v < 0) return 0; *out = (uint64_t)v; return 1; }
    case GGUF_VAL_INT64: { int64_t v; memcpy(&v, kv->data, 8); if (v < 0) return 0; *out = (uint64_t)v; return 1; }
    default: return 0;
    }
}

int gguf_get_f64(const gguf_t *g, const char *key, double *out) {
    const gguf_kv_t *kv = gguf_find_kv(g, key);
    if (!kv) return 0;
    if (kv->type == GGUF_VAL_FLOAT32) {
        float v;
        memcpy(&v, kv->data, 4);
        *out = v;
        return 1;
    }
    if (kv->type == GGUF_VAL_FLOAT64) {
        memcpy(out, kv->data, 8);
        return 1;
    }
    return 0;
}

int gguf_get_str(const gguf_t *g, const char *key, gguf_str_t *out) {
    const gguf_kv_t *kv = gguf_find_kv(g, key);
    if (!kv || kv->type != GGUF_VAL_STRING) return 0;
    *out = kv->str;
    return 1;
}
