#ifndef NEONCODER_GGUF_H
#define NEONCODER_GGUF_H

#include <stddef.h>
#include <stdint.h>

/*
 * Read-only GGUF (v2/v3) loader. The file is memory-mapped; strings, array
 * values and tensor data point into the mapping and stay valid until
 * gguf_close. Every length, count and offset is checked against the file
 * size before use, so a malformed file fails to open instead of reading out
 * of bounds. Little-endian files only.
 */

enum {
    GGUF_VAL_UINT8 = 0, GGUF_VAL_INT8, GGUF_VAL_UINT16, GGUF_VAL_INT16,
    GGUF_VAL_UINT32, GGUF_VAL_INT32, GGUF_VAL_FLOAT32, GGUF_VAL_BOOL,
    GGUF_VAL_STRING, GGUF_VAL_ARRAY, GGUF_VAL_UINT64, GGUF_VAL_INT64,
    GGUF_VAL_FLOAT64,
};

/*
 * Tensor element types (ggml numbering). Only types with a confirmed block
 * size are sized. Q8_1 (9) is a compute-only format and the size sources
 * disagree on its block size, so it is treated as unknown.
 */
enum {
    GGUF_TYPE_F32 = 0, GGUF_TYPE_F16 = 1, GGUF_TYPE_Q4_0 = 2, GGUF_TYPE_Q4_1 = 3,
    GGUF_TYPE_Q5_0 = 6, GGUF_TYPE_Q5_1 = 7, GGUF_TYPE_Q8_0 = 8,
    GGUF_TYPE_Q2_K = 10, GGUF_TYPE_Q3_K = 11, GGUF_TYPE_Q4_K = 12, GGUF_TYPE_Q5_K = 13,
    GGUF_TYPE_Q6_K = 14, GGUF_TYPE_Q8_K = 15, GGUF_TYPE_BF16 = 30,
};

#define GGUF_MAX_DIMS 4

typedef struct {
    const char *ptr; /* not NUL-terminated */
    uint64_t len;
} gguf_str_t;

typedef struct {
    gguf_str_t key;
    uint32_t type;     /* GGUF_VAL_* */
    uint32_t arr_type; /* element type when type == GGUF_VAL_ARRAY */
    uint64_t count;    /* array length, 1 for scalars */
    /* Scalar value or first array element, raw and possibly unaligned (use memcpy). NULL for nested arrays. */
    const uint8_t *data;
    gguf_str_t str;    /* scalar strings */
    gguf_str_t *strs;  /* string arrays: count entries */
} gguf_kv_t;

typedef struct {
    gguf_str_t name;
    uint32_t n_dims;
    uint64_t ne[GGUF_MAX_DIMS]; /* ne[0] is the contiguous (row) dimension; unused dims are 1 */
    uint32_t type;              /* GGUF_TYPE_* */
    uint64_t offset;            /* relative to the data section */
    uint64_t nbytes;            /* 0 if the type is unknown */
    const void *data;           /* NULL if the type is unknown */
} gguf_tensor_t;

typedef struct {
    uint32_t version;
    uint64_t alignment;
    uint64_t n_kv;
    gguf_kv_t *kv;
    uint64_t n_tensors;
    gguf_tensor_t *tensors;
    uint64_t data_offset; /* file offset of the tensor data section */

    const uint8_t *base;
    size_t size;
    int mapped;
} gguf_t;

/* On failure returns NULL and writes a message to err (if non-NULL). */
gguf_t *gguf_open(const char *path, char *err, size_t errlen);
/* Parses an in-memory buffer, which must outlive the result. */
gguf_t *gguf_open_memory(const void *buf, size_t len, char *err, size_t errlen);
void gguf_close(gguf_t *g);

int gguf_str_eq(gguf_str_t s, const char *c);
const gguf_kv_t *gguf_find_kv(const gguf_t *g, const char *key);
const gguf_tensor_t *gguf_find_tensor(const gguf_t *g, const char *name);

/* Typed lookups: return 1 and set *out if the key exists with a compatible type. */
int gguf_get_u64(const gguf_t *g, const char *key, uint64_t *out); /* any non-negative integer */
int gguf_get_f64(const gguf_t *g, const char *key, double *out);   /* float32/float64 */
int gguf_get_str(const gguf_t *g, const char *key, gguf_str_t *out);

const char *gguf_type_name(uint32_t type);
/* Elements per block and bytes per block, or 0 if the type is unknown. */
uint32_t gguf_type_block(uint32_t type);
uint32_t gguf_type_bytes(uint32_t type);

#endif
