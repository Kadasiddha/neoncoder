#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "../src/gguf.h"

static void print_value(const gguf_kv_t *kv) {
    switch (kv->type) {
    case GGUF_VAL_STRING:
        if (kv->str.len > 80) printf("\"%.80s...\" (%" PRIu64 " bytes)", kv->str.ptr, kv->str.len);
        else printf("\"%.*s\"", (int)kv->str.len, kv->str.ptr);
        return;
    case GGUF_VAL_ARRAY:
        printf("[%" PRIu64 " x %s]", kv->count,
               kv->arr_type == GGUF_VAL_STRING ? "string"
               : kv->arr_type == GGUF_VAL_ARRAY ? "array" : "scalar");
        if (kv->arr_type == GGUF_VAL_STRING && kv->count)
            printf(" first=\"%.*s\"", (int)(kv->strs[0].len > 40 ? 40 : kv->strs[0].len),
                   kv->strs[0].ptr);
        return;
    case GGUF_VAL_FLOAT32: { float v; memcpy(&v, kv->data, 4); printf("%g", v); return; }
    case GGUF_VAL_FLOAT64: { double v; memcpy(&v, kv->data, 8); printf("%g", v); return; }
    case GGUF_VAL_BOOL: printf("%s", kv->data[0] ? "true" : "false"); return;
    case GGUF_VAL_INT8: { int8_t v; memcpy(&v, kv->data, 1); printf("%d", v); return; }
    case GGUF_VAL_INT16: { int16_t v; memcpy(&v, kv->data, 2); printf("%d", v); return; }
    case GGUF_VAL_INT32: { int32_t v; memcpy(&v, kv->data, 4); printf("%" PRId32, v); return; }
    case GGUF_VAL_INT64: { int64_t v; memcpy(&v, kv->data, 8); printf("%" PRId64, v); return; }
    default: {
        uint64_t v = 0;
        memcpy(&v, kv->data, kv->type == GGUF_VAL_UINT8 ? 1 : kv->type == GGUF_VAL_UINT16 ? 2
                             : kv->type == GGUF_VAL_UINT32 ? 4 : 8);
        printf("%" PRIu64, v);
    }
    }
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s model.gguf [--tensors]\n", argv[0]);
        return 2;
    }
    int show_tensors = argc > 2 && strcmp(argv[2], "--tensors") == 0;
    char err[512];
    gguf_t *g = gguf_open(argv[1], err, sizeof(err));
    if (!g) {
        fprintf(stderr, "error: %s\n", err);
        return 1;
    }
    printf("GGUF v%u, %" PRIu64 " metadata keys, %" PRIu64 " tensors, alignment %" PRIu64
           ", %.2f GB\n\n",
           g->version, g->n_kv, g->n_tensors, g->alignment, (double)g->size / 1e9);
    for (uint64_t i = 0; i < g->n_kv; i++) {
        printf("  %-45.*s ", (int)g->kv[i].key.len, g->kv[i].key.ptr);
        print_value(&g->kv[i]);
        printf("\n");
    }

    uint64_t count[64] = {0}, bytes[64] = {0}, other = 0, total = 0;
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        const gguf_tensor_t *t = &g->tensors[i];
        if (t->type < 64) {
            count[t->type]++;
            bytes[t->type] += t->nbytes;
        } else {
            other++;
        }
        total += t->nbytes;
        if (show_tensors) {
            if (gguf_type_block(t->type)) printf("%-40.*s %-7s [", (int)t->name.len, t->name.ptr, gguf_type_name(t->type));
            else printf("%-40.*s type %-2u [", (int)t->name.len, t->name.ptr, t->type);
            for (uint32_t d = 0; d < t->n_dims; d++) printf("%s%" PRIu64, d ? ", " : "", t->ne[d]);
            printf("]\n");
        }
    }
    printf("\ntensor types:\n");
    for (int k = 0; k < 64; k++)
        if (!count[k]) continue;
        else if (gguf_type_block((uint32_t)k))
            printf("  %-8s %4" PRIu64 " tensors  %8.1f MB  (%4.1f%%)\n", gguf_type_name((uint32_t)k),
                   count[k], (double)bytes[k] / 1e6, total ? 100.0 * bytes[k] / total : 0);
        else
            printf("  type %-3d %4" PRIu64 " tensors  (size unknown to neoncoder)\n", k, count[k]);
    if (other) printf("  %" PRIu64 " tensors with unknown type ids\n", other);
    gguf_close(g);
    return 0;
}
