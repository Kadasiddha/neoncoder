#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "../src/chat.h"
#include "../src/gguf.h"
#include "../src/model.h"
#include "../src/tokenizer.h"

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

static const char *chat_format_name(chat_format_t f) {
    switch (f) {
    case CHAT_CHATML: return "chatml";
    case CHAT_DEEPSEEK: return "deepseek";
    case CHAT_GLM4: return "glm4";
    case CHAT_QWEN3: return "qwen3";
    default: return "unknown";
    }
}

static void print_summary(const gguf_t *g, const char *path) {
    printf("GGUF v%u, %" PRIu64 " metadata keys, %" PRIu64 " tensors, alignment %" PRIu64
           ", %.2f GB (%.1f MB)\n",
           g->version, g->n_kv, g->n_tensors, g->alignment,
           (double)g->size / 1e9, (double)g->size / 1e6);

    gguf_str_t arch = {NULL, 0};
    if (gguf_get_str(g, "general.architecture", &arch))
        printf("architecture: %.*s\n", (int)(arch.len > 128 ? 128 : arch.len), arch.ptr);
    else
        printf("architecture: (unknown)\n");

    gguf_str_t name = {NULL, 0};
    if (gguf_get_str(g, "general.name", &name))
        printf("name: %.*s\n", (int)(name.len > 256 ? 256 : name.len), name.ptr);

    uint64_t total_params = 0;
    int overflow = 0;
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        const gguf_tensor_t *t = &g->tensors[i];
        uint64_t nelem = 1;
        for (uint32_t d = 0; d < t->n_dims; d++) nelem *= t->ne[d];
        if (total_params > UINT64_MAX - nelem) {
            overflow = 1;
            break;
        }
        total_params += nelem;
    }
    if (overflow)
        printf("parameters: overflow\n");
    else if (total_params >= 10000000ULL)
        printf("parameters: %.2fB (%" PRIu64 ")\n", (double)total_params / 1e9, total_params);
    else if (total_params >= 10000ULL)
        printf("parameters: %.2fM (%" PRIu64 ")\n", (double)total_params / 1e6, total_params);
    else
        printf("parameters: %" PRIu64 "\n", total_params);

    char err[512] = "";
    nc_model_t *m = nc_model_load(path, err, sizeof(err));
    tok_t *tok = m ? tok_load(m->gguf, err, sizeof(err)) : NULL;
    if (m && tok) {
        double kv_elems = (double)m->n_layer * 4096.0 * (double)m->n_head_kv * (double)m->head_dim;
        double kv_int8_mb = 2.0 * 2.0 * kv_elems / 1e6;
        double kv_precise_mb = 2.0 * 4.0 * kv_elems / 1e6;
        printf("supported: yes\n");
        printf("chat_format: %s\n", chat_format_name(chat_format(m->gguf)));
        printf("dims: n_layer=%d, d_model=%d, d_ff=%d, n_head=%d, n_head_kv=%d, head_dim=%d, n_ctx_train=%d, n_vocab=%d\n",
               m->n_layer, m->d_model, m->d_ff, m->n_head, m->n_head_kv, m->head_dim,
               m->n_ctx_train, m->n_vocab);
        printf("kv_cache (-c 4096): %.1f MB (int8 fp16-KV), %.1f MB (--precise fp32-KV)\n",
               kv_int8_mb, kv_precise_mb);
    } else {
        printf("supported: no (%s)\n", err[0] ? err : "unknown error");
    }
    tok_free(tok);
    nc_model_free(m);
}

static void usage(const char *argv0) {
    fprintf(stderr, "usage: %s model.gguf [--tensors] [--summary]\n", argv0);
}

int main(int argc, char **argv) {
    const char *path = NULL;
    int show_tensors = 0, summary = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--tensors") == 0) {
            show_tensors = 1;
        } else if (strcmp(argv[i], "--summary") == 0) {
            summary = 1;
        } else if (argv[i][0] == '-' || path) {
            usage(argv[0]);
            return 2;
        } else {
            path = argv[i];
        }
    }
    if (!path) {
        usage(argv[0]);
        return 2;
    }

    char err[512];
    gguf_t *g = gguf_open(path, err, sizeof(err));
    if (!g) {
        fprintf(stderr, "error: %s\n", err);
        return 1;
    }
    if (summary) {
        print_summary(g, path);
        if (show_tensors) printf("\n");
    } else {
        printf("GGUF v%u, %" PRIu64 " metadata keys, %" PRIu64 " tensors, alignment %" PRIu64
               ", %.2f GB\n\n",
               g->version, g->n_kv, g->n_tensors, g->alignment, (double)g->size / 1e9);
        for (uint64_t i = 0; i < g->n_kv; i++) {
            printf("  %-45.*s ", (int)g->kv[i].key.len, g->kv[i].key.ptr);
            print_value(&g->kv[i]);
            printf("\n");
        }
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
