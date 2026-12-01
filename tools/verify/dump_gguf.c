/* Dumps what neoncoder's loader sees, for comparison against an independent reader. */
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gguf.h"
#include "kernels/q4_matmul.h"
#include "kernels/q4q8.h"
#include "kernels/q6k.h"
#include "kernels/q8q8.h"
#include "kernels/q41.h"

static void hex(FILE *f, const char *p, uint64_t n) { for (uint64_t i = 0; i < n; i++) fprintf(f, "%02x", (unsigned char)p[i]); }
static uint64_t fnv(const uint8_t *p, uint64_t n) { uint64_t h = 1469598103934665603ull; for (uint64_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ull; } return h; }

int main(int argc, char **argv) {
  char err[512]; gguf_t *g = gguf_open(argv[1], err, sizeof err);
  if (!g) { fprintf(stderr, "%s\n", err); return 1; }
  char path[1024];
  snprintf(path, sizeof path, "%s/tensors.tsv", argv[2]); FILE *f = fopen(path, "w");
  for (uint64_t i = 0; i < g->n_tensors; i++) {
    const gguf_tensor_t *t = &g->tensors[i];
    fprintf(f, "%.*s\t%u\t", (int)t->name.len, t->name.ptr, t->type);
    for (uint32_t d = 0; d < t->n_dims; d++) fprintf(f, "%s%" PRIu64, d ? "," : "", t->ne[d]);
    fprintf(f, "\t%" PRIu64 "\t%" PRIu64 "\n", g->data_offset + t->offset, t->nbytes);
  }
  fclose(f);
  snprintf(path, sizeof path, "%s/kv.tsv", argv[2]); f = fopen(path, "w");
  for (uint64_t i = 0; i < g->n_kv; i++) {
    const gguf_kv_t *kv = &g->kv[i];
    fprintf(f, "%.*s\t%u\t", (int)kv->key.len, kv->key.ptr, kv->type);
    if (kv->type == GGUF_VAL_STRING) hex(f, kv->str.ptr, kv->str.len);
    else if (kv->type == GGUF_VAL_ARRAY && kv->arr_type == GGUF_VAL_STRING) {
      uint64_t h = 1469598103934665603ull;
      for (uint64_t k = 0; k < kv->count; k++) { h ^= fnv((const uint8_t *)kv->strs[k].ptr, kv->strs[k].len); h *= 1099511628211ull; }
      fprintf(f, "%u:%" PRIu64 ":%016" PRIx64, kv->arr_type, kv->count, h);
    } else if (kv->type == GGUF_VAL_ARRAY) {
      static const int sz[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
      fprintf(f, "%u:%" PRIu64 ":%016" PRIx64, kv->arr_type, kv->count, fnv(kv->data, kv->count * (uint64_t)sz[kv->arr_type]));
    } else {
      static const int sz[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
      hex(f, (const char *)kv->data, (uint64_t)sz[kv->type]);
    }
    fprintf(f, "\n");
  }
  fclose(f);
  snprintf(path, sizeof path, "%s/types.tsv", argv[2]); f = fopen(path, "w");
  for (uint32_t t = 0; t < 40; t++) if (gguf_type_block(t)) fprintf(f, "%u\t%u\t%u\n", t, gguf_type_block(t), gguf_type_bytes(t));
  fclose(f);

  /* Matvec on real weights (Q4_0, Q4_1, Q8_0, Q6_K), every available kernel path: every 2-D Q4_0 tensor of layer 0 and the last layer, plus token_embd. */
  q4_pool_t *pool = q4_pool_create(4);
  uint64_t nl = 0; gguf_str_t arch;
  char key[256];
  if (gguf_get_str(g, "general.architecture", &arch)) { snprintf(key, sizeof key, "%.*s.block_count", (int)arch.len, arch.ptr); gguf_get_u64(g, key, &nl); }
  char last[32]; snprintf(last, sizeof last, "blk.%llu.", (unsigned long long)(nl ? nl - 1 : 0));
  snprintf(path, sizeof path, "%s/matvec.txt", argv[2]); FILE *man = fopen(path, "w");
  for (uint64_t i = 0; i < g->n_tensors; i++) {
    const gguf_tensor_t *t = &g->tensors[i];
    int pick = (t->type == GGUF_TYPE_Q4_0 || t->type == GGUF_TYPE_Q4_1 || t->type == GGUF_TYPE_Q8_0 || t->type == GGUF_TYPE_Q6_K) && t->n_dims == 2 &&
               (!strncmp(t->name.ptr, "blk.0.", 6) || !strncmp(t->name.ptr, last, strlen(last)) || gguf_str_eq(t->name, "token_embd.weight") || gguf_str_eq(t->name, "output.weight"));
    if (!pick) continue;
    int cols = (int)t->ne[0], rows = (int)t->ne[1];
    float *x = malloc(sizeof(float) * cols), *y = malloc(sizeof(float) * rows * 2);
    for (int c = 0; c < cols; c++) x[c] = sinf(0.37f * c + (float)i) * (1.0f + (c % 97 == 0) * 20.0f);
    q8_block_t *xq = malloc(sizeof(q8_block_t) * cols / 32);
    if (t->type == GGUF_TYPE_Q6_K) {
      q6kf_matmul_neon(t->data, rows, cols, x, 1, y, pool);
      q8_quantize_neon(x, 1, cols, xq);
      q6k8_matmul_neon(t->data, rows, cols, xq, 1, y + rows, pool);
    } else if (t->type == GGUF_TYPE_Q4_1) {
      q41f_matmul_neon(t->data, rows, cols, x, 1, y, pool);
      q8_quantize_neon(x, 1, cols, xq);
      q41q8_matmul_neon(t->data, rows, cols, xq, 1, y + rows, pool);
    } else if (t->type == GGUF_TYPE_Q8_0) {
      q8f_matmul_neon(t->data, rows, cols, x, 1, y, pool);
      q8_quantize_neon(x, 1, cols, xq);
      q8q8_matmul_neon(t->data, rows, cols, xq, 1, y + rows, pool);
    } else {
      q4_matmul_neon(t->data, rows, cols, x, 1, y, pool);
      q8_quantize_neon(x, 1, cols, xq);
      q4q8_matmul_neon(t->data, rows, cols, xq, 1, y + rows, pool);
    }
    snprintf(path, sizeof path, "%s/%.*s.bin", argv[2], (int)t->name.len, t->name.ptr); f = fopen(path, "wb");
    fwrite(x, sizeof(float), cols, f); fwrite(y, sizeof(float), rows * 2, f); fclose(f);
    fprintf(man, "%.*s\n", (int)t->name.len, t->name.ptr);
    free(x); free(y); free(xq);
  }
  fclose(man);
  q4_pool_destroy(pool);
  gguf_close(g);
  return 0;
}
