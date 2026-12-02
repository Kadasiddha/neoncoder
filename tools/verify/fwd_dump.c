#define _POSIX_C_SOURCE 200809L
/* Evaluates token ids with neoncoder and writes all logits (float32, n x vocab). */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "model.h"
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(int argc, char **argv) {
  if (argc < 6) { fprintf(stderr, "usage: model ids.txt out.bin precise threads [split]\n"); return 2; }
  char err[512];
  double t0 = now();
  nc_model_t *m = nc_model_load(argv[1], err, sizeof err);
  if (!m) { fprintf(stderr, "load: %s\n", err); return 1; }
  double t1 = now();
  /* Any number of ids; the context is sized to fit them. */
  int cap = 1024, n = 0, v;
  int32_t *ids = malloc(sizeof(int32_t) * (size_t)cap);
  FILE *f = fopen(argv[2], "r");
  if (!f || !ids) { fprintf(stderr, "cannot read %s\n", argv[2]); return 1; }
  while (fscanf(f, "%d", &v) == 1) {
    if (n == cap) { cap *= 2; ids = realloc(ids, sizeof(int32_t) * (size_t)cap); if (!ids) return 1; }
    ids[n++] = v;
  }
  fclose(f);
  nc_ctx_t *c = nc_ctx_create(m, n > 2048 ? n : 2048, atoi(argv[5]), atoi(argv[4]), err, sizeof err);
  if (!c) { fprintf(stderr, "ctx: %s\n", err); return 1; }
  int split = argc > 6 ? atoi(argv[6]) : 0;
  float *all = malloc(sizeof(float) * (size_t)n * m->n_vocab);
  double t2 = now();
  if (split) {
    /* Token-by-token through the KV cache: must match one batched call. */
    for (int i = 0; i < n; i++) {
      if (nc_eval(c, &ids[i], 1, 0)) { fprintf(stderr, "eval failed\n"); return 1; }
      for (int v = 0; v < m->n_vocab; v++) all[(size_t)i * m->n_vocab + v] = nc_logits(c)[v];
    }
  } else {
    if (nc_eval(c, ids, n, 1)) { fprintf(stderr, "eval failed\n"); return 1; }
    for (size_t i = 0; i < (size_t)n * m->n_vocab; i++) all[i] = nc_logits(c)[i];
  }
  double t3 = now();
  f = fopen(argv[3], "wb"); fwrite(all, sizeof(float), (size_t)n * m->n_vocab, f); fclose(f);
  fprintf(stderr, "load %.2fs, eval %d tokens %.3fs (%s, %s)\n", t1 - t0, n, t3 - t2,
          atoi(argv[4]) ? "precise" : "int8", split ? "one at a time" : "batched");
  nc_ctx_free(c); nc_model_free(m); free(all); free(ids);
  return 0;
}
