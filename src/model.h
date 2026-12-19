#ifndef NEONCODER_MODEL_H
#define NEONCODER_MODEL_H

#include <stddef.h>
#include <stdint.h>

#include "gguf.h"

/* A 2-D weight matrix in GGUF layout: rows of `cols` elements (ne[0] = cols, ne[1] = rows). */
typedef struct {
    uint32_t type; /* GGUF_TYPE_Q4_0, Q4_1, Q8_0, Q4_K, Q5_K or Q6_K */
    const void *data;
    int rows, cols;
    void *packed; /* same bytes as data once repacked in place for the int8 kernels (kernels/q4x4.h, qkx4.h), else NULL */
} nc_weight_t;

typedef struct {
    const float *attn_norm, *ffn_norm;
    nc_weight_t wq, wk, wv, wo, w_gate, w_up, w_down;
    const float *bq, *bk, *bv;
    const float *q_norm, *k_norm; /* Qwen3: RMSNorm over each head's query / key (head_dim weights), else NULL */
    const float *attn_post_norm, *ffn_post_norm; /* GLM-4: norms on the attention / MLP outputs, else NULL */
    int fused_gate_up; /* w_up holds [gate; up] (2 * d_ff rows) and w_gate is unused */
    int fused_qkv;     /* wq holds [q; k; v] (q_dim + 2 * kvd rows) and wk, wv are unused */
} nc_layer_t;

typedef struct {
    int n_layer, d_model, d_ff, n_head, n_head_kv, head_dim, n_vocab, n_ctx_train;
    int q_dim;             /* n_head * head_dim: equals d_model except where head_dim is set explicitly (Qwen3) */
    float rope_base, norm_eps;
    int rope_dims;         /* leading dims of each head that are rotated (<= head_dim) */
    int rope_neox;         /* 1: pairs (i, i + rope_dims/2) as in qwen2; 0: adjacent pairs as in llama */
    float rope_pos_scale;  /* positions are multiplied by this (1 / linear scaling factor) */
    float rope_attn_factor; /* RoPE cos/sin amplitude multiplier (default 1.0f) */
    const float *rope_factors; /* LongRoPE: rope_dims / 2 frequency factors, else NULL */
    nc_weight_t tok_embd, output; /* output aliases tok_embd when the model ties them */
    const float *output_norm;
    nc_layer_t *layers;
    gguf_t *gguf;
    int repacked; /* set by the first int8 context; precise contexts then need a fresh load */
} nc_model_t;

/* Loads a qwen2, qwen3, llama, glm4 or phi3 architecture GGUF; shapes and types are validated against the hyperparameters. */
nc_model_t *nc_model_load(const char *path, char *err, size_t errlen);
void nc_model_free(nc_model_t *m);

typedef struct nc_ctx nc_ctx_t;

/*
 * Inference state: KV cache for n_ctx positions, scratch buffers, worker pool.
 * precise = 1 keeps activations in fp32 for every matmul (slower, no int8 rounding)
 * and an fp32 KV cache; int8 contexts store the KV cache as fp16 (half the memory).
 * The first int8 context repacks the model's Q4_0/Q8_0 matrices in place (in
 * private copies of the file pages), after which precise contexts on the same
 * model are refused; contexts must not be created concurrently on one model.
 */
nc_ctx_t *nc_ctx_create(const nc_model_t *m, int n_ctx, int n_threads, int precise, char *err,
                        size_t errlen);
void nc_ctx_free(nc_ctx_t *c);

/*
 * Appends n tokens at the current position and runs the model. With
 * all_logits, logits for every token are kept (n x n_vocab); otherwise only
 * the last token's. Returns 0, or -1 if the context is full or a token id is
 * out of range.
 */
int nc_eval(nc_ctx_t *c, const int32_t *tokens, int n, int all_logits);
const float *nc_logits(const nc_ctx_t *c);
int nc_pos(const nc_ctx_t *c);
void nc_reset(nc_ctx_t *c);
/* Forgets everything after position pos (pos <= nc_pos); later evals overwrite those cache entries. */
void nc_truncate(nc_ctx_t *c, int pos);
int nc_ctx_size(const nc_ctx_t *c);
const nc_model_t *nc_ctx_model(const nc_ctx_t *c);

#endif
