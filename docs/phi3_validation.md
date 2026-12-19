# `phi3` Architecture Validation (Phi-4-mini)

Tested on **MacBook Air (M1, 2020), 16 GB RAM, macOS**, comparing `neoncoder` against `llama.cpp` (`llama-bench -ngl 0`, build `1579b0254 (12977)`).

## Model Inspected

- **Repository:** `bartowski/microsoft_Phi-4-mini-instruct-GGUF`
- **File:** `microsoft_Phi-4-mini-instruct-Q4_K_M.gguf` (2.49 GB, 3.84B parameters, MIT license)
- **Tensors:** 196 total (`67 F32`, `80 Q4_K`, `32 Q5_K`, `17 Q6_K`)
- **Shape:** `n_layer=32`, `d_model=3072`, `d_ff=8192`, `n_head=24`, `n_head_kv=8`, `head_dim=128`, `rope_dims=96`, `n_ctx_train=131072`, `n_vocab=200064`

## What Works

1. **GGUF & Weight Loading (`nc_model_load` / `nc_ctx_create`)**:
   - Loads `microsoft_Phi-4-mini-instruct-Q4_K_M.gguf` cleanly and repacks `Q4_K`, `Q5_K`, and `Q6_K` weights in place.
2. **Synthetic Reference & Error Handling (`test_model`, 198 checks)**:
   - Synthetic `phi3` forward pass (fused `attn_qkv.weight`, fused `ffn_up.weight`, partial NEOX RoPE, `rope_factors.weight` LongRoPE) matches the double-precision reference (`int8` rel RMS `3.05e-02`, `precise` rel RMS `2.00e-06`), bitwise identical across batched/token-by-token and thread counts, ASan/UBSan/TSan clean.
   - Invalid/malformed `phi3` cases (`attn_qkv.weight` wrong row count or missing, `rope_factors.weight` wrong type/length/non-positive) all fail cleanly with descriptive errors.

## Benchmark: `neoncoder` vs `llama.cpp` (`Phi-4-mini Q4_K_M`, 4 threads)

Measured sequentially with `/usr/bin/time -l` (`bench_model ... 4 3 512 128 0 0` vs `llama-bench -ngl 0 -t 4 -p 512 -n 128 -r 3`):

| Metric | `neoncoder` (`int8`) | `llama.cpp` (`-ngl 0`) |
|---|---|---|
| `pp512` (tok/s) | **23.31 ± 7.28** | 9.06 ± 4.16 |
| `tg128` (tok/s) | **4.45 ± 2.01** | 0.44 ± 0.21 |
| Peak memory footprint | **2.07 GB** | 2.72 GB |
| Max RSS | 2.56 GB | 2.52 GB |

## Known Limitations Found on Real `Phi-4-mini`

1. **`gpt-4o` pre-tokenizer not yet implemented:** `microsoft_Phi-4-mini-instruct-Q4_K_M.gguf` sets `tokenizer.ggml.pre = "gpt-4o"`, which `tok_load` currently rejects (`gguf_inspect --summary` reports `supported: no (unsupported pre-tokenizer (supported: "qwen2", "deepseek-coder", "glm4"))`). End-to-end CLI/server text generation and TTFT/output-text comparison against `llama-cli` on `Phi-4-mini` are blocked until `"gpt-4o"` pre-tokenization is added to `src/tokenizer.c`.
2. **`phi3.rope.scaling.attn_factor`:** `Phi-4-mini` sets `phi3.rope.scaling.attn_factor = 1.19024`, which `nc_model_load` does not yet apply.
3. **Phi-3/Phi-4 chat template:** `chat_format()` does not yet recognize Phi-3/Phi-4's `<|system|>...<|end|>` template.
