# neoncoder

![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Language: C](https://img.shields.io/badge/language-C11-blue.svg)
![SIMD: NEON](https://img.shields.io/badge/SIMD-ARM%20NEON-informational.svg)
![Platform: AArch64](https://img.shields.io/badge/platform-AArch64-lightgrey.svg)

A zero-dependency, hand-tuned NEON inference engine for running coding-capable
LLMs efficiently on AArch64 CPUs, targeting macOS on Apple Silicon and
AArch64 Linux (Raspberry Pi, ARM servers, AWS Graviton).

## Why this exists

[llama.cpp](https://github.com/ggml-org/llama.cpp) already has a mature,
heavily-optimized NEON backend built by a large community over years. This
project doesn't try to beat that broadly — it makes one narrow, honest claim:
**hand-written NEON kernels, zero runtime dependencies, benchmarked head to
head against llama.cpp on a real coding model**, in the spirit of
[llm.asm](https://github.com/alesha-pro/llm.asm) (a 24 KB bare-metal OS that
runs Qwen3-0.6B inference in hand-written x86-64 assembly).

NEON is the same instruction set on Apple Silicon and on AArch64 Linux
machines — AArch64's SIMD ISA doesn't change per vendor. So the kernels are
written once; only the build/OS integration differs between macOS and Linux.

Other NEON inference engines (llama.cpp, PicoLM, axon-infer) are used as
yardsticks for accuracy and performance, not as sources: no code is copied
from them.

## Advantages over llama.cpp

Measured on a MacBook Air M1 (16 GB); details and raw numbers are in
[neoncoder vs llama.cpp](#neoncoder-vs-llamacpp).

| | neoncoder | llama.cpp (b12845, CPU) |
|---|---|---|
| Peak memory, Qwen2.5-Coder-7B | **4.15 GB** | 8.72 GB |
| Peak memory, all 8 models tested | **43-57% of llama.cpp's** | 100% |
| Load time, 7B / GLM-4-9B | **0.69 s / 2.04 s** | 1.64 s / 4.23 s |
| Closeness to exact math (`--precise`) | **~10,000x closer** (KL ~1e-12) | int8/fp16 rounding only (KL ~1e-3 to 1e-4) |
| DeepSeek-Coder-1.3B (Q8_0) speed | **113% prompt, 102% generation** | 100% |
| 7B with a 0.5B draft (speculative), 4 prompts | **ahead on 2, even on 1**, 5% behind on 1 | |
| Qwen3-4B (Q4_K_M) accuracy, KL vs exact math | **3.2e-04, top-1 100%** | 8.4e-03, top-1 98% |
| Code size | **~8,600 lines of C11** | ~615,000 lines (all backends) |
| Dependencies / build | **none; `make` in ~3 s, 0.3 MB binary** | CMake, C++17; ~20 MB of libraries |

- **Half the memory.** neoncoder memory-maps the GGUF file and repacks the
  weights in place, so only one copy of the weights is ever in RAM. On a
  16 GB laptop that is the difference between a 7B model plus your editor,
  browser and compiler fitting comfortably or pushing the machine into swap.
- **A mode that is exact, not just close.** `--precise` keeps activations in
  fp32 and matches a float64 reference to ~1e-6. Useful when you need to
  know a wrong answer is the model's fault, not the engine's.
- **Deterministic by construction.** Batched and token-by-token evaluation
  give bitwise-identical logits, so speculative decoding (`--draft`) is
  guaranteed to produce exactly the plain greedy output; the test suite
  checks this.
- **Speculative decoding that never hurts much.** The draft stops proposing
  when it is unsure, so prose answers still gain (1.25x) instead of slowing
  down, while code gets 1.7-1.8x.
- **Small enough to read.** Every kernel is hand-written NEON with a scalar
  reference and a test, in a codebase one person can audit in an afternoon.
- **Drop-in for coding tools.** `neoncoder serve` speaks the OpenAI API, so
  Aider, Continue and OpenAI SDKs can use it as a local backend.

**When llama.cpp is the better choice:** you want GPU (Metal/CUDA)
acceleration, model families or quantization formats neoncoder doesn't
support (it covers Qwen2/2.5, Qwen3, Llama-architecture models such as
DeepSeek-Coder, and GLM-4 in Q4_0, Q4_1, Q8_0, Q4_K, Q5_K and Q6_K), or the fastest
prompt processing on Q4_0 models, where llama.cpp is still 4-20% faster.
Single-token generation is within 2-8% either way.

## Target model

[Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct)
(Apache 2.0) — chosen because it's a real, widely-benchmarked coding model,
not a toy, so any performance claim here is checkable against public numbers.

## Status

**v1 — runs Qwen2.5-Coder (0.5B-7B), Qwen3 (0.6B-4B tested), DeepSeek-Coder
and GLM-4-9B end to end, measured against llama.cpp.** Kernels, thread pool,
GGUF loader, the qwen2, qwen3, llama and glm4 forward passes, tokenizer, CLI
and the local API
server work and are checked against independent references (see
[Testing](#testing) and [neoncoder vs llama.cpp](#neoncoder-vs-llamacpp)).

- [x] Quantized kernels, NEON with plain-C references, multi-threaded:
      Q4_0, Q4_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K and Q6_K weights, each with fp32 or int8 activations
      (`SDOT`, with a fallback for CPUs without it).
      The GGUF file is memory-mapped; weight blocks are byte-compatible with
      GGUF, so `--precise` reads them straight from the mapping.
- [x] Repacked int8 kernels (`src/kernels/q4x4.c`, `src/kernels/qkx4.c`):
      when an int8 context is created, Q4_0, Q4_1, Q8_0, Q4_K, Q5_K and Q6_K matrices are
      repacked in place into a 4-row
      interleaved layout (same size, written into private copies of the file
      pages, so memory still holds one copy). One lane-broadcast `SDOT` then
      multiplies 4 rows by 4 activations, in 4-row x 8-token tiles: batched
      matmuls run ~1.5-2.1x faster than the row-at-a-time kernels. Q/K/V and
      gate/up are computed in one thread-pool dispatch each. A repacked model
      can't also serve `--precise`; load it again for that.
- [x] Speculative decoding (`src/spec.c`): `--draft small.gguf` lets a smaller
      model of the same family propose up to `--draft-n` tokens (default 4)
      that the target checks in one batch; the draft stops early when it is
      unsure (`--draft-p`, default 0.7). Greedy only; the output is identical
      to plain greedy decoding (tested token for token, including
      context-limit and all-rejected cases).
- [x] Persistent thread pool (`src/pool.c`): workers spin briefly between
      calls and then sleep; rows are handed out dynamically so slower
      efficiency cores don't hold up the rest.
- [x] GGUF loader (`src/gguf.c`): bounds-checks every length, count and
      offset, so malformed files fail with a message instead of reading out
      of bounds. `gguf_inspect` prints a file's contents.
- [x] Forward pass (`src/model.c`) for the qwen2, qwen3, llama, glm4 and phi3
      architectures: embedding, RMSNorm, attention with RoPE (NEOX or
      adjacent-pair style, full or partial rotation, linear or LongRoPE position
      scaling), grouped-query heads and a KV cache (fp16, or fp32 with
      `--precise`), Qwen3's per-head query/key norms and explicit head size,
      SwiGLU MLP (separate or fused gate/up), fused QKV (phi3), GLM-4's
      post-attention and post-MLP norms, output projection; batched prompt processing;
      `--precise` mode keeps fp32 activations everywhere.
- [x] Tokenizer (`src/tokenizer.c`): byte-level BPE with the Qwen2 (NFC +
      regex split), DeepSeek-Coder (split chain, no normalization) and GLM-4
      (regex split, `ignore_merges`) pre-tokenizers, written from scratch;
      token ids identical to Hugging Face's tokenizer on every comparable
      test string (6,285 for Qwen2.5, 6,663 for Qwen3, 6,495 for DeepSeek,
      6,579 for GLM-4: code, Unicode, chat templates, random text)
- [x] Generation loop and CLI: `neoncoder -m model.gguf -p "..."`, greedy or
      temperature / top-k / top-p sampling, `--chat` with each model's own
      chat format (ChatML for Qwen2.5 and Qwen3, DeepSeek's instruction
      format, GLM-4's `[gMASK]<sop>` format; rendering identical to Hugging
      Face's `apply_chat_template`, checked against the model's own Jinja
      template by `tools/verify/chat_check.py`)
- [x] Output compared with llama.cpp on the same model and tokens:
      identical next-token choices and matching greedy text (see
      [Against llama.cpp](#against-llamacpp))
- [x] Speed, memory and accuracy compared with llama.cpp on Qwen2.5-Coder
      0.5B, 1.5B, 3B and 7B, Qwen3 0.6B, 1.7B and 4B, DeepSeek-Coder-1.3B and
      GLM-4-9B (see
      [neoncoder vs llama.cpp](#neoncoder-vs-llamacpp))
- [x] LLaMA architecture (DeepSeek-Coder and other llama-family models with
      the supported tokenizers)
- [x] GLM-4 architecture (GLM-4-9B-0414, MIT license): partial-rotary
      attention, post-norms, fused gate/up, Q4_1 weights
- [x] `neoncoder serve`: OpenAI-compatible local HTTP API (`/v1/chat/completions`,
      `/v1/completions`, `/v1/models`, streaming), so coding tools that speak
      the OpenAI API (Aider, Continue, OpenAI SDKs, Claude Code via a proxy
      such as FCC) can use neoncoder as a local backend
- [x] Qwen3 architecture (0.6B-8B, incl. Qwen3-8B Q4_K_M) and Q4_K / Q5_K weights (Qwen's
      recommended Q4_K_M and Q5_K_M files)
- [ ] Linux performance on real hardware (Raspberry Pi / Graviton)

## neoncoder vs llama.cpp

> **Test machine:** MacBook Air (M1, 2020; MacBookAir10,1), 16 GB memory,
> 512 GB SSD, macOS 27.2.1, Low Power Mode off. Both engines use 4 threads (the
> M1's performance cores). Other machines will give different numbers.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/tokens_per_model_dark.svg">
  <img alt="Bar chart: tokens per second for prompt processing and generation, neoncoder vs llama.cpp, for every model tested" src="docs/images/tokens_per_model_light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/tokens_vs_size_dark.svg">
  <img alt="Line chart: tokens per second versus model size, neoncoder vs llama.cpp" src="docs/images/tokens_vs_size_light.svg">
</picture>

**Speed, load time and memory** (Qwen's official Q4_0 GGUF files for
Qwen2.5-Coder and Q8_0 files for Qwen3; mradermacher's Q8_0 conversion of DeepSeek-Coder-1.3B-Instruct, under the
DeepSeek license; bartowski's Q4_0 conversion of GLM-4-9B-0414, MIT;
percentages are neoncoder as a share of llama.cpp):

| Model | Quant | File | Prompt pp512, tok/s<br>neoncoder / llama.cpp | Generation tg128, tok/s<br>neoncoder / llama.cpp | Load time<br>neoncoder / llama.cpp | Peak memory<br>neoncoder / llama.cpp |
|---|---|---|---|---|---|---|
| Qwen2.5-Coder-0.5B | Q4_0 | 0.43 GB | 900 / 1090 (83%) | 146.7 / 152.2 (96%) | 0.09 s / 0.28 s | 0.38 GB / 0.83 GB |
| Qwen2.5-Coder-1.5B | Q4_0 | 1.07 GB | 262 / 274 (96%) | 53.8 / 58.2 (92%) | 0.16 s / 0.45 s | 0.96 GB / 2.05 GB |
| Qwen2.5-Coder-3B | Q4_0 | 2.00 GB | 117 / 130 (90%) | 29.7 / 30.7 (97%) | 0.31 s / 0.84 s | 1.85 GB / 3.87 GB |
| Qwen2.5-Coder-7B | Q4_0 | 4.43 GB | 45 / 55 (81%) | 13.3 / 13.9 (96%) | 0.69 s / 1.64 s | 4.15 GB / 8.72 GB |
| DeepSeek-Coder-1.3B | Q8_0 | 1.43 GB | 282 / 249 (113%) | 42.5 / 41.5 (102%) | 0.25 s / 1.57 s | 1.38 GB / 3.14 GB |
| GLM-4-9B-0414 | Q4_0 | 5.48 GB | 30 / 38 (80%) | 10.3 / 10.9 (94%) | 2.04 s / 4.23 s | 5.14 GB / 8.96 GB |
| Qwen3-0.6B | Q8_0 | 0.64 GB | 739 / 771 (96%) | 88.7 / 86.2 (103%) | 0.11 s / 0.76 s | 0.67 GB / 1.57 GB |
| Qwen3-1.7B | Q8_0 | 1.83 GB | 283 / 290 (98%) | 31.7 / 31.1 (102%) | 0.38 s / 2.32 s | 1.86 GB / 3.78 GB |

**Qwen3** (Qwen's official Q8_0 GGUF files, Apache 2.0; architecture `qwen3`,
with per-head query/key norms and an explicit head size): accuracy on a
57-token code prompt vs exact float64 math is on par with llama.cpp. KL mean
2.7e-03 vs 2.7e-03 (0.6B) and 3.9e-04 vs 3.1e-04 (1.7B); both engines pick
the same next token at every position, and `--precise` is at KL ~1e-12.
Qwen3's default-mode error is higher than Qwen2.5's for both engines: it
comes from the model's activations, not the engine. Greedy text identical to
llama.cpp: 2 of 5 prompts fully (0.6B), 1 of 5 (1.7B); divergences are at
near-ties.

**Qwen3-4B (Q4_K_M)**, the first K-quant model tested: neoncoder's default
mode is far closer to exact math than llama.cpp's (KL 3.2e-04 vs 8.4e-03;
top-1 100% vs 98%), generation is on par (21.7 vs 21.3 tok/s), memory is
2.53 vs 5.34 GB and load 0.03 vs 2.89 s. Prompt-processing speed is being
re-measured after the Q4_K/Q6_K repacking added on 2026-12-10, so it isn't
in the table yet.

**Accuracy** — logits for a 34-token code prompt (57 tokens for DeepSeek,
GLM-4 and Qwen3) compared with an exact
float64 computation of the same quantized model ("error" is relative RMS
error of the logits, "KL" is KL divergence, "top-1" is how often the most
likely next token matches exact math); and greedy generation compared token
by token on 5 prompts (both engines tokenized every prompt identically):

| Model | neoncoder default: error / KL mean / top-1 | neoncoder `--precise`: error / KL mean | llama.cpp default: error / KL mean / top-1 | llama.cpp exact: error / KL mean | Same next token as llama.cpp | Greedy text identical to llama.cpp |
|---|---|---|---|---|---|---|
| Qwen2.5-Coder-0.5B | 1.9% / 1.5e-03 / 100% | 0.00009% / 5e-12 | 2.1% / 2.8e-03 / 100% | 1.6% / 1.3e-03 | 100% | 3 of 5 prompts fully; 341 of 546 tokens |
| Qwen2.5-Coder-1.5B | 1.3% / 1.2e-03 / 100% | 0.00007% / 5e-12 | 1.6% / 6.8e-04 / 100% | 1.6% / 1.1e-03 | 100% | 4 of 5 prompts fully; 393 of 494 tokens |
| Qwen2.5-Coder-3B | 3.3% / 2.1e-03 / 100% | 0.00010% / 3e-12 | 3.3% / 1.7e-03 / 97% | 3.3% / 1.9e-03 | 97% | 3 of 5 prompts fully; 419 of 495 tokens |
| Qwen2.5-Coder-7B | 1.1% / 8.7e-05 / 100% | 0.00006% / 9e-13 | 1.6% / 2.2e-04 / 100% | 1.6% / 1.8e-04 | 100% | 3 of 5 prompts fully; 361 of 507 tokens |
| DeepSeek-Coder-1.3B | 1.7% / 8.5e-05 / 100% | 0.00010% / 4e-13 | 2.4% / 1.0e-04 / 100% | 2.5% / 8.0e-05 | 100% | 4 of 5 prompts fully; 432 of 521 tokens |
| GLM-4-9B-0414 | 2.1% / 8.5e-05 / 100% | 0.00010% / 2e-13 | 2.8% / 1.2e-04 / 100% | 2.8% / 1.6e-04 | 100% | 3 of 5 prompts fully; 413 of 552 tokens |
| Qwen3-0.6B | 2.6% / 2.7e-03 / 98% | 0.00006% / 3e-13 | 2.5% / 2.7e-03 / 98% | 2.5% / 2.6e-03 | 100% | 2 of 5 prompts fully; 344 of 640 tokens |
| Qwen3-1.7B | 3.5% / 3.9e-04 / 100% | 0.00010% / 1e-12 | 3.7% / 3.1e-04 / 100% | 3.8% / 2.5e-04 | 100% | 1 of 5 prompts fully; 366 of 640 tokens |
| Qwen3-4B (Q4_K_M) | 2.7% / 3.2e-04 / 100% | 0.00019% / 2e-12 | 7.1% / 8.4e-03 / 98% | 5.7% / 7.9e-03 | 98% | 0 of 5 prompts fully; 275 of 640 tokens |


### Speculative decoding

Qwen2.5-Coder-7B with Qwen2.5-Coder-0.5B as the draft (`--draft-n 4`, `--draft-p 0.7`),
greedy, 4 chat prompts, 128 tokens each, tok/s (best of 3):

| Prompt | neoncoder plain | neoncoder + draft | llama.cpp + draft | Same text as plain greedy |
|---|---|---|---|---|
| C: reverse a string | 13.1 | 24.0 | 24.0 | yes |
| Explain a mutex (prose) | 13.0 | 16.2 | 14.6 | yes |
| Python: is_prime | 12.9 | 22.7 | 23.8 | yes |
| bash: count lines | 12.9 | 22.5 | 20.8 | yes |

llama.cpp also has speculative decoding. Both engines ran with the same
draft model, at most 4 proposals per step, the same prompt bytes and 4
threads (`llama-speculative-simple --spec-type draft-simple
--spec-draft-n-max 4`), each as a fresh process, alternating engines, best
of 3. neoncoder is ahead on the prose and bash prompts, even on C and 5%
behind on Python. Both engines generated the same text.

neoncoder's draft stops proposing as soon as it is unsure (`--draft-p`,
default 0.7: its top token's probability). Without that, prose answers,
which the draft predicts poorly, gained nothing from drafting. Measured with
both models loaded once (`bench_spec`), over all 4 prompts: plain 13.0
tok/s, always propose 4 tokens 19.8, stop when unsure 20.0, and on the
prose prompt 13.2 vs 14.9.

**What this shows**

- **Generation speed:** 92-103% of llama.cpp single-model generation.
  Single-token generation is bound by memory bandwidth, and neoncoder's matvec reaches about 54 GB/s of the M1's ~68 GB/s; on DeepSeek-Coder's Q8_0 weights it is slightly faster than llama.cpp.
- **Prompt processing:** 80-113% of llama.cpp. Weights are repacked into 4-row groups at load so one int8 dot-product kernel serves 4 rows x up to 8 tokens from registers; DeepSeek-Coder (Q8_0) is faster than llama.cpp, the Q4_0 models 80-96%. llama.cpp's
  batched kernels are still faster on most models.
- **Speculative decoding** makes the 7B generate 1.7-1.8x faster on
  code and 1.25x on prose, with output identical to plain greedy decoding,
  on par with llama.cpp's own speculative decoding (ahead on 2 of 4 prompts).
- **Startup and memory:** neoncoder memory-maps the file and repacks the
  int8 matrices in place at start-up, so it holds one copy of the weights:
  peak memory is 43-57% of llama.cpp's (e.g. 4.15 GB vs 8.72 GB for the 7B). Load time includes repacking: 0.09-2.04 s vs llama.cpp's 0.28-4.23 s.
- **Long prompts stay accurate:** on a 2,686-token code prompt (last 64
  positions vs exact float64 math), neoncoder's default mode has KL 4.6e-04
  and llama.cpp's 3.0e-04, both picking the exact-math token 100% of the
  time; `--precise` is at KL 1e-10. The attention cache is stored in fp16
  (as llama.cpp does by default), halving its memory; `--precise` keeps it
  in fp32.
- **Accuracy is on par, and `--precise` is far closer:** the default int8
  mode is as close to exact math as llama.cpp's default (lower KL divergence
  on Qwen 0.5B and 7B, DeepSeek-Coder and GLM-4, slightly higher on Qwen
  1.5B and 3B, and the same top-1 choices or better), and `--precise` is
  ~10,000x closer than either. Where greedy text
  diverges, it is at near-ties between two tokens (logit gaps of ~0.03-0.06
  out of ~19 in the cases checked), where rounding decides.

**How it was measured:** `tools/compare_llamacpp.py` (speed via
`bench_model` and `llama-bench`, pp512 / tg128; llama.cpp b12845, CPU
backend, default settings for speed and accuracy, plus `--no-fa`/fp32-KV
"exact" settings for accuracy). For each engine: one warm-up run, then 3
runs back to back, and the best run is reported, because background
activity on a laptop only ever slows a run down. The engines run one after
the other rather than interleaved, so a model that barely fits in memory
isn't evicted by the other engine between runs. MacBook Air (M1, 2020),
16 GB, 512 GB SSD, macOS 27.2.1, Low Power Mode off, 4 threads. Raw numbers, including
every run, are in [`docs/benchmarks.json`](docs/benchmarks.json).

## Testing

> **Test machine:** all results in this README were measured on a MacBook
> Air (M1, 2020; MacBookAir10,1) with 16 GB of memory and a 512 GB SSD:
> Apple M1, 4 performance + 4 efficiency cores, macOS 27.2.1. Other machines
> will give different speeds.

Everything below is reproducible: `make test` runs the unit tests, and
`tools/verify/run.sh model.gguf` runs the model-level checks (needs Python
with `pip install gguf numpy`). "Independent reference" means code that
shares nothing with neoncoder: the `gguf` Python package (from the
llama.cpp project) for file parsing and weight decoding, and a separate
float64 NumPy implementation of the model for the forward pass.

### Unit tests (`make test`)

| What | How | Result |
|---|---|---|
| Q4_0 matmul, fp32 activations | exact double reference from the format spec, error bound derived from fp32 rounding; odd block counts, extreme values, NaN, 1-1000 rows, 1-8 tokens | 256 checks pass; worst error ~1% of the rounding bound |
| Thread pool | every worker runs exactly once per call (2000 runs x 7 pool sizes), wake-up after sleeping, create/destroy churn, 256-thread clamp; output bitwise identical for every thread count | pass; no data races under ThreadSanitizer |
| Q4_0, Q4_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K kernels (plain, shared `qxq8_common.h` tiled path, and 4-row repacked), fp32 and int8 activations | exact reference plus an error budget for activation rounding; uniform, outlier-heavy and tiny inputs; 1-17 tokens; bitwise identical for every thread count and token by token; K-quant decoding checked bit for bit against `gguf-py` on 50,000 blocks per type; fused `q8` quantization + block sums verified bitwise identical | 2,193 checks pass; int8 error vs exact ~0.4% typical, ~1-2% with outliers; fp32 path ~2e-7 |
| Model forward pass (`test_model`) | tiny synthetic qwen2 / llama / qwen3 / phi3 models (incl. Q4_1 embeddings/layers, Q2_K, Q3_K, Q4_K, Q5_K and Q6_K layers, fused QKV, LongRoPE + `attn_factor`) against an independent double-precision implementation; batched vs step/token by token vs thread counts; speculative decoding equals plain greedy; malformed-file errors (incl. invalid `phi3` shapes/LongRoPE); see [docs/phi3_validation.md](docs/phi3_validation.md) for real `Phi-4-mini` results | 199 checks pass |
| Tokenizer (`test_tokenizer`) | ids vs Hugging Face's tokenizer on thousands of strings per model, fuzzed inputs, linear-time scaling on adversarial inputs, concurrent `tok_load` under ThreadSanitizer, single-pass `tok_encode_alloc` | 109 checks pass |
| Test strength | deliberately planted bugs (dropped block, swapped nibbles, wrong rounding, missing scale, off-by-one thread split, ...) | all 15 mutants caught |
| GGUF loader | valid files with every metadata type; each malformation (bad magic/version, huge counts, duplicate keys/tensors, misaligned or out-of-file data, bad shapes); every truncation of a file; 200,000 randomly corrupted files | 94 checks pass; no out-of-bounds read under AddressSanitizer |
| HTTP server, JSON, chat, sampling (`test_server`, `tools/serve_smoke.py`) | parser unit tests, chat formatting (`--no-think`, `CHAT_PHI3`), top-k/top-p sampling, and 300,000 fuzz rounds; end-to-end: every endpoint, streamed text equals non-streamed equals CLI greedy output, stop sequences, longest-common-prefix prompt-cache reuse, `--draft` speculative serving, concurrent queued requests, every error status (400/401/403/404/405/411/413/415/431), `--api-key` Bearer auth, client disconnect mid-stream, clean shutdown; the official `openai` Python client | 142 + 75 checks pass, sanitizers clean, official client works unchanged |
| Sanitizers and platforms | AddressSanitizer, UBSan, ThreadSanitizer across unit tests and CLI; macOS (Apple Clang 21) and AArch64 Linux (GCC 11, Clang 14), with and without `SDOT` | all clean |

### Real model files

Each model was downloaded from Hugging Face, its SHA-256 checked against
the published hash, verified, and then deleted to save space.

| Model file | Architecture | Loader vs `gguf` package | Our kernels on its real weights vs `gguf` decoding | Forward pass vs float64 reference |
|---|---|---|---|---|
| Qwen2.5-Coder-0.5B-Instruct Q4_0 (Qwen, 0.43 GB) | qwen2 | 291 tensors, 26 metadata keys: identical | 16 tensors (Q4_0 + Q8_0 output): fp32 path 1.7e-7, int8 path 1.4% | precise: 1.4e-6, top-1 100%; int8: 1.9% mean, top-1 100%, top-5 98% |
| Qwen2.5-Coder-7B-Instruct Q4_0 (Qwen, 4.43 GB) | qwen2 | 339 tensors, 29 keys: identical | 16 tensors (Q4_0 + Q6_K output): fp32 path 3.0e-7, int8 path 1.2% | precise: 1.1e-6, top-1 100%; int8: 0.8% mean, top-1 100%, top-5 100% |
| DeepSeek-Coder-1.3B-Instruct Q4_0 (TheBloke, 0.78 GB) | llama | 219 tensors, 22 keys: identical | 15 Q4_0 tensors: fp32 path 1.8e-7, int8 path 1.5% | (older conversion without a tokenizer type; the Q8_0 file below was used for the model) |
| DeepSeek-Coder-1.3B-Instruct Q8_0 (mradermacher, 1.43 GB) | llama | — | — | precise: 1.0e-6, top-1 100%; int8: 1.7% mean, top-1 100% (70-token code prompt) |
| GLM-4-9B-0414 Q4_0 (bartowski, 5.48 GB) | glm4 | 523 tensors, 37 keys: identical | 14 tensors (Q4_0, Q4_1, Q6_K): fp32 path 5.6e-7, int8 path 1.3% | precise: 1.0e-6, top-1 100%; int8: 2.1% mean, top-1 100% (57-token code prompt) |
| Qwen3-0.6B Q8_0 (Qwen, 0.64 GB) | qwen3 | 310 tensors, 28 keys: identical | fp32 path 1.8e-7, int8 path 1.3% | precise: 6.9e-7, top-1 100%; int8: 3.9% mean, top-1 97% (Qwen3's activations; llama.cpp is the same) |
| Qwen3-1.7B Q8_0 (Qwen, 1.83 GB) | qwen3 | identical | — | precise: 6.5e-7, top-1 100%; int8: 2.0% mean, top-1 97% |
| Qwen3-4B Q4_K_M (Qwen, 2.50 GB; 216 Q4_K + 37 Q6_K tensors) | qwen3 | identical | — | precise: 1.0e-6, top-1 100%; int8: 1.9% mean, top-1 100% |
| Inkling 2 Mini IQ2_XXS (Xylolabs, 8.49 GB) | inkling2_loop (MoE, looped) | 744 tensors, 63 keys: identical (53 tensors use types neoncoder doesn't implement; reported as such) | 7 Q8_0/Q6_K tensors: fp32 path 2.8e-7, int8 path 1.7% | not run: architecture and tokenizer rejected with a clear message (v3 work) |

Relative errors are RMS over all outputs; "top-1" is how often our most
likely next token equals the reference's, over a 34-token code prompt.
Token-by-token evaluation through the KV cache gives bitwise the same
logits as evaluating the prompt in one batch.

Inkling's file uses tensor types newer than the released `gguf` Python
package (0.19.0), which crashes on it; neoncoder's loader opens it and
labels those tensors as unsupported. The comparison used the newer `gguf-py`
from llama.cpp's source tree.

What these checks found and fixed along the way: a Linux-only build break
(`size_t`, `-lm`), `SDOT` silently disabled by default Linux compiler
flags, a misaligned-data case in the loader (GGUF allows alignment 1),
an out-of-bounds error-message print on hostile files, and a wrong block
size for the rarely used Q8_1 type.

### Against llama.cpp

See [neoncoder vs llama.cpp](#neoncoder-vs-llamacpp) above for speed,
memory, accuracy and greedy-output comparisons on every model listed there.

### Kernel speed

MacBook Air M1 (16 GB; 4 performance + 4 efficiency cores, ~68 GB/s
memory), idle machine, Qwen2.5-7B layer shapes, 4 threads unless noted; int8 times include
quantizing the activations (`bench_q4_matmul`):

| Layer | fp32 activations | int8 activations + `SDOT` | int8, weights repacked in 4-row groups (used by the model) |
|---|---|---|---|
| 512 x 3584 (K/V projection), 1 token | 48 us | 15 us | |
| 18944 x 3584 (MLP), 1 token | 1.8 ms | 0.73 ms (~52 GB/s) | 0.71 ms (~54 GB/s) |
| 18944 x 3584 (MLP), 5 tokens (speculative verify) | | 2.6 ms | 1.19 ms |
| 18944 x 3584 (MLP), 8 tokens | 11.0 ms (8 threads) | 1.9 ms (8 threads) | 1.64 ms (~660 GFLOP/s) |

Single-token matvec on the int8 path reaches ~80% of the M1's memory
bandwidth on 4 threads, so it is limited by memory, not compute. With
repacked weights, 5 tokens cost 1.7x one token rather than 5x, which is what
makes speculative decoding pay off. Each token count from 1 to 8 has its own
compiled kernel so the accumulators stay in registers; before that, batches
of 2-7 tokens took up to 40% longer (5 tokens: 1.63 ms).

K-quants on the same 18944 x 3584 shape, 8 tokens, 4 threads: Q4_K 508 ->
742 GFLOP/s and Q6_K 305 -> 718 GFLOP/s once repacked into 4-row groups
(repacked Q4_0: 803). Single-token speed is memory-bound and about the same
for all formats (56-58 GB/s).

### Known limits found in testing

- **Memory:** the 7B model needs ~4.4 GB of free RAM to stay cached. On a
  16 GB Mac with other heavy apps (here, a Docker VM) it was evicted and
  re-read from SSD for every token (~6 s/token). Speed numbers will only be
  published from runs with enough free memory.
- **Docker on macOS** gave misleading NEON timings (NEON slower than
  scalar); Linux performance must come from real hardware.

## Roadmap

The short version is in [ROADMAP.md](ROADMAP.md); the detail and history
follow.

1. **v1 (Apple Silicon) — done.** End-to-end inference for Qwen2.5-Coder
   (0.5B-7B), Qwen3 (0.6B-4B tested), DeepSeek-Coder and GLM-4-9B, with
   reproducible benchmarks against llama.cpp on the same hardware (see
   [Status](#status)). Next for v1: Qwen3-8B, long-context benchmarks, and
   more dense architectures that fit 16 GB (Phi-4-mini; Gemma 4 and Qwen3.5
   need new attention / layer types).
2. **v2 (Linux)** — same kernels on AArch64 Linux (Raspberry Pi, Graviton),
   with packaging, now that there's something working to port. The 1.5B/3B
   models are the realistic targets for a Raspberry Pi. Other platforms
   (e.g. Android) are out of scope.
   Performance must be measured on real hardware: virtualized Linux (e.g.
   Docker on macOS) gave misleading NEON numbers in testing.
3. **v3 (bigger models)** — once the dense 7B pipeline is solid, move to
   mixture-of-experts models in two steps:
   - [Qwen3-Coder-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct)
     (30B total / 3.3B active, Apache 2.0) — a standard MoE; at 4 bits it is
     ~17-18 GB, so on a 16 GB machine it needs a 3-bit file or partial
     offload while expert routing is built and validated.
   - [Inkling 2 Mini](https://huggingface.co/Xylolabs/Inkling-2-Mini-GGUF)
     (26B, MoE + looped-transformer architecture) on bigger machines.

   This needs real new work, not just a config change: MoE expert
   routing/dispatch in the forward pass, and memory/offload handling for
   weights that no longer fit in one machine's unified memory the way the 7B
   dense model does. The loader and matmul kernel are being kept
   model-size-agnostic now so that work is additive later rather than a
   rewrite.

## Building

```sh
make                 # builds neoncoder, tests, benchmarks and tools
make test            # kernels, thread pool, GGUF loader, tokenizer, server
./neoncoder -m models/qwen2.5-coder-0.5b-q4_0/model.gguf -p "def fibonacci(n):"
./neoncoder -m model.gguf --chat -p "Write a C function that reverses a string"
./gguf_inspect model.gguf [--tensors] [--summary]   # metadata, tensor types, summary and support check
make run             # kernel benchmarks
```

`./neoncoder` with no arguments lists its options (`-f`, `-n`, `-t`, `-c`,
`--chat`, `--system`, `--no-think`, `--repl`, `--temp`, `--top-k`, `--top-p`, `--seed`, `--precise`,
`--ids`, `--draft`, `--draft-n`, `--draft-p`); `./neoncoder --version` shows
the build (compiler, `SDOT` on/off).

### Speculative decoding

```sh
./neoncoder -m models/qwen2.5-coder-7b-q4_0/model.gguf \
  --draft models/qwen2.5-coder-0.5b-q4_0/model.gguf --draft-n 4 \
  --chat -p "Write a C function that reverses a singly linked list"
```

The draft must be a smaller model with the same vocabulary (e.g. another
size of the same family); it's checked at load. `--draft-n` is the most
tokens proposed per step; the draft stops early when its top token's
probability is below `--draft-p` (default 0.7, `0` always proposes
`--draft-n`). `bench_spec target.gguf draft.gguf` compares settings with
both models loaded once. Greedy decoding only
(`--temp 0`, the default); the output is exactly what the target alone would
produce, and the last line reports how many drafted tokens were accepted.

### Ask questions about a repository (offline)

`tools/ask_repo.sh` packs a repository's text files into one prompt and asks
neoncoder about it; nothing leaves the machine:

```sh
tools/ask_repo.sh -m models/qwen2.5-coder-7b-q4_0/model.gguf -d ~/code/myproject \
  -i 'src/*' -i '*.md' -c 16384 "Where is the config file parsed, and what happens on a bad value?"
```

It uses `git ls-files` (or `find` outside git), skips binary, lock and
generated files and files over 64 KB, and adds files smallest first until
the context (`-c`, default 16384 tokens) is full, saying how many it left
out. `-i` keeps only matching paths (repeatable); `--dry-run` prints the
prompt instead of running it; `--draft` enables speculative decoding.
Memory grows with the context: the 7B needs about 4.2 GB for weights plus
~0.06 MB per token of context (~0.9 GB at 16K tokens; the cache is fp16,
or fp32 with `--precise`).

### Local API server

```sh
./neoncoder serve -m models/qwen2.5-coder-7b-q4_0/model.gguf --port 8080
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Write a hello world in C"}]}'
```

Any OpenAI-compatible client works with base URL `http://127.0.0.1:8080/v1`
(pass `--api-key KEY` to require `Authorization: Bearer KEY`; otherwise the API
key is ignored). Incoming connections are queued in a bounded FIFO (returning
`503` when full) and processed sequentially by a worker thread. Greedy requests
(`temperature: 0`) also support speculative decoding via `--draft`, `--draft-n`,
and `--draft-p`. Qwen3 thinking can be
disabled by default with `--no-think` or per request via `enable_thinking` /
`chat_template_kwargs.enable_thinking`. It binds to 127.0.0.1 by default and
rejects requests whose `Host` isn't local, so a web page can't talk to it;
only use `--host 0.0.0.0` on a trusted network (ideally with `--api-key`).
Tool calling, `n > 1`, `best_of > 1`, non-zero penalties, `logit_bias`,
`suffix`, `echo`, and `logprobs` aren't supported and return 400.

See [docs/integrations.md](docs/integrations.md) for Aider, Continue, Open WebUI, n8n, Dify, and OpenAI SDK setup, and [docs/GLOSSARY.md](docs/GLOSSARY.md) for terminology.

Models are not included. Qwen publishes GGUF builds on Hugging Face (no
account needed), e.g. `qwen2.5-coder-7b-instruct-q4_0.gguf` from
[Qwen/Qwen2.5-Coder-7B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF)
or `Qwen3-4B-Q4_K_M.gguf` from
[Qwen/Qwen3-4B-GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF); put them
under `models/`, which is git-ignored.

### Linux (AArch64)

Needs only a C11 compiler and make (e.g. `sudo apt install build-essential`
or `clang make`); no other dependencies. Tested with GCC 11 and Clang 14.

Builds target the host CPU (`-mcpu=native`) so `SDOT` is used where it
exists. If the compiler can't detect the CPU, set it explicitly, e.g.
`make ARCH=-march=armv8.2-a+dotprod` (Graviton2+, Raspberry Pi 5) or
`make ARCH=-mcpu=cortex-a72` (Raspberry Pi 4, no `SDOT`). `make test` prints
which integer kernel was built.

## Contributing

Contributions are welcome: benchmarks from your machine, new models,
kernels, tests and docs. Start with [GOOD_FIRST_ISSUES.md](GOOD_FIRST_ISSUES.md)
(17 concrete tasks, easy to advanced) and [CONTRIBUTING.md](CONTRIBUTING.md)
(setup, how to verify a change, project rules). The plan is in
[ROADMAP.md](ROADMAP.md). Please follow the [code of conduct](CODE_OF_CONDUCT.md),
and report security problems privately ([SECURITY.md](SECURITY.md)).

## License

MIT — see [LICENSE](LICENSE).
