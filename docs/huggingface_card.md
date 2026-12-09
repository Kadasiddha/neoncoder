---
license: mit
tags:
- gguf
- inference
- arm64
- neon
- apple-silicon
- code
---

# Qwen2.5-Coder, Qwen3, DeepSeek-Coder and GLM-4 on neoncoder

[neoncoder](https://github.com/Kadasiddha/neoncoder) is a small,
dependency-free C inference engine with hand-written ARM NEON kernels for
macOS (Apple Silicon) and AArch64 Linux. This page shows how Qwen's official
**Qwen2.5-Coder-Instruct GGUF** files (plus Qwen3-0.6B/1.7B,
DeepSeek-Coder-1.3B-Instruct and GLM-4-9B-0414) run on it, measured side by side with llama.cpp on the same
machine.

This repository contains no model weights. Download the GGUF files from the
models' own repositories, for example
[Qwen/Qwen2.5-Coder-7B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF)
(`qwen2.5-coder-7b-instruct-q4_0.gguf`). Each model keeps its own license
(check its model page); the MIT license here covers neoncoder's code only.

## Run it

```sh
git clone https://github.com/Kadasiddha/neoncoder && cd neoncoder && make
./neoncoder -m qwen2.5-coder-7b-instruct-q4_0.gguf --chat -p "Write a C function that reverses a string"
./neoncoder serve -m qwen2.5-coder-7b-instruct-q4_0.gguf    # OpenAI-compatible API on 127.0.0.1:8080
```

## Advantages over llama.cpp

Measured on a MacBook Air M1, 16 GB (details below):

- **Half the memory:** peak RSS is 43-57% of llama.cpp's (7B: 4.15 GB vs
  8.72 GB), because the weights are memory-mapped and repacked in place.
- **Faster start-up:** 7B loads in 0.69 s vs 1.64 s.
- **Exact mode:** `--precise` matches a float64 reference ~10,000x more
  closely than either engine's default path.
- **Faster on Q8_0:** DeepSeek-Coder-1.3B runs at 113% (prompt) and 102%
  (generation) of llama.cpp's speed.
- **Speculative decoding:** with a 0.5B draft the 7B runs 1.7-1.8x faster on
  code, on par with llama.cpp's own (ahead on 2 of 4 prompts).
- **Tiny and dependency-free:** ~7,000 lines of C11, `make` in ~3 s, a
  0.2 MB binary, no libraries beyond libc.

llama.cpp remains the better choice for GPU acceleration, wider model and
quantization support, and the fastest prompt processing on Q4_0 models.

## neoncoder vs llama.cpp

> Measured on a **MacBook Air (M1, 2020), 16 GB memory, 512 GB SSD**,
> macOS 27.2.1, Low Power Mode off, 4 threads for both engines; llama.cpp b12845 (CPU
> backend). Other machines will give different numbers.

![Tokens per second by model](https://raw.githubusercontent.com/Kadasiddha/neoncoder/main/docs/images/tokens_per_model_light.svg)

![Tokens per second vs model size](https://raw.githubusercontent.com/Kadasiddha/neoncoder/main/docs/images/tokens_vs_size_light.svg)

**Speed, load time and memory** (percentages are neoncoder as a share of llama.cpp):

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
near-ties. Qwen3-4B/8B use Q4_K_M files: the Q4_K/Q5_K kernels are in and
tested, the real-model comparison is still to come.


**Accuracy** (logits for a 34-token code prompt vs an exact float64
computation of the same quantized model; greedy text compared token by token
on 5 prompts):

| Model | neoncoder default: error / KL mean / top-1 | neoncoder `--precise`: error / KL mean | llama.cpp default: error / KL mean / top-1 | llama.cpp exact: error / KL mean | Same next token as llama.cpp | Greedy text identical to llama.cpp |
|---|---|---|---|---|---|---|
| Qwen2.5-Coder-0.5B | 1.9% / 1.5e-03 / 100% | 0.00009% / 5e-12 | 2.1% / 2.8e-03 / 100% | 1.6% / 1.3e-03 | 100% | 3 of 5 prompts fully; 341 of 546 tokens |
| Qwen2.5-Coder-1.5B | 1.3% / 1.2e-03 / 100% | 0.00007% / 5e-12 | 1.6% / 6.8e-04 / 100% | 1.6% / 1.1e-03 | 100% | 4 of 5 prompts fully; 393 of 494 tokens |
| Qwen2.5-Coder-3B | 3.3% / 2.1e-03 / 100% | 0.00010% / 3e-12 | 3.3% / 1.7e-03 / 97% | 3.3% / 1.9e-03 | 97% | 3 of 5 prompts fully; 419 of 495 tokens |
| Qwen2.5-Coder-7B | 1.1% / 8.7e-05 / 100% | 0.00006% / 9e-13 | 1.6% / 2.2e-04 / 100% | 1.6% / 1.8e-04 | 100% | 3 of 5 prompts fully; 361 of 507 tokens |
| DeepSeek-Coder-1.3B | 1.7% / 8.5e-05 / 100% | 0.00010% / 4e-13 | 2.4% / 1.0e-04 / 100% | 2.5% / 8.0e-05 | 100% | 4 of 5 prompts fully; 432 of 521 tokens |
| GLM-4-9B-0414 | 2.1% / 8.5e-05 / 100% | 0.00010% / 2e-13 | 2.8% / 1.2e-04 / 100% | 2.8% / 1.6e-04 | 100% | 3 of 5 prompts fully; 413 of 552 tokens |


- Generation speed is 92-103% of llama.cpp; prompt processing is
  80-113%. llama.cpp's batched kernels are still faster on most models.
- Speculative decoding (`--draft` with the 0.5B model) makes the 7B generate
  1.7-1.8x faster on code and 1.25x on prose, with output identical to plain
  greedy. Against llama.cpp's own speculative decoding, run the same way,
  neoncoder is ahead on 2 of 4 prompts, even on 1 and 5% behind on 1.
- neoncoder memory-maps the file and repacks the int8 matrices in place at
  start-up (load time includes this), keeping one copy of the weights:
  peak memory is 43-57% of llama.cpp's (e.g. 4.15 GB vs 8.72 GB for the 7B); load 0.09-2.04 s vs llama.cpp's 0.28-4.23 s.
- Accuracy is on par with llama.cpp in the default int8 mode, also on long
  prompts (2,686 tokens: KL 4.6e-04 vs llama.cpp's 3.0e-04, both 100% top-1
  vs exact math); `--precise` keeps activations and the attention cache in
  fp32 and is ~10,000x closer to exact math. The default mode stores the
  attention cache in fp16, halving its memory at long context.

Method, raw numbers (every run) and the scripts to reproduce them are in the
[GitHub repository](https://github.com/Kadasiddha/neoncoder#neoncoder-vs-llamacpp).
