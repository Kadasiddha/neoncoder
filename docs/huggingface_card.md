---
license: mit
base_model:
- Qwen/Qwen2.5-Coder-0.5B-Instruct
- Qwen/Qwen2.5-Coder-1.5B-Instruct
- Qwen/Qwen2.5-Coder-3B-Instruct
- Qwen/Qwen2.5-Coder-7B-Instruct
- deepseek-ai/deepseek-coder-1.3b-instruct
- zai-org/GLM-4-9B-0414
tags:
- gguf
- inference
- arm64
- neon
- apple-silicon
- code
---

# Qwen2.5-Coder, DeepSeek-Coder and GLM-4 on neoncoder

[neoncoder](https://github.com/Kadasiddha/neoncoder) is a small,
dependency-free C inference engine with hand-written ARM NEON kernels for
macOS (Apple Silicon) and AArch64 Linux. This page shows how Qwen's official
**Qwen2.5-Coder-Instruct GGUF** files (plus DeepSeek-Coder-1.3B-Instruct and
GLM-4-9B-0414) run on it, measured side by side with llama.cpp on the same
machine.

This repository contains no model weights. Download the GGUF files from
Qwen's own repositories (Apache 2.0), for example
[Qwen/Qwen2.5-Coder-7B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF)
(`qwen2.5-coder-7b-instruct-q4_0.gguf`).

## Run it

```sh
git clone https://github.com/Kadasiddha/neoncoder && cd neoncoder && make
./neoncoder -m qwen2.5-coder-7b-instruct-q4_0.gguf --chat -p "Write a C function that reverses a string"
./neoncoder serve -m qwen2.5-coder-7b-instruct-q4_0.gguf    # OpenAI-compatible API on 127.0.0.1:8080
```

## neoncoder vs llama.cpp

> Measured on a **MacBook Air (M1, 2020), 16 GB memory, 512 GB SSD**,
> macOS 27.2.1, AC power, 4 threads for both engines; llama.cpp b12845 (CPU
> backend). Other machines will give different numbers.

![Tokens per second by model](https://raw.githubusercontent.com/Kadasiddha/neoncoder/main/docs/images/tokens_per_model_light.svg)

![Tokens per second vs model size](https://raw.githubusercontent.com/Kadasiddha/neoncoder/main/docs/images/tokens_vs_size_light.svg)

**Speed, load time and memory** (percentages are neoncoder as a share of llama.cpp):

| Model | Quant | File | Prompt pp512, tok/s<br>neoncoder / llama.cpp | Generation tg128, tok/s<br>neoncoder / llama.cpp | Load time<br>neoncoder / llama.cpp | Peak memory<br>neoncoder / llama.cpp |
|---|---|---|---|---|---|---|
| Qwen2.5-Coder-0.5B | Q4_0 | 0.43 GB | 499 / 953 (52%) | 132.2 / 151.8 (87%) | 0.03 s / 0.29 s | 0.38 GB / 0.83 GB |
| Qwen2.5-Coder-1.5B | Q4_0 | 1.07 GB | 164 / 295 (56%) | 51.0 / 58.8 (87%) | 0.03 s / 0.46 s | 0.96 GB / 2.05 GB |
| Qwen2.5-Coder-3B | Q4_0 | 2.00 GB | 74 / 145 (51%) | 26.6 / 30.3 (88%) | 0.05 s / 0.87 s | 1.85 GB / 3.87 GB |
| Qwen2.5-Coder-7B | Q4_0 | 4.43 GB | 28 / 66 (42%) | 12.9 / 13.8 (94%) | 0.05 s / 3.16 s | 4.15 GB / 8.26 GB |
| DeepSeek-Coder-1.3B | Q8_0 | 1.43 GB | 182 / 309 (59%) | 38.7 / 38.5 (100%) | 0.01 s / 1.50 s | 1.38 GB / 3.14 GB |
| GLM-4-9B-0414 ¹ | Q4_0 | 5.48 GB | 21 / 40 (52%) | 9.5 / 10.8 (88%) | 0.06 s / 4.41 s | 5.17 GB / 9.43 GB |

¹ GLM-4-9B: the engines were measured back to back after a warm-up rather than alternated, because alternating evicted the 5.5 GB model from memory on this 16 GB machine (llama.cpp peaks at 9.4 GB on it).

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


- Generation speed is 87-94% of llama.cpp on Qwen (closest on the 7B), 88% on
  GLM-4-9B and on par on DeepSeek-Coder; prompt processing is about half as
  fast.
- neoncoder loads in ~0.05 s and uses about half the memory, because it uses
  the memory-mapped weights in place.
- Accuracy is on par with llama.cpp in the default int8 mode; `--precise`
  keeps activations in fp32 and is ~10,000x closer to exact math.

Method, raw numbers (every run) and the scripts to reproduce them are in the
[GitHub repository](https://github.com/Kadasiddha/neoncoder#neoncoder-vs-llamacpp).
