# neoncoder

![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Language: C](https://img.shields.io/badge/language-C11-blue.svg)
![SIMD: NEON](https://img.shields.io/badge/SIMD-ARM%20NEON-informational.svg)
![Platform: AArch64](https://img.shields.io/badge/platform-AArch64-lightgrey.svg)

A zero-dependency, hand-tuned NEON inference engine for running coding-capable
LLMs efficiently on AArch64 CPUs, targeting macOS on Apple Silicon and
AArch64 Linux (Raspberry Pi, ARM servers, AWS Graviton).

**Suggested GitHub topics** (set under repo Settings → Topics once pushed):
`neon` `arm64` `aarch64` `simd` `llm-inference` `quantization` `c`
`apple-silicon` `edge-ai` `zero-dependency`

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

## Target model

[Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct)
(Apache 2.0) — chosen because it's a real, widely-benchmarked coding model,
not a toy, so any performance claim here is checkable against public numbers.

## Status

**v1 — runs Qwen2.5-Coder (0.5B-7B), DeepSeek-Coder and GLM-4-9B end to
end, measured against llama.cpp.** Kernels, thread pool, GGUF loader, the
qwen2, llama and glm4 forward passes, tokenizer, CLI and the local API
server work and are checked against independent references (see
[Testing](#testing) and [neoncoder vs llama.cpp](#neoncoder-vs-llamacpp)).

- [x] Quantized kernels, NEON with plain-C references, multi-threaded:
      Q4_0, Q4_1, Q8_0 and Q6_K weights, each with fp32 or int8 activations
      (`SDOT`, with a fallback for CPUs without it).
      Weight blocks are byte-compatible with GGUF, so weights are used in
      place from the memory-mapped file.
- [x] Persistent thread pool (`src/pool.c`): workers spin briefly between
      calls and then sleep; rows are handed out dynamically so slower
      efficiency cores don't hold up the rest.
- [x] GGUF loader (`src/gguf.c`): bounds-checks every length, count and
      offset, so malformed files fail with a message instead of reading out
      of bounds. `gguf_inspect` prints a file's contents.
- [x] Forward pass (`src/model.c`) for the qwen2, llama and glm4
      architectures: embedding, RMSNorm, attention with RoPE (NEOX or
      adjacent-pair style, full or partial rotation, linear position
      scaling), grouped-query heads and a KV cache, SwiGLU MLP (separate or
      fused gate/up), GLM-4's post-attention and post-MLP norms, output
      projection; batched prompt processing; `--precise` mode keeps fp32
      activations everywhere.
- [x] Tokenizer (`src/tokenizer.c`): byte-level BPE with the Qwen2 (NFC +
      regex split), DeepSeek-Coder (split chain, no normalization) and GLM-4
      (regex split, `ignore_merges`) pre-tokenizers, written from scratch;
      token ids identical to Hugging Face's tokenizer on every comparable
      test string (6,285 for Qwen, 6,495 for DeepSeek, 6,579 for GLM-4: code,
      Unicode, chat templates, random text)
- [x] Generation loop and CLI: `neoncoder -m model.gguf -p "..."`, greedy or
      temperature / top-k / top-p sampling, `--chat` with each model's own
      chat format (ChatML for Qwen, DeepSeek's instruction format, GLM-4's
      `[gMASK]<sop>` format; rendering identical to Hugging Face's
      `apply_chat_template`)
- [x] Output compared with llama.cpp on the same model and tokens:
      identical next-token choices and matching greedy text (see
      [Against llama.cpp](#against-llamacpp))
- [x] Speed, memory and accuracy compared with llama.cpp on Qwen2.5-Coder
      0.5B, 1.5B, 3B and 7B, DeepSeek-Coder-1.3B and GLM-4-9B (see
      [neoncoder vs llama.cpp](#neoncoder-vs-llamacpp))
- [x] LLaMA architecture (DeepSeek-Coder and other llama-family models with
      the supported tokenizers)
- [x] GLM-4 architecture (GLM-4-9B-0414, MIT license): partial-rotary
      attention, post-norms, fused gate/up, Q4_1 weights
- [x] `neoncoder serve`: OpenAI-compatible local HTTP API (`/v1/chat/completions`,
      `/v1/completions`, `/v1/models`, streaming), so coding tools that speak
      the OpenAI API (Aider, Continue, OpenAI SDKs, Claude Code via a proxy
      such as FCC) can use neoncoder as a local backend
- [ ] Linux performance on real hardware (Raspberry Pi / Graviton)

## neoncoder vs llama.cpp

> **Test machine:** MacBook Air (M1, 2020; MacBookAir10,1), 16 GB memory,
> 512 GB SSD, macOS 27.2.1, on AC power. Both engines use 4 threads (the
> M1's performance cores). Other machines will give different numbers.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/tokens_per_model_dark.svg">
  <img alt="Bar chart: tokens per second for prompt processing and generation, neoncoder vs llama.cpp, Qwen2.5-Coder 0.5B to 7B" src="docs/images/tokens_per_model_light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/tokens_vs_size_dark.svg">
  <img alt="Line chart: tokens per second versus model size, neoncoder vs llama.cpp" src="docs/images/tokens_vs_size_light.svg">
</picture>

**Speed, load time and memory** (Qwen's official Q4_0 GGUF files;
mradermacher's Q8_0 conversion of DeepSeek-Coder-1.3B-Instruct, under the
DeepSeek license; bartowski's Q4_0 conversion of GLM-4-9B-0414, MIT;
percentages are neoncoder as a share of llama.cpp):

| Model | Quant | File | Prompt pp512, tok/s<br>neoncoder / llama.cpp | Generation tg128, tok/s<br>neoncoder / llama.cpp | Load time<br>neoncoder / llama.cpp | Peak memory<br>neoncoder / llama.cpp |
|---|---|---|---|---|---|---|
| Qwen2.5-Coder-0.5B | Q4_0 | 0.43 GB | 499 / 953 (52%) | 132.2 / 151.8 (87%) | 0.03 s / 0.29 s | 0.38 GB / 0.83 GB |
| Qwen2.5-Coder-1.5B | Q4_0 | 1.07 GB | 164 / 295 (56%) | 51.0 / 58.8 (87%) | 0.03 s / 0.46 s | 0.96 GB / 2.05 GB |
| Qwen2.5-Coder-3B | Q4_0 | 2.00 GB | 74 / 145 (51%) | 26.6 / 30.3 (88%) | 0.05 s / 0.87 s | 1.85 GB / 3.87 GB |
| Qwen2.5-Coder-7B | Q4_0 | 4.43 GB | 28 / 66 (42%) | 12.9 / 13.8 (94%) | 0.05 s / 3.16 s | 4.15 GB / 8.26 GB |
| DeepSeek-Coder-1.3B | Q8_0 | 1.43 GB | 182 / 309 (59%) | 38.7 / 38.5 (100%) | 0.01 s / 1.50 s | 1.38 GB / 3.14 GB |
| GLM-4-9B-0414 ¹ | Q4_0 | 5.48 GB | 21 / 40 (52%) | 9.5 / 10.8 (88%) | 0.06 s / 4.41 s | 5.17 GB / 9.43 GB |

¹ GLM-4-9B: the engines were measured back to back after a warm-up rather than alternated, because alternating evicted the 5.5 GB model from memory on this 16 GB machine (llama.cpp peaks at 9.4 GB on it).

**Accuracy** — logits for a 34-token code prompt compared with an exact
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


**What this shows**

- **Generation speed is close:** 87-94% of llama.cpp on Qwen (closest on the
  7B, the main target), 88% on GLM-4-9B, and on par on DeepSeek-Coder (Q8_0).
- **Prompt processing is about half as fast** (42-59%). This is the main
  remaining gap: llama.cpp's batched matrix kernels are more heavily tuned.
- **Startup and memory:** neoncoder memory-maps the weights and uses them in
  place, so it loads in ~0.05 s and uses about half the memory (on the 7B:
  0.05 s vs 3.2 s, 4.2 GB vs 8.3 GB peak; on GLM-4-9B: 5.2 GB vs 9.4 GB,
  which is the difference between fitting comfortably on a 16 GB Mac or not).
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
"exact" settings for accuracy). The two engines were alternated 3-6 times
per model and each engine's best run is reported, because background
activity on a laptop only ever slows a run down. Raw numbers, including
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
| Q4_0, Q8_0, Q6_K kernels, fp32 and int8 activations | exact reference plus an error budget for activation rounding; uniform, outlier-heavy and tiny inputs | 156 checks pass; int8 error vs exact ~0.4% typical, ~1.2% with outliers; fp32 path ~2e-7 |
| Test strength | deliberately planted bugs (dropped block, swapped nibbles, wrong rounding, missing scale, off-by-one thread split, ...) | all 15 mutants caught |
| GGUF loader | valid files with every metadata type; each malformation (bad magic/version, huge counts, duplicate keys/tensors, misaligned or out-of-file data, bad shapes); every truncation of a file; 200,000 randomly corrupted files | 94 checks pass; no out-of-bounds read under AddressSanitizer |
| HTTP server and JSON (`test_server`, `tools/serve_smoke.py`) | parser unit tests and 300,000 fuzz rounds; end-to-end: every endpoint, streamed text equals non-streamed equals CLI greedy output, stop sequences, prompt-cache reuse, every error status (400/403/404/405/411/413/415/431), client disconnect mid-stream, clean shutdown; the official `openai` Python client | 108 + 38 checks pass, sanitizers clean, official client works unchanged |
| Sanitizers and platforms | AddressSanitizer, UBSan, ThreadSanitizer; macOS (Apple Clang 21) and AArch64 Linux (GCC 11, Clang 14), with and without `SDOT` | all clean |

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
memory, accuracy and greedy-output comparisons on four model sizes.

### Kernel speed

MacBook Air M1 (16 GB; 4 performance + 4 efficiency cores, ~68 GB/s
memory), idle machine, Qwen2.5-7B layer shapes, best thread count; int8 times include
quantizing the activations (`bench_q4_matmul`):

| Layer | fp32 activations | int8 activations + `SDOT` |
|---|---|---|
| 512 x 3584 (K/V projection), 1 token | 44 us | 14 us |
| 18944 x 3584 (MLP), 1 token | 1.4 ms | 0.71-0.74 ms (~52 GB/s) |
| 18944 x 3584 (MLP), 8 tokens | 10.5 ms | 3.2 ms (~335 GFLOP/s) |

Single-token matvec on the int8 path reaches ~75-80% of the M1's memory
bandwidth on 4 threads, so it is now limited by memory, not compute.

### Known limits found in testing

- **Memory:** the 7B model needs ~4.4 GB of free RAM to stay cached. On a
  16 GB Mac with other heavy apps (here, a Docker VM) it was evicted and
  re-read from SSD for every token (~6 s/token). Speed numbers will only be
  published from runs with enough free memory.
- **Docker on macOS** gave misleading NEON timings (NEON slower than
  scalar); Linux performance must come from real hardware.

## Roadmap

1. **v1 (Apple Silicon)** — working end-to-end inference for
   Qwen2.5-Coder-7B-Instruct, quantized to fit 16 GB unified memory, with
   reproducible benchmarks against llama.cpp on the same hardware. This is
   the artifact worth sharing publicly. The smaller
   [Qwen2.5-Coder-1.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct)
   and [3B](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct) siblings
   (same architecture and tokenizer) serve as faster bring-up targets while
   the forward pass is being debugged.
2. **v2 (Linux)** — same kernels on AArch64 Linux (Raspberry Pi, Graviton),
   with packaging, now that there's something working to port. The 1.5B/3B
   models are the realistic targets for a Raspberry Pi. Other platforms
   (e.g. Android) are out of scope.
   Performance must be measured on real hardware: virtualized Linux (e.g.
   Docker on macOS) gave misleading NEON numbers in testing.
3. **v3 (bigger models)** — once the dense 7B pipeline is solid, move to
   mixture-of-experts models in two steps:
   - [Qwen3-Coder-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct)
     (30B total / 3.3B active, Apache 2.0) — a standard MoE that still fits
     in roughly 16 GB when 4-bit quantized, so expert routing can be built
     and validated on the same machine as v1.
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
./gguf_inspect model.gguf [--tensors]   # metadata, tensor types and sizes
make run             # kernel benchmarks
```

`./neoncoder` with no arguments lists its options (`-n`, `-t`, `-c`,
`--temp`, `--top-k`, `--top-p`, `--seed`, `--precise`, `--ids`);
`./neoncoder --version` shows the build (compiler, `SDOT` on/off).

### Local API server

```sh
./neoncoder serve -m models/qwen2.5-coder-7b-q4_0/model.gguf --port 8080
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Write a hello world in C"}]}'
```

Any OpenAI-compatible client works with base URL `http://127.0.0.1:8080/v1`
(the API key is ignored). Requests are served one at a time. It binds to
127.0.0.1 by default and rejects requests whose `Host` isn't local, so a web
page can't talk to it; only use `--host 0.0.0.0` on a trusted network.
Tool calling, `n > 1` and logprobs aren't supported yet and return 400.

Models are not included. Qwen publishes GGUF builds on Hugging Face (no
account needed), e.g. `qwen2.5-coder-7b-instruct-q4_0.gguf` from
[Qwen/Qwen2.5-Coder-7B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF);
put them under `models/`, which is git-ignored.

### Linux (AArch64)

Needs only a C11 compiler and make (e.g. `sudo apt install build-essential`
or `clang make`); no other dependencies. Tested with GCC 11 and Clang 14.

Builds target the host CPU (`-mcpu=native`) so `SDOT` is used where it
exists. If the compiler can't detect the CPU, set it explicitly, e.g.
`make ARCH=-march=armv8.2-a+dotprod` (Graviton2+, Raspberry Pi 5) or
`make ARCH=-mcpu=cortex-a72` (Raspberry Pi 4, no `SDOT`). `make test` prints
which integer kernel was built.

## License

MIT — see [LICENSE](LICENSE).
