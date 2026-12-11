# Roadmap

Where neoncoder is going, in priority order. Detailed status lives in
[README.md](README.md#status); concrete starter tasks in
[GOOD_FIRST_ISSUES.md](GOOD_FIRST_ISSUES.md).

## Done (v1.1)

- Runs Qwen2.5-Coder (0.5B-7B), Qwen3 (0.6B-4B tested), DeepSeek-Coder and
  GLM-4-9B on Apple Silicon and AArch64 Linux, with no dependencies.
- Weights: Q4_0, Q4_1, Q8_0, Q4_K, Q5_K, Q6_K. Repacked 4-row int8 kernels
  for Q4_0, Q8_0, Q4_K and Q6_K.
- Speculative decoding with output identical to plain greedy; fp16
  attention cache; `--precise` mode that matches exact math to ~1e-12 KL.
- OpenAI-compatible local server; offline repository Q&A (`tools/ask_repo.sh`).
- Benchmarked against llama.cpp: generation 92-103%, about half the memory,
  2-7x faster load, accuracy on par or better.

## Next (v1.2): dense models people actually use

- Qwen3-8B (Q4_K_M) tested and published.
- Long-context benchmarks vs llama.cpp (depth 2,048-16,384), including the 7B.
- Repacked Q5_K; Q3_K and Q2_K so larger models fit in 8-16 GB.
- Phi-4-mini (phi3 architecture).
- `--no-think` for Qwen3; integration guides for Continue, Aider, n8n.

## Then (v2): Linux on real hardware

- Measured numbers and build notes for Raspberry Pi 4/5, AWS Graviton and
  Ampere; packaging (Homebrew formula, Debian package).

## Later (v3): bigger and newer architectures

- Mixture-of-experts routing (needed for Qwen4-35B-A3B, Qwen3-Coder-30B-A3B
  and similar), with memory handling for models larger than RAM.
- Linear-attention / hybrid layers (Qwen3.5, Qwen4) and sliding-window
  attention (Gemma 4).
- A dense Qwen4 model as soon as one is released.

## Not planned

x86, Windows, GPU backends and Android are out of scope: the point of the
project is hand-written NEON on 64-bit ARM CPUs.
