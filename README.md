# neoncoder

A zero-dependency, hand-tuned NEON inference engine for running coding-capable
LLMs efficiently on AArch64 CPUs — Apple Silicon, ARM Linux (Raspberry Pi,
servers), AWS Graviton, and Android.

## Why this exists

[llama.cpp](https://github.com/ggml-org/llama.cpp) already has a mature,
heavily-optimized NEON backend built by a large community over years. This
project doesn't try to beat that broadly — it makes one narrow, honest claim:
**hand-written NEON kernels, zero runtime dependencies, benchmarked head to
head against llama.cpp on a real coding model**, in the spirit of
[llm.asm](https://github.com/alesha-pro/llm.asm) (a 24 KB bare-metal OS that
runs Qwen3-0.6B inference in hand-written x86-64 assembly).

NEON is the same instruction set across Apple Silicon, Android, Graviton, and
ARM Linux — AArch64's SIMD ISA doesn't change per vendor. So the kernels are
written once; only the build/OS integration differs per target.

## Target model

[Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct)
(Apache 2.0) — chosen because it's a real, widely-benchmarked coding model,
not a toy, so any performance claim here is checkable against public numbers.

## Status

**v0 — kernel bring-up.** Starting from the bottom: the quantized dot-product
kernel that every matmul in the model reduces to. Nothing model-level works
yet.

- [x] 4-bit block-quantized dot product: scalar reference + NEON intrinsics,
      with a correctness check and throughput benchmark
      (`bench/bench_matmul.c`)
- [ ] Full quantized matmul (tiled, multi-threaded) built on the dot kernel
- [ ] Model loader (GGUF-compatible quantized weights)
- [ ] Transformer forward pass (attention, MLP, KV cache) on top of the
      matmul kernel
- [ ] Tokenizer
- [ ] End-to-end generation benchmark vs. llama.cpp on Qwen2.5-Coder-7B,
      same quantization, same machine
- [ ] Linux / Graviton build target
- [ ] Android build target

## Roadmap

1. **v1 (Apple Silicon)** — working end-to-end inference for
   Qwen2.5-Coder-7B-Instruct, quantized to fit 16 GB unified memory, with
   reproducible benchmarks against llama.cpp on the same hardware. This is
   the artifact worth sharing publicly.
2. **v2 (cross-platform)** — same kernels, add Linux/Graviton and Android
   build targets and packaging, now that there's something working to port.
3. **v3 (bigger models)** — once the dense 7B pipeline is solid, test
   against larger models on bigger machines, e.g.
   [Inkling 2 Mini](https://huggingface.co/Xylolabs/Inkling-2-Mini-GGUF)
   (26B, MoE + looped-transformer architecture). This needs real new work,
   not just a config change: MoE expert routing/dispatch in the forward
   pass, and memory/offload handling for weights that no longer fit in one
   machine's unified memory the way the 7B dense model does. The loader and
   matmul kernel are being kept model-size-agnostic now so that work is
   additive later rather than a rewrite.

## Building

```sh
make run
```

Builds and runs `bench_matmul`, which checks the NEON kernel against the
scalar reference for correctness and reports throughput for both.

## License

MIT — see [LICENSE](LICENSE).
