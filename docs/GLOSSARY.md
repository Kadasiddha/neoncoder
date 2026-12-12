# Glossary

Plain-language explanations of the technical terms used in `README.md` and the `neoncoder` documentation.

## File Formats & Quantization

- **GGUF (GGML Universal File):** A single-file binary format for storing LLM weights, architecture metadata, and tokenizer data. `neoncoder` memory-maps GGUF files directly so weights are loaded with minimal overhead.
- **Q4_0 / Q4_1 / Q8_0:** Legacy block-quantized weight formats:
  - **Q4_0:** 4-bit symmetric quantization (32 weights per block with one fp16 scale). Smallest legacy format, fast, slight accuracy loss.
  - **Q4_1:** 4-bit asymmetric quantization (32 weights per block with one fp16 scale and one fp16 minimum). Slightly larger and more accurate than Q4_0.
  - **Q8_0:** 8-bit symmetric quantization (32 weights per block with one fp16 scale). Nearly lossless compared to fp16, roughly twice the size of Q4_0.
- **Q2_K – Q6_K (K-quants):** Newer super-block quantization formats (256 weights per super-block with nested scales) that allocate bits more efficiently than legacy formats:
  - **Q2_K / Q3_K:** 2-bit and 3-bit K-quants for extreme compression.
  - **Q4_K / Q5_K / Q6_K:** 4-bit, 5-bit, and 6-bit K-quants. `Q4_K_M` and `Q5_K_M` are commonly recommended for coding models because they balance size, speed, and accuracy well.

## Memory & Caching

- **KV cache (Key-Value cache):** Memory that stores the attention keys and values of previously processed tokens so the model does not have to recompute them for every new token generated.
- **fp16 vs fp32 cache:**
  - **fp16 KV cache (default):** Stores cached keys and values in 16-bit half-precision floats, cutting KV cache memory in half.
  - **fp32 KV cache (`--precise`):** Stores cached keys and values in 32-bit single-precision floats to avoid rounding error during attention.

## Performance & Benchmarks

- **pp512 / tg128:** Standard LLM inference benchmark metrics:
  - **pp512 (Prompt Processing, 512 tokens):** How fast the engine processes a 512-token input prompt in parallel (measured in tokens/second).
  - **tg128 (Token Generation, 128 tokens):** How fast the engine generates 128 output tokens one by one (measured in tokens/second).

## Accuracy & Precision

- **KL divergence (Kullback-Leibler divergence):** A measure of how much one probability distribution differs from a reference distribution. In `neoncoder` benchmarks, it measures how closely the engine's next-token probabilities match an exact float64 reference (0 means identical; smaller is closer).
- **`--precise` mode:** Runs all activations and the KV cache in fp32 (instead of quantizing activations to int8 and caching in fp16). Slower, but matches a float64 reference to ~1e-6 (KL ~1e-12), making it useful for verifying whether an output issue comes from the model or from quantization/rounding.

## Hardware & Kernel Optimizations

- **SDOT (Signed Dot Product):** An ARMv8.2+ NEON instruction (`sdot`) that computes four 4-element signed 8-bit integer dot products in a single instruction. `neoncoder` uses `SDOT` for fast int8-activation matrix multiplication, with a fallback for older AArch64 CPUs without it.
- **4-row repacking:** At load time (for int8 contexts), `neoncoder` rearranges quantized weight matrices in place into a 4-row interleaved layout of the same byte size. This lets a single lane-broadcast `SDOT` instruction multiply 4 weight rows by 4 activations in registers, speeding up batched matrix multiplications by ~1.5–2.1x without increasing peak RAM.

## Decoding

- **Speculative decoding & `--draft-p`:** A technique (`--draft small.gguf`) where a smaller, faster "draft" model of the same family proposes up to `--draft-n` tokens (default 4), and the larger target model verifies them together in a single batch. In `neoncoder`, speculative decoding is greedy-only and guaranteed to produce the exact same output as plain greedy decoding. `--draft-p` (default `0.7`) sets the confidence threshold below which the draft model stops proposing tokens early, preventing slowdowns on uncertain prose while keeping 1.7–1.8x speedups on code.
