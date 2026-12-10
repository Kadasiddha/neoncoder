# neoncoder: status and to-do

Last updated: 2026-12-10. Test machine: MacBook Air M1, 16 GB, 512 GB SSD.
Comparisons are against llama.cpp b12845 (CPU backend, 4 threads).

## Pending

### Next up
- [ ] **Qwen3-4B (Q4_K_M) and Qwen3-8B** real-model tests (float64 reference +
      llama.cpp comparison): engine support is done (qwen3 + Q4_K/Q5_K);
      downloads kept failing with connection resets on 2026-12-10, retry.
- [ ] **README + Hugging Face card: Qwen3 section** (0.6B and 1.7B results,
      note that Qwen3's int8 error is a property of the model: llama.cpp's is
      the same or higher). Re-upload the card afterwards.
- [ ] **7B long-context benchmark vs llama.cpp** (depth 0 / 2048 / 4096,
      `bench_model ... 0 <depth>` vs `llama-bench -d <depth>`). Needs ~3 GB
      more free RAM than the machine usually has (close browsers, WhatsApp).
      Then add a long-context table to README.md and the Hugging Face card.
- [ ] **Publish the long-context speed results** for 0.5B / 1.5B / 3B once
      re-measured on a quiet machine (the first run was noisy, see below).
- [ ] **Re-measure long-context prompt processing vs llama.cpp** after the
      attention speed-up (done 2026-12-09, see Done): it was 6-22% slower at
      depth 4096 before; the 0.5B is now ~10-15% faster than our old code.
### Later / ideas
- [ ] Thread synchronisation overhead: workers wait ~13% of generation time
      between dispatches (0.5B profile). Fewer dispatches per layer.
- [ ] Prompt processing on Q4_0 (80-96% of llama.cpp): the 4-row x 8-token
      kernel already issues ~3.8 of the M1's 4 vector instructions per cycle,
      so gains must come from fewer instructions per dot product, not tuning.
- [ ] More architectures that fit 16 GB: Phi-4-mini (phi3: fused QKV,
      partial rotary, LongRoPE; medium), Gemma 4 (sliding + full attention;
      large), Qwen3.5-9B (hybrid linear attention; large). Not feasible on
      this machine: Qwen3.8 / Qwen3-Coder MoE (20 GB+), MiniMax-M3 (427B).
- [ ] Repacked 4-row kernel for Q5_K (Q4_K and Q6_K are done, see below).
- [ ] Re-measure Qwen3-4B Q4_K_M end to end on a quiet machine (the
      2026-12-10 run was swapping; runs without paging stalls gave pp512
      old 56.7-56.8 tok/s, new 86.4-92.6 tok/s, tg128 old 21.4-21.8, new
      21.1-21.9) and compare with llama.cpp (79 tok/s pp512).
- [ ] Integration guides: `neoncoder serve` as the local OpenAI-compatible
      backend for n8n, Dify, Continue, Aider.
- [ ] Linux numbers on real AArch64 hardware (Raspberry Pi 5, Graviton).
- [ ] 8-thread comparison (performance + efficiency cores) for both engines.

### Rules for this project
- No code copied from llama.cpp or other engines; they are yardsticks only.
- Push only finished, verified work, and ask the owner before every push.
- No Claude attribution in commits or PRs (check:
  `git log --format='%an %ae %cn %ce %B' | grep -ic claude` must print 0).
- Disk space: download one model at a time, test, delete (keep the 0.5B).

## Done

### Engine
- Zero-dependency C11 engine, hand-written NEON kernels (SDOT with a
  fallback for CPUs without it), macOS Apple Silicon + AArch64 Linux.
- Models: Qwen2.5-Coder 0.5B-7B (qwen2), Qwen3 0.6B-8B (qwen3: explicit
  head_dim, per-head q/k norms), DeepSeek-Coder (llama architecture),
  GLM-4-9B (glm4). Weights: Q4_0, Q4_1, Q8_0, Q4_K, Q5_K, Q6_K.
- Qwen3 verified (2026-12-10): 0.6B and 1.7B match the float64 reference
  (precise KL ~1e-12; chat template 6/6 identical to Jinja). 0.6B vs
  llama.cpp: generation 88.7 vs 86.2 tok/s (103%), prompt 96%, load 0.11 vs
  0.76 s, memory 0.67 vs 1.57 GB, accuracy equal (KL 2.7e-03 both).
- Tokenizers (qwen2, deepseek-coder, glm4) match Hugging Face on 100% of
  6,285 / 6,495 / 6,579 test strings; chat templates match
  `apply_chat_template`.
- Weights repacked in place into 4-row groups at load (one copy in RAM);
  one compiled micro-kernel per batch width 1-8.
- `--precise` mode: fp32 activations and KV cache, ~10,000x closer to exact
  float64 math than the default int8 mode.
- fp16 KV cache in the default mode (half the context memory); precise mode
  keeps fp32 bit for bit.
- Greedy speculative decoding (`--draft`, `--draft-n`, `--draft-p`): output
  identical to plain greedy; the draft stops proposing when unsure (p < 0.7).
- `neoncoder serve`: OpenAI-compatible HTTP API with streaming.
- `tools/ask_repo.sh`: ask offline questions about a code repository.

- Faster attention (2026-12-09): each K/V chunk is widened from fp16 once
  per work item, vector score reduction, 8-token items for long prompts,
  batches of up to 8 tokens use the chunk-split path. 0.5B at depth 4096,
  old -> new: 512-token prompt 251-283 -> 263-304 tok/s, 5-token
  speculative checks 188-217 -> 210-234, decode +~5%. Results unchanged
  (batched == token-by-token bitwise over 1,896 tokens).

- Repacked Q4_K and Q6_K (2026-12-10, src/kernels/qkx4.c): 4-row groups
  repacked in place at load (same size as the file), 4-row x 1-8-token
  micro-kernels. 18944x3584, 4 threads, n=8: Q4_K 508 -> 742 GFLOP/s,
  Q6_K 305 -> 718 (repacked Q4_0: 803); n=4: 475 -> 533, 200 -> 421;
  n=1 unchanged or better (memory bound). Batched == token-by-token bitwise.

### Verified results (vs llama.cpp)
- Generation (tg128): 92-102% of llama.cpp; DeepSeek-Coder Q8_0 is faster
  (102% generation, 113% prompt).
- Prompt processing (pp512): 80-96% on Q4_0 models.
- Peak memory: 44-57% of llama.cpp's (7B: 4.15 GB vs 8.72 GB); load time
  2-6x faster.
- Speculative decoding, 7B + 0.5B draft: 1.7-1.8x on code, 1.25x on prose;
  vs llama.cpp's own speculative decoding: ahead on 2 of 4 prompts, even on
  1, 5% behind on 1.
- Accuracy on par with llama.cpp at short and long context (2,686-token
  prompt: KL 4.6e-04 vs 3.0e-04, both 100% top-1 vs exact math).
- Long context (first, noisy run): generation at depth 4096 is 1.2-1.5x
  faster than llama.cpp; prompt processing at depth is 6-22% slower.

### Testing and CI
- Unit tests: matmul 256, q4q8 1668, gguf 94, tokenizer 69, server 108,
  model 120 checks. ASan + UBSan on all, TSan on the threaded ones.
- GitHub Actions: Linux ARM64 (gcc/clang x 3 CPU targets), macOS, sanitizers,
  model checks against independent references, benchmarks. All green as of
  commit 294473c.
- Verification tools: float64 NumPy reference forward pass, llama.cpp
  harness (`tools/llama_ref.c`), `bench_model` (with context depth),
  `bench_spec`, `tools/compare_llamacpp.py`, `tools/charts.py`.

### Publishing
- GitHub: https://github.com/Kadasiddha/neoncoder (public, MIT).
- Hugging Face: https://huggingface.co/Kadasiddha/neoncoder (model card
  only, no weights; uploaded 2026-12-09 from docs/huggingface_card.md with
  `hf upload Kadasiddha/neoncoder docs/huggingface_card.md README.md`).
  Re-upload after changing the card.
- README: benchmark tables, charts, advantages over llama.cpp, and when
  llama.cpp is the better choice.
