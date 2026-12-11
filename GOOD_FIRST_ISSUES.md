# Good first issues

Concrete tasks, grouped by difficulty. Each says where to start and how to
show it works. Comment on (or open) the matching GitHub issue before starting
a medium or advanced task, so work isn't duplicated. Setup and project rules
are in [CONTRIBUTING.md](CONTRIBUTING.md).

## Easy: no deep C knowledge needed

1. **Benchmark your Mac or ARM board.** Run `./bench_model` on any supported
   model on an M2/M3/M4 Mac, a Raspberry Pi 5 or a Graviton instance, and
   llama.cpp's `llama-bench` on the same file and thread count. Open a
   "Benchmark result" issue. Every machine we haven't measured is new data.
2. **Try a GGUF model we haven't listed.** Any Qwen2/2.5/3, Llama-architecture
   or GLM-4 file in Q4_0, Q4_1, Q8_0, Q4_K, Q5_K or Q6_K. Report whether it
   loads, what `--chat` answers, and `tools/verify/run.sh` output if you can
   run Python.
3. **Raspberry Pi 4 and 5 build notes.** Build with `ARCH=-mcpu=cortex-a72`
   (Pi 4) and `ARCH=-march=armv8.2-a+dotprod` (Pi 5), run `make test`, and add
   a short section to the README with what worked and the speed you got.
4. **Integration guide: Continue / Aider / Open WebUI.** Point one of these
   tools at `neoncoder serve` (OpenAI-compatible API on 127.0.0.1:8080), and
   write a short `docs/` page with the exact settings that work.
5. **Integration guide: n8n or Dify.** Same, for a workflow tool.
6. **Improve `./neoncoder` with no arguments.** The usage text in
   `src/main.c` should show two or three complete example commands.
7. **Glossary for newcomers.** A `docs/GLOSSARY.md` explaining the terms the
   README uses (GGUF, Q4_0/Q4_K, KV cache, pp512/tg128, KL divergence,
   speculative decoding, SDOT) in plain language.

## Medium: some C, small and well contained

8. **`--no-think` for Qwen3.** Qwen3 thinks by default. Its chat template
   supports `enable_thinking=false`, which adds an empty `<think>` block to
   the generation prompt. Add a CLI flag and a server request field that
   does this in `src/chat.c`, and extend `tools/verify/chat_check.py` to
   compare that case with the Jinja template too.
9. **Test the CLI end to end.** A script under `tests/` that runs
   `./neoncoder` on the 0.5B model with fixed options and checks the exit
   status, the output token count and error messages for bad arguments
   (missing model, `-c` too small, unknown flag).
10. **Thread-count sweep in `bench_model`.** Optional argument to run 1, 2, 4
    and 8 threads in one go and print a table, so people with different
    machines can find their best `-t`.
11. **`gguf_inspect --summary`.** Print parameter count, file size per tensor
    type, and whether neoncoder supports every tensor in the file, before
    anyone downloads 5 GB only to see an "unsupported type" error.
12. **Server: return a clear error for unsupported options.** Check which
    OpenAI request fields `src/server.c` silently ignores, and either
    implement or reject them with a 400 and a message; add cases to
    `tests/test_server.c`.

## Advanced: kernels, models, performance

13. **Repacked Q5_K kernel.** Q4_K and Q6_K have 4-row repacked kernels
    (`src/kernels/qkx4.c`); Q5_K doesn't yet. Same layout idea, same tests
    (`tests/test_q4q8.c`), A/B numbers from `bench_q4_matmul kquant`.
14. **Q3_K and Q2_K support.** Lets bigger models fit in 8-16 GB. New kernels
    in the style of `src/kernels/qk.c`, verified bit for bit against
    `gguf-py`'s dequantizer (`tools/verify/check_kquants.py` shows how).
15. **Phi-4-mini (phi3 architecture).** Fused QKV, partial rotary embedding
    and LongRoPE scaling. Needs a forward-pass change in `src/model.c`, a
    synthetic test in `tests/test_model.c`, and support in
    `tools/verify/ref_forward.py`.
16. **Fewer thread-pool dispatches per layer.** Workers wait ~13% of
    generation time between dispatches (0.5B profile). Fuse small steps
    (norms, RoPE, residual adds) into the matmul dispatches; must keep
    batched == token-by-token results bitwise identical.
17. **Concurrent requests in `neoncoder serve`.** The server handles one
    request at a time. Design a queue or batching scheme that keeps the
    single-request latency unchanged.

## Ground rules for all of these

- No code copied from other inference engines.
- Tests and numbers in the pull request, not just the change.
- Small, focused PRs get reviewed fastest.
