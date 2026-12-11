# Contributing to neoncoder

Thanks for your interest. neoncoder is a small, dependency-free C11 inference
engine with hand-written ARM NEON kernels, and every change is checked against
independent references. That makes it a good place to learn how LLM inference
really works, and it also means changes need evidence, not just code.

New here? Start with [GOOD_FIRST_ISSUES.md](GOOD_FIRST_ISSUES.md). The bigger
picture is in [ROADMAP.md](ROADMAP.md).

## What you need

- A 64-bit ARM machine: an Apple Silicon Mac (M1 or later) or AArch64 Linux
  (Raspberry Pi 4/5, AWS Graviton, Ampere). x86 is not supported.
- A C11 compiler and `make` (Apple's command line tools, or
  `sudo apt install build-essential`).
- For model-level checks: Python 3 with `pip install gguf numpy jinja2 tokenizers`.

## Build and test

```sh
git clone https://github.com/<your-username>/neoncoder && cd neoncoder
make            # everything: CLI, tests, benchmarks, tools
make test       # unit tests; every suite must report "0 failed"
```

Get a small model for end-to-end checks (0.43 GB):

```sh
mkdir -p models/qwen2.5-coder-0.5b-q4_0
curl -L -o models/qwen2.5-coder-0.5b-q4_0/model.gguf \
  https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF/resolve/main/qwen2.5-coder-0.5b-instruct-q4_0.gguf
./neoncoder -m models/qwen2.5-coder-0.5b-q4_0/model.gguf --chat -p "Write hello world in C"
tools/verify/run.sh models/qwen2.5-coder-0.5b-q4_0/model.gguf   # vs an exact float64 reference
```

Sanitizers (please run before a PR that touches C code):

```sh
CC=clang ARCH=-mcpu=native bash .github/scripts/sanitizers.sh
```

## How to contribute

1. **Pick something.** Comment on an issue (or open one) saying you'd like to
   work on it, so two people don't do the same thing. Small fixes don't need
   to ask first.
2. **Fork and branch.** One topic per branch and per pull request.
3. **Show it works.** Every PR description says what you ran and what you saw:
   - Code changes: `make test` output, and `tools/verify/run.sh` on a real
     model if the change touches kernels, the model or the tokenizer.
   - Speed changes: before/after numbers from the same machine, old and new
     runs alternated, several rounds (`bench_model`, `bench_q4_matmul`).
     Laptops are noisy; one run proves nothing.
   - Docs: check the commands you wrote actually work.
4. **Open the pull request** and fill in the template. CI builds and tests on
   AArch64 Linux (GCC and Clang, with and without `SDOT`) and macOS, and runs
   the sanitizers.

## Project rules

- **No copied code.** llama.cpp, ggml and other engines are yardsticks for
  speed and accuracy, never sources. Write it yourself; reading a file-format
  description or a paper is fine. PRs with copied code will be closed.
- **Zero dependencies.** Only the C standard library and pthreads at runtime.
  Python is fine in `tools/` for verification.
- **Correctness first.** New kernels come with a plain-C reference and tests
  against an exact (double-precision) computation. Batched and token-by-token
  evaluation must give bitwise identical results; speculative decoding
  depends on it, and `test_model` checks it.
- **Scope.** macOS on Apple Silicon and AArch64 Linux. No x86, Windows or GPU
  backends.
- **Style.** C11, 4-space indent, no warnings with `-Wall -Wextra`. Keep
  functions short, comment the *why*, and match the surrounding code.
- **Honest numbers.** Benchmarks state the machine, threads, model file and
  method. Don't round in neoncoder's favour.

## Reporting bugs and results

Use the issue templates: bug report, model support request, benchmark result.
For security problems see [SECURITY.md](SECURITY.md) instead of opening a
public issue.

## Recognition

Every merged contribution is credited in the release notes. Regular
contributors are welcome to join design discussions, and people who have
shown sustained, careful work may be invited to help review and maintain.
These are invitations, not promises.

By contributing you agree that your work is released under the project's
[MIT license](LICENSE), and to follow the [code of conduct](CODE_OF_CONDUCT.md).
