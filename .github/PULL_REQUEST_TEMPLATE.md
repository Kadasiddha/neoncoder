## What this changes

<!-- One or two sentences. Link the issue: "Fixes #123". -->

## How I checked it

<!-- Paste what you ran and what you saw. -->

- [ ] `make test`: every suite reports `0 failed`
- [ ] `tools/verify/run.sh <model>` (if kernels, the model or the tokenizer changed)
- [ ] Sanitizers: `CC=clang ARCH=-mcpu=native bash .github/scripts/sanitizers.sh` (if C code changed)
- [ ] Speed changes: before/after numbers on the same machine, runs alternated, several rounds

Machine and OS:

## Checklist

- [ ] The code is my own work, not copied from another inference engine (see CONTRIBUTING.md)
- [ ] No new runtime dependencies
- [ ] Docs updated if behaviour or options changed
