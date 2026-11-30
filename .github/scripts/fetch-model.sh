#!/usr/bin/env bash
# Downloads the 0.5B test model (and optionally Qwen's tokenizer.json) and verifies the model's SHA-256.
# Usage: .github/scripts/fetch-model.sh [--tokenizer]
set -euo pipefail

MODEL_DIR=models/qwen2.5-coder-0.5b-q4_0
MODEL=$MODEL_DIR/model.gguf
MODEL_URL=https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF/resolve/main/qwen2.5-coder-0.5b-instruct-q4_0.gguf
MODEL_SHA=9739055e046d62a937e5b7879012209ef40ebea8a1569a96028de491f3f091d5
TOKENIZER_URL=https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct/resolve/main/tokenizer.json

sha256() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
    else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

mkdir -p "$MODEL_DIR"
if [ ! -f "$MODEL" ] || [ "$(sha256 "$MODEL")" != "$MODEL_SHA" ]; then
    curl -sSL --fail --retry 3 -o "$MODEL" "$MODEL_URL"
fi
actual=$(sha256 "$MODEL")
if [ "$actual" != "$MODEL_SHA" ]; then
    echo "model checksum mismatch: $actual" >&2
    exit 1
fi
echo "model OK: $MODEL"

if [ "${1:-}" = "--tokenizer" ]; then
    curl -sSL --fail --retry 3 -o "$MODEL_DIR/tokenizer.json" "$TOKENIZER_URL"
    echo "tokenizer.json OK"
fi
