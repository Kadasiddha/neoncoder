#!/bin/sh
# Verifies neoncoder against independent references on a GGUF model.
# Usage: tools/verify/run.sh model.gguf   (needs: python3 with `pip install gguf numpy jinja2`)
set -eu
MODEL=$1
PY=${PYTHON:-python3}
OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT
CC=${CC:-clang}
FLAGS="-O3 -std=c11 ${ARCH:--mcpu=native} -Isrc"
SRCS="src/model.c src/gguf.c src/pool.c src/kernels/*.c"

echo "== loader + kernels vs gguf-py"
$CC $FLAGS -o "$OUT/dump" tools/verify/dump_gguf.c $SRCS -lpthread -lm
mkdir -p "$OUT/gguf"
"$OUT/dump" "$MODEL" "$OUT/gguf"
$PY -I tools/verify/compare_gguf.py "$MODEL" "$OUT/gguf" | grep -vE "^  blk"

echo "== chat format vs the model's own template (Jinja)"
$CC $FLAGS -o "$OUT/chat" tools/verify/chat_dump.c src/chat.c src/json.c src/gguf.c src/tokenizer.c -lm
$PY -I tools/verify/chat_check.py "$MODEL" "$OUT/chat" "$OUT"

echo "== forward pass vs float64 reference"
$CC $FLAGS -o "$OUT/fwd" tools/verify/fwd_dump.c $SRCS -lpthread -lm
"$OUT/fwd" "$MODEL" tools/verify/ids.txt "$OUT/precise.bin" 1 4
"$OUT/fwd" "$MODEL" tools/verify/ids.txt "$OUT/int8.bin" 0 4
"$OUT/fwd" "$MODEL" tools/verify/ids.txt "$OUT/int8_split.bin" 0 4 1
$PY -I tools/verify/ref_forward.py "$MODEL" tools/verify/ids.txt "$OUT/ref.npy"
for v in precise int8 int8_split; do $PY -I tools/verify/cmp_logits.py "$OUT/ref.npy" "$OUT/$v.bin" "$v"; done
