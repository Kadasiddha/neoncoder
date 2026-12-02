#!/usr/bin/env bash
# Builds and runs the unit tests under ASan+UBSan, and the threaded tests under TSan.
# Usage: CC=clang .github/scripts/sanitizers.sh
set -euo pipefail

CC=${CC:-clang}
ARCH=${ARCH:--mcpu=native}
KERNELS=$(sed -n 's/^KERNELS = //p' Makefile)
OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT

# Sources each test links, mirroring its Makefile rule.
srcs() {
    case $1 in
        test_server) echo "src/json.c src/http.c" ;;
        test_model) echo "$KERNELS src/spec.c" ;;
        *) echo "$KERNELS" ;;
    esac
}

for t in test_matmul test_q4q8 test_gguf test_tokenizer test_server test_model; do
    echo "== ASan+UBSan: $t"
    # shellcheck disable=SC2046
    $CC -O1 -g -std=c11 $ARCH -fsanitize=address,undefined -fno-sanitize-recover=all \
        -fno-omit-frame-pointer -o "$OUT/$t" $(srcs $t) "tests/$t.c" -lpthread -lm
    "$OUT/$t" | tail -1
done

# TSan needs a fixed address-space layout; newer kernels' ASLR entropy breaks its shadow mapping.
run_tsan() {
    if [ "$(uname -s)" = Linux ] && command -v setarch >/dev/null 2>&1; then
        setarch "$(uname -m)" -R "$@"
    else
        "$@"
    fi
}

for t in test_matmul test_q4q8 test_model; do
    echo "== TSan: $t"
    # shellcheck disable=SC2046
    $CC -O1 -g -std=c11 $ARCH -fsanitize=thread -o "$OUT/$t.tsan" $(srcs $t) "tests/$t.c" -lpthread -lm
    run_tsan "$OUT/$t.tsan" | tail -1
done
