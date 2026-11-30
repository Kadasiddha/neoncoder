#!/usr/bin/env bash
# Runs the model and kernel benchmarks and appends a Markdown report to $GITHUB_STEP_SUMMARY (or stdout).
set -euo pipefail

OUT=${GITHUB_STEP_SUMMARY:-/dev/stdout}
MODEL=models/qwen2.5-coder-0.5b-q4_0/model.gguf

if [ "$(uname -s)" = Darwin ]; then
    CPU=$(sysctl -n machdep.cpu.brand_string)
    THREADS=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.ncpu)
else
    CPU=$(lscpu | sed -n 's/^Model name:[[:space:]]*//p' | sed -n 1p)
    # VMs and some kernels omit the model name; the CPU part id still identifies the core.
    [ -n "$CPU" ] || CPU="CPU part $(sed -n 's/^CPU part[[:space:]]*:[[:space:]]*//p' /proc/cpuinfo | sort -u | tr '\n' ' ')"
    THREADS=$(nproc)
fi

{
    echo "### Benchmark: $(uname -s) $(uname -m), ${CPU:-unknown CPU}, $THREADS threads"
    echo
    echo "> Shared GitHub-hosted runner: other jobs share the host, so numbers are noisy."
    echo "> Use them for rough trends, not for published results."
    echo
    echo "Qwen2.5-Coder-0.5B-Instruct Q4_0, \`bench_model\` (llama-bench methodology):"
    echo
    echo "| engine | mode | threads | test | tokens/s |"
    echo "|---|---|---|---|---|"
    ./bench_model "$MODEL" "$THREADS" 3
    echo
    echo "Kernels at Qwen2.5-7B layer shapes, \`bench_q4_matmul\`:"
    echo
    echo '```'
    ./bench_q4_matmul
    echo '```'
} >> "$OUT"
