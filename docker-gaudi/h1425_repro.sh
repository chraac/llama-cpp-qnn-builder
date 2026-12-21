#!/bin/bash
# h1425 controlled card repro: f32 MoE-router GEMV body + mmap'ed weights.
# Runs INSIDE the device container, one arm per invocation, from /mnt/build_gaudi.
#   arm 1: GGML_GAUDI_F32_GEMV_BODY=f32 (old one-row body), user's command
#   arm 2: flagless (default six-row auto gate), user's command
#   arm 3: arm 2 plus -lm dio
# Environment: only GGML_GAUDI_LAUNCH=hlthunk, GGML_GAUDI_PASS_CACHE=1,
# GGML_GAUDI_REQUIRE_DEVICE=1 (guard against CPU-mock fallback), plus arm 1's
# F32_GEMV_BODY=f32. GGML_GAUDI_KERNEL_PATH is left unset (loader defaults to
# ./kernels, cwd /mnt/build_gaudi), matching the 23:18 faulting run.
set -u

cd /mnt/build_gaudi || exit 1
REV=$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n'); REV=${REV:-unknown}
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1425"
mkdir -p "$OUT" || exit 1

ARM="${1:-}"
case "$ARM" in
    1|2|3) ;;
    *) echo "usage: $0 {1|2|3}"; exit 2 ;;
esac

log="$OUT/arm${ARM}.${REV}.log"
envargs=(
    "GGML_GAUDI_LAUNCH=hlthunk"
    "GGML_GAUDI_PASS_CACHE=1"
    "GGML_GAUDI_REQUIRE_DEVICE=1"
)
cmd=(./llama-bench -m models/Qwen4-35B-A3B-q4.gguf -p 1024 -n 256 -ngl 99 -nkvo 0 -r 3)
case "$ARM" in
    1) envargs+=("GGML_GAUDI_F32_GEMV_BODY=f32") ;;
    2) ;;
    3) cmd+=(-lm dio) ;;
esac

{
    echo "=== H1425 arm $ARM rev=$REV start=$(date -u '+%Y-%m-%dT%H:%M:%SZ') ==="
    echo "cwd=$(pwd) kernel_path=${GGML_GAUDI_KERNEL_PATH:-(unset)}"
    echo "cmd: env ${envargs[*]} ${cmd[*]}"
    echo "--- output ---"
} > "$log"

timeout 1200 env "${envargs[@]}" "${cmd[@]}" >> "$log" 2>&1
rc=$?

knobs_line=$(grep -am1 '^\[gaudi-knobs\]' "$log")
knob_val() { # <knob-name>: value from the [gaudi-knobs] census line, or (absent)
    local name=$1 v
    v=$(printf '%s\n' "$knobs_line" | grep -ao "GGML_GAUDI_${name}=[^ ]*" | head -1)
    echo "${v:-GGML_GAUDI_${name}=(no-knobs-line)}"
}

{
    echo "--- END H1425 arm $ARM rc=$rc end=$(date -u '+%Y-%m-%dT%H:%M:%SZ') ---"
    echo "knob $(knob_val F32_GEMV_BODY)"
    echo "knob $(knob_val BF16_GEMV_BODY)"
    echo "knob $(knob_val F16A_GEMV_BODY)"
    echo "knob $(knob_val SET_ROWS_STRIDED)"
    echo "attest=$(grep -am1 'hlthunk launcher: card' "$log")"
} >> "$log"

cat "$log"
exit $rc
