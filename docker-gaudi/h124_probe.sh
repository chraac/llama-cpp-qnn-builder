#!/bin/bash
# h124 probe: is the 27B's pp32 cost a fixed per-graph chain or per-column work?
#
# One `llama-bench` invocation per model: llama-bench keeps the model resident
# across the `-p` list (llama-bench.cpp:2366), so the whole sweep of
# -p 4,8,32,128,512 is ONE model load. The shape of ms-graph vs n decides the
# mechanism:
#
#   traffic-only (4-column tile re-reads all weights):  T = 16.18 * ceil(n/4)
#   fixed chain (alpha per graph execution):           T = alpha + 16.18*ceil(n/4)
#   pre-registered: fitted alpha < 100 ms kills the fixed-chain hypothesis.
#
#   sweep27   27B Q4_0, -p 4,8,32,128,512 -n 0        <- the question (1 load)
#   sweep27hi 27B Q4_0, -p 64,128,512 (h124's upper points)
#   sweep27nkvo1 27B Q4_0, -p 4,32,128,512 -nkvo 1    <- h127: shipped-default regime
#   sweep1b   1B Q8_0, same sweep                     <- the control (small load)
#   both      sweep27 then sweep1b (default)
#
# -v keeps the INFO logs on so the launcher attestation
# ("hlthunk launcher: card ... / MOCK launcher") is in the log; llama-bench
# otherwise suppresses it (h121 trap). No profiler build is needed.
#
# Logs go under $RUN_LOG_PATH/gaudi/ so run_device.sh fetches them.

cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH

unset GGML_GAUDI_FAKE
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GGML_GAUDI_REQUIRE_DEVICE=1

# the anchor regime (history §7): claim extra + delta, -nkvo 0
export GGML_GAUDI_CLAIM_EXTRA=1
export GGML_GAUDI_CLAIM_DELTA=1

M27=models/Qwen3.8-27B-q4.gguf
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
PPS=4,8,32,128,512

_logs="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$_logs"
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)

_sweep() { # _sweep <tag> <model> <pps> <extra-args>   (NKVO=0|1 sets -nkvo; default 0)
    local tag=$1 model=$2 pps=$3; shift 3
    local log="$_logs/h124_${tag}.${REV}.log"
    rm -f "$log"
    echo "=== ARM $tag model=$model p=$pps nkvo=${NKVO:-0} rev=$REV ==="
    ./llama-bench -m "$model" -p "$pps" -n 0 -ngl 99 -nkvo "${NKVO:-0}" -r 3 "$@" -v \
        2>&1 | tee "$log"
    local rc=${PIPESTATUS[0]}
    echo "=== rc=$rc tag=$tag ==="
    # llama-bench table rows look like:  | model | ... | pp32 | 53.00 +- 0.10 |
    local rows
    rows=$(grep -cE '\|[[:space:]]*pp[0-9]+[[:space:]]*\|' "$log" 2>/dev/null || echo 0)
    echo "pp rows in log: $rows (expect $(awk -F, '{print NF}' <<< "$pps"))"
    if grep -q "MOCK launcher" "$log"; then
        echo "FAIL: MOCK launcher -- nothing was computed"
        return 1
    fi
    if ! grep -q "hlthunk launcher" "$log"; then
        echo "WARN: no hlthunk launcher line in log (attestation missing)"
    fi
    return "$rc"
}

ARM=${1:-both}
case "$ARM" in
sweep27)   _sweep sweep27b    "$M27" "$PPS" -lm dio ;;
sweep27hi) _sweep sweep27b_hi "$M27" 64,128,512 -lm dio ;;   # h124's missing points
sweep27nkvo1) NKVO=1 _sweep sweep27b_nkvo1 "$M27" 4,32,128,512 -lm dio ;;  # h127: shipped-default regime
sweep1b)   _sweep sweep1b     "$M1"  "$PPS" ;;
both)
    _sweep sweep27b "$M27" "$PPS" -lm dio
    _sweep sweep1b  "$M1"  "$PPS"
    ;;
*) echo "usage: $0 {sweep27|sweep27hi|sweep27nkvo1|sweep1b|both}"; exit 2 ;;
esac
