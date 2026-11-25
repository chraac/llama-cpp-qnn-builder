#!/bin/bash
# L10 gate, part 1: does the prepared pass run and what does it buy?
#   battery with the cache ON, then 27B tg64 off / on, then 1B off / on.
# Part 2 (a separate invocation, the 27B memory budget) compares greedy text.
set -u
[ -d /mnt/build_gaudi ] || { echo "l10: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/l10_gate.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
MQ0=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED'
for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin; do
    [ -f "$f" ] || { echo "  !! LUT arena incomplete ($f)" >&2; exit 1; }
done
echo "  LUT present, rev $REV" | tee -a "$LOG"

gate() { # $1 log
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || { echo "  !! no attestation ($1)" >&2; return 1; }
    if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then echo "  !! MOCK ($1)" >&2; return 1; fi
    if grep -Eq "$FAULT_RE" "$1"; then echo "  !! FAULT ($1):" >&2; grep -Em2 "$FAULT_RE" "$1" >&2; return 1; fi
    return 0
}
cache_lines() { # $1 log
    grep -E '^\[gaudi-pass-cache\]' "$1" | tail -2 | sed 's/^/   /' | tee -a "$LOG"
}

run() { # $1 tag, $2 on|off, rest = command
    local tag="$1" mode="$2"; shift 2
    local log="$OUT/l10_${tag}.$REV.log"
    echo "-- $tag (PASS_CACHE=$mode) log=$log" | tee -a "$LOG"
    if [ "$mode" = on ]; then
        GGML_GAUDI_PASS_CACHE=1 "$@" > "$log" 2>&1
    else
        GGML_GAUDI_PASS_CACHE= "$@" > "$log" 2>&1
    fi
    echo "   rc=$?" | tee -a "$LOG"
    gate "$log" || return 1
    if [ "$mode" = on ]; then
        grep -q 'gaudi-pass-cache' "$log" || { echo "  !! ON arm never printed a cache line" >&2; return 1; }
        cache_lines "$log"
    fi
    return 0
}

row() { # $1 log
    sed -E 's/\x1b\[[0-9;]*m//g' "$1" | grep -E '^\| (qwen|llama)' \
        | awk -F'|' '{gsub(/^ +| +$/,"",$2); gsub(/^ +| +$/,"",$(NF-1)); printf "   %-22s %s\n", $2, $(NF-1)}' | tee -a "$LOG"
}

echo "== 0. MUL_MAT battery, cache ON ==" | tee -a "$LOG"
run tbops on ./test-backend-ops -b GAUDI0 -o MUL_MAT || exit 1
grep -E 'tests passed|tests failed' "$OUT/l10_tbops.$REV.log" | tail -2 | sed 's/^/   /' | tee -a "$LOG"

echo "== 1. 27B tg64, off then on ==" | tee -a "$LOG"
run 27b_off off ./llama-bench -m "$M27" -p 0 -n 64 -r 3 -ngl 99 -nkvo 1 -lm dio || exit 1
row "$OUT/l10_27b_off.$REV.log"
run 27b_on  on  ./llama-bench -m "$M27" -p 0 -n 64 -r 3 -ngl 99 -nkvo 1 -lm dio || exit 1
row "$OUT/l10_27b_on.$REV.log"

echo "== 2. 1B tg64, off then on ==" | tee -a "$LOG"
run 1b_off off ./llama-bench -m "$MQ0" -p 0 -n 64 -r 3 -ngl 99 -lm dio || exit 1
row "$OUT/l10_1b_off.$REV.log"
run 1b_on  on  ./llama-bench -m "$MQ0" -p 0 -n 64 -r 3 -ngl 99 -lm dio || exit 1
row "$OUT/l10_1b_on.$REV.log"
echo "[l10_gate] done"
