#!/bin/bash
# pgemv_l2 -- is `decode_parts` 12 -> 8 real on the tip, or container variance?
#
# Every previous 12-vs-8 comparison ran in its own container, and the
# between-container band is ~2.5 %; the observed gap is +4.4 %. This runs both
# settings ALTERNATING inside ONE container, so the only difference is the knob.
# The 27B is loaded once per arm (3 arms, sequential, freed at exit).
#
# Usage: ./pgemv_l2.sh        (from /mnt/build_gaudi in the device container)
set -u
[ -d /mnt/build_gaudi ] || { echo "pgemv_l2: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
LOG="$OUT/pgemv_l2.$REV.log"
: > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
MQ0=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED'

for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin; do
    [ -f "$f" ] || { echo "  !! LUT arena incomplete ($f) -- refusing (h525)" >&2; exit 1; }
done
echo "  LUT: present, rev $REV"

run_cell() { # $1 model tag, $2 model path, $3 parts, $4 label
    local tag="$1" m="$2" parts="$3" label="$4"
    local log="$OUT/pgemv_l2_${tag}_${label}_p${parts}.$REV.log"
    GGML_GAUDI_DECODE_PARTS="$parts" ./llama-bench -m "$m" -p 0 -n 64 -r 3 -ngl 99 -nkvo 1 -lm dio > "$log" 2>&1
    local rc=$?
    if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$log" || grep -q '\[gaudi-device\] MOCK launcher' "$log"; then
        echo "  !! no device attestation in $log" >&2; return 1
    fi
    if grep -Eq "$FAULT_RE" "$log"; then
        echo "  !! FAULT in $log:" >&2; grep -Em3 "$FAULT_RE" "$log" >&2; return 1
    fi
    printf "%-5s %-5s parts=%-2s rc=%s  %s\n" "$tag" "$label" "$parts" "$rc" \
        "$(sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -E '^\| [A-Za-z]' | awk -F'|' '{printf "%s|%s", $2, $(NF-1)}' | tr -s ' ')" | tee -a "$LOG"
}

# 27B: 12, 8, 12 -- the repeated 12 is the in-container control
run_cell 27b "$M27" 12 a || exit 1
run_cell 27b "$M27" 8  a || exit 1
run_cell 27b "$M27" 12 b || exit 1
# 1B: alternating too (cheap)
run_cell 1b  "$MQ0" 12 a || exit 1
run_cell 1b  "$MQ0" 8  a || exit 1
run_cell 1b  "$MQ0" 12 b || exit 1
echo "[pgemv_l2] done"
