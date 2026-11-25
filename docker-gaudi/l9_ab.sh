#!/bin/bash
# L9 gate: correctness first, then the l_pre split and the token on the same
# binary. The split is the decisive datum (plan segment was 7.356 us/launch);
# the token says whether it matters.
set -u
[ -d /mnt/build_gaudi ] || { echo "l9: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/l9_ab.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED'
for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin; do
    [ -f "$f" ] || { echo "  !! LUT arena incomplete ($f)" >&2; exit 1; }
done
echo "  LUT present, rev $REV" | tee -a "$LOG"

gate() { # $1 log
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || { echo "  !! no attestation ($1)" >&2; return 1; }
    grep -q '\[gaudi-device\] MOCK launcher' "$1" && { echo "  !! MOCK ($1)" >&2; return 1; }
    if grep -Eq "$FAULT_RE" "$1"; then echo "  !! FAULT ($1):" >&2; grep -Em2 "$FAULT_RE" "$1" >&2; return 1; fi
    return 0
}

echo "== 1. MUL_MAT battery ==" | tee -a "$LOG"
./test-backend-ops -b GAUDI0 -o MUL_MAT > "$OUT/l9_tbops.$REV.log" 2>&1
gate "$OUT/l9_tbops.$REV.log" || exit 1
grep -E 'tests passed|tests failed' "$OUT/l9_tbops.$REV.log" | tail -2 | sed 's/^/  /' | tee -a "$LOG"

for arm in a b; do
    echo "== 2. 27B tg64, LPRE_SPLIT ($arm) ==" | tee -a "$LOG"
    GGML_GAUDI_LPRE_SPLIT=1 ./llama-bench -m "$M27" -p 0 -n 64 -r 3 -ngl 99 -nkvo 1 -lm dio \
        > "$OUT/l9_27b_$arm.$REV.log" 2>&1
    gate "$OUT/l9_27b_$arm.$REV.log" || exit 1
    sed -E 's/\x1b\[[0-9;]*m//g' "$OUT/l9_27b_$arm.$REV.log" | grep -E '^\| qwen' \
        | awk -F'|' '{printf "  %s | %s\n", $2, $(NF-1)}' | tee -a "$LOG"
    grep -E '^seg,ALL' "$OUT/l9_27b_$arm.$REV.log" | sed 's/^/  /' | tee -a "$LOG"
    grep -E '^seg,op' "$OUT/l9_27b_$arm.$REV.log" | sed 's/^/  /' | tee -a "$LOG"
done
echo "[l9_ab] done"
