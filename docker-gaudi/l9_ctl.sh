#!/bin/bash
# L9 in-container control: the same binary, the removed analysis put back on by
# knob. GGML_GAUDI_L9=0 forces need_pq true (two order_op_end_ + two
# order_launch_idx_ probes per dep-partition); the member scratch vectors and the
# single batch_waited_ probe stay, so this prices the analysis, not the allocs.
#
# Order: off / on / on / off -- the repeated arms are the in-container control.
# LPRE_SPLIT is on in every arm (equal overhead) so the plan segment should read
# ~7.4 us with L9=0 and ~4.0 with L9=1, confirming the knob does what it says.
set -u
[ -d /mnt/build_gaudi ] || { echo "l9ctl: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/l9_ctl.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED'
for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin; do
    [ -f "$f" ] || { echo "  !! LUT arena incomplete ($f)" >&2; exit 1; }
done
echo "  LUT present, rev $REV" | tee -a "$LOG"

gate() {
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || { echo "  !! no attestation ($1)" >&2; return 1; }
    if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then echo "  !! MOCK ($1)" >&2; return 1; fi
    if grep -Eq "$FAULT_RE" "$1"; then echo "  !! FAULT ($1):" >&2; grep -Em2 "$FAULT_RE" "$1" >&2; return 1; fi
    return 0
}

arm() { # $1 tag, $2 l9 (0|1)
    local tag="$1" l9="$2"
    local log="$OUT/l9_ctl_${tag}.$REV.log"
    echo "-- $tag L9=$l9  log=$log" | tee -a "$LOG"
    GGML_GAUDI_L9="$l9" GGML_GAUDI_LPRE_SPLIT=1 \
        ./llama-bench -m "$M27" -p 0 -n 64 -r 3 -ngl 99 -nkvo 1 -lm dio > "$log" 2>&1
    local rc=$?
    echo "   rc=$rc" | tee -a "$LOG"
    gate "$log" || return 1
    sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -E '^\| qwen' \
        | awk -F'|' '{printf "   t/s %s\n", $(NF-1)}' | tee -a "$LOG"
    grep -E '^seg,ALL' "$log" | sed 's/^/   /' | tee -a "$LOG"
}

echo "== L9 control: off / on / on / off (27B tg64, 12 parts) ==" | tee -a "$LOG"
arm a1 0 || exit 1
arm b1 1 || exit 1
arm b2 1 || exit 1
arm a2 0 || exit 1

echo "== battery (L9 default) ==" | tee -a "$LOG"
./test-backend-ops -b GAUDI0 -o MUL_MAT > "$OUT/l9_ctl_tbops.$REV.log" 2>&1
gate "$OUT/l9_ctl_tbops.$REV.log" || exit 1
grep -E 'tests passed|tests failed' "$OUT/l9_ctl_tbops.$REV.log" | tail -2 | sed 's/^/   /' | tee -a "$LOG"
echo "[l9_ctl] done"
