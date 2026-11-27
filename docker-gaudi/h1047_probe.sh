#!/bin/bash
# h1047 -- does the exact gate reject a REAL, well-shaped defect?
#
# One record (sweep 4096), then TWO verifies against the SAME dump:
#   control : the shipped body              -> must PASS
#   twin    : GGML_GAUDI_GEMV_SP_KERNEL=ggml_gemv_q4_0_bias_splp_reord -> must FAIL
# The twin sums the per-block f32 terms in reverse order (b = B-1 .. 0): same
# signature/descriptor/store, different rounding.
#
# A GTEST_SKIP is NOT a pass: a name/path mis-load makes graph_compute fail.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1047: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1047.$REV.log"; : > "$LOG"
BIN=./test-gaudi-exact-device
FILT='GaudiExactDevice.BiasSoftplusScale'
D="$OUT/h1047.dump"

echo "== h1047 garbage-body arm rev=$REV ==" | tee -a "$LOG"

env GAUDI_EXACT_DUMP="$D" GAUDI_EXACT_PHASE=record GAUDI_EXACT_SWEEP=4096 \
    "$BIN" --gtest_filter="$FILT" > "$OUT/h1047_rec.log" 2>&1
echo "  record rc=$?" | tee -a "$LOG"

verify() { # tag [extra env...]
    local tag=$1; shift
    local log="$OUT/h1047_${tag}_ver.log"
    env GAUDI_EXACT_DUMP="$D" GAUDI_EXACT_PHASE=verify GAUDI_EXACT_SWEEP=4096 GGML_GAUDI_GEMV_SP=1 "$@" \
        "$BIN" --gtest_filter="$FILT" > "$log" 2>&1
    local rc=$?
    local res
    if grep -aq '\[  SKIPPED \]' "$log"; then res="SKIPPED (not a pass)"; elif [ $rc -eq 0 ]; then res="PASS"; else res="FAIL"; fi
    echo "[$tag] rc=$rc -> $res" | tee -a "$LOG"
    grep -aE '\[exact\] bias-softplus-scale sweep' "$log" | sed 's/^/   /' | tee -a "$LOG"
    grep -aE 'FAILED|moved a bit too far' "$log" | head -2 | sed 's/^/   /' | tee -a "$LOG"
}

verify control
verify twin GGML_GAUDI_GEMV_SP_KERNEL=ggml_gemv_q4_0_bias_splp_reord

echo "== h1047 done ==" | tee -a "$LOG"
