#!/bin/bash
# h1061 -- the exact rung adopts h1025's absolute bar.
#
# Three arms, three expected verdicts, in one container:
#   anchor  : FusedNormScale                      -> PASS (0 ulp, n_diff 0)
#   control : BiasSoftplusScale sweep 4096       -> PASS (max_abs = 2^-19)
#   twin    : BiasSoftplusScale, GEMV_SP_KERNEL   -> FAIL (max_abs 4.87)
#
# The old assert EXPECT_LE(max_ulp, 8u) fired on the CONTROL (h1047), so
# pass/fail proved nothing. The new assert is the absolute bar.
# A GTEST_SKIP is NOT a pass.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1061: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1061.$REV.log"; : > "$LOG"
BIN=./test-gaudi-exact-device
FILT='GaudiExactDevice.BiasSoftplusScale'
D="$OUT/h1061.dump"

echo "== h1061 absolute-bar adopt rev=$REV ==" | tee -a "$LOG"

# anchor -- the shipped fused norm x scale pair, bit-exact, must pass.
# Record with GGML_GAUDI_RMS_NORM_SCALE absent, verify with it on (n_diff 0).
DA="$OUT/h1061_anchor.dump"
env GAUDI_EXACT_DUMP="$DA" GAUDI_EXACT_PHASE=record \
    "$BIN" --gtest_filter='GaudiExactDevice.FusedNormScale' > "$OUT/h1061_anchor_rec.log" 2>&1
echo "  anchor record rc=$?" | tee -a "$LOG"
env GAUDI_EXACT_DUMP="$DA" GAUDI_EXACT_PHASE=verify GGML_GAUDI_RMS_NORM_SCALE=1 \
    "$BIN" --gtest_filter='GaudiExactDevice.FusedNormScale' > "$OUT/h1061_anchor.log" 2>&1
arc=$?
if grep -aq '\[  SKIPPED \]' "$OUT/h1061_anchor.log"; then ares="SKIPPED (not a pass)"
elif [ $arc -eq 0 ]; then ares="PASS"; else ares="FAIL"; fi
echo "[anchor] rc=$arc -> $ares" | tee -a "$LOG"
grep -aE '\[exact\] fused-norm-scale' "$OUT/h1061_anchor.log" | head -2 | sed 's/^/   /' | tee -a "$LOG"

# record the reference at sweep 4096
env GAUDI_EXACT_DUMP="$D" GAUDI_EXACT_PHASE=record GAUDI_EXACT_SWEEP=4096 \
    "$BIN" --gtest_filter="$FILT" > "$OUT/h1061_rec.log" 2>&1
echo "  record rc=$?" | tee -a "$LOG"

verify() { # tag [extra env...]
    local tag=$1; shift
    local log="$OUT/h1061_${tag}_ver.log"
    env GAUDI_EXACT_DUMP="$D" GAUDI_EXACT_PHASE=verify GAUDI_EXACT_SWEEP=4096 GGML_GAUDI_GEMV_SP=1 "$@" \
        "$BIN" --gtest_filter="$FILT" > "$log" 2>&1
    local rc=$?
    local res
    if grep -aq '\[  SKIPPED \]' "$log"; then res="SKIPPED (not a pass)"; elif [ $rc -eq 0 ]; then res="PASS"; else res="FAIL"; fi
    echo "[$tag] rc=$rc -> $res" | tee -a "$LOG"
    grep -aE '\[exact\] bias-softplus-scale sweep' "$log" | sed 's/^/   /' | tee -a "$LOG"
    grep -aE 'moved an absolute|moved a relative' "$log" | head -2 | sed 's/^/   /' | tee -a "$LOG"
}

verify control
verify twin GGML_GAUDI_GEMV_SP_KERNEL=ggml_gemv_q4_0_bias_splp_reord

echo "== h1061 done ==" | tee -a "$LOG"
