#!/bin/bash
# h1058 -- does the exact gate reject a SECOND, DIFFERENT defect class?
#
# h1047 showed it rejects h1047's scale-pair swap. One rejected defect does not
# prove a different class is seen. This adds a bias-SIGN defect (the h1058 twin
# subtracts the per-row bias instead of adding it) and requires a FAIL.
#
# One record (sweep 4096), then verifies against the SAME dump:
#   control      : shipped body                          -> PASS
#   reord twin   : ggml_gemv_q4_0_bias_splp_reord        -> FAIL (h1047 class)
#   negbias twin : ggml_gemv_q4_0_bias_splp_negbias      -> FAIL (h1058 class)
# A GTEST_SKIP is NOT a pass.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1058: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1058.$REV.log"; : > "$LOG"
BIN=./test-gaudi-exact-device
FILT='GaudiExactDevice.BiasSoftplusScale'
D="$OUT/h1058.dump"

echo "== h1058 second-defect rev=$REV ==" | tee -a "$LOG"

env GAUDI_EXACT_DUMP="$D" GAUDI_EXACT_PHASE=record GAUDI_EXACT_SWEEP=4096 \
    "$BIN" --gtest_filter="$FILT" > "$OUT/h1058_rec.log" 2>&1
echo "  record rc=$?" | tee -a "$LOG"

verify() { # tag [extra env...]
    local tag=$1; shift
    local log="$OUT/h1058_${tag}_ver.log"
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
verify reord   GGML_GAUDI_GEMV_SP_KERNEL=ggml_gemv_q4_0_bias_splp_reord
verify negbias GGML_GAUDI_GEMV_SP_KERNEL=ggml_gemv_q4_0_bias_splp_negbias

echo "== h1058 done ==" | tee -a "$LOG"
