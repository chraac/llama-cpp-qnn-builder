#!/bin/bash
# h1082 / h1072 -- the exact-rung card driver: one command, four arms, asserted.
#
#   h1072_exact_gate.sh <anchor|control|twin|negbias|all>
#
# PASS contract (item 0 of h1082):
#   anchor  : FusedNormScale, record RMS_NORM_SCALE absent, verify on -> PASS, max_ulp == 0
#   control : BiasSoftplusScale sweep 4096, GEMV_SP=1, no kernel override -> PASS (max_abs <= 2^-19)
#   twin    : BiasSoftplusScale, GEMV_SP_KERNEL=..splp_reord        -> FAIL (h1047 class)
#   negbias : BiasSoftplusScale, GEMV_SP_KERNEL=..splp_negbias      -> FAIL (h1058 class)
# `all` returns 0 iff all four match. A GTEST_SKIP is NOT a pass.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1072_exact_gate: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1082_exact_gate.$REV.log"; : > "$LOG"
BIN=./test-gaudi-exact-device
FILT='GaudiExactDevice.BiasSoftplusScale'
ANCH='GaudiExactDevice.FusedNormScale'
D="$OUT/h1082.dump"; DA="$OUT/h1082_anchor.dump"

echo "== h1082 exact-gate driver rev=$REV arm=${1:-all} ==" | tee -a "$LOG"

# verdict <logfile> -> PASS | FAIL | SKIPPED   (reads the gtest markers, not just rc)
verdict() {
    local log=$1
    if grep -aq '\[  SKIPPED \]' "$log"; then echo "SKIPPED"; return; fi
    if grep -aq 'moved an absolute\|moved a relative' "$log"; then echo "FAIL"; return; fi
    if grep -aq '\[  PASSED  \]' "$log"; then echo "PASS"; return; fi
    echo "FAIL"
}

record_anchor() {
    env GAUDI_EXACT_DUMP="$DA" GAUDI_EXACT_PHASE=record \
        "$BIN" --gtest_filter="$ANCH" > "$OUT/h1082_anchor_rec.log" 2>&1
    echo "  anchor record rc=$?" | tee -a "$LOG"
}
record_softplus() {
    env GAUDI_EXACT_DUMP="$D" GAUDI_EXACT_PHASE=record GAUDI_EXACT_SWEEP=4096 \
        "$BIN" --gtest_filter="$FILT" > "$OUT/h1082_rec.log" 2>&1
    echo "  bias record rc=$?" | tee -a "$LOG"
}

arm_anchor() {
    env GAUDI_EXACT_DUMP="$DA" GAUDI_EXACT_PHASE=verify GGML_GAUDI_RMS_NORM_SCALE=1 \
        "$BIN" --gtest_filter="$ANCH" > "$OUT/h1082_anchor.log" 2>&1
    local v; v=$(verdict "$OUT/h1082_anchor.log")
    local ulp; ulp=$(grep -aoE 'fused-norm-scale n_diff=[0-9]+ first=[-0-9]+ max_ulp=[0-9]+' "$OUT/h1082_anchor.log" | head -1)
    echo "[anchor] got $v ($ulp)" | tee -a "$LOG"
    [ "$v" = "PASS" ] && echo "$ulp" | grep -q 'max_ulp=0'
}

# arm_softplus <tag> <expect PASS|FAIL> [extra env...]
arm_softplus() {
    local tag=$1 expect=$2; shift 2
    env GAUDI_EXACT_DUMP="$D" GAUDI_EXACT_PHASE=verify GAUDI_EXACT_SWEEP=4096 GGML_GAUDI_GEMV_SP=1 "$@" \
        "$BIN" --gtest_filter="$FILT" > "$OUT/h1082_${tag}.log" 2>&1
    local v; v=$(verdict "$OUT/h1082_${tag}.log")
    local m; m=$(grep -aoE 'sweep=4096 n_diff=[0-9]+ first=[-0-9]+ max_ulp=[0-9]+ max_abs=[^ ]+ max_rel=[^ ]+' "$OUT/h1082_${tag}.log" | head -1)
    echo "[$tag] want $expect got $v  ($m)" | tee -a "$LOG"
    [ "$v" = "$expect" ]
}

run_control() { record_softplus; arm_softplus control PASS; }
run_twin()    { arm_softplus twin    FAIL GGML_GAUDI_GEMV_SP_KERNEL=ggml_gemv_q4_0_bias_splp_reord; }
run_negbias() { arm_softplus negbias FAIL GGML_GAUDI_GEMV_SP_KERNEL=ggml_gemv_q4_0_bias_splp_negbias; }

rc_all=0
case "${1:-all}" in
    anchor)  record_anchor; arm_anchor || rc_all=1 ;;
    control) record_softplus; arm_softplus control PASS || rc_all=1 ;;
    twin)    record_softplus; arm_softplus twin    FAIL GGML_GAUDI_GEMV_SP_KERNEL=ggml_gemv_q4_0_bias_splp_reord || rc_all=1 ;;
    negbias) record_softplus; arm_softplus negbias FAIL GGML_GAUDI_GEMV_SP_KERNEL=ggml_gemv_q4_0_bias_splp_negbias || rc_all=1 ;;
    all|*)
        record_anchor
        record_softplus
        arm_anchor   || rc_all=1
        arm_softplus control PASS || rc_all=1
        arm_softplus twin    FAIL GGML_GAUDI_GEMV_SP_KERNEL=ggml_gemv_q4_0_bias_splp_reord || rc_all=1
        arm_softplus negbias FAIL GGML_GAUDI_GEMV_SP_KERNEL=ggml_gemv_q4_0_bias_splp_negbias || rc_all=1
        ;;
esac

if [ $rc_all -eq 0 ]; then echo "== h1082 RESULT: PASS (all arms match) ==" | tee -a "$LOG"
else echo "== h1082 RESULT: FAIL (an arm differed from the contract) ==" | tee -a "$LOG"; fi
exit $rc_all
