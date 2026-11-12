#!/bin/bash
# h204 -- the acc16+c2 chain-split A/B, correct arithmetic, spot-check gated.
# A committed copy of build_gaudi/acc16_ab_20261112.sh with the spot-check
# failure lines kept in the filter (the original's grep hid the got/want rows).
#
# Every arm runs the q4_0 fixture at K=14336 N=4096 single-TPC and prints the
# sweep-7 point (the body-level gate's 431.89 us zp baseline). The acc16 arms
# use the h204 per-kernel row map (GAUDI_SPMU_Q4X_KERNEL prefix
# ggml_gemv_q4_0_acc16c2 -> lane = 128*(p&1) + (p>>1)); the zp baseline keeps
# the shipped int32 map. A wrong plane must not become a fingerprint: the
# spot-check is the gate and GAUDI_Q4X_NOSCHECK is never set.
#
# Run inside the device container with cwd = the build tree:
#   bash run_device.sh --build-dir ../build_gaudi -- ./h204_ab.sh
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT" || exit 1

q4() {
    local label="$1"; shift
    local log="$OUT/h204_${label}.${REV}.log"
    echo "===== $label ====="
    env GAUDI_SPMU_SWEEP=24 GAUDI_SPMU_RUNS=100 GAUDI_SPMU_STIM=q4x \
        GAUDI_Q4X_K=14336 GAUDI_Q4X_N=4096 "$@" \
        ./gaudi-bringup spmu_probe > "$log" 2>&1
    local rc=$?
    grep -E "sweep +7 \||stimulus: kernel|spot-check|spot FAIL" "$log" | head -8
    echo "exit $rc (log $log)"
}

q4 zp_base  GAUDI_SPMU_Q4X_BODY=q4_0_zp
q4 acc16_u8 GAUDI_SPMU_Q4X_KERNEL=ggml_gemv_q4_0_acc16c2_u8
q4 acc16_u4 GAUDI_SPMU_Q4X_KERNEL=ggml_gemv_q4_0_acc16c2_u4
q4 acc16_u2 GAUDI_SPMU_Q4X_KERNEL=ggml_gemv_q4_0_acc16c2_u2
echo "===== ACC16 AB DONE"
