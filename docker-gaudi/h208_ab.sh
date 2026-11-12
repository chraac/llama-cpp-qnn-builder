#!/bin/bash
# h208 -- the FAIR accumulator-width A/B: int16 with the zero point in the MAC.
#
# h204 compared the shipped int32+zp body against an int16 body that did the
# -8 explicitly (2 sub.i8 per j-step). This driver adds the fair form
# (ACC16_ZP=1: raw nibbles, v_i8_mac_x2_zp_acc16_b(..., -8, iac)) beside the
# h204 control, so one container gives the whole attribution:
#   zp_base      shipped int32 + zp MAC      (the 431.73 us reference)
#   acc16_u8     h204 int16 + explicit subs  (the 788.41 us control)
#   acc16zp_u8   int16 + zp MAC, unroll 8    (the candidate)
#   acc16zp_u4   int16 + zp MAC, unroll 4
#
# All arms: q4x fixture, K=14336 N=4096, single-TPC, spot-check gated (no
# NOSCHECK -- a wrong plane must not become a fingerprint). The fixture's
# per-kernel acc16 row map applies to the acc16c2zp names by prefix.
#
# Run inside the device container with cwd = the build tree:
#   bash run_device.sh --build-dir ../build_gaudi -- ./h208_ab.sh
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT" || exit 1

q4() {
    local label="$1"; shift
    local log="$OUT/h208_${label}.${REV}.log"
    echo "===== $label ====="
    env GAUDI_SPMU_SWEEP=24 GAUDI_SPMU_RUNS=100 GAUDI_SPMU_STIM=q4x \
        GAUDI_Q4X_K=14336 GAUDI_Q4X_N=4096 "$@" \
        ./gaudi-bringup spmu_probe > "$log" 2>&1
    local rc=$?
    grep -E "sweep +7 \||stimulus: kernel|spot-check|spot FAIL" "$log" | head -8
    echo "exit $rc (log $log)"
}

q4 zp_base    GAUDI_SPMU_Q4X_BODY=q4_0_zp
q4 acc16_u8   GAUDI_SPMU_Q4X_KERNEL=ggml_gemv_q4_0_acc16c2_u8
q4 acc16zp_u8 GAUDI_SPMU_Q4X_KERNEL=ggml_gemv_q4_0_acc16c2zp_u8
q4 acc16zp_u4 GAUDI_SPMU_Q4X_KERNEL=ggml_gemv_q4_0_acc16c2zp_u4
# h208 ablation ladder (wrong arithmetic by design; timing only):
#   abl_mac  = fair body minus widen/merge/scale (raw short stores)
#   abl_skel = fair body minus the MAC (load/nibble skeleton, raw char stores)
q4 abl_mac    GAUDI_Q4X_NOSCHECK=1 GAUDI_SPMU_Q4X_KERNEL=ggml_gemv_q4_0_acc16c2zp_u8_abl_mac
q4 abl_skel   GAUDI_Q4X_NOSCHECK=1 GAUDI_SPMU_Q4X_KERNEL=ggml_gemv_q4_0_acc16c2zp_u8_abl_skel
echo "===== ACC16 ZP AB DONE"
