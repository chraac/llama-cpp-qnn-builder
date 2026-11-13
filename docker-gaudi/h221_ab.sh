#!/bin/bash
# h221 -- the q4_0 zp decode 4-bit unpack as ONE convert.u4.
#
# wright's syn_qmm.c (CHUNK_P4) unpacks a 256-byte 4-bit plane with a single
# `convert.u4 all_lanes target_type=uint8`, which splits the register into
# all-low-nibbles (.v1) and all-high-nibbles (.v2) -- exactly this body's two
# weight planes. It is layout-preserving: no repack, no fixture row map, and
# the arithmetic is bit-exact, so the spot-check gates every arm.
#
#   zp_base   the shipped body (post-h209 epilogue)
#   u4_base   the probe source with U4CVT=0 (control: proves the probe
#             reproduces the shipped body, so u4's delta is the unpack alone)
#   u4        the probe source with U4CVT=1 (candidate)
#
#   bash run_device.sh --build-dir ../build_gaudi -- ./h221_ab.sh
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT" || exit 1

q4() {
    local label="$1"; shift
    local log="$OUT/h221_${label}.${REV}.log"
    echo "===== $label ====="
    env GAUDI_SPMU_SWEEP=24 GAUDI_SPMU_RUNS=100 GAUDI_SPMU_STIM=q4x \
        GAUDI_Q4X_K=14336 GAUDI_Q4X_N=4096 "$@" \
        ./gaudi-bringup spmu_probe > "$log" 2>&1
    local rc=$?
    grep -E "sweep +7 \||stimulus: kernel|spot-check|spot FAIL" "$log" | head -8
    echo "exit $rc (log $log)"
}

q4 zp_base GAUDI_SPMU_Q4X_BODY=q4_0_zp
q4 u4_base GAUDI_SPMU_Q4X_KERNEL=ggml_gemv_q4_0_u4cvt_base
q4 u4      GAUDI_SPMU_Q4X_KERNEL=ggml_gemv_q4_0_u4cvt
echo "===== H221 U4CVT AB DONE"
