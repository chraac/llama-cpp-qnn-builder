#!/bin/bash
# h251 -- the q4_K gate+up PAIR body: convert.u4 unpack (Item 1) + x2 f32
# epilogue (Item 2), applied to BOTH projection branches. The single-projection
# q4x fixture cannot launch the pair (7 buffers / 1 output), so this uses the
# pair-capable stimulus GAUDI_SPMU_STIM=q4x_gu: the production 11-record
# descriptor (9 inputs / 2 outputs, index space dim0 = 2*nrb) on one TPC.
#
# GAUDI_Q4X_GU_KERNEL is the raw kernel name; the loader strips "ggml_" and
# appends "_gaudi2.o", so the control arm is the SHIPPED pair ELF:
#
#   shipped   ggml_gemv_q4_k_lanes_gu               (111 cw / Load 68 / SPU 88 / VPU 89)
#   u4_base   ggml_gemv_q4_k_lanes_gu_u4cvt_base    (U4CVT=0, EPI_X2=0)
#   u4        ggml_gemv_q4_k_lanes_gu_u4cvt         (U4CVT=1, EPI_X2=0)
#   u4_epi    ggml_gemv_q4_k_lanes_gu_u4cvt_epix2   (U4CVT=1, EPI_X2=1)
#   epi       ggml_gemv_q4_k_lanes_gu_epix2         (U4CVT=0, EPI_X2=1)
#
# Shape K=14336 N=4096 as in h221/h248. A cw win with no time win is a result.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT" || exit 1

gu() {
    local label="$1"; shift
    local log="$OUT/h251_${label}.${REV}.log"
    echo "===== $label ====="
    env GAUDI_SPMU_SWEEP=24 GAUDI_SPMU_RUNS=100 GAUDI_SPMU_STIM=q4x_gu \
        GAUDI_Q4X_K=14336 GAUDI_Q4X_N=4096 "$@" \
        ./gaudi-bringup spmu_probe > "$log" 2>&1
    local rc=$?
    grep -E "sweep +7 \||q4x_gu stimulus|spot-check|spot FAIL" "$log" | head -8
    echo "exit $rc (log $log)"
}

gu shipped GAUDI_Q4X_GU_KERNEL=ggml_gemv_q4_k_lanes_gu
gu u4_base GAUDI_Q4X_GU_KERNEL=ggml_gemv_q4_k_lanes_gu_u4cvt_base
gu u4      GAUDI_Q4X_GU_KERNEL=ggml_gemv_q4_k_lanes_gu_u4cvt
gu u4_epi  GAUDI_Q4X_GU_KERNEL=ggml_gemv_q4_k_lanes_gu_u4cvt_epix2
gu epi     GAUDI_Q4X_GU_KERNEL=ggml_gemv_q4_k_lanes_gu_epix2
echo "===== H251 PAIR AB DONE"
