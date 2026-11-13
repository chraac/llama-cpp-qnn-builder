#!/bin/bash
# h254 -- the q4_K gate+up PAIR edit applied IN PLACE to the production body
# (gemv_q4_k_lanes_gu_gaudi2.c): the convert.u4 unpack (Item 1) + the x2 f32
# epilogue (Item 2), applied to BOTH projection branches through the shared
# J_STEP / PROJ macros. This card A/B proves the BUILT production artifact is
# bit-exact with the h251 probe pair and carries its measured -5.62 %.
#
# GAUDI_Q4X_GU_KERNEL is the raw kernel name; the loader strips "ggml_" and
# appends "_gaudi2.o". The two probe refs are the h251 ELFs, still built:
#
#   prior  ggml_gemv_q4_k_lanes_gu_u4cvt_base   (U4CVT=0, EPI_X2=0) = the
#          pre-edit shipped pair form            (111 cw / Load 68 / SPU 88 / VPU 89)
#   ref    ggml_gemv_q4_k_lanes_gu_u4cvt_epix2  (U4CVT=1, EPI_X2=1) = the
#          h251 probe pair, the exact target code
#   new    ggml_gemv_q4_k_lanes_gu              (the in-place production body)
#
# Expected: new == ref bit-exact (spot-check) and new vs prior measures the
# h251 win; a cw win with no time win is a result.
#
# Shape K=14336 N=4096 as in h221/h248/h251.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT" || exit 1

gu() {
    local label="$1"; shift
    local log="$OUT/h254_${label}.${REV}.log"
    echo "===== $label ====="
    env GAUDI_SPMU_SWEEP=24 GAUDI_SPMU_RUNS=100 GAUDI_SPMU_STIM=q4x_gu \
        GAUDI_Q4X_K=14336 GAUDI_Q4X_N=4096 "$@" \
        ./gaudi-bringup spmu_probe > "$log" 2>&1
    local rc=$?
    grep -E "sweep +7 \||q4x_gu stimulus|spot-check|spot FAIL" "$log" | head -8
    echo "exit $rc (log $log)"
}

gu prior GAUDI_Q4X_GU_KERNEL=ggml_gemv_q4_k_lanes_gu_u4cvt_base
gu ref   GAUDI_Q4X_GU_KERNEL=ggml_gemv_q4_k_lanes_gu_u4cvt_epix2
gu new   GAUDI_Q4X_GU_KERNEL=ggml_gemv_q4_k_lanes_gu
echo "===== H254 IN-PLACE PAIR AB DONE"
