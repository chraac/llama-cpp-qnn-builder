#!/bin/bash
# h248 -- the q4_K decode body: convert.u4 unpack (Item 1) + x2 f32 epilogue
# (Item 2). Same harness as h221's q4_0 A/B: GAUDI_SPMU_Q4X_BODY selects the
# body alias explicitly, so the control arm is the probe source with U4CVT=0
# (it must reproduce the shipped census), not the script's exit code.
#
#   shipped   GAUDI_SPMU_Q4X_BODY=q4_k               (ggml_gemv_q4_k_lanes)
#   u4_base   q4_k_u4cvt_base                        (U4CVT=0, EPI_X2=0)
#   u4        q4_k_u4cvt                             (U4CVT=1, EPI_X2=0)
#   u4_epi    q4_k_u4cvt_epix2                       (U4CVT=1, EPI_X2=1)
#   epi       q4_k_epix2                             (U4CVT=0, EPI_X2=1)
#
# Shape K=14336 N=4096 as in h221. A cw win with no time win is a result.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT" || exit 1

q4() {
    local label="$1"; shift
    local log="$OUT/h248_${label}.${REV}.log"
    echo "===== $label ====="
    env GAUDI_SPMU_SWEEP=24 GAUDI_SPMU_RUNS=100 GAUDI_SPMU_STIM=q4x \
        GAUDI_Q4X_K=14336 GAUDI_Q4X_N=4096 "$@" \
        ./gaudi-bringup spmu_probe > "$log" 2>&1
    local rc=$?
    grep -E "sweep +7 \||stimulus: kernel|spot-check|spot FAIL" "$log" | head -8
    echo "exit $rc (log $log)"
}

q4 shipped GAUDI_SPMU_Q4X_BODY=q4_k
q4 u4_base GAUDI_SPMU_Q4X_BODY=q4_k_u4cvt_base
q4 u4      GAUDI_SPMU_Q4X_BODY=q4_k_u4cvt
q4 u4_epi  GAUDI_SPMU_Q4X_BODY=q4_k_u4cvt_epix2
q4 epi     GAUDI_SPMU_Q4X_BODY=q4_k_epix2
echo "===== H248 U4CVT AB DONE"
