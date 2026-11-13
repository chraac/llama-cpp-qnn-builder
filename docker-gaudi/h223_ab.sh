#!/bin/bash
# h223 -- the 128-row q4_0 plane A/B at the fixture level (single TPC, sweep-7
# med_us). The shipped anchor is re-measured in the SAME container as the new
# arm so the delta is attributable (no cross-run drift).
#
#   zp_base       shipped 256-row int32+zp body (GGML_GAUDI_SPMU_Q4X_BODY=q4_0_zp),
#                 the 416.80 us anchor. Standard plane.
#   restructured  the new 512-row / RB=4 / packed-plane / real-index / acc16-zp
#                 body (GGML_SPMU_Q4X_KERNEL=ggml_gemv_q4_0_blk128shuf). The
#                 fixture builds the matching packed activation + weight planes
#                 keyed on this kernel-name prefix (gaudi-bringup ~8322).
#
# restructured_noshuf (the scalar-broadcast control) is NOT run: it needs a
# distinct scalar-broadcast kernel ELF that this session did not build (the
# build budget is spent). Recorded as not-run in the outcome.
#
# Run inside the device container with cwd = the build tree:
#   bash run_device.sh --host <card> -- ./h223_ab.sh
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT" || exit 1

q4() {
    local label="$1"; shift
    local log="$OUT/h223_${label}.${REV}.log"
    echo "===== $label ====="
    env GAUDI_SPMU_SWEEP=24 GAUDI_SPMU_RUNS=100 GAUDI_SPMU_STIM=q4x \
        GAUDI_Q4X_K=14336 GAUDI_Q4X_N=4096 "$@" \
        ./gaudi-bringup spmu_probe > "$log" 2>&1
    local rc=$?
    grep -E "sweep +7 \||stimulus: kernel|spot-check|spot FAIL|hlthunk launcher|MOCK launcher" "$log" | head -10
    echo "exit $rc (log $log)"
    return $rc
}

q4 zp_base      GAUDI_SPMU_Q4X_BODY=q4_0_zp
q4 restructured GAUDI_SPMU_Q4X_KERNEL=ggml_gemv_q4_0_blk128shuf
echo "===== H223 AB DONE"
