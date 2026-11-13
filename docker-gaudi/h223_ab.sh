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
# distinct scalar-broadcast kernel ELF and the phase-2 build budget went to the
# parity-fix rebuild. Recorded as not-run in the outcome.
#
# The build's gtest logs (written by build_in_container.sh into
# /mnt/build_gaudi/logs/) are copied into the run log here so the "all green"
# claim has a fetched path instead of a console line.
#
# Run inside the device container with cwd = the build tree:
#   bash run_device.sh --host <card> -- ./h223_ab.sh
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT" || exit 1

GT="$OUT/h223_gtests.${REV}.log"
# Only this build's logs: build_gaudi/logs/ is never cleaned, and two stale
# files (sim-gemv_q4_0_split4.log Oct 31, sim-ssm_conv_f32.log Nov 4) contain
# old FAILED lines that the build's gtest list does not even run.
{
    echo "=== gaudi gtest suite, build rev $REV (logs from /mnt/build_gaudi/logs) ==="
    find /mnt/build_gaudi/logs -maxdepth 1 -name '*.log' -mmin -90 -print | sort | while read -r f; do
        case "$(basename "$f")" in
            test-gaudi-*|sim-*|test-tpc-elf-extract.log) ;;
            *) continue ;;
        esac
        echo "--- $(basename "$f") ---"
        tail -n 3 "$f"
    done
    echo "=== totals over this build's logs ==="
    grep -hE "^\[  PASSED  \] [0-9]+ tests?" /mnt/build_gaudi/logs/test-* /mnt/build_gaudi/logs/sim-* 2>/dev/null \
        | awk '{s+=$4} END {print "PASSED_TOTAL", s+0}'
    echo "=== test-gaudi-q8-repack.log (full) ==="
    cat /mnt/build_gaudi/logs/test-gaudi-q8-repack.log
} > "$GT" 2>&1
grep -E "PASSED_TOTAL|\[  FAILED  \]|Repack" "$GT" | tail -20
echo "gtests log: $GT"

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
