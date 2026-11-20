#!/bin/bash
# h570 -- the MME dequant pass rate: q4_K (and Q8_0) -> f16 at 17408x5120.
#
# WHAT THIS SETTLES
#   The rate at which a TPC pass turns one layer's q4_K weight matrix into its
#   f16 MME operand. The GEMM it feeds is 346.2 us (512x17408x5120, §11.114).
#   The pass moves 47.8 MiB q4_K (native) or 53.1 MiB (the backend's repacked
#   plane) in + 170 MiB f16 out; at the ~576 GB/s GEMV wall that is ~396-406 us
#   -- more than the GEMM -- so only a <=150 us pass makes option (b), the
#   per-layer f16 ring, pay without overlap. 350-450 us => it is an HBM
#   round-trip pass and (b) cannot pay; between => (b) pays only with overlap
#   (h572's chain question).
#
# IDENTITY (verify before running)
#   binary  build_rev.txt = a3ddffae0 + the h570 probe (dev-intel tree dirty)
#   card    chraac@192.168.1.115, HL-225, real device (hlthunk launcher)
#   probe   gaudi-bringup dequant_perf (kernel dequant_pass / dequant_pass_q8,
#           loaded by name from GGML_GAUDI_KERNEL_PATH; test probes, no op)
#
# ARMS (one container each; model-free, no 27B load -- the staged planes are the
# elementwise pass's bytes and the double reference gates the number)
#   lut   the LUT arena gate + the two probe ELFs present (h525/h134 trap)
#   q4k   20 timed launches, d*sc*q - dmin*m
#   q8    20 timed launches, d*q            (the Item-2 alternative)
#
# A MOCK line or a missing hlthunk attestation voids the run. A device fault is
# recorded verbatim and the arm STOPS (no retry).
# Usage: ./h570_probe.sh lut | q4k | q8
set -u

[ -d /mnt/build_gaudi ] || { echo "h570: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1

arm="${1:-lut}"
LOG="$OUT/h570_${arm}.${REV}.log"

FAULT_RE='tpc_hbw_rresp_err|not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|alloc failed'

case "$arm" in
lut)
    a=/mnt/build_gaudi/kernels/tpc_func_lut.bin
    b=/mnt/build_gaudi/kernels/tpc_func_lut32.bin
    [ -f "$a" ] && [ -f "$b" ] || { echo "  !! LUT arena incomplete -- refusing to launch (h525)" >&2; exit 1; }
    echo "  LUT: func32 $(stat -c %s "$b" 2>/dev/null || echo ?) B / func $(stat -c %s "$a" 2>/dev/null || echo ?) B, rev $REV"
    ls -la kernels/dequant_pass_gaudi2.o kernels/dequant_pass_q8_gaudi2.o 2>/dev/null \
        || { echo "  !! dequant probe ELFs missing -- the build did not produce them" >&2; exit 1; }
    ;;
q4k|q8)
    fmt="$arm"
    echo "  h570 dequant_perf fmt=$fmt rev=$REV -> $LOG"
    GAUDI_DQ_FMT="$fmt" GAUDI_DQ_RUNS=20 GAUDI_DQ_WARMUP=3 \
        ./gaudi-bringup dequant_perf > "$LOG" 2>&1
    rc=$?
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$LOG" || {
        echo "  !! NO DEVICE ATTESTATION -- not a Gaudi2 run ($LOG)" >&2; exit 2; }
    grep -q '\[gaudi-device\] MOCK launcher' "$LOG" && {
        echo "  !! MOCK LAUNCHER -- nothing computed ($LOG)" >&2; exit 2; }
    if grep -Eq "$FAULT_RE" "$LOG"; then
        echo "  RESULT: DEVICE FAULT (verbatim):"
        grep -nE "$FAULT_RE" "$LOG" | sed 's/^/    /'
        exit 3
    fi
    if [ "$rc" -ne 0 ] || ! grep -qE '\[DQ (PASS|VALUES-FAIL)\]' "$LOG"; then
        echo "  RESULT: FAIL (rc=$rc, no [DQ PASS|VALUES-FAIL]). Tail:"
        tail -20 "$LOG" | sed 's/^/    /'
        exit 4
    fi
    grep -q '\[DQ VALUES-FAIL\]' "$LOG" && echo "  !! VALUES FLAGGED: rate is valid (the pass moves the same bytes); the value layout is wrong"
    sed 's/^/  /' "$LOG" | grep -E '\[DQ PERF\]|spot-check|row [0-9]|VALUES-FAIL|hlthunk launcher: card'
    ;;
*)
    echo "usage: h570_probe.sh lut|q4k|q8" >&2
    exit 2
    ;;
esac
