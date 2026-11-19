#!/bin/bash
# h560 -- the class table at the ship: one profiled pp512 cell on the
# then-current tip, parsed on the `--warmup 1` one-pass basis.
#
# WHAT THIS SETTLES
#   Every §7 prefill share descends from the 2d88d855c table (h531). h552
#   re-anchored it at 0a1a2e02f (window 4,976.46: GDN 539.1, 2nd 310.3,
#   tower 266.1, d2h 505.5, enqueue 78.0) and then shipped a change that
#   moves exactly one row: d2h 505.5 -> 314.8 ms. The ship's own table
#   exists only as raw CSVs. This arm produces the fresh CSV that turns it
#   into a published one-pass table.
#
# Basis: prefill_classes.py --warmup 1 (window ~4.78 s, f1/f4 PASS). Do NOT
# publish the default 2-pass window (9,488.59 ms) -- it leaves f1/f4
# "not measured".
#
# ARMS (one program each)
#   lut     1B Q4_0 verbose tiny load -> the `TPC function LUT arena` line
#   prof512 27B pp512, -p 512 -n 0 -r 2 -nkvo 1 -v, GGML_GAUDI_PROFILE=<csv>
#           + GGML_SCHED_DEBUG=2 (the split dump prefill_classes.py needs)
#
# The profiling build is a DIFFERENT binary: its levels are never quoted
# against a clean build. A MOCK attestation, a missing hlthunk attestation
# or a device fault voids the arm.
# Usage: ./h560_probe.sh lut | prof512
set -u

[ -d /mnt/build_gaudi ] || { echo "h560: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1

M27=models/Qwen3.8-27B-q4.gguf
MQ0=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf

FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|llama_bench: error'

attest() {
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || {
        echo "  !! NO DEVICE ATTESTATION -- not a Gaudi2 run ($1)" >&2; return 1; }
    if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
        echo "  !! MOCK LAUNCHER -- nothing was computed ($1)" >&2; return 1
    fi
    grep -m1 '\[gaudi-device\] hlthunk launcher: card' "$1" | sed 's/^/  /'
    return 0
}

fault_gate() {
    if grep -Eq "$FAULT_RE" "$1"; then
        echo "  RESULT: DEVICE FAULT (verbatim):"
        grep -nE 'not completed|no pass snapshot|LIN_DMA|repack|upload failed|ioctl failed|submit rejected|llama_bench: error' "$1" | sed 's/^/    /'
        return 3
    fi
    if [ "$2" -ne 0 ]; then
        echo "  RESULT: FAIL (exit $2, not a known fault). Tail:" >&2
        tail -20 "$1" | sed 's/^/    /' >&2
        return "$2"
    fi
    return 0
}

lut_arm() {
    local log="$OUT/h560_lut.$REV.log" rc
    [ -f "$MQ0" ] || { echo "  !! model missing: $MQ0" >&2; return 1; }
    echo "=== h560 lut proof (1B Q4_0, verbose tiny load) rev $REV log: $log ==="
    echo "  LUT files: $(ls kernels/tpc_func_lut*.bin 2>/dev/null | tr '\n' ' ')"
    ./llama-bench -v -m "$MQ0" -p 0 -n 2 -ngl 99 -nkvo 0 -r 1 -lm dio > "$log" 2>&1
    rc=$?
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    if grep -q 'TPC function LUT arena' "$log"; then
        grep -m1 'TPC function LUT arena' "$log" | sed 's/^/  LUT RUN: /'
    elif grep -q 'no TPC function LUTs' "$log"; then
        echo "  !! runtime reports NO LUTs -- refusing to run (h525)" >&2
        return 1
    else
        echo "  !! no LUT arena line in the verbose run -- cannot prove the LUT" >&2
        return 1
    fi
}

prof_arm() {
    local log="$OUT/h560_prof512.$REV.log" csv="$OUT/h560_prof512.$REV.csv" rc
    [ -f "$M27" ] || { echo "  !! model missing: $M27" >&2; return 1; }
    rm -f "$csv"
    echo "=== h560 pp512 profiled (27B) rev $REV log: $log csv: $csv ==="
    echo "  cell: -p 512 -n 0 -ngl 99 -nkvo 1 -r 2 -v (one 27B load)"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    GGML_GAUDI_PROFILE="$csv" GGML_SCHED_DEBUG=2 \
        ./llama-bench -m "$M27" -p 512 -n 0 -ngl 99 -nkvo 1 -r 2 -v -lm dio > "$log" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    echo "  csv rows: $(wc -l < "$csv" 2>/dev/null || echo 0)"
    grep -E '^\| (qwen|Qwen)' "$log" | sed 's/^/    /'
    grep -m1 '^build:' "$log" | sed 's/^/    /'
    echo "  parse: python -I docker-gaudi/tools/prefill_classes.py --warmup 1 <csv> <log>"
}

case "${1:-}" in
    lut)     lut_arm ;;
    prof512) prof_arm ;;
    *) echo "usage: $0 lut|prof512" >&2; exit 2 ;;
esac
