#!/bin/bash
# h601 -- the class-table cell-variance rule: 3 pp512 cells at one rev,
# n=5 reps each, per-cell median, on a PROFILING build.
#
# WHAT THIS SETTLES
#   h560 spread GDN 8.8 % and the 2nd split 13.4 % over four cells at one
#   code family; the pre-registered rule (h581, carried unchanged) says a
#   share is quotable to width x only if its 3-cell spread at one rev is
#   <= x, and any class spreading > 10 % is retired from shares permanently.
#   This is the rule's FIRST execution (h581/h592 never ran it).
#
# ARMS (one program each; one process per 27B cell)
#   lut    1B Q4_0 verbose tiny load -> the `TPC function LUT arena` line
#   cell1  27B pp512 -p 512 -n 0 -ngl 99 -nkvo 1 -r 5 -v, profiling csv
#   cell2  same, second process
#   cell3  same, third process
#
# Statistic: per-cell MEDIAN of the 5 reps (each rep = one warm pp512 pass).
# llama-bench's default warmup pass is the cold first pass; the parser's
# `--warmup 1` drops it (h560's basis). The profiling build is a DIFFERENT
# binary: its levels are never quoted against a clean build.
# A MOCK attestation, a missing LUT arena or a device fault voids the arm.
# Usage: ./h601_probe.sh lut | cell1 | cell2 | cell3
set -u

[ -d /mnt/build_gaudi ] || { echo "h601: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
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

# h525: a tree without the runtime LUT arena faults the card on the first
# model load. Refuse before loading anything.
lut_gate() {
    local a=/mnt/build_gaudi/kernels/tpc_func_lut.bin b=/mnt/build_gaudi/kernels/tpc_func_lut32.bin
    echo "  LUT arena: $(ls /mnt/build_gaudi/kernels/tpc_func_lut*.bin 2>/dev/null | tr '\n' ' ')"
    if [ ! -f "$a" ] || [ ! -f "$b" ]; then
        echo "  !! LUT arena incomplete -- refusing to load a model (h525)" >&2; return 1
    fi
    return 0
}

quiet_gate() {
    command -v hl-smi >/dev/null 2>&1 || { echo "  hl-smi not in container (host gate applied)"; return 0; }
    echo "  hl-smi: $(hl-smi --format=csv -Q index,memory.used 2>&1 | tail -1)"
}

lut_arm() {
    local log="$OUT/h601_lut.$REV.log" rc
    [ -f "$MQ0" ] || { echo "  !! model missing: $MQ0" >&2; return 1; }
    echo "=== h601 lut proof (1B Q4_0, verbose tiny load) rev $REV log: $log ==="
    lut_gate || return 1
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

cell_arm() {
    local n="$1"
    local log="$OUT/h601_prof512.$REV.cell$n.log" csv="$OUT/h601_prof512.$REV.cell$n.csv" rc
    [ -f "$M27" ] || { echo "  !! model missing: $M27" >&2; return 1; }
    rm -f "$csv"
    echo "=== h601 pp512 cell $n (27B, profiling) rev $REV log: $log csv: $csv ==="
    lut_gate || return 1
    quiet_gate
    echo "  cell: -p 512 -n 0 -ngl 99 -nkvo 1 -r 5 -v -lm dio (one 27B load, one process)"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    GGML_GAUDI_PROFILE="$csv" GGML_SCHED_DEBUG=2 \
        ./llama-bench -m "$M27" -p 512 -n 0 -ngl 99 -nkvo 1 -r 5 -v -lm dio > "$log" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    echo "  csv rows: $(wc -l < "$csv" 2>/dev/null || echo 0)"
    grep -E '^\| (qwen|Qwen)' "$log" | sed 's/^/    /'
    grep -m1 '^build:' "$log" | sed 's/^/    /'
    grep -m1 '^main: ' "$log" 2>/dev/null | sed 's/^/    /' || true
    echo "  parse: python -I docker-gaudi/tools/prefill_classes.py --warmup 1 <csv> <log>"
}

case "${1:-}" in
    lut)   lut_arm ;;
    cell1) cell_arm 1 ;;
    cell2) cell_arm 2 ;;
    cell3) cell_arm 3 ;;
    *) echo "usage: $0 lut|cell1|cell2|cell3" >&2; exit 2 ;;
esac
