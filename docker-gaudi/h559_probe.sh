#!/bin/bash
# h559 -- the 1B pre-gu pair: b2f3db311 -> 8c8afef50, both endpoints, both orders.
#
# WHAT THIS SETTLES
#   h549 closed the I3 pair (8c8afef50 -> fcec8fe1a, 0.68 %) and left the
#   gate+up pair edit itself untested as an in-tree build pair. Endpoint A
#   b2f3db311 (h249's x2 dot chain) vs B 8c8afef50 ("apply the q4_K gate+up
#   pair edit in place: both loops 111 -> 102 cw"). The item-0 audit found
#   exactly ONE shipped body in the interval:
#   kernels/gemv_q4_k_lanes_gu_gaudi2.c (the rest is CMake/manifest/
#   spill_budgets, a test probe and a bring-up harness edit).
#
#   Does the pair separate by >= 1 % on 1B Q4_K_M tg16 in BOTH orders? The
#   pair delta is load-bearing; the t/s level is not (-p 32 vs -p 0 caveat).
#
# ARMS (one program each)
#   lut   1B Q4_0 verbose tiny load -> the `TPC function LUT arena` line
#   cell  1B Q4_K_M tg16, -p 0 -n 16 -nkvo 0 with BOTH claim knobs, -r 3
#
# Each endpoint is a separate --output tree; run_device.sh --build-dir picks
# it. Run this script ONCE PER TREE (A and B), then reverse the container
# order and run both again.
#
# Env conventions: the claim knobs are env_on -- empty assignment is OFF and
# the literal "0" is ON. The regime needs them ON (GGML_GAUDI_CLAIM_EXTRA=1
# GGML_GAUDI_CLAIM_DELTA=1, as h394/h549 used).
# Usage: ./h559_probe.sh lut | cell
set -u

[ -d /mnt/build_gaudi ] || { echo "h559: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1

MKM=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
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
    local log="$OUT/h559_lut.$REV.log" rc
    [ -f "$MQ0" ] || { echo "  !! model missing: $MQ0" >&2; return 1; }
    echo "=== h559 lut proof (1B Q4_0, verbose tiny load) rev $REV log: $log ==="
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
        echo "  !! no LUT arena line -- cannot prove the LUT" >&2
        return 1
    fi
}

cell_arm() {
    local log="$OUT/h559_cell.$REV.log" rc
    [ -f "$MKM" ] || { echo "  !! model missing: $MKM" >&2; return 1; }
    echo "=== h559 1B Q4_K_M tg16 (endpoint $REV) log: $log ==="
    echo "  cell: -p 0 -n 16 -ngl 99 -nkvo 0 -r 3; claims ON (EXTRA=1 DELTA=1)"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1 \
        ./llama-bench -m "$MKM" -p 0 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio > "$log" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    grep -E '\| +tg16 +\|' "$log" | sed 's/^/    /'
    grep -m1 '^build:' "$log" | sed 's/^/    /'
}

case "${1:-}" in
    lut)  lut_arm ;;
    cell) lut_arm && cell_arm ;;
    *) echo "usage: $0 lut|cell" >&2; exit 2 ;;
esac
