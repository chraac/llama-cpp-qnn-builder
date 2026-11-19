#!/bin/bash
# h549 -- does the 1B's +2.89 % residual live in the I3 q4_K pair
# (8c8afef50 / fcec8fe1a)?
#
# ONE cell per arm, one endpoint tree per invocation (the transport syncs one
# build tree per run). The "both orders" rule is enacted on the HOST side by
# the invocation sequence A, B, B, A; this script tags its log with the
# endpoint and the order slot it was run in.
#
# Cell (plan h549 Item 2): 1B Q4_K_M tg16, -p 0 -n 16, -nkvo 0, claims ON,
# -r 3, -lm dio. Claims are HARD-SET (an empty inherited value is legal but
# the h218/h387 cells hard-set them; =1 is ON).
#
# LUT gate (h525): a fresh --output tree faults the card without the runtime
# LUT arena. The first arm of each endpoint runs a tiny verbose load and must
# print the run's own `TPC function LUT arena` line; the later arm proves the
# files are still there. An ABSENT line voids the arm.
#
# Pre-registered decision (plan Item 2):
#   |B - A| >= 1 % (the 1B band) AND the direction reproduces in the reversed
#     order  => the step is attributed to the interval; name the commit.
#   < 1 % in both orders => the step is NOT in this pair.
#   separates but reverses => the answer is the band, not the commit (h462).
#
# Usage (inside the device container, cwd /mnt/build_gaudi):
#   ./h549_probe.sh <a|b> <fwd|rev>
# A MOCK attestation, a missing hlthunk attestation or a device fault
# voids/blocks the arm; a fault stops the lane (0 faults budgeted).
set -u

[ -d /mnt/build_gaudi ] || { echo "h549: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1

EP="${1:-}"; ORDER="${2:-}"
case "$EP" in a|b) ;; *) echo "usage: $0 <a|b> <fwd|rev>" >&2; exit 2 ;; esac
case "$ORDER" in fwd|rev) ;; *) echo "usage: $0 <a|b> <fwd|rev>" >&2; exit 2 ;; esac

MKM=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
MQ0=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
CLAIM_ENV="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1"

FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|llama_bench: error'

attest() { # $1 = log
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || {
        echo "  !! NO DEVICE ATTESTATION -- not a Gaudi2 run ($1)" >&2; return 1; }
    if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
        echo "  !! MOCK LAUNCHER -- nothing was computed ($1)" >&2; return 1
    fi
    grep -m1 '\[gaudi-device\] hlthunk launcher: card' "$1" | sed 's/^/  /'
    return 0
}

fault_gate() { # $1 = log, $2 = rc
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

lut_files() { # hard gate on the staged arena
    local a=kernels/tpc_func_lut.bin b=kernels/tpc_func_lut32.bin
    if [ ! -f "$a" ] || [ ! -f "$b" ]; then
        echo "  !! LUT arena incomplete -- refusing to load a model (h525)" >&2
        exit 1
    fi
    echo "  LUT files: $(stat -c %s "$a") B / $(stat -c %s "$b") B"
}

lut_proof() { # a tiny verbose load that must print the runtime arena line
    local log="$OUT/h549_lut_${EP}.${REV}.log" rc
    echo "=== h549 LUT proof endpoint $EP rev $REV log: $log ==="
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    env $CLAIM_ENV ./llama-bench -v -m "$MQ0" -p 0 -n 2 -ngl 99 -nkvo 0 -r 1 \
        -lm dio > "$log" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    if grep -q 'TPC function LUT arena' "$log"; then
        grep -m1 'TPC function LUT arena' "$log" | sed 's/^/  LUT RUN: /'
    elif grep -q 'no TPC function LUTs' "$log"; then
        echo "  !! runtime reports NO LUTs -- refusing to measure (h525)" >&2
        return 1
    else
        echo "  !! no LUT arena line in the verbose run -- cannot prove the LUT" >&2
        return 1
    fi
}

ts_of() { # $1 = log, $2 = test; row ends "| <test> | <mean> ± <sd> |"
    awk -F'|' -v t="$2" '
        NF >= 3 { tc = $(NF-2); gsub(/^[ \t]+|[ \t]+$/, "", tc) }
        NF >= 3 && tc == t { v = $(NF-1); gsub(/^[ \t]+|[ \t]+$/, "", v); print v; exit }
    ' "$1"
}

cell() {
    local log="$OUT/h549_${EP}_${ORDER}.${REV}.log" rc row ts ms
    [ -f "$MKM" ] || { echo "  !! model missing: $MKM" >&2; return 1; }
    echo "=== h549 cell endpoint $EP order $ORDER (rev $REV) log: $log ==="
    echo "  LUT: $(ls kernels/tpc_func_lut*.bin 2>/dev/null | tr '\n' ' ')"
    echo "  claims env: $CLAIM_ENV"
    echo "  cell: -m Q4_K_M -p 0 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    env $CLAIM_ENV ./llama-bench -m "$MKM" -p 0 -n 16 -ngl 99 -nkvo 0 -r 3 \
        -lm dio > "$log" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    row="$(grep -E '^\| .*\| +tg16 +\|' "$log")"
    [ -n "$row" ] || { echo "  !! no tg16 row (empty run?)" >&2; tail -10 "$log" | sed 's/^/    /' >&2; return 4; }
    echo "  row: $row"
    ts="$(ts_of "$log" tg16)"
    ms="$(awk -v t="$ts" 'BEGIN{print 1000.0/t}')"
    echo "  MEASURED endpoint $EP order $ORDER: $ts t/s  ($(printf '%.4f' "$ms") ms/token)"
}

echo "### h549 endpoint $EP order $ORDER -- rev $REV"
echo "  tree: $(pwd)"
lut_files
if [ "$ORDER" = fwd ]; then
    lut_proof || { echo "  !! LUT proof failed -- no cell" >&2; exit 1; }
    echo
fi
cell
exit $?
