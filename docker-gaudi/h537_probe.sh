#!/bin/bash
# h537 -- does the 1B's +2.89 % residual live in I4 (0e8f5ee09)?
#
# Two endpoint builds (0e8f5ee09^ = pre, 0e8f5ee09 = post), one cell each:
#   1B Q4_K_M tg16, -nkvo 0, claims ON, -r 3, dio, BOTH orders.
# The h533 order arm is reused verbatim (two -m entries per invocation, the row
# order is the pre-registered order) because the 1B cell carries an order
# spread (h533: 1.63 % for Q4_K_M) -- a single arm cannot resolve < 1 %.
#
# PRE-REGISTERED (written before any run)
#   fwd : Q4_K_M then Q4_0        rev : Q4_0 then Q4_K_M
#   cell: -p 0 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio
#   decisions: |post - pre| < 1 %  => the residual is NOT in I4, close it
#              |post - pre| >= 1 % => I4 moves the cell; read the mechanism
#   LUT gate (h525): a fresh --output tree faults without the runtime LUT arena.
#   The run prints its own LUT: line; an ABSENT line voids the arm.
#   A MOCK attestation, a missing [gaudi-device] attestation, or a device fault
#   voids/blocks the arm; a fault stops the lane (0 faults budgeted).
#
# Usage (inside the device container, cwd /mnt/build_gaudi):
#   ./h537_probe.sh <endpoint> all|fwd|rev      endpoint: pre|post
set -u

[ -d /mnt/build_gaudi ] || { echo "h537: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1

ENDPOINT="${1:-}"
ARM="${2:-}"
case "$ENDPOINT" in pre|post) ;; *) echo "usage: $0 <pre|post> <all|fwd|rev>" >&2; exit 2 ;; esac
case "$ARM" in all|fwd|rev) ;; *) echo "usage: $0 <pre|post> <all|fwd|rev>" >&2; exit 2 ;; esac

MKM=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
MQ0=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf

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

run_order() { # $1 = tag (fwd|rev); remaining = model paths in order
    local tag="$1"; shift
    local log="$OUT/h537_${ENDPOINT}_${tag}.${REV}.log" rc m
    local -a margs=()
    for m in "$@"; do margs+=(-m "$m"); done
    echo "=== h537 endpoint $ENDPOINT order $tag (rev $REV) log: $log ==="
    echo "  models (order): $*"
    for m in "$@"; do [ -f "$m" ] || { echo "  !! model missing: $m" >&2; return 1; }; done
    echo "  cell: -p 0 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    # claims ON: no CLAIM_OFF / CLAIM_EXTRA in the environment (the knobs are opt-out)
    ./llama-bench "${margs[@]}" -p 0 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio > "$log" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    attest "$log" || return 1
    echo "  launcher: $(grep -c 'hlthunk launcher: card' "$log") / MOCK: $(grep -c 'MOCK launcher' "$log")"
    if grep -Eq "$FAULT_RE" "$log"; then
        echo "  RESULT: DEVICE FAULT (verbatim):"
        grep -nE 'not completed|no pass snapshot|LIN_DMA|repack|upload failed|ioctl failed|submit rejected|llama_bench: error' "$log" | sed 's/^/    /' || true
        return 3
    fi
    if [ "$rc" -ne 0 ]; then
        echo "  RESULT: FAIL (exit $rc, not a known fault). Tail:" >&2
        tail -20 "$log" | sed 's/^/    /' >&2
        return "$rc"
    fi
    if ! grep -Eq '^\| .*\| +tg16 +\|' "$log"; then
        echo "  RESULT: UNKNOWN -- exit 0 but no tg16 row (empty run?)" >&2
        tail -20 "$log" | sed 's/^/    /' >&2
        return 4
    fi
    echo "  rows (in -m order):"
    grep -E '^\| .*\| +tg16 +\|' "$log" | sed 's/^/    /'
    return 0
}

echo "=== h537 endpoint $ENDPOINT -- rev $REV, arm $ARM ==="
echo "  tree: $(pwd)"
echo "  LUT: $(ls kernels/tpc_func_lut*.bin 2>/dev/null | tr '\n' ' ')"
echo "  claims env: $(env | grep -E '^GGML_GAUDI_CLAIM' | tr '\n' ' ' || true)"
echo "  build: $(grep -m1 '^build:' build_rev.txt 2>/dev/null || true)"

case "$ARM" in
    fwd) run_order fwd "$MKM" "$MQ0" ;;
    rev) run_order rev "$MQ0" "$MKM" ;;
    all)
        run_order fwd "$MKM" "$MQ0" || { rc=$?; echo "### fwd failed (exit $rc) -- stopping before rev" >&2; exit "$rc"; }
        echo
        run_order rev "$MQ0" "$MKM" || { rc=$?; echo "### rev failed (exit $rc)" >&2; exit "$rc"; }
        ;;
esac
exit 0
