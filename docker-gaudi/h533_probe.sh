#!/bin/bash
# h533 -- do the 1B Q4_K_M and Q4_0 tg16 cells reproduce their anchors on the
# build h525 cleared, inside the 1B band, so h528's residual work gets a current
# denominator?
#
# WHAT THIS SETTLES
#   The h500 post-window anchors were measured at 879df48fc. h525 cleared a new
#   build (2d88d855c, PROFILING=off, LUT arena staged). Before any h528 residual
#   percentage is quoted against these cells, the cells must reproduce on the
#   cleared build. A 1B cell inside +/-1 % is not a distinguishable cell: the
#   verdict is "reproduces within the band", never a delta.
#
# IDENTITY (verify before running)
#   binary   build_gaudi_h525/build_rev.txt = 2d88d855c  (NO BUILD)
#   card     chraac@192.168.1.115, HL-225
#   models   1B Q4_K_M and 1B Q4_0 (already staged on the card)
#
# CELLS (pre-registered): tg16, -nkvo 0, claims ON (no CLAIM_OFF env set),
#   -r 3, log-mode dio. Run BOTH orders in ONE container:
#     fwd  Q4_K_M then Q4_0
#     rev  Q4_0 then Q4_K_M
#   Each order is one llama-bench invocation with two `-m` entries, so the row
#   order is the pre-registered order.
#
# ANCHORS
#   Q4_K_M tg16  104.43 +/- 0.78  (h500 order2_post, 879df48fc, -nkvo 0)
#   Q4_0   tg16  104.70 +/- 0.53  (h500, 879df48fc, -nkvo 0)
#   Q4_0   tg16  107.87 +/- 0.36  (h278, 48c80c199, -nkvo 1 -- historical,
#                                  different nkvo regime; cross-check only)
#   Band: <1 %. t/s up is faster.
#
# A MOCK line or a missing [gaudi-device] attestation voids a run. A device
# fault is recorded verbatim and the lane STOPS (no further loads).
# Usage: ./h533_probe.sh all | fwd | rev
set -u

[ -d /mnt/build_gaudi ] || { echo "h533: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1

MKM=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
MQ0=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf

# device-side failure signatures (a real fault, not a numeric miss)
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|llama_bench: error'
ARM="${1:-}"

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
    local log="$OUT/h533_${tag}.${REV}.log" rc m
    local -a margs=()
    for m in "$@"; do margs+=(-m "$m"); done
    echo "=== h533 order $tag (rev $REV) log: $log ==="
    echo "  models (order): $*"
    for m in "$@"; do [ -f "$m" ] || { echo "  !! model missing: $m" >&2; return 1; }; done
    echo "  cell: -p 0 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    # claims ON: no CLAIM_OFF in the environment (the knobs are opt-out)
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
    echo "  build: $(grep -m1 '^build:' "$log" || echo 'build: ?')"
    return 0
}

case "$ARM" in
    fwd) run_order fwd "$MKM" "$MQ0" ;;
    rev) run_order rev "$MQ0" "$MKM" ;;
    all)
        run_order fwd "$MKM" "$MQ0" || { rc=$?; echo "### fwd failed (exit $rc) -- stopping before rev" >&2; exit "$rc"; }
        echo
        run_order rev "$MQ0" "$MKM" || { rc=$?; echo "### rev failed (exit $rc)" >&2; exit "$rc"; }
        ;;
    *) echo "usage: $0 all|fwd|rev" >&2; exit 2 ;;
esac
exit 0
