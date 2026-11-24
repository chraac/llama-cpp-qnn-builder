#!/bin/bash
# h842 -- the KMD-contract REPRODUCER (written, NOT run by the h842 session).
#
# The wall (h831 CLOSE): the shipped dedicated MME test runs to completion and
# the process exits 0, but the batch group CS was never retired to the driver.
# At FD close the un-retired CS holds a ctx ref, so the KMD prints
#   "User process closed FD but device still in use [N active CS]"
# (drivers/accel/habanalabs/common/device.c:719,769) and rolls back with
#   hl_device_reset(HL_DRV_RESET_HARD)   ->  "Going to reset device" (device.c:2244).
#
# This script reproduces exactly that, in one page of bytes, from one run:
#   * the shipped test under **h829's env** (the run that SURVIVES the widened
#     per-CS KMD watchdog and exits rc=0 with the CS still un-retired), plus
#     GGML_GAUDI_CS_TRACE=1 to emit the CS seq / qids / CB address;
#   * ASSERT 1: both axes printed PASS(0/0);
#   * ASSERT 2: journalctl -k shows "still in use ... [N active CS]" AND
#               "Going to reset device".
#
# Modes:
#   (default)        the wall MUST reproduce  -> exit 0 iff ASSERT1 && ASSERT2.
#   --expect-fixed   the VENDOR ACCEPTANCE    -> exit 0 iff ASSERT1 && NO
#                    still-in-use && NO reset && rc==0 && h838 livecs == 0 LIVE.
#                    (This is the acceptance test the Intel team runs after the fix.)
#
# NOT RUN by h842 (card-free campaign). It is a record + an acceptance criterion.
#
# REPRO-GAP (still open): the acceptance cannot attribute a CS seq to its CB bytes
# from ONE trace line. The dev prints emit `[cs-live]   seq N qids [...]` (seq,
# no CB) and `[cs-trace] submit cb=0x... qid=...` (CB, no seq) on separate lines;
# no single line carries both. The evidence block below therefore prints the two
# grep sets ADJACENT for a manual join. When a dev print carrying seq AND cb lands,
# collapse the two greps to one and gate on it.
#
# Usage: h842_repro.sh [--expect-wall|--expect-fixed] [budget_s]
#   budget_s default 900 (a host-ref GEMM is tens of seconds per axis).
# Env:
#   RUN_LOG_PATH   output dir (default /mnt/run_logs)
#   H842_KLOG      pre-captured "journalctl -k" file (skip live capture)
set -u
[ -d /mnt/build_gaudi ] || { echo "h842: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
BIN=./test-gaudi-mulmat-shipped; [ -f "$BIN" ] || BIN=./bin/test-gaudi-mulmat-shipped
[ -f "$BIN" ] || { echo "h842: test-gaudi-mulmat-shipped not found under /mnt/build_gaudi" >&2; exit 1; }
chmod +x "$BIN" 2>/dev/null || true

MODE=wall
case "${1:-}" in
    ""|--expect-wall) MODE=wall ;;
    --expect-fixed)   MODE=fixed ;;
    *) echo "usage: h842_repro.sh [--expect-wall|--expect-fixed] [budget_s]" >&2; exit 64 ;;
esac
BUD="${2:-900}"

# h829's recorded claim env (BATCH_WAIT=words = the run that exits 0 with the CS
# un-retired), plus CS_TRACE=1 for the byte page. The ONLY change vs h829 is the
# trace knob (read-only).
CLAIM_ENV=( GGML_GAUDI_MME_MUL_MAT=1 GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1
            GGML_GAUDI_STAGING_CG=1 GGML_GAUDI_BATCH_WAIT=words
            GGML_GAUDI_CCB_AREA=host_shared GGML_GAUDI_MME_STATIC_OPCODE=sfg
            GGML_GAUDI_CS_TIMEOUT_S=900
            GGML_GAUDI_CS_TRACE=1 )

LOG="$OUT/h842_repro.${MODE}.${REV}.log"
KLOG="${H842_KLOG:-$OUT/h842_klog.${REV}.log}"
SINCE="$(date '+%Y-%m-%d %H:%M:%S')"
{
    echo "=== h842 repro (mode=$MODE) @ rev=$REV $(date -u +%FT%TZ) budget=${BUD}s ==="
    echo "binary: $BIN"
    echo "env: ${CLAIM_ENV[*]}"
    echo "journal window since: $SINCE"
} >"$LOG" 2>&1

linebuf=""
command -v stdbuf >/dev/null 2>&1 && linebuf="stdbuf -oL"
# shellcheck disable=SC2086
$linebuf env "${CLAIM_ENV[@]}" "$BIN" </dev/null >>"$LOG" 2>&1 &
BPID=$!
( sleep "$BUD"; kill -9 "$BPID" 2>/dev/null ) &
WD=$!
t0=$(date +%s)
while kill -0 "$BPID" 2>/dev/null; do sleep 3; done
wait "$BPID"; rc=$?
kill "$WD" 2>/dev/null
t1=$(date +%s)

# The reset fires from the KMD's fd-release, just after the process exits.
sleep 3
UNTIL="$(date '+%Y-%m-%d %H:%M:%S')"
if [ -z "${H842_KLOG:-}" ]; then
    if command -v journalctl >/dev/null 2>&1; then
        journalctl -k --no-pager -o short-iso --since "$SINCE" --until "$UNTIL" >"$KLOG" 2>/dev/null || true
    fi
    [ -s "$KLOG" ] || dmesg >"$KLOG" 2>/dev/null || true
fi

AXES=$(grep -cE '^\[MULMAT (AXIS_N|AXIS_K)\] PASS\(0/0\)' "$LOG" 2>/dev/null || true)
STILL=$(grep -cE 'still in use.*\[[0-9]+ active CS\]' "$KLOG" 2>/dev/null || true)
RESET=$(grep -c 'Going to reset device' "$KLOG" 2>/dev/null || true)
ENGAGED=$(grep -cE 'mme-mulmat seam ENGAGED' "$LOG" 2>/dev/null || true)
RETIRED=$(grep -cE 'mme-mulmat seam RETIRED' "$LOG" 2>/dev/null || true)
# h854 fix: the binary prints [cs-live], not [h838-livecs]. The acceptance reads the
# LAST session-dtor line (the close-time set), not a whole-log count.
LIVE_ANY=$(grep -E '^\[cs-live\]' "$LOG" 2>/dev/null | grep -cE '[1-9][0-9]* LIVE' || true)
LIVE_CLOSE=$(grep -E '^\[cs-live\] fd [0-9]+ session-dtor:' "$LOG" 2>/dev/null | tail -1 | sed -nE 's/.* ([0-9]+) recorded, ([0-9]+) LIVE.*/\2/p')
[ -n "$LIVE_CLOSE" ] || LIVE_CLOSE=-1

{
    echo "---- h842 byte page (rev=$REV mode=$MODE) ----"
    echo "run: rc=$rc wall=$((t1-t0))s axes_PASS0_0=$AXES kernel_still_in_use=$STILL kernel_reset=$RESET livecs_any=$LIVE_ANY livecs_close=$LIVE_CLOSE engaged=$ENGAGED retired=$RETIRED"
    # seq<->CB join is a REPRO-GAP (header comment): no dev line carries both.
    # Print the two self-labelled trace sets ADJACENT for a manual join:
    #   [cs-live]   seq N ...   (seq + qids, no CB)
    #   [cs-trace] submit cb=0x... (CB + qid, no seq)
    echo "seq<->CB join: REPRO-GAP (two trace lines, printed adjacent; no single line carries both)"
    grep -E '^\[cs-live\]   seq ' "$LOG" 2>/dev/null | tail -8 | sed 's/^/    /'
    grep -E '^\[cs-trace\] submit' "$LOG" 2>/dev/null | tail -8 | sed 's/^/    /'
    echo "KMD active-CS witness (journalctl -k):"
    grep -E 'still in use.*active CS|Killing CS' "$KLOG" 2>/dev/null | tail -4 | sed 's/^/    /'
    echo "KMD reset witness (journalctl -k, timestamp):"
    grep -E 'Going to reset device' "$KLOG" 2>/dev/null | tail -4 | sed 's/^/    /'
    echo "AXIS verdicts:"
    grep -E '^\[MULMAT (AXIS_N|AXIS_K)\] (PASS|FAIL|NMSE)' "$LOG" 2>/dev/null | sed 's/^/    /'
    echo "attest: $(grep -m1 'hlthunk launcher: card' "$LOG" 2>/dev/null || echo '(none)')"
} | tee -a "$LOG"

verdict=FAIL
if [ "$MODE" = wall ]; then
    # reproduction: the completed pass AND the phantom BOTH present, and the MME
    # actually ran (a TPC/CPU fallback also prints PASS(0/0)).
    if [ "$rc" -eq 0 ] && [ "$AXES" -ge 2 ] && [ "$STILL" -ge 1 ] && [ "$RESET" -ge 1 ] \
       && [ "$ENGAGED" -ge 1 ] && [ "$RETIRED" -ge 1 ]; then
        verdict=PASS
    fi
else
    # acceptance: the completed pass, the MME actually ran, NO phantom, NO reset.
    # LIVE_CLOSE is the LAST session-dtor LIVE count (0 = clean), -1 = no dtor line.
    if [ "$rc" -eq 0 ] && [ "$AXES" -ge 2 ] && [ "$STILL" -eq 0 ] && [ "$RESET" -eq 0 ] \
       && [ "$LIVE_CLOSE" = "0" ] && [ "$ENGAGED" -ge 1 ] && [ "$RETIRED" -ge 1 ]; then
        verdict=PASS
    fi
fi

echo "H842 $verdict (mode=$MODE, rev=$REV; log=$LOG klog=$KLOG)" | tee -a "$LOG"
[ "$verdict" = PASS ] && exit 0 || exit 1
