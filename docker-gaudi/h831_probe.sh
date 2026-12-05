#!/bin/bash
# h831 -- the reap/drain campaign for the scal_init CS.
#
# R1: does a PLAIN session_->wait() on the compute/batch CS return COMPLETED
# once the KMD submission watchdog is widened (GGML_GAUDI_CS_TIMEOUT_S=900) and
# the word witness is switched off (GGML_GAUDI_BATCH_WAIT unset)? If yes, the
# whole "never retires" wall was the 30 s abort; the reap is "wait the CS with a
# long timeout". If no, the CS fence never signals under scal_init (KMD-side).
#
# The batch WAIT budget is deliberately short (GGML_GAUDI_BATCH_TIMEOUT_US) so a
# dead fence is detected in seconds, not the 60 s default. The device work is
# ~1.3 ms, so any fence that is going to signal does so well inside it.
#
# Usage: h831_probe.sh [budget_s]
set -u
[ -d /mnt/build_gaudi ] || { echo "h831: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
BIN=./test-gaudi-mulmat-shipped; [ -f "$BIN" ] || BIN=./bin/test-gaudi-mulmat-shipped
[ -f "$BIN" ] || { echo "h831: test-gaudi-mulmat-shipped not found under /mnt/build_gaudi" >&2; exit 1; }
chmod +x "$BIN" 2>/dev/null || true
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI'

# the recorded claim env; R1 changes exactly TWO knobs:
#   GGML_GAUDI_BATCH_WAIT   -> cs      (wait the CS, not the published words)
#   GGML_GAUDI_BATCH_TIMEOUT_US -> 15 s (detect a dead fence fast)
# CS_TIMEOUT_S=900 widens the KMD per-CS submission watchdog (the abort).
CLAIM_ENV=( GGML_GAUDI_MME_MUL_MAT=1 GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1
            GGML_GAUDI_STAGING_CG=1 GGML_GAUDI_CCB_AREA=host_shared
            GGML_GAUDI_MME_STATIC_OPCODE=sfg
            GGML_GAUDI_BATCH_WAIT=cs
            GGML_GAUDI_BATCH_TIMEOUT_US=15000000
            GGML_GAUDI_CS_TIMEOUT_S=900 )

BUD="${1:-400}"
LOG="$OUT/h831_r1.${REV}.log"
{
    echo "=== h831 R1 (BATCH_WAIT unset, CS wait) @ rev=$REV $(date -u +%FT%TZ) budget=${BUD}s ==="
    echo "binary: $BIN"
    echo "env: ${CLAIM_ENV[*]}"
} >"$LOG" 2>&1

linebuf=""
if command -v stdbuf >/dev/null 2>&1; then linebuf="stdbuf -oL"; fi
# shellcheck disable=SC2086
$linebuf env "${CLAIM_ENV[@]}" "$BIN" </dev/null >>"$LOG" 2>&1 &
BPID=$!
( sleep "$BUD"; kill -9 "$BPID" 2>/dev/null ) &
WD=$!
t0=$(date +%s)
while kill -0 "$BPID" 2>/dev/null; do
    st=$(ps -o stat= -o pcpu= -p "$BPID" 2>/dev/null | tr -s ' ')
    [ -n "$st" ] && echo "[h831-watch] t=$(( $(date +%s) - t0 ))s stat/cpu=$st" >>"$LOG"
    sleep 3
done
wait "$BPID"; rc=$?
kill "$WD" 2>/dev/null
t1=$(date +%s)

{
    echo "---- h831 R1 summary (rev=$REV) rc=$rc wall=$((t1-t0))s ----"
    echo "  attest: $(grep -m1 "$ATTR" "$LOG" || echo '(none)')"
    grep -m1 'MOCK' "$LOG" >/dev/null && echo "  !! MOCK -- nothing computed"
    echo "  AXIS verdicts:"
    grep -E '^\[MULMAT (AXIS_N|AXIS_K)\] (PASS|FAIL|NMSE)' "$LOG" | sed 's/^/    /'
    echo "  CS-wait verdict lines:"
    grep -E 'batch: CS .* not completed|word STUCK|h667-word' "$LOG" | head -8 | sed 's/^/    /'
    echo "  seam:"
    grep -E 'mme-mulmat seam (ENGAGED|RETIRED|STALL|DISPATCHED|BOUND)' "$LOG" | sed 's/^/    /'
    echo "  engaged=$(grep -c 'seam ENGAGED' "$LOG") retired=$(grep -c 'seam RETIRED' "$LOG")"
    echo "  reset/fault hits:"
    grep -E "$FAULT_RE" "$LOG" | head -6 | sed 's/^/    /'
    echo "  last 6 lines:"
    tail -6 "$LOG" | sed 's/^/    /'
} | tee -a "$LOG"

if grep -Eq "$FAULT_RE" "$LOG"; then
    echo "  !! FAULT -- read dmesg / journalctl -k" >&2
    exit 2
fi
exit 0
