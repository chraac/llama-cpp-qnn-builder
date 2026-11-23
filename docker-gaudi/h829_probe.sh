#!/bin/bash
# h829 -- the RUN of the h828 campaign: R1 widens the per-CS KMD SUBMISSION
# timeout so the shipped MME test's batch pass survives its host reference on
# the scal-owned engine CQ.
#
# h818 established: the MME executes (region 9 + nibble 5), the published words
# reach their target (2 = the C-widen cast), and the run is killed by the KMD's
# 30 s per-CS watchdog (cause A: scal_init reprogrammed the engine CQ; cause C:
# the 30 s default is a per-submission argument). R1 sets GGML_GAUDI_CS_TIMEOUT_S
# so submit_at/submit_at_group call hlthunk_command_submission_timeout with that
# many SECONDS. The ONLY variable vs h818 a0 is the submission timeout.
#
# The widened timeout makes the pass SURVIVE; it does NOT make the completion
# driver-visible -- completion stays the published word (witness = word).
#
# GREEN iff both axes print PASS(0/0), NMSE <= 1e-4, 2x seam ENGAGED + RETIRED,
# rc=0, and journalctl -k shows no reset for the window.
#
# Usage: h829_probe.sh [budget_s]   (default 600 s; the host ref GEMM is tens
#        of seconds per axis -- a run that looks hung is often R/100% CPU)
set -u
[ -d /mnt/build_gaudi ] || { echo "h829: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
BIN=./test-gaudi-mulmat-shipped; [ -f "$BIN" ] || BIN=./bin/test-gaudi-mulmat-shipped
[ -f "$BIN" ] || { echo "h829: test-gaudi-mulmat-shipped not found under /mnt/build_gaudi" >&2; exit 1; }
chmod +x "$BIN" 2>/dev/null || true
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI'

# the recorded h798 arm n claim env, plus R1's submission timeout (the ONE change)
CLAIM_ENV=( GGML_GAUDI_MME_MUL_MAT=1 GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1
            GGML_GAUDI_STAGING_CG=1 GGML_GAUDI_BATCH_WAIT=words
            GGML_GAUDI_CCB_AREA=host_shared GGML_GAUDI_MME_STATIC_OPCODE=sfg
            GGML_GAUDI_CS_TIMEOUT_S=900 )

BUD="${1:-600}"
LOG="$OUT/h829_pass.${REV}.log"
{
    echo "=== h829 pass @ rev=$REV $(date -u +%FT%TZ) budget=${BUD}s ==="
    echo "binary: $BIN"
    echo "claim env: ${CLAIM_ENV[*]}"
    echo "R1: GGML_GAUDI_CS_TIMEOUT_S=900 (KMD per-CS submission timeout, seconds; default 30)"
} >"$LOG" 2>&1

# line-buffered stdout so a kill does not lose the [MULMAT ...] lines; a passive
# sampler records STAT/%CPU every 3 s (R/~100 == the CPU reference loop, not a hang)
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
    [ -n "$st" ] && echo "[h829-watch] t=$(( $(date +%s) - t0 ))s stat/cpu=$st" >>"$LOG"
    sleep 3
done
wait "$BPID"; rc=$?
kill "$WD" 2>/dev/null
t1=$(date +%s)

{
    echo "---- h829 summary (rev=$REV) rc=$rc wall=$((t1-t0))s ----"
    echo "  attest: $(grep -m1 "$ATTR" "$LOG" || echo '(none)')"
    grep -m1 'MOCK' "$LOG" >/dev/null && echo "  !! MOCK -- nothing computed"
    echo "  AXIS verdicts:"
    grep -E '^\[MULMAT (AXIS_N|AXIS_K)\] (PASS|FAIL|NMSE)' "$LOG" | sed 's/^/    /'
    echo "  seam:"
    grep -E 'mme-mulmat seam (ENGAGED|RETIRED|STALL|DISPATCHED|BOUND)' "$LOG" | sed 's/^/    /'
    echo "  engaged=$(grep -c 'seam ENGAGED' "$LOG") retired=$(grep -c 'seam RETIRED' "$LOG")"
    echo "  last 6 lines:"
    tail -6 "$LOG" | sed 's/^/    /'
} | tee -a "$LOG"

if grep -Eq "$FAULT_RE" "$LOG"; then
    echo "  !! FAULT -- read dmesg / journalctl -k" >&2
    exit 2
fi
exit 0
