#!/bin/bash
# h838 -- the no-phantom-CS probe. ONE card arm, the recorded h829 claim config
# verbatim, plus the Item-0/R1 instrumentation (GGML_GAUDI_CS_TRACE=1).
#
# The question: at fd close the KMD prints "User process closed FD but device
# still in use [8 active CS]" and hard-resets. The active CS are driver
# hlthunk_command_submissions. Item 0 records EVERY driver CS this session
# issues, {seq, qid(s)} + whether a session wait retired it, and prints the
# un-retired (LIVE) set at each synchronize() drain and at session teardown.
# The last synchronize() before teardown is the close-time set the KMD counts.
#
# Branch decision (pre-registered):
#   R1 live qids all in the TPC/engine range (20..) -> A (the pass's own batch
#      group CS)   |   any qid 0/4 (PDMA copy/staging) -> B (PHANTOM ELSEWHERE).
#
# The h829 denominator must be preserved: both axes PASS(0/0), nmse 0, the seam
# ENGAGED (+RETIRED) on both, GGML_GAUDI_CS_TIMEOUT_S=900. This run adds NO
# behaviour: CS_TRACE only records and prints (no submit/wait changes).
#
# Usage: h838_probe.sh [budget_s]   (default 600 s)
set -u
[ -d /mnt/build_gaudi ] || { echo "h838: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
BIN=./test-gaudi-mulmat-shipped; [ -f "$BIN" ] || BIN=./bin/test-gaudi-mulmat-shipped
[ -f "$BIN" ] || { echo "h838: test-gaudi-mulmat-shipped not found under /mnt/build_gaudi" >&2; exit 1; }
chmod +x "$BIN" 2>/dev/null || true
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI'

# the recorded h829 claim env, VERBATIM, plus GGML_GAUDI_CS_TRACE=1 (Item 0/R1:
# the live-CS record + print; no submit/wait/route change)
CLAIM_ENV=( GGML_GAUDI_MME_MUL_MAT=1 GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1
            GGML_GAUDI_STAGING_CG=1 GGML_GAUDI_BATCH_WAIT=words
            GGML_GAUDI_CCB_AREA=host_shared GGML_GAUDI_MME_STATIC_OPCODE=sfg
            GGML_GAUDI_CS_TIMEOUT_S=900
            GGML_GAUDI_CS_TRACE=1 )

BUD="${1:-600}"
LOG="$OUT/h838_nophantom.${REV}.log"
START_UTC="$(date -u +%FT%TZ)"
{
    echo "=== h838 no-phantom-CS @ rev=$REV start=$START_UTC budget=${BUD}s ==="
    echo "binary: $BIN"
    echo "claim env: ${CLAIM_ENV[*]}"
    echo "R1: GGML_GAUDI_CS_TRACE=1 -> [h838-livecs] {seq,qid(s),waited} at each drain + teardown"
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
    [ -n "$st" ] && echo "[h838-watch] t=$(( $(date +%s) - t0 ))s stat/cpu=$st" >>"$LOG"
    sleep 3
done
wait "$BPID"; rc=$?
kill "$WD" 2>/dev/null
t1=$(date +%s)
END_UTC="$(date -u +%FT%TZ)"

{
    echo "---- h838 summary (rev=$REV) rc=$rc wall=$((t1-t0))s start=$START_UTC end=$END_UTC ----"
    echo "  attest: $(grep -m1 "$ATTR" "$LOG" || echo '(none)')"
    grep -m1 'MOCK' "$LOG" >/dev/null && echo "  !! MOCK -- nothing computed"
    echo "  AXIS verdicts:"
    grep -E '^\[MULMAT (AXIS_N|AXIS_K)\] (PASS|FAIL|NMSE)' "$LOG" | sed 's/^/    /'
    echo "  seam:"
    grep -E 'mme-mulmat seam (ENGAGED|RETIRED|STALL|DISPATCHED|BOUND)' "$LOG" | sed 's/^/    /'
    echo "  engaged=$(grep -c 'seam ENGAGED' "$LOG") retired=$(grep -c 'seam RETIRED' "$LOG")"
    echo "  R1 LIVE-CS reports (all drains; the LAST is close-time):"
    grep -E '\[h838-livecs\]' "$LOG" | sed 's/^/    /'
    echo "  R1 submit census (qids seen at submit):"
    grep -oE 'submit_group\[[0-9]+/[0-9]+\] cb=0x[0-9a-f]+ size=[0-9]+ qid=[0-9]+' "$LOG" \
        | sed -E 's/.*qid=([0-9]+)/qid \1/' | sort | uniq -c | sed 's/^/    /'
    grep -oE 'submit_at cb=0x[0-9a-f]+ size=[0-9]+ qid=[0-9]+' "$LOG" \
        | sed -E 's/.*qid=([0-9]+)/qid \1/' | sort | uniq -c | sed 's/^/    submit_at /'
    echo "  last 6 lines:"
    tail -6 "$LOG" | sed 's/^/    /'
    echo "  journal window for the host fetch: --since '$START_UTC' --until '$END_UTC'"
} | tee -a "$LOG"

if grep -Eq "$FAULT_RE" "$LOG"; then
    echo "  !! FAULT -- read dmesg / journalctl -k" >&2
    exit 2
fi
exit 0
