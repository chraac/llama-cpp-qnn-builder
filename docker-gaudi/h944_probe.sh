#!/bin/bash
# h944 -- the sacrificial-qid restore. h943 proved the shipped restore CB (on the
# COPY qid) executes its QMAN writes (cq_cfg0[4]/arc_cq_cfg0/cp_ext_switch go
# 7/7/1 -> 0/0/0) but its CS never retires, and the copy CS at the next seq is
# BUSY. h944 submits the restore on a DIFFERENT stream of the SAME QMAN
# (GGML_GAUDI_QMAN_RESTORE_QID=auto: qid 0 -> qid 1), so it can never head the
# copy's PQ -- the same QMAN register file, a different queue.
#
# Driver: the committed h782 `nine` sequence (same binary/shape feed as h943's
# h848_qid0). One arm, model-free. The h943 log (h848_qid0.51db0a9d7.log) is the
# copy-qid control for the SAME code path: with GGML_GAUDI_QMAN_RESTORE_QID unset
# qman_restore_submit_qid() returns the copy qid, byte-identical to h943.
#
# PRE-REGISTERED READOUT (written before the arm):
#   The restore's submit moves: `restore copy_qid=0 submit_qid=1`.
#   SCAL-CAUSE  : copycs status=COMPLETED (COMPLETED>0) -- separating the restore
#                 off the copy PQ unblocked the copy CS.
#   NO-CHANGE   : copycs status=BUSY with the restore's writes still executing
#                 (at-copycs cq_cfg0[4]/arc/cp_ext = 0/0/0) -- the qid does not
#                 separate the queues; the jam is elsewhere.
#   NOT-EXEC    : at-copycs still 7/7/1 -- the qid-1 CB was NOT taken (the
#                 sacrificial stream is not a free choice); record it.
#   FALSIFIER (item 1): copycs still on the copy qid because the transport groups
#   by dcore, not qid -> record and stop.
#
# Usage: h944_probe.sh sac | copyctl | smoke
set -u
[ -d /mnt/build_gaudi ] || { echo "h944: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1

ARM="${1:-}"

run_sac() {
    local label="$1" rqid="$2"
    export GGML_GAUDI_QMAN_RESTORE=1
    export GGML_GAUDI_QMAN_RESTORE_QID="$rqid"
    export GGML_GAUDI_STAGING_QID=0
    export GGML_GAUDI_STAGING_CG_WAIT=1
    : "${GGML_GAUDI_CS_TIMEOUT_US:=500000}"; export GGML_GAUDI_CS_TIMEOUT_US
    : "${GGML_GAUDI_CS_TIMEOUT_S:=900}";    export GGML_GAUDI_CS_TIMEOUT_S
    echo "=== h944 $label (RESTORE=1 RESTORE_QID=${rqid} STAGING_QID=0 CG_WAIT=1 cs_timeout_us=$GGML_GAUDI_CS_TIMEOUT_US cs_timeout_s=$GGML_GAUDI_CS_TIMEOUT_S) @ rev=$REV $(date -u +%FT%TZ) ==="
    bash ./h782_probe.sh nine
    local rc=$?

    local src="$OUT/h782_nine.${REV}.log" f="$OUT/h944_${label}.${REV}.log"
    if [ -f "$src" ]; then mv "$src" "$f"; fi
    if [ ! -f "$f" ]; then
        echo "h944: no driver log ($src) -- driver did not run" >&2
        return 1
    fi

    local submit copycs comp busy ioerr other ebusy rej watchdog sacpre sacpost satcopy rq
    submit=$(grep -m1 '\[h855-qman\] restore copy_qid=' "$f")
    copycs=$(grep -c 'gaudi-h848-copycs] copycs' "$f")
    comp=$(grep -c 'gaudi-h848-copycs] copycs.*status=COMPLETED' "$f")
    busy=$(grep -c 'gaudi-h848-copycs] copycs.*status=BUSY' "$f")
    ioerr=$(grep -c 'gaudi-h848-copycs] copycs.*status=IOCTL_ERR' "$f")
    other=$(( copycs - comp - busy - ioerr ))
    ebusy=$(grep -c 'Device or resource busy' "$f")
    rej=$(grep -c 'staging_upload submit rejected' "$f")
    watchdog=$(grep -c 'not finished in\|Going to reset\|reset device' "$f")
    sacpre=$(grep -m1 '\[h943-cfg\] pre-restore' "$f")
    sacpost=$(grep -m1 '\[h943-cfg\] post-restore' "$f")
    satcopy=$(grep -m1 '\[h943-cfg\] at-copycs' "$f")
    rq=$(grep -m1 'gaudi-h848-copycs] copycs' "$f")

    echo "---- h944 $label summary (rev=$REV) ----"
    echo "H944 $label rc=$rc copycs=$copycs COMPLETED=$comp BUSY=$busy IOCTL_ERR=$ioerr OTHER=$other ebusy_total=$ebusy submit_rejected=$rej watchdog=$watchdog"
    echo "  restore submission (proves the qid move):"
    echo "    ${submit:-<none>}"
    echo "  register read at the blocked point (h943 witness, PDMA0):"
    echo "    ${sacpre:+pre  : $sacpre}"
    echo "    ${sacpost:+post : $sacpost}"
    echo "    ${satcopy:+block: $satcopy}"
    echo "  copy CS status:"
    echo "    ${rq:-<none>}"
    echo "  fault/reset lines:"
    grep -iE 'AXI|RAZWI|EDMA0|not finished in|Going to reset|reset device|no usable device|qm_sw_err|PCIE_ADDR_DEC_ERR' "$f" | tail -5 | sed 's/^/    /'
    return $rc
}

case "$ARM" in
    sac)     run_sac sac auto;    exit $? ;;
    copyctl) run_sac copyctl copy; exit $? ;;
    smoke)   ./gaudi-bringup smoke; exit $? ;;
    *) echo "usage: $0 sac|copyctl|smoke" >&2; exit 1 ;;
esac
