#!/bin/bash
# h843 -- the staging floor, re-tested. Ladder (stop when a rung decides):
#
#   r1        R1+R2, the PRE-REGISTERED register readback: run the committed
#             `gaudi-bringup mme_cq_read` rung (h810) -- it dumps all 64 dcore0
#             CQ_SIZE_LOG2 slots after scal_init (value 3 == an 8-entry CQ) and
#             runs the TPC-qid 9-submit control on qid 20 (does a TPC queue also
#             wall at the 9th?). CQ_SIZE_LOG2 = SM GLBL 0x250, 4-B stride
#             (vendor/asic_reg/gaudi2/sob_glbl_regs.h). No build: the rung is in
#             the 3fca52e43 binary.
#   control   R0, apparatus control: the committed h782 `nine` driver with
#             GGML_GAUDI_STAGING_QID unset -> 8 shapes / 0 EBUSY / 0 wait=-1 /
#             accepted-then-timeout. Anything else = APPARATUS.
#   qid5      R3, the one staging arm: the same `nine` driver with
#             GGML_GAUDI_STAGING_QID=5 (pdma_qid(1,1), a real PDMA qid; 0-7 are
#             PDMA, 8 is EDMA and faults -- h841). 8 more shapes on a fresh
#             stream => PER-STREAM; 0 further with EBUSY => GLOBAL; else MOVED.
#
# The TRUE EBUSY count is `Device or resource busy` (submit_at prints strerror,
# not the literal "EBUSY"), split per qid from the submit_at ioctl-failed line
# (h841's correction). The positive completion witness is the per-shape
# `[gaudi-h756-word] completion word` line.
#
# Usage: h843_probe.sh r1|control|qid5
set -u
[ -d /mnt/build_gaudi ] || { echo "h843: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1

ARM="${1:-}"

run_r1() {
    local log="$OUT/h843_r1.${REV}.log"
    echo "=== h843 r1 (mme_cq_read: dcore0 CQ_SIZE_LOG2 dump + TPC-qid 9-submit) @ rev=$REV $(date -u +%FT%TZ) ===" >"$log"
    echo "env: GGML_GAUDI_SCAL_OPERANDS=1 ./gaudi-bringup mme_cq_read" >>"$log"
    local out rc
    out=$(env GGML_GAUDI_SCAL_OPERANDS=1 ./gaudi-bringup mme_cq_read 2>&1); rc=$?
    printf '%s\n' "$out" >>"$log"
    echo "---- h843 r1 summary (rev=$REV) ----"
    echo "H843_R1 rc=$rc"
    printf '%s\n' "$out" | grep -E 'H810|CQ_SIZE_LOG2|slots==3|TPC qid|RESULT' | sed 's/^/  /'
    return $rc
}

run_staging() {
    local label="$1" qid="$2"
    export GGML_GAUDI_STAGING_QID="$qid"
    # The wait budget is now a compile-time constant (5 s per CS, 60 s per batch
    # pass; the knob is gone as of h1327) and bounds the host-side observation of
    # the in-band completion word so the control's repeated 5 s stalls cannot
    # reach the KMD's 30 s per-CS watchdog (h841: a control run reset the device
    # that way). When the copy engine executes the CB the word fires in ~2 polls
    # (~100 us), so a bounded budget cannot turn a real positive into a negative
    # -- it only shortens a timeout.
    echo "=== h843 staging $label (STAGING_QID=${qid:-unset}) @ rev=$REV $(date -u +%FT%TZ) ==="
    bash ./h782_probe.sh nine
    local rc=$?

    local src="$OUT/h782_nine.${REV}.log" f="$OUT/h843_${label}.${REV}.log"
    if [ -f "$src" ]; then mv "$src" "$f"; fi
    if [ ! -f "$f" ]; then
        echo "h843: no driver log ($src) -- driver did not run" >&2
        return 1
    fi

    local words busy rej waitneg notreached watchdog
    words=$(grep -c 'gaudi-h756-word] completion word' "$f")
    busy=$(grep -c 'Device or resource busy' "$f")
    rej=$(grep -c 'staging_upload submit rejected' "$f")
    waitneg=$(grep -c 'scal-copy: completion wait=-1' "$f")
    notreached=$(grep -c 'word not reached' "$f")
    watchdog=$(grep -c 'not finished in\|Going to reset\|reset device' "$f")

    echo "---- h843 staging $label summary (rev=$REV) ----"
    echo "H843_STAGE $label rc=$rc words=$words ebusy_total=$busy submit_rejected=$rej waitneg=$waitneg word_not_reached=$notreached watchdog=$watchdog"
    echo "  EBUSY per qid:"
    grep 'submit_at: ioctl failed' "$f" | grep -o 'qid [0-9]*' | sort | uniq -c | sed 's/^/    /'
    echo "  all submit_at qids (cs-trace):"
    grep -o '\[cs-trace\] submit_at cb=0x[0-9a-f]* size=[0-9]* qid=[0-9]*' "$f" | grep -o 'qid=[0-9]*' | sort | uniq -c | sed 's/^/    /'
    echo "  completion words tail:"
    grep 'gaudi-h756-word] completion word' "$f" | tail -2 | sed 's/^/    /'
    echo "  fault/reset lines:"
    grep -iE 'AXI|RAZWI|EDMA0|not finished in|Going to reset|reset device|no usable device' "$f" | tail -5 | sed 's/^/    /'
    return $rc
}

case "$ARM" in
    r1)      run_r1;      exit $? ;;
    control) run_staging control ''; exit $? ;;
    qid5)    run_staging qid5    '5'; exit $? ;;
    *) echo "usage: $0 r1|control|qid5" >&2; exit 1 ;;
esac
