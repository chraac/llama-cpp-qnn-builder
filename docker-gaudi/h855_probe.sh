#!/bin/bash
# h855 (re-scoped) -- the QMAN-restore experiment. Does restoring the QMAN
# completion-routing registers scal's resetQMANs overwrites (and the KMD never
# restores) make an hlthunk CS COMPLETE under scal_init?
#
# The dev seam GGML_GAUDI_QMAN_RESTORE=1 (default off; byte-identical) submits a
# WReg32 program on each qid at its FIRST submit, before the real CS, replaying
# the KMD's values (gaudi2_init_qman_cp, gaudi2.c:5747):
#   cq_cfg0[*]=0, arc_cq_cfg0=0, cp_ext_switch=0, cp_cfg.switch_en=1,
#   CP_MSG_BASE0/1 = CFG_BASE+MON_PAY_ADDRL_0 / +SOB_OBJ_0 (for cp 0..4).
# It does NOT touch arb_cfg_0 (scal's 0x110 is the live arbiter enable).
#
# The seam also reads the PDMA0 QMAN witness IN-PROCESS (h853's registers; a
# second fd is refused while the device is held):
#   0x4C8A0F0 cq_cfg0[4]   0x4C8A800 arc_cq_cfg0   0x4C8A894 cp_ext_switch
#   0x4C8A890 cp_cfg       0x4C8A0B0 PQ_CFG1_0     0x4C8A0C0 PQ_STS0_0
#   0x4C8A0F4 CQ_STS0_0
#
# VERDICTS:
#   SCAL-CAUSE : a copy CS returns status=COMPLETED (or the group CS completes
#                with QMAN_RESTORE on) -- scal is the cause.
#   NO-CHANGE  : still BUSY, the witness shows the restore landed (or the read
#                is a hole) -- the residual is elsewhere (h853/vendor).
#   FAULT      : a write faults the device (AXI/RAZWI/qm_sw) -- close the item.
#
# Arms (ONE per container invocation; every exiting arm resets the card, wait
# ~40 s for `Successfully finished resetting` before the next):
#   copy    : the h848 8-shape staging burst, STAGING_CG_WAIT=1, STAGING_QID
#             unset (copy qid 0), CS_TIMEOUT_S=900, CS_TIMEOUT_US=5e5. Polls the
#             copycs lines; kills after the 8th word (the h738/h782 floor).
#   group   : test-gaudi-mulmat-shipped, BATCH_WAIT= (empty => the launcher WAITS
#             the group CS), GROUP_SKIP_RESET=1, CS_TIMEOUT_S unset (30 s default
#             TDR is suppressed by the flag), BATCH_TIMEOUT_US=8000. A group CS
#             that completes prints no "CS .. not completed".
#   shipped : the shipped claim env (BATCH_WAIT=words), GROUP_SKIP_RESET=1, to
#             preserve PASS(0/0) + ENGAGED/RETIRED.
#
# Usage: h855_probe.sh copy|group|shipped
set -u
[ -d /mnt/build_gaudi ] || { echo "h855: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1

BOP=./test-backend-ops;          [ -f "$BOP" ] || BOP=./bin/test-backend-ops
MSH=./test-gaudi-mulmat-shipped; [ -f "$MSH" ] || MSH=./bin/test-gaudi-mulmat-shipped
chmod +x "$BOP" "$MSH" 2>/dev/null || true

FAULT_RE='AXI HBW|RAZWI|qm_sw_err|qm_sw|ARC_AXI|PCIE_ADDR_DEC_ERR|not completed in|Going to reset|reset device|no usable device'

# ---- Arm copy: the 8-shape staging burst on qid 0 + the QMAN witness --------
run_copy() {
    local log="$OUT/h855_copy.${REV}.log" raw="$OUT/h855_copy.raw.${REV}.log"
    : > "$log"
    echo "=== h855 copy (STAGING_QID unset, CG_WAIT=1, QMAN_RESTORE=1) @ rev=$REV $(date -u +%FT%TZ) ===" >>"$log"
    env GGML_GAUDI_SCAL_COPY=1 GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_STAGING_CG=1 \
        GGML_GAUDI_STAGING_CG_WAIT=1 GGML_GAUDI_STAGING_QID= \
        GGML_GAUDI_QMAN_RESTORE=1 \
        GGML_GAUDI_BATCH_WAIT=words GGML_GAUDI_BATCH=1 \
        GGML_GAUDI_CS_TIMEOUT_US=500000 GGML_GAUDI_CS_TIMEOUT_S=900 \
        "$BOP" test -o ADD -p '' -b GAUDI0 >"$raw" 2>&1 &
    local pid=$! i
    for i in $(seq 1 1200); do
        grep -q 'completion word .* = 8 after' "$raw" 2>/dev/null && break
        grep -q 'copycs .*status=COMPLETED'      "$raw" 2>/dev/null && break
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.1
    done
    echo "poll: ~$((i * 100)) ms (8th word or a COMPLETED copycs or driver exit)" >>"$log"
    sleep 0.3
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null

    local words copycs comp busy ioerr other ebusy restore pre wit
    words=$(grep -c 'gaudi-h756-word] completion word' "$raw")
    copycs=$(grep -c 'gaudi-h848-copycs] copycs' "$raw")
    comp=$(grep -c 'gaudi-h848-copycs] copycs.*status=COMPLETED' "$raw")
    busy=$(grep -c 'gaudi-h848-copycs] copycs.*status=BUSY' "$raw")
    ioerr=$(grep -c 'gaudi-h848-copycs] copycs.*status=IOCTL_ERR' "$raw")
    other=$(( copycs - comp - busy - ioerr ))
    ebusy=$(grep -c 'Device or resource busy' "$raw")
    restore=$(grep -c '\[h855-qman\] restore' "$raw")
    pre=$(grep -c 'pre-restore' "$raw")
    wit=$(grep -c 'at-copycs' "$raw")
    {
        echo "---- h855 copy summary (rev=$REV) ----"
        echo "H855_COPY words=$words copycs=$copycs COMPLETED=$comp BUSY=$busy IOCTL_ERR=$ioerr OTHER=$other ebusy=$ebusy restore_cb=$restore pre_restore_reads=$pre witness_at_copycs=$wit"
        echo "  copycs lines:"
        grep 'gaudi-h848-copycs] copycs' "$raw" | sed 's/^/    /' | head -20
        echo "  restore commits:"
        grep '\[h855-qman\] restore' "$raw" | sed 's/^/    /' | head -8
        echo "  witness (pre-restore + at-copycs):"
        grep '\[h855-qman\].*PDMA0:' "$raw" | sed 's/^/    /' | head -14
        echo "  fault/reset lines (host journal has the rest):"
        grep -iE "$FAULT_RE" "$raw" | tail -6 | sed 's/^/    /'
    } | tee -a "$log"
    echo "raw driver: $raw" >>"$log"
    echo "RESULT copy: COMPLETED=$comp BUSY=$busy (COMPLETED>0 => SCAL-CAUSE)"
}

# ---- Arm group: does the batch-group CS complete with the restore on? -------
run_group() {
    local log="$OUT/h855_group.${REV}.log"
    local -a menv=( GGML_GAUDI_MME_MUL_MAT=1 GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1
                    GGML_GAUDI_STAGING_CG=1 GGML_GAUDI_BATCH_WAIT=cs GGML_GAUDI_CCB_AREA=host_shared
                    GGML_GAUDI_MME_STATIC_OPCODE=sfg
                    GGML_GAUDI_QMAN_RESTORE=1 GGML_GAUDI_GROUP_SKIP_RESET=1 GGML_GAUDI_CS_TRACE=1
                    GGML_GAUDI_BATCH_TIMEOUT_US=8000 )
    local bud=360 t0 t1 rc
    {
        echo "=== h855 group (cswait, QMAN_RESTORE=1, GROUP_SKIP_RESET=1) @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "env: ${menv[*]}  (CS_TIMEOUT_S UNSET => 30 s default TDR, flag-suppressed)"
    } >"$log"
    t0=$(date +%s)
    timeout "$bud" env "${menv[@]}" "$MSH" </dev/null >>"$log" 2>&1
    rc=$?
    t1=$(date +%s)
    {
        echo "---- h855 group summary (rev=$REV) rc=$rc wall=$((t1-t0))s ----"
        echo "  attest: $(grep -m1 'hlthunk launcher: card' "$log" || echo '(none)')"
        grep -m1 'MOCK' "$log" >/dev/null && echo "  !! MOCK -- nothing computed"
        echo "  restore commits: $(grep -c '\[h855-qman\] restore' "$log")"
        echo "  group-CS wait statuses:"
        grep -E 'CS .* not completed|batch: CS .* not completed' "$log" | sed 's/^/    /' | head
        echo "  PASS lines:"; grep -E '^\[MULMAT (AXIS_N|AXIS_K)\] (PASS|FAIL|NMSE)' "$log" | sed 's/^/    /'
        echo "  seam:"; grep -E 'mme-mulmat seam (ENGAGED|RETIRED|BOUND)' "$log" | sed 's/^/    /'
        echo "  [cs-live] lines:"; grep '\[cs-live\]' "$log" | sed 's/^/    /' | head -20
        echo "  fault/timeout markers in-log:"
        grep -iE "$FAULT_RE" "$log" | tail -6 | sed 's/^/    /'
        echo "  last 6 lines:"; tail -6 "$log" | sed 's/^/    /'
    } | tee -a "$log"
    local nc; nc=$(grep -cE 'CS .* not completed' "$log")
    echo "RESULT group: group_cs_not_completed=$nc (0 => the group CS completed => SCAL-CAUSE)"
}

# ---- Arm shipped: preserve PASS(0/0) + ENGAGED/RETIRED ----------------------
run_shipped() {
    local log="$OUT/h855_shipped.${REV}.log"
    local -a menv=( GGML_GAUDI_MME_MUL_MAT=1 GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1
                    GGML_GAUDI_STAGING_CG=1 GGML_GAUDI_BATCH_WAIT=words
                    GGML_GAUDI_CCB_AREA=host_shared GGML_GAUDI_MME_STATIC_OPCODE=sfg
                    GGML_GAUDI_QMAN_RESTORE=1 GGML_GAUDI_GROUP_SKIP_RESET=1 GGML_GAUDI_CS_TRACE=1 )
    local bud=360 t0 t1 rc
    {
        echo "=== h855 shipped (QMAN_RESTORE=1) @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "env: ${menv[*]}"
    } >"$log"
    t0=$(date +%s)
    timeout "$bud" env "${menv[@]}" "$MSH" </dev/null >>"$log" 2>&1
    rc=$?
    t1=$(date +%s)
    {
        echo "---- h855 shipped summary (rev=$REV) rc=$rc wall=$((t1-t0))s ----"
        echo "  attest: $(grep -m1 'hlthunk launcher: card' "$log" || echo '(none)')"
        echo "  restore commits: $(grep -c '\[h855-qman\] restore' "$log")"
        echo "  PASS lines:"; grep -E '^\[MULMAT (AXIS_N|AXIS_K)\] (PASS|FAIL|NMSE)' "$log" | sed 's/^/    /'
        echo "  seam:"; grep -E 'mme-mulmat seam (ENGAGED|RETIRED|BOUND)' "$log" | sed 's/^/    /'
        echo "  [cs-live] lines:"; grep '\[cs-live\]' "$log" | sed 's/^/    /' | head -20
        echo "  last 6 lines:"; tail -6 "$log" | sed 's/^/    /'
    } | tee -a "$log"
}

case "${1:-}" in
    copy)    run_copy;    exit 0 ;;
    group)   run_group;   exit 0 ;;
    shipped) run_shipped; exit 0 ;;
    *) echo "usage: $0 copy|group|shipped" >&2; exit 1 ;;
esac
