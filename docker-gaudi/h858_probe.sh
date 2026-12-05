#!/bin/bash
# h858 -- the completion experiment, one variable per arm.
#
# Arm mb      : GGML_GAUDI_CB_MSG_BARRIER=1 -- the copy CB's final packet carries
#               the message barrier (ctl bit 31). Vendor shape: hl-thunk-open
#               tests/common/dma.c:115-155 sets mb=MB_TRUE on every packet and
#               waits HL_WAIT_CS_STATUS_COMPLETED. QMAN_RESTORE is UNSET.
# Arm restore : GGML_GAUDI_QMAN_RESTORE=1 (core-only: cq_cfg0/arc_cq_cfg0/
#               cp_ext_switch, no cp_cfg). CB_MSG_BARRIER is UNSET (control).
# Arm both    : both knobs, only if mb alone does not complete.
#
# Readout: [gaudi-h848-copycs] copycs status=COMPLETED|BUSY|IOCTL_ERR, printed by
# GGML_GAUDI_STAGING_CG_WAIT=1 after the in-band word fires. COMPLETED>0 on the
# mb arm => MB-CAUSE (the barrier is the gate). Still BUSY => the barrier is
# necessary but not sufficient; run `restore` then `both`.
#
# Arms are ONE per container invocation; every exiting arm resets the card --
# wait ~40 s for "Successfully finished resetting" before the next.
#
# Usage: h858_probe.sh mb|restore|both|group [--group-arm mb|restore|both]
set -u
[ -d /mnt/build_gaudi ] || { echo "h858: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1

BOP=./test-backend-ops;          [ -f "$BOP" ] || BOP=./bin/test-backend-ops
MSH=./test-gaudi-mulmat-shipped; [ -f "$MSH" ] || MSH=./bin/test-gaudi-mulmat-shipped
chmod +x "$BOP" "$MSH" 2>/dev/null || true

FAULT_RE='AXI HBW|RAZWI|qm_sw_err|qm_sw|ARC_AXI|PCIE_ADDR_DEC_ERR|not completed in|Going to reset|reset device|no usable device'

ARM="${1:-}"
if [ "$ARM" = "group" ]; then CASE_ARM="${2:-mb}"; else CASE_ARM="$ARM"; fi
case "$CASE_ARM" in
    mb)      BARRIER_ENV=(GGML_GAUDI_CB_MSG_BARRIER=1); RESTORE_ENV=() ;;
    restore) BARRIER_ENV=(); RESTORE_ENV=(GGML_GAUDI_QMAN_RESTORE=1) ;;
    both)    BARRIER_ENV=(GGML_GAUDI_CB_MSG_BARRIER=1); RESTORE_ENV=(GGML_GAUDI_QMAN_RESTORE=1) ;;
    none)    BARRIER_ENV=(); RESTORE_ENV=() ;;
    *) echo "h858: unknown arm '$CASE_ARM' (mb|restore|both|none)" >&2; exit 1 ;;
esac

# ---- Arm copy: the h848 8-shape staging burst, qid 0, the CS wait printed ----
run_copy() {
    local log="$OUT/h858_copy_${CASE_ARM}.${REV}.log" raw="$OUT/h858_copy_${CASE_ARM}.raw.${REV}.log"
    : > "$log"
    echo "=== h858 copy arm=$CASE_ARM (STAGING_QID unset, CG_WAIT=1) @ rev=$REV $(date -u +%FT%TZ) ===" >>"$log"
    echo "env: barrier=(${BARRIER_ENV[*]:-unset}) restore=(${RESTORE_ENV[*]:-unset})" >>"$log"
    env GGML_GAUDI_SCAL_COPY=1 GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_STAGING_CG=1 \
        GGML_GAUDI_STAGING_CG_WAIT=1 GGML_GAUDI_STAGING_QID= \
        ${BARRIER_ENV[@]+"${BARRIER_ENV[@]}"} ${RESTORE_ENV[@]+"${RESTORE_ENV[@]}"} \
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

    local words copycs comp busy ioerr other ebusy restore
    words=$(grep -c 'gaudi-h756-word] completion word' "$raw")
    copycs=$(grep -c 'gaudi-h848-copycs] copycs' "$raw")
    comp=$(grep -c 'gaudi-h848-copycs] copycs.*status=COMPLETED' "$raw")
    busy=$(grep -c 'gaudi-h848-copycs] copycs.*status=BUSY' "$raw")
    ioerr=$(grep -c 'gaudi-h848-copycs] copycs.*status=IOCTL_ERR' "$raw")
    other=$(( copycs - comp - busy - ioerr ))
    ebusy=$(grep -c 'Device or resource busy' "$raw")
    restore=$(grep -c '\[h855-qman\] restore' "$raw")
    {
        echo "---- h858 copy summary (arm=$CASE_ARM rev=$REV) ----"
        echo "H858_COPY words=$words copycs=$copycs COMPLETED=$comp BUSY=$busy IOCTL_ERR=$ioerr OTHER=$other ebusy=$ebusy restore_cb=$restore"
        echo "  copycs lines:"
        grep 'gaudi-h848-copycs] copycs' "$raw" | sed 's/^/    /' | head -20
        echo "  restore commits:"
        grep '\[h855-qman\] restore' "$raw" | sed 's/^/    /' | head -8
        echo "  fault/reset lines:"
        grep -iE "$FAULT_RE" "$raw" | tail -6 | sed 's/^/    /'
    } | tee -a "$log"
    echo "raw driver: $raw" >>"$log"
    echo "RESULT copy arm=$CASE_ARM: COMPLETED=$comp BUSY=$busy (COMPLETED>0 => MB-CAUSE/SCAL-CAUSE by arm)"
}

# ---- Arm group: does the batch-group CS complete under the same knob? --------
run_group() {
    local log="$OUT/h858_group_${CASE_ARM}.${REV}.log"
    local -a menv=( GGML_GAUDI_MME_MUL_MAT=1 GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1
                    GGML_GAUDI_STAGING_CG=1 GGML_GAUDI_BATCH_WAIT=cs GGML_GAUDI_CCB_AREA=host_shared
                    GGML_GAUDI_MME_STATIC_OPCODE=sfg
                    GGML_GAUDI_GROUP_SKIP_RESET=1 GGML_GAUDI_CS_TRACE=1
                    GGML_GAUDI_BATCH_TIMEOUT_US=8000 )
    local bud=360 t0 t1 rc
    {
        echo "=== h858 group arm=$CASE_ARM @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "env: barrier=(${BARRIER_ENV[*]:-unset}) restore=(${RESTORE_ENV[*]:-unset}); CS_TIMEOUT_S unset (TDR flag-suppressed)"
    } >"$log"
    t0=$(date +%s)
    timeout "$bud" env "${menv[@]}" ${BARRIER_ENV[@]+"${BARRIER_ENV[@]}"} ${RESTORE_ENV[@]+"${RESTORE_ENV[@]}"} \
        "$MSH" </dev/null >>"$log" 2>&1
    rc=$?
    t1=$(date +%s)
    {
        echo "---- h858 group summary (arm=$CASE_ARM rev=$REV) rc=$rc wall=$((t1-t0))s ----"
        echo "  attest: $(grep -m1 'hlthunk launcher: card' "$log" || echo '(none)')"
        grep -m1 'MOCK' "$log" >/dev/null && echo "  !! MOCK -- nothing computed"
        echo "  restore commits: $(grep -c '\[h855-qman\] restore' "$log")"
        echo "  group-CS wait statuses:"
        grep -E 'CS .* not completed|batch: CS .* not completed' "$log" | sed 's/^/    /' | head
        echo "  PASS lines:"; grep -E '^\[MULMAT (AXIS_N|AXIS_K)\] (PASS|FAIL|NMSE)' "$log" | sed 's/^/    /'
        echo "  seam (the real ENGAGED count; fixtures echo the word too):"
        grep -E 'mme-mulmat seam (ENGAGED|RETIRED|BOUND)' "$log" | sed 's/^/    /'
        echo "  [cs-live] lines:"; grep '\[cs-live\]' "$log" | sed 's/^/    /' | head -20
        echo "  fault/timeout markers in-log:"
        grep -iE "$FAULT_RE" "$log" | tail -6 | sed 's/^/    /'
        echo "  last 6 lines:"; tail -6 "$log" | sed 's/^/    /'
    } | tee -a "$log"
    local nc; nc=$(grep -cE 'CS .* not completed' "$log")
    echo "RESULT group arm=$CASE_ARM: group_cs_not_completed=$nc (0 => the group CS completed)"
}

case "$ARM" in
    mb|restore|both|none) run_copy; exit 0 ;;
    group)                run_group; exit 0 ;;
    *) echo "usage: $0 mb|restore|both|none|group [-- <arm>]" >&2; exit 1 ;;
esac
