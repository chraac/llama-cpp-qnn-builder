#!/bin/bash
# h677 -- the queue that never retires: is PDMA_0_0 the differential, or the
# submission path?
#
# h668 refuted the register story; what survives is ONE differential -- the
# queue. scal submits its own legacy CSs on PDMA_1_0 (scal_qman_gaudi2.cpp:8-14)
# and they retire; the backend's copy CS is pinned to PDMA_0_0
# (gaudi-hlthunk-session.h:247). This probe runs the SAME pool->pool LIN_DMA CB
# on three queues, one FRESH process per cell (a BUSY CS wedges its queue):
#
#   qid 0  PDMA_0_0  the h656 control -- MUST reproduce BUSY
#   qid 4  PDMA_1_0  scal's own copy queue
#   qid 20 TPC_0_0   a non-copy queue (a retire there is a dispatch, not a copy)
#
# Per cell: submit, wait status, and a byte-check (src vs dst before/after). The
# byte-check prints VACUOUS when src == dst before the submit -- never a pass.
#
# A device FAULT ends the lane. A control that does not reproduce BUSY ends the
# lane too: the apparatus moved and no other cell may be trusted.
#
# Usage (inside the device container, from /mnt/build_gaudi):
#   ./h677_probe.sh
set -u

[ -d /mnt/build_gaudi ] || { echo "h677: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
[ -x ./gaudi-bringup ] || { echo "h677: ./gaudi-bringup missing" >&2; exit 1; }
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1

FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err'

echo "h677 rev=$REV out=$OUT"
control_ok=0
for q in 0 4 20; do
    log="$OUT/h677_q${q}.${REV}.log"
    : > "$log"
    echo "===== h677 qid $q rev=$REV =====" | tee -a "$log"
    # The shipped config (":/default.json"), NOT a 256 MB pool patch: this is the
    # transport control, and the h656 control ran on the shipped config.
    env -u SCAL_CFG_OVERRIDE_PATH \
        GAUDI_H656_ARM=a \
        GAUDI_H677_QID="$q" \
        GAUDI_H656_CFG="${H677_CFG:-:/default.json}" \
        GAUDI_H656_SETTLE_MS="${H677_SETTLE_MS:-1000}" \
        ./gaudi-bringup h656_arm0 2>&1 | tee -a "$log"
    rc=${PIPESTATUS[0]}
    echo "  qid $q rc=$rc" | tee -a "$log"
    if grep -Eq "$FAULT_RE" "$log"; then
        echo "  !! FAULT signature in $log -- the lane ends here (no retry)" >&2
        exit 3
    fi
    if grep -q 'MOCK launcher' "$log"; then
        echo "  !! MOCK launcher -- nothing ran" >&2
        exit 4
    fi
    grep -E '^\[H656 ' "$log" | sed 's/^/  /' | tee -a "$log"
    if [ "$q" = 0 ]; then
        if grep -q 'BUSY: accepted, never retired' "$log"; then
            control_ok=1
        else
            echo "  !! qid 0 did not reproduce BUSY -- the apparatus moved; STOP" >&2
            exit 5
        fi
    fi
done

echo "h677 done: control BUSY=$control_ok (rc 2/1 on a cell = no retire, not a fault)"
grep -hE '^\[H656 ' "$OUT"/h677_q*.${REV}.log 2>/dev/null | sed 's/^/  /'
exit 0
