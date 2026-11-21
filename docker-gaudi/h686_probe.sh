#!/bin/bash
# h686 -- the CpDma-wrapped lower-CP copy: does a pool->pool LIN_DMA CB that
# RETIRES when prepended with a PACKET_CP_DMA packet, where the identical CB
# without the prefix is BUSY (h677: qid 0/4/20, status 1)?
#
# scal wraps every LOWER-CP program in a CpDma packet (scal_qman_gaudi2.cpp:88-96):
# the submitted CB is the 16-B packet, whose src_addr points one c_cl_size (128 B)
# past the packet where the program bytes live. The backend submits the same
# LIN_DMA directly and it reads BUSY. This probe runs the SAME program two ways,
# one FRESH process per form (a BUSY CS wedges its queue):
#
#   direct  GAUDI_H656_ARM=a      the control -- MUST reproduce BUSY
#   cpdma   GAUDI_H656_ARM=cpdma  the CpDma prefix -- the one variable
#
# RETIRES iff the cpdma form shows status COMPLETED (0) AND bytes MATCH on a
# NON-VACUOUS pre-state (src/dst pre-filled distinct; VACUOUS is printed if not).
# BUSY iff it does not retire -- then the prefix is not the differential.
#
# A device FAULT ends the lane (<= 1 fault). A direct control that does not
# reproduce BUSY ends the lane: the apparatus moved.
#
# Usage (inside the device container, from /mnt/build_gaudi):
#   ./h686_probe.sh
set -u

[ -d /mnt/build_gaudi ] || { echo "h686: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
[ -x ./gaudi-bringup ] || { echo "h686: ./gaudi-bringup missing" >&2; exit 1; }
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1

FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err'
QID="${H686_QID:-0}"   # qid 0 = PDMA_0_0, the h656/h677 control cell (same qid, both forms)

run_form() { # <form:direct|cpdma> <arm:a|cpdma>
    local form="$1" arm="$2"
    local log="$OUT/h686_${form}.${REV}.log"
    : > "$log"
    echo "===== h686 form=$form arm=$arm qid=$QID rev=$REV =====" | tee -a "$log"
    # The shipped config (":/default.json"), NOT a 256 MB pool patch: this is a
    # transport measurement, and the h656/h677 control ran on the shipped config.
    env -u SCAL_CFG_OVERRIDE_PATH \
        GAUDI_H656_ARM="$arm" \
        GAUDI_H677_QID="$QID" \
        GAUDI_H656_CFG="${H686_CFG:-:/default.json}" \
        GAUDI_H656_SETTLE_MS="${H686_SETTLE_MS:-1000}" \
        ./gaudi-bringup h656_arm0 2>&1 | tee -a "$log"
    local rc=${PIPESTATUS[0]}
    echo "  form $form rc=$rc" | tee -a "$log"
    if grep -Eq "$FAULT_RE" "$log"; then
        echo "  !! FAULT signature in $log -- the lane ends here (no retry)" >&2
        return 3
    fi
    if grep -q 'MOCK launcher' "$log"; then
        echo "  !! MOCK launcher -- nothing ran" >&2
        return 4
    fi
    grep -E '^\[H656 ' "$log" | sed 's/^/  /' | tee -a "$log"
    return 0
}

echo "h686 rev=$REV out=$OUT qid=$QID"
# The control FIRST: the direct program on the same binary/qid. It MUST read BUSY,
# or the apparatus moved and the cpdma cell may not be trusted.
run_form direct a; rd=$?
[ "$rd" -ge 3 ] && exit "$rd"
if ! grep -q 'BUSY: accepted, never retired' "$OUT/h686_direct.${REV}.log"; then
    echo "  !! the direct control did not reproduce BUSY -- the apparatus moved; STOP" >&2
    exit 5
fi

run_form cpdma cpdma; rc=$?
[ "$rc" -ge 3 ] && exit "$rc"

# the deciding line: COMPLETED + non-vacuous MATCH => RETIRES; BUSY => prefix is
# not the differential.
echo "h686 done:"
grep -hE '^\[H656 (PASS|FAIL)\] \((a0|cpdma)\)' "$OUT"/h686_*.${REV}.log 2>/dev/null | sed 's/^/  /'
exit 0
