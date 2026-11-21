#!/bin/bash
# h651 -- the CLEAN, PDMA-only fill rate into a scal `global_hbm` buffer.
#
# Three numbers exist and none of them is this one:
#   25.6 GB/s   PDMA device-to-device into `hbm_shared`, 1 GiB of traffic, one
#               submit per cell (h637 fill arm).
#   12.6 GB/s   PDMA h2d from the host_shared stage into hbm_shared (h637) --
#               the host link, not the pool.
#   12.84 GB/s  h650's staged publish of 270 MiB into global_hbm: 34 host
#               memcpys + 34 submits + 34 waits. A recipe artifact.
#
# This run keeps the source device-resident (hbm_shared, patterned once by an
# UNTIMED PDMA h2d) and changes only the destination pool, so the number is the
# engine's rate into `global_hbm`'s device VAs (region 0; h649/h650 proved those
# VAs). One submit per cell, one completion credit per submit, no host memcpy in
# any timed region. A 4 KiB destination sample (head + tail) is read back over
# pdma_rx0 and compared byte-for-byte, so a "fast" cell cannot be a no-op.
#
#   cell 1  global_hbm   4 MiB  x1      (the small-transfer floor)
#   cell 2  global_hbm  64 MiB  x1
#   cell 3  global_hbm  64 MiB  x16     (= 1 GiB of traffic -- THE number)
#   cell 4  hbm_shared  64 MiB  x16     (same-session control vs h637's 25.6)
#
# A device FAULT ends the lane: no variant sweep, no retry, no second run.
# Never program a core address into an engine (global_hbm's core VA is 0); no
# ARC0 DCCM block read. If scal_allocate_buffer(global_hbm, 64 MiB) fails, the
# rung descends and reports the rc plus the largest size that succeeded.
#
# Usage: ./h651_probe.sh
set -u

[ -d /mnt/build_gaudi ] || { echo "h651: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
echo "h651 rev=$REV out=$OUT"

PATCH="/mnt/build_gaudi/scal_patch_256.json"
[ -f "$PATCH" ] || { echo "h651: $PATCH missing (stage docker-gaudi/scal_patch_256.json)" >&2; exit 1; }

# A fault stops the lane. A clean API refusal (alloc FAIL rc != 0) is NOT a fault
# and must not match. Same set as h637/h649/h650.
FAULT_RE='tpc_hbw_rresp_err|not completed|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err'

LOG="$OUT/h651_fill.$REV.log"
echo "--- gaudi-bringup h637_scal_arena arm=h651 (PDMA d2d: global_hbm vs hbm_shared) ---"
env GAUDI_H637_ARM=h651 \
    SCAL_CFG_OVERRIDE_PATH="$PATCH" \
    GAUDI_H651_TIMEOUT_US="${H651_TIMEOUT_US:-5000000}" \
    ./gaudi-bringup h637_scal_arena >"$LOG" 2>&1
RC=$?
echo "  rc=$RC log=$LOG"

echo "  --- decoded ---"
grep -E '^\[H637\] (arm=|pools:|compute0|buffers:|PDMA-)' "$LOG" | sed 's/^/  /'
grep -E '^\[H651\]' "$LOG" | sed 's/^/  /'
grep -E '^\[H651 (PASS|FAIL)\]' "$LOG" | sed 's/^/  /'

if grep -q 'MOCK' "$LOG"; then echo "  !! MOCK launcher -- nothing ran" >&2; exit 2; fi
if grep -Eq "$FAULT_RE" "$LOG"; then
    echo "  !! FAULT in $LOG -- device-level signal; STOP (report and exit)" >&2
    grep -Em3 "$FAULT_RE" "$LOG" | sed 's/^/    /' >&2
    exit 2
fi

if grep -q '^\[H651 PASS\]' "$LOG"; then
    echo "h651 PASS -- the clean global_hbm fill is above; the hbm_shared control is in the same log"
    exit 0
fi
echo "h651 NOT PASS -- see $LOG"
exit 1
