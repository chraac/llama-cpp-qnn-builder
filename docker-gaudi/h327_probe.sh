#!/bin/bash
# h327 Item 1R: the engine's ECB-list ladder. Run inside the device container
# (cd /mnt/build_gaudi); one ladder arm per invocation, ONE launch submit.
#
# The variable is the ECB list CONTENT/RESIDENCY, not the descriptor SOB (the
# SOB is fc101000 in the working h289 replay and every failing rung alike).
# The transport is held fixed to the working h289 replay's: scal's compute0
# stream (stream 31 is never staged by the FW — h313). The program is the
# rung's default 48-B one (GAUDI_RAW_PROGRAM is NOT set).
#
#   a  GAUDI_RAW_ECB_OPCODE=5           static-desc opcode 4 -> 5
#   b  + GAUDI_RAW_LISTS=pool           both lists into the scal pool region
#                                       (+0x1000/+0x1100), published by the
#                                       existing region PDMA
#   c  + GAUDI_RAW_DYN=vendor           the captured 256-B vendor dynamic list
#
# PASS: the engine executes (MME_CMD +0xB004 moves off 0 and/or C changes) and
# the completion group reaches 5 (wait rc=0). smoke is the canary: stop if it
# is not rc=0. A wedge is fatal — do not retry it.
set -u
cd /mnt/build_gaudi

ARM=${1:-}
case "$ARM" in
    a|b|c) ;;
    *)
        echo "usage: h327_probe.sh <a|b|c>"
        exit 2
        ;;
esac

case "$ARM" in
    a) LIST_ENV="GAUDI_RAW_ECB_OPCODE=5" ;;
    b) LIST_ENV="GAUDI_RAW_ECB_OPCODE=5 GAUDI_RAW_LISTS=pool" ;;
    c) LIST_ENV="GAUDI_RAW_ECB_OPCODE=5 GAUDI_RAW_LISTS=pool GAUDI_RAW_DYN=vendor" ;;
esac

echo "=== h327: smoke (canary) ==="
./gaudi-bringup smoke
rc=$?
echo "[h327] smoke rc=$rc"
if [ "$rc" -ne 0 ]; then
    echo "[h327] smoke failed - not spending the arm"
    exit "$rc"
fi

echo "=== h327: 1R-$ARM raw_mme on scal compute0 ($LIST_ENV) ==="
env GAUDI_RAW_DISPATCH_STREAM=compute0 $LIST_ENV ./gaudi-bringup raw_mme
rc=$?
echo "[h327] 1R-$ARM raw_mme rc=$rc"
echo "[h327] rcs: smoke=0 raw_mme=$rc arm=1R-$ARM"
exit "$rc"
