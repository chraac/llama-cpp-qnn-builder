#!/bin/bash
# h317: the 12-B ALLOC_BARRIER_V2, then one dispatch on scal's compute0 stream.
#
# h313 proved the transport services compute0 (PDMA 4/4, submit rc=0) but the
# 44-B launch program never completed. Source-first found the defect: our
# ALLOC_BARRIER_V2 was 8 B while production's captured program carries 12 B
# (third dword 1, degrade/discard mcid counts), so the FW ate the following
# dispatch's first word. This build emits the 48-B program. The rung prints the
# whole program (and the alloc barrier's three dwords) and reads stream 0's
# context (0x55a0, 14 dwords) before the submit and after the wait: dccm_pi
# advancing is the staging witness h313's arm missed.
#
# smoke is the canary: stop if it is not rc=0. At most two dispatches: the
# 48-B arm, then -- only if it fails -- the pre-registered trailing
# FENCE_INC_IMMEDIATE arm. Stop at the second fault.
set -u
cd /mnt/build_gaudi

echo "=== h317: smoke ==="
./gaudi-bringup smoke
rc=$?
echo "[h317] smoke rc=$rc"
if [ "$rc" -ne 0 ]; then
    echo "[h317] smoke failed — not spending the dispatch"
    exit "$rc"
fi

echo "=== h317: raw_mme on scal compute0 (48-B program, 12-B alloc barrier) ==="
env GAUDI_RAW_DISPATCH_STREAM=compute0 ./gaudi-bringup raw_mme
rc=$?
echo "[h317] raw_mme(compute0) rc=$rc"
if [ "$rc" -eq 0 ]; then
    echo "[h317] arm 1 retired — fence arm not spent"
    exit 0
fi

echo "=== h317: arm 2 (pre-registered) — trailing FENCE_INC_IMMEDIATE ==="
env GAUDI_RAW_DISPATCH_STREAM=compute0 GAUDI_RAW_DISPATCH_FENCE=1 ./gaudi-bringup raw_mme
rc2=$?
echo "[h317] raw_mme(compute0+fence) rc=$rc2"
exit "$rc2"
