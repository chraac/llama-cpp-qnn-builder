#!/bin/bash
# h320: smoke, then ONE raw_mme dispatch on scal's compute0 stream with the
# ACP PI/CI witness named by h320 Item 0.
#
# scal's streamSubmit writes ACP_PI_REG_<id> = ACP + 4*id (core 0x4E8F000;
# scal_rt_gaudi2.cpp:137), and the FW advances ACP_CI_REG_<id> = ACP + 0x100 +
# 4*id (core 0x4E8F100) when it consumes. ccb[] is the registration surface,
# not the per-submit signal, so the h301/h308/h313/h317 ccb[0] reads could not
# see progress. PASS = CI0 moves past the PDMA PI (the FW consumed the program)
# or reaches the pre-wait PI with the completion path advancing; FAIL = CI0
# never moves -> the dispatch never reaches the FW's poll surface.
#
# One dispatch only (the plan): h314/h317 both wedged the queue with a second
# submit, so there is no trailing arm this session.
set -u
cd /mnt/build_gaudi

echo "=== h320: smoke ==="
./gaudi-bringup smoke
rc=$?
echo "[h320] smoke rc=$rc"
if [ "$rc" -ne 0 ]; then
    echo "[h320] smoke failed — not spending the dispatch"
    exit "$rc"
fi

echo "=== h320: raw_mme on scal compute0 (ACP PI/CI witness) ==="
env GAUDI_RAW_DISPATCH_STREAM=compute0 ./gaudi-bringup raw_mme
rc=$?
echo "[h320] raw_mme(compute0) rc=$rc"
exit "$rc"
