#!/bin/bash
# h313: carry the 44-B MME launch program on scal's compute0 stream.
#
# The pre-card contract trace says scal creates a stream only from the config's
# stream sets at init (scal_cfg.cpp:260-279) and the compute scheduler's
# configured ids are 0..14 (configs/gaudi2/default.json:456-511); the backend's
# CCB_DEFAULT_STREAM_ID = 31 is outside that set, so the FW never stages it.
# This arm submits the SAME program through the ring of the stream the FW
# services (compute0), via scal_stream_submit.
#
# smoke is the canary: stop if it is not rc=0. One dispatch, one reset risk.
set -u
cd /mnt/build_gaudi

echo "=== h313: smoke ==="
./gaudi-bringup smoke
rc=$?
echo "[h313] smoke rc=$rc"
if [ "$rc" -ne 0 ]; then
    echo "[h313] smoke failed — not spending the dispatch"
    exit "$rc"
fi

echo "=== h313: raw_mme on scal compute0 ==="
env GAUDI_RAW_DISPATCH_STREAM=compute0 ./gaudi-bringup raw_mme
rc=$?
echo "[h313] raw_mme(compute0) rc=$rc"
exit "$rc"
