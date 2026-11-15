#!/bin/bash
# h324: does the scheduler ring program carry PRODUCTION's dispatch SHAPE and
# still get consumed?
#
# One card submit, opt-in arm. The program shape under test (GAUDI_RAW_PROGRAM=
# production): UPDATE_RECIPE_BASE_V2 with 4 addrs / 4 groups, ALLOC_BARRIER_V2
# target 36 on groups {0,1,2,3}, TWO DISPATCH_COMPUTE_ECB_LIST_V3 (MME group 0,
# TPC group 1 with use_gc_nop=1), DISPATCH_BARRIER on groups {0,1,2,3}. The ECB
# lists move into the scal pool (device memory), as production's capture does.
# The MME CB and the operands are unchanged. Unset = today's exact 48-B program.
#
# PASS: the completion group publishes (cg counter reaches the wait target) OR a
#       NEW FW-visible response appears ([H324] fw assert/exception/checkpoint
#       non-zero, or ACP CI < PI).
# FAIL: identical CI/cg to h320 with no new FW state.
set -u
cd /mnt/build_gaudi

echo "=== h324 smoke (baseline sanity) ==="
./gaudi-bringup smoke
SMOKE_RC=$?
echo "[h324] smoke rc=$SMOKE_RC"
if [ "$SMOKE_RC" -ne 0 ]; then
    echo "[h324] smoke failed — aborting before the production submit"
    echo "[h324] rcs: smoke=$SMOKE_RC raw_mme=skipped"
    exit "$SMOKE_RC"
fi

echo "=== h324 production-shaped program, ONE submit (compute0) ==="
env GAUDI_RAW_DISPATCH_STREAM=compute0 GAUDI_RAW_PROGRAM=production ./gaudi-bringup raw_mme
RAW_RC=$?
echo "[h324] raw_mme(production) rc=$RAW_RC"

echo "[h324] rcs: smoke=$SMOKE_RC raw_mme=$RAW_RC"
exit "$RAW_RC"
