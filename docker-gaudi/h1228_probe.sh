#!/bin/bash
# h1228 -- the half-item body at 24 TPCs (the user's "2 lanes instead of 4" sketch).
#
# SUPERSEDED by h1265 (2026-12-04): gemv_q4_0_blk128half and the stage-probe
# GAUDI_STAGE_BODY=half arm were retired; the rung now REFUSES "half". Kept for
# the round's log only.
# The half body (256-row items) holds 2 row blocks instead of 4: 29 VRF vs 39, 10 free.
# On the SAME weight plane (items=12 groups = 6144 rows), compare shuf@12 (1 item/TPC)
# with half@24 (1 half-item/TPC) and half@12 (2/TPC). k=17408, mask 0xF, 1 item/TPC.

echo "h1228_probe.sh: SUPERSEDED by h1265 -- the stage-probe GAUDI_STAGE_BODY=half arm and gemv_q4_0_blk128half were retired; this driver cannot run. Exiting 3." >&2
exit 3
