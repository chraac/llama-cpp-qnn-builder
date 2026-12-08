#!/bin/bash
# h1228b -- the half body WITH the block-ahead scale prefetch (33 VRF/0 VLM) at 12/24 TPCs.
#
# SUPERSEDED by h1265 (2026-12-04): gemv_q4_0_blk128half and the stage-probe
# GAUDI_STAGE_BODY=half arm were retired; the rung now REFUSES "half". Kept for
# the round's log only.
# Same plane comparisons: shuf@12 vs half@24 vs half+pf@24. Bitwise check on the side.

echo "h1228b_probe.sh: SUPERSEDED by h1265 -- the stage-probe GAUDI_STAGE_BODY=half arm and gemv_q4_0_blk128half were retired; this driver cannot run. Exiting 3." >&2
exit 3
