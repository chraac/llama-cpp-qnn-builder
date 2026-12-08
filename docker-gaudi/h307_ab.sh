#!/bin/bash
# h307 card queue — the 46-cw blk128 arm (wright addressing) against its 51-cw
# parent and the shipped 256-row body. ONE container, one shape.
#
# SUPERSEDED by h1265 (2026-12-04): gemv_q4_0_blk128c4 was retired with its
# source, and the stage-probe arms that loaded it by name are gone, so
# GAUDI_SPMU_Q4X_KERNEL=ggml_gemv_q4_0_blk128c4 now fails to load. Kept for the
# round's log only; do not re-run against a post-h1265 build.
#
#   zp      shipped 256-row int32+zp body (GAUDI_SPMU_Q4X_BODY=q4_0_zp)
#   shuf    gemv_q4_0_blk128shuf, the 51-cw parent (39 VRF, 0 spill)
#   c4      gemv_q4_0_blk128c4, 46 cw (41 VRF, 512 B VLM)   <- the arm
#   c4_again  c4 repeated AFTER the other arms, so VLM holds their spills —
#             the FA hazard class ("only after a large op sweep")
#
# Shape/settings verbatim from h223/h242: K=14336 N=4096, sweep [0,24),
# 100 launches, warmup 3. Stops on the first failing arm; a device fault ends
# the session and is not retried.

echo "h307_ab.sh: SUPERSEDED by h1265 -- gemv_q4_0_blk128c4 was retired; this driver cannot run. Exiting 3." >&2
exit 3
