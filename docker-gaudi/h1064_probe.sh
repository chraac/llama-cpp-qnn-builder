#!/bin/bash
# h1064 items 1-2 -- price the 256-row HALF-item body against the shipped
# 512-row body over the SAME w_q plane, plus the bitwise output diff.
#
# SUPERSEDED by h1265 (2026-12-04): the stage-probe GAUDI_STAGE_BODY=half arm and
# gemv_q4_0_blk128half were retired; the rung now REFUSES "half". Kept for the
# round's log only.
#
# Both bodies run the real ELFs by name (GAUDI_STAGE_BODY=shuf|half) through the
# stage_probe rung, with the stage-4 / production descriptor: {w_pad,1} f32 store,
# n_tok=1, index_space[1]=1. `GAUDI_STAGE_ITEMS` is the number of 512-row GROUPS
# for BOTH bodies, so the plane is identical:
#   k=17408, items=10  ->  w_pad = 5120 rows, w_q = 5120*8704 = 44.56 MB
#   shuf body: index_space[0] = 10 (512-row items)
#   half body: index_space[0] = 20 (256-row items)
#
# Arms: parts {10,16} x masks {0x3 = 12 TPCs, 0xF = 24 TPCs}. NOTE the launcher
# clamps parts to the 512-row-group item count for the SHIPPED body (items=10),
# so at parts=16 the shipped body runs 10 effective partitions while the half
# body (items=20) can use up to 16 (capped at sram: 12 at mask 0x3, 16 at 0xF).
# The parts=10 arms are the clean same-effective-parts comparison; the ratio is
# still printed at every (parts,mask) and annotated.
#
# The bitwise diff: the parts=10 mask=0x3 arms also dump their f32 output
# (GAUDI_STAGE_DUMPFILE) to $OUT; the two dumps are compared off-line on the
# dev box. The rung's planes are a fixed deterministic pattern, so two separate
# invocations see identical inputs.

echo "h1064_probe.sh: SUPERSEDED by h1265 -- the stage-probe GAUDI_STAGE_BODY=half arm and gemv_q4_0_blk128half were retired; this driver cannot run. Exiting 3." >&2
exit 3
