#!/bin/bash
# h1066 item 1 (the last open arm) -- price the "look" load-use variant
# (gemv_q4_0_blk128look) against the shipped 512-row body (gemv_q4_0_blk128shuf)
# over the SAME w_q plane, plus the bitwise output diff.
#
# The plan's item 0 closed card-free: the look body keeps the emitted word count
# DEAD FLAT (215 bundles, 50 loop cw) and only moves the four per-group weight
# loads one group earlier, but compiles at 41 VRF / 512 B VLM. The plan's 0-VLM
# gate rejected it on convention, yet the spill is a parked pair across the c0
# loop (2 stores preheader, 2 loads after, ZERO inside the loop) -- so its cost
# is per LAUNCH, not per block, and was unmeasured. This settles it.
#
# Both bodies run the real ELFs by name (GAUDI_STAGE_BODY=shuf|look) through the
# stage_probe rung, with the stage-4 / production descriptor: {w_pad,1} f32 store,
# n_tok=1, index_space[1]=1. `GAUDI_STAGE_ITEMS` is the number of 512-row GROUPS
# and BOTH bodies use the same index space (items work items), so the plane is
# identical:
#   k=17408, items=10  ->  w_pad = 5120 rows, w_q = 5120*8704 = 44.56 MB
#   shuf body: index_space[0] = 10 (512-row items)
#   look body: index_space[0] = 10 (512-row items)
# One item per partition is the real decode shape: parts=10, mask=0x3 (12 TPCs).
#
# The bitwise diff: both arms dump their f32 output (GAUDI_STAGE_DUMPFILE) to
# $OUT; the two dumps are compared off-line on the dev box. The rung's planes
# are a fixed deterministic pattern and x_d is filled non-zero for a real body,
# so the output is non-zero and the diff is meaningful. A load-use change cannot
# alter a value, so the expectation is BITWISE EQUAL.
#
# SUPERSEDED by h1265 (2026-12-04): the GAUDI_STAGE_BODY=look arm selects an invalid body the rung refuses. The rung
# refuses it; kept as a stub so a plan record's driver path still resolves.

echo "h1066_probe.sh: SUPERSEDED by h1265 -- the GAUDI_STAGE_BODY=look arm selects an invalid body the rung refuses; this driver cannot run. Exiting 3." >&2
exit 3
