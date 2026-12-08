#!/bin/bash
# h1054 -- the shape-exact arm: stage 4 at the real op's item count.
#
# THE TWIN IS STAGE 4 ITSELF. No new ELF was built: stage 4's index space
# (rb, c) is get_index_space_offset()/size()-driven and its output descriptor is
# the rung's {w_pad,1} f32 -- at GAUDI_STAGE_ITEMS=10 that is {5120,1}, exactly
# the production blk128 dispatch (gaudi-ops.cpp:4444 w_pad/512=10, tensors[4] =
# gaudi_tensor_view(dst) = {5120,1}). Nothing about the item count or the store
# is compile-time-fixed, so the stage-8 twin would be byte-for-byte stage 4.
# The only difference between the 685-GB/s probe point (items=128) and the real
# op (items=10) is the index space and the partition count.
#
# This driver prices the three remaining causes of the body's ~470 vs probe 685:
#   * item 0 -- the shape: stage 4 at items=10 parts=10 (the real op) vs 685.
#   * item 1 -- the floor: fit t = floor + traffic/R at items {10,20,40,80},
#     parts {8,10}, k=5120 (each item 1.31 MB); report floor and floor%.
#   * item 3 -- the overlap: items=20 vs items=10 at the same parts (per byte).
#   * + a DIRECT real-shape arm at k=17408 items=10 (44.6 MB, the 27B's GEMV)
#     so the rate is measured, not extrapolated (the plan's strongest objection).
#
# All arms in ONE container. Weight-only GB/s is the headline (the rung prints
# it); "reads" GB/s is the all-reads figure (w_q+x_q+w_d+x_d). The floor is
# subtracted before any stage is called slower.
#
# SUPERSEDED by h1265 (2026-12-04): the numeric GAUDI_STAGE arms pass an empty body, which the rung refuses. The rung
# refuses it; kept as a stub so a plan record's driver path still resolves.

echo "h1054_probe.sh: SUPERSEDED by h1265 -- the numeric GAUDI_STAGE arms pass an empty body, which the rung refuses; this driver cannot run. Exiting 3." >&2
exit 3
