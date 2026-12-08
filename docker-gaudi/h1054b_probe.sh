#!/bin/bash
# h1054b -- the missing control for h1054: does the epilogue still cost anything
# at the REAL shape (1 chain per partition)?
#
# h1054 measured stage 4 (the body) at k=17408 items=10 parts=10 -> 502.2 us,
# 88.7 GB/s weight-only. That is either (a) the epilogue, or (b) single-chain
# latency that has nothing to do with the epilogue. h1032's ladder was measured
# at items=128 (10.7 chains/partition), so it cannot answer this.
#
# Arms (all k=17408, parts=10, one container):
#   stage 0  load only
#   stage 1  + u4->u8 convert
#   stage 2  + acc16 x2 MAC
#   stage 3  + shuffle + activation plane
#   stage 4  + w_d scales + fold/convert + mul + mac + store   (the body)
# at items=10 (1 chain/part) and items=40 (4 chains/part).
#
# If stage 3 at 1 chain also reads ~89 GB/s, the epilogue is irrelevant at the
# real shape and the limiter is chain-level memory parallelism. If stage 3 reads
# several hundred, the epilogue is even bigger than h1033 measured.
#
# SUPERSEDED by h1265 (2026-12-04): the numeric GAUDI_STAGE arms pass an empty body, which the rung refuses. The rung
# refuses it; kept as a stub so a plan record's driver path still resolves.

echo "h1054b_probe.sh: SUPERSEDED by h1265 -- the numeric GAUDI_STAGE arms pass an empty body, which the rung refuses; this driver cannot run. Exiting 3." >&2
exit 3
