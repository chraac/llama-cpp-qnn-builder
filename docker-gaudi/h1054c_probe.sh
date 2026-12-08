#!/bin/bash
# h1054c -- resolve the h1054 contradiction: is the rung partitioning at all?
#
# h1054/h1054b measured stage 4 at k=17408 items=10 parts=10 -> 502 us, i.e.
# 8.9 GB/s per TPC. The doc's per-op oracle (SS2.1) says the SAME shape on the
# real dispatch is 543.6 us at ONE partition (82 GB/s on one TPC) and 140.0 us
# at twelve. Two readings, mutually exclusive:
#   (a) the rung does not partition -> every stage probe since h1032 measured
#       one partition's worth of work and the "TPC scaling" columns are noise;
#   (b) the rung partitions fine, and stage 4 is ~9x slower per TPC than the
#       shipped body -> the ladder measured a different kernel.
# This sweep separates them: hold the shape fixed, move `parts`.
#   parts=1  -> all 10 items on one partition, serial per item: ~10x one item
#               if the rung partitions, ~1x if it does not.
#
# SUPERSEDED by h1265 (2026-12-04): the numeric GAUDI_STAGE arms pass an empty body, which the rung refuses. The rung
# refuses it; kept as a stub so a plan record's driver path still resolves.

echo "h1054c_probe.sh: SUPERSEDED by h1265 -- the numeric GAUDI_STAGE arms pass an empty body, which the rung refuses; this driver cannot run. Exiting 3." >&2
exit 3
