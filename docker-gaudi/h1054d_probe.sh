#!/bin/bash
# h1054d -- is the rung's `parts` knob inert? (the h1054c follow-up)
#
# h1054c: at k=17408 items=10, parts 1/2/4/10 all give 502.4-502.7 us for stage 4
# and 345.9-346.5 us for stage 0 -- `parts` changed nothing. But the real-dispatch
# oracle (doc SS2.1) moves the same shape 543.6 us @1 -> 140.0 us @12, and h1032
# reported 1.34 -> 2.35 TB/s for stages 0-3 when its driver varied parts 12 -> 24
# *together with* the DCORE mask. Two arms separate the knobs:
#   A. the h1032 shape (k=5120 items=128): parts=1 vs parts=12, mask held at 0x3.
#      If they differ, `parts` works and h1054c's flatness is a small-shape effect.
#      If identical, `parts` is inert and every stage arm since h1032 ran on the
#      partition count the launcher picks on its own.
#   B. k=17408 items=40: mask 0x3 vs 0xF. If identical, the TPC count cannot help
#      a 4-item-per-partition launch either; if 0xF wins, the mask is the knob.
#
# SUPERSEDED by h1265 (2026-12-04): the numeric GAUDI_STAGE arms pass an empty body, which the rung refuses. The rung
# refuses it; kept as a stub so a plan record's driver path still resolves.

echo "h1054d_probe.sh: SUPERSEDED by h1265 -- the numeric GAUDI_STAGE arms pass an empty body, which the rung refuses; this driver cannot run. Exiting 3." >&2
exit 3
