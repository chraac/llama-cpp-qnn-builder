#!/bin/bash
# h1220 -- the blk128 epilogue at the PRODUCTION operating point: one 512-row item
# per TPC. Model-free perf probe on synthetic planes (outputs are NOT compared).
#
# Why this driver exists: the stage probe's kernel names lack the ggml_gemv prefix,
# so the launcher's S13 min-items rule collapses every items<96 arm to
# max(1, items/8) TPCs while the [STAGE] header still prints the REQUESTED parts
# (decode-optimizations.md §2.2, correction of 2026-12-01). This driver exports
# GGML_GAUDI_MIN_ITEMS_PER_PART=1 for the "production point" arms so `parts` means
# what it says, and leaves the knob unset for the collapse control.
#
#   C  control, knob off  : k=17408 i=10 p=10 -> ONE TPC (must reproduce ~400/502 us)
#   S  knob on, p=1       : the same one TPC, explicit
#   P  knob on, p=10      : 10 TPCs x 1 item (the 5120 x 17408 op's real partitioning)
#   G  knob on, i=33 p=16 : k=5120, the gate/up half's ~3 items per chunk
#
# Stage meanings: 3 = no epilogue; 5 = + w_d loads consumed off the FMA chain;
# 6 = + fold/convert; 9 = + the f16->f32 scale convert; 7 = + mul+mac (loads
# present); 4 = the body (+ store); shuf = the shipped ELF.
#
# SUPERSEDED by h1265 (2026-12-04): the numeric GAUDI_STAGE arms pass an empty body, which the rung refuses. The rung
# refuses it; kept as a stub so a plan record's driver path still resolves.

echo "h1220_probe.sh: SUPERSEDED by h1265 -- the numeric GAUDI_STAGE arms pass an empty body, which the rung refuses; this driver cannot run. Exiting 3." >&2
exit 3
