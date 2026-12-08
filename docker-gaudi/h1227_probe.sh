#!/bin/bash
# h1227 item 0 -- the stage ladder at 8/16/24 concurrent TPCs, one item per TPC.
#
# The drop to explain: per-TPC rate falls as concurrent TPCs rise (h1224). This grid runs
# stage3 (weights only), stage5 (+w_d loads off the chain), the shipped body and the const
# twin (no scale loads) at the same shape, so the per-TPC rate's slope with concurrency
# belongs to a stream. Predictions: A the scale chain, B the weight stream, C the epilogue
# pipeline, D the memory ceiling (see the plan).
#
# SUPERSEDED by h1265 (2026-12-04): the stage-probe staged ELFs (GAUDI_STAGE=3/5 with an empty body) were retired. The rung
# refuses it; kept as a stub so a plan record's driver path still resolves.

echo "h1227_probe.sh: SUPERSEDED by h1265 -- the stage-probe staged ELFs (GAUDI_STAGE=3/5 with an empty body) were retired; this driver cannot run. Exiting 3." >&2
exit 3
