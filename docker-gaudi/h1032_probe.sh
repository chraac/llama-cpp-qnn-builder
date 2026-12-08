#!/bin/bash
# h1032 -- the staged blk128 load-rate probes (plan items 0 and 1).
#
# Runs, in one container:
#   * gaudi-bringup smoke (idle-card gate)
#   * stage 0 (load-only) and stage 1 (+convert) at 12 and 24 TPCs, at a base
#     traffic (128 items = 160 MiB of weight) and 8x (1024 items = 1.25 GiB)
#   * t = floor + traffic/R fitted per (stage, parts) from the two sizes
#
# Stage 0 walks the shipped blk128 body's OWN weight address pattern; stage 1
# adds v_convert_u4_to_u8_all_b. The rung (GAUDI_STAGE* knobs) is card-only.
#
# SUPERSEDED by h1265 (2026-12-04): the numeric GAUDI_STAGE arms pass an empty body, which the rung refuses. The rung
# refuses it; kept as a stub so a plan record's driver path still resolves.

echo "h1032_probe.sh: SUPERSEDED by h1265 -- the numeric GAUDI_STAGE arms pass an empty body, which the rung refuses; this driver cannot run. Exiting 3." >&2
exit 3
