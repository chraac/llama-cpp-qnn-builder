#!/bin/bash
# h1230 -- split the blk128 decode epilogue stall: is it the four w_d tensor
# loads or the x_d scalar load, and can an exact prefetch hide it?
#
# MODEL-FREE stage_probe rung. Zero build: the staged scratch objects are
# substituted under the shipped kernel's name through GGML_GAUDI_KERNEL_PATH
# (the h1220/h1225/h1228 recipe); the rung prints kernel=gemv_q4_0_blk128shuf
# for every substituted arm.
#
# Run order (gates first): E dump-exactness, F geometry, B production point,
# A reproduction grid, C low-concurrency, D dcore placement.
#
# All arms: GAUDI_STAGE_RUNS=20 GAUDI_STAGE_WARMUP=5 GGML_GAUDI_MIN_ITEMS_PER_PART=1.
# (E/F pass their own runs/warmup; F also sets GGML_GAUDI_Q8_TRACE=1.)
#
# Usage: ./h1230_probe.sh [all|efb|acd]   (default all)
#
# SUPERSEDED by h1265 (2026-12-04): the stage-probe staged ELFs (GAUDI_STAGE=3/5 with an empty body) were retired. The rung
# refuses it; kept as a stub so a plan record's driver path still resolves.

echo "h1230_probe.sh: SUPERSEDED by h1265 -- the stage-probe staged ELFs (GAUDI_STAGE=3/5 with an empty body) were retired; this driver cannot run. Exiting 3." >&2
exit 3
