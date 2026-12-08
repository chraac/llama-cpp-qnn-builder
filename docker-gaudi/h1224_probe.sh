#!/bin/bash
# h1224 item 1 -- stride vs items-per-chunk for the blk128 epilogue, zero build.
#
# SUPERSEDED by h1265 (2026-12-04): the stage-probe staged ELFs (stage3_blk128,
# GAUDI_STAGE=3 with an empty body) were retired; the rung now REFUSES an empty
# body. Kept for the round's log only.
#
# Settles h1220's verification question: the gate/up class (~3 items/chunk) reads
# a HIGHER epilogue share (54 %) than the one-item-per-TPC production class
# (47 %) -- is it the w_d scale stream's STRIDE (w_d rows are w_pad*2 apart:
# 10 KiB at 10 items, 24 KiB at 24 items) or the ITEMS PER CHUNK?
#
# APPARATUS LIMIT (found before the run, not the plan's assumption): the launcher
# caps `parts` at sram_parts_ = the enabled-TPC count = 24
# (gaudi-launch-hlthunk.cpp:1133), then skips empty partitions (1497-1500). So
# the plan's items=30/parts=30 would run parts=24 -> rows_per=2 -> 15 active
# chunks, IDENTICAL to items=30/parts=15: that pair is degenerate on 24 TPCs.
# The max clean ONE-item-per-chunk point is items=24, parts=24 (24 KiB stride,
# 2.4x the control's 10 KiB). items=30 at 1/chunk is physically unreachable.
#
# Arms (k=17408 unless noted, mask 0xF, GGML_GAUDI_MIN_ITEMS_PER_PART=1):
#   A  i=10 p=10  1/chunk  10 KiB stride  (control; must reproduce h1220 P:
#                                          stage3 ~85.8 us, shuf ~127.9)
#   B  i=24 p=24  1/chunk  24 KiB stride  (isolates STRIDE at 1/chunk)
#   C  i=24 p=8   3/chunk  24 KiB stride  (items-per-chunk, 3)
#   D  i=24 p=12  2/chunk  24 KiB stride  (items-per-chunk, 2)
# Each arm at stage 3 (stage3_blk128) and shuf (the shipped ELF); A and B also at
# k=8704 for a two-point floor+slope fit (h1220's method). The const twin
# (h1067's constant-scale object under the shuf name via GGML_GAUDI_KERNEL_PATH)
# runs at stage 4 for A and C only.
#
# Pre-registered reading (h1220 verification): A vs B (both 1/chunk) differ by
# >10 % -> the stride is the mechanism; within ~3 % -> items-per-chunk is, and the
# "lone item" framing needs the other explanation. C vs B estimates the
# items-per-chunk gain at fixed stride.

echo "h1224_probe.sh: SUPERSEDED by h1265 -- the stage-probe staged ELFs (GAUDI_STAGE=3/5 with an empty body) were retired; this driver cannot run. Exiting 3." >&2
exit 3
