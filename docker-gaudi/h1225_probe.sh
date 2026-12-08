#!/bin/bash
# h1225 item 0 -- the same-stream twin of the shipped blk128 decode body.
#
# SUPERSEDED by h1265 (2026-12-04): the stage-probe staged ELFs (stage3_blk128,
# GAUDI_STAGE=3 with an empty body) were retired; the rung now REFUSES an empty
# body. Kept for the round's log only.
#
# QUESTION: the four per-block f16 scale loads (256 B each, w_d) cost the
# epilogue ~70-80 ns/block at 10 TPCs (h1220/h1224). If those SAME loads, at the
# SAME issue points, read instead from the weight plane (w_q) inside the block's
# own 8 KiB span -- what interleaving the scale plane would deliver physically --
# does the epilogue's cost collapse to the const twin's no-load floor?
#
# Zero tree build (h1220's KERNEL_PATH trick): the twin is one scratch .c
# compiled with tpc-clang and placed under the shuf body's name in its own
# kernel dir; the const object is likewise re-named. Arms (k=17408/8704,
# items=10, parts=10, mask=0xF, GGML_GAUDI_MIN_ITEMS_PER_PART=1, runs 20/5):
#   A  shuf control   shipped body, default ./kernels      (must reproduce
#                                                           h1220/h1224: ~127-130 us)
#   B  same-stream    twin: same 4 loads/convert/FMA, w_q addresses  (scratch dir)
#   C  const          h1067's constant-scale object under the shuf name
#                                                           (must read ~86 us @17408)
# plus stage3 (no epilogue) once at k=17408 for the baseline.
#
# Pre-registered reading:
#   B within ~10 % of C  -> the stream separation is the cost; interleaving can pay.
#   B within ~10 % of A  -> the loads' presence is the cost regardless of address;
#                           interleaving cannot pay; CLOSE.
#   B in between         -> report the ratio, no verdict without saying what it implies.
# Sanity: A out of +-10 % of its expected value or C out of +-10 % of 86 us means
# the apparatus is off -- say so, do not interpret.

echo "h1225_probe.sh: SUPERSEDED by h1265 -- the stage-probe staged ELFs (GAUDI_STAGE=3/5 with an empty body) were retired; this driver cannot run. Exiting 3." >&2
exit 3
