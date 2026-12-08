#!/bin/bash
# h1067 DISCRIMINATOR — is the blk128 epilogue's cost the ARITHMETIC
# (mul_x2 + mac_x2) or the DEPENDENCY on the w_d / x_d scale loads?
#
# THIS IS A PRICING PROBE, NOT A FEATURE. The const body
# (gemv_q4_0_blk128const) is the shipped body with its epilogue scale operands
# (the per-row f16 w_d load and the x_d activation scale) replaced by REGISTER
# CONSTANTS 1.0; its output is numerically WRONG by construction. Never
# shipped, never a default. The outputs are NOT diffed: they must differ.
#
# Four arms, one container (one build):
#   shuf   10 items / 10 parts   one item per partition  (the real decode shape)
#   const  10 items / 10 parts   THE NUMBER -- ~400 us => LOAD DEPENDENCY;
#                                ~500 us => ARITHMETIC
#   shuf  128 items / 12 parts   saturated                (control)
#   const 128 items / 12 parts   saturated (at 10.7 chains latency is hidden,
#                                so the two must NOT separate if the story is latency)
# k = 17408 -> w_q = items*512*8704 = 44.56 MB (10 items) / 570.4 MB (128 items).
# The const arm reads LESS than the shuf arm (no w_d 5.57 MB + no x_d); the
# rung's `reads` line still counts both, so GB/s OVERSTATES the const
# denominator. Compare MICROSECONDS, not bytes.
#
# SUPERSEDED by h1265 (2026-12-04): the GAUDI_STAGE_BODY=const arm selects an invalid body the rung refuses. The rung
# refuses it; kept as a stub so a plan record's driver path still resolves.

echo "h1067_const_probe.sh: SUPERSEDED by h1265 -- the GAUDI_STAGE_BODY=const arm selects an invalid body the rung refuses; this driver cannot run. Exiting 3." >&2
exit 3
