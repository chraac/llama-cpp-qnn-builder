#!/bin/bash
# h1033 -- the blk128 epilogue bisect (plan items 0-2).
#
# h1032 showed the blk128 body's cap is its epilogue: stages 0-3 (load, convert,
# MAC, shuffle+activation) all read 1.33-1.34 TB/s and adding the w_d scales +
# fold/convert/multiply/store drops stage 4 to 685 GB/s with no TPC scaling.
# This driver prices the parts:
#   * stage 5 = stage 3 + the four w_d f16 scale loads per block (the second
#     plane's access pattern, digested into the int chains; no fold/convert/mul)
#   * stage 6 = stage 5 + the v1+v2 fold and convert_short128_to_float128
#   * stage 7 = stage 6 + the scale multiply into four float128 accs (the
#     faithful body minus the store)
#   * stage 9 (7a) = stage 6 + the f16->f32 convert ALONE (the h1033 CORRECTION:
#     isolate the convert_half128_to_float128 from stage 7's mul+mac). 8 is
#     reserved for h1054's twin.
#   * stage 10 = stage 9 with the DEFAULT (de-interleave) swizzle on the w_d
#     f16->f32 convert instead of SW_LINEAR -- a rate probe only (the body needs
#     SW_LINEAR for row/lane order), not a candidate.
#   * stage 4 (optional arg) = the body complete; stage4 - stage7 prices the
#     store by difference. Re-running stage 4 in THIS container/rev is the
#     cleanest store A/B.
#
# Runs, in one container:
#   * gaudi-bringup smoke (idle-card gate)
#   * each selected stage at 12 and 24 TPCs, at base traffic (128 items) and 8x
#     (1024 items)
#   * t = floor + traffic/R fitted per (stage, parts) from the two sizes, for
#     BOTH weight-only (w_q) and all-reads (w_q + x_q + w_d [+ x_d on stage 7])
#
# SUPERSEDED by h1265 (2026-12-04): the numeric GAUDI_STAGE arms pass an empty body, which the rung refuses. The rung
# refuses it; kept as a stub so a plan record's driver path still resolves.

echo "h1033_probe.sh: SUPERSEDED by h1265 -- the numeric GAUDI_STAGE arms pass an empty body, which the rung refuses; this driver cannot run. Exiting 3." >&2
exit 3
