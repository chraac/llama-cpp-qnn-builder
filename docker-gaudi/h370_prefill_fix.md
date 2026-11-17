h370 (2026-11-17) — the blk128 PREFILL probe's spill-free form, and why it is not taken
=======================================================================================

Control (the built probe, dev 27c28b6d7, build 2026-11-17 00:54):
  .o 44 820 B  md5 f53a99ddf3b18536a716812aa4ad8e8d
  Spill VLM used: 1024 bytes; 41 VRF (40 general + %V_LANE_ID_8)
  loop .LBB0_5: 47 cycle-words, 100 ops, 0 empty; slot bound 42 (1.12x)
  slots: Load 24 (51 %) / SPU 25 (53 %) / VPU 42 (89 %) / Store 9 (19 %)

Fix (h370_prefill_fix.patch — one weight cursor + constant addends, the
shipped body's form):
  compile in the builder image: tpc-clang -march=gaudi2 -O2 -mllvm -spill-count
  Spill VLM used: 0 bytes; 35 VRF (34 general + %V_LANE_ID_8)
  loop: 57 cycle-words, 135 ops, 1 empty; slot bound 41 (1.39x)
  slots: Load 37 (65 %) / SPU 40 (70 %) / VPU 41 (72 %) / Store 17 (30 %)

Verdict: the spill is gone, but the loop costs +10 cycle-words (+21 %) against
the shipped csplit prefill tile's 49 cw. The candidate is therefore not
profitable even when correct; no card arm was spent (h370 Item 1 not licensed).
The spill -> rows-128-255 causality is plausible and unproven (the parked
accumulator for bi=1 is rows 128-255).
