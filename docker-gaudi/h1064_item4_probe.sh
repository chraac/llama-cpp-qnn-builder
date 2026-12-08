#!/bin/bash
# h1064 item 4 -- wire the HALF-item Q4_0 GEMV body (gemv_q4_0_blk128half) into
# the production dispatch behind GGML_GAUDI_Q4_HALF, then price it.
#
# SUPERSEDED by h1265 (2026-12-04): gemv_q4_0_blk128half and the stage-probe
# GAUDI_STAGE_BODY=half arm were retired; the rung now REFUSES "half". Kept for
# the round's log only.
#
# The knob (empty/unset = OFF, any non-empty value = ON -- env_on) swaps the
# shipped 512-row-item blk128 decode body for the 256-row-item body and the item
# count w_pad/512 -> w_pad/256. Every other field -- the blk128 plane, the
# repack, the tensors, the {w_pad,1} f32 store -- is the shipped body's, and the
# per-row accumulation is unchanged, so the text is expected BITWISE equal.
#
# Arms (one subcommand each, so a container never holds more than 2 model loads):
#   battery            test-backend-ops -o MUL_MAT with the knob ON + the q4
#                      dispatch trace (attests the kernel name / item count at
#                      every MUL_MAT shape). Must be 532/532.
#   text off on        27B llama-cli, 64 greedy tokens per arm, + the dispatch
#                      trace (the kernel-name attestation for BOTH arms). Two
#                      loads = one container.
#   bench27 off on     27B llama-bench tg64 A/A/B/B by giving the arms in order
#                      (two containers: `bench27 off off` then `bench27 on on`).
#                      No trace: it prints per launch and would move the timing.
#   bench1b off on     1B Q4_0 tg16, the non-regression arm.
#
# Usage (inside the device container, from /mnt/build_gaudi):
#   ./h1064_item4_probe.sh battery
#   ./h1064_item4_probe.sh text off on
#   ./h1064_item4_probe.sh bench27 off off
#   ./h1064_item4_probe.sh bench27 on on
#   ./h1064_item4_probe.sh bench1b off on

echo "h1064_item4_probe.sh: SUPERSEDED by h1265 -- GGML_GAUDI_Q4_HALF and the half-item body were retired; this driver cannot run. Exiting 3." >&2
exit 3
