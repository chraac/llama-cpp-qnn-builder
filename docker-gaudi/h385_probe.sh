#!/bin/bash
# h385 -- CAMPAIGN C RUN: is the 1024 B VLM spill what corrupts rows 128-255?
#
# A thin wrapper on the h328 per-row driver (the built probe body, 41 VRF /
# 1024 B spilled VLM). h328 already defaults to this arm; the three knobs are
# pinned here so the submit is unambiguous:
#
#   rows 512   -> one 512-row item, four 128-row blocks; block 1 = rows 128-255
#   rows 1024  -> two items, the "wrong past one 512-row block" symptom
#
# Verdict is read per 128-row block from [H328 blocks], never as a total.
# Stop rules: smoke non-zero -> no per-row submit is spent; a device fault ends
# the run and is NOT retried.
#
# Transport: run_device.sh does NOT ship docker-gaudi/ scripts -- stage a copy:
#   cp docker-gaudi/h385_probe.sh build_gaudi/
#   ./docker-gaudi/run_device.sh --host chraac@192.168.1.115 -- ./h385_probe.sh
set -u

export GAUDI_PERROW_KERNEL=gemv_q4_0_lanes_tok_blk128probe
export GAUDI_PERROW_ROWS=512,1024
export GAUDI_PERROW_NTOK=4

echo "=== h385 arm: kernel=$GAUDI_PERROW_KERNEL rows=$GAUDI_PERROW_ROWS n_tok=$GAUDI_PERROW_NTOK ==="
exec bash /mnt/build_gaudi/h328_probe.sh
