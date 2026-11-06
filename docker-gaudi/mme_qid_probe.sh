#!/bin/bash
# MME launch from an arbitrary QMAN: does the *engine* run when a non-MME queue
# issues the descriptor + command CB?
#
#   ./mme_qid_probe.sh <arm> <qid>
#
# arm 0 = desc + exec command            (no fence inc, no readback on a miss)
# arm 1 = the same CB + fence-0 increment (forces the Cout readback)
# qid 16 = DCORE0_MME_0_0 (the engine's own queue), 20 = DCORE0_TPC0 (same dcore)
#
# The rung's own env knobs are exported here because --env only forwards what
# docker-compose-run.yml lists.
cd /mnt/build_gaudi || exit 1
arm="${1:-1}"
qid="${2:-20}"
mask_idle="${3:-}"
cmd_word="${4:-}"
# `run_device.sh -- ...` drops an empty argument, which shifts every later one;
# use "-" as the explicit "not set" marker and never export an empty variable.
[ "$mask_idle" = "-" ] && mask_idle=""
[ "$cmd_word"  = "-" ] && cmd_word=""
ENVARGS=("GAUDI_MME_ARM=$arm")
[ -n "$mask_idle" ] && ENVARGS+=("GAUDI_MME_MASK_IDLE=$mask_idle")
[ -n "$cmd_word" ]  && ENVARGS+=("GAUDI_MME_CMD=$cmd_word")
[ -n "${5:-}" ]     && ENVARGS+=("GAUDI_MME_POST_NULL=1")
echo "=== rev $(cat build_rev.txt 2>/dev/null) arm=$arm qid=$qid mask_idle=${mask_idle:-0} cmd=${cmd_word:-default} ==="
env "${ENVARGS[@]}" GAUDI_MME_WAIT2_MS="${MME_WAIT2_MS:-600}" \
    timeout 180 ./gaudi-bringup mme_hello_mul --qid "$qid"
echo "=== rc=$? ==="
