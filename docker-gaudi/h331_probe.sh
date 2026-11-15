#!/bin/bash
# h331: the blk128 defect -- the fixed per-row diff at two column counts (the
# state-dependence discriminator, plan Item 2).
#
# One smoke canary, then two arms in the same container (build at 644dc55d8):
#   arm A  GAUDI_PERROW_NTOK=4  the committed fixture (h328's control replay)
#   arm B  GAUDI_PERROW_NTOK=1  the same rows as one column; the launch grid is
#                               (n_pad/512)*n_tok = 1 item at m=512 and 2 items
#                               at m=1024, so row 128's rb=0 item (grid index 0)
#                               runs alone at m=512 and with one sibling item
#                               (rb=1) at m=1024.
# Each arm runs m=512 then m=1024 in ONE process (512 first, so a fault at 1024
# still leaves the control's rows). The ELF is selected BY NAME
# (GAUDI_PERROW_KERNEL), so the engagement proof is the loader trace line
# (GGML_GAUDI_Q8_TRACE) plus the file/md5/spill printed below. The dry gate runs
# first: pure CPU, faithful must be 0 bad at both shapes. smoke is the canary:
# stop if it is not rc=0. A wedge or a device fault is fatal -- do not retry.
#
# Override the shapes with GAUDI_PERROW_ROWS (e.g. "512" or "1024" alone).
set -u
cd /mnt/build_gaudi

KERNEL=${GAUDI_PERROW_KERNEL:-gemv_q4_0_lanes_tok_blk128probe}
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
LOG=/mnt/run_logs/gaudi/device/h331_perrow.$REV.log
mkdir -p /mnt/run_logs/gaudi/device
exec > >(tee "$LOG") 2>&1

export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GGML_GAUDI_Q8_TRACE=1
export GAUDI_PERROW_KERNEL=$KERNEL
export GAUDI_PERROW_ROWS=${GAUDI_PERROW_ROWS:-512,1024}

echo "=== h331 engagement: the ELF named $KERNEL ==="
ls -l "kernels/${KERNEL}_gaudi2.o"
md5sum "kernels/${KERNEL}_gaudi2.o"
grep -E "Spill VLM used|VRF registers used" "kernels/${KERNEL}_gaudi2.spill.txt" | head -2
echo "[h331] rev=$REV rows=$GAUDI_PERROW_ROWS"

echo "=== h331 pre-card dry gate (n_tok=4; faithful must be 0 bad at both shapes) ==="
GAUDI_PERROW_DRY=1 ./gaudi-bringup q4t_perrow
rc=$?
echo "[h331] dry rc=$rc"
if [ "$rc" -ne 0 ]; then
    echo "[h331] dry gate failed - not spending a submit"
    exit "$rc"
fi

echo "=== h331 smoke (canary) ==="
./gaudi-bringup smoke
rc=$?
echo "[h331] smoke rc=$rc"
if [ "$rc" -ne 0 ]; then
    echo "[h331] smoke failed - not spending a submit"
    exit "$rc"
fi

echo "=== h331 arm A: n_tok=4, rows=$GAUDI_PERROW_ROWS ==="
GAUDI_PERROW_NTOK=4 ./gaudi-bringup q4t_perrow
rc=$?
echo "[h331] arm A (n_tok=4) rc=$rc"
if [ "$rc" -ne 0 ]; then
    echo "[h331] arm A failed - fatal, not retrying"
    exit "$rc"
fi

echo "=== h331 arm B: n_tok=1, rows=$GAUDI_PERROW_ROWS ==="
GAUDI_PERROW_NTOK=1 ./gaudi-bringup q4t_perrow
rc=$?
echo "[h331] arm B (n_tok=1) rc=$rc"
exit "$rc"
