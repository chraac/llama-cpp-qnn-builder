#!/bin/bash
# h339: the blk128 bi=1 operand -- weight segment vs MAC/unpack arithmetic.
# Run inside the device container (cd /mnt/build_gaudi); build rev 644dc55d8.
#
# The source tree carries TWO STAGED, UNCOMMITTED diagnostic edits (both are
# reverted before any commit):
#   1. kernels/tests/gemv_q4_0_lanes_tok_blk128probe_gaudi2.c -- the epilogue
#      dot product is replaced by acc_bi = f_bi (ia.v1 + ia.v2, converted to
#      f32), so each 128-row block's output is the block's INTEGER FOLD for
#      the LAST b = B-1 = nb-1 = 7 (K=256). Block 1's weight cursor is
#      wb + 2048*get_dim_size(x_d, 2): the driver stages the selector in x_d
#      dim2. The eight stores / shape are unchanged; the c0 MAC/unpack loop is
#      byte-identical to the control (47 cw / 100 ops / bound 42).
#   2. tests/gaudi-bringup.cpp -- h328_fold_val exposes the emulator's same
#      fold at that same b with the same selector; q4t_perrow prints it and the
#      two donor models (swap 0 and 2).
# Revert = `git restore --source=HEAD --worktree --staged -- <both paths>`.
#
# Budget: ONE container, at most TWO submits (Arm 1 swap=0, Arm 2 swap=2),
# ZERO model loads. smoke is the canary; stop at the first fault. A wedge or a
# device fault is fatal -- do not retry.
set -u
cd /mnt/build_gaudi

ARM=${1:-perrow}
case "$ARM" in
    perrow) ;;
    *)
        echo "usage: h339_probe.sh <perrow>"
        exit 2
        ;;
esac

REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
KERNEL=${GAUDI_PERROW_KERNEL:-gemv_q4_0_lanes_tok_blk128probe}
LOG=/mnt/run_logs/gaudi/device/h339_perrow.log
mkdir -p /mnt/run_logs/gaudi/device
exec > >(tee "$LOG") 2>&1

export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GAUDI_PERROW_KERNEL=$KERNEL

echo "=== h339 rev=$REV engagement: the fold ELF named $KERNEL ==="
ls -l "kernels/${KERNEL}_gaudi2.o"
md5sum "kernels/${KERNEL}_gaudi2.o"
grep -E "Spill VLM used|VRF registers used" "kernels/${KERNEL}_gaudi2.spill.txt"

echo "=== h339 smoke (canary) ==="
./gaudi-bringup smoke
rc=$?
echo "[h339] smoke rc=$rc"
if [ "$rc" -ne 0 ]; then
    echo "[h339] smoke failed - not spending the submits"
    exit "$rc"
fi

echo "=== h339 Arm 1: m=512 n_tok=4 k=256, block 1 reads donor segment 0 (swap=0) ==="
GAUDI_PERROW_ROWS=512 GAUDI_PERROW_NTOK=4 GAUDI_PERROW_SWAP=0 ./gaudi-bringup q4t_perrow
rc=$?
echo "[h339] arm1 swap=0 rc=$rc"
if [ "$rc" -ne 0 ]; then
    echo "[h339] arm1 failed - not spending Arm 2"
    exit "$rc"
fi

echo "=== h339 Arm 2: m=512 n_tok=4 k=256, block 1 reads donor segment 2 (swap=2) ==="
GAUDI_PERROW_ROWS=512 GAUDI_PERROW_NTOK=4 GAUDI_PERROW_SWAP=2 ./gaudi-bringup q4t_perrow
rc=$?
echo "[h339] arm2 swap=2 rc=$rc"
exit "$rc"
