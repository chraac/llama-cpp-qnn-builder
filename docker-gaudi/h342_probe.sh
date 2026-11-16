#!/bin/bash
# h342: the blk128 bi=1 defect -- WHICH half of the acc16 x2 pair diverges?
# Run inside the device container (cd /mnt/build_gaudi); build rev printed below.
#
# The source tree carries TWO STAGED, UNCOMMITTED diagnostic edits (both are
# reverted before any commit; the committed deliverable is
# docker-gaudi/h342_fold_half.patch):
#   1. kernels/tests/gemv_q4_0_lanes_tok_blk128probe_gaudi2.c -- the h339 fold
#      instrument (the weight-scale epilogue is deleted; each 128-row block's
#      output is its INTEGER FOLD at the last b = nb-1 = 7), extended with a
#      runtime selector half = get_dim_size(x_d, 2): 0 stores ia.v1 (the
#      lo/even-byte lane), 1 stores ia.v2 (the hi/odd-byte lane), 2 stores the
#      h339 control sum (NOT submitted). The eight stores / shape are
#      unchanged; the c0 MAC/unpack loop is byte-identical (47 cw / 100 ops /
#      bound 42).
#   2. tests/gaudi-bringup.cpp -- h328_fold_half exposes the emulator's two
#      MAC halves (v1 = lane r, v2 = lane 128+r) at the same b, q4t_perrow
#      prints the per-half models at the r=0 rows of blocks 0..3 in the DRY arm
#      and a per-block match count (v1 / v2 / sum) on each card arm, and stages
#      GAUDI_PERROW_HALF in the x_d descriptor's dim2.
# Revert = `git restore --source=HEAD --worktree --staged -- <both paths>`.
#
# Budget: ONE container, at most TWO submits (half=0 then half=1), ZERO model
# loads. smoke is the canary; stop at the first fault. A wedge is fatal.
set -u
cd /mnt/build_gaudi

ARM=${1:-perrow}
case "$ARM" in
    perrow) ;;
    *)
        echo "usage: h342_probe.sh <perrow>"
        exit 2
        ;;
esac

REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
KERNEL=${GAUDI_PERROW_KERNEL:-gemv_q4_0_lanes_tok_blk128probe}
LOG=/mnt/run_logs/gaudi/device/h342_perrow.log
mkdir -p /mnt/run_logs/gaudi/device
exec > >(tee "$LOG") 2>&1

export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GAUDI_PERROW_KERNEL=$KERNEL

echo "=== h342 rev=$REV engagement: the fold ELF named $KERNEL ==="
ls -l "kernels/${KERNEL}_gaudi2.o"
md5sum "kernels/${KERNEL}_gaudi2.o"
grep -E "Spill VLM used|VRF registers used" "kernels/${KERNEL}_gaudi2.spill.txt"

echo "=== h342 smoke (canary) ==="
./gaudi-bringup smoke
rc=$?
echo "[h342] smoke rc=$rc"
if [ "$rc" -ne 0 ]; then
    echo "[h342] smoke failed - not spending the submits"
    exit "$rc"
fi

echo "=== h342 Arm 0: m=512 n_tok=4 k=256, store ia.v1 (lo/even-byte lane, half=0) ==="
GAUDI_PERROW_ROWS=512 GAUDI_PERROW_NTOK=4 GAUDI_PERROW_HALF=0 ./gaudi-bringup q4t_perrow
rc=$?
echo "[h342] arm0 half=0 rc=$rc"
if [ "$rc" -ne 0 ]; then
    echo "[h342] arm0 failed - not spending Arm 1"
    exit "$rc"
fi

echo "=== h342 Arm 1: m=512 n_tok=4 k=256, store ia.v2 (hi/odd-byte lane, half=1) ==="
GAUDI_PERROW_ROWS=512 GAUDI_PERROW_NTOK=4 GAUDI_PERROW_HALF=1 ./gaudi-bringup q4t_perrow
rc=$?
echo "[h342] arm1 half=1 rc=$rc"
exit "$rc"
