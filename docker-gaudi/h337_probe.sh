#!/bin/bash
# h337: the blk128 bi=1 arithmetic -- the FOLD instrument (card arm).
# Run inside the device container (cd /mnt/build_gaudi); build rev 644dc55d8.
#
# The source tree carries TWO STAGED, UNCOMMITTED diagnostic edits (both are
# reverted before any commit):
#   1. kernels/tests/gemv_q4_0_lanes_tok_blk128probe_gaudi2.c -- the epilogue
#      dot product is replaced by acc_bi = f_bi (ia.v1 + ia.v2, converted to
#      f32), so each 128-row block's output is the block's INTEGER FOLD for
#      the LAST b = B-1 = nb-1 = 7 (K=256). The eight stores / shape are
#      unchanged; the c0 MAC/unpack loop is byte-identical to the control.
#   2. tests/gaudi-bringup.cpp -- h328_emulate_fold exposes the emulator's
#      same fold at that same b, and q4t_perrow prints it for row 128 and the
#      r=0 rows of blocks 0..3.
# Revert = `git reset` then `git checkout HEAD -- <both paths>` (checkout
# alone restores the index; this repo currently has both paths staged).
#
# Budget: ONE submit form (the perrow arm at m=512 only), ZERO model loads.
# smoke is the canary; stop at the first fault. A wedge or a device fault is
# fatal -- do not retry.
set -u
cd /mnt/build_gaudi

ARM=${1:-perrow}
case "$ARM" in
    perrow) ;;
    *)
        echo "usage: h337_probe.sh <perrow>"
        exit 2
        ;;
esac

REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
KERNEL=${GAUDI_PERROW_KERNEL:-gemv_q4_0_lanes_tok_blk128probe}
LOG=/mnt/run_logs/gaudi/device/h337_perrow.log
mkdir -p /mnt/run_logs/gaudi/device
exec > >(tee "$LOG") 2>&1

export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GAUDI_PERROW_KERNEL=$KERNEL

echo "=== h337 rev=$REV engagement: the fold ELF named $KERNEL ==="
ls -l "kernels/${KERNEL}_gaudi2.o"
md5sum "kernels/${KERNEL}_gaudi2.o"
grep -E "Spill VLM used|VRF registers used" "kernels/${KERNEL}_gaudi2.spill.txt"

echo "=== h337 smoke (canary) ==="
./gaudi-bringup smoke
rc=$?
echo "[h337] smoke rc=$rc"
if [ "$rc" -ne 0 ]; then
    echo "[h337] smoke failed - not spending the submit"
    exit "$rc"
fi

echo "=== h337 perrow: m=512 n_tok=4 k=256, the fold instrument ==="
GAUDI_PERROW_ROWS=512 GAUDI_PERROW_NTOK=4 ./gaudi-bringup q4t_perrow
rc=$?
echo "[h337] perrow rc=$rc"
exit "$rc"
