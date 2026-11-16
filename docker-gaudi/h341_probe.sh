#!/bin/bash
# h341: the SQZ packed copy -- reset ONCE per invocation + the constant
# partition base {start[0]*48, i1, i2}. Run inside the device container
# (cd /mnt/build_gaudi); build rev is whatever build_rev.txt carries.
#
#   sqzprb  arm 1: ONE packed launch at C=10240/S=1 (12 partitions, rows_per
#           54) with the destination pre-filled with a sentinel; prints the
#           FIRST 96 destination words:
#             PASS: item 0 at 0..47, item 1 at 48..95 (contiguous, no SENTINEL)
#             FAIL: 48..95 still SENTINEL -> the constant base did not take
#   ab      arm 2: element-wise packed-vs-current compare at C=10240/S=1;
#           bad_packed=0 is the exactness witness, bad_cur=0 the control.
#   both    (default) smoke once, then arm 1, then arm 2, ONE container.
#
# Budget: two arms, ONE container, ZERO model loads. smoke is the canary --
# abort on rc != 0. A wedge or a device fault is fatal; do not retry.
set -u
cd /mnt/build_gaudi

ARM=${1:-both}
case "$ARM" in
    sqzprb|ab|both) ;;
    *)
        echo "usage: h341_probe.sh <sqzprb|ab|both>"
        exit 2
        ;;
esac

REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
PK=ggml_copy_packed_f32_sqz0probe
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
mkdir -p /mnt/run_logs/gaudi/device
exec > >(tee "/mnt/run_logs/gaudi/device/h341_${ARM}.log") 2>&1

echo "=== h341 rev=$REV arm=$ARM: the reset-once + constant partition base body ==="
echo "--- spent artifact (informational; engagement is proven by [COPY DESC]) ---"
ls -l kernels/copy_packed_f32_sqz0probe_gaudi2.o
md5sum kernels/copy_packed_f32_sqz0probe_gaudi2.o
cat kernels/copy_packed_f32_sqz0probe_gaudi2.spill.txt

echo "=== h341 smoke (canary) ==="
./gaudi-bringup smoke
rc=$?
echo "[h341] smoke rc=$rc"
if [ "$rc" -ne 0 ]; then
    echo "[h341] smoke failed - not spending the arms"
    exit "$rc"
fi

run_sqzprb() {
    echo "=== h341 arm 1: sentinel-staged packed launch, first 96 destination words ==="
    env GGML_GAUDI_CPY_PACKED=1 \
        GGML_GAUDI_CPY_PACKED_KERNEL="$PK" \
        GAUDI_CPY_C=10240 GAUDI_CPY_S=1 GAUDI_CPY_SQZPRB=1 \
        ./gaudi-bringup copy_ab
    echo "[h341] sqzprb rc=$?"
}

run_ab() {
    echo "=== h341 arm 2: element-wise packed vs current, C=10240 S=1 ==="
    env GGML_GAUDI_CPY_PACKED=1 \
        GGML_GAUDI_CPY_PACKED_KERNEL="$PK" \
        GAUDI_CPY_C=10240 GAUDI_CPY_S=1 GAUDI_CPY_ITERS=50 \
        ./gaudi-bringup copy_ab
    echo "[h341] ab rc=$?"
}

case "$ARM" in
sqzprb) run_sqzprb ;;
ab)     run_ab ;;
both)   run_sqzprb; run_ab ;;
esac
