#!/bin/bash
# h338: the SQZ reset-once form -- the ST_TNSR_SQZ address predicate on the card.
# Run inside the device container (cd /mnt/build_gaudi); build rev 644dc55d8.
#
#   sqzprb  arm 1: ONE packed launch at C=10240/S=1 with the destination
#           pre-filled with a sentinel, printing the FIRST 96 destination words:
#             exact (coords-only, counter irrelevant): item0 at 0..47, item1
#               at 48..95;
#             coords + counter: item0 at 0..47, HOLE at 48..95, item1 at 96..143;
#             intra-vector cursor: item1's first <=16 values at 48..63,
#               64..95 untouched.
#   ab      arm 2: the element-wise packed-vs-current compare at C=10240/S=1;
#           bad_packed is the exactness witness (0/30720 is the PASS).
#
# Budget: TWO arms, ONE container, ZERO model loads. smoke is the canary --
# abort on rc != 0. A wedge or a device fault is fatal; do not retry.
set -u
cd /mnt/build_gaudi

ARM=${1:-}
case "$ARM" in
    sqzprb|ab) ;;
    *)
        echo "usage: h338_probe.sh <sqzprb|ab>"
        exit 2
        ;;
esac

REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
PK=ggml_copy_packed_f32_sqz0probe
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
mkdir -p /mnt/run_logs/gaudi/device
exec > >(tee "/mnt/run_logs/gaudi/device/h338_${ARM}.log") 2>&1

echo "=== h338 rev=$REV arm=$ARM engagement: the probe ELF $PK ==="
ls -l "kernels/${PK}_gaudi2.o"
md5sum "kernels/${PK}_gaudi2.o"
grep -E "Spill VLM used|VRF registers used" "kernels/${PK}_gaudi2.spill.txt"

echo "=== h338 smoke (canary) ==="
./gaudi-bringup smoke
rc=$?
echo "[h338] smoke rc=$rc"
if [ "$rc" -ne 0 ]; then
    echo "[h338] smoke failed - not spending the arm"
    exit "$rc"
fi

case "$ARM" in
sqzprb)
    echo "=== h338 arm 1: sentinel-staged packed launch, first 96 destination words ==="
    env GGML_GAUDI_CPY_PACKED=1 \
        GGML_GAUDI_CPY_PACKED_KERNEL="$PK" \
        GAUDI_CPY_C=10240 GAUDI_CPY_S=1 GAUDI_CPY_SQZPRB=1 \
        ./gaudi-bringup copy_ab
    echo "[h338] sqzprb rc=$?"
    ;;
ab)
    echo "=== h338 arm 2: element-wise packed vs current, C=10240 S=1 ==="
    env GGML_GAUDI_CPY_PACKED=1 \
        GGML_GAUDI_CPY_PACKED_KERNEL="$PK" \
        GAUDI_CPY_C=10240 GAUDI_CPY_S=1 GAUDI_CPY_ITERS=50 \
        ./gaudi-bringup copy_ab
    echo "[h338] ab rc=$?"
    ;;
esac
