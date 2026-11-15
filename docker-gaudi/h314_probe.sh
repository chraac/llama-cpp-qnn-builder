#!/bin/bash
# h314: the packed-conv-copy SQZ ladder — the same body at 1, 2 and 3 work items.
#
# GAUDI_CPY_C=16/32/48 with S=1 gives index_space[0] = 1/2/3 (the rung builds
# {c/16, 1, 1}); GGML_GAUDI_TPC_PARTS=1 keeps one partition. One process per
# arm. A hang wedges the device, so stop at the first "not completed" / busy.
#
# PASS at this rung is bit-exactness for BOTH arms; the rung's own PASS also
# requires packed wall < current wall, which ITERS=1 cannot resolve (noise).
# The datum is the [COPY AB] mismatches row.
set -u
cd /mnt/build_gaudi

echo "=== h314: smoke ==="
./gaudi-bringup smoke
rc=$?
echo "[h314] smoke rc=$rc"
if [ "$rc" -ne 0 ]; then
    echo "[h314] smoke failed — not spending the ladder"
    exit "$rc"
fi

for c in 16 32 48; do
    echo "=== h314: copy_ab C=$c (items=$((c / 16))) ==="
    out=$(env GAUDI_CPY_C="$c" GAUDI_CPY_S=1 GAUDI_CPY_ITERS=1 \
        GGML_GAUDI_TPC_PARTS=1 GGML_GAUDI_CPY_PACKED=1 \
        ./gaudi-bringup copy_ab 2>&1)
    rc=$?
    printf '%s\n' "$out"
    echo "[h314] copy_ab C=$c rc=$rc"
    if printf '%s' "$out" | grep -q "Device or resource busy\|not completed"; then
        echo "[h314] arm C=$c wedged or faulted — stopping before the next arm"
        exit 1
    fi
done

echo "[h314] all three arms returned"
