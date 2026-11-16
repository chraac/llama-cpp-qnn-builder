#!/bin/bash
# h348 Item 1: the blk128 bi=1 defect -- does the wrongness follow the CODE
# POSITION or the SEGMENT? The fold instrument computes segment 1's bytes
# (wb+2048) at the code position that used to be ia2/acc2 and stores them to
# rows 128-255; the bytes->row association is unchanged. ONE variable: the
# code position.
#
# Run inside the device container (cd /mnt/build_gaudi); build_rev.txt must be
# dev 2609805ce. The dev tree is DIRTY by construction: the committed
# deliverable is docker-gaudi/h342_fold_half.patch applied plus the role swap,
# stored as docker-gaudi/h348_swap.patch. Revert both paths with
#   git restore --source=HEAD --worktree --staged -- \
#       ggml/src/ggml-gaudi/kernels/tests/gemv_q4_0_lanes_tok_blk128probe_gaudi2.c \
#       ggml/src/ggml-gaudi/tests/gaudi-bringup.cpp
#
# TRANSPORT (h347 paid for this): run_device.sh syncs only
# docker-compose-run.yml + run_in_container.sh + p1_race.sh out of docker-gaudi/,
# so this driver is NOT shipped by it. Copy it into build_gaudi/ first:
#   cp docker-gaudi/h348_probe.sh build_gaudi/h348_probe.sh
# (build_gaudi/ is what the sync ships; the copy is gitignored). Skipping this
# makes the submit exit 127 before any run.
#
#   perrow (default)  smoke -> submit 1 (rows 512) -> submit 2 (rows 1024)
#   smoke | sub512 | sub1024
#
# HALF=1 is chosen on purpose: its block-1 residual is the constrained one
# (== 0 mod 10 on all 128 rows), so a heal to 128/128 is unambiguous.
#
# Pre-registered outcome (do not re-tune after the run):
#   block 2 breaks, block 1 heals, blocks 0/3 exact -> wrongness follows the
#       CODE POSITION (emitted code, ia2/acc2 position)
#   block 1 stays wrong, block 2 exact             -> wrongness stays with
#       SEGMENT 1 (data/state at segment index 1)
#   a control block (0 or 3) moves                 -> the instrument, not the
#       operand, is the variable: STOP, no result
#
# Budget: ONE container, TWO submits, ZERO model loads. smoke is the canary;
# stop at the first fault. A wedge is fatal.
#
# The fetched log lands at run_logs/gaudi/device/device/h348_* (doubled
# device/) -- move it up one level.
set -u
cd /mnt/build_gaudi

ARM=${1:-perrow}
case "$ARM" in
    perrow|smoke|sub512|sub1024) ;;
    *)
        echo "usage: h348_probe.sh <perrow|smoke|sub512|sub1024>"
        exit 2
        ;;
esac

REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
KERNEL=${GAUDI_PERROW_KERNEL:-gemv_q4_0_lanes_tok_blk128probe}
LOG=/mnt/run_logs/gaudi/device/h348_${ARM}.log
mkdir -p /mnt/run_logs/gaudi/device
exec > >(tee "$LOG") 2>&1

export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GAUDI_PERROW_KERNEL=$KERNEL

echo "=== h348 rev=$REV arm=$ARM: the fold + role swap, HALF=1 ==="
echo "--- spent artifact (the swapped body) ---"
ls -l "kernels/${KERNEL}_gaudi2.o" 2>&1
md5sum "kernels/${KERNEL}_gaudi2.o" 2>&1
grep -E "Spill VLM used|VRF registers used" "kernels/${KERNEL}_gaudi2.spill.txt" 2>&1

run_smoke() {
    echo "=== h348 smoke (canary) ==="
    ./gaudi-bringup smoke
    local rc=$?
    echo "[h348] smoke rc=$rc"
    if [ "$rc" -ne 0 ]; then
        echo "[h348] smoke failed - not spending the submits"
        exit "$rc"
    fi
}

run_sub512() {
    echo "=== h348 submit 1: rows=512 n_tok=4 k=256 half=1 (segment 1 -> rows 128-255) ==="
    GAUDI_PERROW_ROWS=512 GAUDI_PERROW_NTOK=4 GAUDI_PERROW_HALF=1 ./gaudi-bringup q4t_perrow
    local rc=$?
    echo "[h348] sub512 rc=$rc"
    if [ "$rc" -ne 0 ]; then
        echo "[h348] submit 1 failed - not spending submit 2"
        exit "$rc"
    fi
}

run_sub1024() {
    echo "=== h348 submit 2: rows=1024 n_tok=4 k=256 half=1 (the larger shape) ==="
    GAUDI_PERROW_ROWS=1024 GAUDI_PERROW_NTOK=4 GAUDI_PERROW_HALF=1 ./gaudi-bringup q4t_perrow
    echo "[h348] sub1024 rc=$?"
}

case "$ARM" in
    perrow)  run_smoke; run_sub512; run_sub1024 ;;
    smoke)   run_smoke ;;
    sub512)  run_smoke; run_sub512 ;;
    sub1024) run_smoke; run_sub1024 ;;
esac
