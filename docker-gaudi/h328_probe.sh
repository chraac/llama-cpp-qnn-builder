#!/bin/bash
# h328: the blk128 prefill probe's PER-ROW card diff.
#
#   shape 1: m=512  (control, one 512-row item)
#   shape 2: m=1024 (two items, the m > 512 failure)
#
# Both at n_tok=4, k=256, launched directly through the hlthunk launcher with
# the production descriptor (gaudi-ops.cpp q4t_blk128probe), one TPC part.
# The probe ELF is selected BY NAME (GAUDI_PERROW_KERNEL), so the engagement
# proof is the loader trace line (GGML_GAUDI_Q8_TRACE) plus the file/md5/spill
# printed below. smoke is the canary: stop if it is not rc=0. Two launches in
# one process; a wedge is fatal and is not retried.
#
# Override the shapes with GAUDI_PERROW_ROWS (e.g. "512" or "1024" alone).
set -u
cd /mnt/build_gaudi

KERNEL=${GAUDI_PERROW_KERNEL:-gemv_q4_0_lanes_tok_blk128probe}
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
LOG=/mnt/run_logs/gaudi/h328_perrow.$REV.log
mkdir -p /mnt/run_logs/gaudi
exec > >(tee "$LOG") 2>&1

export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GGML_GAUDI_Q8_TRACE=1
export GAUDI_PERROW_KERNEL=$KERNEL
export GAUDI_PERROW_ROWS=${GAUDI_PERROW_ROWS:-512,1024}

echo "=== h328 engagement: the ELF named $KERNEL ==="
ls -l "kernels/${KERNEL}_gaudi2.o"
md5sum "kernels/${KERNEL}_gaudi2.o"
grep -E "Spill VLM used|VRF registers used" "kernels/${KERNEL}_gaudi2.spill.txt" | head -2
echo "[h328] rev=$REV rows=$GAUDI_PERROW_ROWS"

echo "=== h328 smoke (canary) ==="
./gaudi-bringup smoke
rc=$?
echo "[h328] smoke rc=$rc"
if [ "$rc" -ne 0 ]; then
    echo "[h328] smoke failed - not spending a submit"
    exit "$rc"
fi

echo "=== h328 per-row diff (m=$GAUDI_PERROW_ROWS, probe ELF by name) ==="
./gaudi-bringup q4t_perrow
rc=$?
echo "[h328] q4t_perrow rc=$rc"
exit "$rc"
