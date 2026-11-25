#!/bin/bash
# h917: h845's ten OFF rows (f16 prefill, BATCH off) on the current binary.
set -u
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt)"; OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
L="$OUT/h917_off.$REV.log"; : > "$L"
GGML_GAUDI_F16_GEMM=1 ./test-backend-ops perf -o MUL_MAT -b GAUDI0 \
  --test-file h133_f16_mulmat.cases > "$OUT/h917_perf.$REV.log" 2>&1
rc=$?
echo "  rev $REV  rc=$rc" | tee -a "$L"
grep -a "runs -" "$OUT/h917_perf.$REV.log" | tee -a "$L"
echo "[h917] done" | tee -a "$L"
