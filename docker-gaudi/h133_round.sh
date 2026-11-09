#!/bin/bash
# h133/h135 card round, cheapest arm first; each arm tees its own log under
# /mnt/run_logs/gaudi so a later arm cannot overwrite an earlier reading.
# Invoked once per container (run_device.sh syncs build_gaudi/ including this
# script and the two .cases files).
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
arm() {
  name=$1
  shift
  echo "=== arm $name ==="
  "$@" 2>&1 | tee "$OUT/h133_${name}.${REV}.log"
  st=${PIPESTATUS[0]}
  echo "=== arm $name exit $st ==="
  return 0
}
arm smoke        ./gaudi-bringup smoke
arm correctness  ./test-backend-ops test -o MUL_MAT -b GAUDI0 --test-file h133_f16_mulmat.cases
arm perf_g       ./test-backend-ops perf -o MUL_MAT -b GAUDI0 --test-file h133_f16_mulmat.cases
arm perf_cpu     ./test-backend-ops perf -o MUL_MAT -b CPU --test-file h133_f16_mulmat.cases
arm e2e_on       ./llama-bench -m models/1B-F16.gguf -p 512 -n 0 -ngl 99 -nkvo 1 -r 3 -lm dio
arm e2e_off      env GGML_GAUDI_F16_GEMM=0 ./llama-bench -m models/1B-F16.gguf -p 512 -n 0 -ngl 99 -nkvo 1 -r 3 -lm dio
arm ladder       ./test-backend-ops perf -o MUL_MAT -b GAUDI0 --test-file h135_mulmat_ladder.cases
echo "=== round done ==="
