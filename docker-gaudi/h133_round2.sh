#!/bin/bash
# h133/h135 card round 2: clean numbers (no launch trace), the NaN control, the
# claim's text gate, and a verbose e2e arm for engagement proof.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
arm() {
  name=$1
  shift
  echo "=== arm $name ==="
  "$@" 2>&1 | tee "$OUT/h133r2_${name}.${REV}.log"
  st=${PIPESTATUS[0]}
  echo "=== arm $name exit $st ==="
  return 0
}
arm correctness_cpu ./test-backend-ops test -o MUL_MAT -b CPU --test-file h133_f16_mulmat.cases
arm perf_g       ./test-backend-ops perf -o MUL_MAT -b GAUDI0 --test-file h133_f16_mulmat.cases
arm perf_cpu     ./test-backend-ops perf -o MUL_MAT -b CPU --test-file h133_f16_mulmat.cases
arm text_on      ./llama-cli -m models/1B-F16.gguf -c 512 -p "The capital of France is" -n 32 -ngl 99 -nkvo -st --temp 0
arm text_off     env GGML_GAUDI_F16_GEMM=0 ./llama-cli -m models/1B-F16.gguf -c 512 -p "The capital of France is" -n 32 -ngl 99 -nkvo -st --temp 0
arm e2e_on_v     ./llama-bench -m models/1B-F16.gguf -p 512 -n 0 -ngl 99 -nkvo 1 -r 1 -lm dio -v
arm e2e_off_v    env GGML_GAUDI_F16_GEMM=0 ./llama-bench -m models/1B-F16.gguf -p 512 -n 0 -ngl 99 -nkvo 1 -r 1 -lm dio -v
arm ladder       ./test-backend-ops perf -o MUL_MAT -b GAUDI0 --test-file h135_mulmat_ladder.cases
echo "=== round2 done ==="
