#!/bin/bash
# h133 probe arms - the f16 wide-token prefill GEMM on the card.
# One arm per container invocation (run_device.sh syncs build_gaudi/).
# Cases: build_gaudi/h133_f16_mulmat.cases (the 1B f16 MUL_MAT shapes at
# n=32/512, in test-backend-ops' --test-file generic-op format).
set -u
CASES=h133_f16_mulmat.cases
MODEL=models/1B-F16.gguf
case "${1:-}" in
  smoke)
    exec ./gaudi-bringup smoke
    ;;
  correctness)
    exec ./test-backend-ops test -o MUL_MAT -b GAUDI0 --test-file "$CASES"
    ;;
  perf_g)
    exec ./test-backend-ops perf -o MUL_MAT -b GAUDI0 --test-file "$CASES"
    ;;
  perf_cpu)
    exec ./test-backend-ops perf -o MUL_MAT -b CPU --test-file "$CASES"
    ;;
  e2e_on)
    exec ./llama-bench -m "$MODEL" -p 512 -n 0 -ngl 99 -nkvo 1 -r 3 -lm dio
    ;;
  e2e_off)
    GGML_GAUDI_F16_GEMM=0 exec ./llama-bench -m "$MODEL" -p 512 -n 0 -ngl 99 -nkvo 1 -r 3 -lm dio
    ;;
  *)
    echo "usage: h133_probe.sh smoke|correctness|perf_g|perf_cpu|e2e_on|e2e_off"
    exit 1
    ;;
esac
