#!/bin/bash
# h429 -- decode GEMV item economics, model-free arm.
# Usage: ./h429_probe.sh [ops|perf|perf_b0|all]
# No model load. Reads the production shapes from h429_decode_shapes.cases.
set -u
cd /mnt/build_gaudi || exit 1
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT"
CASES=/mnt/build_gaudi/h429_decode_shapes.cases
echo "identity: rev=$REV host=$(hostname) cases=$CASES"
case "${1:-all}" in
  ops)   ./test-backend-ops test -b GAUDI0 -o MUL_MAT 2>&1 | tail -12 ;;
  perf)  ./test-backend-ops perf -b GAUDI0 -o MUL_MAT --test-file "$CASES" 2>&1 ;;
  perf_b0) GGML_GAUDI_BATCH=0 ./test-backend-ops perf -b GAUDI0 -o MUL_MAT --test-file "$CASES" 2>&1 ;;
  all)   "$0" ops; "$0" perf; "$0" perf_b0 ;;
esac
