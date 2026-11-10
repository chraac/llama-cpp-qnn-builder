#!/bin/bash
# h150 — the launcher's reader->reader false dependency.
#
# Item 0 census (card-free, done at c08bd324d with a temporary per-class
# counter, now reverted): the wait-word cost is the tok4 -> tok4 class
# (ffn gate -> up sharing one quantized activation), 7200 / 84288 = 8.5 %.
# The plan's 64 split-K GEMV->GEMV edges emit ZERO wait words (same-queue).
#
# Item 1's A/B is same-binary: GGML_GAUDI_BATCH_RAWIN=0 restores the old rule.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
M1B=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf

arm() {
  name=$1
  shift
  echo "=== arm $name ==="
  "$@" 2>&1 | tee "$OUT/h150_${name}.${REV}.log"
  st=${PIPESTATUS[0]}
  echo "=== arm $name exit $st ==="
  return 0
}

bench() {  # $1 = prompt, then env pairs
  local pp=$1; shift
  env "$@" ./llama-bench -m "$M1B" -p "$pp" -n 0 -ngl 99 -nkvo 0 -r 3 -lm dio -v
}

case "${1:-}" in
  attest)
    arm attest ./gaudi-bringup smoke
    ;;
  census_on)
    arm census_on env GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_BATCH_TRACE=1 \
      ./llama-bench -m "$M1B" -p 32 -n 0 -ngl 99 -nkvo 0 -r 1 -lm dio -v
    ;;
  census_off)
    arm census_off env GGML_GAUDI_BATCH_RAWIN=0 GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_BATCH_TRACE=1 \
      ./llama-bench -m "$M1B" -p 32 -n 0 -ngl 99 -nkvo 0 -r 1 -lm dio -v
    ;;
  pp32_pair_onfirst)
    arm pp32_rawin_on_a  bench 32
    arm pp32_rawin_off_a bench 32 GGML_GAUDI_BATCH_RAWIN=0
    ;;
  pp32_pair_offfirst)
    arm pp32_rawin_off_b bench 32 GGML_GAUDI_BATCH_RAWIN=0
    arm pp32_rawin_on_b  bench 32
    ;;
  pp512_pair_onfirst)
    arm pp512_rawin_on_a  bench 512
    arm pp512_rawin_off_a bench 512 GGML_GAUDI_BATCH_RAWIN=0
    ;;
  pp512_pair_offfirst)
    arm pp512_rawin_off_b bench 512 GGML_GAUDI_BATCH_RAWIN=0
    arm pp512_rawin_on_b  bench 512
    ;;
  text_on)
    arm text_on env GGML_GAUDI_BATCH_RAWIN=1 ./llama-cli -m "$M1B" -c 512 \
      -p "The capital of France is" -n 16 -ngl 99 -nkvo -lm dio --temp 0 -st
    ;;
  text_off)
    arm text_off env GGML_GAUDI_BATCH_RAWIN=0 ./llama-cli -m "$M1B" -c 512 \
      -p "The capital of France is" -n 16 -ngl 99 -nkvo -lm dio --temp 0 -st
    ;;
  gate_mulmat)
    arm gate_mulmat sh -c 'cp ./test-backend-ops /tmp/tbo && chmod +x /tmp/tbo && \
      GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
      /tmp/tbo test -b GAUDI0 -o MUL_MAT'
    ;;
  gate_det)
    arm gate_det env P1_MODEL="$M1B" P1_RUNS=8 P1_TOK=64 ./p1_race.sh -c 512
    ;;
  *)
    echo "usage: $0 {attest|census_on|census_off|pp32_pair_onfirst|pp32_pair_offfirst|pp512_pair_onfirst|pp512_pair_offfirst|text_on|text_off|gate_mulmat|gate_det}"
    exit 1
    ;;
esac
