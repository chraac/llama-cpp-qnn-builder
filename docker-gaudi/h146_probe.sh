#!/bin/bash
# h146 — S27 edge census + the unfusion arms.
#
# Item 0 first: the quantize -> split-K GEMV edges on the carrier that owns
# them. Source at 830d476b9: split_k needs !q4 && !mx && !q6k && !affine &&
# !iqx && nrb < 32 && n_tok > 1 (gaudi-ops.cpp:3607), so the 27B Q4_0 never
# launches the pair; the carrier is a Q8_0 prefill. The census is one 1B Q8_0
# load on the shipped batch carrier.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
M1B=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf

arm() {
  name=$1
  shift
  echo "=== arm $name ==="
  "$@" 2>&1 | tee "$OUT/h146_${name}.${REV}.log"
  st=${PIPESTATUS[0]}
  echo "=== arm $name exit $st ==="
  return 0
}

bench() {  # $1 = prompt; then env pairs
  local pp=$1; shift
  env "$@" ./llama-bench -m "$M1B" -p "$pp" -n 0 -ngl 99 -nkvo 0 -r 3 -lm dio -v
}

case "${1:-}" in
  attest)
    arm attest ./gaudi-bringup smoke
    ;;
  census)
    arm census env GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_BATCH_TRACE=1 \
      ./llama-bench -m "$M1B" -p 32 -n 0 -ngl 99 -nkvo 0 -r 1 -lm dio -v
    ;;
  census_batchoff)
    arm census_batchoff env GGML_GAUDI_BATCH=0 GGML_GAUDI_LAUNCH_TIMING=1 \
      ./llama-bench -m "$M1B" -p 32 -n 0 -ngl 99 -nkvo 0 -r 1 -lm dio -v
    ;;
  pp32_shipped)
    arm pp32_shipped bench 32
    ;;
  pp32_unfused)
    arm pp32_unfused bench 32 GGML_GAUDI_S27_UNFUSED=1
    ;;
  pp512_shipped)
    arm pp512_shipped bench 512
    ;;
  pp512_unfused)
    arm pp512_unfused bench 512 GGML_GAUDI_S27_UNFUSED=1
    ;;
  pp32_pair_sf)
    arm pp32_shipped_a bench 32
    arm pp32_unfused_a bench 32 GGML_GAUDI_S27_UNFUSED=1
    ;;
  pp32_pair_us)
    arm pp32_unfused_b bench 32 GGML_GAUDI_S27_UNFUSED=1
    arm pp32_shipped_b bench 32
    ;;
  text_shipped)
    arm text_shipped env ./llama-cli -m "$M1B" -c 512 -p "The capital of France is" \
      -n 16 -ngl 99 -nkvo -lm dio --temp 0 -st
    ;;
  text_unfused)
    arm text_unfused env GGML_GAUDI_S27_UNFUSED=1 ./llama-cli -m "$M1B" -c 512 \
      -p "The capital of France is" -n 16 -ngl 99 -nkvo -lm dio --temp 0 -st
    ;;
  *)
    echo "usage: $0 {attest|census|census_batchoff|pp32_shipped|pp32_unfused|pp512_shipped|pp512_unfused|pp32_pair_sf|pp32_pair_us|text_shipped|text_unfused}"
    exit 1
    ;;
esac
