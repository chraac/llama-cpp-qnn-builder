#!/bin/bash
# h156 — K55b: the packed-broadcast chain inside the q8_0 prefill tile.
#
# h155 established the chain (fixture 717.9 -> 584.1 us, op cell +7.86 %) and
# that decode does not monetize it. The tile is the host: at prefill the tiled
# shipped body beats the untiled diet body by 15.0 % (pp32) / 17.5 % (pp512).
#
# Pre-registered bands:
#   op ladder (q8_0, n=32 and n=512): >= 5 % vs the same-container control
#   e2e 1B Q8_0: pp32 >= +2.0 %, pp512 >= +3.0 %, tg16 must not regress
#   numerics: greedy text identical, MUL_MAT green with the diet selected
#
# SEAM TRAP: the named seam is consulted only on the split-1 path
# (`use_splitk ? ... : (q8k_on ? q8k : (q8_tok ? tok4 : lanes))`), and split-K
# engages when nrb < 32 at n > 1. The ladder cells below use m=8192 (nrb=32)
# on purpose. At the 1B's pp the attn matrices (nrb=8) take split-K whatever
# the seam says, so the e2e A/B moves the FFN half only.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
M1B=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
BC=ggml_gemv_q8_0_lanes_tok4_bc

arm() {
  name=$1
  shift
  echo "=== arm $name ==="
  "$@" 2>&1 | tee "$OUT/h156_${name}.${REV}.log"
  st=${PIPESTATUS[0]}
  echo "=== arm $name exit $st ==="
  return 0
}

bench() {  # $1 = -p, then env pairs
  local pp=$1; shift
  env "$@" ./llama-bench -m "$M1B" -p "$pp" -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio -v
}

L32="type_a=q8_0,type_b=f32,m=8192,n=32,k=8192"
L512="type_a=q8_0,type_b=f32,m=8192,n=512,k=8192"

case "${1:-}" in
  attest)
    arm attest ./gaudi-bringup smoke
    ;;
  # ---- engagement proof: INFO is verbosity 4 on llama-cli ----
  trace_ctl)
    arm trace_ctl env GGML_GAUDI_Q8_TRACE=1 ./llama-cli -m "$M1B" -c 512 \
      -p "The capital of France is" -n 1 -ngl 99 -nkvo -lm dio --temp 0 -st -lv 4
    ;;
  trace_bc)
    arm trace_bc env GGML_GAUDI_Q8_KERNEL=$BC GGML_GAUDI_Q8_TRACE=1 ./llama-cli \
      -m "$M1B" -c 512 -p "The capital of France is" -n 1 -ngl 99 -nkvo -lm dio \
      --temp 0 -st -lv 4
    ;;
  # ---- the prefill ladder, bracketed ----
  ladder32_ctl)
    arm ladder32_ctl ./test-backend-ops perf -o MUL_MAT -p "$L32"
    ;;
  ladder32_bc)
    arm ladder32_bc env GGML_GAUDI_Q8_KERNEL=$BC ./test-backend-ops perf -o MUL_MAT -p "$L32"
    ;;
  ladder32_ctl_b)
    arm ladder32_ctl_b ./test-backend-ops perf -o MUL_MAT -p "$L32"
    ;;
  ladder512_ctl)
    arm ladder512_ctl ./test-backend-ops perf -o MUL_MAT -p "$L512"
    ;;
  ladder512_bc)
    arm ladder512_bc env GGML_GAUDI_Q8_KERNEL=$BC ./test-backend-ops perf -o MUL_MAT -p "$L512"
    ;;
  ladder512_ctl_b)
    arm ladder512_ctl_b ./test-backend-ops perf -o MUL_MAT -p "$L512"
    ;;
  # ---- e2e, reversed pairs (one run = pp + tg) ----
  pair_ctlfirst)
    arm pair_ctl_a bench 32
    arm pair_bc_a  bench 32 GGML_GAUDI_Q8_KERNEL=$BC
    ;;
  pair_bcfirst)
    arm pair_bc_b  bench 32 GGML_GAUDI_Q8_KERNEL=$BC
    arm pair_ctl_b bench 32
    ;;
  pp512_ctlfirst)
    arm pp512_ctl_a bench 512
    arm pp512_bc_a  bench 512 GGML_GAUDI_Q8_KERNEL=$BC
    ;;
  pp512_bcfirst)
    arm pp512_bc_b  bench 512 GGML_GAUDI_Q8_KERNEL=$BC
    arm pp512_ctl_b bench 512
    ;;
  # ---- numerics ----
  text_ctl)
    arm text_ctl ./llama-cli -m "$M1B" -c 512 -p "The capital of France is" \
      -n 64 -ngl 99 -nkvo -lm dio --temp 0 -st
    ;;
  text_bc)
    arm text_bc env GGML_GAUDI_Q8_KERNEL=$BC ./llama-cli -m "$M1B" -c 512 \
      -p "The capital of France is" -n 64 -ngl 99 -nkvo -lm dio --temp 0 -st
    ;;
  gate_mulmat_ctl)
    arm gate_mulmat_ctl sh -c 'cp ./test-backend-ops /tmp/tbo && chmod +x /tmp/tbo && \
      GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
      /tmp/tbo test -b GAUDI0 -o MUL_MAT'
    ;;
  gate_mulmat_bc)
    arm gate_mulmat_bc env GGML_GAUDI_Q8_KERNEL=$BC sh -c 'cp ./test-backend-ops /tmp/tbo && chmod +x /tmp/tbo && \
      GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
      /tmp/tbo test -b GAUDI0 -o MUL_MAT'
    ;;
  *)
    echo "usage: $0 {attest|trace_ctl|trace_bc|ladder32_ctl|ladder32_bc|ladder32_ctl_b|ladder512_ctl|ladder512_bc|ladder512_ctl_b|pair_ctlfirst|pair_bcfirst|pp512_ctlfirst|pp512_bcfirst|text_ctl|text_bc|gate_mulmat_ctl|gate_mulmat_bc}"
    exit 1
    ;;
esac
