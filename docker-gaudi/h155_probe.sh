#!/bin/bash
# h155 — K55 activation-broadcast diet: the card A/B.
#
# Items 0/1 are card-free and committed at dev 981b7d372: a v_i32_ld_g off a
# 4-byte-element descriptor returns the whole word, and four constant-direction
# i8 shuffles mint the four byte-broadcasts exactly. The item-1 body
# (gemv_q8_0_lanes_bc) is 27 bundles/group against the shipped 37, with 2
# activation loads against 8.
#
# Pre-registered bands (do not re-tune after the fact):
#   fixture (single TPC, K=14336 N=4096):  <= 620 us ship | > 660 us -> null
#   op n=1 ladder cell (q8_0 m=4096 k=14336): >= 5 % vs the same-container control
#   e2e 1B Q8_0: tg16 >= +0.5 %, pp32 must not regress; greedy text identical
#
# The 4-byte load is a descriptor-runtime effect and the emitted instruction
# does not encode it, so `fixture_bc`'s spot-check is the first real oracle:
# if it FAILs, the chain is sim-only and the item closes there.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
M1B=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
BC=ggml_gemv_q8_0_lanes_bc

arm() {
  name=$1
  shift
  echo "=== arm $name ==="
  "$@" 2>&1 | tee "$OUT/h155_${name}.${REV}.log"
  st=${PIPESTATUS[0]}
  echo "=== arm $name exit $st ==="
  return 0
}

# one llama-bench run gives both pp and tg for the given -p/-n
bench() {  # $1 = -p, then env pairs
  local pp=$1; shift
  env "$@" ./llama-bench -m "$M1B" -p "$pp" -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio -v
}

CELL="type_a=q8_0,type_b=f32,m=4096,n=1,k=14336"

case "${1:-}" in
  attest)
    arm attest ./gaudi-bringup smoke
    ;;
  # ---- item 2.1: the rung fixture (single TPC), bracketed ----
  fixture_ctl)
    arm fixture_ctl env GAUDI_SPMU_STIM=q8 GAUDI_SPMU_RUNS=100 ./gaudi-bringup spmu_probe
    ;;
  fixture_bc)
    arm fixture_bc env GAUDI_SPMU_STIM=q8 GAUDI_SPMU_RUNS=100 GAUDI_SPMU_Q8_KERNEL=$BC \
      ./gaudi-bringup spmu_probe
    ;;
  fixture_ctl_b)
    arm fixture_ctl_b env GAUDI_SPMU_STIM=q8 GAUDI_SPMU_RUNS=100 ./gaudi-bringup spmu_probe
    ;;
  # ---- item 2.2: the op-level ladder cell, bracketed ----
  ladder_ctl)
    arm ladder_ctl ./test-backend-ops perf -o MUL_MAT -p "$CELL"
    ;;
  ladder_bc)
    arm ladder_bc env GGML_GAUDI_Q8_KERNEL=$BC ./test-backend-ops perf -o MUL_MAT -p "$CELL"
    ;;
  ladder_ctl_b)
    arm ladder_ctl_b ./test-backend-ops perf -o MUL_MAT -p "$CELL"
    ;;
  # ---- item 2.3: e2e, reversed pairs (one run = pp + tg) ----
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
  # ---- engagement proof: the seam must actually select the diet body ----
  trace_bc)
    arm trace_bc env GGML_GAUDI_Q8_KERNEL=$BC GGML_GAUDI_Q8_TRACE=1 ./llama-cli \
      -m "$M1B" -c 512 -p "The capital of France is" -n 1 -ngl 99 -nkvo -lm dio \
      --temp 0 -st
    ;;
  trace_ctl)
    arm trace_ctl env GGML_GAUDI_Q8_TRACE=1 ./llama-cli \
      -m "$M1B" -c 512 -p "The capital of France is" -n 1 -ngl 99 -nkvo -lm dio \
      --temp 0 -st
    ;;
  # ---- numerics: greedy text, both bodies, same binary ----
  text_ctl)
    arm text_ctl ./llama-cli -m "$M1B" -c 512 -p "The capital of France is" \
      -n 64 -ngl 99 -nkvo -lm dio --temp 0 -st
    ;;
  text_bc)
    arm text_bc env GGML_GAUDI_Q8_KERNEL=$BC ./llama-cli -m "$M1B" -c 512 \
      -p "The capital of France is" -n 64 -ngl 99 -nkvo -lm dio --temp 0 -st
    ;;
  # ---- the correctness suite, control and diet ----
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
    echo "usage: $0 {attest|fixture_ctl|fixture_bc|fixture_ctl_b|ladder_ctl|ladder_bc|ladder_ctl_b|pair_ctlfirst|pair_bcfirst|pp512_ctlfirst|pp512_bcfirst|trace_ctl|trace_bc|text_ctl|text_bc|gate_mulmat_ctl|gate_mulmat_bc}"
    exit 1
    ;;
esac
