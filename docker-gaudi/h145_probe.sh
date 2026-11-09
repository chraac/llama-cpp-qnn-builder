#!/bin/bash
# h145 — D4_VK re-price (the decode lane's item 0).
#
# Source pre-check (done card-free at 830d476b9): `vk_ok` requires `!q4`
# (gaudi-ops.cpp:3851), so the 27B Q4_0 has NO V+K pair; item 0 is 1B Q8_0
# only and the record says so. The off arm is an EMPTY assignment.
#
# One 1B load per invocation; the pair arms run two loads in one container,
# reversed so the h104 arm-order law is satisfied.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
M1B=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf

arm() {
  name=$1
  shift
  echo "=== arm $name ==="
  "$@" 2>&1 | tee "$OUT/h145_${name}.${REV}.log"
  st=${PIPESTATUS[0]}
  echo "=== arm $name exit $st ==="
  return 0
}

bench() {  # $1 = prompt, $2 = gen, then env pairs
  local pp=$1; local tg=$2; shift 2
  env GGML_GAUDI_BATCH=0 "$@" ./llama-bench -m "$M1B" -p "$pp" -n "$tg" -ngl 99 -nkvo 0 -r 3 -lm dio
}
cli() {  # $1 = D4_VK value ("" or 1)
  env GGML_GAUDI_BATCH=0 GGML_GAUDI_OP_TRACE=1 GGML_GAUDI_D4_VK="$1" \
      ./llama-cli -m "$M1B" -c 512 -p "The capital of France is" -n 16 \
      -ngl 99 -nkvo -lm dio --temp 0 -st
}

case "${1:-}" in
  attest)
    arm attest ./gaudi-bringup smoke
    ;;
  tg16_off)
    arm tg16_off bench 32 16 GGML_GAUDI_D4_VK=
    ;;
  tg16_on)
    arm tg16_on bench 32 16 GGML_GAUDI_D4_VK=1
    ;;
  pair_offfirst)
    arm tg16_off_oa bench 32 16 GGML_GAUDI_D4_VK=
    arm tg16_on_oa  bench 32 16 GGML_GAUDI_D4_VK=1
    ;;
  pair_onfirst)
    arm tg16_on_ob  bench 32 16 GGML_GAUDI_D4_VK=1
    arm tg16_off_ob bench 32 16 GGML_GAUDI_D4_VK=
    ;;
  pp32_pair)
    arm pp32_off bench 32 0 GGML_GAUDI_D4_VK=
    arm pp32_on  bench 32 0 GGML_GAUDI_D4_VK=1
    ;;
  # the shipped carrier: no GGML_GAUDI_BATCH, so batch_ stays ON (the default).
  # A default-on flip acts here, so the decision needs this regime too.
  batch_offfirst)
    arm btg16_off_oa env GGML_GAUDI_D4_VK= ./llama-bench -m "$M1B" -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio
    arm btg16_on_oa  env GGML_GAUDI_D4_VK=1 ./llama-bench -m "$M1B" -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio
    ;;
  batch_onfirst)
    arm btg16_on_ob  env GGML_GAUDI_D4_VK=1 ./llama-bench -m "$M1B" -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio
    arm btg16_off_ob env GGML_GAUDI_D4_VK= ./llama-bench -m "$M1B" -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio
    ;;
  engage_on)
    arm engage_on cli 1
    ;;
  engage_off)
    arm engage_off cli ""
    ;;
  text_on)
    arm text_on env GGML_GAUDI_BATCH=0 GGML_GAUDI_D4_VK=1 \
      ./llama-cli -m "$M1B" -c 512 -p "The capital of France is" -n 16 \
      -ngl 99 -nkvo -lm dio --temp 0 -st
    ;;
  text_off)
    arm text_off env GGML_GAUDI_BATCH=0 GGML_GAUDI_D4_VK= \
      ./llama-cli -m "$M1B" -c 512 -p "The capital of France is" -n 16 \
      -ngl 99 -nkvo -lm dio --temp 0 -st
    ;;
  *)
    echo "usage: $0 {attest|tg16_off|tg16_on|pair_offfirst|pair_onfirst|pp32_pair|engage_on|engage_off}"
    exit 1
    ;;
esac
