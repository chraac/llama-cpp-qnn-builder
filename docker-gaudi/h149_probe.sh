#!/bin/bash
# h149 — ship q8_0 V+K as the default, then wire the q4_0 pair.
#
# CORRECTION to the plan (orchestrator, 2026-11-10): the plan's item 0 said
# "default on when getenv()==nullptr, empty assignment still disables". In the
# container compose ALWAYS sets GGML_GAUDI_D4_VK (${GGML_GAUDI_D4_VK:-}), so
# getenv() is never null and that flip is a no-op. The shipped default-on
# precedent (d4_q5k_on) treats EMPTY as ON and "=0" as the off arm; this probe
# uses that convention. The off arm is "=0", never "=".
#
# One 1B load per benchmark invocation (pair arms run two). 27B arms are ONE
# load each: invoke the arm once per container and repeat flipped in another.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
M1B=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M27B=models/Qwen3.8-27B-q4.gguf

arm() {
  name=$1
  shift
  echo "=== arm $name ==="
  "$@" 2>&1 | tee "$OUT/h149_${name}.${REV}.log"
  st=${PIPESTATUS[0]}
  echo "=== arm $name exit $st ==="
  return 0
}

bench1b() {  # $1 = prompt, $2 = gen, then env pairs
  local pp=$1; local tg=$2; shift 2
  env "$@" ./llama-bench -m "$M1B" -p "$pp" -n "$tg" -ngl 99 -nkvo 0 -r 3 -lm dio
}

bench27() {  # $1 = D4_VK value
  env GGML_GAUDI_D4_VK="$1" GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1 \
      ./llama-bench -m "$M27B" -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio
}

case "${1:-}" in
  attest)
    arm attest ./gaudi-bringup smoke
    ;;
  gate_mulmat)
    arm gate_mulmat env GGML_GAUDI_D4_VK=1 sh -c 'cp ./test-backend-ops /tmp/tbo && chmod +x /tmp/tbo && \
      GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
      /tmp/tbo test -b GAUDI0 -o MUL_MAT'
    ;;
  gate_det)
    arm gate_det env GGML_GAUDI_D4_VK=1 P1_MODEL="$M1B" P1_RUNS=8 P1_TOK=64 ./p1_race.sh -c 512
    ;;
  gates_all)
    # one 1B container: the pre-flip standing set with the knob ON
    arm gate_mulmat env GGML_GAUDI_D4_VK=1 sh -c 'cp ./test-backend-ops /tmp/tbo && chmod +x /tmp/tbo && \
      GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
      /tmp/tbo test -b GAUDI0 -o MUL_MAT'
    arm gate_det env GGML_GAUDI_D4_VK=1 P1_MODEL="$M1B" P1_RUNS=8 P1_TOK=64 ./p1_race.sh -c 512
    arm btg16_off_oa bench1b 32 16 GGML_GAUDI_D4_VK=0
    arm btg16_on_oa  bench1b 32 16 GGML_GAUDI_D4_VK=1
    arm text_on env GGML_GAUDI_D4_VK=1 ./llama-cli -m "$M1B" -c 512 \
      -p "The capital of France is" -n 16 -ngl 99 -nkvo -lm dio --temp 0 -st
    arm text_off env GGML_GAUDI_D4_VK=0 ./llama-cli -m "$M1B" -c 512 \
      -p "The capital of France is" -n 16 -ngl 99 -nkvo -lm dio --temp 0 -st
    ;;
  text_on)
    arm text_on env GGML_GAUDI_D4_VK=1 ./llama-cli -m "$M1B" -c 512 \
      -p "The capital of France is" -n 16 -ngl 99 -nkvo -lm dio --temp 0 -st
    ;;
  text_off)
    arm text_off env GGML_GAUDI_D4_VK=0 ./llama-cli -m "$M1B" -c 512 \
      -p "The capital of France is" -n 16 -ngl 99 -nkvo -lm dio --temp 0 -st
    ;;
  engage_on)
    arm engage_on env GGML_GAUDI_D4_VK=1 GGML_GAUDI_OP_TRACE=1 ./llama-cli -m "$M1B" -c 512 \
      -p "The capital of France is" -n 16 -ngl 99 -nkvo -lm dio --temp 0 -st
    ;;
  engage_off)
    arm engage_off env GGML_GAUDI_D4_VK=0 GGML_GAUDI_OP_TRACE=1 ./llama-cli -m "$M1B" -c 512 \
      -p "The capital of France is" -n 16 -ngl 99 -nkvo -lm dio --temp 0 -st
    ;;
  # shipped carrier: no GGML_GAUDI_BATCH, so batch_ stays ON (the default).
  # post-flip: the default arm inherits the compose-empty D4_VK (ON after the flip)
  pair_default_onfirst)
    arm btg16_default_oa bench1b 32 16
    arm btg16_off_oa     bench1b 32 16 GGML_GAUDI_D4_VK=0
    arm engage_default env GGML_GAUDI_OP_TRACE=1 ./llama-cli -m "$M1B" -c 512 \
      -p "The capital of France is" -n 16 -ngl 99 -nkvo -lm dio --temp 0 -st
    arm text_default ./llama-cli -m "$M1B" -c 512 \
      -p "The capital of France is" -n 16 -ngl 99 -nkvo -lm dio --temp 0 -st
    ;;
  pair_offfirst)
    arm btg16_off_oa bench1b 32 16 GGML_GAUDI_D4_VK=0
    arm btg16_on_oa  bench1b 32 16 GGML_GAUDI_D4_VK=1
    ;;
  pair_onfirst)
    arm btg16_on_ob bench1b 32 16 GGML_GAUDI_D4_VK=1
    arm btg16_off_ob bench1b 32 16 GGML_GAUDI_D4_VK=0
    ;;
  pp32_pair)
    arm pp32_off bench1b 32 0 GGML_GAUDI_D4_VK=0
    arm pp32_on  bench1b 32 0 GGML_GAUDI_D4_VK=1
    ;;
  # item 1 — one 27B load per arm
  q4vk_engage)
    arm q4vk_engage env GGML_GAUDI_D4_VK=1 GGML_GAUDI_OP_TRACE=1 \
      GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1 \
      ./llama-cli -m "$M27B" -c 512 -p "The capital of France is" -n 16 \
      -ngl 99 -nkvo -lm dio --temp 0 -st
    ;;
  q4vk_d4chk)
    arm q4vk_d4chk env GGML_GAUDI_D4_VK=1 GGML_GAUDI_D4_Q4_CHECK=1 \
      GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1 \
      ./llama-cli -m "$M27B" -c 512 -p "The capital of France is" -n 16 \
      -ngl 99 -nkvo -lm dio --temp 0 -st
    ;;
  q4vk_off)
    arm q4vk_off bench27 0
    ;;
  q4vk_on)
    arm q4vk_on bench27 1
    ;;
  # same-container 27B pairs (2 loads); the h104 arm-order law needs both orders
  q4vk_pair_of)
    arm q4vk_off_a bench27 0
    arm q4vk_on_a  bench27 1
    ;;
  q4vk_pair_us)
    arm q4vk_on_b  bench27 1
    arm q4vk_off_b bench27 0
    ;;
  text27_on)
    arm text27_on env GGML_GAUDI_D4_VK=1 GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1 \
      ./llama-cli -m "$M27B" -c 512 -p "The capital of France is" -n 16 \
      -ngl 99 -nkvo -lm dio --temp 0 -st
    ;;
  text27_off)
    arm text27_off env GGML_GAUDI_D4_VK=0 GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1 \
      ./llama-cli -m "$M27B" -c 512 -p "The capital of France is" -n 16 \
      -ngl 99 -nkvo -lm dio --temp 0 -st
    ;;
  *)
    echo "usage: $0 {attest|gate_mulmat|gate_det|text_on|text_off|engage_on|engage_off|pair_offfirst|pair_onfirst|pp32_pair|q4vk_engage|q4vk_d4chk|q4vk_off|q4vk_on|text27_on|text27_off}"
    exit 1
    ;;
esac
