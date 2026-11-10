#!/bin/bash
# h153 — the h150 dependency change (GGML_GAUDI_BATCH_RAWIN) across four carriers.
#
# The ON arm is the SHIPPED DEFAULT: it passes NO GGML_GAUDI_BATCH_RAWIN
# assignment, so the compose-empty convention (${VAR:-}) leaves the new rule in
# place. The OFF arm is GGML_GAUDI_BATCH_RAWIN=0 (the arm is "=0", never "=").
# Every pair is repeated in BOTH orders (_onfirst / _offfirst): the h104
# arm-order law needs both (the q4_0 half closed on an arm-order sign flip).
#
# Carriers: 1B Q8_0, 1B Q4_K_M, 1B Q4_0, and the 27B Q4 (claims on).
# Rates per carrier: pp32 (-p 32 -n 0), pp512 (-p 512 -n 0), tg16 (-p 32 -n 16),
# each with `-r 3 -lm dio -v`, `-nkvo 0`, `-ngl 99`.
#
# Load budget: one 1B llama-bench invocation is one load; a pair is two. A 27B
# pair is TWO ~14.6 GiB loads, the per-run cap on a 14 GB host — if a 27B arm is
# killed for memory, re-run its two inner arms from separate containers (each
# inner `arm` name is a standalone log under $OUT).
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
M1Q8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1K=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
M1Q4=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
M27=models/Qwen3.8-27B-q4.gguf

arm() {
  name=$1
  shift
  echo "=== arm $name ==="
  "$@" 2>&1 | tee "$OUT/h153_${name}.${REV}.log"
  st=${PIPESTATUS[0]}
  echo "=== arm $name exit $st ==="
  return 0
}

bench1b() {  # $1 = model, $2 = prompt, $3 = gen, then env pairs
  local m=$1; local pp=$2; local tg=$3; shift 3
  env "$@" ./llama-bench -m "$m" -p "$pp" -n "$tg" -ngl 99 -nkvo 0 -r 3 -lm dio -v
}

bench27() {  # $1 = prompt, $2 = gen, then env pairs (claims always on)
  local pp=$1; local tg=$2; shift 2
  env GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1 "$@" \
    ./llama-bench -m "$M27" -p "$pp" -n "$tg" -ngl 99 -nkvo 0 -r 3 -lm dio -v
}

text1b() {  # $1 = model, then env pairs
  local m=$1; shift
  env "$@" ./llama-cli -m "$m" -c 512 -p "The capital of France is" -n 16 \
    -ngl 99 -nkvo -lm dio --temp 0 -st
}

text27() {  # then env pairs (claims always on)
  env GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1 "$@" \
    ./llama-cli -m "$M27" -c 512 -p "The capital of France is" -n 16 \
    -ngl 99 -nkvo -lm dio --temp 0 -st
}

det1b() {  # $1 = model, then env pairs
  local m=$1; shift
  env "$@" P1_MODEL="$m" P1_RUNS=8 P1_TOK=64 ./p1_race.sh -c 512
}

det27() {  # then env pairs (claims always on)
  env GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1 "$@" \
    P1_MODEL="$M27" P1_RUNS=8 P1_TOK=64 ./p1_race.sh -c 512
}

case "${1:-}" in
  attest)
    arm attest ./gaudi-bringup smoke
    ;;
  # ---- 1B Q8_0 ----
  q8_pp32_onfirst)
    arm q8_pp32_onfirst_on  bench1b "$M1Q8" 32 0
    arm q8_pp32_onfirst_off bench1b "$M1Q8" 32 0 GGML_GAUDI_BATCH_RAWIN=0
    ;;
  q8_pp32_offfirst)
    arm q8_pp32_offfirst_off bench1b "$M1Q8" 32 0 GGML_GAUDI_BATCH_RAWIN=0
    arm q8_pp32_offfirst_on  bench1b "$M1Q8" 32 0
    ;;
  q8_pp512_onfirst)
    arm q8_pp512_onfirst_on  bench1b "$M1Q8" 512 0
    arm q8_pp512_onfirst_off bench1b "$M1Q8" 512 0 GGML_GAUDI_BATCH_RAWIN=0
    ;;
  q8_pp512_offfirst)
    arm q8_pp512_offfirst_off bench1b "$M1Q8" 512 0 GGML_GAUDI_BATCH_RAWIN=0
    arm q8_pp512_offfirst_on  bench1b "$M1Q8" 512 0
    ;;
  q8_tg16_onfirst)
    arm q8_tg16_onfirst_on  bench1b "$M1Q8" 32 16
    arm q8_tg16_onfirst_off bench1b "$M1Q8" 32 16 GGML_GAUDI_BATCH_RAWIN=0
    ;;
  q8_tg16_offfirst)
    arm q8_tg16_offfirst_off bench1b "$M1Q8" 32 16 GGML_GAUDI_BATCH_RAWIN=0
    arm q8_tg16_offfirst_on  bench1b "$M1Q8" 32 16
    ;;
  q8_text_on)
    arm q8_text_on text1b "$M1Q8"
    ;;
  q8_text_off)
    arm q8_text_off text1b "$M1Q8" GGML_GAUDI_BATCH_RAWIN=0
    ;;
  q8_det_on)
    arm q8_det_on det1b "$M1Q8"
    ;;
  q8_det_off)
    arm q8_det_off det1b "$M1Q8" GGML_GAUDI_BATCH_RAWIN=0
    ;;
  # ---- 1B Q4_K_M ----
  q4km_pp32_onfirst)
    arm q4km_pp32_onfirst_on  bench1b "$M1K" 32 0
    arm q4km_pp32_onfirst_off bench1b "$M1K" 32 0 GGML_GAUDI_BATCH_RAWIN=0
    ;;
  q4km_pp32_offfirst)
    arm q4km_pp32_offfirst_off bench1b "$M1K" 32 0 GGML_GAUDI_BATCH_RAWIN=0
    arm q4km_pp32_offfirst_on  bench1b "$M1K" 32 0
    ;;
  q4km_pp512_onfirst)
    arm q4km_pp512_onfirst_on  bench1b "$M1K" 512 0
    arm q4km_pp512_onfirst_off bench1b "$M1K" 512 0 GGML_GAUDI_BATCH_RAWIN=0
    ;;
  q4km_pp512_offfirst)
    arm q4km_pp512_offfirst_off bench1b "$M1K" 512 0 GGML_GAUDI_BATCH_RAWIN=0
    arm q4km_pp512_offfirst_on  bench1b "$M1K" 512 0
    ;;
  q4km_tg16_onfirst)
    arm q4km_tg16_onfirst_on  bench1b "$M1K" 32 16
    arm q4km_tg16_onfirst_off bench1b "$M1K" 32 16 GGML_GAUDI_BATCH_RAWIN=0
    ;;
  q4km_tg16_offfirst)
    arm q4km_tg16_offfirst_off bench1b "$M1K" 32 16 GGML_GAUDI_BATCH_RAWIN=0
    arm q4km_tg16_offfirst_on  bench1b "$M1K" 32 16
    ;;
  q4km_text_on)
    arm q4km_text_on text1b "$M1K"
    ;;
  q4km_text_off)
    arm q4km_text_off text1b "$M1K" GGML_GAUDI_BATCH_RAWIN=0
    ;;
  q4km_det_on)
    arm q4km_det_on det1b "$M1K"
    ;;
  q4km_det_off)
    arm q4km_det_off det1b "$M1K" GGML_GAUDI_BATCH_RAWIN=0
    ;;
  # ---- 1B Q4_0 ----
  q40_pp32_onfirst)
    arm q40_pp32_onfirst_on  bench1b "$M1Q4" 32 0
    arm q40_pp32_onfirst_off bench1b "$M1Q4" 32 0 GGML_GAUDI_BATCH_RAWIN=0
    ;;
  q40_pp32_offfirst)
    arm q40_pp32_offfirst_off bench1b "$M1Q4" 32 0 GGML_GAUDI_BATCH_RAWIN=0
    arm q40_pp32_offfirst_on  bench1b "$M1Q4" 32 0
    ;;
  q40_pp512_onfirst)
    arm q40_pp512_onfirst_on  bench1b "$M1Q4" 512 0
    arm q40_pp512_onfirst_off bench1b "$M1Q4" 512 0 GGML_GAUDI_BATCH_RAWIN=0
    ;;
  q40_pp512_offfirst)
    arm q40_pp512_offfirst_off bench1b "$M1Q4" 512 0 GGML_GAUDI_BATCH_RAWIN=0
    arm q40_pp512_offfirst_on  bench1b "$M1Q4" 512 0
    ;;
  q40_tg16_onfirst)
    arm q40_tg16_onfirst_on  bench1b "$M1Q4" 32 16
    arm q40_tg16_onfirst_off bench1b "$M1Q4" 32 16 GGML_GAUDI_BATCH_RAWIN=0
    ;;
  q40_tg16_offfirst)
    arm q40_tg16_offfirst_off bench1b "$M1Q4" 32 16 GGML_GAUDI_BATCH_RAWIN=0
    arm q40_tg16_offfirst_on  bench1b "$M1Q4" 32 16
    ;;
  q40_text_on)
    arm q40_text_on text1b "$M1Q4"
    ;;
  q40_text_off)
    arm q40_text_off text1b "$M1Q4" GGML_GAUDI_BATCH_RAWIN=0
    ;;
  q40_det_on)
    arm q40_det_on det1b "$M1Q4"
    ;;
  q40_det_off)
    arm q40_det_off det1b "$M1Q4" GGML_GAUDI_BATCH_RAWIN=0
    ;;
  # ---- 27B Q4 (claims on) ----
  b27_pp32_onfirst)
    arm b27_pp32_onfirst_on  bench27 32 0
    arm b27_pp32_onfirst_off bench27 32 0 GGML_GAUDI_BATCH_RAWIN=0
    ;;
  b27_pp32_offfirst)
    arm b27_pp32_offfirst_off bench27 32 0 GGML_GAUDI_BATCH_RAWIN=0
    arm b27_pp32_offfirst_on  bench27 32 0
    ;;
  b27_pp512_onfirst)
    arm b27_pp512_onfirst_on  bench27 512 0
    arm b27_pp512_onfirst_off bench27 512 0 GGML_GAUDI_BATCH_RAWIN=0
    ;;
  b27_pp512_offfirst)
    arm b27_pp512_offfirst_off bench27 512 0 GGML_GAUDI_BATCH_RAWIN=0
    arm b27_pp512_offfirst_on  bench27 512 0
    ;;
  b27_tg16_onfirst)
    arm b27_tg16_onfirst_on  bench27 32 16
    arm b27_tg16_onfirst_off bench27 32 16 GGML_GAUDI_BATCH_RAWIN=0
    ;;
  b27_tg16_offfirst)
    arm b27_tg16_offfirst_off bench27 32 16 GGML_GAUDI_BATCH_RAWIN=0
    arm b27_tg16_offfirst_on  bench27 32 16
    ;;
  b27_text_on)
    arm b27_text_on text27
    ;;
  b27_text_off)
    arm b27_text_off text27 GGML_GAUDI_BATCH_RAWIN=0
    ;;
  b27_det_on)
    arm b27_det_on det27
    ;;
  b27_det_off)
    arm b27_det_off det27 GGML_GAUDI_BATCH_RAWIN=0
    ;;
  *)
    echo "usage: $0 {attest|q8_pp32_onfirst|q8_pp32_offfirst|q8_pp512_onfirst|q8_pp512_offfirst|q8_tg16_onfirst|q8_tg16_offfirst|q8_text_on|q8_text_off|q8_det_on|q8_det_off|q4km_pp32_onfirst|q4km_pp32_offfirst|q4km_pp512_onfirst|q4km_pp512_offfirst|q4km_tg16_onfirst|q4km_tg16_offfirst|q4km_text_on|q4km_text_off|q4km_det_on|q4km_det_off|q40_pp32_onfirst|q40_pp32_offfirst|q40_pp512_onfirst|q40_pp512_offfirst|q40_tg16_onfirst|q40_tg16_offfirst|q40_text_on|q40_text_off|q40_det_on|q40_det_off|b27_pp32_onfirst|b27_pp32_offfirst|b27_pp512_onfirst|b27_pp512_offfirst|b27_tg16_onfirst|b27_tg16_offfirst|b27_text_on|b27_text_off|b27_det_on|b27_det_off}"
    exit 1
    ;;
esac
