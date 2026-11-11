#!/bin/bash
# h162 — the host build path: does skipping the descriptor emission pay?
#
# Item 0 (card-free, CLOSED) measured the window: the h157 census's 174
# "launches" are batch passes for a whole turn, not one token; one decode token
# is 342 build calls at 9.5 us = 3.25 ms against a 9.85 ms token (33 %). The
# census was re-verified: 3672 launch-trace entries = the census's 3672 calls,
# 342 of them in one 502-node decode graph.
#
# Item 1 is the cache in dev 19cf4de78, opt-in via GGML_GAUDI_BUILD_CACHE.
# Its key is the full descriptor record, byte-compared on every hit (a
# collision is a miss, never a wrong CB). The reported hit/miss line is the
# engagement proof: a run that reports 0 hits measured the control twice.
#
# Arms:
#   bench_*  : 1B Q8_0 -p 32 -n 16, cache off vs on, reversed pairs. 5 loads
#              (the `on` arms also print the hit line via llama-cli below).
#   hit_*    : llama-cli with the cache on, for the hits/misses line + text.
#   mulmat   : MUL_MAT correctness with the cache ON (the CB oracle). No model.
#   d4chk    : the fused-pair oracle with the cache ON. 1 load.
#
# Bar: tg16 >= +1.0 %; < +0.5 % records and the cache stays off.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
M1Q8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf

arm() {
  name=$1
  shift
  echo "=== arm $name ==="
  "$@" 2>&1 | tee "$OUT/h162_${name}.${REV}.log"
  st=${PIPESTATUS[0]}
  echo "=== arm $name exit $st ==="
  return 0
}

bench() {  # $1 label, $2 on|off
  if [ "$2" = on ]; then
    arm "bench_$1" env GGML_GAUDI_BUILD_CACHE=1 \
      ./llama-bench -m "$M1Q8" -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio -v
  else
    arm "bench_$1" env GGML_GAUDI_BUILD_CACHE= \
      ./llama-bench -m "$M1Q8" -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio -v
  fi
}

cli() {  # $1 label, $2 on|off
  local lab=$1 mode=$2
  echo "=== arm cli_$lab ==="
  if [ "$mode" = on ]; then
    env GGML_GAUDI_BUILD_CACHE=1 ./llama-cli -m "$M1Q8" -c 512 \
      -p "The capital of France is" -n 16 -ngl 99 -nkvo -lm dio --temp 0 -st \
      > "$OUT/h162_cli_${lab}.${REV}.out" 2> "$OUT/h162_cli_${lab}.${REV}.log"
  else
    env GGML_GAUDI_BUILD_CACHE= ./llama-cli -m "$M1Q8" -c 512 \
      -p "The capital of France is" -n 16 -ngl 99 -nkvo -lm dio --temp 0 -st \
      > "$OUT/h162_cli_${lab}.${REV}.out" 2> "$OUT/h162_cli_${lab}.${REV}.log"
  fi
  echo "=== arm cli_$lab exit $? ==="
  grep "build cache:" "$OUT/h162_cli_${lab}.${REV}.log" | tee -a "$OUT/h162_cli_${lab}.${REV}.log"
  # generated text only: llama-cli appends a timing banner to stdout
  grep -v '^\[ Prompt:' "$OUT/h162_cli_${lab}.${REV}.out" \
    | md5sum | tee -a "$OUT/h162_cli_${lab}.${REV}.log"
}

case "${1:-all}" in
  bench)  bench off  off; bench on on; bench on_b on; bench off_b off ;;
  cli)    cli off off; cli on on ;;
  mulmat) arm mulmat_on env GGML_GAUDI_BUILD_CACHE=1 ./test-backend-ops -o MUL_MAT ;;
  d4chk)  arm d4chk_on env GGML_GAUDI_BUILD_CACHE=1 GGML_GAUDI_D4_Q4_CHECK=1 \
            ./llama-cli -m "$M1Q8" -c 512 -p "The capital of France is" -n 8 \
              -ngl 99 -nkvo -lm dio --temp 0 -st ;;
  all)
    arm mulmat_on env GGML_GAUDI_BUILD_CACHE=1 ./test-backend-ops -o MUL_MAT
    bench off off; bench on on; bench on_b on; bench off_b off
    cli off off; cli on on
    arm d4chk_on env GGML_GAUDI_BUILD_CACHE=1 GGML_GAUDI_D4_Q4_CHECK=1 \
      ./llama-cli -m "$M1Q8" -c 512 -p "The capital of France is" -n 8 \
        -ngl 99 -nkvo -lm dio --temp 0 -st
    ;;
  *) echo "usage: $0 [all|bench|cli|mulmat|d4chk]"; exit 2 ;;
esac
