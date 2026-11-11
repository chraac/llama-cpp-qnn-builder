#!/bin/bash
# h161 — the pair body's schedule: hoist the activation index where the SPU binds.
#
# Item 0 (card-free, CLOSED): the literal 16-step unroll spills 5 632 B VLM at
# 40 VRF (b-loop 211 cw). The plan's T=1/4 form — keep the 4-step j loop, hoist
# the activation walkers xi_lo/xi_hi — compiles 21 VRF / 0 VLM / 4 B SLM, hot
# loop 30 cw (was 38), SPU 30 = 100 %, slot LB 30 = scheduled. Same arithmetic
# and accumulation order; only the coordinate's producer changes.
# ELF: gemv_q8_0_lanes_gu_hoist, selected by GGML_GAUDI_D4_Q8_KERNEL.
#
# Arms:
#   mulmat : test-backend-ops -o MUL_MAT correctness (532/532). No model load.
#   bench_*: 1B Q8_0 -p 32 -n 16, shipped pair (default) vs hoist, reversed
#            pairs. Bar: tg16 >= +1.0 %; < +0.5 % records and does not ship.
#   trace_*: the engagement proof. llama-bench suppresses INFO, so the launch
#            trace needs llama-cli. The hoist arm must show
#            `launch trace: ggml_gemv_q8_0_lanes_gu_hoist entry` lines (v+k and
#            up+gate) and ZERO shipped-pair entries. A count of 0 on both is an
#            un-wired seam, not a null.
#   d4chk  : GGML_GAUDI_D4_Q4_CHECK=1 on each kernel; 0 bad on the check lines
#            (h154-fixed call site reads held_state.dst).
#   text_* : greedy text md5, shipped vs hoist (one binary, seam off/on).
#
# NOT here: an op-level A/B of the *pair* descriptor. The bringup q8 SPMU
# stimulus builds the solo body's descriptor, and test-backend-ops MUL_MAT never
# forms the ffn_up/ffn_gate pair, so neither can engage d4_launch_fused. The e2e
# tg16 arm is the decider; the trace arm proves which ELF produced it.
#
# Load budget: 9 x 1B + one op test. No 27B.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
M1Q8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
SHIPPED=ggml_gemv_q8_0_lanes_gu
HOIST=ggml_gemv_q8_0_lanes_gu_hoist

arm() {
  name=$1
  shift
  echo "=== arm $name ==="
  "$@" 2>&1 | tee "$OUT/h161_${name}.${REV}.log"
  st=${PIPESTATUS[0]}
  echo "=== arm $name exit $st ==="
  return 0
}

bench() {  # $1 label, $2 kernel name
  arm "bench_$1" env GGML_GAUDI_D4_Q8_KERNEL="$2" \
    ./llama-bench -m "$M1Q8" -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio -v
}

trace() {  # $1 label, $2 kernel name
  local lab=$1 k=$2
  echo "=== arm trace_$lab ==="
  env GGML_GAUDI_D4_Q8_KERNEL="$k" GGML_GAUDI_OP_TRACE=1 \
    ./llama-cli -m "$M1Q8" -c 512 -p "The capital of France is" -n 16 \
      -ngl 99 -nkvo -lm dio --temp 0 -st -lv 4 \
      > "$OUT/h161_trace_${lab}.${REV}.out" 2> "$OUT/h161_trace_${lab}.${REV}.log"
  echo "=== arm trace_$lab exit $? ==="
  # the engagement count for this arm's kernel (0 here is a failed seam)
  grep -c "launch trace: ${k} entry" "$OUT/h161_trace_${lab}.${REV}.log" \
    | tee -a "$OUT/h161_trace_${lab}.${REV}.log"
}

ktrace() {  # $1 label, $2 kernel name -- which ELF actually launched
  # GGML_GAUDI_Q8_TRACE is the launcher's per-kernel line (`launch trace: <k>
  # entry`); GGML_GAUDI_OP_TRACE alone does NOT emit it (h161's first run
  # counted 0 for both kernels and proved nothing).
  local lab=$1 k=$2
  echo "=== arm ktrace_$lab ==="
  env GGML_GAUDI_D4_Q8_KERNEL="$k" GGML_GAUDI_Q8_TRACE=1 \
    ./llama-cli -m "$M1Q8" -c 512 -p "The capital of France is" -n 8 \
      -ngl 99 -nkvo -lm dio --temp 0 -st -lv 4 \
      > "$OUT/h161_ktrace_${lab}.${REV}.out" 2> "$OUT/h161_ktrace_${lab}.${REV}.log"
  echo "=== arm ktrace_$lab exit $? ==="
  echo -n "entries for $k: "
  grep -c "launch trace: ${k} entry" "$OUT/h161_ktrace_${lab}.${REV}.log" \
    | tee -a "$OUT/h161_ktrace_${lab}.${REV}.log"
}

d4chk() {  # $1 kernel name
  local k=$1
  arm "d4chk_${k##*_gu}" env GGML_GAUDI_D4_Q8_KERNEL="$k" GGML_GAUDI_D4_Q4_CHECK=1 \
    ./llama-cli -m "$M1Q8" -c 512 -p "The capital of France is" -n 8 \
      -ngl 99 -nkvo -lm dio --temp 0 -st
}

text() {  # $1 label, $2 kernel name
  local lab=$1 k=$2
  echo "=== arm text_$lab ==="
  env GGML_GAUDI_D4_Q8_KERNEL="$k" \
    ./llama-cli -m "$M1Q8" -c 512 -p "The capital of France is" -n 16 \
      -ngl 99 -nkvo -lm dio --temp 0 -st \
      > "$OUT/h161_text_${lab}.${REV}.out" 2> "$OUT/h161_text_${lab}.${REV}.log"
  echo "=== arm text_$lab exit $? ==="
  # hash the GENERATED text only: llama-cli appends a "[ Prompt: ... ]" timing
  # banner to stdout, which differs run to run and made the raw md5 a lie.
  grep -v '^\[ Prompt:' "$OUT/h161_text_${lab}.${REV}.out" \
    | md5sum | tee -a "$OUT/h161_text_${lab}.${REV}.log"
}

case "${1:-all}" in
  mulmat) arm mulmat ./test-backend-ops -o MUL_MAT ;;
  bench)  bench ctl "$SHIPPED"; bench hoist "$HOIST"
          bench hoist_b "$HOIST"; bench ctl_b "$SHIPPED" ;;
  trace)  trace ctl "$SHIPPED"; trace hoist "$HOIST" ;;
  ktrace) ktrace ctl "$SHIPPED"; ktrace hoist "$HOIST" ;;
  d4chk)  d4chk "$HOIST"; d4chk "$SHIPPED" ;;
  text)   text ctl "$SHIPPED"; text hoist "$HOIST" ;;
  all)
    arm mulmat ./test-backend-ops -o MUL_MAT
    bench ctl "$SHIPPED"; bench hoist "$HOIST"
    bench hoist_b "$HOIST"; bench ctl_b "$SHIPPED"
    trace ctl "$SHIPPED"; trace hoist "$HOIST"
    ktrace ctl "$SHIPPED"; ktrace hoist "$HOIST"
    d4chk "$HOIST"; d4chk "$SHIPPED"
    text ctl "$SHIPPED"; text hoist "$HOIST"
    ;;
  *) echo "usage: $0 [all|mulmat|bench|trace|ktrace|d4chk|text]"; exit 2 ;;
esac
