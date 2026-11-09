#!/bin/bash
# h142 — the `nrb == 1` q4_0 column-split gate, card arms.
#
# The gate is the DEFAULT at this rev: an empty GGML_GAUDI_Q4_TOK_KERNEL
# selects the csplit body iff nrb == 1 (m <= 256). The shipped control is the
# same binary with the env naming the old default body; the dispatch then
# keeps the unsplit index space too, so the control is exactly pre-h142
# behaviour. One 27B load per arm (the host budget is ~2 loads per process;
# every invocation is one container).
#
# The 1B has NO m <= 256 projection (embd 2048, kv 512, ffn 8192, lm_head
# 128256), so it cannot exercise the gate -- the plan's 1B engagement/text
# arms would be vacuous. qwen3.5-2b is a qwen35 hybrid whose
# ssm_alpha/beta weights are q4_0 [2048, 16] -- nrb == 1 -- so it is the
# cheap carrier for both the trace and the text gate.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
M27=models/Qwen3.8-27B-q4.gguf
M2B=models/qwen3.5-2b-bf16-q4.gguf
SHIPPED=ggml_gemv_q4_0_lanes_tok_zw4
CLAIMS="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1"

arm() {
  name=$1
  shift
  echo "=== arm $name ==="
  "$@" 2>&1 | tee "$OUT/h142_${name}.${REV}.log"
  st=${PIPESTATUS[0]}
  log="$OUT/h142_${name}.${REV}.log"
  cs=$(grep -c "ggml_gemv_q4_0_lanes_tok_zw4_csplit loaded at" "$log" 2>/dev/null || true)
  zw=$(grep -c "ggml_gemv_q4_0_lanes_tok_zw4 loaded at" "$log" 2>/dev/null || true)
  echo "=== arm $name exit $st csplit_trace ${cs:-0} zw4_trace ${zw:-0} ==="
  return 0
}

bench27() {  # $1 = extra env (may be empty; use `env` ...), $2 = -p token count
  env $CLAIMS "$@" ./llama-bench -m "$M27" -p "${1:-32}" -n 0 -ngl 99 -nkvo 0 -r 3 -lm dio
}
# the two perf arms, parameterised by prompt length
PP() {
  local pp=$1; shift
  env $CLAIMS "$@" ./llama-bench -m "$M27" -p "$pp" -n 0 -ngl 99 -nkvo 0 -r 3 -lm dio
}

case "${1:-}" in
  attest)
    arm attest ./gaudi-bringup smoke
    ;;
  pp32_shipped)
    arm pp32_shipped PP 32 GGML_GAUDI_Q4_TOK_KERNEL=$SHIPPED
    ;;
  pp32_gated)
    arm pp32_gated PP 32
    ;;
  pp32_pair)
    # one container, two loads: shipped then gated
    arm pp32_shipped PP 32 GGML_GAUDI_Q4_TOK_KERNEL=$SHIPPED
    arm pp32_gated PP 32
    ;;
  pp32_pair_rev)
    arm pp32_gated_r PP 32
    arm pp32_shipped_r PP 32 GGML_GAUDI_Q4_TOK_KERNEL=$SHIPPED
    ;;
  pp512_shipped)
    arm pp512_shipped PP 512 GGML_GAUDI_Q4_TOK_KERNEL=$SHIPPED
    ;;
  pp512_gated)
    arm pp512_gated PP 512
    ;;
  pp512_pair)
    arm pp512_shipped PP 512 GGML_GAUDI_Q4_TOK_KERNEL=$SHIPPED
    arm pp512_gated PP 512
    ;;
  engage)
    # cheap carrier whose ssm projections are m=16 (nrb == 1). The launch
    # trace is a GGML_LOG_INFO line, so llama-cli needs -v.
    arm engage env $CLAIMS GGML_GAUDI_Q8_TRACE=1 ./llama-cli \
      -m "$M2B" -c 512 -p "The capital of France is" -n 8 -ngl 99 -nkvo -st \
      --temp 0 --no-display-prompt -v
    ;;
  text_shipped)
    arm text_shipped env $CLAIMS GGML_GAUDI_Q4_TOK_KERNEL=$SHIPPED ./llama-cli \
      -m "$M2B" -c 512 -p "The capital of France is" -n 32 -ngl 99 -nkvo -st \
      --temp 0 --no-display-prompt
    ;;
  text_gated)
    arm text_gated env $CLAIMS ./llama-cli \
      -m "$M2B" -c 512 -p "The capital of France is" -n 32 -ngl 99 -nkvo -st \
      --temp 0 --no-display-prompt
    ;;
  text_pair)
    arm text_shipped env $CLAIMS GGML_GAUDI_Q4_TOK_KERNEL=$SHIPPED ./llama-cli \
      -m "$M2B" -c 512 -p "The capital of France is" -n 32 -ngl 99 -nkvo -st \
      --temp 0 --no-display-prompt
    arm text_gated env $CLAIMS ./llama-cli \
      -m "$M2B" -c 512 -p "The capital of France is" -n 32 -ngl 99 -nkvo -st \
      --temp 0 --no-display-prompt
    ;;
  mulmat)
    # standing correctness gate on the changed dispatch
    arm mulmat ./test-backend-ops test -o MUL_MAT -b GAUDI0
    ;;
  bench1b)
    arm b1b_q8 env ./llama-bench -m models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf \
      -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio
    arm b1b_q4km env ./llama-bench -m models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf \
      -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio
    ;;
  d4chk)
    # the in-run fused-vs-single comparison, 129 checks on a pp32 27B run
    arm d4chk env $CLAIMS GGML_GAUDI_D4_Q4_CHECK=1 ./llama-bench -m "$M27" \
      -p 32 -n 0 -ngl 99 -nkvo 0 -r 1 -lm dio
    ;;
  determinism)
    arm determinism env P1_MODEL=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf \
      P1_RUNS=8 P1_TOK=64 ./p1_race.sh -c 512
    ;;
  closeout)
    arm mulmat ./test-backend-ops test -o MUL_MAT -b GAUDI0
    arm b1b_q8 env ./llama-bench -m models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf \
      -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio
    arm b1b_q4km env ./llama-bench -m models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf \
      -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio
    arm determinism env P1_MODEL=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf \
      P1_RUNS=8 P1_TOK=64 ./p1_race.sh -c 512
    ;;
  *)
    echo "usage: h142_probe.sh attest|pp32_shipped|pp32_gated|pp32_pair|pp32_pair_rev|pp512_shipped|pp512_gated|pp512_pair|engage|text_shipped|text_gated|text_pair|mulmat|bench1b|d4chk|determinism|closeout"
    exit 1
    ;;
esac
