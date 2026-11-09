#!/bin/bash
# h138 probe arms — the column-split Q4_0 prefill tile, model-free.
# All arms run one container (the whole slot is synthetic-tensor card time).
#
# The knob is set with `env VAR=... ./binary` INSIDE the container, so it does
# not need the compose --env allowlist. The trace arm's item count is the
# engagement proof: the shipped tile's index_space is (nrb, n_tok), the split
# body's is (nrb * ceil(n_tok/4), 1), so at n=32 the same shape must print
# items 8x larger.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
KS=ggml_gemv_q4_0_lanes_tok_zw4_csplit
LADDER=h135_mulmat_ladder.cases

arm() {
  name=$1
  shift
  echo "=== arm $name ==="
  "$@" 2>&1 | tee "$OUT/h138_${name}.${REV}.log"
  st=${PIPESTATUS[0]}
  echo "=== arm $name exit $st ==="
  return 0
}

case "${1:-}" in
  smoke)
    arm smoke ./gaudi-bringup smoke
    ;;
  trace_items)
    arm trace_items env GGML_GAUDI_Q4_TOK_KERNEL=$KS GGML_GAUDI_Q8_TRACE=1 \
      ./test-backend-ops test -o MUL_MAT -b GAUDI0 --test-file $LADDER
    ;;
  test_ladder_off)
    arm test_ladder_off ./test-backend-ops test -o MUL_MAT -b GAUDI0 --test-file $LADDER
    ;;
  text_gate)
    # The ladder file's test mode is not a correctness oracle (its reference is
    # NaN even for the shipped body), so the body's text gate is the oracle:
    # two 1B Q4_0 loads, greedy, same prompt. The csplit path runs at n_tok=20.
    M=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
    P="The capital of France is"
    ./llama-cli -m "$M" -c 512 -p "$P" -n 32 -ngl 99 -nkvo -st --temp 0 \
      > "$OUT/h138_text_off.${REV}.log" 2>&1
    env GGML_GAUDI_Q4_TOK_KERNEL=$KS ./llama-cli -m "$M" -c 512 -p "$P" -n 32 \
      -ngl 99 -nkvo -st --temp 0 > "$OUT/h138_text_on.${REV}.log" 2>&1
    ext() { sed -n "/^\(> \)\?${P}/,/^\[ Prompt:/p" "$1" | sed '$d'; }
    ext "$OUT/h138_text_off.${REV}.log" > "$OUT/h138_text_off.txt"
    ext "$OUT/h138_text_on.${REV}.log"  > "$OUT/h138_text_on.txt"
    echo "=== text off ==="; cat "$OUT/h138_text_off.txt"
    echo "=== text on ===";  cat "$OUT/h138_text_on.txt"
    if [ ! -s "$OUT/h138_text_off.txt" ] || [ ! -s "$OUT/h138_text_on.txt" ]; then
      echo "=== text_gate: EMPTY OUTPUT — not a comparison ==="
    elif diff -q "$OUT/h138_text_off.txt" "$OUT/h138_text_on.txt" >/dev/null; then
      echo "=== text_gate: MATCH ==="
    else
      echo "=== text_gate: MISMATCH ==="
    fi
    ;;
  test_off)
    arm test_off ./test-backend-ops test -o MUL_MAT -b GAUDI0
    ;;
  test_on)
    arm test_on env GGML_GAUDI_Q4_TOK_KERNEL=$KS \
      ./test-backend-ops test -o MUL_MAT -b GAUDI0
    ;;
  ladder_off)
    arm ladder_off ./test-backend-ops perf -o MUL_MAT -b GAUDI0 --test-file $LADDER
    ;;
  ladder_on)
    arm ladder_on env GGML_GAUDI_Q4_TOK_KERNEL=$KS \
      ./test-backend-ops perf -o MUL_MAT -b GAUDI0 --test-file $LADDER
    ;;
  all)
    arm smoke ./gaudi-bringup smoke
    arm trace_items env GGML_GAUDI_Q4_TOK_KERNEL=$KS GGML_GAUDI_Q8_TRACE=1 \
      ./test-backend-ops test -o MUL_MAT -b GAUDI0 --test-file $LADDER
    arm test_off ./test-backend-ops test -o MUL_MAT -b GAUDI0
    arm test_on env GGML_GAUDI_Q4_TOK_KERNEL=$KS \
      ./test-backend-ops test -o MUL_MAT -b GAUDI0
    arm ladder_off ./test-backend-ops perf -o MUL_MAT -b GAUDI0 --test-file $LADDER
    arm ladder_on env GGML_GAUDI_Q4_TOK_KERNEL=$KS \
      ./test-backend-ops perf -o MUL_MAT -b GAUDI0 --test-file $LADDER
    ;;
  *)
    echo "usage: h138_probe.sh smoke|trace_items|test_off|test_on|ladder_off|ladder_on|all"
    exit 1
    ;;
esac
