#!/bin/bash
# h154 — the V+K correctness oracle, on the fixed d4chk call site.
#
# Item 0: d4_launch_fused() builds the fused descriptor from held_state, but
# its D4_Q4_CHECK block tested d4_state.dst (the global pending pair), so a
# V+K launch (held_state == vk_state) validated nothing. Fixed at 9073da9f2:
# the block now reads held_state.dst. This probe proves the check lines are
# tagged v+k and that every bad count is zero.
#
# GGML_GAUDI_OP_TRACE is NOT in docker-compose-run.yml's allowlist, so a host
# `--env` would be silently dropped; every arm below sets its env INSIDE the
# container, where it reaches the process directly.
#
# Binding: the shipped default is V+K ON for q8_0 (the q4_0 half is reverted).
# No D4_VK assignment is passed, so the arm tests the shipped default itself.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
M1B=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf

arm() {
  name=$1
  shift
  echo "=== arm $name ==="
  "$@" 2>&1 | tee "$OUT/h154_${name}.${REV}.log"
  st=${PIPESTATUS[0]}
  echo "=== arm $name exit $st ==="
  return 0
}

cli1b() {  # then env pairs
  env "$@" ./llama-cli -m "$M1B" -c 512 -p "The capital of France is" -n 16 \
    -ngl 99 -nkvo -lm dio --temp 0 -st
}

case "${1:-}" in
  attest)
    arm attest ./gaudi-bringup smoke
    ;;
  vkok_check)
    # the oracle: check lines must be tagged v+k with 0 bad in every class
    arm vkok_check cli1b GGML_GAUDI_D4_Q4_CHECK=1 GGML_GAUDI_OP_TRACE=1
    ;;
  vkok_trace)
    # engagement only: the fused v+k count must be the standing 112
    arm vkok_trace cli1b GGML_GAUDI_OP_TRACE=1
    ;;
  text_default)
    arm text_default cli1b
    ;;
  gate_mulmat)
    arm gate_mulmat sh -c 'cp ./test-backend-ops /tmp/tbo && chmod +x /tmp/tbo && \
      GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
      /tmp/tbo test -b GAUDI0 -o MUL_MAT'
    ;;
  gate_det)
    arm gate_det env P1_MODEL="$M1B" P1_RUNS=8 P1_TOK=64 ./p1_race.sh -c 512
    ;;
  *)
    echo "usage: $0 {attest|vkok_check|vkok_trace|text_default|gate_mulmat|gate_det}"
    exit 1
    ;;
esac
