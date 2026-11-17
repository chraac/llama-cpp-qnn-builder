#!/bin/bash
# h405 -- the 27B FA island's claimed-arm price.
#   pp32 <0|1>   27B -p 32 -n 0, shipped vs ATTN_D256=1 ATTN_PREFILL=1
#   txt <0|1>    greedy text (correctness, only if the priced arm wins)
# One 27B load per arm; -nkvo 1 (the shipped regime).
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT"
M27=models/Qwen3.8-27B-q4.gguf

attest() {
  if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$1"; then
    echo "  !! NO DEVICE ATTESTATION" >&2; return 1
  fi
  if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
    echo "  !! CPU MOCK -- not a Gaudi2 run" >&2; return 1
  fi
  return 0
}
arm() {
  local name=$1; shift
  local log="$OUT/h405_${name}.${REV}.log"
  echo "=== arm $name (rev $REV) -> $log ==="
  "$@" 2>&1 | tee "$log"
  local st=${PIPESTATUS[0]}
  attest "$log" || { echo "=== arm $name exit $st, NOT ATTESTED ==="; return $st; }
  echo "=== arm $name exit $st, attested ==="
  return $st
}
case "${1:-}" in
  pp32)
    on="${2:-0}"
    if [ "$on" = "1" ]; then
      arm pp32_fa1 env GGML_GAUDI_ATTN_D256=1 GGML_GAUDI_ATTN_PREFILL=1 \
        ./llama-bench -m "$M27" -p 32 -n 0 -ngl 99 -nkvo 1 -r 2 -lm dio
    else
      arm pp32_fa0 env GGML_GAUDI_ATTN_D256= GGML_GAUDI_ATTN_PREFILL= \
        ./llama-bench -m "$M27" -p 32 -n 0 -ngl 99 -nkvo 1 -r 2 -lm dio
    fi
    ;;
  txt)
    on="${2:-0}"
    if [ "$on" = "1" ]; then
      arm txt_fa1 env GGML_GAUDI_ATTN_D256=1 GGML_GAUDI_ATTN_PREFILL=1 \
        timeout 900 ./llama-cli -m "$M27" -c 512 -ngl 99 -nkvo -p France -n 16 --temp 0 -st
    else
      arm txt_fa0 env GGML_GAUDI_ATTN_D256= GGML_GAUDI_ATTN_PREFILL= \
        timeout 900 ./llama-cli -m "$M27" -c 512 -ngl 99 -nkvo -p France -n 16 --temp 0 -st
    fi
    ;;
  *)
    echo "usage: $0 pp32 <0|1>|txt <0|1>" >&2; exit 2 ;;
esac
