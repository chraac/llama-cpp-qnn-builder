#!/bin/bash
# h406 -- the anchors and the determinism gate at the round's tip.
#   cheap   1B Q8_0/Q4_0/Q4_K_M + 3B cells (claims on, -nkvo 0, matching h387)
#   m27     the 27B pp32/tg16 in the SHIPPED -nkvo 1 regime
#   det     the 8-run determinism hash on the 27B
#   ops     the MUL_MAT correctness gate (no model load)
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT"
M1Q8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1Q4=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
M1KM=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
M3=models/meta-llama_Meta-Llama-3.2-3B-Instruct-Q4_0.gguf
M27=models/Qwen3.8-27B-q4.gguf
CLAIM="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1"

attest() {
  if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$1"; then
    echo "  !! NO DEVICE ATTESTATION" >&2; return 1
  fi
  if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
    echo "  !! CPU MOCK -- not a Gaudi2 run" >&2; return 1
  fi
  return 0
}
bench() { # tag env-string -- bench args
  local tag=$1; shift
  local -a e=()
  while [ "$1" != "--" ]; do e+=("$1"); shift; done
  shift
  local log="$OUT/h406_${tag}.${REV}.log"
  echo "=== $tag (rev $REV) -> $log ==="
  env "${e[@]}" ./llama-bench "$@" 2>&1 | tee "$log"
  local st=${PIPESTATUS[0]}
  attest "$log" || { echo "=== $tag NOT ATTESTED ==="; return $st; }
  echo "=== $tag attested ==="
}
case "${1:-}" in
  cheap)
    bench 1b_q8_pp32 $CLAIM -- -m "$M1Q8" -p 32 -n 0 -ngl 99 -nkvo 0 -r 3 -lm dio
    bench 1b_q8_tg16 $CLAIM -- -m "$M1Q8" -p 0 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio
    bench 1b_q4_pp32 $CLAIM -- -m "$M1Q4" -p 32 -n 0 -ngl 99 -nkvo 0 -r 3 -lm dio
    bench 1b_q4_tg16 $CLAIM -- -m "$M1Q4" -p 0 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio
    bench 1b_km_pp32 $CLAIM -- -m "$M1KM" -p 32 -n 0 -ngl 99 -nkvo 0 -r 3 -lm dio
    bench 1b_km_tg16 $CLAIM -- -m "$M1KM" -p 0 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio
    bench 3b_pp32 $CLAIM -- -m "$M3" -p 32 -n 0 -ngl 99 -nkvo 0 -r 3 -lm dio
    bench 3b_tg16 $CLAIM -- -m "$M3" -p 0 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio
    ;;
  m27)
    bench 27b_pp32 env -- -m "$M27" -p 32 -n 0 -ngl 99 -nkvo 1 -r 2 -lm dio
    bench 27b_tg16 env -- -m "$M27" -p 0 -n 16 -ngl 99 -nkvo 1 -r 3 -lm dio
    ;;
  det)
    log="$OUT/h406_det.${REV}.log"
    echo "=== det (rev $REV) -> $log ==="
    env P1_MODEL="$M27" P1_RUNS=8 P1_TOK=64 ./p1_race.sh -c 512 2>&1 | tee "$log"
    attest "$log" || { echo "=== det NOT ATTESTED ==="; exit 1; }
    echo "=== det attested ==="
    ;;
  ops)
    log="$OUT/h406_ops.${REV}.log"
    cp ./test-backend-ops /tmp/test-backend-ops && chmod +x /tmp/test-backend-ops
    echo "=== ops (rev $REV) -> $log ==="
    env /tmp/test-backend-ops test -b GAUDI0 -o MUL_MAT 2>&1 | tee "$log"
    attest "$log" || { echo "=== ops NOT ATTESTED ==="; exit 1; }
    echo "=== ops attested ==="
    ;;
  *)
    echo "usage: $0 cheap|m27|det|ops" >&2; exit 2 ;;
esac
