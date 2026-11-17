#!/bin/bash
# h395 measurement window 2 -- the class table, the split census, the host gap.
#
# One 27B load per arm/container. Each arm is one llama-bench invocation so the
# 14 GB host never holds two models:
#
#   gate   test-backend-ops MUL_MAT on the profiling tree (no model load)
#   pp32   27B -p 32 -n 0 : the prefill cell (class table + pp32 census)
#   tg16   27B -p 0  -n 16: the generation cell (class table + decode census)
#
# Regime: -nkvo 0 + the claim pair (an empty env aborts 134), BATCH=0 (per-op
# carrier -> PERF_LOGGER attributes device us per op), PERF_LOGGER=1 (the class
# table; h281/h286: the PROFILE CSV carries pass/host spans, not per-op device
# time), GGML_GAUDI_PROFILE=<csv> (whole-execution host/device split and per-op
# host enqueue), GGML_SCHED_DEBUG=2 + -v (the split dump), LAUNCH_TIMING=1 (the
# build/stage/submit/wait buckets, dumped once at launcher teardown).
#
# Artifacts land in $RUN_LOG_PATH/gaudi and are fetched by run_device.sh.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT"
M27=models/Qwen3.8-27B-q4.gguf
CLAIM="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1"
PROF="GGML_GAUDI_BATCH=0 GGML_GAUDI_PERF_LOGGER=1 GGML_SCHED_DEBUG=2 GGML_GAUDI_LAUNCH_TIMING=1"

attest() { # $1 log
  if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$1"; then
    echo "  !! NO DEVICE ATTESTATION" >&2; return 1
  fi
  if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
    echo "  !! CPU MOCK -- not a Gaudi2 run" >&2; return 1
  fi
  return 0
}

arm() { # $1 label, rest cmd
  local name=$1; shift
  local log="$OUT/h395_${name}.${REV}.log"
  echo "=== arm $name (rev $REV) -> $log ==="
  "$@" 2>&1 | tee "$log"
  local st=${PIPESTATUS[0]}
  attest "$log" || { echo "=== arm $name exit $st, NOT ATTESTED ==="; return $st; }
  echo "=== arm $name exit $st, attested ==="
  return $st
}

case "${1:-}" in
  gate)
    cp ./test-backend-ops /tmp/test-backend-ops && chmod +x /tmp/test-backend-ops
    arm gate env /tmp/test-backend-ops test -b GAUDI0 -o MUL_MAT
    ;;
  pp32)
    arm pp32 env $CLAIM $PROF GGML_GAUDI_PROFILE="$OUT/h395_pp32.${REV}.csv" \
      ./llama-bench -m "$M27" -p 32 -n 0 -ngl 99 -nkvo 0 -lm dio -r 1 -v --progress
    ;;
  tg16)
    arm tg16 env $CLAIM $PROF GGML_GAUDI_PROFILE="$OUT/h395_tg16.${REV}.csv" \
      ./llama-bench -m "$M27" -p 0 -n 16 -ngl 99 -nkvo 0 -lm dio -r 1 -v --progress
    ;;
  *)
    echo "usage: $0 {gate|pp32|tg16}"; exit 2 ;;
esac
