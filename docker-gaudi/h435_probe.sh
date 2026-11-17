#!/bin/bash
# h435 -- the batch-on carrier: replaces the h395 diagnostic transport window.
#
# The h395/h402/h408/h429/h433 tables all rest on a GGML_GAUDI_BATCH=0 carrier
# whose bodies are 1.31-1.49x the shipped ones (h429 §5). This driver captures
# the SAME window with the shipped env: GGML_GAUDI_BATCH unset (batch ON).
#
# One 27B load per arm/container (the card host has 14 GB RAM for a 14.63 GiB
# model). Arms:
#
#   ops            test-backend-ops MUL_MAT on the profiling tree (no model)
#   prof_pp32      27B -p 32 -n 0 : the prefill cell, shipped -nkvo 1
#   prof_tg16      27B -p 0 -n 16 : the generation cell, shipped -nkvo 1
#   prof_pp32_nkvo0  27B -p 32 -n 0 : the claimed -nkvo 0 tower (comparison)
#
# Every model arm carries the same instruments:
#   GGML_GAUDI_PROFILE=<csv>       whole-execution timeline (graph/pass/stage/op)
#   GGML_SCHED_DEBUG=2 + -v        the scheduler split dump (bodies, split makers)
#   GGML_GAUDI_LAUNCH_TIMING=1     the per-launch build/stage/submit/wait buckets
#   GGML_GAUDI_PERF_LOGGER=1       the per-op host-enqueue table
# GGML_GAUDI_BATCH is deliberately NOT set -- that omission is the deliverable.
#
# Artifacts land in $RUN_LOG_PATH/gaudi and are fetched by run_device.sh.
set -u
cd /mnt/build_gaudi || exit 1
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT"
M27=models/Qwen3.8-27B-q4.gguf
CLAIM="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1"
PROF="GGML_SCHED_DEBUG=2 GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_PERF_LOGGER=1"

identity() { # binary identity of the run, into every arm log
  echo "=== identity (rev $REV) ==="
  echo "  build_rev.txt : $REV"
  md5sum ./llama-bench ./llama-cli ./test-backend-ops 2>/dev/null | sed 's/^/  /'
}

attest() { # $1 log -> 0 only for a real Gaudi2 run
  if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$1"; then
    echo "  !! NO DEVICE ATTESTATION (no hlthunk launcher line)" >&2; return 1
  fi
  if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
    echo "  !! RAN ON THE CPU MOCK -- not a Gaudi2 run" >&2; return 1
  fi
  if grep -q '^alloc failed' "$1"; then
    echo "  !! DEVICE ALLOC FAILED" >&2; return 1
  fi
  return 0
}

arm() { # $1 label, rest cmd
  local name=$1; shift
  local log="$OUT/h435_${name}.${REV}.log"
  echo "=== arm $name (rev $REV) -> $log ==="
  identity
  "$@" 2>&1 | tee "$log"
  local st=${PIPESTATUS[0]}
  attest "$log" || { echo "=== arm $name exit $st, NOT ATTESTED ===" >&2; return 1; }
  echo "=== arm $name exit $st, attested ==="
  return $st
}

arm_ops() {
  cp ./test-backend-ops /tmp/test-backend-ops && chmod +x /tmp/test-backend-ops
  arm ops env /tmp/test-backend-ops test -b GAUDI0 -o MUL_MAT || return 1
  local log="$OUT/h435_ops.${REV}.log"
  if grep -qE '^[[:space:]]+532/532 tests passed' "$log" \
     && grep -qE '^2/2 backends passed' "$log"; then
    echo "  ops gate GREEN: MUL_MAT 532/532, 2/2 backends"
  else
    echo "  !! ops gate RED (see tests passed / backends passed)" >&2
    grep -nE 'tests passed|backends passed|FAIL|Error' "$log" | tail -10 >&2
    return 1
  fi
}

arm_pp32() {
  arm prof_pp32 env $PROF GGML_GAUDI_PROFILE="$OUT/h435_pp32.${REV}.csv" \
    ./llama-bench -m "$M27" -p 32 -n 0 -ngl 99 -nkvo 1 -r 1 -lm dio -v
}

arm_tg16() {
  arm prof_tg16 env $PROF GGML_GAUDI_PROFILE="$OUT/h435_tg16.${REV}.csv" \
    ./llama-bench -m "$M27" -p 0 -n 16 -ngl 99 -nkvo 1 -r 1 -lm dio -v
}

arm_pp32_nkvo0() {
  arm prof_pp32_nkvo0 env $CLAIM $PROF \
    GGML_GAUDI_PROFILE="$OUT/h435_pp32_nkvo0.${REV}.csv" \
    ./llama-bench -m "$M27" -p 32 -n 0 -ngl 99 -nkvo 0 -r 1 -lm dio -v
}

case "${1:-}" in
  ops)            arm_ops ;;
  prof_pp32)      arm_pp32 ;;
  prof_tg16)      arm_tg16 ;;
  prof_pp32_nkvo0) arm_pp32_nkvo0 ;;
  all)
    echo "!! 'all' loads the 27B three times in one container -- the plan forbids it"
    echo "!! (one 27B load per container). Run the arms as separate invocations."
    exit 2 ;;
  *) echo "usage: $0 {ops|prof_pp32|prof_tg16|prof_pp32_nkvo0}" >&2; exit 2 ;;
esac
