#!/bin/bash
# h211 — the perf-table re-baseline at the round tip.
#
# Two arms, shipped default (claims on, GGML_GAUDI_ADD_BCAST unset, GDN_KERNEL
# unset), -nkvo 0, -r 3. Each arm is one container invocation and one 27B load
# (~14.6 GiB on a 14 GB host): two arms = the container's whole budget.
#
#   pp32tg16 : llama-bench -p 32 -n 16   -> one row carrying pp32 and tg16
#   pp512    : llama-bench -p 512 -n 0
#   tg128    : llama-bench -p 0 -n 128   -> the long-decode cell the table
#              lacked (one load; run as its own container, never with the pair)
#
# Bars: pp32 against 68.48 (h201 pair, 12dd84932) / 66.53 (h173, adafbd985);
# tg16 against 9.14 (h173); pp512 against 94.93 (h173). A mean inside the run's
# own +/- is "unchanged"; outside it, the row is corrected with this rev.
#
# The claims MUST be set: `-nkvo 0` makes the recurrent cache device-resident,
# and the scheduler aborts at graph reserve unless GAUDI supports SCALE, which
# needs `env_on("GGML_GAUDI_CLAIM_EXTRA")` (a non-empty value; an unset knob is
# an empty string from compose, NOT on) or the GDN block (ggml-gaudi.cpp:1105).
# The reference bars were all measured in this regime (h173/h201 drivers set
# the same pair). An empty-env run aborts with exit 134 before any row.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
M27=models/Qwen3.8-27B-q4.gguf
CLAIM_ENV="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1"

attest() { # $1 log -> 0 when a real Gaudi2 ran it
  if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$1"; then
    echo "  !! NO DEVICE ATTESTATION (no hlthunk launcher line)" >&2
    return 1
  fi
  if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
    echo "  !! RAN ON THE CPU MOCK -- not a Gaudi2 run" >&2
    return 1
  fi
  return 0
}

arm() { # $1 unique label, rest the command
  name=$1
  shift
  log="$OUT/h211_${name}.${REV}.log"
  echo "=== arm $name (rev $REV) ==="
  "$@" 2>&1 | tee "$log"
  st=${PIPESTATUS[0]}
  attest "$log" || { echo "=== arm $name exit $st, NOT ATTESTED ==="; return 1; }
  echo "=== arm $name exit $st, attested ==="
  grep -E '^\|' "$log" || true
  return 0
}

case "${1:-}" in
  pp32tg16)
    arm pp32tg16 env $CLAIM_ENV ./llama-bench -m "$M27" -p 32 -n 16 -ngl 99 -nkvo 0 -lm dio -r 3
    ;;
  pp512)
    arm pp512 env $CLAIM_ENV ./llama-bench -m "$M27" -p 512 -n 0 -ngl 99 -nkvo 0 -lm dio -r 3
    ;;
  tg128)
    arm tg128 env $CLAIM_ENV ./llama-bench -m "$M27" -p 0 -n 128 -ngl 99 -nkvo 0 -lm dio -r 3
    ;;
  *)
    echo "usage: $0 pp32tg16|pp512|tg128"
    exit 1
    ;;
esac
