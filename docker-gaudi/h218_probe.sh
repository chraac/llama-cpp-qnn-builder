#!/bin/bash
# h218 — fill the 1B decode table's missing tg128 cell for three carriers,
# with a same-container tg16 anchor.
#
# Six arms, one per (carrier x cell). Every arm is a fresh 1B load (0.8-1.3 GiB
# on a 14 GB host), so all six fit one container; no 27B is loaded here.
#
#   <carrier>_tg16  : llama-bench -p 32 -n 16   -> the anchor row (pp32 + tg16)
#   <carrier>_tg128 : llama-bench -p 0 -n 128   -> the missing long-decode cell
#
# llama-bench sizes n_ctx from -p/-n, so the long arm MUST be `-p 0 -n 128`.
# Both cells: -ngl 99 -nkvo 0 -lm dio -r 3.
#
# Bars (other sessions, tg16 anchors only): Q8_0 h158 tg16 109.57, Q4_K_M h158
# tg16 101.59, Q4_0 h153 tg16 ~110.5. (The h158 row's "886.33 / 805.28" are
# pp32, not tg16 — an earlier handover draft mislabelled them.) A tg16 anchor
# outside its band is "the anchor moved at this tip", not a regression.
# tg128 ~ tg16 is expected (the 27B was flat).
#
# The claims MUST be set: `-nkvo 0` makes the recurrent cache device-resident
# and the scheduler aborts at graph reserve (exit 134) unless GAUDI supports
# SCALE (GGML_GAUDI_CLAIM_EXTRA) or the GDN block (GGML_GAUDI_CLAIM_DELTA).
# An empty value is an unset knob from compose, NOT on -- so they are hard-set.
#
# Usage:  ./h218_probe.sh all
#         ./h218_probe.sh q8_0_tg16|q8_0_tg128|q4_0_tg16|q4_0_tg128|q4km_tg16|q4km_tg128
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"

M_Q8_0=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M_Q4_0=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
M_Q4KM=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf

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

arm() { # $1 unique label, $2 carrier model, rest the size args
  name=$1
  model=$2
  shift 2
  # claims are hard-set (never inherited); an empty value aborts exit 134
  log="$OUT/h218_${name}.${REV}.log"
  echo "=== arm $name (rev $REV) ==="
  env $CLAIM_ENV ./llama-bench -m "$model" "$@" -ngl 99 -nkvo 0 -lm dio -r 3 \
      2>&1 | tee "$log"
  st=${PIPESTATUS[0]}
  attest "$log" || { echo "=== arm $name exit $st, NOT ATTESTED ==="; return 1; }
  echo "=== arm $name exit $st, attested ==="
  grep -E '^\|' "$log" || true
  return 0
}

run_arm() {
  case "$1" in
    q8_0_tg16)  arm q8_0_tg16  "$M_Q8_0" -p 32 -n 16  ;;
    q8_0_tg128) arm q8_0_tg128 "$M_Q8_0" -p 0  -n 128 ;;
    q4_0_tg16)  arm q4_0_tg16  "$M_Q4_0" -p 32 -n 16  ;;
    q4_0_tg128) arm q4_0_tg128 "$M_Q4_0" -p 0  -n 128 ;;
    q4km_tg16)  arm q4km_tg16  "$M_Q4KM" -p 32 -n 16  ;;
    q4km_tg128) arm q4km_tg128 "$M_Q4KM" -p 0  -n 128 ;;
    *) echo "unknown arm $1" >&2; return 2 ;;
  esac
}

case "${1:-}" in
  all)
    rc=0
    for a in q8_0_tg16 q8_0_tg128 q4_0_tg16 q4_0_tg128 q4km_tg16 q4km_tg128; do
      run_arm "$a" || rc=1
    done
    echo "=== h218 all done (rc $rc) ==="
    exit $rc
    ;;
  q8_0_tg16|q8_0_tg128|q4_0_tg16|q4_0_tg128|q4km_tg16|q4km_tg128)
    run_arm "$1"
    ;;
  *)
    echo "usage: $0 all|q8_0_tg16|q8_0_tg128|q4_0_tg16|q4_0_tg128|q4km_tg16|q4km_tg128"
    exit 1
    ;;
esac
