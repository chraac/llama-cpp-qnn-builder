#!/bin/bash
# h387 -- campaign D, the run: three 1B cells on the warm tree, then the 27B
# bisect cell on build_gaudi_h387/.  h386 (the gate) is the sheet; this is the
# only model lane of the round.
#
#   <arm> 1b      : warm tree (build_rev.txt 27c28b6d7), three 1B models,
#                   ONE load each, both cells from each (-p 32 -n 16).
#   <arm> bisect  : bisect tree (build_rev.txt f0a01ae2c), the 27B, ONE load.
#
# Invocation, identical to the sheet and to h218/h362 (claims hard-set):
#   env GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1 \
#     ./llama-bench -m models/<m>.gguf -p 32 -n 16 -ngl 99 -nkvo 0 -lm dio -r 3
#
# The claims MUST be set: `-nkvo 0` makes the recurrent cache device-resident
# and the scheduler aborts at graph reserve (exit 134) unless SCALE is claimed
# via GGML_GAUDI_CLAIM_EXTRA or the GDN block via GGML_GAUDI_CLAIM_DELTA.  An
# unset knob is an EMPTY string from compose; `env_on("0")` is ON, so hard-set
# `=1` and never rely on inheritance.
#
# The bisect tree IS the rev: each arm asserts build_rev.txt before it reads a
# number (a wrong tree is a discarded run, not a data point).  A MOCK line
# voids the run -- every arm must carry the hlthunk attestation.
#
# Usage:  ./h387_probe.sh 1b
#         ./h387_probe.sh bisect
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"

M_Q8_0=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M_Q4_0=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
M_Q4KM=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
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
  if grep -q '^alloc failed' "$1"; then
    echo "  !! DEVICE ALLOC FAILED" >&2
    return 1
  fi
  return 0
}

expect_rev() { # $1 expected rev -> 0 when the tree is the intended one
  if [ "$REV" != "$1" ]; then
    echo "  !! WRONG TREE: build_rev.txt is $REV, this arm requires $1" >&2
    return 1
  fi
  return 0
}

bench() { # $1 unique cell label, $2 model
  name=$1
  model=$2
  log="$OUT/h387_${name}.${REV}.log"
  echo "=== cell $name (rev $REV) model $model ==="
  # shellcheck disable=SC2086
  env $CLAIM_ENV ./llama-bench -m "$model" -p 32 -n 16 -ngl 99 -nkvo 0 \
      -lm dio -r 3 2>&1 | tee "$log"
  st=${PIPESTATUS[0]}
  attest "$log" || { echo "=== cell $name exit $st, NOT ATTESTED ==="; return 1; }
  echo "=== cell $name exit $st, attested ==="
  grep -E '^\|' "$log" || { echo "  !! NO TABLE ROWS" >&2; return 1; }
  return 0
}

run_arm() {
  case "$1" in
    1b)
      expect_rev 27c28b6d7 || exit 3
      rc=0
      bench 1b_q8_0 "$M_Q8_0" || rc=1
      bench 1b_q4_0 "$M_Q4_0" || rc=1
      bench 1b_q4km "$M_Q4KM" || rc=1
      echo "=== h387 1b done (rc $rc) ==="
      exit $rc
      ;;
    bisect)
      expect_rev f0a01ae2c || exit 3
      bench 27b_bisect "$M27"
      ;;
    *) echo "usage: $0 1b|bisect" >&2; exit 2 ;;
  esac
}

run_arm "${1:-}"
