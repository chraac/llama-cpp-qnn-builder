#!/bin/bash
# h394 -- the 1B Q4_K_M tg16 bisect. One knob per arm, every arm re-measured in
# the same container against the shipped cell of the same invocation window.
#
#   arm shipped     : no override (compose forwards every unlisted knob as "").
#   arm cpyoff      : GGML_GAUDI_CPY_PACKED=0   (DEFAULT ON; literal 0 = OFF).
#   arm d4q4off     : GGML_GAUDI_D4_Q4=0        (DEFAULT ON; literal 0 = OFF).
#   arm q4knatural  : GGML_GAUDI_Q4_KERNEL=     (empty => shipped natural body;
#                                                 UNSET would select blk128, but
#                                                 compose can never send unset).
#
# Invocation: llama-bench -p 32 -n 16 -ngl 99 -nkvo 1 -r 3 -lm dio.
# `-nkvo 1` keeps the KV cache on the host, so no GDN claims are needed and this
# regime is NOT h387's `-nkvo 0` 104.11 cell -- the deltas below are against
# THIS window's shipped cell (plan gate: the comparator is re-measured).
#
# A MOCK line voids the run; every arm must carry the hlthunk attestation.
#
# Usage:  ./h394_probe.sh shipped|cpyoff|d4q4off|q4knatural
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"

M_Q4KM=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf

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

bench() { # $1 arm label, remaining args: VAR=VAL overrides (may be empty)
  label=$1; shift
  log="$OUT/h394_${label}.${REV}.log"
  echo "=== arm $label (rev $REV) overrides: [$*] ==="
  # shellcheck disable=SC2086
  env "$@" ./llama-bench -m "$M_Q4KM" -p 32 -n 16 -ngl 99 -nkvo 1 \
      -lm dio -r 3 2>&1 | tee "$log"
  st=${PIPESTATUS[0]}
  attest "$log" || { echo "=== arm $label exit $st, NOT ATTESTED ==="; return 1; }
  echo "=== arm $label exit $st, attested ==="
  grep -E '^\|' "$log" || { echo "  !! NO TABLE ROWS" >&2; return 1; }
  return 0
}

run_arm() {
  case "$1" in
    shipped)     bench shipped ;;
    cpyoff)      bench cpyoff    GGML_GAUDI_CPY_PACKED=0 ;;
    d4q4off)     bench d4q4off   GGML_GAUDI_D4_Q4=0 ;;
    q4knatural)  bench q4knatural GGML_GAUDI_Q4_KERNEL= ;;
    *) echo "usage: $0 shipped|cpyoff|d4q4off|q4knatural" >&2; exit 2 ;;
  esac
}

run_arm "${1:-}"
