#!/bin/bash
# h180 probe arms — the GDN prefill per-token body at the SHIPPED block count.
#
# Two 2-block GDN bodies (both perf-only / wrong arithmetic, selected inline by
# GGML_GAUDI_GDN_KERNEL), against the shipped 2-block body in the same container:
#   ggml_gated_delta_net_f32_skel2     all row work removed (the floor)
#   ggml_gated_delta_net_f32_noflush2  shipped body, cache_invalidate/flush gone
#
# Item 0 (card-free, PASS, single-file tpc-clang gate, rev-agnostic):
#   body      VLM VRF SLM  item loop        row loop
#   skel2       0  12   0  261 cw (b 68)     7 cw / pair (1 mul + 1 store)
#   noflush2    0  32   0  543 cw (b 324)  136 cw / 4-row, 34 cw/pair
#   (shipped control, from the h173 record: row loop 136 cw / 4-row)
# Dead lens: both bodies keep the token loop and runtime-counter row loops
# (4 loop instructions each); the skel2 store value depends on j.
#
# Every arm is ONE container invocation; no arm loads the 27B more than twice
# (the card host has 14 GB; the 27B is 14.63 GiB).
#
#   trace-skel    : 27B llama-cli trace, shipped -> skel2      (2 loads)
#   trace-noflush : 27B llama-cli trace, shipped -> noflush2   (2 loads)
#   pp512a <body> : 27B pp512 shipped -> body  (forward)       (2 loads)
#   pp512b <body> : 27B pp512 body -> shipped  (reversed)      (2 loads)
#
# Run the pp512 pair for EACH body (the shipped arm is re-measured in every
# container), one container per pair:
#   h180_probe.sh pp512a ggml_gated_delta_net_f32_skel2
#   h180_probe.sh pp512b ggml_gated_delta_net_f32_skel2
#   h180_probe.sh pp512a ggml_gated_delta_net_f32_noflush2
#   h180_probe.sh pp512b ggml_gated_delta_net_f32_noflush2
# <body> defaults to skel2. Quote the pair rows, never a pooled cross-container
# percentage.
#
# Bar (from the plan): skeleton >= 15 % of pp512 (prediction) / < 5 % closes the
# lane; flushless >= 2 % to be a candidate. A slot win is not a time win.
#
# GGML_GAUDI_GDN_BLOCK must stay UNSET (an armed block would replace the
# launch). GGML_GAUDI_GDN_KERNEL is set inline here, so it needs no compose
# allowlist.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
M27=models/Qwen3.8-27B-q4.gguf
SHIPPED=ggml_gated_delta_net_f32
SKEL2=ggml_gated_delta_net_f32_skel2
NOFLUSH2=ggml_gated_delta_net_f32_noflush2
BODY=${2:-$SKEL2}
CLAIM_ENV="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1"

attest() { # $1 log -> 0 when a real Gaudi2 ran it, 1 for the mock / no line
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

tag_of() { # short, per-container-safe label fragment for a kernel name
  case "$1" in
    "$SHIPPED")  echo shipped ;;
    "$SKEL2")    echo skel2 ;;
    "$NOFLUSH2") echo noflush2 ;;
    *)           echo other ;;
  esac
}

# unique per-container labels: a bare "shipped" label would be overwritten by
# the next container (the h167 rev-arm collision).
arm() {
  name=$1
  shift
  echo "=== arm $name ==="
  "$@" 2>&1 | tee "$OUT/h180_${name}.${REV}.log"
  st=${PIPESTATUS[0]}
  echo "=== arm $name exit $st ==="
  return 0
}

bench512() { # $1 unique label, $2 kernel name -- the ship's prefill direction
  arm "$1" env $CLAIM_ENV GGML_GAUDI_GDN_KERNEL="$2" \
    ./llama-bench -m "$M27" -p 512 -n 0 -ngl 99 -nkvo 0 -r 3 -lm dio
}

textk() { # $1 unique label, $2 kernel name -- greedy text + engagement trace
  local label=$1 kern=$2 raw="$OUT/h180_${1}.${REV}.raw" log="$OUT/h180_${1}.${REV}.log"
  echo "=== arm $label ($kern) ==="
  env $CLAIM_ENV GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_GDN_KERNEL="$kern" \
    ./llama-cli -m "$M27" -c 512 -p France -n 16 \
    -ngl 99 -nkvo -st --temp 0 -v > "$raw" 2> "$log"
  echo "=== arm $label exit $? ==="
  attest "$log" || { echo "$label: FAIL (not on the Gaudi2)"; return 1; }
  # generated text only: llama-cli writes a model-load spinner, a startup
  # banner whose `build : bNNNNN-<rev>` line changes per build, and a
  # "[ Prompt: ... ]" timing banner to stdout, and they vary run to run. Hash
  # the generation, not the harness.
  local gen sel shp
  gen=$(grep -v -e '^Loading model\.\.\.' -e '^\[ Prompt:' -e '^build *:' "$raw")
  if [ -z "$gen" ]; then
    echo "$label: FAIL (empty generation; refusing to hash nothing)"
    return 1
  fi
  printf '%s' "$gen" | md5sum | tee -a "$log"
  sel=$(grep -c "launch trace: ${kern} entry" "$log" || true)
  shp=$(grep -c "launch trace: ${SHIPPED} entry" "$log" || true)
  echo "$label: trace selected=$sel shipped=$shp"
  # engagement gate: the selected body ran; the shipped body did not. The
  # shipped mirror arm counts the same kernel twice, so its shipped==0 check
  # does not apply.
  [ "$sel" -gt 0 ] || { echo "$label: FAIL (selected body never engaged)"; return 1; }
  if [ "$kern" != "$SHIPPED" ]; then
    [ "$shp" -eq 0 ] || { echo "$label: FAIL (shipped body also ran)"; return 1; }
  fi
  echo "$label: PASS"
}

case "${1:-}" in
  trace-skel)    textk s_shipped "$SHIPPED";  textk s_skel2 "$SKEL2" ;;
  trace-noflush) textk n_shipped "$SHIPPED";  textk n_noflush2 "$NOFLUSH2" ;;
  pp512a)
    case "$BODY" in
      "$SKEL2"|"$NOFLUSH2") ;;
      *) echo "pp512a: unknown body '$BODY' (want $SKEL2 or $NOFLUSH2)"; exit 1 ;;
    esac
    T=$(tag_of "$BODY")
    bench512 "a_shipped_${T}" "$SHIPPED"; bench512 "a_${T}" "$BODY" ;;
  pp512b)
    case "$BODY" in
      "$SKEL2"|"$NOFLUSH2") ;;
      *) echo "pp512b: unknown body '$BODY' (want $SKEL2 or $NOFLUSH2)"; exit 1 ;;
    esac
    T=$(tag_of "$BODY")
    bench512 "b_${T}" "$BODY"; bench512 "b_shipped_${T}" "$SHIPPED" ;;
  *)
    echo "usage: $0 trace-skel|trace-noflush|pp512a|pp512b [body]"
    echo "  body (pp512 arms) defaults to $SKEL2; admitted: $SKEL2 $NOFLUSH2"
    exit 1
    ;;
esac
