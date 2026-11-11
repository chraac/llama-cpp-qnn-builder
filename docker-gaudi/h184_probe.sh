#!/bin/bash
# h184 probe — the DEFERRED card driver for a TPC Q4_0 GEMM tile (h184 worker B).
#
# This script is NOT run in the h184 session: no ELF exists yet.  It is the
# card pair a follow-up plan owns once the tile kernel and its repack land.
# Item 0 of that plan is the card-free gate this round measured:
#   0 VLM / <= 40 VRF / 0 SLM / slot time <= 3.115 s (candidate) or <= 2.68 s.
#
# The arm under test is a 27B Q4_0 pp512 forward with the tile kernel selected
# inline (GGML_GAUDI_Q4_GEMM_TILE=1); the shipped arm runs the SAME container
# with the knob unset, so the pair shares one binary and one model load budget.
#
# Pre-registered oracles (all three must hold on the candidate arm):
#   text   greedy 16-token generation hashes to f5aecf77db9be5c5338c5d69f6564393
#   count  every MUL_MAT op reaches the tile: 532 launch-trace entries / 532
#   perf   pp512 t/s on >= pp512 t/s off by the plan's bar, -nkvo 0 both arms
#
# Load accounting: ONE container per pair, TWO 27B loads (shipped then tile, or
# tile then shipped), + one prefill-only trace run for the oracles.  The card
# host has 14 GB RAM and the 27B is 14.63 GiB: never more than two loads in one
# container.
#
# Usage (inside the container, exactly like h180_probe.sh):
#   h184_probe.sh pp512a [kernel]   shipped, then tile
#   h184_probe.sh pp512b [kernel]   tile, then shipped (reversed order)
#   h184_probe.sh text   [kernel]   text oracle + MUL_MAT count (prefill-only)
# <kernel> defaults to ggml_gemm_q4_0_tile; quote the pair rows, never a pooled
# cross-container percentage.
#
# Traps:
#  - -nkvo 0 is the claim regime (h179/h180): the tile is measured there, not
#    under the -nkvo 1 process-layout lottery.
#  - llama-bench suppresses INFO, so the count oracle needs llama-cli -v with
#    Q8_TRACE=1 (the launch trace).  The bench rows are the perf numbers.
#  - the 27B needs -c 512 for llama-cli.
#  - both claim knobs are mandatory or the delta tower falls back to the CPU;
#    the tile knob is set inline, so no compose allowlist change is needed.
#  - text oracle: hash only the generation.  llama-cli prints a model-load
#    spinner, a banner whose build line changes per build, and a prompt timing
#    line, all of which vary run to run.
set -u

OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
M27=models/Qwen3.8-27B-q4.gguf
KERNEL=${2:-ggml_gemm_q4_0_tile}
TILE_ENV="GGML_GAUDI_Q4_GEMM_TILE=1"
CLAIM_ENV="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1"
ORACLE_TEXT=f5aecf77db9be5c5338c5d69f6564393
MUL_MAT_OPS=532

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

bench512() { # $1 unique label, $2 empty or "$TILE_ENV" -- the pp512 forward
  local label=$1 envs=$2
  echo "=== arm $label ==="
  env $CLAIM_ENV $envs ./llama-bench -m "$M27" -p 512 -n 0 -ngl 99 -nkvo 0 \
      -r 3 -lm dio 2>&1 | tee "$OUT/h184_${label}.${REV}.log"
  echo "=== arm $label exit $? ==="
}

textk() { # greedy text oracle + the MUL_MAT dispatch count; prefill only
  local raw="$OUT/h184_text.${REV}.raw" log="$OUT/h184_text.${REV}.log"
  echo "=== arm text ($KERNEL) ==="
  # -n 0 prefills the prompt and generates nothing: one forward, no decode
  # passes, so the MUL_MAT launch count is the pp512 graph's own count.
  env $CLAIM_ENV $TILE_ENV GGML_GAUDI_Q8_TRACE=1 \
    ./llama-cli -m "$M27" -c 512 -p France -n 0 \
    -ngl 99 -nkvo 0 -st --temp 0 -v > "$raw" 2> "$log"
  echo "=== arm text exit $? ==="
  attest "$log" || { echo "text: FAIL (not on the Gaudi2)"; return 1; }

  local gen hash
  gen=$(grep -v -e '^Loading model\.\.\.' -e '^\[ Prompt:' -e '^build *:' "$raw")
  if [ -z "$gen" ]; then
    echo "text: FAIL (empty generation; refusing to hash nothing)"
    return 1
  fi
  hash=$(printf '%s' "$gen" | md5sum | cut -d' ' -f1)
  echo "text: md5=$hash (oracle $ORACLE_TEXT)"
  [ "$hash" = "$ORACLE_TEXT" ] || { echo "text: FAIL (text oracle)"; return 1; }

  local n
  n=$(grep -c "launch trace: ${KERNEL} entry" "$log" || true)
  echo "MUL_MAT: ${n}/${MUL_MAT_OPS} launches reached ${KERNEL}"
  [ "$n" -eq "$MUL_MAT_OPS" ] || { echo "text: FAIL (MUL_MAT count)"; return 1; }
  echo "text: PASS"
}

case "${1:-}" in
  pp512a) bench512 a_shipped ""; bench512 a_tile "$TILE_ENV" ;;
  pp512b) bench512 b_tile "$TILE_ENV"; bench512 b_shipped "" ;;
  text)   textk ;;
  *)
    echo "usage: $0 pp512a|pp512b|text [kernel]"
    echo "  kernel defaults to $KERNEL"
    exit 1
    ;;
esac
