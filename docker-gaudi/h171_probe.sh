#!/bin/bash
# h171 probe arms — the GDN row-block count (rb4 / rb16) vs the shipped body.
#
# Item 0 (card-free, PASS, rev-agnostic single-file compile):
#   shipped 26 VRF / 26 IRF / 0 SLM / 0 VLM   row-pair loop 113 tpcasm lines
#   rb4     26 / 26 / 0 / 0                   same loop body, only the
#   rb16    26 / 26 / 0 / 0                   preheader block constants differ
# The seam (gaudi-ops.cpp) is default-inert: unset/empty -> hv * 8.
#
# Every arm is ONE container invocation; no arm loads the 27B more than twice
# (the card host has 14 GB; the 27B is 14.63 GiB).
#
#   free   : MUL_MAT op gate (no model) — the shipped-arm op check
#   textA  : 27B greedy text, shipped -> rb4          (2 loads)  correctness
#   textB  : 27B greedy text, rb16 -> shipped         (2 loads)  reversed control
#   pp32a  : 27B pp32 shipped -> rb4                  (2 loads)
#   pp32b  : 27B pp32 rb4 -> shipped                  (2 loads)  reversed
#   pp32c  : 27B pp32 shipped -> rb16                 (2 loads)
#   pp32d  : 27B pp32 rb16 -> shipped                 (2 loads)  reversed
#   oracle : 27B D4_Q4_CHECK oracle                   (1 load)
#
# Bar: pooled pp32 >= +0.5 % against the shipped 8; kill < +0.2 %.
# The shipped default stays the default until the gate passes.
#
# GGML_GAUDI_GDN_BLOCK must stay UNSET (its default is off; gdn_block_on() is
# true only for the literal "1", and an armed block would replace the launch).
# GGML_GAUDI_GDN_KERNEL is set inline here, so it needs no compose allowlist;
# both GDN_BLOCK and GDN_KERNEL are listed in docker-compose-run.yml anyway.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
M27=models/Qwen3.8-27B-q4.gguf
SHIPPED=ggml_gated_delta_net_f32
RB4=ggml_gated_delta_net_f32_rb4
RB16=ggml_gated_delta_net_f32_rb16
X2Q=ggml_gdn_red_x2q
X2Q4=ggml_gdn_red_x2q_rb4
CLAIM_ENV="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1"
D4_ENV="GGML_GAUDI_D4_Q4_CHECK=1 GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1"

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

# unique per-container labels: a bare "shipped" label would be overwritten by
# the next container (the h167 rev-arm collision).
arm() {
  name=$1
  shift
  echo "=== arm $name ==="
  "$@" 2>&1 | tee "$OUT/h171_${name}.${REV}.log"
  st=${PIPESTATUS[0]}
  echo "=== arm $name exit $st ==="
  return 0
}

bench32() { # $1 unique label, $2 kernel name
  arm "$1" env $CLAIM_ENV GGML_GAUDI_GDN_KERNEL="$2" \
    ./llama-bench -m "$M27" -p 32 -n 0 -ngl 99 -nkvo 0 -r 3 -lm dio
}

bench512() { # $1 unique label, $2 kernel name -- the ship's prefill direction
  arm "$1" env $CLAIM_ENV GGML_GAUDI_GDN_KERNEL="$2" \
    ./llama-bench -m "$M27" -p 512 -n 0 -ngl 99 -nkvo 0 -r 3 -lm dio
}

textk() { # $1 unique label, $2 kernel name -- greedy text + engagement trace
  local label=$1 kern=$2 raw="$OUT/h171_${1}.${REV}.raw" log="$OUT/h171_${1}.${REV}.log"
  echo "=== arm $label ($kern) ==="
  env $CLAIM_ENV GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_GDN_KERNEL="$kern" \
    ./llama-cli -m "$M27" -c 512 -p "The capital of France is" -n 32 \
    -ngl 99 -nkvo -st --temp 0 -v > "$raw" 2> "$log"
  echo "=== arm $label exit $? ==="
  attest "$log" || { echo "$label: FAIL (not on the Gaudi2)"; return 1; }
  # generated text only: llama-cli writes a model-load spinner, a startup
  # banner whose `build : bNNNNN-<rev>` line changes per build, and a
  # "[ Prompt: ... ]" timing banner to stdout, and they vary run to run. Hashing
  # them compares the harness, not the generation -- that is exactly how this
  # arm's first run produced two different hashes for bit-identical text.
  local gen
  gen=$(grep -v -e '^Loading model\.\.\.' -e '^\[ Prompt:' -e '^build *:' "$raw")
  if [ -z "$gen" ]; then
    echo "$label: FAIL (empty generation; refusing to hash nothing)"
    return 1
  fi
  printf '%s' "$gen" | md5sum | tee -a "$log"
  echo "$label: trace selected=$(grep -c "launch trace: ${kern} entry" "$log" || true)" \
       "shipped=$(grep -c "launch trace: ${SHIPPED} entry" "$log" || true)" \
       "rb4=$(grep -c "launch trace: ${RB4} entry" "$log" || true)" \
       "rb16=$(grep -c "launch trace: ${RB16} entry" "$log" || true)"
  echo "$label: PASS"
}

gate_oracle27() {
  local log="$OUT/h171_oracle27.${REV}.log"
  echo "=== arm oracle27 ==="
  env $D4_ENV ./llama-cli -m "$M27" -c 512 -p France -n 16 -ngl 99 -nkvo \
    -st --temp 0 > "$OUT/h171_oracle27.${REV}.out" 2> "$log"
  echo "=== arm oracle27 exit $? ==="
  attest "$log" || { echo "oracle27: FAIL (not on the Gaudi2)"; return 1; }
  local lines bad
  lines=$(grep -c '\[gaudi-d4chk\]' "$log" || true)
  bad=$(grep -oE 'bad [0-9]+' "$log" | awk '{s += $2} END {print s + 0}')
  echo "oracle27: d4chk lines $lines, nonzero-bad fields $bad"
  [ "$lines" -eq 0 ] && { echo "oracle27: FAIL (check never engaged)"; return 1; }
  [ "$bad" -ne 0 ] && { echo "oracle27: FAIL (fused != single on $bad fields)"; return 1; }
  echo "oracle27: PASS"
}

case "${1:-}" in
  free)  arm mulmat ./test-backend-ops -o MUL_MAT ;;
  textA) textk a_shipped "$SHIPPED"; textk a_rb4 "$RB4" ;;
  textB) textk b_rb16 "$RB16";     textk b_shipped "$SHIPPED" ;;
  pp32a) bench32 a_shipped "$SHIPPED"; bench32 a_rb4 "$RB4" ;;
  pp32b) bench32 b_rb4 "$RB4";         bench32 b_shipped "$SHIPPED" ;;
  pp32c) bench32 c_shipped "$SHIPPED"; bench32 c_rb16 "$RB16" ;;
  pp32d) bench32 d_rb16 "$RB16";       bench32 d_shipped "$SHIPPED" ;;
  textC) textk c_shipped "$SHIPPED"; textk c_x2q "$X2Q" ;;
  textD) textk d_shipped "$SHIPPED"; textk d_x2q4 "$X2Q4" ;;
  pp32e) bench32 e_shipped "$SHIPPED"; bench32 e_x2q "$X2Q" ;;
  pp32f) bench32 f_x2q "$X2Q";         bench32 f_shipped "$SHIPPED" ;;
  pp32g) bench32 g_shipped "$SHIPPED"; bench32 g_x2q4 "$X2Q4" ;;
  pp32h) bench32 h_x2q4 "$X2Q4";       bench32 h_shipped "$SHIPPED" ;;
  pp512a) bench512 a_shipped "$SHIPPED"; bench512 a_rb4 "$RB4" ;;
  pp512b) bench512 b_rb4 "$RB4";         bench512 b_shipped "$SHIPPED" ;;
  pp512c) bench512 c_shipped "$SHIPPED"; bench512 c_x2q "$X2Q" ;;
  pp512d) bench512 d_x2q "$X2Q";         bench512 d_shipped "$SHIPPED" ;;
  oracle) gate_oracle27 ;;
  *)
    echo "usage: $0 free|textA|textB|textC|textD|pp32a|pp32b|pp32c|pp32d|pp32e|pp32f|pp32g|pp32h|pp512a|pp512b|pp512c|pp512d|oracle"
    exit 1
    ;;
esac
