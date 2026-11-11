#!/bin/bash
# h173 probe arms — the GDN row-block curve below 4 (blocks 1 and 2), in both
# the 2-row old-lowering (rbN) and the 4-row x2 (x2q_rbN) forms, against the
# shipped 4-block x2 composition.
#
# Item 0 (card-free, PASS, single-file tpc-clang gate, rev-agnostic):
#   body                     VRF IRF SLM VLM  row loop
#   shipped (control)         32  31   0   0   136 cw / 4-row, 68 cw/pair
#   gated_delta_net_f32_rb2   26  26   0   0   102 cw / 2-row, 102 cw/pair
#   gated_delta_net_f32_rb1   26  26   0   0   102 cw / 2-row, 102 cw/pair
#   gdn_red_x2q_rb2           32  31   0   0   136 cw / 4-row, 68 cw/pair
#   gdn_red_x2q_rb1           32  31   0   0   136 cw / 4-row, 68 cw/pair
#   gdn_red_x2q8r (DROP)      41  31   0 3328  VLM spill -> not admitted
# The seam (gaudi-ops.cpp) maps rb2/x2q_rb2 -> 2, rb1/x2q_rb1 -> 1, x2q8r -> 4;
# the unset/empty default stays 4 and the shipped name stays 4.
#
# Every arm is ONE container invocation; no arm loads the 27B more than twice
# (the card host has 14 GB; the 27B is 14.63 GiB).
#
#   free   : MUL_MAT op gate (no model) — the shipped-arm op check
#   textA  : 27B greedy text, shipped -> rb2               (2 loads)
#   textB  : 27B greedy text, rb1 -> x2q_rb2               (2 loads)
#   textC  : 27B greedy text, x2q_rb1 -> shipped           (2 loads, reversed)
#   pp32a  : 27B pp32 shipped -> rb2                       (2 loads)
#   pp32b  : 27B pp32 rb2 -> shipped                       (2 loads, reversed)
#   pp32c  : 27B pp32 shipped -> rb1                       (2 loads)
#   pp32d  : 27B pp32 rb1 -> shipped                       (2 loads, reversed)
#   pp32e  : 27B pp32 shipped -> x2q_rb2                   (2 loads)
#   pp32f  : 27B pp32 x2q_rb2 -> shipped                   (2 loads, reversed)
#   pp32g  : 27B pp32 shipped -> x2q_rb1                   (2 loads)
#   pp32h  : 27B pp32 x2q_rb1 -> shipped                   (2 loads, reversed)
#   pp512a : 27B pp512 shipped -> WINNER                   (2 loads)
#   pp512b : 27B pp512 WINNER -> shipped                   (2 loads, reversed)
#   oracle : 27B D4_Q4_CHECK oracle                        (1 load)
#
# WINNER selects the pp512 candidate (default rb2; set WINNER=<kernel> or pass
# it as the second argument after the arm). Bar: pooled pp32 >= +0.5 % against
# the shipped 4-block composition; kill < +0.2 %.
#
# GGML_GAUDI_GDN_BLOCK must stay UNSET (its default is off; gdn_block_on() is
# true only for the literal "1", and an armed block would replace the launch).
# GGML_GAUDI_GDN_KERNEL is set inline here, so it needs no compose allowlist.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
M27=models/Qwen3.8-27B-q4.gguf
SHIPPED=ggml_gated_delta_net_f32
RB2=ggml_gated_delta_net_f32_rb2
RB1=ggml_gated_delta_net_f32_rb1
X2Q2=ggml_gdn_red_x2q_rb2
X2Q1=ggml_gdn_red_x2q_rb1
WINNER=${2:-${WINNER:-$RB2}}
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
  "$@" 2>&1 | tee "$OUT/h173_${name}.${REV}.log"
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
  local label=$1 kern=$2 raw="$OUT/h173_${1}.${REV}.raw" log="$OUT/h173_${1}.${REV}.log"
  echo "=== arm $label ($kern) ==="
  env $CLAIM_ENV GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_GDN_KERNEL="$kern" \
    ./llama-cli -m "$M27" -c 512 -p "The capital of France is" -n 32 \
    -ngl 99 -nkvo -st --temp 0 -v > "$raw" 2> "$log"
  echo "=== arm $label exit $? ==="
  attest "$log" || { echo "$label: FAIL (not on the Gaudi2)"; return 1; }
  # generated text only: llama-cli writes a model-load spinner, a startup
  # banner whose `build : bNNNNN-<rev>` line changes per build, and a
  # "[ Prompt: ... ]" timing banner to stdout, and they vary run to run. Hash
  # the generation, not the harness.
  local gen
  gen=$(grep -v -e '^Loading model\.\.\.' -e '^\[ Prompt:' -e '^build *:' "$raw")
  if [ -z "$gen" ]; then
    echo "$label: FAIL (empty generation; refusing to hash nothing)"
    return 1
  fi
  printf '%s' "$gen" | md5sum | tee -a "$log"
  echo "$label: trace selected=$(grep -c "launch trace: ${kern} entry" "$log" || true)" \
       "shipped=$(grep -c "launch trace: ${SHIPPED} entry" "$log" || true)" \
       "rb2=$(grep -c "launch trace: ${RB2} entry" "$log" || true)" \
       "rb1=$(grep -c "launch trace: ${RB1} entry" "$log" || true)" \
       "x2q_rb2=$(grep -c "launch trace: ${X2Q2} entry" "$log" || true)" \
       "x2q_rb1=$(grep -c "launch trace: ${X2Q1} entry" "$log" || true)"
  echo "$label: PASS"
}

gate_oracle27() {
  local log="$OUT/h173_oracle27.${REV}.log"
  echo "=== arm oracle27 ==="
  env $D4_ENV ./llama-cli -m "$M27" -c 512 -p France -n 16 -ngl 99 -nkvo \
    -st --temp 0 > "$OUT/h173_oracle27.${REV}.out" 2> "$log"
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
  textA) textk a_shipped "$SHIPPED"; textk a_rb2 "$RB2" ;;
  textB) textk b_rb1 "$RB1";         textk b_x2q2 "$X2Q2" ;;
  textC) textk c_x2q1 "$X2Q1";       textk c_shipped "$SHIPPED" ;;
  pp32a) bench32 a_shipped "$SHIPPED"; bench32 a_rb2 "$RB2" ;;
  pp32b) bench32 b_rb2 "$RB2";         bench32 b_shipped "$SHIPPED" ;;
  pp32c) bench32 c_shipped "$SHIPPED"; bench32 c_rb1 "$RB1" ;;
  pp32d) bench32 d_rb1 "$RB1";         bench32 d_shipped "$SHIPPED" ;;
  pp32e) bench32 e_shipped "$SHIPPED"; bench32 e_x2q2 "$X2Q2" ;;
  pp32f) bench32 f_x2q2 "$X2Q2";       bench32 f_shipped "$SHIPPED" ;;
  pp32g) bench32 g_shipped "$SHIPPED"; bench32 g_x2q1 "$X2Q1" ;;
  pp32h) bench32 h_x2q1 "$X2Q1";       bench32 h_shipped "$SHIPPED" ;;
  pp512a) bench512 a_shipped "$SHIPPED"; bench512 a_winner "$WINNER" ;;
  pp512b) bench512 b_winner "$WINNER";   bench512 b_shipped "$SHIPPED" ;;
  oracle) gate_oracle27 ;;
  *)
    echo "usage: $0 free|textA|textB|textC|pp32a|pp32b|pp32c|pp32d|pp32e|pp32f|pp32g|pp32h|pp512a|pp512b|oracle [WINNER]"
    echo "  WINNER (pp512 arms) defaults to $RB2; admitted: $RB2 $RB1 $X2Q2 $X2Q1"
    exit 1
    ;;
esac
