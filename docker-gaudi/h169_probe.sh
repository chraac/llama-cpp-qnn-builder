#!/bin/bash
# h169 probe arms — the standing gate on the round's final binary (NO build).
#
# Companion to the read-only reachability + defaults audit in
# plans/llama.cpp/gaudi/plans/h169-defaults-reachability-audit-handover.md.
# Every arm is ONE container invocation; no arm loads the 27B more than twice.
#
#   smoke    : the dispatch-table canary (must print the hlthunk attestation)
#   mulmat   : the MUL_MAT oracle (bar 532/532)
#   oracle27 : 27B D4_Q4_CHECK oracle, 0 bad fields            [1 x 27B load]
#   text1b   : 1B greedy text, non-empty + hash                [0 x 27B load]
#   det      : p1_race.sh 8 runs x 64 tokens, hash not sha256("")
#   gdn27    : 27B Q8_TRACE proof that the SHIPPED GDN body runs [1 x 27B load]
#   gate27   : oracle27 + gdn27 in one container               [2 x 27B loads]
#   gate     : smoke + mulmat + text1b + det (no 27B)
#
# The GDN default check asserts the shipped body, not the h164 loser:
#   GGML_GAUDI_GDN_KERNEL is EMPTY by default (gaudi-ops.cpp:3120 ->
#   "ggml_gated_delta_net_f32"); h164's daddr arm lost -0.169 % pp32. The trace
#   must print >= 1 "launch trace: ggml_gated_delta_net_f32 entry" and 0
#   "..._f32_daddr entry" lines. h164's shipped control count was 1488.
#   h175 extends the same zero-check to the h170/h171 probe bodies
#   (ggml_gated_delta_net_f32_rb*, ggml_gdn_red_*, ggml_gated_delta_net_f32_uj8)
#   and to the h167 ablations.
#   -v is required: llama-bench / non-verbose llama-cli filters INFO logs.
#
# Every knob this script sets is forwarded by a compose block: D4_Q4_CHECK,
# CLAIM_EXTRA and CLAIM_DELTA in BOTH, Q8_TRACE in gaudi-device only (so this
# script is a `-- host` gate). Nothing here relies on an unlisted --env (the
# h169 item-0 failure mode).
#
# The claim env on gdn27 is REQUIRED, not incidental. ggml-gaudi.cpp:1554
# rejects GGML_OP_GATED_DELTA_NET from supports_op unless CLAIM_DELTA (or
# CLAIM_EXTRA, or GDN_BLOCK) is on; without it the tower runs on the CPU and
# the trace is vacuously zero. h169's first gdn27 run proved this: 68 238
# launch traces, zero gated_delta_net of any kind, 8.3 t/s (CPU tower).
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
M27=models/Qwen3.8-27B-q4.gguf
M1Q8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
SHIPPED=ggml_gated_delta_net_f32
DADDR=ggml_gated_delta_net_f32_daddr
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

arm() { # raw command, tee'd, exit recorded (never aborts the case arm)
  name=$1
  shift
  echo "=== arm $name ==="
  "$@" 2>&1 | tee "$OUT/h169_${name}.${REV}.log"
  st=${PIPESTATUS[0]}
  echo "=== arm $name exit $st ==="
  return "$st"
}

gate_oracle27() {
  local log="$OUT/h169_oracle27.${REV}.log"
  echo "=== arm oracle27 ==="
  env $D4_ENV ./llama-cli -m "$M27" -c 512 -p France -n 16 -ngl 99 -nkvo \
    -st --temp 0 > "$OUT/h169_oracle27.${REV}.out" 2> "$log"
  echo "=== arm oracle27 exit $? ==="
  attest "$log" || { echo "oracle27: FAIL (not on the Gaudi2)"; return 1; }
  local lines bad
  lines=$(grep -c '\[gaudi-d4chk\]' "$log" || true)
  bad=$(grep -oE 'bad [0-9]+' "$log" | awk '{s += $2} END {print s + 0}')
  echo "oracle27: d4chk lines $lines, nonzero-bad fields $bad"
  if [ "$lines" -eq 0 ]; then
    echo "oracle27: FAIL (no [gaudi-d4chk] line -- the check never engaged)"
    return 1
  fi
  if [ "$bad" -ne 0 ]; then
    echo "oracle27: FAIL (fused != single on $bad fields)"
    return 1
  fi
  echo "oracle27: PASS"
}

gate_text1b() {
  local raw="$OUT/h169_text1b.${REV}.raw" log="$OUT/h169_text1b.${REV}.log"
  echo "=== arm text1b ==="
  ./llama-cli -m "$M1Q8" -c 512 -p France -n 16 -ngl 99 -st --temp 0 \
    > "$raw" 2> "$log"
  echo "=== arm text1b exit $? ==="
  attest "$log" || { echo "text1b: FAIL (not on the Gaudi2)"; return 1; }
  # generated text only: llama-cli appends a "[ Prompt: ... ]" timing banner
  local gen
  gen=$(grep -v '^\[ Prompt:' "$raw")
  if [ -z "$gen" ]; then
    echo "text1b: FAIL (empty generation; refusing to hash nothing)"
    return 1
  fi
  printf '%s' "$gen" | md5sum | tee -a "$log"
  echo "text1b: PASS"
}

gate_det() {
  local log="$OUT/h169_det.${REV}.log"
  echo "=== arm det ==="
  env P1_MODEL="$M1Q8" P1_RUNS=8 P1_TOK=64 ./p1_race.sh -c 512 2>&1 | tee "$log"
  local st=${PIPESTATUS[0]}
  echo "=== arm det exit $st ==="
  if [ "$st" -ne 0 ]; then
    echo "det: FAIL (p1_race.sh exit $st)"
    return 1
  fi
  if grep -q 'e3b0c442' "$log"; then
    echo "det: FAIL (sha256 of empty input reached the hash)"
    return 1
  fi
  grep -q 'determinism: OK (8/8' "$log" || { echo "det: FAIL (not 8/8)"; return 1; }
  echo "det: PASS"
}

gate_gdn27() {
  local log="$OUT/h169_gdn27.${REV}.log"
  echo "=== arm gdn27 ==="
  env GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_Q8_TRACE=1 \
    ./llama-cli -m "$M27" -c 512 -p France -n 16 \
    -ngl 99 -nkvo -st --temp 0 -v > "$OUT/h169_gdn27.${REV}.out" 2> "$log"
  echo "=== arm gdn27 exit $? ==="
  attest "$log" || { echo "gdn27: FAIL (not on the Gaudi2)"; return 1; }
  local shipped daddr
  shipped=$(grep -c "launch trace: ${SHIPPED} entry" "$log" || true)
  daddr=$(grep -c "launch trace: ${DADDR} entry" "$log" || true)
  echo "gdn27: ${SHIPPED}=${shipped}  ${DADDR}=${daddr} (h164 control 1488 / 0)"
  if [ "$shipped" -lt 1 ]; then
    echo "gdn27: FAIL (the shipped GDN body never launched)"
    return 1
  fi
  if [ "$daddr" -ne 0 ]; then
    echo "gdn27: FAIL (the h164 losing daddr body is selected by default)"
    return 1
  fi
  # h167's ablation ELFs are probes, never defaults.
  local abl
  abl=$(grep -c "launch trace: ggml_gdn_abl" "$log" || true)
  echo "gdn27: ggml_gdn_abl*=${abl} (must be 0)"
  if [ "$abl" -ne 0 ]; then
    echo "gdn27: FAIL (an h167 ablation body is selected by default)"
    return 1
  fi
  # h170/h171 probe bodies are A/B controls, never defaults. The shipped
  # name is matched with its " entry" suffix above, so it does not satisfy
  # the _rb prefix; rb* covers rb1/rb2/rb4/rb16, gdn_red_ covers x2q and its
  # block-count variants, and uj8 is the h139 unroll body.
  local rb red uj8
  rb=$(grep -c "launch trace: ggml_gated_delta_net_f32_rb" "$log" || true)
  red=$(grep -c "launch trace: ggml_gdn_red_" "$log" || true)
  uj8=$(grep -c "launch trace: ggml_gated_delta_net_f32_uj8" "$log" || true)
  echo "gdn27: rb*=${rb}  gdn_red_*=${red}  uj8=${uj8} (all must be 0)"
  if [ "$rb" -ne 0 ] || [ "$red" -ne 0 ] || [ "$uj8" -ne 0 ]; then
    echo "gdn27: FAIL (an h170/h171 probe body is selected by default)"
    return 1
  fi
  echo "gdn27: PASS"
}

case "${1:-}" in
  smoke)   arm smoke ./gaudi-bringup smoke ;;
  mulmat)  arm mulmat ./test-backend-ops -o MUL_MAT ;;
  oracle27) gate_oracle27 ;;
  text1b)  gate_text1b ;;
  det)     gate_det ;;
  gdn27)   gate_gdn27 ;;
  gate27)  gate_oracle27; gate_gdn27 ;;
  gate)
    arm smoke ./gaudi-bringup smoke
    arm mulmat ./test-backend-ops -o MUL_MAT
    gate_text1b
    gate_det
    ;;
  *)
    echo "usage: $0 smoke|mulmat|oracle27|text1b|det|gdn27|gate27|gate"
    exit 1
    ;;
esac
