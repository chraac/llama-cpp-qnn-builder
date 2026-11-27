#!/bin/bash
# h969/h958: the shipped-defaults gate + the -nkvo regime pair, one shipped binary.
# Every bench invocation is `-p 32 -r 2 -lm dio -ngl 99`; -r 2 is the twice-per-arm.
# Budget: <=2 x 27B loads (one per regime) + <=2 x 1B loads (one per dtype).
#   battery = ./test-backend-ops test -b GAUDI0  (model-free) + a smoke canary
#   27b     = 27B -nkvo 1 tg128, 27B -nkvo 0 tg128   (same container -> h958 pair)
#   1b      = 1B Q8_0 tg64, 1B Q4_K_M tg64
set -u
[ -d /mnt/build_gaudi ] || { echo "h969: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
arm="${1:-battery}"
M27=models/Qwen3.8-27B-q4.gguf
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1K=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
LOG="$OUT/h969_${arm}.$REV.log"; : > "$LOG"

# the shipped defaults: nothing overridden. Make sure the policy arm is really the
# policy (a stray DECODE_PARTS in the image would silently re-measure an arm).
unset GGML_GAUDI_DECODE_PARTS

echo "  rev $REV  arm $arm" | tee -a "$LOG"

one() { # tag model nkvo(-=omit) ntok
  local tag=$1 m=$2 nk=$3 nt=$4
  local nkarg=""; [ "$nk" = "-" ] || nkarg="-nkvo $nk"
  local f="$OUT/h969_${tag}.$REV.log"
  env GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$m" -p 32 -n "$nt" -ngl 99 $nkarg -r 2 -lm dio > "$f" 2>&1
  local rc=$?
  local att=$(grep -ac 'hlthunk launcher: card' "$f")
  local mock=$(grep -ac 'MOCK launcher' "$f")
  local row=$(grep -a "tg$nt " "$f" | grep -a '±' | tail -1)
  local build=$(grep -a '^build:' "$f" | tail -1)
  echo "   $tag rc=$rc attested=$att mock=$mock :: ${row:-<no tg row>} :: ${build:-<no build>}" | tee -a "$LOG"
}

case "$arm" in
battery)
  ./gaudi-bringup smoke > "$OUT/h969_smoke.$REV.log" 2>&1
  if grep -aq 'MOCK' "$OUT/h969_smoke.$REV.log" || ! grep -aqE 'smoke OK|card: HL' "$OUT/h969_smoke.$REV.log"; then
    echo "  !! smoke: no card attestation -- aborting" | tee -a "$LOG"; exit 2
  fi
  echo "   smoke: $(grep -aoE 'card: HL[0-9]+' "$OUT/h969_smoke.$REV.log" | head -1) OK" | tee -a "$LOG"
  ./test-backend-ops test -b GAUDI0 > "$OUT/h969_battery.$REV.log" 2>&1
  echo "   battery rc=$?" | tee -a "$LOG"
  grep -aE 'tests passed|backends passed' "$OUT/h969_battery.$REV.log" | sed 's/^/   /' | tee -a "$LOG"
  echo "   FAIL lines: $(grep -ac 'FAIL' "$OUT/h969_battery.$REV.log")" | tee -a "$LOG"
  ;;
27b)
  one 27b_nk1 "$M27" 1 128
  one 27b_nk0 "$M27" 0 128
  ;;
1b)
  one 1b_q8   "$M1"  - 64
  one 1b_q4km "$M1K" - 64
  ;;
esac
echo "[h969_$arm] done" | tee -a "$LOG"
