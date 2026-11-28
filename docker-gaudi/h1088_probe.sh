#!/bin/bash
# h1088 item 0 -- ZERO BUILD, shipped carrier (BATCH=1). What does the D4 fused
# pair cost against the naive form?
#
# The perf-logger oracle (BATCH=0 + PERF_LOGGER=1) needs a GGML_GAUDI_PROFILING
# build and the recorded profiling tree is not on this host -- so item 0 as
# planned is NOT runnable here. The A/B below needs no instrument: `D4_Q4=0`
# turns the fusion off, which makes the two ffn halves ordinary launches, and
# llama-bench's tg is the measurement.
#
# Why this arm still matters: at BATCH=0 the unfused form measured +2.53 %
# (8.70 -> 8.92 tg8), i.e. the fused pair body LOST to two independent launches.
# h88 recorded the opposite at the batch carrier (9.09 -> 9.28 with it ON), so
# the sign is carrier-dependent and only the shipped carrier decides.
#
#   on / off / off / on   A/A/B/B, one container, tg64 -nkvo 1, -r 3
set -u
[ -d /mnt/build_gaudi ] || { echo "h1088: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1088_abba.$REV.log"; : > "$LOG"
M=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM'

echo "== h1088 A/A/B/B -- D4_Q4 on (fused pair) vs off (two launches), rev=$REV ==" | tee -a "$LOG"
./gaudi-bringup smoke > "$OUT/h1088b_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1088b_smoke.$REV.log" || { echo "  !! smoke (no HL2)" | tee -a "$LOG"; exit 2; }
echo "  smoke OK" | tee -a "$LOG"

i=0
for arm in on off off on; do
    i=$((i+1))
    v=""; [ "$arm" = off ] && v=0
    log="$OUT/h1088_abba_${i}_${arm}.$REV.log"; err="$OUT/h1088_abba_${i}_${arm}.$REV.err"
    env GGML_GAUDI_D4_Q4="$v" GGML_GAUDI_LAUNCH_TIMING=1 \
        ./llama-bench -m "$M" -p 0 -n 64 -r 3 -lm dio -ngl 99 -nkvo 1 > "$log" 2> "$err"
    echo "  [h1088 #$i $arm] rc=$?" | tee -a "$LOG"
    grep -aq '\[gaudi-device\] hlthunk launcher: card' "$err" || { echo "  !! no attestation (#$i)" | tee -a "$LOG"; exit 1; }
    if grep -Eq "$FAULT_RE" "$err"; then echo "  !! FAULT (#$i)" | tee -a "$LOG"; exit 1; fi
    grep -aE '\| *tg64 *\|' "$log" | sed 's/^/   /' | tee -a "$LOG"
    grep -a 'L10 pass cache v2' "$err" | tail -1 | sed 's/^/   /' | tee -a "$LOG"
    grep -a 'gaudi-timing\] --- chunks:' "$err" | tail -1 | sed 's/^/   /' | tee -a "$LOG"
done
echo "== done ==" | tee -a "$LOG"
