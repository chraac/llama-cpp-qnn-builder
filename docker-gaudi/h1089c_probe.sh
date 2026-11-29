#!/bin/bash
# h1089c -- the ECB-list lever's PRICE SLOPE, measured by going the other way.
#
# The submission unit is one `batch_flush()` per `end_graph()` = one CS per
# scheduler split = 401/token (the graph-splits doc's 401 GAUDI splits). A
# smaller arena reservation changed nothing (h1089b: the card's SRAM is 48 MiB,
# so the arena was never the binder).
#
# Building K-split coalescing needs the per-graph ordering state inside one CS;
# before paying for that, measure whether the CS count has a price at all.
# GGML_GAUDI_BATCH_FLUSH_EACH flushes+waits after EVERY op, i.e. ~4x the CS
# count (401 -> ~1500/token) with the same chunks and the same image. If 4x
# the submissions is ~free, 1/Kx cannot pay for a restructure.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1089c: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1089c.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
FAULT_RE='upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM'

echo "== h1089c -- does the CS count have a price? rev=$REV ==" | tee -a "$LOG"
./gaudi-bringup smoke > "$OUT/h1089c_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1089c_smoke.$REV.log" || { echo "  !! smoke" | tee -a "$LOG"; exit 2; }
echo "  smoke OK" | tee -a "$LOG"

for arm in base each each base; do
    v=""; [ "$arm" = each ] && v=1
    log="$OUT/h1089c_${arm}_$RANDOM.$REV.log"; err="${log%.log}.err"
    env GGML_GAUDI_BATCH_FLUSH_EACH="$v" GGML_GAUDI_LAUNCH_TIMING=1 \
        ./llama-bench -m "$M27" -p 0 -n 32 -r 3 -lm dio -ngl 99 -nkvo 1 > "$log" 2> "$err"
    echo "  [h1089c $arm flush_each='${v}'] rc=$?" | tee -a "$LOG"
    grep -aq '\[gaudi-device\] hlthunk launcher: card' "$err" || { echo "  !! no attestation" | tee -a "$LOG"; continue; }
    grep -Eq "$FAULT_RE" "$err" && echo "  !! FAULT" | tee -a "$LOG"
    grep -aE '\| *tg32 *\|' "$log" | sed 's/^/   /' | tee -a "$LOG"
    grep -a 'L10 pass cache v2' "$err" | tail -1 | sed 's/^/   /' | tee -a "$LOG"
done
echo "== done ==" | tee -a "$LOG"
