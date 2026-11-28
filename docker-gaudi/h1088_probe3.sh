#!/bin/bash
# h1088 verify -- the SHIPPED DEFAULT (no knobs) after the flip at a484b7614.
# Expect 27B tg64 ~13.5, 1B tg16 ~117, greedy text sha 5329eb62..., 1057/1057.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1088v: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1088_verify.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
M1B=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM'

echo "== h1088 verify -- shipped default, rev=$REV ==" | tee -a "$LOG"
./gaudi-bringup smoke > "$OUT/h1088v_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1088v_smoke.$REV.log" || { echo "  !! smoke" | tee -a "$LOG"; exit 2; }
echo "  smoke OK" | tee -a "$LOG"

env GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M27" -p 32 -n 64 -r 3 -lm dio -ngl 99 -nkvo 1 \
    > "$OUT/h1088v_bench27.$REV.log" 2> "$OUT/h1088v_bench27.$REV.err"
echo "  [bench27 default] rc=$?" | tee -a "$LOG"
grep -aq '\[gaudi-device\] hlthunk launcher: card' "$OUT/h1088v_bench27.$REV.err" || { echo "  !! no attestation" | tee -a "$LOG"; exit 1; }
grep -Eq "$FAULT_RE" "$OUT/h1088v_bench27.$REV.err" && { echo "  !! FAULT" | tee -a "$LOG"; exit 1; }
grep -aE '\| *(pp32|tg64) *\|' "$OUT/h1088v_bench27.$REV.log" | sed 's/^/   /' | tee -a "$LOG"
grep -a 'gaudi-timing\] --- chunks:' "$OUT/h1088v_bench27.$REV.err" | tail -1 | sed 's/^/   /' | tee -a "$LOG"
grep -ac 'gaudi-d4\] fused' "$OUT/h1088v_bench27.$REV.err" | sed 's/^/   fused pair launches (must be 0): /' | tee -a "$LOG"

./llama-bench -m "$M1B" -p 32 -n 16 -r 3 -lm dio -ngl 99 -nkvo 1 \
    > "$OUT/h1088v_bench1b.$REV.log" 2> "$OUT/h1088v_bench1b.$REV.err"
echo "  [bench1b default] rc=$?" | tee -a "$LOG"
grep -aE '\| *(pp32|tg16) *\|' "$OUT/h1088v_bench1b.$REV.log" | sed 's/^/   /' | tee -a "$LOG"

./llama-cli -m "$M27" -c 512 -p "Once upon a time there was a machine that could" -n 64 \
    --ignore-eos -ngl 99 -nkvo --temp 0 -st \
    > "$OUT/h1088v_text27.$REV.log" 2> "$OUT/h1088v_text27.$REV.err" < /dev/null
echo "  [text27 default] rc=$?" | tee -a "$LOG"
sha=$(tr -d '\r' < "$OUT/h1088v_text27.$REV.log" | sed -E 's/\x1b\[[0-9;]*m//g' \
      | sed -n "/^> Once upon a time/,\$p" | grep -v '^\[ Prompt' | sha256sum | cut -c1-16)
echo "  text sha: $sha   (expect 5329eb6234e42966)" | tee -a "$LOG"

./test-backend-ops test -b GAUDI0 > "$OUT/h1088v_battery.$REV.log" 2>&1
echo "  [battery] rc=$?" | tee -a "$LOG"
grep -aE 'tests passed' "$OUT/h1088v_battery.$REV.log" | tail -1 | sed 's/^/   /' | tee -a "$LOG"
echo "== done ==" | tee -a "$LOG"
