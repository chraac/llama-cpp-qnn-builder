#!/bin/bash
# L8 t/s: 27B tg64, off / on / off in one container. The repeated off is the
# in-container control. Run this alone -- a contaminated host produced a phantom
# result earlier in the session.
set -u
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/l8_ts.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED'
echo "  rev $REV" | tee -a "$LOG"

arm() { # $1 tag, $2 on|off
    local tag="$1" mode="$2" log="$OUT/l8ts_$1.$REV.log"
    if [ "$mode" = on ]; then
        timeout 600 env GGML_GAUDI_RMS_NORM_SCALE=1 ./llama-bench -m "$M27" -p 0 -n 64 -r 3 \
            -ngl 99 -nkvo 1 -lm dio > "$log" 2>&1
    else
        timeout 600 env -u GGML_GAUDI_RMS_NORM_SCALE ./llama-bench -m "$M27" -p 0 -n 64 -r 3 \
            -ngl 99 -nkvo 1 -lm dio > "$log" 2>&1
    fi
    local rc=$?
    local tps
    tps="$(sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -E '^\| qwen' | tail -1 | awk -F'|' '{gsub(/^ +| +$/, "", $(NF-1)); print $(NF-1)}')"
    echo "   $tag rc=$rc  ${tps:-<no row>}" | tee -a "$LOG"
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$log" || echo "   !! no attestation" | tee -a "$LOG"
    grep -Eq "$FAULT_RE" "$log" && echo "   !! FAULT" | tee -a "$LOG"
}

arm off_a off
arm on_a  on
arm off_b off
echo "[l8_ts] done"
