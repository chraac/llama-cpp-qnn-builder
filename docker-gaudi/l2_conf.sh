#!/bin/bash
# L2 confirmation on the tree where 8 is now the DEFAULT: arms 8 / 12 / 8, so the
# repeated 8 is the in-container control and the 12 is one env override away.
set -u
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/l2_conf.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
echo "  rev $REV" | tee -a "$LOG"

arm() { # $1 tag, $2 parts
    local tag="$1" parts="$2" log="$OUT/l2c_$1.$REV.log"
    timeout 600 env GGML_GAUDI_DECODE_PARTS="$parts" ./llama-bench -m "$M27" -p 0 -n 64 -r 3 \
        -ngl 99 -nkvo 1 -lm dio > "$log" 2>&1
    local rc=$?
    local tps
    tps="$(sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -E '^\| qwen' | tail -1 | awk -F'|' '{gsub(/^ +| +$/, "", $(NF-1)); print $(NF-1)}')"
    echo "   $tag parts=$parts rc=$rc  ${tps:-<no row>}" | tee -a "$LOG"
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$log" || echo "   !! no attestation" | tee -a "$LOG"
}

arm p8_a  8
arm p12   12
arm p8_b  8
echo "[l2_conf] done"
