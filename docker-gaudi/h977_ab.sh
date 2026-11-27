#!/bin/bash
# h977 -- the GDN block's token price: 27B -nkvo 1 tg64, stock / GDN_BLOCK=1 / stock,
# in one container (the A/B/A anchor). The census arm showed the block removes the
# 192 B and 24 KiB buckets; this arm says whether the token moves.
set -u
[ -d /mnt/build_gaudi ] || { echo "h977_ab: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
M=models/Qwen3.8-27B-q4.gguf
LOG="$OUT/h977_ab.$REV.log"; : > "$LOG"

./gaudi-bringup smoke > "$OUT/h977_ab_smoke.$REV.log" 2>&1
grep -aq 'card: HL' "$OUT/h977_ab_smoke.$REV.log" || { echo "  !! smoke" >&2; exit 2; }

one() { # tag  gdn-value
    local tag="$1" val="$2"
    local f="$OUT/h977_ab_$tag.$REV.log"
    env GGML_GAUDI_GDN_BLOCK="$val" ./llama-bench -m "$M" -p 0 -n 64 -ngl 99 -nkvo 1 -r 2 -lm dio > "$f" 2>&1
    echo "  [$tag] $(grep -a 'tg64' "$f" | grep -a '±' | tail -1 | sed -E 's/.*(tg64.*)/\1/')" | tee -a "$LOG"
}
one a1_stock ""
one b1_gdn   1
one c1_stock ""
echo "[h977_ab] done"
exit 0
