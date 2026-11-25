#!/bin/bash
# L10 v2 gate, part 2: what it costs. 27B tg64 off/on/off (the repeat is the
# in-container control), then the 1B control (no arena -> cache must not engage).
set -u
[ -d /mnt/build_gaudi ] || { echo "l10v2: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/l10v2_gate2.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
MQ0=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED'
for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin; do
    [ -f "$f" ] || { echo "  !! LUT incomplete" >&2; exit 1; }
done
echo "  rev $REV" | tee -a "$LOG"
gate() {
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || { echo "  !! no attestation" >&2; return 1; }
    if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then echo "  !! MOCK" >&2; return 1; fi
    if grep -Eq "$FAULT_RE" "$1"; then echo "  !! FAULT" >&2; grep -Em2 "$FAULT_RE" "$1" >&2; return 1; fi
    return 0
}
arm() { # $1 tag, $2 on|off, $3 model
    local tag="$1" mode="$2" m="$3" log="$OUT/l10v2_${1}.$REV.log"
    echo "-- $tag (PASS_CACHE=$mode)" | tee -a "$LOG"
    if [ "$mode" = on ]; then
        GGML_GAUDI_PASS_CACHE=1 ./llama-bench -m "$m" -p 0 -n 64 -r 3 -ngl 99 -nkvo 1 -lm dio > "$log" 2>&1
    else
        GGML_GAUDI_PASS_CACHE= ./llama-bench -m "$m" -p 0 -n 64 -r 3 -ngl 99 -nkvo 1 -lm dio > "$log" 2>&1
    fi
    gate "$log" || return 1
    sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -E '^\| (qwen|llama)' \
        | awk -F'|' '{gsub(/^ +| +$/,"",$2); gsub(/^ +| +$/,"",$(NF-1)); printf "   %-22s %s\n", $2, $(NF-1)}' | tee -a "$LOG"
    grep -E 'gaudi-pass-cache|L10' "$log" | tail -4 | sed 's/^/   /' | tee -a "$LOG"
}
echo "== 27B tg64: off / on / off ==" | tee -a "$LOG"
arm 27b_a off "$M27" || exit 1
arm 27b_b on  "$M27" || exit 1
arm 27b_c off "$M27" || exit 1
echo "== 1B tg64: on / off (the no-arena control) ==" | tee -a "$LOG"
arm 1b_on  on  "$MQ0" || exit 1
arm 1b_off off "$MQ0" || exit 1
echo "[l10v2_gate2] done"
