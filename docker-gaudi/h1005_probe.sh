#!/bin/bash
# h1005 -- the blk128 bias-only body: exactness + price.
#
#   text <on|off>   one 64-token greedy llama-cli run; the knob is passed as
#                   GEMV_BIAS_BLK128=<on|off> where off is an EMPTY assignment
#                   (the L8 convention; env_on("0") is ON).
#   bench <on|off>  llama-bench tg128 with the census lines, same knob arm.
#
# Exactness: the residual ADD is ADD(gemv, hidden), so the fused store must be
# bitwise vs the two-launch chain -- the ON and OFF texts must be identical.
# Price: tg128 ON vs OFF in the same container. <= 2 x 27B per invocation.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1005: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1005.$REV.log"; : > "$LOG"
M=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM'

realdev() { grep -aq '\[gaudi-device\] hlthunk launcher: card' "$1" && ! grep -aq 'MOCK launcher' "$1"; }
gate() {
    realdev "$1" || { echo "  !! no card attestation ($1)" | tee -a "$LOG"; return 1; }
    if grep -Eq "$FAULT_RE" "$1"; then
        echo "  !! FAULT ($1)" | tee -a "$LOG"
        grep -Em2 "$FAULT_RE" "$1" | tee -a "$LOG"; return 1
    fi
    return 0
}
armval() { case "$1" in on) echo 1 ;; off) echo "" ;; *) echo "bad arm $1" >&2; exit 2 ;; esac; }

smoke() {
    ./gaudi-bringup smoke > "$OUT/h1005_smoke.$REV.log" 2>&1
    grep -aqE 'card: HL2' "$OUT/h1005_smoke.$REV.log" || { echo "  !! smoke" | tee -a "$LOG"; exit 2; }
}

case "${1:-}" in
text)
    smoke
    shift
    for arm in "$@"; do
        v="$(armval "$arm")"
        log="$OUT/h1005_text_${arm}.$REV.log"; err="$OUT/h1005_text_${arm}.$REV.err"
        env GGML_GAUDI_GEMV_BIAS_BLK128="$v" GGML_GAUDI_GEMV_BIAS=1 \
            ./llama-cli -m "$M" -c 512 \
            -p "Once upon a time there was a machine that could" -n 64 --ignore-eos \
            -ngl 99 -nkvo --temp 0 -st > "$log" 2> "$err" < /dev/null
        echo "  [h1005 text $arm] rc=$?" | tee -a "$LOG"
        gate "$err" || exit 1
        echo "  text sha: $(tr -d '\r' < "$log" | sed -E 's/\x1b\[[0-9;]*m//g' | sed -n "/^> Once upon a time/,\$p" | grep -v '^\[ Prompt' | sha256sum | cut -c1-16)" | tee -a "$LOG"
        grep -ac 'blk128bias' "$err" | sed 's/^/   blk128bias dispatch lines: /' | tee -a "$LOG"
    done
    ;;
bench)
    smoke
    shift
    for arm in "$@"; do
        v="$(armval "$arm")"
        log="$OUT/h1005_bench_${arm}.$REV.log"; err="$OUT/h1005_bench_${arm}.$REV.err"
        env GGML_GAUDI_GEMV_BIAS_BLK128="$v" GGML_GAUDI_GEMV_BIAS=1 \
            GGML_GAUDI_LAUNCH_TIMING=1 \
            ./llama-bench -m "$M" -p 0 -n 128 -r 3 -lm dio -ngl 99 -nkvo 1 > "$log" 2> "$err"
        echo "  [h1005 bench $arm] rc=$?" | tee -a "$LOG"
        gate "$err" || exit 1
        grep -aE '\| *tg128 *\|' "$log" | sed 's/^/   /' | tee -a "$LOG"
        grep -a 'L10 pass cache v2' "$err" | tail -1 | sed 's/^/   /' | tee -a "$LOG"
    done
    ;;
*) echo "usage: h1005_probe.sh [text|bench] [on|off]..." >&2; exit 2 ;;
esac
echo "== done ==" | tee -a "$LOG"
