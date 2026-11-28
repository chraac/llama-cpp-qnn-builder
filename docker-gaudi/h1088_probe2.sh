#!/bin/bash
# h1088 item 0b -- does turning the D4 Q4 pair OFF hold? (the +5.48 % tg64 finding)
#
# Shipped carrier A/A/B/B already measured, one container, rev 2a7e4aa23:
#   D4_Q4 on 12.82 / 12.80   off 13.52 / 13.51   tg64 -nkvo 1   => +5.48 %
# The fusion's own record (h88) claimed the opposite (+2.5 % pp32 / +1.2 % tg16)
# on a tree where the unfused halves could not use the blk128 plane. So the
# counterweights to re-measure are PREFILL (where the pair holds two ops) and
# the 1B Q4_0, plus the two gates a graph-shaped change needs: greedy text
# identity and the MUL_MAT battery.
#
#   pp27    27B pp32, on then off          (2 loads)
#   text27  27B greedy 64 tokens, on then off, sha compared (2 loads)
#   b1      1B Q4_0 tg16 + pp32, on then off (4 small loads)
#   bat     test-backend-ops test -b GAUDI0 (no model)
set -u
[ -d /mnt/build_gaudi ] || { echo "h1088: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
M27=models/Qwen3.8-27B-q4.gguf
M1B=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM'
armval() { [ "$1" = off ] && printf '0' || printf ''; }

./gaudi-bringup smoke > "$OUT/h1088c_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1088c_smoke.$REV.log" || { echo "  !! smoke (no HL2)"; exit 2; }
echo "smoke OK" >&2

for mode in "$@"; do
    LOG="$OUT/h1088_${mode}.$REV.log"; : > "$LOG"
    echo "== h1088 $mode, rev=$REV ==" | tee -a "$LOG"
    case "$mode" in
    pp27) for arm in on off; do
        v="$(armval "$arm")"
        log="$OUT/h1088_pp27_${arm}.$REV.log"; err="$OUT/h1088_pp27_${arm}.$REV.err"
        env GGML_GAUDI_D4_Q4="$v" ./llama-bench -m "$M27" -p 32 -n 0 -r 3 -lm dio -ngl 99 -nkvo 1 > "$log" 2> "$err"
        echo "  [pp27 $arm] rc=$?" | tee -a "$LOG"
        grep -aq '\[gaudi-device\] hlthunk launcher: card' "$err" || { echo "  !! no attestation" | tee -a "$LOG"; exit 1; }
        grep -Eq "$FAULT_RE" "$err" && { echo "  !! FAULT" | tee -a "$LOG"; exit 1; }
        grep -aE '\| *pp32 *\|' "$log" | sed 's/^/   /' | tee -a "$LOG"
    done ;;
    text27) for arm in on off; do
        v="$(armval "$arm")"
        log="$OUT/h1088_text27_${arm}.$REV.log"; err="$OUT/h1088_text27_${arm}.$REV.err"
        env GGML_GAUDI_D4_Q4="$v" ./llama-cli -m "$M27" -c 512 \
            -p "Once upon a time there was a machine that could" -n 64 --ignore-eos \
            -ngl 99 -nkvo --temp 0 -st > "$log" 2> "$err" < /dev/null
        echo "  [text27 $arm] rc=$?" | tee -a "$LOG"
        grep -aq '\[gaudi-device\] hlthunk launcher: card' "$err" || { echo "  !! no attestation" | tee -a "$LOG"; exit 1; }
        sha=$(tr -d '\r' < "$log" | sed -E 's/\x1b\[[0-9;]*m//g' | sed -n "/^> Once upon a time/,\$p" | grep -v '^\[ Prompt' | sha256sum | cut -c1-16)
        echo "  text sha: $sha  ($(wc -c < "$log") B)" | tee -a "$LOG"
    done ;;
    b1) for arm in on off; do
        v="$(armval "$arm")"
        log="$OUT/h1088_b1_${arm}.$REV.log"; err="$OUT/h1088_b1_${arm}.$REV.err"
        env GGML_GAUDI_D4_Q4="$v" ./llama-bench -m "$M1B" -p 32 -n 16 -r 3 -lm dio -ngl 99 -nkvo 1 > "$log" 2> "$err"
        echo "  [b1 $arm] rc=$?" | tee -a "$LOG"
        grep -aq '\[gaudi-device\] hlthunk launcher: card' "$err" || { echo "  !! no attestation" | tee -a "$LOG"; exit 1; }
        grep -aE '\| *(pp32|tg16) *\|' "$log" | sed 's/^/   /' | tee -a "$LOG"
    done ;;
    bat)
        ./test-backend-ops test -b GAUDI0 > "$OUT/h1088_battery.$REV.log" 2>&1
        echo "  [battery] rc=$?" | tee -a "$LOG"
        grep -aE '^[0-9]+/[0-9]+ tests passed' "$OUT/h1088_battery.$REV.log" | tail -2 | sed 's/^/   /' | tee -a "$LOG"
        grep -acE 'MUL_MAT' "$OUT/h1088_battery.$REV.log" | sed 's/^/   MUL_MAT lines: /' | tee -a "$LOG"
        grep -aE 'FAIL' "$OUT/h1088_battery.$REV.log" | head -5 | sed 's/^/   /' | tee -a "$LOG"
        ;;
    esac
    echo "== $mode done ==" | tee -a "$LOG"
done
