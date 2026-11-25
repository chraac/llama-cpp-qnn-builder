#!/bin/bash
# h878 — the prepared pass: which word of the record differs.
#   census  : 27B tg32, PASS_CACHE=1 PC_DIFF=1 LAUNCH_TIMING=1 LPRE_SPLIT=1
#             -> the class of the first differing word, the structure-recurrence
#                rate, W (wait chunks), and the l_pre internal split.
#   off     : the same arm with the cache OFF (the chunk/op/flush baseline).
#   battery : MUL_MAT with the cache ON (the 532/532 correctness gate).
# Two 27B loads is the per-invocation budget on the 14 GB host.
set -u
[ -d /mnt/build_gaudi ] || { echo "h878: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h878.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED'
for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin; do
    [ -f "$f" ] || { echo "  !! LUT incomplete" >&2; exit 1; }
done
echo "  rev $REV  arm ${1:-census}" | tee -a "$LOG"

gate() {
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || { echo "  !! no attestation ($1)" >&2; return 1; }
    if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then echo "  !! MOCK ($1)" >&2; return 1; fi
    if grep -Eq "$FAULT_RE" "$1"; then echo "  !! FAULT ($1)" >&2; grep -Em2 "$FAULT_RE" "$1" >&2; return 1; fi
    return 0
}

bench_arm() { # $1 tag, $2 on|off, ${3:-32} decode tokens
    local tag="$1"
    local mode="$2"
    local ntok="${3:-32}"
    local out="$OUT/h878_${tag}.$REV.log"
    local err="$OUT/h878_${tag}.$REV.err"
    if [ "$mode" = on ]; then
        GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_PC_DIFF=1 GGML_GAUDI_LAUNCH_TIMING=1 \
        GGML_GAUDI_LPRE_SPLIT=1 ./llama-bench -m "$M27" -p 0 -n "$ntok" -ngl 99 -nkvo 1 -r 1 \
            > "$out" 2> "$err"
    else
        GGML_GAUDI_PASS_CACHE= GGML_GAUDI_PC_DIFF= GGML_GAUDI_LAUNCH_TIMING=1 \
        GGML_GAUDI_LPRE_SPLIT=1 ./llama-bench -m "$M27" -p 0 -n "$ntok" -ngl 99 -nkvo 1 -r 1 \
            > "$out" 2> "$err"
    fi
    local rc=$?
    echo "  [$tag] rc=$rc" | tee -a "$LOG"
    gate "$err" || return 1
    grep -aE 'L10 census|gaudi-pc-diff|gaudi-pass-cache|gaudi-timing.*(chunks:|deps:)' "$err" \
        | tail -12 | sed 's/^/   /' | tee -a "$LOG"
    grep -aE 't/s' "$out" | tail -2 | sed 's/^/   /' | tee -a "$LOG"
}

case "${1:-census}" in
    census)
        echo "== 27B tg32, PASS_CACHE=1 PC_DIFF=1 ==" | tee -a "$LOG"
        bench_arm on on || exit 1
        ;;
    long)
        echo "== 27B tg256, PASS_CACHE=1 PC_DIFF=1 (does a longer run keep hitting?) ==" | tee -a "$LOG"
        bench_arm on256 on 256 || exit 1
        ;;
    longoff)
        echo "== 27B tg256, PASS_CACHE off (the anchor) ==" | tee -a "$LOG"
        bench_arm off256 off 256 || exit 1
        ;;
    off)
        echo "== 27B tg32, PASS_CACHE off ==" | tee -a "$LOG"
        bench_arm off off || exit 1
        ;;
    battery)
        echo "== battery, PASS_CACHE=1 ==" | tee -a "$LOG"
        GGML_GAUDI_PASS_CACHE=1 ./test-backend-ops -b GAUDI0 -o MUL_MAT \
            > "$OUT/h878_tbops.$REV.log" 2>&1
        gate "$OUT/h878_tbops.$REV.log" || exit 1
        grep -E 'tests passed|tests failed' "$OUT/h878_tbops.$REV.log" | tail -2 \
            | sed 's/^/   /' | tee -a "$LOG"
        ;;
    cli)
        # The carrier the L10 record used (llama-cli -c 512 with a prompt): does
        # the hit rate survive the prefill graphs and the 512-slot KV cache?
        echo "== 27B llama-cli -c 512, PASS_CACHE=1 ==" | tee -a "$LOG"
        GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_PC_DIFF=1 GGML_GAUDI_LAUNCH_TIMING=1 \
            ./llama-cli -m "$M27" -c 512 -p "The capital of France is" -n 32 --ignore-eos \
                -ngl 99 -nkvo --temp 0 > "$OUT/h878_cli.$REV.log" 2> "$OUT/h878_cli.$REV.err"
        echo "  [cli] rc=$?" | tee -a "$LOG"
        gate "$OUT/h878_cli.$REV.err" || exit 1
        grep -aE 'L10 pass cache|gaudi-pc-diff' "$OUT/h878_cli.$REV.err" | tail -5 \
            | sed 's/^/   /' | tee -a "$LOG"
        tr -d '\r' < "$OUT/h878_cli.$REV.log" | sed -E 's/\x1b\[[0-9;]*m//g' \
            | sed -n '/^> The capital of France is/,$p' | head -4 | cut -c1-160 \
            | sed 's/^/   text: /' | tee -a "$LOG"
        ;;
    pp32)
        # Prefill is the risk side: its graphs differ per ubatch, so the cache
        # should NOT engage. The bar is "unchanged", not "faster".
        echo "== 27B pp32, PASS_CACHE off / on ==" | tee -a "$LOG"
        GGML_GAUDI_PASS_CACHE= GGML_GAUDI_LAUNCH_TIMING=1 \
            ./llama-bench -m "$M27" -p 32 -n 0 -ngl 99 -nkvo 1 -r 1 \
                > "$OUT/h878_pp32off.$REV.log" 2> "$OUT/h878_pp32off.$REV.err"
        gate "$OUT/h878_pp32off.$REV.err" || exit 1
        grep -a "pp32" "$OUT/h878_pp32off.$REV.log" | sed 's/^/   off /' | tee -a "$LOG"
        GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_LAUNCH_TIMING=1 \
            ./llama-bench -m "$M27" -p 32 -n 0 -ngl 99 -nkvo 1 -r 1 \
                > "$OUT/h878_pp32on.$REV.log" 2> "$OUT/h878_pp32on.$REV.err"
        gate "$OUT/h878_pp32on.$REV.err" || exit 1
        grep -a "pp32" "$OUT/h878_pp32on.$REV.log" | sed 's/^/   on  /' | tee -a "$LOG"
        grep -aE "L10 pass cache FINAL|L10 census" "$OUT/h878_pp32on.$REV.err" | tail -2 \
            | sed 's/^/   /' | tee -a "$LOG"
        ;;
    *)
        echo "unknown arm '$1' (census|off|long|longoff|battery|cli|pp32)" >&2; exit 2 ;;
esac
echo "[h878_probe] done"
