#!/bin/bash
# h1013 -- the rotated-chunk blk128 body: same-container A/B on the 27B.
#   bench <arm>   llama-bench tg128 with GGML_GAUDI_Q4_ROT empty (=OFF) or =1.
# The body is a decode GEMV, so the stream_probe (which launches stream_load)
# cannot test it -- the price must come from the model.
#
# SUPERSEDED by h1253 (2026-12-04): the rotated-load body
# ggml_gemv_q4_0_blk128shuf_rot was RETIRED, and GGML_GAUDI_Q4_ROT now REFUSES
# any NON-EMPTY value (D3: one ERROR naming h1253, then a non-zero exit at the
# first decode dispatch). Run only against a pre-h1253 build; the h1013 gate
# logs are the record.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1013: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1013.$REV.log"; : > "$LOG"
M=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM'
./gaudi-bringup smoke > "$OUT/h1013_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1013_smoke.$REV.log" || { echo "  !! smoke" | tee -a "$LOG"; exit 2; }
for arm in "$@"; do
    v=""; [ "$arm" = on ] && v=1
    log="$OUT/h1013_bench_${arm}.$REV.log"; err="$OUT/h1013_bench_${arm}.$REV.err"
    env GGML_GAUDI_Q4_ROT="$v" GGML_GAUDI_LAUNCH_TIMING=1 \
        ./llama-bench -m "$M" -p 0 -n 128 -r 3 -lm dio -ngl 99 -nkvo 1 > "$log" 2> "$err"
    echo "  [h1013 $arm] rc=$?" | tee -a "$LOG"
    grep -aq '\[gaudi-device\] hlthunk launcher: card' "$err" || { echo "  !! no attestation" | tee -a "$LOG"; exit 1; }
    if grep -Eq "$FAULT_RE" "$err"; then echo "  !! FAULT" | tee -a "$LOG"; exit 1; fi
    grep -aE '\| *tg128 *\|' "$log" | sed 's/^/   /' | tee -a "$LOG"
    grep -a 'L10 pass cache v2' "$err" | tail -1 | sed 's/^/   /' | tee -a "$LOG"
done
echo "== done ==" | tee -a "$LOG"
