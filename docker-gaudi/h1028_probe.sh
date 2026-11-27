#!/bin/bash
# h1028 -- the -nkvo 0 decode price of the shipped blk128 bias fusion (h1005,
# +3.62 % tg128 measured only on -nkvo 1). Same container, 27B, tg128
# (`-p 0 -n 128`), `-nkvo 0`: GEMV_BIAS_BLK128=0 (the literal "0" = OFF for this
# opt-out knob) then unset (the shipped default = ON).
set -u
[ -d /mnt/build_gaudi ] || { echo "h1028: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1028.$REV.log"; : > "$LOG"
M=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device|segmentation'

echo "== h1028 -nkvo 0 bias price rev=$REV ==" | tee -a "$LOG"

./gaudi-bringup smoke > "$OUT/h1028_smoke.$REV.log" 2>&1
grep -aq 'card: HL' "$OUT/h1028_smoke.$REV.log" || { echo "  !! smoke: no attestation" | tee -a "$LOG"; exit 2; }
echo "  smoke: $(grep -aoE 'card: HL[0-9]+' "$OUT/h1028_smoke.$REV.log" | head -1) OK" | tee -a "$LOG"

cell() { # tag bias
    local tag=$1 bias=$2
    local log="$OUT/h1028_${tag}.$REV.log" err="$OUT/h1028_${tag}.$REV.err"
    env GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_GEMV_BIAS_BLK128="$bias" \
        ./llama-bench -m "$M" -p 0 -n 128 -r 3 -ngl 99 -nkvo 0 -lm dio \
        > "$log" 2> "$err"
    local rc=$?
    echo "[$tag bias='$bias'] rc=$rc" | tee -a "$LOG"
    grep -Eq "$FAULT_RE" "$err" && echo "  !! FAULT in $tag" | tee -a "$LOG"
    grep -aE '^\| *tg128' "$log" | tee -a "$LOG"
    grep -a 'L10 census' "$err" | tail -1 | sed 's/^/  /' | tee -a "$LOG"
    grep -a 'L10 pass cache' "$err" | tail -1 | sed 's/^/  /' | tee -a "$LOG"
}

cell off "0"     # literal "0" = OFF
cell on  ""      # unset = shipped default (ON)
echo "== h1028 done ==" | tee -a "$LOG"
