#!/bin/bash
# h1026 -- spend h1014's census arm: is the 96 x 8 KiB "SCALE" bucket REMOVED
# or RELABELLED? The knob GGML_GAUDI_CLAIM_SCALE already exists and is inert by
# default; the OFF arm is an EMPTY assignment (env_on("0") is ON).
#
# One container, two 27B loads: the trace names every get_tensor (the op field),
# the L10 census gives the totals, and the eval timings are a same-container A/B
# (not the llama-bench tg128 cell -- say so in the record).
set -u
[ -d /mnt/build_gaudi ] || { echo "h1026: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1026.$REV.log"; : > "$LOG"
M=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device|segmentation'

echo "== h1026 CLAIM_SCALE census arm rev=$REV ==" | tee -a "$LOG"

./gaudi-bringup smoke > "$OUT/h1026_smoke.$REV.log" 2>&1
grep -aq 'card: HL' "$OUT/h1026_smoke.$REV.log" || { echo "  !! smoke: no attestation" | tee -a "$LOG"; exit 2; }
echo "  smoke: $(grep -aoE 'card: HL[0-9]+' "$OUT/h1026_smoke.$REV.log" | head -1) OK" | tee -a "$LOG"

arm() { # tag claim
    local tag=$1 claim=$2
    local log="$OUT/h1026_${tag}.$REV.log"
    env GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_CLAIM_SCALE="$claim" \
        ./llama-cli -m "$M" -c 512 \
        -p "Once upon a time there was a machine that could" -n 24 \
        -ngl 99 -nkvo -st --ignore-eos --temp 0 -v \
        > "$log" 2>&1 </dev/null
    local rc=$?
    echo "[$tag claim='$claim'] rc=$rc log=$log" | tee -a "$LOG"
    if grep -Eq "$FAULT_RE" "$log"; then echo "  !! FAULT in $tag" | tee -a "$LOG"; fi
    echo "  get_tensor=$(grep -ac 'ggml-gaudi: get_tensor:' "$log")  gap=$(grep -ac '\[gaudi-copy\] gap' "$log")  MOCK=$(grep -ac 'MOCK launcher' "$log")" | tee -a "$LOG"
    grep -aE 'eval time' "$log" | tail -1 | sed 's/^/  /' | tee -a "$LOG"
    grep -a 'L10 census' "$log" | tail -1 | sed 's/^/  /' | tee -a "$LOG"
}

arm off ""       # empty assignment = OFF
arm on  "1"
echo "== h1026 done ==" | tee -a "$LOG"
