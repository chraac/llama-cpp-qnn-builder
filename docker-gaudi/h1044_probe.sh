#!/bin/bash
# h1044 -- what are the 17.1 quantize misses/token?
#
# One 1B cell with GGML_GAUDI_LAUNCH_TIMING=1; the instrument classifies every
# miss as (a) different key / (b) tensor identity / (c) cache off / (d) other.
# Then the same cell with GGML_GAUDI_D6=0 as the counter's liveness control.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1044: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1044.$REV.log"; : > "$LOG"
M=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device'

echo "== h1044 quantize-miss classes rev=$REV ==" | tee -a "$LOG"
./gaudi-bringup smoke > "$OUT/h1044_smoke.$REV.log" 2>&1
grep -aq 'card: HL' "$OUT/h1044_smoke.$REV.log" || { echo "  !! smoke" | tee -a "$LOG"; exit 2; }
echo "  smoke OK" | tee -a "$LOG"

cell() { # tag extra-env
    local tag=$1; shift
    local log="$OUT/h1044_${tag}.$REV.log" err="$OUT/h1044_${tag}.$REV.err"
    env GGML_GAUDI_LAUNCH_TIMING=1 "$@" \
        ./llama-bench -m "$M" -p 0 -n 64 -r 3 -ngl 99 -nkvo 1 -lm dio \
        > "$log" 2> "$err"
    echo "[$tag] rc=$?  $(grep -a tg64 "$log" | grep -oE '[0-9]+\.[0-9]+ ± [0-9.]+' | head -1)" | tee -a "$LOG"
    grep -Eq "$FAULT_RE" "$err" && echo "  !! FAULT in $tag" | tee -a "$LOG"
    grep -aE 'quantize' "$err" | tail -6 | sed 's/^/  /' | tee -a "$LOG"
}

cell on
cell off GGML_GAUDI_D6=0

echo "== h1044 done ==" | tee -a "$LOG"
