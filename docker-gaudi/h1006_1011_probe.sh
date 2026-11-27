#!/bin/bash
# h1006 + h1011 -- one container, two card lanes that need no source change.
#
#   h1006: the 1B per-(dtype, body) partition split at the tip.
#          Q4_0 and Q8_0 at GGML_GAUDI_DECODE_PARTS in {6, 8}, -nkvo 1, tg64.
#          Pre-tip reference (09b75a2ea): Q4_0 6 = 113.79 vs 8 = 112.17;
#          Q8_0 8 = 110.57, 6 is a -1 % loss. Re-measure, never quote.
#   h1011: the stride arm of the TPC fan-out ablation, model-free.
#          GAUDI_STREAM_STRIDE in {64,128,256,512} at 12 TPCs, then 512 at
#          6 and 24. NOTE: the rung reads GAUDI_STREAM_DCORE_MASK (and derives
#          parts from it); GGML_GAUDI_TPC_DCORE_MASK alone would leave parts at
#          the 0xF default -- do not use it here.
#
# Only same-container pairs are data. Every knob not named is unset.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1006_1011: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1006_1011.$REV.log"; : > "$LOG"
M1Q8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1Q4=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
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
smoke() {
    ./gaudi-bringup smoke > "$OUT/h1006_1011_smoke.$REV.log" 2>&1
    grep -aqE 'card: HL2' "$OUT/h1006_1011_smoke.$REV.log" || { echo "  !! smoke" | tee -a "$LOG"; exit 2; }
}

# h1006 ---------------------------------------------------------------
h1006_cell() { # tag model parts
    local tag="$1" m="$2" p="$3"
    local log="$OUT/h1006_${tag}.$REV.log" err="$OUT/h1006_${tag}.$REV.err"
    env GGML_GAUDI_DECODE_PARTS="$p" GGML_GAUDI_LAUNCH_TIMING=1 \
        ./llama-bench -m "$m" -p 64 -n 64 -r 3 -lm dio -ngl 99 -nkvo 1 > "$log" 2> "$err"
    echo "  [h1006 $tag parts=$p] rc=$?" | tee -a "$LOG"
    gate "$err" || return 1
    grep -aE '^\| *(pp64|tg64)' "$log" | sed 's/^/   /' | tee -a "$LOG"
    grep -a 'L10 pass cache v2' "$err" | tail -1 | sed 's/^/   /' | tee -a "$LOG"
}

# h1011 ---------------------------------------------------------------
h1011_arm() { # stride mask
    local s="$1" m="$2"
    local tag="s${s}_m${m}"
    local log="$OUT/h1011_${tag}.$REV.log" err="$OUT/h1011_${tag}.$REV.err"
    env GAUDI_STREAM_MODE=load GAUDI_STREAM_K=14336 GAUDI_STREAM_N=4096 \
        GAUDI_STREAM_STRIDE="$s" GAUDI_STREAM_DCORE_MASK="$m" \
        ./gaudi-bringup stream_probe > "$log" 2> "$err"
    echo "  [h1011 stride=$s mask=$m] rc=$?" | tee -a "$LOG"
    gate "$err" || return 1
    grep -aE 'GB/s|traffic|parts|TPC' "$log" | tail -6 | sed 's/^/   /' | tee -a "$LOG"
}

case "${1:-all}" in
h1006)
    smoke
    echo "== h1006 at $REV ==" | tee -a "$LOG"
    h1006_cell q4_p6 "$M1Q4" 6 || exit 1
    h1006_cell q4_p8 "$M1Q4" 8 || exit 1
    h1006_cell q8_p6 "$M1Q8" 6 || exit 1
    h1006_cell q8_p8 "$M1Q8" 8 || exit 1
    ;;
h1011)
    smoke
    echo "== h1011 at $REV ==" | tee -a "$LOG"
    for s in 64 128 256 512; do h1011_arm "$s" 0x3 || exit 1; done
    h1011_arm 512 0x1 || exit 1
    h1011_arm 512 0xF || exit 1
    ;;
all)
    smoke
    echo "== h1006 + h1011 at $REV ==" | tee -a "$LOG"
    h1006_cell q4_p6 "$M1Q4" 6 || exit 1
    h1006_cell q4_p8 "$M1Q4" 8 || exit 1
    h1006_cell q8_p6 "$M1Q8" 6 || exit 1
    h1006_cell q8_p8 "$M1Q8" 8 || exit 1
    for s in 64 128 256 512; do h1011_arm "$s" 0x3 || exit 1; done
    h1011_arm 512 0x1 || exit 1
    h1011_arm 512 0xF || exit 1
    ;;
*) echo "usage: h1006_1011_probe.sh [h1006|h1011|all]" >&2; exit 2 ;;
esac
echo "== done ==" | tee -a "$LOG"
