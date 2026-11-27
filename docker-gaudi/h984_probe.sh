#!/bin/bash
# h984 -- prefill re-price at the tip: the copy class and the CPU-island gap at
# pp512 and pp8192, read from GGML_GAUDI_LAUNCH_TIMING (the normal build; the
# profiler CSV needs -DGGML_GAUDI_PROFILING=on and is NOT built here).
#
#   pp512  : llama-bench -p 512  -n 0, 3 reps, LAUNCH_TIMING
#   pp8192 : llama-bench -p 8192 -n 0, 1 rep,  LAUNCH_TIMING
#
# Readout: the [gaudi-timing] bucket totals and the [gaudi-copy] gap deltas.
set -u
[ -d /mnt/build_gaudi ] || { echo "h984: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h984.$REV.log"; : > "$LOG"
M=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM'

realdev() { grep -aq '\[gaudi-device\] hlthunk launcher: card' "$1" && ! grep -aq 'MOCK launcher' "$1"; }

echo "== h984 prefill re-price at $REV ==" | tee -a "$LOG"
./gaudi-bringup smoke > "$OUT/h984_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h984_smoke.$REV.log" || { echo "  !! smoke" | tee -a "$LOG"; exit 2; }

arm() { # tag, p, reps
    local tag="$1" p="$2" r="$3"
    local log="$OUT/h984_${tag}.$REV.log" err="$OUT/h984_${tag}.$REV.err"
    echo "-- $tag: -p $p -r $r --" | tee -a "$LOG"
    env GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M" -p "$p" -n 0 \
        -ngl 99 -nkvo 1 -r "$r" > "$log" 2> "$err"
    echo "  [$tag] rc=$?" | tee -a "$LOG"
    realdev "$err" || { echo "  !! no attestation" | tee -a "$LOG"; return 1; }
    if grep -Eq "$FAULT_RE" "$err"; then echo "  !! FAULT" | tee -a "$LOG"; grep -Em2 "$FAULT_RE" "$err" | tee -a "$LOG"; return 1; fi
    grep -aE '^\| *pp[0-9]+' "$log" | tee -a "$LOG"
    grep -a '\[gaudi-timing\]' "$err" | sed 's/^/   /' | tee -a "$LOG"
    # the gap copy deltas: sum them
    local nd lines
    lines=$(grep -ac '\[gaudi-copy\] gap:' "$err" || true)
    echo "   gap-copy lines: ${lines:-0}" | tee -a "$LOG"
    grep -a '\[gaudi-copy\] gap:' "$err" | head -8 | sed 's/^/   /' | tee -a "$LOG"
}

case "${1:-all}" in
pp512)  arm pp512 512 3 || exit 1 ;;
pp8192) arm pp8192 8192 1 || exit 1 ;;
all)    arm pp512 512 3 || exit 1; arm pp8192 8192 1 || exit 1 ;;
*) echo "usage: h984_probe.sh [pp512|pp8192|all]" >&2; exit 2 ;;
esac
echo "== h984 done ==" | tee -a "$LOG"
