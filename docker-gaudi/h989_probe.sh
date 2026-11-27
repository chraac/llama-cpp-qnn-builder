#!/bin/bash
# h989 -- the shipped-defaults gate after the h981-h988 sprint.
#
#   battery : the full op suite at the sprint's closing rev (2/2 backends, 0 FAIL)
#   pair27  : 27B -nkvo 1 then -nkvo 0, same container (the reference is h969's
#             12.44 / 9.10 at 6b10dba19)
#   pair1b  : 1B Q8_0 then Q4_K_M, same container (112.96 / 108.50 at 6b10dba19)
#
# Policy arm: every knob unset (the shipped defaults). Only same-container pairs
# are data.
set -u
[ -d /mnt/build_gaudi ] || { echo "h989: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h989.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
M1Q8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1Q4=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM'

realdev() { grep -aq '\[gaudi-device\] hlthunk launcher: card' "$1" && ! grep -aq 'MOCK launcher' "$1"; }

echo "== h989 shipped-defaults gate at $REV ==" | tee -a "$LOG"

cell() { # tag, model, nkvo
    local tag="$1" m="$2" n="$3"
    local log="$OUT/h989_${tag}.$REV.log" err="$OUT/h989_${tag}.$REV.err"
    env GGML_GAUDI_LAUNCH_TIMING=1 GGML_SCHED_DEBUG=2 \
        ./llama-bench -m "$m" -p 32 -r 2 -lm dio -ngl 99 -nkvo "$n" > "$log" 2> "$err"
    echo "  [$tag] rc=$?" | tee -a "$LOG"
    realdev "$err" || { echo "  !! no attestation" | tee -a "$LOG"; return 1; }
    if grep -Eq "$FAULT_RE" "$err"; then echo "  !! FAULT" | tee -a "$LOG"; grep -Em2 "$FAULT_RE" "$err" | tee -a "$LOG"; return 1; fi
    grep -aE '^\| *pp32' "$log" | tee -a "$LOG"
    grep -a 'L10 pass cache v2' "$err" | tail -1 | sed 's/^/   /' | tee -a "$LOG"
    grep -a 'sched_reserve: graph' "$err" | tail -1 | sed 's/^/   /' | tee -a "$LOG"
}

case "${1:-all}" in
battery)
    ./gaudi-bringup smoke > "$OUT/h989_smoke.$REV.log" 2>&1
    grep -aqE 'card: HL2' "$OUT/h989_smoke.$REV.log" || { echo "  !! smoke" | tee -a "$LOG"; exit 2; }
    ./test-backend-ops test -b GAUDI0 > "$OUT/h989_battery.$REV.log" 2>&1
    echo "  battery rc=$?" | tee -a "$LOG"
    grep -aE 'tests passed|backends passed' "$OUT/h989_battery.$REV.log" | tail -2 | sed 's/^/   /' | tee -a "$LOG"
    echo "   FAIL lines: $(grep -ac 'FAIL' "$OUT/h989_battery.$REV.log" || true)" | tee -a "$LOG"
    ;;
pair27)
    ./gaudi-bringup smoke > "$OUT/h989_smoke.$REV.log" 2>&1
    grep -aqE 'card: HL2' "$OUT/h989_smoke.$REV.log" || { echo "  !! smoke" | tee -a "$LOG"; exit 2; }
    cell 27b_nk1 "$M27" 1 || exit 1
    cell 27b_nk0 "$M27" 0 || exit 1
    ;;
pair1b)
    cell 1b_q8 "$M1Q8" 1 || exit 1
    cell 1b_q4 "$M1Q4" 1 || exit 1
    ;;
*) echo "usage: h989_probe.sh [battery|pair27|pair1b]" >&2; exit 2 ;;
esac
echo "== h989 done ==" | tee -a "$LOG"
