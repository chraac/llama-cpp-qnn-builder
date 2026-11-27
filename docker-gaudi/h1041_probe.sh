#!/bin/bash
# h1041 -- determinism and health at the closing rev.
#
# Item 0: 8-run determinism hashes on the 1B (cheap) and, if the budget allows,
#         the 27B. A hash that is empty (sha256("") = e3b0c442...) is a FAIL.
# Item 1: the battery (1057/1057 at the h1030 rev).
# Item 2: the kernel fault census since the last reset.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1041: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1041.$REV.log"; : > "$LOG"
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
M27=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device|segmentation'

echo "== h1041 determinism + health rev=$REV ==" | tee -a "$LOG"

./gaudi-bringup smoke > "$OUT/h1041_smoke.$REV.log" 2>&1
grep -aq 'card: HL' "$OUT/h1041_smoke.$REV.log" || { echo "  !! smoke: no attestation" | tee -a "$LOG"; exit 2; }
echo "  smoke: $(grep -aoE 'card: HL[0-9]+' "$OUT/h1041_smoke.$REV.log" | head -1) OK" | tee -a "$LOG"

race() { # tag model tok
    local tag=$1 m=$2 tok=$3
    local log="$OUT/h1041_${tag}.$REV.log"
    env P1_MODEL="$m" P1_RUNS=8 P1_TOK="$tok" ./p1_race.sh -c 512 > "$log" 2>&1
    echo "[$tag] rc=$?" | tee -a "$LOG"
    grep -aE 'hash|HASH' "$log" | tail -8 | sed 's/^/  /' | tee -a "$LOG"
    local empty
    empty=$(grep -ac 'e3b0c442' "$log" || true)
    echo "  empty-hash lines: $empty" | tee -a "$LOG"
    grep -Eq "$FAULT_RE" "$log" && echo "  !! FAULT in $tag" | tee -a "$LOG"
}

case "${1:-all}" in
race)   race 1b "$M1" 64; race 27b "$M27" 16 ;;
battery)
    ./test-backend-ops test -b GAUDI0 > "$OUT/h1041_battery.$REV.log" 2>&1
    echo "  battery rc=$?  FAIL=$(grep -ac 'FAIL' "$OUT/h1041_battery.$REV.log" || true)" | tee -a "$LOG"
    grep -aE 'tests passed|backends passed' "$OUT/h1041_battery.$REV.log" | tail -2 | sed 's/^/   /' | tee -a "$LOG"
    ;;
all)
    race 1b "$M1" 64
    ./test-backend-ops test -b GAUDI0 > "$OUT/h1041_battery.$REV.log" 2>&1
    echo "  battery rc=$?  FAIL=$(grep -ac 'FAIL' "$OUT/h1041_battery.$REV.log" || true)" | tee -a "$LOG"
    grep -aE 'tests passed|backends passed' "$OUT/h1041_battery.$REV.log" | tail -2 | sed 's/^/   /' | tee -a "$LOG"
    race 27b "$M27" 16
    ;;
*) echo "usage: h1041_probe.sh [race|battery|all]" >&2; exit 2 ;;
esac
echo "== h1041 done ==" | tee -a "$LOG"
