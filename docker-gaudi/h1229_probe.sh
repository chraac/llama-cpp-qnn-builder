#!/bin/bash
# h1229 item 1 -- the token-level TPC-count preference: timing + profiling per DECODE_PARTS cell.
# Runs in the PROFILING build tree (/mnt/build_gaudi from build_gaudi_prof).
set -u
[ -d /mnt/build_gaudi ] || { echo "h1229: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
M27=models/Qwen3.8-27B-q4.gguf
[ -f "$M27" ] || { echo "h1229: missing $M27" >&2; exit 1; }
FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|ggml_gaudi: fault'
cell() {
    local p=$1
    local tlog="$OUT/h1229_p${p}_timing.$REV.log"
    local plog="$OUT/h1229_p${p}_prof.$REV.log"
    local csv="$OUT/h1229_p${p}.csv"
    local rc
    echo "== cell parts=$p timing =="
    unset GGML_GAUDI_PROFILE
    GGML_GAUDI_DECODE_PARTS="$p" ./llama-bench -m "$M27" -p 0 -n 64 -r 3 -ngl 99 -nkvo 1 -lm dio > "$tlog" 2>&1
    rc=$?
    echo "  timing rc=$rc log=$tlog"
    sed -E 's/\x1b\[[0-9;]*m//g' "$tlog" | grep -E '^\| [A-Za-z]' | cut -c1-140 | sed 's/^/  /'
    grep -qE "$FAULT_RE" "$tlog" && echo "  !! FAULT in timing cell" || true
    echo "== cell parts=$p profiling =="
    rm -f "$csv"
    GGML_GAUDI_DECODE_PARTS="$p" GGML_GAUDI_PROFILE="$csv" ./llama-bench -m "$M27" -p 0 -n 64 -r 3 -ngl 99 -nkvo 1 -lm dio > "$plog" 2>&1
    rc=$?
    echo "  prof rc=$rc log=$plog csv=$csv ($(wc -l < "$csv" 2>/dev/null || echo 0) rows)"
    sed -E 's/\x1b\[[0-9;]*m//g' "$plog" | grep -E '^\| [A-Za-z]' | cut -c1-140 | sed 's/^/  /'
    grep -qE "$FAULT_RE" "$plog" && echo "  !! FAULT in profiling cell" || true
}
timing() {
    local p=$1
    local log="$OUT/h1229_ab_p${p}.$REV.log"
    GGML_GAUDI_DECODE_PARTS="$p" ./llama-bench -m "$M27" -p 0 -n 64 -r 3 -ngl 99 -nkvo 1 -lm dio > "$log" 2>&1
    echo "  parts=$p rc=$? $(sed -E 's/\[[0-9;]*m//g' "$log" | grep -E '^\| [A-Za-z]' | tail -1 | awk -F'|' '{print $NF}') t/s"
}
text_run() {
    local p=$1
    local log="$OUT/h1229_text_p${p}.$REV.log"
    GGML_GAUDI_DECODE_PARTS="$p" ./llama-cli -m "$M27" -c 512 -p "The capital of France is"         -n 48 --ignore-eos -ngl 99 -nkvo -st --temp 0 > "$log" 2>&1
    echo "  text parts=$p rc=$? log=$log"
}
case "${1:-}" in
    cell) cell "${2:?usage: $0 cell <parts>}" ;;
    ab) timing "${2:?}"; timing "${3:?}" ;;
    text) text_run 8; text_run 12 ;;
    *) echo "usage: $0 cell <parts> | ab <a> <b>"; exit 1 ;;
esac
