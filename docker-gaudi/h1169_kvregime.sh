#!/bin/bash
# h1169 -- the decode KV regime across depth: does device KV (-nkvo 0) overtake
# host KV (-nkvo 1) at some depth, or is host KV the shipped choice everywhere?
#
# ONE process PER (regime, depth) cell -- NOT a -d ladder. h1156's trap: a single
# `-d 0,512,4096` bench run aggregates all depths into ONE [gaudi-timing] block,
# so its wait us/call is a blend and cannot price a crossover. Six separate
# single-depth 1B loads give six clean per-(regime,depth) timing blocks.
#
# Buckets (ggml/src/ggml-gaudi/gaudi-timing.h):
#   wait  = hlthunk_wait_for_cs (device CS completion). h1161 saw decode-27B
#           wait us/call grow 5.2x from d0 (82.1) to d16384 (426.3) under -nkvo 1.
#           If that growth is host-KV transport it must VANISH under -nkvo 0
#           (device KV resident); if it persists identically it is the kernel's
#           n_kv walk (device attention work) -> no transport lever.
#   copy bytes h2d/d2h: under -nkvo 1 the host-resident KV must cross the bus
#           per token -> h2d(depth) >> h2d(d0); under -nkvo 0 it should be flat.
#
# 1B Q8_0: no CPU FA island (decode attention on-device at n_tok==1) -> the cheap,
# pure-device probe. Ordered depth-ascending, nk0 then nk1 back-to-back at each
# depth so a regime pair shares one load (the d0 absolute is load-clamped; the
# RATIO and the copy-byte/call signature are the load-insensitive asserts).
#
# Usage (inside the device container, cwd /mnt/build_gaudi):
#   ./h1169_kvregime.sh all     # all 6 cells, one container
#   ./h1169_kvregime.sh 27bd0   # one clean 27B nk1 d0 block (d0-contrast confirm)
# Exit: 0 = all cells attested, no fault; 1 = fault / no-attest.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1169: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
ARM="${1:-all}"
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
SUMMARY="$OUT/h1169_kvregime_${ARM}.$REV.log"; : > "$SUMMARY"

M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M27=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device|segmentation|Segmentation|terminated|failed to load model'
FAIL=0
load1() { awk '{print $1}' /proc/loadavg; }
say() { echo "$@" | tee -a "$SUMMARY"; }
wait_clean() { local i=0 max="${1:-30}" l; while [ "$i" -lt "$max" ]; do l=$(load1); awk "BEGIN{exit !($l < 1.0)}" && return 0; sleep 5; i=$((i+1)); done; return 1; }
ts_of()    { grep -aE 'tg128' "$1" | tail -1 | awk -F'|' '{print $(NF-1)}' | grep -oE '[0-9]+\.[0-9]+' | head -1; }
nth_value(){ grep -aE 'tg128' "$1" | sed -n "${2}p" | awk -F'|' '{print $(NF-1)}' | grep -oE '[0-9]+\.[0-9]+' | head -1; }
wline()    { grep -aE '^\[gaudi-timing\] wait ' "$1" | tail -1; }
w_launch() { wline "$1" | sed -E 's/.*wait +([0-9.]+) us\/launch.*/\1/'; }
w_call()   { wline "$1" | sed -E 's/.*\( *([0-9.]+) us\/call,.*/\1/'; }
w_calls()  { wline "$1" | sed -E 's/.*us\/call, *([0-9]+) calls.*/\1/'; }
attest()   { local e="$1"; grep -aq 'MOCK launcher' "$e" && { echo MOCK; return; }
             grep -aq 'hlthunk launcher: card "HL225"' "$e" && { echo HL225; return; }; echo NONE; }

run_cell() { # run_cell <model> <regime 0|1> <depth> <tag>
    local m="$1" r="$2" d="$3" tag="$4"
    local L="$OUT/h1169_${tag}.$REV.log" E="$OUT/h1169_${tag}.$REV.err"
    wait_clean 30
    local pre; pre=$(load1)
    say "== cell $tag  model=$(basename "$m")  -nkvo $r  -d $d  rev=$REV  pre-load=$pre  $(grep MemAvailable /proc/meminfo) =="
    env GGML_GAUDI_LAUNCH_TIMING=1 timeout 900 ./llama-bench \
        -m "$m" -p 0 -n 128 -r 5 -ngl 99 -nkvo "$r" -lm dio -d "$d" > "$L" 2> "$E"
    local rc=$?
    grep -Eaq "$FAULT_RE" "$E" "$L" && { say "  !! FAULT $tag (fault regex)"; FAIL=1; }
    local at; at=$(attest "$E")
    [ "$at" = "HL225" ] || { say "  !! $tag no hlthunk HL225 attestation (got '$at')"; FAIL=1; }
    local ts wl wc nc cb
    ts=$(ts_of "$L"); wl=$(w_launch "$E"); wc=$(w_call "$E"); nc=$(w_calls "$E")
    cb=$(grep -aE 'copy bytes' "$E" | tail -1 | grep -oE 'd2h [0-9]+ in [0-9]+ copies, h2d [0-9]+ in [0-9]+ copies')
    say "[$tag] rc=$rc attest=$at post-load=$(load1)  t/s=${ts:-NONE}  wait=$wc us/call ($wl us/launch, ${nc:-?} calls)"
    say "   copy bytes: ${cb:-NONE}"
    grep -aE 'tg128' "$L" | sed 's/^/   /' | tee -a "$SUMMARY"
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$tag" "$r" "$d" "${ts:-}" "${wc:-}" "${nc:-}" >> "$OUT/h1169_cells.$REV.tsv"
    CELL_TS[$tag]="${ts:-}"; CELL_WC[$tag]="${wc:-}"; CELL_NC[$tag]="${nc:-}"; CELL_CB[$tag]="${cb:-}"
}

declare -A CELL_TS=() CELL_WC=() CELL_NC=() CELL_CB=()

case "$ARM" in
all)
    : > "$OUT/h1169_cells.$REV.tsv"
    say "== h1169 1B KV-regime x depth ladder  rev=$REV  host=$(hostname) nproc=$(nproc) =="
    say "  $(grep MemTotal /proc/meminfo)  $(grep MemAvailable /proc/meminfo)"
    # depth-ascending; at each depth nk0 then nk1 so the pair shares one load
    for d in 0 512 4096; do
        run_cell "$M1" 0 "$d" "1b_nk0_d${d}"
        run_cell "$M1" 1 "$d" "1b_nk1_d${d}"
    done
    # ---- the crossover table + ratios ----
    say ""
    say "== h1169 CROSSOVER TABLE (1B Q8_0) =="
    printf '   %-6s | %-10s | %-10s | %-8s | %-12s | %-12s\n' depth nk0_t/s nk1_t/s nk1/nk0 nk0_wait_us/c nk1_wait_us/c | tee -a "$SUMMARY"
    for d in 0 512 4096; do
        a=${CELL_TS[1b_nk0_d$d]:-}; b=${CELL_TS[1b_nk1_d$d]:-}
        wa=${CELL_WC[1b_nk0_d$d]:-}; wb=${CELL_WC[1b_nk1_d$d]:-}
        rat="-"; [ -n "$a" ] && [ -n "$b" ] && rat=$(awk -v x="$b" -v y="$a" 'BEGIN{if(y>0)printf "%.3f",x/y}')
        printf '   %-6s | %-10s | %-10s | %-8s | %-12s | %-12s\n' "d$d" "${a:-NONE}" "${b:-NONE}" "$rat" "${wa:-?}" "${wb:-?}" | tee -a "$SUMMARY"
    done
    ;;
27bnk0)
    # ONE 27B load, -nkvo 0 at d0 AND d4096: decides the 27B crossover against the
    # known nk1 points (d0 13.61, d4096 8.75). The token t/s is clean per depth;
    # the timing block is aggregated (h1156 trap) so only t/s is read here. Device
    # KV lives in HBM, so the host holds weights only -- host-safe at d4096.
    say "== h1169 27B -nkvo 0 -d 0,4096 (device-KV depth curve)  rev=$REV =="
    say "  pre-load=$(load1)  $(grep MemAvailable /proc/meminfo)"
    L="$OUT/h1169_27b_nk0_.$REV.log"; E="$OUT/h1169_27b_nk0_.$REV.err"
    env GGML_GAUDI_LAUNCH_TIMING=1 timeout 1500 ./llama-bench \
        -m "$M27" -p 0 -n 128 -r 3 -ngl 99 -nkvo 0 -lm dio -d 0,4096 > "$L" 2> "$E"
    rc=$?
    grep -Eaq "$FAULT_RE" "$E" "$L" && { say "  !! FAULT 27b nk0"; FAIL=1; }
    at=$(attest "$E"); [ "$at" = "HL225" ] || { say "  !! 27b nk0 no hlthunk HL225 (got '$at')"; FAIL=1; }
    say "[27b nk0 d0,d4096] rc=$rc attest=$at post-load=$(load1)  MemAvail=$(grep MemAvailable /proc/meminfo | awk '{print $2}')kB"
    grep -aE 'tg128' "$L" | sed 's/^/   /' | tee -a "$SUMMARY"
    n0=$(nth_value "$L" 1); n4=$(nth_value "$L" 2)
    say "   nk0 d0=$n0  nk0 d4096=$n4   (nk1 ref: d0 13.61, d4096 8.75)"
    ;;
*) echo "usage: $0 [all|27bnk0]" >&2; exit 2 ;;
esac

if [ "$FAIL" -ne 0 ]; then
    say "== h1169 [$ARM] DECISION: FAULT / NO-ATTEST (see !! rows) rev=$REV =="
    exit 1
fi
say "== h1169 [$ARM] DONE: all cells attested, no fault; read the table rev=$REV =="
exit 0
