#!/bin/bash
# h1238 Part 2: the 27B A/B of wider decode fan-out on the IN-PLANE default
# body (no xd knob). Runs INSIDE the device container, cwd /mnt/build_gaudi.
#
#   A: bench default then GGML_GAUDI_DECODE_PARTS=24   (2 model loads)
#   B: bench 24 then default                            (2 model loads)
#   C: greedy llama-cli default then 24 (text sha compared offline; 2 loads)
#
# Flagless shipped regime, exactly the h1234 g3 invocation (the one that
# produced the reference text d7a04dbe...):
#   bench: llama-bench -p 512 -n 64 -r 3 -ngl 99 -lm dio   (no -nkvo)
#   cli:   llama-cli -m $M27 -c 512 -p "The capital of France is" -n 64
#          --ignore-eos -ngl 99 --temp 0 -st              (no -nkvo)
#
# The 24 arm sets the knob; the default arm removes it (env -u) so the
# launcher's graph-size policy runs (16 for the 27B decode graphs).
#
# Verdict (after the logs are fetched into run_logs/gaudi/device/; this driver
# only records, the gate decides -- h1270 replaced the hand-rolled comparison
# the h1238 record did offline):
#   D=run_logs/gaudi/device
#   bash docker-gaudi/ship_gate.sh --logs "$D" --prefix h1238_ab --baseline def \
#        --candidate p24 --rev <rev>
#   A and B are the two orders (A: def -> p24, B: p24 -> def); C ran BOTH cli
#   arms, so the default cli prefix pair h1238_ab_cli_{def,p24}.<rev>.log is the
#   text dimension. There is no battery part, so the gate reports battery
#   NOT MEASURED -- a note on NO-SHIP / EQUAL, a FAIL on a SHIP claim.
#   Recorded: NO-SHIP at c7fe10a43c (tg64 -2.00 / -1.89 %, pp512 order 2
#   -1.23 % below the guard, battery not taken, text identical).
set -u
[ -d /mnt/build_gaudi ] || { echo "h1238ab: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
export LD_LIBRARY_PATH="/mnt/build_gaudi:${LD_LIBRARY_PATH:-}"
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels

M27=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|completion STALLED|Device or resource busy|hlthunk_device_memory_alloc failed'

lut_gate() {
    [ -f /mnt/build_gaudi/kernels/tpc_func_lut.bin ] && [ -f /mnt/build_gaudi/kernels/tpc_func_lut32.bin ] \
        || { echo "  !! LUT arena incomplete -- refusing a model load (h525)" >&2; exit 1; }
}
attest() {
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || { echo "  !! NO ATTESTATION $1" >&2; return 1; }
    grep -q '\[gaudi-device\] MOCK launcher' "$1" && { echo "  !! MOCK $1" >&2; return 1; }
    grep -m1 '\[gaudi-device\] hlthunk launcher: card' "$1" | sed 's/^/  /'
    return 0
}
fault_gate() {
    if grep -Eq "$FAULT_RE" "$1"; then echo "  !! FAULT in $1:" >&2; grep -Em3 "$FAULT_RE" "$1" >&2; return 1; fi
    return 0
}
run_mode() { # <def|p24> <cmd...>
    if [ "$1" = p24 ]; then shift; GGML_GAUDI_DECODE_PARTS=24 "$@";
    else shift; env -u GGML_GAUDI_DECODE_PARTS "$@"; fi
}

bench_arm() { # $1 id, $2 def|p24
    local id="$1" mode="$2" log rc
    log="$OUT/h1238_ab_bench_${id}_${mode}.$REV.log"
    run_mode "$mode" ./llama-bench -m "$M27" -p 512 -n 64 -r 3 -ngl 99 -lm dio > "$log" 2>&1
    rc=$?
    echo "== bench $id $mode rc=$rc log=$log"
    attest "$log" || return 1
    fault_gate "$log" || return 1
    sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -E '^\| [A-Za-z]|^\| +[0-9]' | sed 's/^/  /'
    echo "  CENSUS $(grep -m1 '\[gaudi-timing\] --- L10 census:' "$log" | sed 's/.*submitted/submitted/;s/ ---//' )"
    return 0
}

cli_arm() { # $1 def|p24
    local mode="$1" log rc
    log="$OUT/h1238_ab_cli_${mode}.$REV.log"
    run_mode "$mode" ./llama-cli -m "$M27" -c 512 -p "The capital of France is" \
        -n 64 --ignore-eos -ngl 99 --temp 0 -st > "$log" 2>&1
    rc=$?
    echo "== cli $mode rc=$rc log=$log"
    attest "$log" || return 1
    fault_gate "$log" || return 1
    sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -E 'Prompt: .*Generation:' | tail -1 | cut -c1-120 | sed 's/^/  /'
    grep -m1 'Q4 xd-in-plane ON (default): reader' "$log" | sed 's/^/  /'
    grep -m1 'Q4 xd-in-plane ENGAGED' "$log" | sed 's/^/  /'
    return 0
}

cli_verbose() { # one model load; DEFAULT regime with -v so GGML_LOG_INFO shows
    local log="$OUT/h1238_ab_cli_defv.$REV.log" rc
    env -u GGML_GAUDI_DECODE_PARTS ./llama-cli -m "$M27" -c 512 -p "The capital of France is" \
        -n 64 --ignore-eos -ngl 99 --temp 0 -st -v > "$log" 2>&1
    rc=$?
    echo "== cli defv rc=$rc log=$log"
    attest "$log" || return 1
    fault_gate "$log" || return 1
    sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -E 'Prompt: .*Generation:' | tail -1 | cut -c1-120 | sed 's/^/  /'
    grep -m1 'Q4 xd-in-plane ON (default)' "$log" | sed 's/^/  /'
    grep -m1 'Q4 xd-in-plane ENGAGED' "$log" | sed 's/^/  /'
    echo "  xp reader launch-trace lines: $(grep -c 'launch trace: ggml_gemv_q4_0_blk128shuf_xp entry' "$log")"
    return 0
}

lut_gate
case "${1:-}" in
    A) bench_arm A def || exit 1; bench_arm A p24 || exit 1 ;;
    B) bench_arm B p24 || exit 1; bench_arm B def || exit 1 ;;
    C) cli_arm def || exit 1;   cli_arm p24 || exit 1 ;;
    E) cli_verbose ;;
    *) echo "usage: $0 A|B|C|E" >&2; exit 2 ;;
esac
echo "[h1238ab $1] done"
