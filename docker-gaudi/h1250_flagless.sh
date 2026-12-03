#!/bin/bash
# h1250 ship-flip FLAGLESS engagement gate (dev c16ecb4711).
#
# Proves the WIDENED fused-residual gate is the DEFAULT with NO
# GGML_GAUDI_GEMV_BIAS_BLK128 in the environment: every inherited GGML_GAUDI_*
# is removed with `env -u` and only the product env is re-added. The h1250 A/B
# (fd17540b94) measured the literal "all" arm at 1B +4.23/+4.41 % tg64 and 27B
# +0.23 %; this run proves the flagless default now equals that arm.
#
# One container, four steps, 3 model loads (2 x 1B + 1 x 27B):
#   1 census1b   1B traced  (-n 2 --ignore-eos, PASS_CACHE=0, Q8_TRACE+OP_TRACE)  1B load
#   2 bench1b    1B llama-bench -n 64 -r 5 -ngl 99 -lm dio                        1B load
#   3 battery    test-backend-ops test -b GAUDI0 (flagless)                        0 loads
#   4 census27b  27B traced (-n 8 --ignore-eos -c 512, PASS_CACHE=0)               27B load
# The 27B goes LAST: it is the only load that can wedge a 14 GB host.
#
# Run: run_device.sh ... -- ./h1250_flagless.sh <rev> [all]
set -u

WANT_REV="${1:-}"; PART="${2:-all}"
[ -n "$WANT_REV" ] || { echo "usage: $0 <rev> [all]" >&2; exit 1; }
[ "$PART" = all ] || { echo "bad part '$PART'" >&2; exit 2; }

[ -d /mnt/build_gaudi ] || { echo "h1250_flagless: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null | tr -d '\r\n' || echo unknown)"
case "$REV" in "$WANT_REV"*) ;; *) echo "h1250_flagless: build_rev.txt='$REV' != '$WANT_REV*' -- refusing (re-sync)" >&2; exit 1 ;; esac

OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1250_flagless_${PART}.$REV.log"; : > "$LOG"
export LD_LIBRARY_PATH="/mnt/build_gaudi:${LD_LIBRARY_PATH:-}"

M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
M27=models/Qwen3.8-27B-q4.gguf
CLI_PROMPT="The capital of France is"
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|completion STALLED|Device or resource busy|hlthunk_device_memory_alloc failed|spills to VLM|no usable device|segmentation|PAGE_FAULT|ggml_abort'

note() { echo "$@" | tee -a "$LOG"; }
load1() { awk '{print $1}' /proc/loadavg; }
memavail() { awk '/MemAvailable/{printf "%d", $2/1024}' /proc/meminfo; }
stamp() { echo "host: load $(load1) (5m $(awk '{print $2}' /proc/loadavg) 15m $(awk '{print $3}' /proc/loadavg))  MemAvailable: $(memavail) MiB"; }
wait_clean() { local i=0 max="${1:-24}" l; while [ "$i" -lt "$max" ]; do l=$(load1); awk "BEGIN{exit !($l < 1.0)}" && return 0; sleep 5; i=$((i+1)); done; return 1; }

lut_gate() {
    [ -f /mnt/build_gaudi/kernels/tpc_func_lut.bin ] && [ -f /mnt/build_gaudi/kernels/tpc_func_lut32.bin ] \
        || { echo "  !! LUT arena incomplete -- refusing a model load (h525)" >&2; exit 1; }
}
attest() {
    grep -aq '\[gaudi-device\] hlthunk launcher: card' "$1" || { echo "  !! NO ATTESTATION in $1" >&2; return 1; }
    grep -aq '\[gaudi-device\] MOCK launcher' "$1" && { echo "  !! MOCK in $1" >&2; return 1; }
    grep -am1 '\[gaudi-device\] hlthunk launcher: card' "$1" | sed 's/^/  /'
    return 0
}
fault_gate() {
    if grep -aqE "$FAULT_RE" "$1"; then echo "  !! FAULT in $1:" >&2; grep -aEm3 "$FAULT_RE" "$1" >&2; exit 1; fi
}

# FLAGLESS: remove every inherited GGML_GAUDI_* (compose forwards an unset value
# as empty; an inherited non-empty value must not turn the wide default on).
UNSET_ARGS=()
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do UNSET_ARGS+=(-u "$_k"); done
UNSET_ARGS+=(-u GAUDI_SUBMIT -u GGML_GAUDI_GEMV_BIAS_BLK128)
BASE_ENV=(GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_REQUIRE_LUTS=1 \
          GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_REQUIRE_DEVICE=1)
TRACE_ENV=(GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1 GGML_GAUDI_PASS_CACHE=0)

knob_view() {
    note "  env at container entry: GGML_GAUDI_GEMV_BIAS_BLK128=[${GGML_GAUDI_GEMV_BIAS_BLK128-<unset>}]"
    note "  flagless child env:      $(env "${UNSET_ARGS[@]}" "${BASE_ENV[@]}" sh -c 'echo GGML_GAUDI_GEMV_BIAS_BLK128=[${GGML_GAUDI_GEMV_BIAS_BLK128-<unset>}]')"
}

census1b() {
    local so="$OUT/h1250_flagless_1b_stdout.$REV.log" se="$OUT/h1250_flagless_1b_stderr.$REV.log" rc
    note "== census1b flagless (-n 2, --ignore-eos, PASS_CACHE=0, Q8_TRACE+OP_TRACE) $(stamp)"
    env "${UNSET_ARGS[@]}" "${BASE_ENV[@]}" "${TRACE_ENV[@]}" ./llama-cli -m "$M1" -c 512 -p "$CLI_PROMPT" \
        -n 2 --ignore-eos -ngl 99 --temp 0 -st -v > "$so" 2> "$se"
    rc=$?
    note "  census1b rc=$rc stdout=$(stat -c %s "$so") B stderr=$(stat -c %s "$se") B"
    attest "$se" >/dev/null || exit 1; fault_gate "$se"; fault_gate "$so"
    local n
    for n in ggml_gemv_q4_0_blk128bias_xr ggml_gemv_q4_0_blk128shuf_xp \
             ggml_gemv_q4_0_blk128bias ggml_gemv_q4_0_blk128shuf ggml_gemv_q4_0_zp; do
        note "  trace1b $n entry=$(grep -ac "launch trace: $n entry" "$se")"
    done
    note "  trace1b [gaudi-op] lines=$(grep -ac '\[gaudi-op\]' "$se")"
}

bench1b() {
    local log="$OUT/h1250_flagless_bench1b.$REV.log" rc tg
    note "== bench1b flagless (-n 64 -r 5 -ngl 99 -lm dio) $(stamp)"
    env "${UNSET_ARGS[@]}" "${BASE_ENV[@]}" ./llama-bench -m "$M1" -n 64 -r 5 -ngl 99 -lm dio > "$log" 2>&1
    rc=$?
    note "  bench1b rc=$rc log=$(basename "$log")"
    attest "$log" || exit 1; fault_gate "$log"
    tg=$(sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -a 'tg64' | grep -aoE '[0-9]+\.[0-9]+ ± [0-9]+\.[0-9]+' | tail -1)
    note "  tg64 = ${tg:-MISSING}"
    note "  $(sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -a '^build:' | head -1 | cut -c1-100)"
    [ -n "$tg" ] || { note "  !! no tg64 row"; exit 1; }
}

battery() {
    local log="$OUT/h1250_flagless_battery.$REV.log" rc passed
    note "== battery flagless (test-backend-ops test -b GAUDI0) $(stamp)"
    env "${UNSET_ARGS[@]}" "${BASE_ENV[@]}" ./test-backend-ops test -b GAUDI0 > "$log" 2>&1
    rc=$?
    passed=$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$log" | tail -1)
    note "  battery rc=$rc [$passed] backends=$(grep -aoE '[0-9]+/[0-9]+ backends passed' "$log" | tail -1)"
    attest "$log" || exit 1; fault_gate "$log"
    if [ "$rc" -eq 0 ] && [ -n "$passed" ] && ! grep -aq 'Failing tests:' "$log"; then
        note "  battery GREEN"
    else note "  !! battery NOT green"; grep -aA12 'Failing tests:' "$log" | head -14 | sed 's/^/   /' | tee -a "$LOG"; exit 1; fi
}

census27b() {
    local so="$OUT/h1250_flagless_27b_stdout.$REV.log" se="$OUT/h1250_flagless_27b_stderr.$REV.log" rc
    if wait_clean 24; then note "== census27b flagless pre load=$(load1) $(stamp)"; else note "== census27b flagless (host not quiet, load $(load1))"; fi
    note "  pre-load MemAvailable: $(memavail) MiB (27B needs ~14.6 GiB of page cache)"
    env "${UNSET_ARGS[@]}" "${BASE_ENV[@]}" "${TRACE_ENV[@]}" ./llama-cli -m "$M27" -c 512 -p "$CLI_PROMPT" \
        -n 8 --ignore-eos -ngl 99 --temp 0 -st -v > "$so" 2> "$se"
    rc=$?
    note "  census27b rc=$rc stdout=$(stat -c %s "$so") B stderr=$(stat -c %s "$se") B"
    attest "$se" >/dev/null || exit 1; fault_gate "$se"; fault_gate "$so"
    local n
    for n in ggml_gemv_q4_0_blk128shuf_xp ggml_gemv_q4_0_blk128bias_xr \
             ggml_gemv_q4_0_blk128bias ggml_gemv_q4_0_blk128shuf ggml_gemv_q4_0_zp; do
        note "  trace27b $n entry=$(grep -ac "launch trace: $n entry" "$se")"
    done
    note "  trace27b [gaudi-op] lines=$(grep -ac '\[gaudi-op\]' "$se")"
}

lut_gate
knob_view
census1b
bench1b
battery
census27b
note "[h1250_flagless $PART] done"
