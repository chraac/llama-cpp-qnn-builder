#!/bin/bash
# h1240sp -- the card gate for the SOFTPLUS claim fix (dev 739169707, in the
# build tree at the rev named on the command line). The gate/up softplus x
# scale fusion (ggml_gemv_q4_0_bias_splp) was armed default-ON since h1216 but
# its CLAIM half was never flipped, so on the flagless default SOFTPLUS stayed a
# CPU island and the fused body never launched. The fix makes the claim
# default-ON. This driver only records; the verdict is docker-gaudi/ship_gate.sh.
#
#   baseline arm  off  = the old behaviour, GGML_GAUDI_GEMV_SP=0 (set INSIDE the
#                        in-container command, never through compose)
#   candidate arm def  = the flagless default: the knob is left exactly as the
#                        compose transport hands it over (an unset host variable
#                        arrives EMPTY). The fix's parse must read that EMPTY as
#                        ON -- that is the defect's own case, so the def arm does
#                        NOT `env -u` the variable; the process view is recorded.
#
# Parts (one container each; <= 2 x 27B loads per container):
#   battery  battery off -> battery def                                  (0 loads)
#   A        bench A off -> bench A def                                  (2 loads)
#   B        bench B def -> bench B off                                  (2 loads)
#   C        cli def -> cli off, greedy, the g3 prompt/flags              (2 loads)
#
# Flagless shipped regime (h1237_i4_probe.sh / h1238d_ab.sh, verbatim):
#   bench: llama-bench -m $M27 -p 512 -n 64 -r 3 -ngl 99 -lm dio          (no -nkvo)
#   cli:   llama-cli -m $M27 -c 512 -p "The capital of France is" -n 64
#          --ignore-eos -ngl 99 --temp 0 -st                              (no -nkvo)
#
# WHY THE CLI ARMS RUN WITH -v AND A SPLIT CAPTURE (h1240, one card slot, six
# loads): the engagement proof needs the 27B's per-token launch trace, and the
# test-backend-ops battery cannot carry it -- its graphs are single-op, so no
# GEMV -> ADD -> SOFTPLUS -> MUL chain exists there (0 bias* trace names in every
# stored battery log) and the launch trace is an INFO line, which llama-cli drops
# without -v (common/log.cpp: INFO = LOG_LEVEL_TRACE; tools/cli/cli.cpp:36 sets
# LOG_LEVEL_ERROR). The two cli loads are the only non-perf loads in the budget,
# so they carry BOTH the text gate and the census: stdout and stderr are captured
# to separate raw files, and the gate log is then built as
#     <stdout capture, verbatim>  +  <stderr capture minus exactly what -v and
#     GGML_GAUDI_OP_TRACE add: common_log's "<m>.<ss>.<ms>.<us> <L> " prefixed
#     lines and the [gaudi-op] / [gaudi-hostmap] / [gaudi-d4] lines>.
# In this tree the prompt echo, the generated text and the "[ Prompt: ... ]"
# line are all console::log -> stdout (common/console.cpp:75,1145), so the text
# the gate extracts is byte-for-byte the stdout capture; only the stderr tail
# (spinner, [gaudi-device] attestation, [gaudi-pass-cache], [gaudi-timing]) is
# re-ordered behind it. The raw captures are kept beside the gate log.
#
# The batteries run with GGML_GAUDI_Q8_TRACE=1 (the launch trace) AND
# GGML_GAUDI_OP_TRACE=1: the "[gaudi-op] UNARY" claim lines are printed only
# under OP_TRACE (gaudi-ops.cpp op_trace_on()); both are logging only.
#
# Transport: copy this script into build_gaudi/ before the sync and run it as
# ONE in-container command:
#   ./docker-gaudi/run_device.sh --host <h> -- ./h1240sp_probe.sh <rev> <part>
# It REFUSES to run unless build_rev.txt starts with <rev>.
#
# Usage: ./h1240sp_probe.sh <rev> battery|A|B|C
set -u

WANT_REV="${1:-}"
PART="${2:-}"
[ -n "$WANT_REV" ] || { echo "usage: $0 <rev> battery|A|B|C   (<rev>: the dev short hash build_rev.txt must start with)" >&2; exit 1; }

[ -d /mnt/build_gaudi ] || { echo "h1240sp: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
case "$REV" in
    "$WANT_REV"*) ;;
    *) echo "h1240sp: build_rev.txt='$REV' does not start with '$WANT_REV' -- refusing to run (re-sync first)" >&2
       exit 1 ;;
esac
case "$PART" in
    battery|A|B|C) ;;
    *) echo "usage: $0 <rev> battery|A|B|C" >&2; exit 2 ;;
esac

OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1240sp_${PART}.$REV.log"; : > "$LOG"
export LD_LIBRARY_PATH="/mnt/build_gaudi:${LD_LIBRARY_PATH:-}"
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels

M27=models/Qwen3.8-27B-q4.gguf
PROMPT="The capital of France is"
NTOK=64                                   # -n 64 --ignore-eos: 64 decode tokens
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|completion STALLED|Device or resource busy|hlthunk_device_memory_alloc failed|spills to VLM|no usable device|segmentation|PAGE_FAULT|ggml_abort'
# the lines -v / OP_TRACE add to stderr (see the header): dropped when the gate log is built.
# The prefix match is UNANCHORED: the spinner ("Loading model... |") shares a line with
# the first log lines under -v (measured on h1238_ab_cli_defv.c7fe10a43c.log).
V_RE='[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+ [A-Z] |^\[gaudi-(op|hostmap|d4)\] '
fail=0; loads=0
note() { echo "$@" | tee -a "$LOG"; }
load1() { awk '{print $1}' /proc/loadavg; }
stamp() { echo "host: load $(load1) (5m $(awk '{print $2}' /proc/loadavg) 15m $(awk '{print $3}' /proc/loadavg))  $(grep MemAvailable /proc/meminfo)"; }
# the 27B load on a 14 GB host: wait for a quiet machine before each load
wait_clean() { local i=0 max="${1:-24}" l; while [ "$i" -lt "$max" ]; do l=$(load1); awk "BEGIN{exit !($l < 1.0)}" && return 0; sleep 5; i=$((i+1)); done; return 1; }
cnt() { local n; n=$(grep -aFc -- "$2" "$1" 2>/dev/null); echo "${n:-0}"; }   # FIXED strings ("[gaudi-op]" is a bracket expression in BRE); grep -c prints 0 itself on no match
pertok() { awk -v n="$1" -v t="$NTOK" 'BEGIN{printf "%.2f", n/t}'; }

lut_gate() {
    [ -f /mnt/build_gaudi/kernels/tpc_func_lut.bin ] && [ -f /mnt/build_gaudi/kernels/tpc_func_lut32.bin ] \
        || { echo "  !! LUT arena incomplete -- refusing a model load (h525)" >&2; exit 1; }
}
attest() { # <log>
    grep -aq '\[gaudi-device\] hlthunk launcher: card' "$1" || { echo "  !! NO ATTESTATION $1" >&2; return 1; }
    grep -aq '\[gaudi-device\] MOCK launcher' "$1" && { echo "  !! MOCK $1" >&2; return 1; }
    grep -am1 '\[gaudi-device\] hlthunk launcher: card' "$1" | sed 's/^/  /'
    return 0
}
fault_gate() {
    if grep -aqE "$FAULT_RE" "$1"; then echo "  !! FAULT in $1 -- the lane STOPS here:" >&2; grep -aEm3 "$FAULT_RE" "$1" >&2; exit 1; fi
    return 0
}
run_mode() { # <def|off> <cmd...>
    if [ "$1" = off ]; then shift; env GGML_GAUDI_GEMV_SP=0 "$@"
    else shift; "$@"; fi
}
knob_view() { # what the def-arm process sees (the compose transport's EMPTY must read as ON)
    note "  knob view (def arm): GGML_GAUDI_GEMV_SP=[${GGML_GAUDI_GEMV_SP-<unset>}] (off arm: the literal 0)"
}
trace_counts() { # <log> <label>
    local l="$1" lb="$2"
    printf '  trace %-16s splp_entry=%s plain_bias_entry=%s blk128bias_entry=%s unary_softplus_entry=%s mul_f32_entry=%s | [gaudi-op] UNARY=%s (all [gaudi-op]=%s)\n' \
        "$lb" "$(cnt "$l" 'launch trace: ggml_gemv_q4_0_bias_splp entry')" "$(cnt "$l" 'launch trace: ggml_gemv_q4_0_bias entry')" \
        "$(cnt "$l" 'launch trace: ggml_gemv_q4_0_blk128bias entry')" "$(cnt "$l" 'launch trace: ggml_unary_softplus entry')" \
        "$(cnt "$l" 'launch trace: ggml_mul_f32 entry')" "$(cnt "$l" '[gaudi-op] UNARY ')" "$(cnt "$l" '[gaudi-op] ')" | tee -a "$LOG"
}

battery_arm() { # $1 off|def ; the FULL battery, Q8_TRACE + OP_TRACE on so the engagement is in the same log
    local mode="$1" log rc passed
    log="$OUT/h1240sp_battery_${mode}.$REV.log"
    note "== battery $mode (full test-backend-ops, GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1) rev=$REV  $(stamp)"
    run_mode "$mode" env GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1 ./test-backend-ops test -b GAUDI0 > "$log" 2>&1
    rc=$?
    passed=$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$log" | tail -1)
    note "  battery $mode rc=$rc  [$passed]  log=$log"
    attest "$log" || { fail=1; return 1; }
    fault_gate "$log"
    grep -aE 'tests passed|backends passed' "$log" | tail -2 | sed 's/^/   /' | tee -a "$LOG"
    if [ "$rc" -eq 0 ] && [ -n "$passed" ] && grep -aq '2/2 backends passed' "$log" && ! grep -aq 'Failing tests:' "$log"; then
        note "  battery $mode GREEN (rc=0, $passed, 2/2 backends, no failing list)"
    else note "  !! battery $mode NOT green (rc=$rc / $passed / backends / failing list)"; grep -aA12 'Failing tests:' "$log" | head -14 | sed 's/^/   /' | tee -a "$LOG"; fail=1; return 1; fi
    trace_counts "$log" "$mode"
    note "  $(stamp)"
    return 0
}

bench_arm() { # $1 container id, $2 off|def  -- ONE 27B load
    local id="$1" mode="$2" log rc pre
    if wait_clean 24; then pre=$(load1); else pre=$(load1); note "  (host not quiet after 120 s: load $pre -- loading anyway, recorded)"; fi
    log="$OUT/h1240sp_bench_${id}_${mode}.$REV.log"
    loads=$((loads + 1))
    note "== bench $id $mode  pre load=$pre  load#$loads  $(stamp)"
    run_mode "$mode" ./llama-bench -m "$M27" -p 512 -n 64 -r 3 -ngl 99 -lm dio > "$log" 2>&1
    rc=$?
    note "  bench $id $mode rc=$rc log=$log  $(stamp)"
    attest "$log" || { fail=1; return 1; }
    fault_gate "$log"
    sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -aE '^\| +[0-9]' | sed 's/^/  /' | tee -a "$LOG"
    note "  build: $(sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -am1 '^build:' | cut -c1-80)"
    note "  census $(grep -a '\[gaudi-timing\] --- L10 census:' "$log" | tail -1 | sed 's/.*submitted/submitted/;s/ ---//')"
    return 0
}

cli_arm() { # $1 off|def  -- ONE 27B load, the g3 invocation + -v, stdout/stderr split
    local mode="$1" log so se rc pre nline
    if wait_clean 24; then pre=$(load1); else pre=$(load1); note "  (host not quiet after 120 s: load $pre -- loading anyway, recorded)"; fi
    log="$OUT/h1240sp_cli_${mode}.$REV.log"
    so="$OUT/h1240sp_cli_${mode}_stdout.$REV.log"
    se="$OUT/h1240sp_cli_${mode}_stderr.$REV.log"
    loads=$((loads + 1))
    note "== cli $mode  pre load=$pre  load#$loads  $(stamp)"
    run_mode "$mode" env GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1 ./llama-cli -m "$M27" -c 512 -p "$PROMPT" \
        -n 64 --ignore-eos -ngl 99 --temp 0 -st -v > "$so" 2> "$se"
    rc=$?
    # the gate log: stdout verbatim, then stderr minus what -v / OP_TRACE add
    cat "$so" > "$log"
    grep -avE "$V_RE" "$se" >> "$log"
    note "  cli $mode rc=$rc log=$log  stdout=$(stat -c %s "$so") B stderr=$(stat -c %s "$se") B  $(stamp)"
    attest "$log" || { fail=1; return 1; }
    attest "$se" >/dev/null || { fail=1; return 1; }
    fault_gate "$so"; fault_gate "$se"; fault_gate "$log"
    sed -E 's/\x1b\[[0-9;]*m//g' "$so" | grep -aE 'Prompt: .*Generation:' | tail -1 | cut -c1-120 | sed 's/^/  /' | tee -a "$LOG"
    nline=$(sed -E 's/\x1b\[[0-9;]*m//g' "$so" | grep -acE "^> $PROMPT\s*$")
    note "  stdout capture: echo lines=$nline; lines between the echo and the perf line = $(sed -E 's/\x1b\[[0-9;]*m//g' "$so" | awk -v p="> $PROMPT" 'BEGIN{s=0;n=0} {gsub(/\r/,""); if (s==0 && $0==p) {s=1; next} if (s==1 && $0 ~ /^\[ Prompt:/) {s=2; next} if (s==1) n++} END{print n}') (the generated text)"
    note "  stderr capture: -v log lines dropped from the gate log = $(grep -acE '[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+ [A-Z] ' "$se"); [gaudi-op]/[gaudi-hostmap]/[gaudi-d4] lines dropped = $(grep -acE '^\[gaudi-(op|hostmap|d4)\] ' "$se"); lines kept = $(grep -acvE "$V_RE" "$se"); attestation kept = $(grep -ac '\[gaudi-device\] hlthunk launcher: card' "$log")"
    note "  census $(grep -a '\[gaudi-timing\] --- L10 census:' "$se" | tail -1 | sed 's/.*census:/census:/;s/ ---//')"
    trace_counts "$se" "$mode"
    printf '  per decode token (%s): splp=%s plain_bias=%s unary_softplus=%s [gaudi-op]UNARY=%s\n' "$NTOK" \
        "$(pertok "$(cnt "$se" 'launch trace: ggml_gemv_q4_0_bias_splp entry')")" "$(pertok "$(cnt "$se" 'launch trace: ggml_gemv_q4_0_bias entry')")" \
        "$(pertok "$(cnt "$se" 'launch trace: ggml_unary_softplus entry')")" "$(pertok "$(cnt "$se" '[gaudi-op] UNARY ')")" | tee -a "$LOG"
    note "  prompt tokens: $(grep -aoE 'n_prompt_tokens[ =:]+[0-9]+|n_tokens = [0-9]+|[0-9]+ tokens' "$se" | head -3 | tr '\n' ';')"
    return 0
}

lut_gate
knob_view
case "$PART" in
    battery) battery_arm off || exit 1; battery_arm def || exit 1 ;;
    A)  bench_arm A off || exit 1; bench_arm A def || exit 1 ;;
    B)  bench_arm B def || exit 1; bench_arm B off || exit 1 ;;
    C)  cli_arm def || exit 1; cli_arm off || exit 1 ;;
esac
[ "$fail" -eq 0 ] && note "[h1240sp $PART] done, all gates green (27B loads=$loads)" || { note "[h1240sp $PART] done WITH FAILURES (fail=$fail, 27B loads=$loads)"; exit 1; }
