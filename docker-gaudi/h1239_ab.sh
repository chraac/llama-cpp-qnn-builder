#!/bin/bash
# h1239 -- item 4: the 27B token A/B of the reader-only FUSED residual body.
# dev registers ggml_gemv_q4_0_blk128bias_xr (the shipped fused body
# ggml_gemv_q4_0_blk128bias with its per-block x_d scalar load replaced by one
# 64-lane x_d tensor read per 64 blocks + a lane broadcast; card-proven
# byte-identical model-free, h1239 items 0-2) behind
# GGML_GAUDI_Q4_XD_IN_PLANE_BIAS, DEFAULT OFF (only the literal "1" is on).
# This driver only records; the verdict is docker-gaudi/ship_gate.sh (h1243).
#
# SUPERSEDED by the flip (2026-12-03): the gate at dev ac0e1b7319 SHIPPED
# (tg64 +4.66 % A / +3.78 % B outside the 2.00 % band, pp +0.24/+0.69 %,
# battery 1237/1237 both, text d7a04dbe... identical), and the knob now
# defaults ON -- the literal "0" is the off arm. This script's "def" arm is
# therefore the xr body and its "bias" arm duplicates it. Run it only against a
# pre-flip build; the pre-flip gate logs are the record.
#
#   baseline arm def  = the flagless default. The knob is left exactly as the
#                       compose transport hands it over -- an UNSET host
#                       variable arrives EMPTY, and the default-OFF parse must
#                       read that EMPTY as OFF. So the def arm does NOT `env -u`
#                       the variable; the process view is recorded, and a
#                       transport that delivers a non-empty value is REFUSED
#                       (the def arm would silently be the bias arm).
#   candidate arm bias= GGML_GAUDI_Q4_XD_IN_PLANE_BIAS=1, set INSIDE the
#                       in-container command (never through compose).
#
# Parts (ONE container each; <= 2 x 27B loads per container -- the card host
# has 14 GB RAM and the 27B is 14.63 GiB):
#   battery   the FULL test-backend-ops battery, def then bias            (0 loads)
#   A         bench A def -> bench A bias                                 (2 loads)
#   B         bench B bias -> bench B def   (the reversed order)          (2 loads)
#   C         cli def -> cli bias, greedy, the h1234 g3 flags, no -v      (2 loads)
#             (the text gate's two logs)
#   T         traced cli def -> traced bias: the SAME g3 invocation with -v
#             + GGML_GAUDI_Q8_TRACE=1 + GGML_GAUDI_OP_TRACE=1, stdout and
#             stderr captured separately (the engagement census)          (2 loads)
#   8 loads in all, 5 containers.
#
# Flagless shipped regime (h1238d_ab.sh / h1240sp_probe.sh, verbatim):
#   bench: llama-bench -m $M27 -p 512 -n 64 -r 3 -ngl 99 -lm dio          (no -nkvo)
#   cli:   llama-cli -m $M27 -c 512 -p "The capital of France is" -n 64
#          --ignore-eos -ngl 99 --temp 0 -st                              (no -nkvo)
#
# ENGAGEMENT (the T part; the launch trace is an INFO line, which llama-cli
# drops without -v -- common/log.cpp: INFO = LOG_LEVEL_TRACE; tools/cli sets
# LOG_LEVEL_ERROR -- so the two traced loads carry it). Counted in the stderr
# capture, per arm:
#   launch trace: ggml_gemv_q4_0_blk128bias_xr entry    -- must be 0 on def,
#                                                                > 0 on bias
#                                                                (~128 per TRACED decode
#                                                                graph: the L10 pass
#                                                                cache replays the rest,
#                                                                so a 64-token run traces
#                                                                only ~2-3 decode graphs --
#                                                                h1240sp def: 257 plain
#                                                                entries; h1237: 380)
#   launch trace: ggml_gemv_q4_0_blk128bias entry       -- the plain fused body;
#                                                                must fall on bias by
#                                                                the SAME amount the xr
#                                                                entries rise (2 % band)
#   "Q4 xd-in-plane BIAS ON|OFF"                       -- the knob's own once-per-process
#                                                                log line (the parse proof)
# A count that breaks a rule FAILS the part (exit 1) -- a bench pair whose
# candidate never engaged is not a measurement.
#
# WHY -v AND THE SPLIT CAPTURE (h1240): the gate log for the text diff must be
# the plain form, so the text gate's logs (part C) carry NO -v; the traced
# loads (part T) are a separate pair whose stdout/stderr raw captures are kept
# beside a built gate-shaped log (stdout verbatim + stderr minus what -v and
# OP_TRACE add), so the T pair is ALSO a text witness.
#
# The batteries run with GGML_GAUDI_Q8_TRACE=1 AND GGML_GAUDI_OP_TRACE=1 (logging
# only) so the engagement names are in the battery logs too.
#
# Transport: copy this script into build_gaudi/ before the sync and run it as
# ONE in-container command:
#   ./docker-gaudi/run_device.sh --host <h> -- ./h1239_ab.sh <rev> <part>
# It REFUSES to run unless build_rev.txt starts with <rev>.
#
# Verdict (after the logs are fetched into run_logs/gaudi/device/):
#   bash docker-gaudi/ship_gate.sh --logs run_logs/gaudi/device \
#        --prefix h1239 --baseline def --candidate bias --rev <rev> \
#        --battery-prefix h1239_battery --cli-prefix h1239_cli
#   (--orders A:B is the default: A ran baseline->candidate, B candidate->baseline.)
#   The plan's pre-registered ship bar is tg64 >= +2.0 % in BOTH orders with
#   non-overlapping 2-sd bands, pp512 >= -1 %, battery equal; the tool's band
#   is max(2 x pooled sd, --bar-percent) with --bar-percent defaulting to 1.2,
#   so the plan's bar is `--bar-percent 2.0`. The plan's kill (< +1.0 % either
#   order) is inside the tool's EQUAL/NO-SHIP verdicts.
#
# Usage: ./h1239_ab.sh <rev> battery|A|B|C|T
set -u

WANT_REV="${1:-}"
PART="${2:-}"
[ -n "$WANT_REV" ] || { echo "usage: $0 <rev> battery|A|B|C|T   (<rev>: the dev short hash build_rev.txt must start with)" >&2; exit 1; }

[ -d /mnt/build_gaudi ] || { echo "h1239_ab: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
case "$REV" in
    "$WANT_REV"*) ;;
    *) echo "h1239_ab: build_rev.txt='$REV' does not start with '$WANT_REV' -- refusing to run (re-sync first)" >&2
       exit 1 ;;
esac
case "$PART" in
    battery|A|B|C|T) ;;
    *) echo "usage: $0 <rev> battery|A|B|C|T" >&2; exit 2 ;;
esac
# the ELF must be in the synced tree: the dispatch names it by file
[ -f kernels/gemv_q4_0_blk128bias_xr_gaudi2.o ] || { echo "h1239_ab: kernels/gemv_q4_0_blk128bias_xr_gaudi2.o is not in the synced tree -- this build predates the registration" >&2; exit 1; }

KNOB=GGML_GAUDI_Q4_XD_IN_PLANE_BIAS
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1239_ab_${PART}.$REV.log"; : > "$LOG"
export LD_LIBRARY_PATH="/mnt/build_gaudi:${LD_LIBRARY_PATH:-}"
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels

M27=models/Qwen3.8-27B-q4.gguf
PROMPT="The capital of France is"
NTOK=64                                   # -n 64 --ignore-eos: 64 decode tokens
PERGRAPH=128                              # fused residual launches per decode graph (64 x k=17408 + 64 x k=6144)
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|completion STALLED|Device or resource busy|hlthunk_device_memory_alloc failed|spills to VLM|no usable device|segmentation|PAGE_FAULT|ggml_abort'
# the lines -v / OP_TRACE add to stderr (see the header): dropped when the gate-shaped
# log is built. The prefix match is UNANCHORED: the spinner shares a line with the
# first log lines under -v (measured on h1238_ab_cli_defv.c7fe10a43c.log).
V_RE='[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+ [A-Z] |^\[gaudi-(op|hostmap|d4)\] '
XR_NAME='launch trace: ggml_gemv_q4_0_blk128bias_xr entry'
PL_NAME='launch trace: ggml_gemv_q4_0_blk128bias entry'
fail=0; loads=0
note() { echo "$@" | tee -a "$LOG"; }
load1() { awk '{print $1}' /proc/loadavg; }
stamp() { echo "host: load $(load1) (5m $(awk '{print $2}' /proc/loadavg) 15m $(awk '{print $3}' /proc/loadavg))  $(grep MemAvailable /proc/meminfo)"; }
# the 27B load on a 14 GB host: wait for a quiet machine before each load
wait_clean() { local i=0 max="${1:-24}" l; while [ "$i" -lt "$max" ]; do l=$(load1); awk "BEGIN{exit !($l < 1.0)}" && return 0; sleep 5; i=$((i+1)); done; return 1; }
cnt() { local n; n=$(grep -aFc -- "$2" "$1" 2>/dev/null); echo "${n:-0}"; }   # FIXED strings ("[gaudi-op]" is a bracket expression in BRE); grep -c prints 0 itself on no match
pergraph() { awk -v n="$1" -v g="$PERGRAPH" 'BEGIN{printf "%.2f", n/g}'; }   # in 128-launch decode graphs (the pass cache replays the rest)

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
run_mode() { # <def|bias> <cmd...>
    if [ "$1" = bias ]; then shift; env GGML_GAUDI_Q4_XD_IN_PLANE_BIAS=1 "$@"
    else shift; "$@"; fi   # def: the transport's own view (UNSET -> EMPTY) is the flagless default
}
knob_view() { # what the def-arm process sees; a non-empty transport value would turn def into bias
    local v="${GGML_GAUDI_Q4_XD_IN_PLANE_BIAS-<unset>}"
    note "  knob view (def arm): $KNOB=[$v] (bias arm: the literal 1, set in-container)"
    case "$v" in
        '<unset>'|'') ;;
        *) echo "  !! $KNOB=[$v] arrived through the transport -- the def arm would not be the flagless default. Unset it on the host and re-run." >&2
           note "  !! REFUSED: $KNOB=[$v] arrived through the transport"
           exit 1 ;;
    esac
}
knob_line() { # <log> -- the knob's once-per-process log line (INFO: needs -v)
    grep -a 'Q4 xd-in-plane BIAS' "$1" | head -2 | sed 's/^[0-9.]* [A-Z] //' | sed 's/^/  /' | tee -a "$LOG"
}
trace_counts() { # <stderr capture> <label>
    local l="$1" lb="$2" xr pl
    xr=$(cnt "$l" "$XR_NAME"); pl=$(cnt "$l" "$PL_NAME")
    printf '  trace %-5s xr_entry=%s (%s graphs) plain_bias_entry=%s (%s graphs) | [gaudi-op] all=%s\n' \
        "$lb" "$xr" "$(pergraph "$xr")" "$pl" "$(pergraph "$pl")" "$(cnt "$l" '[gaudi-op] ')" | tee -a "$LOG"
}

battery_arm() { # $1 def|bias ; the FULL battery, Q8_TRACE + OP_TRACE on so the engagement is in the same log
    local mode="$1" log rc passed
    log="$OUT/h1239_battery_${mode}.$REV.log"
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

bench_arm() { # $1 container id, $2 def|bias  -- ONE 27B load
    local id="$1" mode="$2" log rc pre
    if wait_clean 24; then pre=$(load1); else pre=$(load1); note "  (host not quiet after 120 s: load $pre -- loading anyway, recorded)"; fi
    log="$OUT/h1239_bench_${id}_${mode}.$REV.log"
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

cli_arm() { # $1 def|bias  -- ONE 27B load, the g3 invocation, NO -v (the text gate's log)
    local mode="$1" log rc pre
    if wait_clean 24; then pre=$(load1); else pre=$(load1); note "  (host not quiet after 120 s: load $pre -- loading anyway, recorded)"; fi
    log="$OUT/h1239_cli_${mode}.$REV.log"
    loads=$((loads + 1))
    note "== cli $mode  pre load=$pre  load#$loads  $(stamp)"
    run_mode "$mode" ./llama-cli -m "$M27" -c 512 -p "$PROMPT" \
        -n 64 --ignore-eos -ngl 99 --temp 0 -st > "$log" 2>&1
    rc=$?
    note "  cli $mode rc=$rc log=$log  $(stamp)"
    attest "$log" || { fail=1; return 1; }
    fault_gate "$log"
    sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -aE 'Prompt: .*Generation:' | tail -1 | cut -c1-120 | sed 's/^/  /' | tee -a "$LOG"
    note "  census $(grep -a '\[gaudi-timing\] --- L10 census:' "$log" | tail -1 | sed 's/.*census:/census:/;s/ ---//')"
    return 0
}

traced_arm() { # $1 def|bias  -- ONE 27B load, the g3 invocation + -v, Q8_TRACE + OP_TRACE, stdout/stderr split
    local mode="$1" log so se rc pre
    if wait_clean 24; then pre=$(load1); else pre=$(load1); note "  (host not quiet after 120 s: load $pre -- loading anyway, recorded)"; fi
    log="$OUT/h1239_trace_${mode}.$REV.log"
    so="$OUT/h1239_trace_${mode}_stdout.$REV.log"
    se="$OUT/h1239_trace_${mode}_stderr.$REV.log"
    loads=$((loads + 1))
    note "== traced $mode  pre load=$pre  load#$loads  $(stamp)"
    run_mode "$mode" env GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1 ./llama-cli -m "$M27" -c 512 -p "$PROMPT" \
        -n 64 --ignore-eos -ngl 99 --temp 0 -st -v > "$so" 2> "$se"
    rc=$?
    # the gate-shaped log: stdout verbatim, then stderr minus what -v / OP_TRACE add
    cat "$so" > "$log"
    grep -avE "$V_RE" "$se" >> "$log"
    note "  traced $mode rc=$rc log=$log  stdout=$(stat -c %s "$so") B stderr=$(stat -c %s "$se") B  $(stamp)"
    attest "$se" >/dev/null || { fail=1; return 1; }
    fault_gate "$so"; fault_gate "$se"; fault_gate "$log"
    sed -E 's/\x1b\[[0-9;]*m//g' "$so" | grep -aE 'Prompt: .*Generation:' | tail -1 | cut -c1-120 | sed 's/^/  /' | tee -a "$LOG"
    note "  stderr capture: -v log lines dropped from the gate log = $(grep -acE '[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+ [A-Z] ' "$se"); [gaudi-op]/[gaudi-hostmap]/[gaudi-d4] lines dropped = $(grep -acE '^\[gaudi-(op|hostmap|d4)\] ' "$se"); lines kept = $(grep -acvE "$V_RE" "$se")"
    knob_line "$se"
    trace_counts "$se" "$mode"
    return 0
}

engagement_gate() { # the T part's verdict from the two stderr captures
    local se_d="$OUT/h1239_trace_def_stderr.$REV.log" se_b="$OUT/h1239_trace_bias_stderr.$REV.log"
    local xr_d pl_d xr_b pl_d rise fall
    xr_d=$(cnt "$se_d" "$XR_NAME"); pl_d=$(cnt "$se_d" "$PL_NAME")
    xr_b=$(cnt "$se_b" "$XR_NAME"); pl_b=$(cnt "$se_b" "$PL_NAME")
    rise=$((xr_b - xr_d)); fall=$((pl_d - pl_b))
    note "engagement: def xr=$xr_d plain=$pl_d | bias xr=$xr_b plain=$pl_b | xr rise=$rise ($(pergraph "$rise") graphs of $PERGRAPH) plain fall=$fall"
    local ok=1
    [ "$xr_d" -eq 0 ] || { note "  !! FAIL: the def arm launched ggml_gemv_q4_0_blk128bias_xr $xr_d time(s) -- the default is not today's body"; ok=0; }
    [ "$xr_b" -gt 0 ] || { note "  !! FAIL: the bias arm never launched ggml_gemv_q4_0_blk128bias_xr -- not engaged"; ok=0; }
    # the plain fused body's entries must fall by the amount the xr entries rose (2 % band)
    if [ "$rise" -gt 0 ]; then
        awk -v r="$rise" -v f="$fall" 'BEGIN{d = (r > f) ? r - f : f - r; exit !(d <= 0.02 * r + 8)}' \
            || { note "  !! FAIL: the plain body fell by $fall but xr rose by $rise -- not the same launches"; ok=0; }
    fi
    # the knob's own log line: OFF on def, ON on bias (the parse proof)
    grep -aq 'Q4 xd-in-plane BIAS OFF' "$se_d" || { note "  !! FAIL: no 'Q4 xd-in-plane BIAS OFF' line on the def arm"; ok=0; }
    grep -aq 'Q4 xd-in-plane BIAS ON' "$se_b" || { note "  !! FAIL: no 'Q4 xd-in-plane BIAS ON' line on the bias arm"; ok=0; }
    if [ "$ok" -eq 1 ]; then note "engagement: GREEN (def xr=0, bias xr=$xr_b = $(pergraph "$xr_b") traced graphs, plain fused fell by the same $fall, knob lines OFF/ON)"
    else note "engagement: RED"; fail=1; fi
}

lut_gate
knob_view
case "$PART" in
    battery) battery_arm def || exit 1; battery_arm bias || exit 1 ;;
    A)  bench_arm A def || exit 1; bench_arm A bias || exit 1 ;;
    B)  bench_arm B bias || exit 1; bench_arm B def || exit 1 ;;
    C)  cli_arm def || exit 1; cli_arm bias || exit 1 ;;
    T)  traced_arm def || exit 1; traced_arm bias || exit 1; engagement_gate ;;
esac
[ "$fail" -eq 0 ] && note "[h1239_ab $PART] done, all gates green (27B loads=$loads)" || { note "[h1239_ab $PART] done WITH FAILURES (fail=$fail, 27B loads=$loads)"; exit 1; }
