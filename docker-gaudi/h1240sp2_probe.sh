#!/bin/bash
# h1240sp2 -- the card gate for the SCOPED SOFTPLUS claim (dev 6c2125a559, in the
# build tree at the rev named on the command line). Successor of
# docker-gaudi/h1240sp_probe.sh (the first gate: dev 739169707 at 68a99fab73,
# FAIL by the text gate, reverted) with ONE change of shape: the text gate's cli
# arms run UNTRACED, and the engagement census runs on its own TRACED pair, so
# no gate log is ever reconstructed from a traced run again (that was the first
# gate's strongest objection). This driver only records; the verdict is
# docker-gaudi/ship_gate.sh and the pre-registered hard checks are the greps
# named below on the fetched logs.
#
#   baseline arm  off  = the old behaviour, GGML_GAUDI_GEMV_SP=0 (set INSIDE the
#                        in-container command, never through compose)
#   candidate arm def  = the flagless default: the knob is left exactly as the
#                        compose transport hands it over (an unset host variable
#                        arrives EMPTY); the candidate's sp_fuse parse must read
#                        that EMPTY as ON -- the defect's own case, so the def
#                        arm does NOT `env -u` the variable; the view is recorded.
#
# Parts (one container each; <= 2 x 27B loads per container):
#   battery  battery off -> battery def                          (0 loads)
#            the FULL test-backend-ops battery with GGML_GAUDI_Q8_TRACE=1 and
#            GGML_GAUDI_OP_TRACE=1 (logging only; the [gaudi-op] claim lines
#            print only under OP_TRACE). A candidate that runs MORE tests is OK.
#   A        bench A off -> bench A def                          (2 loads)
#   B        bench B def -> bench B off                          (2 loads)
#   C        cli def -> cli off, UNTRACED: the h1234 g3 invocation verbatim (no
#            -v, no trace knob), stdout+stderr merged into the gate log exactly
#            as the stored reference h1234_g3_cli_on.102644a76b.log was (2 loads)
#   D        cli def -> cli off, TRACED: the same invocation + -v +
#            GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1, stdout/stderr split.
#            The counts only -- nothing here is a gate log.             (2 loads)
#
# Files (<rev> = build_rev.txt):
#   the gate logs (ship_gate.sh's names, unchanged from the first gate):
#     h1240sp_battery_{off,def}.<rev>.log
#     h1240sp_bench_{A_off,A_def,B_def,B_off}.<rev>.log
#     h1240sp_cli_{def,off}.<rev>.log                 (UNTRACED, merged)
#   the traced pair (counts only):
#     h1240sp_clitrace_{def,off}_{stdout,stderr}.<rev>.log
#   this driver's summary: h1240sp2_<part>.<rev>.log
# Nothing is overwritten: any existing target of the part stops the run (exit 4).
#
# Pre-registered hard checks (greps on the fetched logs; each one alone forces FAIL):
#   HC1 standalone softplus in the model run = 0, over the WHOLE traced def run
#        (prefill, warm-up, decode):
#        grep -aFc 'launch trace: ggml_unary_softplus entry' h1240sp_clitrace_def_stderr.<rev>.log
#      -> 0. Any nonzero count = a claimed node ran unfused (the standalone,
#      inexact body). The battery launches the standalone body BY DESIGN (its op
#      tests); that log is not this check.
#   HC2 engagement (the traced pair):
#        def: 'launch trace: ggml_gemv_q4_0_bias_splp entry' > 0 (~48 per traced
#             decode graph); the plain 'launch trace: ggml_gemv_q4_0_bias entry'
#             count lower than on off by the same amount; the SOFTPLUS CPU island
#             = the d2h lines 'get_tensor: ' ... '(ADD)': 48/token on off, 0 on
#             def; '[gaudi-op] UNARY ' > 0 on def, 0 on off.
#        NOTE (the scoped candidate's own design): sp_fusable() needs x->ne[1]==1,
#        so every n_tok > 1 graph (warm-up, prompt chunks) keeps SOFTPLUS as a
#        host island. The driver prints the island split BEFORE / AFTER the first
#        decode-step marker ('slot process_toke') beside the total so the
#        per-decode-token number is read on its own.
#   HC3 text: def == off == the stored pre-fix default, on logs filtered of
#        [gaudi-...] chatter and ANSI (build_check/h1237/i4_census/filter_cli.py,
#        then docker-gaudi/tools/cli_text_diff.py).
#   HC4 battery: both arms all-pass.
#
# Flagless shipped regime (h1234_g3.sh / h1237_i4_probe.sh / h1240sp_probe.sh):
#   bench: llama-bench -m $M27 -p 512 -n 64 -r 3 -ngl 99 -lm dio          (no -nkvo)
#   cli:   llama-cli -m $M27 -c 512 -p "The capital of France is" -n 64
#          --ignore-eos -ngl 99 --temp 0 -st                                (no -nkvo)
#
# Transport: copy this script into build_gaudi/ before the sync and run it as
# ONE in-container command:
#   ./docker-gaudi/run_device.sh --host <h> -- ./h1240sp2_probe.sh <rev> <part>
# It REFUSES to run unless build_rev.txt starts with <rev>.
#
# Usage: ./h1240sp2_probe.sh <rev> battery|A|B|C|D
set -u

WANT_REV="${1:-}"
PART="${2:-}"
[ -n "$WANT_REV" ] || { echo "usage: $0 <rev> battery|A|B|C|D   (<rev>: the dev short hash build_rev.txt must start with)" >&2; exit 1; }

[ -d /mnt/build_gaudi ] || { echo "h1240sp2: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
case "$REV" in
    "$WANT_REV"*) ;;
    *) echo "h1240sp2: build_rev.txt='$REV' does not start with '$WANT_REV' -- refusing to run (re-sync first)" >&2
       exit 1 ;;
esac
case "$PART" in
    battery|A|B|C|D) ;;
    *) echo "usage: $0 <rev> battery|A|B|C|D" >&2; exit 2 ;;
esac

OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1240sp2_${PART}.$REV.log"
# nothing is overwritten: every file this part writes must be absent
targets() {
    case "$PART" in
        battery) echo "h1240sp_battery_off h1240sp_battery_def" ;;
        A)       echo "h1240sp_bench_A_off h1240sp_bench_A_def" ;;
        B)       echo "h1240sp_bench_B_def h1240sp_bench_B_off" ;;
        C)       echo "h1240sp_cli_def h1240sp_cli_off" ;;
        D)       echo "h1240sp_clitrace_def_stdout h1240sp_clitrace_def_stderr h1240sp_clitrace_off_stdout h1240sp_clitrace_off_stderr" ;;
    esac
}
for t in $(targets) "h1240sp2_${PART}"; do
    [ -e "$OUT/$t.$REV.log" ] && { echo "h1240sp2: $OUT/$t.$REV.log exists -- nothing is overwritten (exit 4)" >&2; exit 4; }
done
: > "$LOG"
export LD_LIBRARY_PATH="/mnt/build_gaudi:${LD_LIBRARY_PATH:-}"
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels

M27=models/Qwen3.8-27B-q4.gguf
PROMPT="The capital of France is"
NTOK=64                                   # -n 64 --ignore-eos: 64 decode tokens
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|completion STALLED|Device or resource busy|hlthunk_device_memory_alloc failed|spills to VLM|no usable device|segmentation|PAGE_FAULT|ggml_abort'
fail=0; loads=0
note() { echo "$@" | tee -a "$LOG"; }
load1() { awk '{print $1}' /proc/loadavg; }
stamp() { echo "host: load $(load1) (5m $(awk '{print $2}' /proc/loadavg) 15m $(awk '{print $3}' /proc/loadavg))  $(grep MemAvailable /proc/meminfo)"; }
# the 27B load on a 14 GB host: wait for a quiet machine before each load
wait_clean() { local i=0 max="${1:-24}" l; while [ "$i" -lt "$max" ]; do l=$(load1); awk "BEGIN{exit !($l < 1.0)}" && return 0; sleep 5; i=$((i + 1)); done; return 1; }
pre_load() { # prints the load; the not-quiet note goes to the summary log and stderr only (this runs in $(...))
    if ! wait_clean 24; then note "  (host not quiet after 120 s: load $(load1) -- loading anyway, recorded)" >&2; fi
    load1
}
cnt() { local n; n=$(grep -aFc -- "$2" "$1" 2>/dev/null); echo "${n:-0}"; }   # FIXED strings ("[gaudi-op]" is a bracket expression in BRE)
island() { grep -a 'get_tensor: ' "$1" 2>/dev/null | grep -aFc '(ADD)'; }     # the SOFTPLUS CPU island: the (ADD) d2h copies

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
    printf '  trace %-16s splp_entry=%s plain_bias_entry=%s blk128bias_entry=%s unary_softplus_entry=%s mul_f32_entry=%s | [gaudi-op] UNARY=%s (all [gaudi-op]=%s) | (ADD) d2h=%s\n' \
        "$lb" "$(cnt "$l" 'launch trace: ggml_gemv_q4_0_bias_splp entry')" "$(cnt "$l" 'launch trace: ggml_gemv_q4_0_bias entry')" \
        "$(cnt "$l" 'launch trace: ggml_gemv_q4_0_blk128bias entry')" "$(cnt "$l" 'launch trace: ggml_unary_softplus entry')" \
        "$(cnt "$l" 'launch trace: ggml_mul_f32 entry')" "$(cnt "$l" '[gaudi-op] UNARY ')" "$(cnt "$l" '[gaudi-op] ')" "$(island "$l")" | tee -a "$LOG"
}
island_split() { # <stderr> <label> -- the (ADD) d2h island before / after the first decode-step marker
    local l="$1" lb="$2" m
    m=$(grep -anE 'slot +process_toke' "$l" | head -1 | cut -d: -f1)
    if [ -n "$m" ]; then
        printf '  island %-16s (ADD) d2h total=%s | before the first decode-step marker (stderr line %s) = %s | after = %s | decode steps logged = %s\n' \
            "$lb" "$(island "$l")" "$m" "$(head -n "$m" "$l" | grep -a 'get_tensor: ' | grep -aFc '(ADD)')" \
            "$(tail -n +"$((m + 1))" "$l" | grep -a 'get_tensor: ' | grep -aFc '(ADD)')" "$(grep -acE 'slot +process_toke' "$l")" | tee -a "$LOG"
    else
        printf '  island %-16s (ADD) d2h total=%s | (no decode-step marker found)\n' "$lb" "$(island "$l")" | tee -a "$LOG"
    fi
}
text_lines() { # <merged log> -- the generated text's line count between the echo and the perf line
    sed -E 's/\x1b\[[0-9;]*m//g' "$1" | awk -v p="> $PROMPT" 'BEGIN{s=0;n=0} {gsub(/\r/,""); if (s==0 && $0==p) {s=1; next} if (s==1 && $0 ~ /^\[ Prompt:/) {s=2; next} if (s==1) n++} END{print n}'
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
    pre=$(pre_load)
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

cli_arm() { # $1 def|off  -- ONE 27B load, the h1234 g3 invocation verbatim: UNTRACED, stdout+stderr merged
    local mode="$1" log rc pre
    pre=$(pre_load)
    log="$OUT/h1240sp_cli_${mode}.$REV.log"
    loads=$((loads + 1))
    note "== cli $mode (UNTRACED, the g3 invocation)  pre load=$pre  load#$loads  $(stamp)"
    run_mode "$mode" ./llama-cli -m "$M27" -c 512 -p "$PROMPT" -n 64 --ignore-eos -ngl 99 --temp 0 -st > "$log" 2>&1
    rc=$?
    note "  cli $mode rc=$rc log=$log  bytes=$(stat -c %s "$log")  $(stamp)"
    attest "$log" || { fail=1; return 1; }
    fault_gate "$log"
    sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -aE 'Prompt: .*Generation:' | tail -1 | cut -c1-120 | sed 's/^/  /' | tee -a "$LOG"
    note "  generated text: lines between the echo and the perf line = $(text_lines "$log") (compared offline on FILTERED logs)"
    note "  census $(grep -a '\[gaudi-timing\] --- L10 census:' "$log" | tail -1 | sed 's/.*census:/census:/;s/ ---//')"
    note "  untraced proof: 'launch trace:' lines=$(cnt "$log" 'launch trace: ') [gaudi-op] lines=$(cnt "$log" '[gaudi-op] ') -v log lines=$(grep -acE '[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+ [A-Z] ' "$log") (all must be 0)"
    return 0
}

clitrace_arm() { # $1 def|off  -- ONE 27B load, the same invocation + -v + Q8_TRACE + OP_TRACE, stdout/stderr split (the counts only)
    local mode="$1" so se rc pre
    pre=$(pre_load)
    so="$OUT/h1240sp_clitrace_${mode}_stdout.$REV.log"
    se="$OUT/h1240sp_clitrace_${mode}_stderr.$REV.log"
    loads=$((loads + 1))
    note "== cli $mode (TRACED: -v GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1)  pre load=$pre  load#$loads  $(stamp)"
    run_mode "$mode" env GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1 ./llama-cli -m "$M27" -c 512 -p "$PROMPT" \
        -n 64 --ignore-eos -ngl 99 --temp 0 -st -v > "$so" 2> "$se"
    rc=$?
    note "  cli $mode rc=$rc stdout=$so ($(stat -c %s "$so") B) stderr=$se ($(stat -c %s "$se") B)  $(stamp)"
    attest "$se" || { fail=1; return 1; }
    fault_gate "$so"; fault_gate "$se"
    sed -E 's/\x1b\[[0-9;]*m//g' "$so" | grep -aE 'Prompt: .*Generation:' | tail -1 | cut -c1-120 | sed 's/^/  /' | tee -a "$LOG"
    note "  census $(grep -a '\[gaudi-timing\] --- L10 census:' "$se" | tail -1 | sed 's/.*census:/census:/;s/ ---//')"
    trace_counts "$se" "$mode"
    trace_counts "$so" "${mode}-stdout"
    island_split "$se" "$mode"
    note "  prompt tokens: $(grep -aoE 'n_tokens = [0-9]+' "$se" | sort | uniq -c | sort -rn | head -4 | awk '{printf "%sx%s ", $1, $4}')"
    return 0
}

lut_gate
knob_view
case "$PART" in
    battery) battery_arm off || exit 1; battery_arm def || exit 1 ;;
    A)  bench_arm A off || exit 1; bench_arm A def || exit 1 ;;
    B)  bench_arm B def || exit 1; bench_arm B off || exit 1 ;;
    C)  cli_arm def || exit 1; cli_arm off || exit 1 ;;
    D)  clitrace_arm def || exit 1; clitrace_arm off || exit 1 ;;
esac
[ "$fail" -eq 0 ] && note "[h1240sp2 $PART] done, driver gates green (attestation / no fault / battery; the hard checks HC1-HC4 are read offline) (27B loads=$loads)" || { note "[h1240sp2 $PART] done WITH FAILURES (fail=$fail, 27B loads=$loads)"; exit 1; }
