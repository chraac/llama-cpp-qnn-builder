#!/bin/bash
# h1237 item 4: the reader-only decode body (ggml_gemv_q4_0_blk128shuf_xr, the
# GGML_GAUDI_Q4_XD_IN_PLANE=xr state) registered as the knob's third state --
# engagement, battery, reversed 27B A/B and greedy text. Runs INSIDE the device
# container, cwd /mnt/build_gaudi (one container per part; run_device.sh's
# `-- ./h1237_i4_probe.sh <part>` form).
#
#   A   battery default -> battery xr (Q8_TRACE on: the engagement lines),
#       bench default -> bench xr                                 (2 model loads)
#   B   bench xr -> bench default                                 (2 model loads)
#   C   cli xr -> cli default (greedy; compared offline on FILTERED logs)(2)
#   E   engagement only: MUL_MAT op tests with Q8_TRACE, default then xr (0)
#
# 27B loads: A 2 + B 2 + C 2 = 6 (<= 6 total, <= 2 per container). One process
# per arm (the knob is read once per process). The xr arm sets the knob INSIDE
# the in-container command; the default arm removes it (env -u), so compose's
# forwarded EMPTY never reaches the process as a value.
#
# Flagless shipped regime, exactly the h1234 g3 invocation (the one that
# produced the reference text d7a04dbe...):
#   bench: llama-bench -p 512 -n 64 -r 3 -ngl 99 -lm dio   (no -nkvo)
#   cli:   llama-cli -m $M27 -c 512 -p "The capital of France is" -n 64
#          --ignore-eos -ngl 99 --temp 0 -st                (no -nkvo)
#
# Decision rule (pre-registered by the orchestrator; this script only records):
#   EXACT          battery passes in xr AND the greedy text == the default's
#   NON-REGRESSION xr within -1.0 % of the default on tg64 in BOTH orders
#   DEFAULT FLIP   xr >= +1.5 % in BOTH orders (outside the 16.09-16.49 spread);
#                  anything inside the band is EQUAL -- no default moves
#   SLOWER         xr below -1.0 % in both orders
set -u
[ -d /mnt/build_gaudi ] || { echo "h1237i4: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
export LD_LIBRARY_PATH="/mnt/build_gaudi:${LD_LIBRARY_PATH:-}"
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels

PART="${1:-}"
LOG="$OUT/h1237_i4_${PART:-x}.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
PROMPT="The capital of France is"

FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|completion STALLED|Device or resource busy|hlthunk_device_memory_alloc failed|spills to VLM|no usable device|segmentation|PAGE_FAULT|ggml_abort'
fail=0
note() { echo "$@" | tee -a "$LOG"; }
load1() { awk '{print $1}' /proc/loadavg; }
stamp() { echo "host: load $(load1) (5m $(awk '{print $2}' /proc/loadavg) 15m $(awk '{print $3}' /proc/loadavg))  $(grep MemAvailable /proc/meminfo)"; }
# the 27B load on a 14 GB host: wait for a quiet machine before each load
wait_clean() { local i=0 max="${1:-24}" l; while [ "$i" -lt "$max" ]; do l=$(load1); awk "BEGIN{exit !($l < 1.0)}" && return 0; sleep 5; i=$((i+1)); done; return 1; }

lut_gate() {
    [ -f /mnt/build_gaudi/kernels/gemv_q4_0_blk128shuf_xr_gaudi2.o ] \
        || { echo "  !! kernels/gemv_q4_0_blk128shuf_xr_gaudi2.o missing from the staged tree -- refusing" >&2; exit 1; }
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
run_mode() { # <def|xr> <cmd...>
    if [ "$1" = xr ]; then shift; GGML_GAUDI_Q4_XD_IN_PLANE=xr "$@";
    else shift; env -u GGML_GAUDI_Q4_XD_IN_PLANE "$@"; fi
}
knob_lines() { # <log> -- the once-per-process knob lines (INFO: -v / op tests only)
    grep -aE 'Q4 xd-in-plane (ON|OFF|XR|ENGAGED)' "$1" | sed 's/^[0-9.]* I //' | cut -c1-200 | sed 's/^/  /'
}
trace_lines() { # <log> -- the launch trace counts per name (Q8_TRACE)
    local l="$1" n
    for n in ggml_gemv_q4_0_blk128shuf_xr ggml_quantize_q8_1_pack_xp ggml_gemv_q4_0_blk128shuf_xp ggml_gemv_q4_0_blk128shuf ggml_quantize_q8_1_pack ggml_gemv_q4_0_blk128bias; do
        printf '  trace %-34s entry=%s loaded=%s\n' "$n" \
            "$(grep -ac "launch trace: $n entry" "$l")" "$(grep -ac "launch trace: $n loaded at" "$l")"
    done
}

battery_arm() { # $1 def|xr ; the FULL battery, Q8_TRACE on so the engagement is in the same log
    local mode="$1" log rc passed
    log="$OUT/h1237_i4_battery_${mode}.$REV.log"
    note "== battery $mode (full test-backend-ops, GGML_GAUDI_Q8_TRACE=1) rev=$REV  $(stamp)"
    run_mode "$mode" env GGML_GAUDI_Q8_TRACE=1 ./test-backend-ops test -b GAUDI0 > "$log" 2>&1
    rc=$?
    passed=$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$log" | tail -1)
    note "  battery $mode rc=$rc  [$passed]  log=$log"
    attest "$log" || { fail=1; return 1; }
    fault_gate "$log"
    grep -aE 'tests passed|backends passed' "$log" | tail -2 | sed 's/^/   /' | tee -a "$LOG"
    if [ "$rc" -eq 0 ] && [ -n "$passed" ] && grep -aq '2/2 backends passed' "$log" && ! grep -aq 'Failing tests:' "$log"; then
        note "  battery $mode GREEN (rc=0, $passed, 2/2 backends, no failing list)"
    else note "  !! battery $mode NOT green (rc=$rc / $passed / backends / failing list)"; fail=1; return 1; fi
    note "  knob lines:"; knob_lines "$log" | tee -a "$LOG"
    note "  launch trace (entry / loaded-at counts):"; trace_lines "$log" | tee -a "$LOG"
    case "$mode" in
        xr) [ "$(grep -ac 'launch trace: ggml_gemv_q4_0_blk128shuf_xr entry' "$log")" -gt 0 ] \
                && [ "$(grep -ac 'launch trace: ggml_quantize_q8_1_pack entry' "$log")" -gt 0 ] \
                && [ "$(grep -ac 'launch trace: ggml_gemv_q4_0_blk128shuf_xp entry' "$log")" -eq 0 ] \
                && [ "$(grep -ac 'launch trace: ggml_quantize_q8_1_pack_xp entry' "$log")" -eq 0 ] \
                && note "  ENGAGED xr: reader ggml_gemv_q4_0_blk128shuf_xr + producer ggml_quantize_q8_1_pack launch; no xp name" \
                || { note "  !! xr state did NOT engage (reader/producer trace or an xp leak)"; fail=1; } ;;
        def) [ "$(grep -ac 'launch trace: ggml_gemv_q4_0_blk128shuf_xp entry' "$log")" -gt 0 ] \
                && [ "$(grep -ac 'launch trace: ggml_quantize_q8_1_pack_xp entry' "$log")" -gt 0 ] \
                && [ "$(grep -ac 'launch trace: ggml_gemv_q4_0_blk128shuf_xr entry' "$log")" -eq 0 ] \
                && note "  ENGAGED default: reader ggml_gemv_q4_0_blk128shuf_xp + producer ggml_quantize_q8_1_pack_xp launch; no xr name" \
                || { note "  !! default state did not launch the xp pair (or an xr leak)"; fail=1; } ;;
    esac
    note "  $(stamp)"
    return 0
}

engage_arm() { # $1 def|xr -- the MUL_MAT op tests only, Q8_TRACE on, no model load
    local mode="$1" log rc
    log="$OUT/h1237_i4_engage_${mode}.$REV.log"
    note "== engagement $mode (test-backend-ops -o MUL_MAT, GGML_GAUDI_Q8_TRACE=1) rev=$REV"
    run_mode "$mode" env GGML_GAUDI_Q8_TRACE=1 ./test-backend-ops test -b GAUDI0 -o MUL_MAT > "$log" 2>&1
    rc=$?
    note "  engage $mode rc=$rc  [$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$log" | tail -1)]  log=$log"
    attest "$log" || { fail=1; return 1; }
    fault_gate "$log"
    knob_lines "$log" | tee -a "$LOG"
    trace_lines "$log" | tee -a "$LOG"
    grep -am1 'launch trace: ggml_gemv_q4_0_blk128shuf_x\?[pr] entry' "$log" | sed 's/^[0-9.]* I //' | sed 's/^/  first reader trace: /' | tee -a "$LOG"
    grep -am1 'launch trace: ggml_quantize_q8_1_pack\(_xp\)\? loaded at' "$log" | sed 's/^[0-9.]* I //' | sed 's/^/  first producer load: /' | tee -a "$LOG"
    return 0
}

bench_arm() { # $1 container id, $2 def|xr  -- ONE 27B load
    local id="$1" mode="$2" log rc pre
    if wait_clean 24; then pre=$(load1); else pre=$(load1); note "  (host not quiet after 120 s: load $pre -- loading anyway, recorded)"; fi
    log="$OUT/h1237_i4_bench_${id}_${mode}.$REV.log"
    note "== bench $id $mode  pre load=$pre  $(stamp)"
    run_mode "$mode" ./llama-bench -m "$M27" -p 512 -n 64 -r 3 -ngl 99 -lm dio > "$log" 2>&1
    rc=$?
    note "  bench $id $mode rc=$rc log=$log  $(stamp)"
    attest "$log" || { fail=1; return 1; }
    fault_gate "$log"
    sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -aE '^\| [A-Za-z]|^\| +[0-9]' | sed 's/^/  /' | tee -a "$LOG"
    return 0
}

cli_arm() { # $1 def|xr  -- ONE 27B load, the g3 invocation verbatim
    local mode="$1" log rc pre
    if wait_clean 24; then pre=$(load1); else pre=$(load1); note "  (host not quiet after 120 s: load $pre -- loading anyway, recorded)"; fi
    log="$OUT/h1237_i4_cli_${mode}.$REV.log"
    note "== cli $mode  pre load=$pre  $(stamp)"
    run_mode "$mode" ./llama-cli -m "$M27" -c 512 -p "$PROMPT" \
        -n 64 --ignore-eos -ngl 99 --temp 0 -st > "$log" 2>&1
    rc=$?
    note "  cli $mode rc=$rc log=$log  $(stamp)"
    attest "$log" || { fail=1; return 1; }
    fault_gate "$log"
    sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -aE 'Prompt: .*Generation:' | tail -1 | cut -c1-120 | sed 's/^/  /' | tee -a "$LOG"
    note "  (the text compare is offline: filter both logs with sed -E 's/\\x1b\\[[0-9;]*m//g; /\\[gaudi-/d', then docker-gaudi/tools/cli_text_diff.py against run_logs/gaudi/device/h1234_g3_cli_on.102644a76b.log; the default's true sha is d7a04dbe... / 261 chars)"
    return 0
}

lut_gate
case "$PART" in
    A) battery_arm def || exit 1; battery_arm xr || exit 1
       bench_arm A def || exit 1; bench_arm A xr || exit 1 ;;
    B) bench_arm B xr  || exit 1; bench_arm B def || exit 1 ;;
    C) cli_arm xr      || exit 1; cli_arm def || exit 1 ;;
    E) engage_arm def; engage_arm xr ;;
    *) echo "usage: $0 A|B|C|E" >&2; exit 2 ;;
esac
[ "$fail" -eq 0 ] && note "[h1237i4 $PART] done, all gates green" || { note "[h1237i4 $PART] done WITH FAILURES (fail=$fail)"; exit 1; }
