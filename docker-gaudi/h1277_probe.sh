#!/bin/bash
# h1277 -- the flagless retirement census after the 12-name retirement (1B DONE
# by the previous lane) plus this lane's 27B half, Item 3 (the named refusal) and
# the h1266 Item-2 raw-text arm. Flagless (every inherited GGML_GAUDI_* removed),
# no scal pass, NO build, NO sync.
# Binary of dev fa81c5bd9a (tree label d6895a1a22); build_rev.txt must start with
# the rev argument.
# Parts (one model load each; Item 3 and raw* are separate containers):
#   census1b  1B traced -n 2  -> launch_census.py + the 12 retired-name counts (previous lane; kept)
#   census27b 27B traced -n 2 -> the same (this lane; the h1249 552/257 form)
#   refusal   item 3, 0 loads: stage_probe GAUDI_STAGE_BODY=half|5 (selector refuses),
#             a q4x fixture body request naming gemv_q4_0_blk128c4 (resolver nullptr
#             -> a named refusal, BEFORE any device open), the card-free resolver
#             selftest, and the kernel-dir scan for the retired artifacts.
#   rawtrace  27B -n 2 with Q8_TRACE+OP_TRACE and NO -v -> [gaudi-knobs] + trace lines
#   rawtext   27B -n 64 --temp 0 -st plain (flagless) -> the text-gate log (2>&1)
set -u
WANT_REV="${1:-}"; PART="${2:-census1b}"
[ -n "$WANT_REV" ] || { echo "usage: $0 <rev> [census1b|census27b|refusal|rawtrace|rawtext]" >&2; exit 1; }
case "$PART" in census1b|census27b|refusal|rawtrace|rawtext) ;; *) echo "bad part '$PART'" >&2; exit 2 ;; esac
[ -d /mnt/build_gaudi ] || { echo "not in container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null | tr -d '\r\n')"
case "$REV" in "$WANT_REV"*) ;; *) echo "rev '$REV' != '$WANT_REV*'" >&2; exit 1 ;; esac
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT"
export LD_LIBRARY_PATH="/mnt/build_gaudi:${LD_LIBRARY_PATH:-}"
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
M27=models/Qwen3.8-27B-q4.gguf
PROMPT="The capital of France is"
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|completion STALLED|Device or resource busy|hlthunk_device_memory_alloc failed|spills to VLM|no usable device|segmentation|PAGE_FAULT|ggml_abort'
RETIRED="gemv_q4_0_blk128c4 gemv_q4_0_blk128half stage0_blk128 stage1_blk128 stage2_blk128 stage3_blk128 stage4_blk128 stage5_blk128 stage6_blk128 stage7_blk128 stage9_blk128 stage10_blk128"
note() { echo "$@" | tee -a "$LOG"; }
LOG="$OUT/h1277_probe_${PART}.$REV.log"; : > "$LOG"
UNSET_ARGS=()
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do UNSET_ARGS+=(-u "$_k"); done
UNSET_ARGS+=(-u GAUDI_SUBMIT)
BASE_ENV=(GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_REQUIRE_LUTS=1 \
          GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_REQUIRE_DEVICE=1)
TRACE_ENV=(GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1 GGML_GAUDI_PASS_CACHE=0)
lut_gate() { [ -f kernels/tpc_func_lut.bin ] && [ -f kernels/tpc_func_lut32.bin ] || { echo "LUT incomplete" >&2; exit 1; }; }

census() { # <model> <tag> <n>
    local m=$1 tag=$2 n=$3 so se rc crc n_a n_b
    [ -f "$m" ] || { echo "missing $m" >&2; exit 1; }
    so="$OUT/h1277_${tag}_stdout.$REV.log"; se="$OUT/h1277_${tag}_stderr.$REV.log"
    note "== ${tag} flagless (-n ${n}, --ignore-eos, Q8_TRACE+OP_TRACE, PASS_CACHE=0) $(date -u +%FT%TZ) load=$(awk '{print $1}' /proc/loadavg)"
    env "${UNSET_ARGS[@]}" "${BASE_ENV[@]}" "${TRACE_ENV[@]}" ./llama-cli -m "$m" -c 512 -p "$PROMPT" \
        -n "$n" --ignore-eos -ngl 99 --temp 0 -st -v > "$so" 2> "$se"
    rc=$?
    note "  ${tag} rc=$rc stdout=$(stat -c %s "$so") B stderr=$(stat -c %s "$se") B"
    grep -aq '\[gaudi-device\] hlthunk launcher: card' "$se" || { echo "  !! NO ATTESTATION" >&2; exit 1; }
    grep -aq '\[gaudi-device\] MOCK launcher' "$se" && { echo "  !! MOCK" >&2; exit 1; }
    if grep -aqE "$FAULT_RE" "$se"; then echo "  !! FAULT:" >&2; grep -aEm3 "$FAULT_RE" "$se" >&2; exit 1; fi
    cat "$so" > "$OUT/h1277_${tag}_trace.$REV.log"; cat "$se" >> "$OUT/h1277_${tag}_trace.$REV.log"
    note "  text produced: $(grep -ac '\[ Prompt:' "$so") [ Prompt: line(s), stdout non-empty=$([ -s "$so" ] && echo yes || echo no)"
    python3 -I "${H1277_TOOLS:-/mnt/build_gaudi/h1277_tools}/launch_census.py" \
        "$OUT/h1277_${tag}_trace.$REV.log" --limit 40 > "$OUT/h1277_${tag}_launchcensus.$REV.log" 2>&1
    crc=$?
    note "  launch_census rc=$crc -> $(basename "$OUT/h1277_${tag}_launchcensus.$REV.log")"
    cat "$OUT/h1277_${tag}_launchcensus.$REV.log" | sed 's/^/    /' | tee -a "$LOG"
    note "  -- retired-name launch counts (must be 0) --"
    for n_a in $RETIRED; do
        n_b=$(grep -ac "launch trace: ggml_${n_a} entry" "$se")
        note "    ${n_a}: ggml_pref=$n_b bare=$(grep -ac "launch trace: ${n_a} entry" "$se")"
    done
    return "$crc"
}

refusal_part() {
    local rc f
    note "== item 3: the named refusal (0 loads) $(date -u +%FT%TZ)"
    # (i) the stage-probe selector refuses the retired spellings before any device open
    for f in half 5; do
        GAUDI_STAGE_BODY="$f" env "${UNSET_ARGS[@]}" "${BASE_ENV[@]}" ./gaudi-bringup stage_probe > "$OUT/h1277_refusal_stage_${f}.$REV.log" 2>&1  # retired-selector-check: refusal-test
        rc=$?
        note "  (i) GAUDI_STAGE_BODY=$f rc=$rc"  # retired-selector-check: refusal-test
        grep -aE '\[STAGE (FAIL|PASS)\]' "$OUT/h1277_refusal_stage_${f}.$REV.log" | sed 's/^/    /' | tee -a "$LOG"
        [ "$rc" -ne 0 ] || { note "  !! stage_probe accepted the retired spelling '$f'"; return 1; }
    done
    # (ii) a q4x FIXTURE body request naming the retired kernel: the resolver returns
    #      nullptr and the fixture refuses BEFORE open_device. Deliberately NOT via
    #      GAUDI_SPMU_Q4X_KERNEL: that path bypasses the resolver and would reach the
    #      loader, and this card tree still holds stale retired .o files (see (iii)).
    GAUDI_SPMU_STIM=q4x GAUDI_SPMU_Q4X_BODY=gemv_q4_0_blk128c4 GAUDI_SPMU_RUNS=1 \
        env "${UNSET_ARGS[@]}" "${BASE_ENV[@]}" ./gaudi-bringup spmu_probe \
        > "$OUT/h1277_refusal_q4x_c4.$REV.log" 2>&1
    rc=$?
    note "  (ii) q4x body request gemv_q4_0_blk128c4 rc=$rc"
    grep -aE '\[SPMU (FAIL|PASS)\]|unknown GAUDI_SPMU_Q4X_BODY' "$OUT/h1277_refusal_q4x_c4.$REV.log" | sed 's/^/    /' | tee -a "$LOG"
    [ "$rc" -ne 0 ] || { note "  !! the fixture accepted a retired body name"; return 1; }
    grep -aq 'unknown GAUDI_SPMU_Q4X_BODY' "$OUT/h1277_refusal_q4x_c4.$REV.log" || {
        note "  !! no resolver refusal line"; return 1; }
    # the card-free resolver selftest (runs before gaudi_hlthunk_load)
    env "${UNSET_ARGS[@]}" ./gaudi-bringup probe_registry_selftest > "$OUT/h1277_refusal_registry.$REV.log" 2>&1
    rc=$?
    note "  (ii-b) probe_registry_selftest rc=$rc"
    grep -aE '\[PROBE REG' "$OUT/h1277_refusal_registry.$REV.log" | sed 's/^/    /' | tee -a "$LOG"
    [ "$rc" -eq 0 ] || { note "  !! resolver selftest failed"; return 1; }
    # (iii) the kernel-directory scan (the plan expects 0; the card tree is noted stale)
    note "  (iii) retired artifacts in kernels/ (the plan expects 0):"
    ls kernels/ 2>/dev/null | grep -E 'blk128c4|blk128half|stage[0-9]+_blk128' | sed 's/^/    /' | tee -a "$LOG" || true
    note "  (iii) count=$(ls kernels/ 2>/dev/null | grep -cE 'blk128c4|blk128half|stage[0-9]+_blk128')"
    note "  (iii) manifest rows for the retired names in the SOURCE (comments only at h1265): 0 dispatch rows"
    return 0
}

rawtrace_part() {
    local so se rc
    [ -f "$M27" ] || { echo "missing $M27" >&2; exit 1; }
    so="$OUT/h1277_rawtrace_stdout.$REV.log"; se="$OUT/h1277_rawtrace_stderr.$REV.log"
    note "== rawtrace: 27B -n 2, Q8_TRACE+OP_TRACE, NO -v $(date -u +%FT%TZ) load=$(awk '{print $1}' /proc/loadavg)"
    env "${UNSET_ARGS[@]}" "${BASE_ENV[@]}" "${TRACE_ENV[@]}" ./llama-cli -m "$M27" -c 512 -p "$PROMPT" \
        -n 2 --ignore-eos -ngl 99 --temp 0 -st > "$so" 2> "$se"
    rc=$?
    note "  rawtrace rc=$rc stdout=$(stat -c %s "$so") B stderr=$(stat -c %s "$se") B"
    grep -aq '\[gaudi-device\] hlthunk launcher: card' "$se" || { echo "  !! NO ATTESTATION" >&2; exit 1; }
    grep -aq '\[gaudi-device\] MOCK launcher' "$se" && { echo "  !! MOCK" >&2; exit 1; }
    if grep -aqE "$FAULT_RE" "$se"; then echo "  !! FAULT:" >&2; grep -aEm3 "$FAULT_RE" "$se" >&2; exit 1; fi
    note "  [gaudi-knobs] present: $(grep -ac '\[gaudi-knobs\]' "$se") line(s)"
    grep -am1 '\[gaudi-knobs\]' "$se" | cut -c1-200 | sed 's/^/    /' | tee -a "$LOG"
    note "  trace lines: launch trace=$(grep -ac 'launch trace:' "$se") q4 trace=$(grep -ac 'q4 trace:' "$se")"
    [ "$(grep -ac '\[gaudi-knobs\]' "$se")" -ge 1 ] || { note "  !! no knobs line"; return 1; }
    { [ "$(grep -ac 'launch trace:' "$se")" -ge 1 ] || [ "$(grep -ac 'q4 trace:' "$se")" -ge 1 ]; } || {
        note "  !! no trace lines"; return 1; }
    return 0
}

rawtext_part() {
    local log rc extra=()
    [ -f "$M27" ] || { echo "missing $M27" >&2; exit 1; }
    # h1266's command line omits --ignore-eos but its d7a04dbe/261 reference is the
    # degenerate 64-FORCED-token continuation (it runs past the EOS after "Paris").
    # The literal form stops at EOS (141 chars); H1277_TEXT_IGNORE_EOS=1 reproduces
    # the reference. Both are recorded.
    if [ "${H1277_TEXT_IGNORE_EOS:-0}" = 1 ]; then extra=(--ignore-eos); fi
    log="$OUT/h1277_rawtext${H1277_TEXT_IGNORE_EOS:+_ignoreeos}.$REV.log"
    note "== rawtext: 27B -n 64 --temp 0 -st ${extra[*]:-}, plain (flagless, no trace knobs) $(date -u +%FT%TZ) load=$(awk '{print $1}' /proc/loadavg)"
    env "${UNSET_ARGS[@]}" "${BASE_ENV[@]}" ./llama-cli -m "$M27" -c 512 -p "$PROMPT" \
        -n 64 --temp 0 -st "${extra[@]}" -ngl 99 > "$log" 2>&1
    rc=$?
    note "  rawtext rc=$rc log=$(basename "$log") bytes=$(stat -c %s "$log")"
    grep -aq '\[gaudi-device\] hlthunk launcher: card' "$log" || { echo "  !! NO ATTESTATION" >&2; exit 1; }
    grep -aq '\[gaudi-device\] MOCK launcher' "$log" && { echo "  !! MOCK" >&2; exit 1; }
    if grep -aqE "$FAULT_RE" "$log"; then echo "  !! FAULT:" >&2; grep -aEm3 "$FAULT_RE" "$log" >&2; exit 1; fi
    note "  [gaudi-knobs] present (plain run): $(grep -ac '\[gaudi-knobs\]' "$log") line(s)"
    note "  prompt echo line: $(grep -an "> ${PROMPT}" "$log" | head -1 | cut -d: -f1)"
    note "  perf line:        $(grep -an '\[ Prompt:' "$log" | head -1 | cut -d: -f1)"
    return 0
}

case "$PART" in
    census1b) lut_gate; census "$M1" 1b 2 ;;
    census27b) lut_gate; census "$M27" 27b 2 ;;
    refusal) refusal_part ;;
    rawtrace) lut_gate; rawtrace_part ;;
    rawtext) lut_gate; rawtext_part ;;
esac
rc=$?
note "[h1277_probe $PART] done rc=$rc"
exit "$rc"
