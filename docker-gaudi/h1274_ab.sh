#!/bin/bash
# h1274 Item 1 with h1304 Part D -- the Q6_K LM-head 27B token A/B on the
# DECODE-ONLY seam (gaudi-q6-kernel-name.h). Candidate = the prefixed C body
# ggml_gemv_q6_k_lanes_c; baseline = flagless (every inherited GGML_GAUDI_*
# removed). The decode-only seam means the C body may launch ONLY at n_tok == 1;
# n_tok >= 2 launches must be the seam-off shipped chain. GGML_GAUDI_Q6_DECODE_PARTS
# is deliberately NOT set (h1304 Part D narrowed to the seam only).
#
# Parts (ONE 27B load per container, everywhere; the 27B is 14.63 GiB vs a 14 GB
# host).  run_device.sh ... -- ./h1274_ab.sh <rev> <part>
#   benchA_def benchA_c benchA2_def benchA2_c   order 1: def -> c, two containers
#   benchB_c   benchB_def benchB2_c benchB2_def order 2: c -> def, two containers
#                            (8 processes = 4 per arm; logs h1274_bench_<C>_<arm>.<rev>.log)
#   censusdef censusc         traced -n 2 (Q8_TRACE+OP_TRACE, PASS_CACHE=0): the
#                             per-n_tok q6_K body table
#   textdef   textc           greedy -n 64 --ignore-eos, log h1274_cli_<arm>.<rev>.log
#   battery                   full test-backend-ops test -b GAUDI0, def then c (0 loads)
set -u

WANT_REV="${1:-}"; PART="${2:-}"
[ -n "$WANT_REV" ] || { echo "usage: $0 <rev> benchA_def|benchA_c|benchA2_def|benchA2_c|benchB_c|benchB_def|benchB2_c|benchB2_def|censusdef|censusc|textdef|textc|battery|reg_bench27b_1|reg_bench27b_2|reg_bench1b_1|reg_bench1b_2|reg_battery|reg_text27b|reg_text1b" >&2; exit 1; }
[ -d /mnt/build_gaudi ] || { echo "h1274_ab: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null | tr -d '\r\n' || echo unknown)"
case "$REV" in "$WANT_REV"*) ;; *) echo "h1274_ab: build_rev.txt='$REV' != '$WANT_REV*' -- refusing (re-sync)" >&2; exit 1 ;; esac

OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1274_ab_${PART}.$REV.log"; : > "$LOG"
export LD_LIBRARY_PATH="/mnt/build_gaudi:${LD_LIBRARY_PATH:-}"

M27=models/Qwen3.8-27B-q4.gguf
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
PROMPT="The capital of France is"
K_C=ggml_gemv_q6_k_lanes_c
K_S=ggml_gemv_q6_k_lanes
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|completion STALLED|Device or resource busy|hlthunk_device_memory_alloc failed|spills to VLM|no usable device|segmentation|PAGE_FAULT|ggml_abort|kernel ELF not found'

note() { echo "$@" | tee -a "$LOG"; }
load1() { awk '{print $1}' /proc/loadavg; }

lut_gate() {
    [ -f /mnt/build_gaudi/kernels/tpc_func_lut.bin ] && [ -f /mnt/build_gaudi/kernels/tpc_func_lut32.bin ] \
        || { echo "  !! LUT arena incomplete -- refusing a model load" >&2; exit 1; }
}
attest() {
    grep -aq '\[gaudi-device\] hlthunk launcher: card' "$1" || { echo "  !! NO ATTESTATION in $1" >&2; return 1; }
    grep -aq '\[gaudi-device\] MOCK launcher' "$1" && { echo "  !! MOCK in $1" >&2; return 1; }
    return 0
}
fault_gate() {
    if grep -aqE "$FAULT_RE" "$1"; then echo "  !! FAULT in $1:" >&2; grep -aEm3 "$FAULT_RE" "$1" >&2; exit 1; fi
}

UNSET_ARGS=()
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do UNSET_ARGS+=(-u "$_k"); done
UNSET_ARGS+=(-u GAUDI_SUBMIT)
BASE_ENV=(GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_REQUIRE_LUTS=1 \
          GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_REQUIRE_DEVICE=1)

RUN_ENV=()
arm_env() { # <def|c> [extra assignments...]
    RUN_ENV=("${UNSET_ARGS[@]}" "${BASE_ENV[@]}")
    [ "$1" = c ] && RUN_ENV+=("GGML_GAUDI_Q6K_KERNEL=$K_C")
    shift; local e; for e in "$@"; do RUN_ENV+=("$e"); done
}
run_log() { local log=$1; shift; env "${RUN_ENV[@]}" "$@" > "$log" 2>&1; }

knob_view() {
    note "  knob view: GGML_GAUDI_Q6K_KERNEL=[${GGML_GAUDI_Q6K_KERNEL-<unset>}] Q6_DECODE_PARTS=[${GGML_GAUDI_Q6_DECODE_PARTS-<unset>}] (arms unset all inherited GGML_GAUDI_*)"
}

bench_arm() { # <label> <def|c>
    local label=$1 mode=$2 log rc tg pp
    [ -f "$M27" ] || { echo "missing $M27" >&2; exit 1; }
    arm_env "$mode"
    log="$OUT/h1274_bench_${label}_${mode}.$REV.log"
    note "== bench $label $mode (-p 512 -n 64 -r 5) $(date -u +%FT%TZ) load=$(load1)"
    run_log "$log" ./llama-bench -m "$M27" -p 512 -n 64 -r 5 -ngl 99 -lm dio
    rc=$?
    note "  bench $label $mode rc=$rc log=$(basename "$log")"
    attest "$log" || exit 1; fault_gate "$log"
    tg=$(sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -a 'tg64' | grep -aoE '[0-9]+\.[0-9]+ ± [0-9]+\.[0-9]+' | tail -1)
    pp=$(sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -a 'pp512' | grep -aoE '[0-9]+\.[0-9]+ ± [0-9]+\.[0-9]+' | tail -1)
    note "  tg64 = ${tg:-MISSING}   pp512 = ${pp:-MISSING}"
    note "  $(sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -a '^build:' | head -1 | cut -c1-100)"
    [ -n "$tg" ] || { note "  !! no tg64 row"; exit 1; }
}

text_arm() { # <def|c>
    local mode=$1 log so se rc
    [ -f "$M27" ] || { echo "missing $M27" >&2; exit 1; }
    arm_env "$mode"
    log="$OUT/h1274_cli_${mode}.$REV.log"; so="$OUT/h1274_text_${mode}_stdout.$REV.log"; se="$OUT/h1274_text_${mode}_stderr.$REV.log"
    note "== text $mode [$PROMPT] -n 64 --ignore-eos $(date -u +%FT%TZ) load=$(load1)"
    env "${RUN_ENV[@]}" ./llama-cli -m "$M27" -c 512 -p "$PROMPT" -n 64 --ignore-eos \
        -ngl 99 --temp 0 -st > "$so" 2> "$se"
    rc=$?
    cat "$se" "$so" > "$log"
    note "  text $mode rc=$rc stdout=$(stat -c %s "$so") B stderr=$(stat -c %s "$se") B"
    attest "$se" >/dev/null || exit 1; fault_gate "$se"; fault_gate "$so"
    note "  text $mode sha/chars:"
    python3 -I h1263_tools/cli_text_diff.py "$log" "$log" --show 2>&1 | head -2 | sed 's/^/    /' | tee -a "$LOG"
}

census_arm() { # <def|c>
    local mode=$1 log so se rc n
    [ -f "$M27" ] || { echo "missing $M27" >&2; exit 1; }
    arm_env "$mode" GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1 GGML_GAUDI_PASS_CACHE=0
    log="$OUT/h1274_census_${mode}.$REV.log"; so="$OUT/h1274_census_${mode}_stdout.$REV.log"; se="$OUT/h1274_census_${mode}_stderr.$REV.log"
    note "== census $mode (-n 2, PASS_CACHE=0, Q8_TRACE+OP_TRACE) $(date -u +%FT%TZ) load=$(load1)"
    env "${RUN_ENV[@]}" ./llama-cli -m "$M27" -c 512 -p "$PROMPT" -n 2 --ignore-eos \
        -ngl 99 --temp 0 -st -v > "$so" 2> "$se"
    rc=$?
    cat "$so" > "$log"; cat "$se" >> "$log"
    note "  census $mode rc=$rc stdout=$(stat -c %s "$so") B stderr=$(stat -c %s "$se") B"
    attest "$se" >/dev/null || exit 1; fault_gate "$se"; fault_gate "$so"
    for n in "$K_C" "$K_S" ggml_gemv_q6_k_lanes_tok2 ggml_gemv_q6_k_tok4_uj2; do
        note "  q6_K launch trace $mode $n entry=$(grep -ac "launch trace: $n entry" "$se")"
    done
    awk '
        /\[gaudi-op\] MUL_MAT / { if (match($0, / ne [0-9]+ [0-9]+/)) { sv=substr($0, RSTART+4, RLENGTH-4); split(sv,a," "); tok=a[2] } }
        /launch trace: ggml_gemv_q6_k_lanes_c entry/ { c[tok]++ }
        /launch trace: ggml_gemv_q6_k_lanes entry/   { s[tok]++ }
        /launch trace: ggml_gemv_q6_k_lanes_tok2 entry/ { t2[tok]++ }
        /launch trace: ggml_gemv_q6_k_tok4_uj2 entry/   { t4[tok]++ }
        END {
            for (t in c)  printf "    q6_K C body      at n_tok=%-4s : %d\n", t, c[t]
            for (t in s)  printf "    q6_K shipped     at n_tok=%-4s : %d\n", t, s[t]
            for (t in t2) printf "    q6_K tok2        at n_tok=%-4s : %d\n", t, t2[t]
            for (t in t4) printf "    q6_K tok4_uj2    at n_tok=%-4s : %d\n", t, t4[t]
        }
    ' "$se" | sort | sed 's/^/  /' | tee -a "$LOG"
}

battery_arm() { # <def|c>
    local mode=$1 log rc passed
    arm_env "$mode"
    log="$OUT/h1274_battery_${mode}.$REV.log"
    note "== battery $mode (full) $(date -u +%FT%TZ)"
    run_log "$log" ./test-backend-ops test -b GAUDI0
    rc=$?
    passed=$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$log" | tail -1)
    note "  battery $mode rc=$rc [$passed] backends=$(grep -aoE '[0-9]+/[0-9]+ backends passed' "$log" | tail -1)"
    attest "$log" || exit 1; fault_gate "$log"
    grep -aE 'tests passed|backends passed' "$log" | tail -2 | sed 's/^/  /' | tee -a "$LOG"
    if [ "$rc" -eq 0 ] && [ -n "$passed" ] && ! grep -aq 'Failing tests:' "$log"; then
        note "  battery $mode GREEN"
    else note "  !! battery $mode NOT GREEN"; grep -aA12 'Failing tests:' "$log" | head -14 | sed 's/^/   /' | tee -a "$LOG"; exit 1; fi
}

# ---- Task 3: the flagless default-path regression on the same binary ----
reg_bench() { # <27b|1b> <n>
    local which=$1 n=$2 m log rc tg pp
    if [ "$which" = 27b ]; then m="$M27"; else m="$M1"; fi
    [ -f "$m" ] || { echo "missing $m" >&2; exit 1; }
    arm_env def
    log="$OUT/h1274_reg${which}_${n}.$REV.log"
    note "== reg bench $which #$n (flagless -p 512 -n 64 -r 3) $(date -u +%FT%TZ) load=$(load1)"
    run_log "$log" ./llama-bench -m "$m" -p 512 -n 64 -r 3 -ngl 99 -lm dio
    rc=$?
    note "  reg bench $which #$n rc=$rc log=$(basename "$log")"
    attest "$log" || exit 1; fault_gate "$log"
    tg=$(sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -a 'tg64' | grep -aoE '[0-9]+\.[0-9]+ ± [0-9]+\.[0-9]+' | tail -1)
    pp=$(sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -a 'pp512' | grep -aoE '[0-9]+\.[0-9]+ ± [0-9]+\.[0-9]+' | tail -1)
    note "  tg64 = ${tg:-MISSING}   pp512 = ${pp:-MISSING}"
    [ -n "$tg" ] || { note "  !! no tg64 row"; exit 1; }
}
reg_battery() {
    local log rc passed
    arm_env def
    log="$OUT/h1274_reg_battery.$REV.log"
    note "== reg battery (flagless full) $(date -u +%FT%TZ)"
    run_log "$log" ./test-backend-ops test -b GAUDI0
    rc=$?
    passed=$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$log" | tail -1)
    note "  reg battery rc=$rc [$passed] backends=$(grep -aoE '[0-9]+/[0-9]+ backends passed' "$log" | tail -1)"
    attest "$log" || exit 1; fault_gate "$log"
    grep -aE 'tests passed|backends passed' "$log" | tail -2 | sed 's/^/  /' | tee -a "$LOG"
    if [ "$rc" -eq 0 ] && [ -n "$passed" ] && ! grep -aq 'Failing tests:' "$log"; then
        note "  reg battery GREEN"
    else note "  !! reg battery NOT GREEN"; exit 1; fi
}
reg_text() { # <27b|1b>
    local which=$1 m log so se rc extra=()
    if [ "$which" = 27b ]; then
        m="$M27"; log="$OUT/h1274_reg_text27b.$REV.log"; so="$OUT/h1274_reg_text27b_stdout.$REV.log"; se="$OUT/h1274_reg_text27b_stderr.$REV.log"
        # h1274/h1277's reference form: prompt "The capital of France is" -n 64 --ignore-eos -> d7a04dbe/261
        extra=(-c 512 -p "$PROMPT" -n 64 --ignore-eos -ngl 99 --temp 0 -st)
    else
        m="$M1"; log="$OUT/h1274_reg_text1b.$REV.log"; so="$OUT/h1274_reg_text1b_stdout.$REV.log"; se="$OUT/h1274_reg_text1b_stderr.$REV.log"
        # h1319's reference form: prompt France -n 16 -nkvo -> cd2c6723/87
        extra=(-c 512 -p France -n 16 -ngl 99 -nkvo -st --temp 0)
    fi
    [ -f "$m" ] || { echo "missing $m" >&2; exit 1; }
    arm_env def
    note "== reg text $which (flagless) $(date -u +%FT%TZ) load=$(load1)"
    env "${RUN_ENV[@]}" ./llama-cli -m "$m" "${extra[@]}" > "$so" 2> "$se"
    rc=$?
    cat "$se" "$so" > "$log"
    note "  reg text $which rc=$rc stdout=$(stat -c %s "$so") B stderr=$(stat -c %s "$se") B"
    attest "$se" >/dev/null || exit 1; fault_gate "$se"; fault_gate "$so"
    note "  reg text $which sha/chars:"
    python3 -I h1263_tools/cli_text_diff.py "$log" "$log" --show 2>&1 | head -2 | sed 's/^/    /' | tee -a "$LOG"
}

lut_gate
knob_view
case "$PART" in
    benchA_def)  bench_arm A def ;;
    benchA_c)    bench_arm A c ;;
    benchA2_def) bench_arm A2 def ;;
    benchA2_c)   bench_arm A2 c ;;
    benchB_c)    bench_arm B c ;;
    benchB_def)  bench_arm B def ;;
    benchB2_c)   bench_arm B2 c ;;
    benchB2_def) bench_arm B2 def ;;
    censusdef)   census_arm def ;;
    censusc)     census_arm c ;;
    textdef)     text_arm def ;;
    textc)       text_arm c ;;
    battery)     battery_arm def; battery_arm c ;;
    reg_bench27b_1) reg_bench 27b 1 ;;
    reg_bench27b_2) reg_bench 27b 2 ;;
    reg_bench1b_1)  reg_bench 1b 1 ;;
    reg_bench1b_2)  reg_bench 1b 2 ;;
    reg_battery)    reg_battery ;;
    reg_text27b)    reg_text 27b ;;
    reg_text1b)     reg_text 1b ;;
    *) echo "h1274_ab: bad part '$PART'" >&2; exit 2 ;;
esac
rc=$?
note "[h1274_ab $PART] done rc=$rc"
exit "$rc"
