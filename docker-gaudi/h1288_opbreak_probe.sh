#!/bin/bash
# h1288 -- one 27B decode MUL_MAT end to end: host -> device, at the default
# fan-out and at 24 parts (profiling build; plan
# plans/h1288-mulmat-end-to-end-at-24-parts-handover.md).  ZERO build, ZERO sync.
# AUTHORING: this file builds nothing and runs nothing on its own; it is moved
# into the CARD's profiling tree (~/gaudi-device/build_gaudi_prof) and run
# INSIDE the device container (that tree is mounted read-only at
# /mnt/build_gaudi_prof; the 27B model stays in the MME lane's tree, mounted
# read-only at /mnt/build_gaudi). It writes only under $RUN_LOG_PATH/gaudi.
#
#   account <arm>[,<arm>...]   Part A: in-model, llama-bench / llama-cli, <= 2
#                              arms per invocation (2 x 27B loads).
#   perf    <arm>[,<arm>...]   Part B: model-free test-backend-ops perf, <= 2
#                              arms per invocation (run sequentially).
#
# Part A arms (bench: llama-bench -m $M27 -p 0 -n 64 -r 3 -ngl 99 -lm dio):
#   A_D_off   PASS_CACHE=0                        default fan-out, cache off
#   A_D_on    PASS_CACHE=1                        default fan-out, cache on
#   A_G24_off GGML_GAUDI_DECODE_PARTS=24 PASS_CACHE=0
#   A_G24_on  GGML_GAUDI_DECODE_PARTS=24 PASS_CACHE=1
#   A_Q24_off GGML_GAUDI_Q4_DECODE_PARTS=24 PASS_CACHE=0
#   A_Q24_on  GGML_GAUDI_Q4_DECODE_PARTS=24 PASS_CACHE=1
# Part A trace arms (llama-cli -v -n 8; ordinal pairing + per-launch chunks):
#   A_T_def   PASS_CACHE=0 Q8_TRACE=1 OP_TRACE=1 BATCH=0
#   A_T_24    DECODE_PARTS=24 + the same
#   NOTE: GGML_GAUDI_BATCH=0 is added to the A2 form because the literal
#   `launch trace: <k> built N chunk(s)` line is printed only on the per-op
#   launch path; the batch path prints `batch op N: <k> parts B` instead. The
#   chunk count is batch-independent (computed before the batch branch), and
#   the trace arms are used only for per-launch class + chunk counts.
#
# Every bench arm carries GGML_GAUDI_PROFILE=<csv>, GGML_GAUDI_LAUNCH_TIMING=1,
# GGML_GAUDI_LPRE_SPLIT=<csv> and the h1251 harness env (KERNEL_PATH,
# REQUIRE_LUTS=1, LAUNCH=hlthunk). The trace arms carry LAUNCH_TIMING=1 too (the
# chunks/deps lines live under it); the census line is an unconditional atexit.
#
# Part B arms (test-backend-ops perf -b GAUDI0 --test-file <3 geometries>), the
# same timers plus Q8_TRACE=1 (kernel names, the quantize launch beside the
# GEMV) and BATCH_TRACE=1 (per-op `parts B` = chunks):
#   PB_def_off PB_def_on  PB_24_off PB_24_on  PB_Q24_off PB_Q24_on
#
# A hard-fault string, a MOCK line, a missing card attestation, a non-zero rc,
# a missing instrumentation row or a pass-cache regime violation STOPS the
# invocation at the first occurrence -- no retry, no next arm.
#
# Test seam: H1288_TREE, H1288_MODEL, H1288_OUT, H1288_PARTB, H1288_NOLUT.
set -u

PFX=h1288
TREE="${H1288_TREE:-/mnt/build_gaudi_prof}"
M27="${H1288_MODEL:-/mnt/build_gaudi/models/Qwen3.8-27B-q4.gguf}"
PARTB_FILE="${H1288_PARTB:-}"
BENCH_ARGS='-p 0 -n 64 -r 3 -ngl 99 -lm dio'
CLI_PROMPT='The capital of France is'
HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|no usable device|device reset|repack: reading the weight back failed|upload failed|submit_at: ioctl failed|staging_upload submit rejected|Device or resource busy|hlthunk_device_memory_alloc failed|needs a TPC LUT payload|std::bad_alloc|Segmentation fault|Aborted \(core'
PART_A_ARMS='A_D_off A_D_on A_G24_off A_G24_on A_Q24_off A_Q24_on A_T_def A_T_24'
PART_B_ARMS='PB_def_off PB_def_on PB_24_off PB_24_on PB_Q24_off PB_Q24_on'

TREE_ABS=''
OUT=''
REV=''
SUMLOG=''
N=0
FAULTS=0

usage() {
    sed -n '2,/^set -u/p' "$0" | sed -n 's/^# \{0,1\}//p'
    echo
    echo "Part A arms: $PART_A_ARMS"
    echo "Part B arms: $PART_B_ARMS"
    echo "usage: $0 account <arm[,arm...]>   |   $0 perf <arm[,arm...]>"
    echo "<= 2 arms per invocation; one process per arm, never two at once."
}

die() { echo "$PFX: $*" >&2; exit 1; }
md5of() { md5sum "$1" 2>/dev/null | awk '{print $1}'; }
last_line() { grep -a -F -- "$2" "$1" | tail -1; }

# The exact knob diff for an arm (Part A knob + Part B knob are disjoint names).
arm_knob() {
    case "$1" in
        A_D_off)    printf '%s\n' 'GGML_GAUDI_PASS_CACHE=0' ;;
        A_D_on)     printf '%s\n' 'GGML_GAUDI_PASS_CACHE=1' ;;
        A_G24_off)  printf '%s\n' 'GGML_GAUDI_DECODE_PARTS=24 GGML_GAUDI_PASS_CACHE=0' ;;
        A_G24_on)   printf '%s\n' 'GGML_GAUDI_DECODE_PARTS=24 GGML_GAUDI_PASS_CACHE=1' ;;
        A_Q24_off)  printf '%s\n' 'GGML_GAUDI_Q4_DECODE_PARTS=24 GGML_GAUDI_PASS_CACHE=0' ;;
        A_Q24_on)   printf '%s\n' 'GGML_GAUDI_Q4_DECODE_PARTS=24 GGML_GAUDI_PASS_CACHE=1' ;;
        A_T_def)    printf '%s\n' 'GGML_GAUDI_PASS_CACHE=0 GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1 GGML_GAUDI_BATCH=0' ;;
        A_T_24)     printf '%s\n' 'GGML_GAUDI_DECODE_PARTS=24 GGML_GAUDI_PASS_CACHE=0 GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1 GGML_GAUDI_BATCH=0' ;;
        PB_def_off) printf '%s\n' 'GGML_GAUDI_PASS_CACHE=0' ;;
        PB_def_on)  printf '%s\n' 'GGML_GAUDI_PASS_CACHE=1' ;;
        PB_24_off)  printf '%s\n' 'GGML_GAUDI_DECODE_PARTS=24 GGML_GAUDI_PASS_CACHE=0' ;;
        PB_24_on)   printf '%s\n' 'GGML_GAUDI_DECODE_PARTS=24 GGML_GAUDI_PASS_CACHE=1' ;;
        PB_Q24_off) printf '%s\n' 'GGML_GAUDI_Q4_DECODE_PARTS=24 GGML_GAUDI_PASS_CACHE=0' ;;
        PB_Q24_on)  printf '%s\n' 'GGML_GAUDI_Q4_DECODE_PARTS=24 GGML_GAUDI_PASS_CACHE=1' ;;
        *) return 1 ;;
    esac
}
is_trace_arm() { case "$1" in A_T_def|A_T_24) return 0 ;; *) return 1 ;; esac; }
is_partb_arm() { case "$1" in PB_*) return 0 ;; *) return 1 ;; esac; }
cache_on_arm() { case "$1" in *_on) return 0 ;; *) return 1 ;; esac; }

lut_gate() {   # <tree>
    [ "${H1288_NOLUT:-0}" = 1 ] && return 0
    local kd="$1/kernels"
    [ -s "$kd/tpc_func_lut.bin" ]   || { echo "  !! LUT MISSING $kd/tpc_func_lut.bin -- refusing any model load" >&2; return 1; }
    [ -s "$kd/tpc_func_lut32.bin" ] || { echo "  !! LUT MISSING $kd/tpc_func_lut32.bin -- refusing any model load" >&2; return 1; }
    [ "$(stat -c %s "$kd/tpc_func_lut.bin")" -ge 868352 ] || { echo "  !! tpc_func_lut.bin < 0xD4000 B -- refusing" >&2; return 1; }
    return 0
}

init_tree() {
    [ -d "$TREE" ] || die "no such tree: $TREE"
    TREE_ABS="$(cd "$TREE" && pwd -P)" || die "cannot enter $TREE"
    cd "$TREE_ABS" || exit 1
    [ -f build_rev.txt ] || die "$TREE_ABS has no build_rev.txt (is this a build tree?)"
    [ -x ./llama-bench ] || die "$TREE_ABS/llama-bench missing or not executable"
    [ -x ./llama-cli ] || die "$TREE_ABS/llama-cli missing or not executable"
    [ -x ./test-backend-ops ] || die "$TREE_ABS/test-backend-ops missing or not executable"
    REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
    [ -n "$REV" ] || REV=unknown
    OUT="${H1288_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi}"
    mkdir -p "$OUT" || die "cannot create $OUT"
    # the profiling tree's own libraries FIRST (never the MME lane's tree)
    export LD_LIBRARY_PATH="$TREE_ABS:/usr/local/lib"
    BASE_ENV=(GGML_GAUDI_KERNEL_PATH="$TREE_ABS/kernels" GGML_GAUDI_REQUIRE_LUTS=1
              GGML_GAUDI_LAUNCH=hlthunk)
    UNSET_ARGS=()
    for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
        UNSET_ARGS+=(-u "$_k")
    done
    UNSET_ARGS+=(-u GAUDI_SUBMIT)
    SUMLOG="$OUT/${PFX}_summary.$REV.log"
}
say() { echo "$@" | tee -a "$SUMLOG"; }

merge_env() {   # <extra...> -> RUN_ENV (BASE_ENV minus overridden keys, then extras)
    local kv k e skip
    RUN_ENV=()
    for kv in "${BASE_ENV[@]}"; do
        k=${kv%%=*}; skip=0
        for e in "$@"; do
            [ "${e%%=*}" = "$k" ] && skip=1
        done
        [ "$skip" -eq 0 ] && RUN_ENV+=("$kv")
    done
    for e in "$@"; do RUN_ENV+=("$e"); done
}

run_arm() {
    local a=$1 log rc att mock fault lprerow pcfin bench_build csv
    log="$OUT/${PFX}_${a}.$REV.log"
    csv="$OUT/${PFX}_prof_${a}.$REV.csv"
    local lpre="$OUT/${PFX}_lpre_${a}.$REV.csv"
    N=$((N + 1))
    rm -f "$log" "$csv" "$lpre"
    local knob; knob="$(arm_knob "$a")" || return 2
    local -a EXTRA
    if is_partb_arm "$a"; then
        # shellcheck disable=SC2206
        EXTRA=($knob GGML_GAUDI_PROFILE="$csv" GGML_GAUDI_LAUNCH_TIMING=1
               GGML_GAUDI_LPRE_SPLIT="$lpre" GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_BATCH_TRACE=1)
    elif is_trace_arm "$a"; then
        # shellcheck disable=SC2206
        EXTRA=($knob GGML_GAUDI_LAUNCH_TIMING=1)
    else
        # shellcheck disable=SC2206
        EXTRA=($knob GGML_GAUDI_PROFILE="$csv" GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_LPRE_SPLIT="$lpre")
    fi
    merge_env "${EXTRA[@]}"

    say ""
    say "== arm $a ($N): knob=[$knob] cache=$(cache_on_arm "$a" && echo ON || echo OFF) =="
    if is_partb_arm "$a"; then
        say "  CMD: env -u(all GGML_GAUDI_*) ${RUN_ENV[*]} ./test-backend-ops perf -b GAUDI0 --test-file $PARTB_FILE"
        env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
            ./test-backend-ops perf -b GAUDI0 --test-file "$PARTB_FILE" > "$log" 2>&1
        rc=$?
    elif is_trace_arm "$a"; then
        say "  CMD: env -u(all GGML_GAUDI_*) ${RUN_ENV[*]} ./llama-cli -m $M27 -c 512 -p '$CLI_PROMPT' -n 8 --ignore-eos -ngl 99 --temp 0 -st -v"
        env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
            ./llama-cli -m "$M27" -c 512 -p "$CLI_PROMPT" -n 8 --ignore-eos -ngl 99 --temp 0 -st -v > "$log" 2>&1
        rc=$?
    else
        say "  CMD: env -u(all GGML_GAUDI_*) ${RUN_ENV[*]} ./llama-bench -m $M27 $BENCH_ARGS"
        env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
            ./llama-bench -m "$M27" $BENCH_ARGS > "$log" 2>&1
        rc=$?
    fi

    att=ok;  grep -aq '\[gaudi-device\] hlthunk launcher: card' "$log" || att=NO_ATTEST
    mock=$(grep -a -c 'MOCK launcher' "$log")
    [ "$mock" -gt 0 ] && att=MOCK
    fault=$(grep -aEc "$HARD_RE" "$log")
    bench_build="$(grep -a -m1 -E '(^| )build: ' "$log" | sed 's/.*build: //')"

    say "  RUN rc=$rc log=$(basename "$log")"
    say "  BUILD ${bench_build:-NONE}"
    say "  ATTEST $(last_line "$log" 'hlthunk launcher: card')"
    say "  SCAN mock=$mock fault=$fault"
    say "  KNOBS $(last_line "$log" '[gaudi-knobs]' | cut -c1-900)"

    # --- instrumentation rows -------------------------------------------------
    lprerow=""
    if ! is_trace_arm "$a"; then
        lprerow="$(grep -a '^seg,ALL,' "$lpre" 2>/dev/null | tail -1)"
        say "  LPRE $(basename "$lpre"): ${lprerow:-MISSING}"
        [ -n "$lprerow" ] || { say "  !! no l_pre row in $lpre"; }
    fi
    local b
    for b in build stage compute host_map unmap submit wait unmap_cb unmap_stg unmap_cpy unmap_d2h; do
        say "  TIMING $(last_line "$log" "] $b " | sed 's/^\[gaudi-timing\] //')"
    done
    say "  CENSUS $(last_line "$log" 'L10 census:' | sed 's/.*--- L10 census: //; s/ ---$//')"
    say "  MULTICACHE $(last_line "$log" 'L10 multicache:' | sed 's/.*--- L10 multicache: //; s/ ---$//')"
    say "  CHUNKS $(last_line "$log" '--- chunks:' | sed 's/.*--- chunks: //; s/ ---$//')"
    say "  DEPS $(last_line "$log" '--- deps:' | sed 's/.*--- deps: //; s/ ---$//')"
    say "  PCFINAL $(last_line "$log" 'L10 pass cache FINAL' | sed 's/.*--- L10 pass cache FINAL: //; s/ ---$//')"

    if is_partb_arm "$a"; then
        say "  PB rows: $(grep -a -c ' runs - ' "$log") perf-row(s)  allocfail=$(grep -a -c 'alloc failed' "$log")"
        say "  PB GEMV launch lines=$(grep -a -c 'launching gemv' "$log") quantize lines=$(grep -a -c 'launching quantize' "$log")"
        say "  PB KERNELS $(grep -a -o 'launching gemv (items [0-9]*, kernel [A-Za-z0-9_]*' "$log" | sed 's/.*kernel //' | sort | uniq -c | tr '\n' ' ')"
        say "  PB run lines:"
        grep -a ' runs - ' "$log" | sed 's/^/    /' | cut -c1-200
        say "  PB batch parts: $(grep -a -o 'parts [0-9]*' "$log" | awk '{print $2}' | sort -n | uniq -c | tr '\n' ' ')"
    elif is_trace_arm "$a"; then
        say "  OP_TRACE [gaudi-op] lines=$(grep -a -c '^\[gaudi-op\]' "$log") dispatch lines=$(grep -a -c 'launching gemv' "$log") launch-trace lines=$(grep -a -c 'launch trace:' "$log")"
        say "  GEMV KERNELS $(grep -a -o 'launching gemv (items [0-9]*, kernel [A-Za-z0-9_]*' "$log" | sed 's/.*kernel //' | sort | uniq -c | tr '\n' ' ')"
        say "  BUILT distinct=$(grep -a -o 'built [0-9]* chunk(s)' "$log" | awk '{print $2}' | sort -n | uniq -c | tr '\n' ' ')"
    else
        say "  BENCH_PP $(grep -a ' pp[0-9]* ' "$log" | tail -1)"
        say "  BENCH_TG $(grep -a ' tg[0-9]* ' "$log" | tail -1)"
    fi

    # --- gates ----------------------------------------------------------------
    local bad=0
    [ "$rc" -eq 0 ] || { say "  !! rc=$rc"; bad=1; }
    [ "$att" = ok ] || { say "  !! attestation=$att"; bad=1; }
    [ "$fault" -eq 0 ] || { say "  !! fault strings=$fault"; bad=1; }
    local pcn pcfin2
    pcn=$(grep -a -c '\[gaudi-pass-cache\]' "$log")
    pcfin2=$(grep -a -c 'L10 pass cache FINAL' "$log")
    if cache_on_arm "$a"; then
        [ "$pcfin2" -ge 1 ] || { say "  !! cache requested ON but no FINAL line"; bad=1; }
    else
        { [ "$pcn" -eq 0 ] && [ "$pcfin2" -eq 0 ]; } || { say "  !! cache requested OFF but cache lines exist ($pcn/$pcfin2)"; bad=1; }
    fi
    if is_partb_arm "$a"; then
        [ "$(grep -a -c ' runs - ' "$log")" -ge 1 ] || { say "  !! no perf rows"; bad=1; }
        [ "$(grep -a -c 'launching gemv' "$log")" -ge 1 ] || { say "  !! no GEMV launch line"; bad=1; }
    elif is_trace_arm "$a"; then
        [ "$(grep -a -c '^\[gaudi-op\]' "$log")" -ge 1 ] || { say "  !! no [gaudi-op] lines"; bad=1; }
        [ "$(grep -a -c 'launching gemv' "$log")" -ge 1 ] || { say "  !! no GEMV launch line"; bad=1; }
        [ "$(grep -a -c 'built [0-9]* chunk(s)' "$log")" -ge 1 ] || { say "  !! no 'built N chunk(s)' line"; bad=1; }
    else
        [ -n "$lprerow" ] || bad=1
        grep -aq ' tg64 ' "$log" || { say "  !! no tg64 bench row"; bad=1; }
        local have_op have_pass have_graph
        have_op=$(grep -a -c '^op,' "$csv" 2>/dev/null || true)
        have_pass=$(grep -a -c '^pass,' "$csv" 2>/dev/null || true)
        have_graph=$(grep -a -c '^graph,' "$csv" 2>/dev/null || true)
        say "  CSV rows op=$have_op pass=$have_pass graph=$have_graph file=$(basename "$csv")"
        { [ "$have_op" -ge 1 ] && [ "$have_pass" -ge 1 ] && [ "$have_graph" -ge 1 ]; } || { say "  !! CSV missing op/pass/graph rows"; bad=1; }
        [ "$(grep -a -c 'hlthunk launcher:' "$log")" -ge 1 ] || { say "  !! no launcher timing block"; bad=1; }
    fi

    if [ "$bad" -ne 0 ]; then
        FAULTS=$((FAULTS + 1))
        say "ARM $a rev=$REV rc=$rc att=$att fault=$fault RESULT=fault"
        say "[$PFX arm $a] STOPPED faults=$FAULTS"
        return 1
    fi
    say "ARM $a rev=$REV rc=$rc att=ok fault=0 RESULT=ok"
    return 0
}

# ---------------------------------------------------------------------------
CMD="${1:-}"
ARMS="${2:-}"
case "$CMD" in
    account|perf) ;;
    ''|help|-h|--help) usage; exit 2 ;;
    *) echo "$PFX: unknown subcommand '$CMD'" >&2; usage; exit 2 ;;
esac
[ -n "$ARMS" ] || { echo "$PFX: need an arm list" >&2; usage; exit 2; }

NLOADS=0
for _a in ${ARMS//,/ }; do
    NLOADS=$((NLOADS + 1))
    arm_knob "$_a" >/dev/null || die "unknown arm '$_a'"
    if [ "$CMD" = account ]; then
        case " $PART_A_ARMS " in *" $_a "*) ;; *) die "account: '$_a' is not a Part A arm" ;; esac
    else
        case " $PART_B_ARMS " in *" $_a "*) ;; *) die "perf: '$_a' is not a Part B arm" ;; esac
    fi
done
[ "$NLOADS" -le 2 ] || die "$NLOADS arms in ONE container invocation (<= 2); split the list."

init_tree
[ "$CMD" = account ] && { [ -f "$M27" ] || die "$M27 missing (the 27B lives in the MME tree, mounted rx)"; }
if [ "$CMD" = perf ]; then
    [ -n "$PARTB_FILE" ] || PARTB_FILE="$TREE_ABS/h1288_partb_27b.txt"
    [ -f "$PARTB_FILE" ] || die "no test file: $PARTB_FILE"
fi

say "== $PFX $CMD $(date -u +%Y-%m-%dT%H:%M:%SZ) tree=$TREE_ABS rev=$REV container=$(hostname) arms=$ARMS =="
say "  binaries: llama-bench=$(md5of ./llama-bench) llama-cli=$(md5of ./llama-cli) test-backend-ops=$(md5of ./test-backend-ops) libggml-gaudi.so=$(md5of ./libggml-gaudi.so)"
[ "$CMD" = account ] && say "  model $M27 $(stat -c %s "$M27" 2>/dev/null || echo '?') B"
for _f in tpc_func_lut.bin tpc_func_lut32.bin; do
    say "  LUT $TREE_ABS/kernels/$_f $(stat -c %s "$TREE_ABS/kernels/$_f" 2>/dev/null || echo MISSING) B md5=$(md5of "$TREE_ABS/kernels/$_f")"
done
lut_gate "$TREE_ABS" || { say "!! LUT gate failed -- no model load"; exit 1; }
say "  env at entry: $(env | grep -E '^(GGML_GAUDI_|GAUDI_)' | sort | tr '\n' ' ' | cut -c1-700)"

for _a in ${ARMS//,/ }; do
    run_arm "$_a" || exit 3
done
say "[$PFX $CMD $ARMS] DONE arms=$N faults=$FAULTS"
exit 0
