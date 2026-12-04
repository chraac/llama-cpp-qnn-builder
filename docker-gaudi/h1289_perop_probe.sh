#!/bin/bash
# h1289 -- per-MUL_MAT-signature device and host microseconds per op on the 27B
# decode path, at the default fan-out and at 24 partitions (profiling build;
# plan plans/h1289-perop-mulmat-signature-handover.md).  ZERO build, ZERO sync.
# AUTHORING: this file builds nothing and runs nothing on its own; it is moved
# into the card's profiling tree (~/gaudi-device/build_gaudi_prof) and run
# INSIDE the device container (that tree is mounted read-only at
# /mnt/build_gaudi_prof; the 27B model stays in the MME lane's tree, mounted
# read-only at /mnt/build_gaudi/models).  It writes only under $RUN_LOG_PATH/gaudi.
#
#   perop <arm>[,<arm>...]   <= 2 arms per container invocation (2 x 27B loads),
#                            one process per arm, never two at once.
#
# Every arm is llama-bench -m $M27 -p 0 -n 32 -r 1 -ngl 99 -lm dio.
# The perf-logger table (<sig>: N x us/op ... [dev X / host Y]) names the
# MUL_MAT signatures; its dev us are exact only on the per-op carrier, so the
# PL_* arms run GGML_GAUDI_BATCH=0.  PB_* are the batch carrier (the product
# path), where dev us are 0 and only the host column is meaningful.
#
# Arms (knobs in addition to KERNEL_PATH/REQUIRE_LUTS=1/LAUNCH=hlthunk):
#   PL_def  BATCH=0 PASS_CACHE=0                         OP_TRACE=1 Q8_TRACE=1
#   PL_G24  BATCH=0 PASS_CACHE=0 DECODE_PARTS=24         OP_TRACE=1 Q8_TRACE=1
#   PL_Q24  BATCH=0 PASS_CACHE=0 Q4_DECODE_PARTS=24      OP_TRACE=1 Q8_TRACE=1
#   PB_def  PASS_CACHE=0                                 OP_TRACE=1
#   PB_G24  PASS_CACHE=0 DECODE_PARTS=24                 OP_TRACE=1
#
# Every arm also carries GGML_GAUDI_PERF_LOGGER=1
# GGML_GAUDI_PERF_LOGGER_FREQUENCY=1 GGML_GAUDI_PROFILE=<csv>
# GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_LPRE_SPLIT=<csv>.
#
# A hard-fault string, a MOCK line, a missing card attestation, a non-zero rc,
# a missing Gaudi Timings table, a CSV without op/pass/graph rows, a missing
# l_pre seg,ALL row or a missing tg32 bench row STOPS the invocation at the
# first occurrence -- no retry, no next arm.
#
# Test seam: H1289_TREE, H1289_MODEL, H1289_OUT, H1289_NOLUT.
set -u

PFX=h1289
TREE="${H1289_TREE:-/mnt/build_gaudi_prof}"
M27="${H1289_MODEL:-/mnt/build_gaudi/models/Qwen3.8-27B-q4.gguf}"
BENCH_ARGS='-p 0 -n 32 -r 1 -ngl 99 -lm dio'
HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|no usable device|device reset|repack: reading the weight back failed|upload failed|submit_at: ioctl failed|staging_upload submit rejected|Device or resource busy|hlthunk_device_memory_alloc failed|needs a TPC LUT payload|std::bad_alloc|Segmentation fault|Aborted \(core'
ALL_ARMS='PL_def PL_G24 PL_Q24 PB_def PB_G24'

TREE_ABS=''
OUT=''
REV=''
SUMLOG=''
N=0
FAULTS=0

usage() {
    sed -n '2,/^set -u/p' "$0" | sed -n 's/^# \{0,1\}//p'
    echo
    echo "arms: $ALL_ARMS"
    echo "usage: $0 perop <arm[,arm...]>   (<= 2 arms per invocation)"
}

die() { echo "$PFX: $*" >&2; exit 1; }
md5of() { md5sum "$1" 2>/dev/null | awk '{print $1}'; }
last_line() { grep -a -F -- "$2" "$1" | tail -1; }

# The exact knob diff for an arm (parts + carrier + cache); traces are separate.
arm_knob() {
    case "$1" in
        PL_def) printf '%s\n' 'GGML_GAUDI_BATCH=0 GGML_GAUDI_PASS_CACHE=0' ;;
        PL_G24) printf '%s\n' 'GGML_GAUDI_DECODE_PARTS=24 GGML_GAUDI_BATCH=0 GGML_GAUDI_PASS_CACHE=0' ;;
        PL_Q24) printf '%s\n' 'GGML_GAUDI_Q4_DECODE_PARTS=24 GGML_GAUDI_BATCH=0 GGML_GAUDI_PASS_CACHE=0' ;;
        PB_def) printf '%s\n' 'GGML_GAUDI_PASS_CACHE=0' ;;
        PB_G24) printf '%s\n' 'GGML_GAUDI_DECODE_PARTS=24 GGML_GAUDI_PASS_CACHE=0' ;;
        *) return 1 ;;
    esac
}
arm_trace() {   # PL_* carry both traces; PB_* only OP_TRACE
    case "$1" in
        PL_def|PL_G24|PL_Q24) printf '%s\n' 'GGML_GAUDI_OP_TRACE=1 GGML_GAUDI_Q8_TRACE=1' ;;
        PB_def|PB_G24)        printf '%s\n' 'GGML_GAUDI_OP_TRACE=1' ;;
        *) return 1 ;;
    esac
}
is_perop_arm() { case "$1" in PL_*) return 0 ;; *) return 1 ;; esac; }

lut_gate() {   # <tree>
    [ "${H1289_NOLUT:-0}" = 1 ] && return 0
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
    REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
    [ -n "$REV" ] || REV=unknown
    OUT="${H1289_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi}"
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
    local a=$1 log rc att mock fault lprerow csv lpre knobs
    log="$OUT/${PFX}_${a}.$REV.log"
    csv="$OUT/${PFX}_prof_${a}.$REV.csv"
    lpre="$OUT/${PFX}_lpre_${a}.$REV.csv"
    N=$((N + 1))
    rm -f "$log" "$csv" "$lpre"
    local knob; knob="$(arm_knob "$a")" || return 2
    local trace; trace="$(arm_trace "$a")" || return 2
    # shellcheck disable=SC2206
    local -a EXTRA=($knob $trace
                    GGML_GAUDI_PERF_LOGGER=1 GGML_GAUDI_PERF_LOGGER_FREQUENCY=1
                    GGML_GAUDI_PROFILE="$csv" GGML_GAUDI_LAUNCH_TIMING=1
                    GGML_GAUDI_LPRE_SPLIT="$lpre")
    merge_env "${EXTRA[@]}"

    say ""
    say "== arm $a ($N): knob=[$knob] trace=[$trace] =="
    say "  CMD: env -u(all GGML_GAUDI_*) ${RUN_ENV[*]} ./llama-bench -m $M27 $BENCH_ARGS"
    env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
        ./llama-bench -m "$M27" $BENCH_ARGS > "$log" 2>&1
    rc=$?

    att=ok;  grep -aq '\[gaudi-device\] hlthunk launcher: card' "$log" || att=NO_ATTEST
    mock=$(grep -a -c 'MOCK launcher' "$log")
    [ "$mock" -gt 0 ] && att=MOCK
    fault=$(grep -aEc "$HARD_RE" "$log")
    local bench_build
    bench_build="$(grep -a -m1 -E '(^| )build: ' "$log" | sed 's/.*build: //')"

    say "  RUN rc=$rc log=$(basename "$log")"
    say "  BUILD ${bench_build:-NONE}"
    say "  ATTEST $(last_line "$log" 'hlthunk launcher: card')"
    say "  SCAN mock=$mock fault=$fault"
    say "  KNOBS $(last_line "$log" '[gaudi-knobs]' | cut -c1-1400)"

    # --- instrumentation rows -------------------------------------------------
    lprerow="$(grep -a '^seg,ALL,' "$lpre" 2>/dev/null | tail -1)"
    say "  LPRE $(basename "$lpre"): ${lprerow:-MISSING}"
    local b
    for b in build stage compute host_map unmap submit wait unmap_cb unmap_stg unmap_cpy unmap_d2h; do
        say "  TIMING $(last_line "$log" "] $b " | sed 's/^\[gaudi-timing\] //')"
    done
    say "  CENSUS $(last_line "$log" 'L10 census:' | sed 's/.*--- L10 census: //; s/ ---$//')"
    say "  CHUNKS $(last_line "$log" '--- chunks:' | sed 's/.*--- chunks: //; s/ ---$//')"
    say "  DEPS $(last_line "$log" '--- deps:' | sed 's/.*--- deps: //; s/ ---$//')"
    say "  TABLES $(grep -a -c 'Gaudi Timings:' "$log")  GTABLES_hostonly=$(grep -a -c 'Total time:' "$log")"
    say "  OPTRACE $(grep -a -c '^\[gaudi-op\]' "$log")  GEMVlaunch=$(grep -a -c 'launching gemv' "$log")  BUILDCHUNK=$(grep -a -c 'built [0-9]* chunk(s)' "$log")"
    say "  BENCH_TG $(grep -a ' tg32 ' "$log" | tail -1)"
    say "  BENCH_PP $(grep -a ' pp[0-9]* ' "$log" | tail -1)"

    # --- gates (exactly the plan's list) --------------------------------------
    local bad=0
    [ "$rc" -eq 0 ] || { say "  !! rc=$rc"; bad=1; }
    [ "$att" = ok ] || { say "  !! attestation=$att"; bad=1; }
    [ "$fault" -eq 0 ] || { say "  !! fault strings=$fault"; bad=1; }
    [ "$(grep -a -c 'Gaudi Timings:' "$log")" -ge 1 ] || { say "  !! no Gaudi Timings table"; bad=1; }
    [ -n "$lprerow" ] || { say "  !! no l_pre seg,ALL row"; bad=1; }
    grep -aq ' tg32 ' "$log" || { say "  !! no tg32 bench row"; bad=1; }
    local have_op have_pass have_graph
    have_op=$(grep -a -c '^op,' "$csv" 2>/dev/null || true)
    have_pass=$(grep -a -c '^pass,' "$csv" 2>/dev/null || true)
    have_graph=$(grep -a -c '^graph,' "$csv" 2>/dev/null || true)
    say "  CSV rows op=$have_op pass=$have_pass graph=$have_graph file=$(basename "$csv")"
    { [ "$have_op" -ge 1 ] && [ "$have_pass" -ge 1 ] && [ "$have_graph" -ge 1 ]; } || { say "  !! CSV missing op/pass/graph rows"; bad=1; }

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
    perop) ;;
    ''|help|-h|--help) usage; exit 2 ;;
    *) echo "$PFX: unknown subcommand '$CMD'" >&2; usage; exit 2 ;;
esac
[ -n "$ARMS" ] || { echo "$PFX: need an arm list" >&2; usage; exit 2; }

NLOADS=0
for _a in ${ARMS//,/ }; do
    NLOADS=$((NLOADS + 1))
    arm_knob "$_a" >/dev/null || die "unknown arm '$_a'"
    case " $ALL_ARMS " in *" $_a "*) ;; *) die "perop: '$_a' is not an arm" ;; esac
done
[ "$NLOADS" -le 2 ] || die "$NLOADS arms in ONE container invocation (<= 2); split the list."

init_tree
[ -f "$M27" ] || die "$M27 missing (the 27B lives in the MME tree, mounted rx)"

say "== $PFX $CMD $(date -u +%Y-%m-%dT%H:%M:%SZ) tree=$TREE_ABS rev=$REV container=$(hostname) arms=$ARMS =="
say "  binaries: llama-bench=$(md5of ./llama-bench) libggml-gaudi.so=$(md5of ./libggml-gaudi.so) llama-cli=$(md5of ./llama-cli) test-backend-ops=$(md5of ./test-backend-ops)"
say "  model $M27 $(stat -c %s "$M27" 2>/dev/null || echo '?') B"
for _f in tpc_func_lut.bin tpc_func_lut32.bin; do
    say "  LUT $TREE_ABS/kernels/$_f $(stat -c %s "$TREE_ABS/kernels/$_f" 2>/dev/null || echo MISSING) B md5=$(md5of "$TREE_ABS/kernels/$_f")"
done
lut_gate "$TREE_ABS" || { say "!! LUT gate failed -- no model load"; exit 1; }
say "  env at entry: $(env | grep -E '^(GGML_GAUDI_|GAUDI_)' | sort | tr '\n' ' ' | cut -c1-900)"

for _a in ${ARMS//,/ }; do
    run_arm "$_a" || exit 3
done
say "[$PFX $CMD $ARMS] DONE arms=$N faults=$FAULTS"
exit 0
