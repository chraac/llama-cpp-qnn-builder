#!/bin/bash
# h1292 -- does GGML_GAUDI_BATCH_WAIT=words return a pass completion earlier
# than the blocking hlthunk_wait_for_cs?  One cache-off control (WW_off) and one
# word-wait arm (WW_words), same profiling tree, so the pair is from one
# campaign.  ZERO build, ZERO sync.
# AUTHORING: this file builds nothing and runs nothing on its own; it is copied
# to the card under ~/gaudi-device/run_logs/gaudi/h1292/ and run INSIDE the
# device container (the profiling tree is mounted read-only at
# /mnt/build_gaudi_prof; the 27B model stays in the MME lane's tree, mounted
# read-only at /mnt/build_gaudi).  It writes only under $RUN_LOG_PATH/gaudi.
#
#   bench <arm>[,<arm>...]   <= 2 arms per container invocation (<= 2 x 27B
#                            loads), one process per arm, never two at once.
#
# Every arm is llama-bench -m $M27 -p 0 -n 64 -r 3 -ngl 99 -lm dio.
# Base env (KERNEL_PATH / REQUIRE_LUTS=1 / LAUNCH=hlthunk), plus per arm:
#   WW_off       PASS_CACHE=0 + PROFILE, LAUNCH_TIMING, LPRE_SPLIT
#   WW_words     the same four + BATCH_WAIT=words + BATCH_WAIT_TRACE=1
#   WW_words_nt  the WW_words knobs with BATCH_WAIT_TRACE unset (the trace
#                printed ~8,750 lines/token to unbuffered stderr; this arm is
#                the words mode without that instrumentation)
# No OP_TRACE, no Q8_TRACE, no PERF_LOGGER in any arm.
#
# The pass cache is off in BOTH arms: pass_cache_on() requires
# !batch_wait_words_, so words is a cache-off path by construction; cancelling
# the prepared pass in both keeps the pair one variable apart.
#
# ENGAGEMENT (mission gate): GGML_GAUDI_BATCH_WAIT=words silently falls back to
# the blocking CS wait unless publish-on-behalf && op-half && tpc-publish all
# hold (gaudi-launch-hlthunk.cpp ~3644; defaults true, disabled by BATCH_PUB=msg
# / =kernel or PUB_OP=0).  The knob value must be exactly "words" (any other is
# silent-off).  When the word wait RUNS, batch_wait_words_pass() prints one
# `[gaudi-h667-words] N published words reached ...` line per pass (fprintf,
# always) and one `[gaudi-h667-word] ...` line per word with
# GGML_GAUDI_BATCH_WAIT_TRACE=1.  The init "waits on the published words" line
# is GGML_LOG_INFO and llama-bench suppresses INFO, so the [gaudi-h667-words]
# lines are the engagement proof.  WW_words must have >= 1 such line and no
# `keeping the CS wait`; WW_off must have zero (it is the blocking control).
#
# A hard-fault string, a MOCK line, a missing card attestation, a non-zero rc,
# a missing tg64 bench row, a profile CSV without pass/graph rows, an l_pre CSV
# without its seg,ALL row, or a failed engagement check STOPS the campaign at
# the first occurrence -- no retry, no next arm.
#
# Test seam: H1292_TREE, H1292_MODEL, H1292_OUT, H1292_NOLUT.
set -u

PFX=h1292
TREE="${H1292_TREE:-/mnt/build_gaudi_prof}"
M27="${H1292_MODEL:-/mnt/build_gaudi/models/Qwen3.8-27B-q4.gguf}"
BENCH_ARGS='-p 0 -n 64 -r 3 -ngl 99 -lm dio'
HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|no usable device|device reset|repack: reading the weight back failed|upload failed|submit_at: ioctl failed|staging_upload submit rejected|Device or resource busy|hlthunk_device_memory_alloc failed|needs a TPC LUT payload|std::bad_alloc|Segmentation fault|Aborted \(core'
ALL_ARMS='WW_off WW_words WW_words_nt'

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
    echo "usage: $0 bench <arm[,arm...]>   (<= 2 arms per invocation)"
}

die() { echo "$PFX: $*" >&2; exit 1; }
md5of() { md5sum "$1" 2>/dev/null | awk '{print $1}'; }
last_line() { grep -a -F -- "$2" "$1" | tail -1; }

# The exact knob diff for an arm.  Both carry PASS_CACHE=0; the three profiling
# knobs are added in run_arm; WW_words adds the word wait and its trace.
arm_knob() {
    case "$1" in
        WW_off)      printf '%s\n' 'GGML_GAUDI_PASS_CACHE=0' ;;
        WW_words)    printf '%s\n' 'GGML_GAUDI_PASS_CACHE=0 GGML_GAUDI_BATCH_WAIT=words' ;;
        WW_words_nt) printf '%s\n' 'GGML_GAUDI_PASS_CACHE=0 GGML_GAUDI_BATCH_WAIT=words' ;;
        *) return 1 ;;
    esac
}
is_prof_arm() { case "$1" in WW_off|WW_words|WW_words_nt) return 0 ;; *) return 1 ;; esac; }

# pull one knob's value out of the [gaudi-knobs] line: "NAME=value" (value may
# be "(unset)"); empty if the line/name is absent.
knob_val() {   # <log> <NAME>
    grep -a -o "$2=[^ ]*" "$1" 2>/dev/null | tail -1
}

lut_gate() {   # <kernels dir>
    [ "${H1292_NOLUT:-0}" = 1 ] && return 0
    local kd="$1"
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
    OUT="${H1292_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi}"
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

    local -a EXTRA=($knob)
    if is_prof_arm "$a"; then
        EXTRA+=(GGML_GAUDI_PROFILE="$csv" GGML_GAUDI_LAUNCH_TIMING=1
                GGML_GAUDI_LPRE_SPLIT="$lpre")
    fi
    # the word-wait trace is what prints one line per waited word; only the
    # traced words arm carries it (WW_words_nt leaves it unset).
    [ "$a" = WW_words ] && EXTRA+=(GGML_GAUDI_BATCH_WAIT_TRACE=1)
    merge_env "${EXTRA[@]}"

    say ""
    say "== arm $a ($N): knob=[$knob] prof=$(is_prof_arm "$a" && echo yes || echo no) =="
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

    say "  RUN rc=$rc log=$(basename "$log") bytes=$(stat -c %s "$log" 2>/dev/null || echo '?')"
    say "  BUILD ${bench_build:-NONE}"
    say "  ATTEST $(last_line "$log" 'hlthunk launcher: card')"
    say "  SCAN mock=$mock fault=$fault"
    say "  KNOBS $(last_line "$log" '[gaudi-knobs]')"
    # the four knobs the engagement reads, named individually
    say "  ENG_KNOBS BATCH_WAIT=$(knob_val "$log" GGML_GAUDI_BATCH_WAIT)"
    say "            BATCH_WAIT_TRACE=$(knob_val "$log" GGML_GAUDI_BATCH_WAIT_TRACE)"
    say "            BATCH_PUB=$(knob_val "$log" GGML_GAUDI_BATCH_PUB)"
    say "            PUB_OP=$(knob_val "$log" GGML_GAUDI_PUB_OP)"

    # --- engagement evidence ----------------------------------------------
    local wordpass wordline wordtrace fallback
    wordpass=$(grep -a -c '\[gaudi-h667-words\]' "$log")
    wordtrace=$(grep -a -c '\[gaudi-h667-word\]' "$log")
    fallback=$(grep -a -c 'keeping the CS wait' "$log")
    wordline="$(last_line "$log" '[gaudi-h667-words]')"
    say "  ENG_WORDS word_pass_lines=$wordpass per_word_trace_lines=$wordtrace fallback_lines=$fallback"
    say "  ENG_SAMPLE ${wordline:-NONE}"

    # --- instrumentation rows ---------------------------------------------
    lprerow=''
    if is_prof_arm "$a"; then
        lprerow="$(grep -a '^seg,ALL,' "$lpre" 2>/dev/null | tail -1)"
        say "  LPRE $(basename "$lpre"): ${lprerow:-MISSING}"
    else
        say "  LPRE none"
    fi
    local b
    for b in build stage compute host_map unmap submit wait unmap_cb unmap_stg unmap_cpy unmap_d2h; do
        say "  TIMING $(last_line "$log" "] $b " | sed 's/^\[gaudi-timing\] //')"
    done
    say "  CENSUS $(last_line "$log" 'L10 census:')"
    say "  S20 $(last_line "$log" '--- S20:')"
    say "  DEPSCENSUS $(last_line "$log" '--- deps:')"
    say "  BENCH_TG $(grep -a ' tg64 ' "$log" | tail -1)"

    local have_op=0 have_pass=0 have_graph=0 api_wait=0 api_submit=0
    if is_prof_arm "$a"; then
        have_op=$(grep -a -c '^op,' "$csv" 2>/dev/null || true)
        have_pass=$(grep -a -c '^pass,' "$csv" 2>/dev/null || true)
        have_graph=$(grep -a -c '^graph,' "$csv" 2>/dev/null || true)
        api_wait=$(grep -a -c '^api,hlthunk_wait_for_cs,' "$csv" 2>/dev/null || true)
        api_submit=$(grep -a -c '^api,hlthunk_command_submission,' "$csv" 2>/dev/null || true)
        say "  CSV rows op=$have_op pass=$have_pass graph=$have_graph api_wait=$api_wait api_submit=$api_submit file=$(basename "$csv") bytes=$(stat -c %s "$csv" 2>/dev/null || echo '?')"
    else
        say "  CSV none"
    fi

    # --- gates -------------------------------------------------------------
    local bad=0
    [ "$rc" -eq 0 ] || { say "  !! rc=$rc"; bad=1; }
    [ "$att" = ok ] || { say "  !! attestation=$att"; bad=1; }
    [ "$fault" -eq 0 ] || { say "  !! fault strings=$fault"; bad=1; }
    grep -aq ' tg64 ' "$log" || { say "  !! no tg64 bench row"; bad=1; }
    if is_prof_arm "$a"; then
        [ -n "$lprerow" ] || { say "  !! no l_pre seg,ALL row"; bad=1; }
        { [ "$have_pass" -ge 1 ] && [ "$have_graph" -ge 1 ]; } || { say "  !! CSV missing pass/graph rows"; bad=1; }
    fi
    case "$a" in
        WW_words|WW_words_nt)
            [ "$wordpass" -ge 1 ] || { say "  !! ENGAGEMENT: no [gaudi-h667-words] line -- word wait did NOT run"; bad=1; }
            [ "$fallback" -eq 0 ] || { say "  !! ENGAGEMENT: fallback line present"; bad=1; }
            knob_val "$log" GGML_GAUDI_BATCH_WAIT | grep -q '=words$' || { say "  !! ENGAGEMENT: BATCH_WAIT is not words"; bad=1; }
            [ "$a" = WW_words_nt ] && { [ "$wordtrace" -eq 0 ] || { say "  !! ENGAGEMENT: per-word trace lines on the no-trace arm"; bad=1; }; }
            ;;
        *)
            [ "$wordpass" -eq 0 ] || { say "  !! CONTROL: [gaudi-h667-words] lines on the blocking arm"; bad=1; }
            ;;
    esac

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
    bench) ;;
    ''|help|-h|--help) usage; exit 2 ;;
    *) echo "$PFX: unknown subcommand '$CMD'" >&2; usage; exit 2 ;;
esac
[ -n "$ARMS" ] || { echo "$PFX: need an arm list" >&2; usage; exit 2; }

NLOADS=0
for _a in ${ARMS//,/ }; do
    NLOADS=$((NLOADS + 1))
    arm_knob "$_a" >/dev/null || die "unknown arm '$_a'"
    case " $ALL_ARMS " in *" $_a "*) ;; *) die "bench: '$_a' is not an arm" ;; esac
done
[ "$NLOADS" -le 2 ] || die "$NLOADS arms in ONE container invocation (<= 2); split the list."

init_tree
[ -f "$M27" ] || die "$M27 missing (the 27B lives in the MME tree, mounted rx)"
lut_gate "$TREE_ABS/kernels" || { say "!! LUT gate failed -- no model load"; exit 1; }

say "== $PFX $CMD $(date -u +%Y-%m-%dT%H:%M:%SZ) tree=$TREE_ABS rev=$REV container=$(hostname) arms=$ARMS =="
say "  binaries: llama-bench=$(md5of ./llama-bench) libggml-gaudi.so=$(md5of ./libggml-gaudi.so)"
say "  model $M27 $(stat -c %s "$M27" 2>/dev/null || echo '?') B"
say "  build_rev.txt $(cat build_rev.txt 2>/dev/null | tr -d '\r\n')"
for _f in tpc_func_lut.bin tpc_func_lut32.bin; do
    say "  LUT $TREE_ABS/kernels/$_f $(stat -c %s "$TREE_ABS/kernels/$_f" 2>/dev/null || echo MISSING) B md5=$(md5of "$TREE_ABS/kernels/$_f")"
done
say "  env at entry: $(env | grep -E '^(GGML_GAUDI_|GAUDI_)' | sort | tr '\n' ' ' | cut -c1-900)"

for _a in ${ARMS//,/ }; do
    run_arm "$_a" || exit 3
done
say "[$PFX $CMD $ARMS] DONE arms=$N faults=$FAULTS"
exit 0
