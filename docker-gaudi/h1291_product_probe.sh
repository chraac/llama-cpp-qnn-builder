#!/bin/bash
# h1291 -- the 27B decode device/idle split in the PRODUCT configuration
# (GGML_GAUDI_PASS_CACHE=1) at the current profiling tree, plus the
# 24-partition arm in the same configuration.  ZERO build, ZERO sync.
# AUTHORING: this file builds nothing and runs nothing on its own; it is copied
# to the card under ~/gaudi-device/run_logs/gaudi/h1291/ and run INSIDE the
# device container (the profiling tree is mounted read-only at
# /mnt/build_gaudi_prof; the 27B stays in the MME lane's tree, mounted
# read-only at /mnt/build_gaudi).  It writes only under $RUN_LOG_PATH/gaudi.
#
#   bench <arm>[,<arm>...]   <= 2 arms per container invocation (<= 2 x 27B
#                            loads), one process per arm, never two at once.
#
# Every arm is llama-bench -m $M27 -p 0 -n 64 -r 3 -ngl 99 -lm dio.
# Arms (knobs in addition to KERNEL_PATH / REQUIRE_LUTS=1 / LAUNCH=hlthunk):
#   PR_bare    PASS_CACHE=1                                     (no CSV)
#   PR_prof    PASS_CACHE=1                 + PROFILE, LAUNCH_TIMING, LPRE_SPLIT
#   PR_nocache PASS_CACHE=0                 + PROFILE, LAUNCH_TIMING, LPRE_SPLIT
#   PR_cache24 PASS_CACHE=1 DECODE_PARTS=24 + PROFILE, LAUNCH_TIMING, LPRE_SPLIT
#   PR_both   PASS_CACHE=1 BATCH_WAIT=words PASS_CACHE_WORDS=1 MAILBOX_HOST=1
#             Q4_DECODE_PARTS=24            + PROFILE, LAUNCH_TIMING, LPRE_SPLIT
#             (h1305: the product configuration the release tree now runs by
#             default -- both shipped defaults on. On a tree where those knobs
#             are still default-off, as the profiling tree at c3405feeb6 is,
#             they are set explicitly here; on a tree where they are the
#             default the explicit values are the same values.)
# No OP_TRACE, no Q8_TRACE and no PERF_LOGGER in any arm.
#
# A hard-fault string, a MOCK line, a missing card attestation, a non-zero rc,
# a missing tg64 bench row, or (for the three profiling arms) a profile CSV
# without pass/graph rows or an l_pre CSV without its seg,ALL row STOPS the
# campaign at the first occurrence -- no retry, no next arm.
#
# Test seam: H1291_TREE, H1291_MODEL, H1291_OUT, H1291_NOLUT.
set -u

PFX=h1291
TREE="${H1291_TREE:-/mnt/build_gaudi_prof}"
M27="${H1291_MODEL:-/mnt/build_gaudi/models/Qwen3.8-27B-q4.gguf}"
BENCH_ARGS='-p 0 -n 64 -r 3 -ngl 99 -lm dio'
HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|no usable device|device reset|repack: reading the weight back failed|upload failed|submit_at: ioctl failed|staging_upload submit rejected|Device or resource busy|hlthunk_device_memory_alloc failed|needs a TPC LUT payload|std::bad_alloc|Segmentation fault|Aborted \(core'
ALL_ARMS='PR_bare PR_prof PR_nocache PR_cache24 PR_both'

TREE_ABS=''
OUT=''
REV=''
SUMLOG=''
N=0
# arms that reached the END of the gate block. A bash expansion error inside
# run_arm aborts the function and the arm loop and then lets the script
# continue at top level with rc 0 (h1303), so the DONE line counts this, not N.
ARMS_DONE=0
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

# The exact knob diff for an arm.  PR_bare carries the cache flag and nothing
# else; the other three additionally carry the three profiling knobs (added in
# run_arm).  No arm carries a trace knob or the perf logger.
arm_knob() {
    case "$1" in
        PR_bare)    printf '%s\n' 'GGML_GAUDI_PASS_CACHE=1' ;;
        PR_prof)    printf '%s\n' 'GGML_GAUDI_PASS_CACHE=1' ;;
        PR_nocache) printf '%s\n' 'GGML_GAUDI_PASS_CACHE=0' ;;
        PR_cache24) printf '%s\n' 'GGML_GAUDI_DECODE_PARTS=24 GGML_GAUDI_PASS_CACHE=1' ;;
        PR_both)    printf '%s\n' 'GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_BATCH_WAIT=words GGML_GAUDI_PASS_CACHE_WORDS=1 GGML_GAUDI_MAILBOX_HOST=1 GGML_GAUDI_Q4_DECODE_PARTS=24' ;;
        *) return 1 ;;
    esac
}
# the arms that write a profile CSV and an l_pre CSV
is_prof_arm() { case "$1" in PR_prof|PR_nocache|PR_cache24|PR_both) return 0 ;; *) return 1 ;; esac; }

lut_gate() {   # <kernels dir>
    [ "${H1291_NOLUT:-0}" = 1 ] && return 0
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
    OUT="${H1291_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi}"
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

    # --- instrumentation rows -------------------------------------------------
    lprerow=''
    if is_prof_arm "$a"; then
        lprerow="$(grep -a '^seg,ALL,' "$lpre" 2>/dev/null | tail -1)"
        say "  LPRE $(basename "$lpre"): ${lprerow:-MISSING}"
    else
        say "  LPRE none (PR_bare writes no CSV)"
    fi
    local b
    for b in build stage compute host_map unmap submit wait unmap_cb unmap_stg unmap_cpy unmap_d2h; do
        say "  TIMING $(last_line "$log" "] $b " | sed 's/^\[gaudi-timing\] //')"
    done
    say "  CENSUS $(last_line "$log" 'L10 census:')"
    say "  S20 $(last_line "$log" '--- S20:')"
    say "  CHUNKS $(last_line "$log" '--- chunks:')"
    say "  DEPS $(last_line "$log" '--- deps:')"
    say "  TABLES $(grep -a -c 'Gaudi Timings:' "$log")  GTABLES_hostonly=$(grep -a -c 'Total time:' "$log")"
    say "  BENCH_TG $(grep -a ' tg64 ' "$log" | tail -1)"
    say "  BENCH_PP $(grep -a ' pp[0-9]* ' "$log" | tail -1)"

    local have_op=0 have_pass=0 have_graph=0
    if is_prof_arm "$a"; then
        have_op=$(grep -a -c '^op,' "$csv" 2>/dev/null || true)
        have_pass=$(grep -a -c '^pass,' "$csv" 2>/dev/null || true)
        have_graph=$(grep -a -c '^graph,' "$csv" 2>/dev/null || true)
        say "  CSV rows op=$have_op pass=$have_pass graph=$have_graph file=$(basename "$csv") bytes=$(stat -c %s "$csv" 2>/dev/null || echo '?')"
    else
        say "  CSV none (PR_bare writes no CSV)"
    fi

    # --- gates (exactly the plan's list) --------------------------------------
    local bad=0
    [ "$rc" -eq 0 ] || { say "  !! rc=$rc"; bad=1; }
    [ "$att" = ok ] || { say "  !! attestation=$att"; bad=1; }
    [ "$fault" -eq 0 ] || { say "  !! fault strings=$fault"; bad=1; }
    grep -aq ' tg64 ' "$log" || { say "  !! no tg64 bench row"; bad=1; }
    if is_prof_arm "$a"; then
        [ -n "$lprerow" ] || { say "  !! no l_pre seg,ALL row"; bad=1; }
        # op rows are NOT required (a pass-cache hit skips the node loop); the
        # pass and graph rows are.
        { [ "$have_pass" -ge 1 ] && [ "$have_graph" -ge 1 ]; } || { say "  !! CSV missing pass/graph rows"; bad=1; }
    fi

    if [ "$bad" -ne 0 ]; then
        FAULTS=$((FAULTS + 1))
        ARMS_DONE=$((ARMS_DONE + 1))
        say "ARM $a rev=$REV rc=$rc att=$att fault=$fault RESULT=fault"
        say "[$PFX arm $a] STOPPED faults=$FAULTS"
        return 1
    fi
    ARMS_DONE=$((ARMS_DONE + 1))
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
# No silent partial run: every requested arm must have reached its gates.
NREQ=0
for _a in ${ARMS//,/ }; do NREQ=$((NREQ + 1)); done
if [ "$ARMS_DONE" -ne "$NREQ" ]; then
    say "!! INCOMPLETE: $ARMS_DONE of $NREQ arms reached their gates -- this invocation is NOT a result"
    say "[$PFX $CMD $ARMS] FAILED arms_done=$ARMS_DONE arms_requested=$NREQ faults=$FAULTS"
    exit 3
fi
say "[$PFX $CMD $ARMS] DONE arms=$ARMS_DONE faults=$FAULTS"
exit 0
