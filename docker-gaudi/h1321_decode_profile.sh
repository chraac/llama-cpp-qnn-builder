#!/bin/bash
# h1321 -- the DECODE op-profile under the experimental scal pass (PASSON)
# against the shipped route (SHIPPED), with the project's profiling instruments
# (GGML_GAUDI_PROFILE / PERF_LOGGER / LAUNCH_TIMING / LPRE_SPLIT / OP_TRACE).
# Build-free; run INSIDE the device container. ONE arm per invocation:
#
#   profile <arm>
#
# The profiling tree is swapped into the only compose mount, /mnt/build_gaudi
# (run_device.sh --build-dir build_gaudi_prof). The card host's own models/
# travels with that swap, so the GGUFs are $TREE/models/<...>.gguf. Every write
# lands under $RUN_LOG_PATH/gaudi/h1321/ (default /mnt/run_logs/gaudi/h1321/).
#
# Every arm: ./llama-bench -m <model> -p 0 -n 32 -r 1 -ngl 99 -lm dio -v
#   (-v because the pass lines, the chunks: line and the census are INFO and
#    llama-bench silences INFO without it.)
#
# Common env (every arm):
#   GGML_GAUDI_KERNEL_PATH=<tree>/kernels  GGML_GAUDI_REQUIRE_LUTS=1
#   GGML_GAUDI_LAUNCH=hlthunk  GGML_GAUDI_PROFILE=<out>/<arm>_prof.csv
#   GGML_GAUDI_LAUNCH_TIMING=1
#
#   arm    model route   set  extra
#   A_S27  27B   SHIPPED A    (the product path: the container's PASS_CACHE default)
#   A_P27  27B   PASSON  A
#   B_S27  27B   SHIPPED B    PASS_CACHE=0 PERF_LOGGER=1 PERF_LOGGER_FREQUENCY=1
#                             LPRE_SPLIT=<out>/<arm>_lpre.csv OP_TRACE=1
#   B_P27  27B   PASSON  B    (the same B set)
#   A_S1   1B    SHIPPED A
#   A_P1   1B    PASSON  A
#   B_S1   1B    SHIPPED B
#   B_P1   1B    PASSON  B
#
# PASSON (P arms only): SCAL_OPERANDS=1 SCAL_PASS=1 SCAL_COPY=1
#   SCAL_PASS_ROUTE=vendor.  GGML_GAUDI_TPC_LAUNCH_FORM IS NEVER SET (the scal
#   pass's default form is the only safe one).
#
# Set A is "the product path: pass cache at its default". The compose file
# resolves GGML_GAUDI_PASS_CACHE to "1" when the host leaves it unset, and the
# source default (env absent) is OFF -- so this driver unsets every inherited
# GGML_GAUDI_* EXCEPT PASS_CACHE: A arms keep the container's product default,
# B arms override it to 0 explicitly.
#
# A failed gate -- rc, card attestation, a MOCK line, a hard-fault string, a
# missing CSV row kind (op/pass/graph/sync; token for 27B, graph>=2 + gap>=1 for
# 1B), no chunks: line, no tg32 bench row, the wrong scal-pass engagement on a
# P/S arm, a submit refusal or a mailbox miss -- STOPS the invocation at once.
# No retry, no next arm.
#
# Test seam: H1321_TREE, H1321_M1, H1321_M27, H1321_OUT.
set -u

PFX=h1321
TREE="${H1321_TREE:-/mnt/build_gaudi}"
M1="${H1321_M1:-$TREE/models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf}"
M27="${H1321_M27:-$TREE/models/Qwen3.8-27B-q4.gguf}"
BENCH_ARGS='-p 0 -n 32 -r 1 -ngl 99 -lm dio -v'
HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|no usable device|device reset|exceeds LUT cache'
ALL_ARMS='A_S27 A_P27 B_S27 B_P27 A_S1 A_P1 B_S1 B_P1'

TREE_ABS=''
OUT=''
REV=''
N=0

usage() {
    sed -n '2,/^set -u/p' "$0" | sed -n 's/^# \{0,1\}//p'
    echo
    echo "arms: $ALL_ARMS"
    echo "usage: $0 profile <arm>   (ONE arm per invocation)"
}

die() { echo "$PFX: $*" >&2; exit 1; }
md5of() { md5sum "$1" 2>/dev/null | awk '{print $1}'; }
last_line() { grep -a -F -- "$2" "$1" | tail -1; }
say() { echo "$@"; }

arm_model() {   # <arm> -> the model path
    case "$1" in
        *27) printf '%s\n' "$M27" ;;
        *1)  printf '%s\n' "$M1"  ;;
        *) return 1 ;;
    esac
}
is_pas_arm()  { case "$1" in *_P*) return 0 ;; *) return 1 ;; esac; }
is_setb_arm() { case "$1" in B_*)  return 0 ;; *) return 1 ;; esac; }
is_1b_arm()   { case "$1" in *1)   return 0 ;; *) return 1 ;; esac; }

lut_gate() {   # <tree>
    local kd="$1/kernels"
    [ -s "$kd/tpc_func_lut.bin" ]   || { echo "  !! LUT MISSING $kd/tpc_func_lut.bin -- refusing any model load" >&2; return 1; }
    [ -s "$kd/tpc_func_lut32.bin" ] || { echo "  !! LUT MISSING $kd/tpc_func_lut32.bin -- refusing any model load" >&2; return 1; }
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
    if [ -n "${H1321_OUT:-}" ]; then
        OUT="$H1321_OUT"
    elif [ -n "${RUN_LOG_PATH:-}" ]; then
        OUT="$RUN_LOG_PATH/gaudi/h1321"
    else
        OUT="/mnt/run_logs/gaudi/h1321"
    fi
    mkdir -p "$OUT" || die "cannot create $OUT"
    # the profiling tree's own libraries FIRST (never another tree's)
    export LD_LIBRARY_PATH="$TREE_ABS:${LD_LIBRARY_PATH:-/usr/local/lib}"
    BASE_ENV=(GGML_GAUDI_KERNEL_PATH="$TREE_ABS/kernels" GGML_GAUDI_REQUIRE_LUTS=1
              GGML_GAUDI_LAUNCH=hlthunk)
    # Unset every inherited GGML_GAUDI_* EXCEPT PASS_CACHE (see the header: set A
    # keeps the container's product default for it).
    UNSET_ARGS=()
    for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
        [ "$_k" = GGML_GAUDI_PASS_CACHE ] && continue
        UNSET_ARGS+=(-u "$_k")
    done
    UNSET_ARGS+=(-u GAUDI_SUBMIT)
}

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
    local a=$1 log rc att mock fault eng pl ref mis model
    log="$OUT/${a}.log"
    csv="$OUT/${a}_prof.csv"
    lpre="$OUT/${a}_lpre.csv"
    N=$((N + 1))
    rm -f "$log" "$csv" "$lpre"
    model="$(arm_model "$a")" || die "unknown arm '$a'"
    [ -f "$model" ] || die "model missing: $model"

    local -a EXTRA=()
    EXTRA+=(GGML_GAUDI_PROFILE="$csv" GGML_GAUDI_LAUNCH_TIMING=1)
    if is_setb_arm "$a"; then
        EXTRA+=(GGML_GAUDI_PASS_CACHE=0 GGML_GAUDI_PERF_LOGGER=1
                GGML_GAUDI_PERF_LOGGER_FREQUENCY=1 GGML_GAUDI_LPRE_SPLIT="$lpre"
                GGML_GAUDI_OP_TRACE=1)
    fi
    if is_pas_arm "$a"; then
        EXTRA+=(GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_PASS=1
                GGML_GAUDI_SCAL_COPY=1 GGML_GAUDI_SCAL_PASS_ROUTE=vendor)
    fi
    merge_env "${EXTRA[@]}"

    local route setl
    route=$(is_pas_arm "$a" && echo PASSON || echo SHIPPED)
    setl=$(is_setb_arm "$a" && echo B || echo A)
    say ""
    say "== arm $a ($N): model=$(basename "$model") route=$route set=$setl =="
    say "  ENV: ${RUN_ENV[*]}"
    env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
        ./llama-bench -m "$model" $BENCH_ARGS > "$log" 2>&1
    rc=$?

    att=ok;  grep -aq 'hlthunk launcher: card' "$log" || att=NO_ATTEST
    mock=$(grep -a -c 'MOCK launcher' "$log")
    [ "$mock" -gt 0 ] && att=MOCK
    fault=$(grep -aEc "$HARD_RE" "$log")
    eng=$(grep -a -c 'scal pass default' "$log")
    pl=$(grep -a -c '\[gaudi-scal-pass\] pass=' "$log")
    ref=$(grep -a -c 'submit refused' "$log")
    mis=$(grep -a -c 'mailbox host wait missed' "$log")
    local bench_build
    bench_build="$(grep -a -m1 -E '(^| )build: ' "$log" | sed 's/.*build: //')"

    say "  RUN rc=$rc log=$(basename "$log")"
    say "  BUILD ${bench_build:-NONE}"
    say "  ATTEST $(last_line "$log" 'hlthunk launcher: card')"
    say "  PASS_CACHE_ENV ${GGML_GAUDI_PASS_CACHE:-<unset>}"
    say "  SCAN mock=$mock fault=$fault engage=$eng passlines=$pl refused=$ref missed=$mis"

    local k kinds have_op=0 have_stage=0 have_pass=0 have_graph=0 have_gap=0 have_sync=0 have_copy=0 have_api=0 have_token=0
    kinds=''
    if [ -f "$csv" ]; then
        for k in op stage pass graph gap sync copy api token; do
            local c; c=$(grep -a -c "^$k," "$csv")
            kinds="$kinds $k=$c"
            case "$k" in
                op) have_op=$c ;; stage) have_stage=$c ;; pass) have_pass=$c ;;
                graph) have_graph=$c ;; gap) have_gap=$c ;; sync) have_sync=$c ;;
                copy) have_copy=$c ;; api) have_api=$c ;; token) have_token=$c ;;
            esac
        done
    fi
    say "  CSV${kinds} file=$(basename "$csv")"
    say "  CHUNKS $(last_line "$log" '--- chunks:' | sed 's/.*--- chunks: //; s/ ---$//')"
    say "  CENSUS $(last_line "$log" 'L10 census:' | sed 's/.*--- L10 census: //; s/ ---$//')"
    say "  TG32 $(grep -a ' tg32 ' "$log" | tail -1)"

    local bad=0
    [ "$rc" -eq 0 ] || { say "  !! rc=$rc"; bad=1; }
    [ "$att" = ok ] || { say "  !! attestation=$att"; bad=1; }
    [ "$mock" -eq 0 ] || { say "  !! MOCK launcher lines=$mock"; bad=1; }
    [ "$fault" -eq 0 ] || { say "  !! hard-fault strings=$fault"; bad=1; }
    [ "$ref" -eq 0 ] || { say "  !! submit refused=$ref"; bad=1; }
    [ "$mis" -eq 0 ] || { say "  !! mailbox host wait missed=$mis"; bad=1; }
    { [ "$have_op" -ge 1 ] && [ "$have_pass" -ge 1 ] && [ "$have_graph" -ge 1 ] \
        && [ "$have_sync" -ge 1 ]; } || \
        { say "  !! CSV missing op/pass/graph/sync rows (op=$have_op pass=$have_pass graph=$have_graph sync=$have_sync)"; bad=1; }
    # token boundary: the 27B splits a token into many Gaudi graphs (CPU-split
    # islands) and emits `token` rows; the 1B decodes one Gaudi graph per token,
    # so its `graph` rows ARE the token boundaries and it emits no `token` row
    # (h1321 coordinator gate fix). 1B arms gate on graph>=2 and gap>=1 instead.
    if is_1b_arm "$a"; then
        { [ "$have_graph" -ge 2 ] && [ "$have_gap" -ge 1 ]; } || \
            { say "  !! 1B CSV missing token-boundary rows (graph=$have_graph gap=$have_gap; want graph>=2, gap>=1)"; bad=1; }
    else
        [ "$have_token" -ge 1 ] || { say "  !! CSV missing token rows (token=$have_token)"; bad=1; }
    fi
    grep -aq -- '--- chunks:' "$log" || { say "  !! no chunks: line"; bad=1; }
    grep -aq ' tg32 ' "$log" || { say "  !! no tg32 bench row"; bad=1; }
    if is_pas_arm "$a"; then
        [ "$eng" -eq 1 ] || { say "  !! PASSON engagement line count=$eng (want exactly 1)"; bad=1; }
        [ "$pl" -ge 1 ] || { say "  !! PASSON: no [gaudi-scal-pass] pass= line"; bad=1; }
    else
        [ "$eng" -eq 0 ] || { say "  !! SHIPPED arm carries the scal-pass engagement line ($eng)"; bad=1; }
        [ "$pl" -eq 0 ] || { say "  !! SHIPPED arm has $pl [gaudi-scal-pass] pass= line(s)"; bad=1; }
    fi

    if [ "$bad" -ne 0 ]; then
        say "ARM $a rev=$REV rc=$rc att=$att fault=$fault RESULT=fault"
        say "[$PFX arm $a] STOPPED"
        return 1
    fi
    say "ARM $a rev=$REV rc=$rc att=ok fault=0 RESULT=ok"
    return 0
}

# ---------------------------------------------------------------------------
CMD="${1:-}"
ARM="${2:-}"
case "$CMD" in
    profile) ;;
    ''|help|-h|--help) usage; exit 2 ;;
    *) echo "$PFX: unknown subcommand '$CMD'" >&2; usage; exit 2 ;;
esac
[ -n "$ARM" ] || { echo "$PFX: need an arm" >&2; usage; exit 2; }
case " $ALL_ARMS " in *" $ARM "*) ;; *) die "profile: '$ARM' is not an arm" ;; esac

init_tree
lut_gate "$TREE_ABS" || { say "!! LUT gate failed -- no model load"; exit 1; }

say "== $PFX profile $ARM $(date -u +%Y-%m-%dT%H:%M:%SZ) tree=$TREE_ABS rev=$REV container=$(hostname) =="
say "  build_rev.txt=$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
say "  binaries: llama-bench=$(md5of ./llama-bench) libggml-gaudi.so=$(md5of ./libggml-gaudi.so) llama-cli=$(md5of ./llama-cli) test-backend-ops=$(md5of ./test-backend-ops)"
say "  env at entry: $(env | grep -E '^(GGML_GAUDI_|GAUDI_)' | sort | tr '\n' ' ' | cut -c1-900)"
say "  PASS_CACHE at entry: ${GGML_GAUDI_PASS_CACHE:-<unset>}"

run_arm "$ARM" || exit 3
say "[$PFX profile $ARM] DONE"
exit 0
