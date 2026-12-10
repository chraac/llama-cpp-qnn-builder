#!/bin/bash
# h1325 -- the scal pass's decode profile WITH the list cache (h1321's driver,
# extended): Item 1's eight model-level arms plus two second-process repeats,
# Item 2's timing arms, Item 3's one-knob price arms and Item 5's untraced
# bench anchors. Build-free; run INSIDE the device container. ONE arm per
# invocation.
#
# Run it from <builder> through the card transport (the script is copied into
# build_gaudi/ and invoked inside the container):
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir build_gaudi_prof -- \
#       env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels timeout 1800 \
#       ./h1325_probe.sh <cmd> <arm>
#
# Subcommands and arms (every arm is one llama-bench process, one model load):
#   device                1B, PASSON, the A_P1 recipe. First contact on the
#                         profiling tree: both engagement lines, the CSV row
#                         kinds, no fault. The plan wrote "1 x 27B smoke"; a
#                         1B load proves the same tree for less RAM and time.
#   profile <arm>         A_S27 A_P27 B_S27 B_P27 A_S1 A_P1 B_S1 B_P1
#                         A_P27r A_P1r    (the r arms repeat A_P27/A_P1 in a
#                         second process; Item 1)
#   timing  <arm>         T_P27 T_P1      (A_P27/A_P1 + SCAL_PASS_TIMING=1;
#                         Item 2)
#   price   <arm>         L0_P27 L0_P1    (A_P + SCAL_PASS_LIST_CACHE=0)
#                         C0_P27 C0_P1    (A_P + PASS_CACHE=0)
#                         SP0_P1          (A_P1 + SCAL_PASS_SPLIT=0)
#                         SV_27           (SHIPPED A + TPC_LAUNCH_FORM=vendor)
#                         Item 3; exactly one knob differs from its A_P/A_S
#                         arm. SV_27 is REFUSED if any of the four scal route
#                         knobs is non-empty in the entry env: the vendor form
#                         is only ever allowed on the shipped route.
#   bench1b <S|P>         one untraced 1B process  (Item 5 / the h1324
#   bench27b <S|P>        one untraced 27B process  interleave anchor)
#                         Run four invocations per arm, interleaved across
#                         invocations (one process per container), to
#                         reproduce h1324's "four processes per arm, one
#                         interleave".
#
# Routes. SHIPPED = none of the four scal knobs. PASSON = GGML_GAUDI_SCAL_OPERANDS=1
# GGML_GAUDI_SCAL_PASS=1 GGML_GAUDI_SCAL_COPY=1 GGML_GAUDI_SCAL_PASS_ROUTE=vendor.
# The list cache is ON by default under the pass since h1324 (32 MiB) and this
# driver does not set it, except L0_* (0 = off). GGML_GAUDI_TPC_LAUNCH_FORM is
# NEVER set except SV_27; "default" is refused on every arm (it reset the card
# twice). GGML_GAUDI_TPC_CMD* is never read or forwarded.
#
# Bench arguments. Profile arms:
#   ./llama-bench -m <model> -p 0 -n 32 -r 1 -ngl 99 -lm dio -v
#     (-v: the launch-form and cache engagement lines are INFO; llama-bench
#      silences INFO without it. -p 0 -r 1 carries the cold start.)
# Bench arms (the h1322E/h1324 interleave arguments, no instrument, no -v):
#   ./llama-bench -m <model> -p 512 -n 64 -r 3 -ngl 99 -lm dio
#
# Set A is the product path: the compose file resolves GGML_GAUDI_PASS_CACHE to
# "1" when the host leaves it unset, and the source default (env absent) is
# OFF, so this driver unsets every inherited GGML_GAUDI_* EXCEPT PASS_CACHE. B
# arms and C0_* override it to 0 explicitly.
#
# Gates (any failure STOPs the invocation at once: exit 3 and a STOPPED line;
# no retry, no next arm):
#   every arm      rc=0; a card attestation; no MOCK launcher; no hard-fault
#                  string; no "submit refused"; no "mailbox host wait missed";
#                  a non-empty log.
#   profile arms   a non-empty CSV with op, pass, graph and sync rows (27B also
#                  a token row; 1B graph>=2 and gap>=1); the chunks: line; the
#                  tg32 bench row.
#   P arms         the `launch form vendor_init (scal pass default` line AND the
#                  `[gaudi-scal-cache] scal list cache: on, budget` line.
#   S arms         neither line.
#   L0_*           the launch-form line, but NO cache line (cache off).
#   SV_27          the explicit `launch form vendor ... (GGML_GAUDI_TPC_LAUNCH_FORM)`
#                  line; no cache line.
#   timing arms    the `[scal-pass-timing] passes=...` line with passes>0.
#   bench arms     the tg64 and pp512 rows; P also the launch-form line and the
#                  unconditional `[gaudi-scal-cache] scal list cache FINAL:` line.
#   The per-pass `[gaudi-scal-pass] pass=` line is trace-gated OFF since h1322
#   lever A and this driver keeps SCAL_PASS_TRACE off, so it must be ABSENT on
#   every arm (h1321 required it on P arms; that gate is obsolete on this tree).
#
# Every run writes under $RUN_LOG_PATH/gaudi/h1325/ (default
# /mnt/run_logs/gaudi/h1325/) and prints the arm, build_rev, binary md5s and
# the decisive env values, so an arm is recoverable from its own log.
#
# Test seam: H1325_TREE, H1325_M1, H1325_M27, H1325_OUT.
set -u

PFX=h1325
TREE="${H1325_TREE:-/mnt/build_gaudi}"
M1="${H1325_M1:-$TREE/models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf}"
M27="${H1325_M27:-$TREE/models/Qwen3.8-27B-q4.gguf}"
PROFILE_ARGS='-p 0 -n 32 -r 1 -ngl 99 -lm dio -v'
BENCH_ARGS='-p 512 -n 64 -r 3 -ngl 99 -lm dio'
HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no usable device|device reset|exceeds LUT cache|repack: reading the weight back failed|upload failed|submit_at: ioctl failed|staging_upload submit rejected|Device or resource busy|hlthunk_device_memory_alloc failed|needs a TPC LUT payload|Segmentation fault|Aborted \(core'
PROFILE_ARMS='A_S27 A_P27 B_S27 B_P27 A_S1 A_P1 B_S1 B_P1 A_P27r A_P1r'
TIMING_ARMS='T_P27 T_P1'
PRICE_ARMS='L0_P27 L0_P1 C0_P27 C0_P1 SP0_P1 SV_27'

TREE_ABS=''
OUT=''
REV=''
NARMS=0
R_KIND=''
R_MODEL=''
R_ROUTE=''
R_SET='-'
R_IS1=0
R_EXTRA=()

usage() {
    sed -n '2,/^set -u/p' "$0" | sed -n 's/^# \{0,1\}//p'
    echo
    echo "profile arms: $PROFILE_ARMS"
    echo "timing arms:  $TIMING_ARMS"
    echo "price arms:   $PRICE_ARMS"
    echo "bench:        bench1b|bench27b <S|P>;  device (no arm)"
    echo "usage: $0 <device|profile|timing|price|bench1b|bench27b> [arm]   (ONE arm per invocation)"
}

die() { echo "$PFX: $*" >&2; exit 1; }
md5of() { md5sum "$1" 2>/dev/null | awk '{print $1}'; }
last_line() { grep -a -F -- "$2" "$1" 2>/dev/null | tail -1; }
say() { echo "$@"; }
# fixed-string / regex counts that are 0 on a missing file (never empty)
count_of() { local n; n=$(grep -a -F -c -- "$2" "$1" 2>/dev/null); echo "${n:-0}"; }
countE_of() { local n; n=$(grep -a -E -c -- "$2" "$1" 2>/dev/null); echo "${n:-0}"; }

# A non-empty scal route knob is an attempt to route through the pass. The
# compose file forwards these as EMPTY strings when the host leaves them unset,
# so presence alone is not "set" -- only a non-empty value is.
scal_knob_nonempty() {
    local k v
    for k in GGML_GAUDI_SCAL_OPERANDS GGML_GAUDI_SCAL_PASS GGML_GAUDI_SCAL_COPY GGML_GAUDI_SCAL_PASS_ROUTE; do
        v="${!k:-}"
        if [ -n "$v" ]; then echo "$k=$v"; return 0; fi
    done
    return 1
}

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
    if [ -n "${H1325_OUT:-}" ]; then
        OUT="$H1325_OUT"
    elif [ -n "${RUN_LOG_PATH:-}" ]; then
        OUT="$RUN_LOG_PATH/gaudi/h1325"
    else
        OUT="/mnt/run_logs/gaudi/h1325"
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

# <cmd>:<arm> -> R_KIND R_MODEL R_ROUTE R_SET R_IS1 R_EXTRA
build_recipe() {
    R_EXTRA=()
    R_SET='-'
    case "$CMD:$ARM" in
        device:device)      R_KIND=profile; R_MODEL="$M1";  R_ROUTE=PASSON;  R_IS1=1; R_SET=A ;;
        profile:A_S27)      R_KIND=profile; R_MODEL="$M27"; R_ROUTE=SHIPPED; R_IS1=0; R_SET=A ;;
        profile:A_P27)      R_KIND=profile; R_MODEL="$M27"; R_ROUTE=PASSON;  R_IS1=0; R_SET=A ;;
        profile:B_S27)      R_KIND=profile; R_MODEL="$M27"; R_ROUTE=SHIPPED; R_IS1=0; R_SET=B ;;
        profile:B_P27)      R_KIND=profile; R_MODEL="$M27"; R_ROUTE=PASSON;  R_IS1=0; R_SET=B ;;
        profile:A_S1)       R_KIND=profile; R_MODEL="$M1";  R_ROUTE=SHIPPED; R_IS1=1; R_SET=A ;;
        profile:A_P1)       R_KIND=profile; R_MODEL="$M1";  R_ROUTE=PASSON;  R_IS1=1; R_SET=A ;;
        profile:B_S1)       R_KIND=profile; R_MODEL="$M1";  R_ROUTE=SHIPPED; R_IS1=1; R_SET=B ;;
        profile:B_P1)       R_KIND=profile; R_MODEL="$M1";  R_ROUTE=PASSON;  R_IS1=1; R_SET=B ;;
        profile:A_P27r)     R_KIND=profile; R_MODEL="$M27"; R_ROUTE=PASSON;  R_IS1=0; R_SET=A ;;
        profile:A_P1r)      R_KIND=profile; R_MODEL="$M1";  R_ROUTE=PASSON;  R_IS1=1; R_SET=A ;;
        timing:T_P27)       R_KIND=profile; R_MODEL="$M27"; R_ROUTE=PASSON;  R_IS1=0; R_SET=A; R_EXTRA=(GGML_GAUDI_SCAL_PASS_TIMING=1) ;;
        timing:T_P1)        R_KIND=profile; R_MODEL="$M1";  R_ROUTE=PASSON;  R_IS1=1; R_SET=A; R_EXTRA=(GGML_GAUDI_SCAL_PASS_TIMING=1) ;;
        price:L0_P27)       R_KIND=profile; R_MODEL="$M27"; R_ROUTE=PASSON;  R_IS1=0; R_SET=A; R_EXTRA=(GGML_GAUDI_SCAL_PASS_LIST_CACHE=0) ;;
        price:L0_P1)        R_KIND=profile; R_MODEL="$M1";  R_ROUTE=PASSON;  R_IS1=1; R_SET=A; R_EXTRA=(GGML_GAUDI_SCAL_PASS_LIST_CACHE=0) ;;
        price:C0_P27)       R_KIND=profile; R_MODEL="$M27"; R_ROUTE=PASSON;  R_IS1=0; R_SET=A; R_EXTRA=(GGML_GAUDI_PASS_CACHE=0) ;;
        price:C0_P1)        R_KIND=profile; R_MODEL="$M1";  R_ROUTE=PASSON;  R_IS1=1; R_SET=A; R_EXTRA=(GGML_GAUDI_PASS_CACHE=0) ;;
        price:SP0_P1)       R_KIND=profile; R_MODEL="$M1";  R_ROUTE=PASSON;  R_IS1=1; R_SET=A; R_EXTRA=(GGML_GAUDI_SCAL_PASS_SPLIT=0) ;;
        price:SV_27)        R_KIND=profile; R_MODEL="$M27"; R_ROUTE=SHIPPED; R_IS1=0; R_SET=A; R_EXTRA=(GGML_GAUDI_TPC_LAUNCH_FORM=vendor) ;;
        bench1b:S)          R_KIND=bench;   R_MODEL="$M1";  R_ROUTE=SHIPPED; R_IS1=1 ;;
        bench1b:P)          R_KIND=bench;   R_MODEL="$M1";  R_ROUTE=PASSON;  R_IS1=1 ;;
        bench27b:S)         R_KIND=bench;   R_MODEL="$M27"; R_ROUTE=SHIPPED; R_IS1=0 ;;
        bench27b:P)         R_KIND=bench;   R_MODEL="$M27"; R_ROUTE=PASSON;  R_IS1=0 ;;
        *) return 1 ;;
    esac
    return 0
}

run_arm() {
    build_recipe || die "unknown arm '$ARM' for '$CMD'"
    local a=$ARM
    local log="$OUT/${a}.log"
    local csv="$OUT/${a}_prof.csv"
    local lpre="$OUT/${a}_lpre.csv"
    local args
    if [ "$R_KIND" = bench ]; then args="$BENCH_ARGS"; else args="$PROFILE_ARGS"; fi
    NARMS=$((NARMS + 1))
    rm -f "$log" "$csv" "$lpre"
    [ -f "$R_MODEL" ] || die "model missing: $R_MODEL"

    # The route is chosen by the arm, not the harness: report anything dropped.
    if [ "$R_ROUTE" = SHIPPED ]; then
        local hit
        if hit=$(scal_knob_nonempty); then
            say "  NOTE inherited scal route knob dropped (this arm is SHIPPED): $hit"
        fi
    fi
    if [ "$CMD:$ARM" != price:SV_27 ] && [ -n "${GGML_GAUDI_TPC_LAUNCH_FORM:-}" ]; then
        say "  NOTE inherited GGML_GAUDI_TPC_LAUNCH_FORM=${GGML_GAUDI_TPC_LAUNCH_FORM} dropped (only SV_27 sets it)"
    fi

    local -a EXTRA=()
    if [ "$R_KIND" = profile ]; then
        EXTRA+=(GGML_GAUDI_PROFILE="$csv" GGML_GAUDI_LAUNCH_TIMING=1)
    fi
    if [ "$R_SET" = B ]; then
        EXTRA+=(GGML_GAUDI_PASS_CACHE=0 GGML_GAUDI_PERF_LOGGER=1
                GGML_GAUDI_PERF_LOGGER_FREQUENCY=1 GGML_GAUDI_LPRE_SPLIT="$lpre"
                GGML_GAUDI_OP_TRACE=1)
    fi
    if [ "$R_ROUTE" = PASSON ]; then
        EXTRA+=(GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_PASS=1
                GGML_GAUDI_SCAL_COPY=1 GGML_GAUDI_SCAL_PASS_ROUTE=vendor)
    fi
    if [ "${#R_EXTRA[@]}" -gt 0 ]; then EXTRA+=("${R_EXTRA[@]}"); fi
    merge_env ${EXTRA[@]+"${EXTRA[@]}"}

    say ""
    say "== arm $a ($NARMS): model=$(basename "$R_MODEL") route=$R_ROUTE set=$R_SET kind=$R_KIND =="
    say "  ARGS: $args"
    say "  ENV: ${RUN_ENV[*]}"
    env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
        ./llama-bench -m "$R_MODEL" $args > "$log" 2>&1
    local rc=$?
    [ -f "$log" ] || : > "$log"

    local att mock fault eng_def eng_exp cache_on cache_final pl ref mis bench_build
    att=ok;  grep -aq 'hlthunk launcher: card' "$log" || att=NO_ATTEST
    mock=$(count_of "$log" 'MOCK launcher')
    fault=$(countE_of "$log" "$HARD_RE")
    eng_def=$(count_of "$log" 'launch form vendor_init (scal pass default')
    eng_exp=$(count_of "$log" '(GGML_GAUDI_TPC_LAUNCH_FORM)')
    cache_on=$(count_of "$log" '[gaudi-scal-cache] scal list cache: on')
    cache_final=$(count_of "$log" '[gaudi-scal-cache] scal list cache FINAL')
    pl=$(count_of "$log" '[gaudi-scal-pass] pass=')
    ref=$(count_of "$log" 'submit refused')
    mis=$(count_of "$log" 'mailbox host wait missed')
    bench_build="$(grep -a -m1 -E '(^| )build: ' "$log" 2>/dev/null | sed 's/.*build: //')"

    say "  RUN rc=$rc log=$(basename "$log")"
    say "  BUILD ${bench_build:-NONE}"
    say "  ATTEST $(last_line "$log" 'hlthunk launcher: card')"
    say "  PASS_CACHE_ENV ${GGML_GAUDI_PASS_CACHE:-<unset>}"
    say "  SCAN mock=$mock fault=$fault eng_default=$eng_def eng_explicit=$eng_exp cache_on=$cache_on cache_final=$cache_final passlines=$pl refused=$ref missed=$mis"

    local have_op=0 have_stage=0 have_pass=0 have_graph=0 have_gap=0 have_sync=0 have_token=0
    local kindlist=''
    if [ "$R_KIND" = profile ] && [ -f "$csv" ]; then
        local k c
        for k in op stage pass graph gap sync copy api token; do
            c=$(grep -a -c "^$k," "$csv" 2>/dev/null); c=${c:-0}
            kindlist="$kindlist $k=$c"
            case "$k" in
                op) have_op=$c ;; stage) have_stage=$c ;; pass) have_pass=$c ;;
                graph) have_graph=$c ;; gap) have_gap=$c ;; sync) have_sync=$c ;;
                token) have_token=$c ;;
            esac
        done
    fi
    say "  CSV${kindlist} file=$(basename "$csv")"
    if [ "$R_KIND" = profile ]; then
        say "  CHUNKS $(last_line "$log" '--- chunks:' | sed 's/.*--- chunks: //; s/ ---$//')"
        say "  TG32 $(grep -a ' tg32 ' "$log" 2>/dev/null | tail -1)"
    else
        say "  TG64 $(grep -a ' tg64 ' "$log" 2>/dev/null | tail -1)"
        say "  PP512 $(grep -a ' pp512 ' "$log" 2>/dev/null | tail -1)"
    fi

    local tline='' t_passes='' t_stage=''
    if [ "$CMD" = timing ]; then
        tline=$(grep -a -m1 -F '[scal-pass-timing] passes=' "$log" 2>/dev/null || true)
        t_passes=$(printf '%s' "$tline" | sed -n 's/.*passes=\([0-9][0-9]*\).*/\1/p')
        t_stage=$(printf '%s' "$tline" | sed -n 's/.*stage_us=\([0-9][0-9]*\).*/\1/p')
        say "  TIMING $tline"
        if [ -n "$t_passes" ] && [ "$t_passes" -gt 0 ] && [ -n "$t_stage" ]; then
            say "  TIMING_PER_PASS stage_us/passes=$(awk "BEGIN{printf \"%.3f\", $t_stage/$t_passes}")"
        fi
    fi

    local bad=0
    [ "$rc" -eq 0 ] || { say "  !! rc=$rc"; bad=1; }
    [ "$att" = ok ] || { say "  !! attestation=$att"; bad=1; }
    [ "$mock" -eq 0 ] || { say "  !! MOCK launcher lines=$mock"; bad=1; }
    [ "$fault" -eq 0 ] || { say "  !! hard-fault strings=$fault"; bad=1; }
    [ "$ref" -eq 0 ] || { say "  !! submit refused=$ref"; bad=1; }
    [ "$mis" -eq 0 ] || { say "  !! mailbox host wait missed=$mis"; bad=1; }
    [ -s "$log" ] || { say "  !! log empty"; bad=1; }
    # The per-pass line is trace-gated OFF (h1322 lever A); TRACE is unset here.
    [ "$pl" -eq 0 ] || { say "  !! per-pass [gaudi-scal-pass] pass= line present ($pl); SCAL_PASS_TRACE must stay off"; bad=1; }

    # Engagement expectations, per arm.
    local req_def=0 req_exp=0 req_cache=0 req_nocache=0 req_final=0 req_timing=0
    if [ "$R_KIND" = bench ]; then
        if [ "$R_ROUTE" = PASSON ]; then req_def=1; req_final=1; else req_nocache=1; fi
    else
        case "$CMD:$ARM" in
            price:L0_*)             req_def=1; req_nocache=1 ;;
            price:SV_27)            req_exp=1; req_nocache=1 ;;
            price:C0_*|price:SP0_*) req_def=1; req_cache=1 ;;
            *)
                if [ "$R_ROUTE" = PASSON ]; then req_def=1; req_cache=1; else req_nocache=1; fi
                ;;
        esac
        [ "$CMD" = timing ] && req_timing=1
    fi

    if [ "$req_def" -eq 1 ]; then
        [ "$eng_def" -ge 1 ] || { say "  !! missing 'launch form vendor_init (scal pass default' line"; bad=1; }
    else
        [ "$eng_def" -eq 0 ] || { say "  !! S/L0/SV arm carries the scal-pass-default launch-form line ($eng_def)"; bad=1; }
    fi
    if [ "$req_exp" -eq 1 ]; then
        [ "$eng_exp" -ge 1 ] || { say "  !! SV_27 missing the explicit (GGML_GAUDI_TPC_LAUNCH_FORM) line"; bad=1; }
    else
        [ "$eng_exp" -eq 0 ] || { say "  !! unexpected explicit launch-form line ($eng_exp)"; bad=1; }
    fi
    if [ "$req_cache" -eq 1 ]; then
        [ "$cache_on" -ge 1 ] || { say "  !! missing '[gaudi-scal-cache] scal list cache: on' line"; bad=1; }
    fi
    if [ "$req_nocache" -eq 1 ]; then
        [ "$cache_on" -eq 0 ] || { say "  !! cache engagement line on a cache-off arm ($cache_on)"; bad=1; }
        [ "$cache_final" -eq 0 ] || { say "  !! cache FINAL census on a cache-off arm ($cache_final)"; bad=1; }
    fi
    if [ "$req_final" -eq 1 ]; then
        [ "$cache_final" -ge 1 ] || { say "  !! P bench arm missing '[gaudi-scal-cache] scal list cache FINAL:' census"; bad=1; }
    fi
    if [ "$req_timing" -eq 1 ]; then
        [ -n "$tline" ] || { say "  !! no '[scal-pass-timing] passes=' line"; bad=1; }
        if [ -n "$t_passes" ] && [ "$t_passes" -gt 0 ]; then :; else say "  !! timing line has passes=${t_passes:-<none>}"; bad=1; fi
    fi

    if [ "$R_KIND" = profile ]; then
        [ -s "$csv" ] || { say "  !! CSV empty/missing"; bad=1; }
        { [ "$have_op" -ge 1 ] && [ "$have_pass" -ge 1 ] && [ "$have_graph" -ge 1 ] \
            && [ "$have_sync" -ge 1 ]; } || \
            { say "  !! CSV missing op/pass/graph/sync rows (op=$have_op pass=$have_pass graph=$have_graph sync=$have_sync)"; bad=1; }
        # token boundary: the 27B splits a token into many Gaudi graphs and emits
        # `token` rows; the 1B decodes one Gaudi graph per token, so its `graph`
        # rows ARE the boundaries and it emits no `token` row (h1321).
        if [ "$R_IS1" -eq 1 ]; then
            { [ "$have_graph" -ge 2 ] && [ "$have_gap" -ge 1 ]; } || \
                { say "  !! 1B CSV missing token-boundary rows (graph=$have_graph gap=$have_gap; want graph>=2, gap>=1)"; bad=1; }
        else
            [ "$have_token" -ge 1 ] || { say "  !! CSV missing token rows (token=$have_token)"; bad=1; }
        fi
        grep -aq -- '--- chunks:' "$log" || { say "  !! no chunks: line"; bad=1; }
        grep -aq ' tg32 ' "$log" || { say "  !! no tg32 bench row"; bad=1; }
    else
        grep -aq ' tg64 ' "$log" || { say "  !! no tg64 bench row"; bad=1; }
        grep -aq ' pp512 ' "$log" || { say "  !! no pp512 bench row"; bad=1; }
    fi

    if [ "$bad" -ne 0 ]; then
        say "ARM $a rev=$REV rc=$rc att=$att fault=$fault RESULT=fault"
        say "[$PFX $CMD $a] STOPPED"
        return 1
    fi
    say "ARM $a rev=$REV rc=$rc att=ok fault=0 RESULT=ok"
    return 0
}

# ---------------------------------------------------------------------------
CMD="${1:-}"
ARM="${2:-}"
case "$CMD" in
    device|profile|timing|price|bench1b|bench27b) ;;
    ''|help|-h|--help) usage; exit 2 ;;
    *) echo "$PFX: unknown subcommand '$CMD'" >&2; usage; exit 2 ;;
esac

case "$CMD" in
    device)
        [ -z "$ARM" ] || die "device takes no arm"
        ARM=device
        ;;
    profile)
        [ -n "$ARM" ] || { echo "$PFX: need an arm" >&2; usage; exit 2; }
        case " $PROFILE_ARMS " in *" $ARM "*) ;; *) die "profile: '$ARM' is not an arm" ;; esac
        ;;
    timing)
        [ -n "$ARM" ] || { echo "$PFX: need an arm" >&2; usage; exit 2; }
        case " $TIMING_ARMS " in *" $ARM "*) ;; *) die "timing: '$ARM' is not an arm" ;; esac
        ;;
    price)
        [ -n "$ARM" ] || { echo "$PFX: need an arm" >&2; usage; exit 2; }
        case " $PRICE_ARMS " in *" $ARM "*) ;; *) die "price: '$ARM' is not an arm" ;; esac
        ;;
    bench1b|bench27b)
        [ -n "$ARM" ] || { echo "$PFX: need S or P" >&2; usage; exit 2; }
        case "$ARM" in S|P) ;; *) die "$CMD: arm must be S or P (got '$ARM')" ;; esac
        ;;
esac

# The set-A arms are "the product path" only if the pass cache is ON: the
# compose file resolves GGML_GAUDI_PASS_CACHE to "1" when the host leaves it
# unset, and set B overrides it to 0 itself. Any other entry value (a stray
# --env, a changed service) would silently turn every A arm into the B path
# with all gates green -- refuse it.
case "${GGML_GAUDI_PASS_CACHE:-}" in
    ''|1) ;;
    *) die "GGML_GAUDI_PASS_CACHE='${GGML_GAUDI_PASS_CACHE}' at entry (want unset or 1; the B arms set 0 themselves)" ;;
esac

# Never a launch form "default" (it reset the card twice).
[ "${GGML_GAUDI_TPC_LAUNCH_FORM:-}" = default ] && \
    die "GGML_GAUDI_TPC_LAUNCH_FORM=default is never allowed (it reset the card twice)"

# SV_27: the vendor launch form is only ever allowed on the shipped route.
if [ "$CMD:$ARM" = price:SV_27 ]; then
    if hit=$(scal_knob_nonempty); then
        die "SV_27 refused: a scal route knob is non-empty ($hit); the vendor launch form is only allowed on the shipped route"
    fi
fi

init_tree
lut_gate "$TREE_ABS" || { say "!! LUT gate failed -- no model load"; exit 1; }

say "== $PFX $CMD $ARM $(date -u +%Y-%m-%dT%H:%M:%SZ) tree=$TREE_ABS rev=$REV container=$(hostname) =="
say "  build_rev.txt=$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
say "  binaries: llama-bench=$(md5of ./llama-bench) libggml-gaudi.so=$(md5of ./libggml-gaudi.so) llama-cli=$(md5of ./llama-cli) test-backend-ops=$(md5of ./test-backend-ops)"
say "  env at entry: $(env | grep -E '^(GGML_GAUDI_|GAUDI_)' | sort | tr '\n' ' ' | cut -c1-900)"
say "  PASS_CACHE at entry: ${GGML_GAUDI_PASS_CACHE:-<unset>}"

run_arm || exit 3
say "[$PFX $CMD $ARM] DONE"
exit 0
