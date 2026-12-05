#!/bin/bash
# h1290 -- does a 128-lane x2 step (v_f32_mul_x2_b) in the ggml_mul_f32 body
# change the 27B decode per-launch time, and is the output identical?  Also
# two tail-hoisted variants (64-lane `tail`, 128-lane `x2t`) that move the
# leftover-element handler out of the loop.  ZERO build, ZERO sync.
# AUTHORING: this file builds nothing and runs nothing on its own; it is copied
# to the card under ~/gaudi-device/run_logs/gaudi/h1290/ and run INSIDE the
# device container (the profiling tree is mounted read-only at
# /mnt/build_gaudi_prof; the 27B model stays in the MME lane's tree, mounted
# read-only at /mnt/build_gaudi).  It writes only under $RUN_LOG_PATH/gaudi and
# /tmp.  The staged kernel objects are read from $H1290_STAGE/<variant>/.
#
#   bench <arm>[,<arm>...]   <= 2 arms per container invocation (<= 2 x 27B
#                            loads), one process per arm, never two at once.
#
# Bench arms (llama-bench -m $M27 -p 0 -n 64 -r 1 -ngl 99 -lm dio):
#   MX_tree  the profiling tree's own kernels/            (control)
#   MX_base  mirror + out-of-tree base object             (control)
#   MX_x2    mirror + the 128-lane v_f32_mul_x2_b object
#   MX_tail  mirror + the 64-lane tail-hoisted object
#   MX_x2t   mirror + the 128-lane x2 tail-hoisted object
# Text arms (llama-cli -m $M27 -c 512 -p 'The capital of France is'
#            -n 16 --ignore-eos -ngl 99 --temp 0 -st -v):
#   MXT_base MXT_x2 MXT_tail MXT_x2t  (same kernel of the same name)
#
# A mirror is /tmp/h1290_kernels_<variant>: a copy of $TREE/kernels with
# mul_f32_gaudi2.o replaced by $H1290_STAGE/<variant>/mul_f32_gaudi2.o; every
# other file (including tpc_func_lut.bin / tpc_func_lut32.bin) is kept.
#
# Bench arms carry GGML_GAUDI_BATCH=0 GGML_GAUDI_PASS_CACHE=0
# GGML_GAUDI_OP_TRACE=1 GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_PERF_LOGGER=1
# GGML_GAUDI_PERF_LOGGER_FREQUENCY=1 GGML_GAUDI_PROFILE=<csv>
# GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_LPRE_SPLIT=<csv>.  Text arms carry only
# BATCH=0 PASS_CACHE=0 (no traces).
#
# A hard-fault string, a MOCK line, a missing card attestation, a non-zero rc,
# a missing Gaudi Timings table, a CSV without op/pass/graph rows, a missing
# tg64 bench row or a bench log without the 80-per-token `ggml_mul_f32 built`
# launch-trace lines STOPS the invocation at the first occurrence -- no retry,
# no next arm.
#
# Test seam: H1290_TREE, H1290_MODEL, H1290_OUT, H1290_STAGE, H1290_MIRROR,
# H1290_NOLUT.
#
# What each variant changes in the per-row loop of mul_f32_gaudi2.c (the file is
# otherwise byte-identical to the tree's; `base` IS the tree's source).  The
# outer `for (int row = start[0]; row < end[0]; ++row)` is unchanged.
#
#   x2 (128-lane step, leftover handler still inside the loop):
#       for (int k = 0; k < K; k += 128) {
#           const int5 pa = {k, row, 0, 0, 0};
#           const int5 pb = {k, bc1 <= 1 ? 0 : row, 0, 0, 0};
#           const int left = K - k;
#           if (left >= 128) {
#               const int5 pa1 = {k + 64, row, 0, 0, 0};
#               const int5 pb1 = {k + 64, bc1 <= 1 ? 0 : row, 0, 0, 0};
#               float128 a01;
#               a01.v1 = v_f32_ld_tnsr_b(pa, a);
#               a01.v2 = v_f32_ld_tnsr_b(pa1, a);
#               const float128 y = v_f32_mul_x2_b(a01, v_f32_ld_tnsr_b(pb, b), v_f32_ld_tnsr_b(pb1, b));
#               v_f32_st_tnsr(pa, out, y.v1);
#               v_f32_st_tnsr(pa1, out, y.v2);
#           } else {
#               const float64 y = v_f32_mul_b(v_f32_ld_tnsr_b(pa, a), v_f32_ld_tnsr_b(pb, b));
#               if (left >= 64) { v_f32_st_tnsr(pa, out, y); }
#               else { v_f32_st_tnsr_partial(pa, out, y, left - 1, 0); }
#           }
#       }
#
#   tail (64-lane step, leftover handler hoisted out of the loop):
#       const int K64 = K & ~63;
#       for (int k = 0; k < K64; k += 64) {
#           const int5 pa = {k, row, 0, 0, 0};
#           const int5 pb = {k, bc1 <= 1 ? 0 : row, 0, 0, 0};
#           v_f32_st_tnsr(pa, out, v_f32_mul_b(v_f32_ld_tnsr_b(pa, a), v_f32_ld_tnsr_b(pb, b)));
#       }
#       if (K64 < K) {
#           const int5 pa = {K64, row, 0, 0, 0};
#           const int5 pb = {K64, bc1 <= 1 ? 0 : row, 0, 0, 0};
#           const float64 y = v_f32_mul_b(v_f32_ld_tnsr_b(pa, a), v_f32_ld_tnsr_b(pb, b));
#           v_f32_st_tnsr_partial(pa, out, y, K - K64 - 1, 0);
#       }
#
#   x2t (128-lane step, leftover handler hoisted out of the loop):
#       const int K128 = K & ~127;
#       for (int k = 0; k < K128; k += 128) {
#           const int5 pa = {k, row, 0, 0, 0};
#           const int5 pb = {k, bc1 <= 1 ? 0 : row, 0, 0, 0};
#           float128 a01;
#           a01.v1 = v_f32_ld_tnsr_b(pa, a);
#           a01.v2 = v_f32_ld_tnsr_b((int5) {k + 64, row, 0, 0, 0}, a);
#           const float128 y = v_f32_mul_x2_b(a01, v_f32_ld_tnsr_b(pb, b),
#               v_f32_ld_tnsr_b((int5) {k + 64, bc1 <= 1 ? 0 : row, 0, 0, 0}, b));
#           v_f32_st_tnsr(pa, out, y.v1);
#           v_f32_st_tnsr((int5) {k + 64, row, 0, 0, 0}, out, y.v2);
#       }
#       if (K128 < K) {
#           const int5 pa = {K128, row, 0, 0, 0};
#           const int5 pb = {K128, bc1 <= 1 ? 0 : row, 0, 0, 0};
#           const float64 y = v_f32_mul_b(v_f32_ld_tnsr_b(pa, a), v_f32_ld_tnsr_b(pb, b));
#           if (K - K128 >= 64) { v_f32_st_tnsr(pa, out, y); }
#           else { v_f32_st_tnsr_partial(pa, out, y, K - K128 - 1, 0); }
#       }
#
# Compile (out of tree, the tree's own command line, image
# chraac/llama-cpp-gaudi-builder:1.24.2-481), with sync_gaudi2.h beside the .c:
#   tpc-clang -mllvm -spill-count -Wall -march=gaudi2 -O2 -c ./mul_f32_gaudi2.c
#   tpc-llvm-objdump --triple tpc -d -j .text --no-show-raw-insn \
#       --no-leading-addr --mcpu=gaudi2 ./mul_f32_gaudi2.o
# Object md5s of the 2026-12-05 campaign (tree e5f9c6851e): tree
# e3f274ebafaa0515c162d8c675a16e62, base 3fbbc079ad5ddb4cd767afa86c1e9547,
# x2 bd40cb7e130766daa18ecd40c71ec3a5, tail e927fc91d6cbb5f4764bbaf675860cde,
# x2t 95c35069d69097a612ed03d6fd72919e.
set -u

PFX=h1290
TREE="${H1290_TREE:-/mnt/build_gaudi_prof}"
M27="${H1290_MODEL:-/mnt/build_gaudi/models/Qwen3.8-27B-q4.gguf}"
STAGE="${H1290_STAGE:-/mnt/run_logs/gaudi/h1290}"
MIRROR_ROOT="${H1290_MIRROR:-/tmp}"
BENCH_ARGS='-p 0 -n 64 -r 1 -ngl 99 -lm dio'
CLI_PROMPT='The capital of France is'
HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|no usable device|device reset|repack: reading the weight back failed|upload failed|submit_at: ioctl failed|staging_upload submit rejected|Device or resource busy|hlthunk_device_memory_alloc failed|needs a TPC LUT payload|std::bad_alloc|Segmentation fault|Aborted \(core'
ALL_ARMS='MX_tree MX_base MX_x2 MX_tail MX_x2t MXT_base MXT_x2 MXT_tail MXT_x2t'

TREE_ABS=''
OUT=''
REV=''
SUMLOG=''
MIRROR=''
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

# arm -> kernel variant (tree = the tree's own kernels/, no mirror)
arm_variant() {
    case "$1" in
        MX_tree) echo tree ;;
        MX_base|MXT_base) echo base ;;
        MX_x2|MXT_x2) echo x2 ;;
        MX_tail|MXT_tail) echo tail ;;
        MX_x2t|MXT_x2t) echo x2t ;;
        *) return 1 ;;
    esac
}
is_text_arm() { case "$1" in MXT_*) return 0 ;; *) return 1 ;; esac; }

# the exact knob diff for an arm (carrier + cache); traces are bench-only
arm_knob() {
    case "$1" in
        MX_tree|MX_base|MX_x2|MX_tail|MX_x2t|MXT_base|MXT_x2|MXT_tail|MXT_x2t)
            printf '%s\n' 'GGML_GAUDI_BATCH=0 GGML_GAUDI_PASS_CACHE=0' ;;
        *) return 1 ;;
    esac
}
arm_trace() {   # bench arms only
    if is_text_arm "$1"; then printf '%s\n' ''; return 0; fi
    printf '%s\n' 'GGML_GAUDI_OP_TRACE=1 GGML_GAUDI_Q8_TRACE=1'
}

lut_gate() {   # <kernels dir>
    [ "${H1290_NOLUT:-0}" = 1 ] && return 0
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
    [ -x ./llama-cli ]   || die "$TREE_ABS/llama-cli missing or not executable"
    REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
    [ -n "$REV" ] || REV=unknown
    OUT="${H1290_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi}"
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

prepare_mirror() {   # <variant> -> MIRROR
    local v=$1 m="$MIRROR_ROOT/h1290_kernels_$1" src="$STAGE/$1/mul_f32_gaudi2.o"
    MIRROR=''
    [ -s "$src" ] || { echo "  !! staged object missing: $src" >&2; return 1; }
    rm -rf "$m"; mkdir -p "$m" || return 1
    cp -a "$TREE_ABS/kernels/." "$m/" || { echo "  !! mirror copy failed: $m" >&2; return 1; }
    cp "$src" "$m/mul_f32_gaudi2.o" || { echo "  !! object install failed: $m" >&2; return 1; }
    [ "$(md5of "$m/mul_f32_gaudi2.o")" = "$(md5of "$src")" ] || { echo "  !! mirror object md5 mismatch" >&2; return 1; }
    lut_gate "$m" || return 1
    MIRROR="$m"
    return 0
}

run_arm() {
    local a=$1 log rc att mock fault lprerow csv lpre knobs variant kpath ksrc built
    local kind=bench; is_text_arm "$a" && kind=text
    variant="$(arm_variant "$a")" || return 2
    log="$OUT/${PFX}_${a}.$REV.log"
    csv="$OUT/${PFX}_prof_${a}.$REV.csv"
    lpre="$OUT/${PFX}_lpre_${a}.$REV.csv"
    N=$((N + 1))
    rm -f "$log" "$csv" "$lpre"
    local knob; knob="$(arm_knob "$a")" || return 2
    local trace; trace="$(arm_trace "$a")" || return 2

    local -a EXTRA=($knob $trace)
    if [ "$kind" = bench ]; then
        EXTRA+=(GGML_GAUDI_PERF_LOGGER=1 GGML_GAUDI_PERF_LOGGER_FREQUENCY=1
                GGML_GAUDI_PROFILE="$csv" GGML_GAUDI_LAUNCH_TIMING=1
                GGML_GAUDI_LPRE_SPLIT="$lpre")
    fi

    if [ "$variant" = tree ]; then
        kpath="$TREE_ABS/kernels"; ksrc="tree"
    else
        prepare_mirror "$variant" || { say "  !! mirror prep failed for $variant"; FAULTS=$((FAULTS + 1)); return 1; }
        kpath="$MIRROR"; ksrc="stage/$variant"
    fi
    EXTRA+=(GGML_GAUDI_KERNEL_PATH="$kpath")
    merge_env "${EXTRA[@]}"
    local objsrc
    if [ "$variant" = tree ]; then objsrc=same; else objsrc="$STAGE/$variant/mul_f32_gaudi2.o"; fi

    say ""
    say "== arm $a ($N): kind=$kind variant=$variant knob=[$knob] trace=[$trace] =="
    if [ "$kind" = bench ]; then
        say "  CMD: env -u(all GGML_GAUDI_*) ${RUN_ENV[*]} ./llama-bench -m $M27 $BENCH_ARGS"
        env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
            ./llama-bench -m "$M27" $BENCH_ARGS > "$log" 2>&1
        rc=$?
    else
        say "  CMD: env -u(all GGML_GAUDI_*) ${RUN_ENV[*]} ./llama-cli -m $M27 -c 512 -p '$CLI_PROMPT' -n 16 --ignore-eos -ngl 99 --temp 0 -st -v"
        env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
            ./llama-cli -m "$M27" -c 512 -p "$CLI_PROMPT" -n 16 --ignore-eos \
            -ngl 99 --temp 0 -st -v > "$log" 2>&1
        rc=$?
    fi

    att=ok;  grep -aq '\[gaudi-device\] hlthunk launcher: card' "$log" || att=NO_ATTEST
    mock=$(grep -a -c 'MOCK launcher' "$log")
    [ "$mock" -gt 0 ] && att=MOCK
    fault=$(grep -aEc "$HARD_RE" "$log")
    built=$(grep -a -c 'launch trace: ggml_mul_f32 built' "$log")
    local bench_build
    bench_build="$(grep -a -m1 -E '(^| )build: ' "$log" | sed 's/.*build: //')"

    say "  RUN rc=$rc log=$(basename "$log") bytes=$(stat -c %s "$log" 2>/dev/null || echo '?')"
    say "  BUILD ${bench_build:-NONE}"
    say "  ATTEST $(last_line "$log" 'hlthunk launcher: card')"
    say "  SCAN mock=$mock fault=$fault"
    say "  OBJ $kpath/mul_f32_gaudi2.o md5=$(md5of "$kpath/mul_f32_gaudi2.o") src=$ksrc staged=$( [ "$variant" = tree ] && echo none || md5of "$objsrc" )"
    say "  KNOBS $(last_line "$log" '[gaudi-knobs]' | cut -c1-1400)"

    local lprerow=
    if [ "$kind" = bench ]; then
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
        say "  MULBUILT $built  steps=$((built / 80))  (80 per token)"
        say "  BENCH_TG $(grep -a ' tg64 ' "$log" | tail -1)"
        say "  BENCH_PP $(grep -a ' pp[0-9]* ' "$log" | tail -1)"
    fi

    # --- gates (exactly the plan's list) --------------------------------------
    local bad=0
    [ "$rc" -eq 0 ] || { say "  !! rc=$rc"; bad=1; }
    [ "$att" = ok ] || { say "  !! attestation=$att"; bad=1; }
    [ "$fault" -eq 0 ] || { say "  !! fault strings=$fault"; bad=1; }
    if [ "$kind" = bench ]; then
        [ "$(grep -a -c 'Gaudi Timings:' "$log")" -ge 1 ] || { say "  !! no Gaudi Timings table"; bad=1; }
        [ -n "$lprerow" ] || { say "  !! no l_pre seg,ALL row"; bad=1; }
        grep -aq ' tg64 ' "$log" || { say "  !! no tg64 bench row"; bad=1; }
        [ "$built" -ge 80 ] || { say "  !! launch trace ggml_mul_f32 built lines=$built (< 80)"; bad=1; }
        local have_op have_pass have_graph
        have_op=$(grep -a -c '^op,' "$csv" 2>/dev/null || true)
        have_pass=$(grep -a -c '^pass,' "$csv" 2>/dev/null || true)
        have_graph=$(grep -a -c '^graph,' "$csv" 2>/dev/null || true)
        say "  CSV rows op=$have_op pass=$have_pass graph=$have_graph file=$(basename "$csv") bytes=$(stat -c %s "$csv" 2>/dev/null || echo '?')"
        { [ "$have_op" -ge 1 ] && [ "$have_pass" -ge 1 ] && [ "$have_graph" -ge 1 ]; } || { say "  !! CSV missing op/pass/graph rows"; bad=1; }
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
    bench) ;;
    ''|help|-h|--help) usage; exit 2 ;;
    *) echo "$PFX: unknown subcommand '$CMD'" >&2; usage; exit 2 ;;
esac
[ -n "$ARMS" ] || { echo "$PFX: need an arm list" >&2; usage; exit 2; }

NLOADS=0
for _a in ${ARMS//,/ }; do
    NLOADS=$((NLOADS + 1))
    arm_variant "$_a" >/dev/null || die "unknown arm '$_a'"
    case " $ALL_ARMS " in *" $_a "*) ;; *) die "bench: '$_a' is not an arm" ;; esac
done
[ "$NLOADS" -le 2 ] || die "$NLOADS arms in ONE container invocation (<= 2); split the list."

init_tree
[ -f "$M27" ] || die "$M27 missing (the 27B lives in the MME tree, mounted rx)"
lut_gate "$TREE_ABS/kernels" || { say "!! LUT gate failed -- no model load"; exit 1; }

say "== $PFX $CMD $(date -u +%Y-%m-%dT%H:%M:%SZ) tree=$TREE_ABS rev=$REV container=$(hostname) arms=$ARMS =="
say "  binaries: llama-bench=$(md5of ./llama-bench) libggml-gaudi.so=$(md5of ./libggml-gaudi.so) llama-cli=$(md5of ./llama-cli) test-backend-ops=$(md5of ./test-backend-ops)"
say "  model $M27 $(stat -c %s "$M27" 2>/dev/null || echo '?') B"
say "  build_rev.txt $(cat build_rev.txt 2>/dev/null | tr -d '\r\n')"
for _f in tpc_func_lut.bin tpc_func_lut32.bin; do
    say "  LUT $TREE_ABS/kernels/$_f $(stat -c %s "$TREE_ABS/kernels/$_f" 2>/dev/null || echo MISSING) B md5=$(md5of "$TREE_ABS/kernels/$_f")"
done
say "  tree mul_f32_gaudi2.o md5=$(md5of "$TREE_ABS/kernels/mul_f32_gaudi2.o")"
say "  stage dir $STAGE"
for _v in base x2 tail x2t; do
    say "  staged $_v/mul_f32_gaudi2.o $(stat -c %s "$STAGE/$_v/mul_f32_gaudi2.o" 2>/dev/null || echo MISSING) B md5=$(md5of "$STAGE/$_v/mul_f32_gaudi2.o")"
done
say "  env at entry: $(env | grep -E '^(GGML_GAUDI_|GAUDI_)' | sort | tr '\n' ' ' | cut -c1-900)"

for _a in ${ARMS//,/ }; do
    run_arm "$_a" || exit 3
done
say "[$PFX $CMD $ARMS] DONE arms=$N faults=$FAULTS"
exit 0
