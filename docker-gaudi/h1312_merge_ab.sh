#!/bin/bash
# h1312 Part D -- token A/B of GGML_GAUDI_BATCH_MERGE_WAIT on the Gaudi2 card.
#
# The knob folds each partition's wait launch into its op launch, so a decode
# pass submits one CB per partition instead of two.  Both arms run the SAME
# binary (build_gaudi_merge, attributed by md5).  H1312_MODE frames the arms:
#   knob (default):  OLD = knob absent,  NEW = GGML_GAUDI_BATCH_MERGE_WAIT=1
#   flip:            OLD = OFF (=0),     NEW = DEFAULT (knob unset)
# The arm labels stay OLD/NEW in file names so round-1/round-2 logs remain
# distinguishable; the summary states which label is OFF and which is DEFAULT.
# Product configuration (BOTH arms): every inherited GGML_GAUDI_* variable is
# unset inside the container, then
#   GGML_GAUDI_KERNEL_PATH=<tree>/kernels GGML_GAUDI_REQUIRE_LUTS=1
#   GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_PASS_CACHE=1
# The word wait and the 24-partition Q4 decode default are source defaults and
# are not set here.  GGML_GAUDI_BATCH_CHUNKS is never set in the A/B.
#
# AUTHORING: this file builds nothing and syncs nothing.  It runs on the card
# HOST (bash); one arm is ONE container invocation (docker compose run) and the
# log is written by the container (root) into run_logs/gaudi/device/ , which the
# driver (chraac) reads back.  The runner fetches the logs to the builder.
#
#   timing <27b|1b>   the token A/B, interleaved, one process per container:
#                       27b: OLD NEW OLD NEW NEW OLD NEW OLD   (4 per arm)
#                       1b : OLD NEW NEW OLD                   (2 per arm)
#   trace  <27b|1b>   one process per arm with GGML_GAUDI_BATCH_TRACE=1 and
#                     GGML_GAUDI_LAUNCH_TIMING=1 (the census/'chunks:' line is
#                     gated on LAUNCH_TIMING, gaudi-launch-hlthunk.cpp:795/806),
#                     -p 0 -n 64 -r 1 -v.
#   text              one 27B llama-cli process per arm (OLD, NEW).  Both arms
#                     run the merge tree's own llama-cli with the merge tree's
#                     libraries (build_gaudi_merge), so every arm is the same
#                     binary.  Engagement is proven by the [gaudi-knobs]
#                     merge-knob line and the card attestation.
#   anchor            one OLD process on build_gaudi_new (rev 07e4aafc28), same
#                     product configuration and bench line (not a gate).
#   summary           raw rows, per-arm means, deltas, census, traced stats and
#                     the text verdict from the logs on the card.
#   all               timing 27b; timing 1b; trace 27b; trace 1b; text; anchor;
#                     summary.
#
# GATES per process (first failure stops): container rc 0; >=1 card attestation
# line; 0 `MOCK launcher`; 0 hard-fault strings (h1291 regex); 0 `mailbox host
# wait missed`; the [gaudi-knobs] line present and GGML_GAUDI_BATCH_MERGE_WAIT
# reads the mode's expected state (knob: OLD (unset), NEW 1; flip: OLD 0, NEW
# (unset); anchor: absent); the four bench rows (bench/anchor); >=1 `batch pass:`
# line (trace); a non-empty generation (text).
# The incomplete-run guard prints `!! INCOMPLETE` and exits 3 if fewer arms than
# requested reached their gates.
#
# Test seam: H1312_MODE, H1312_ROOT, H1312_OUT, H1312_OUT_CONT, H1312_MODEL_CONT,
#            H1312_REV_MERGE, H1312_REV_ANCHOR, H1312_DOCKER, H1312_STUB,
#            H1312_SUMDIR, H1312_SKIP_MD5.
set -u

PFX=h1312
ROOT="${H1312_ROOT:-$HOME/gaudi-device}"
COMPOSE_DIR="$ROOT/docker-gaudi"
TREE_MERGE="$ROOT/build_gaudi_merge"
TREE_ANCHOR="$ROOT/build_gaudi_new"
MODEL_DIR="$ROOT/build_gaudi/models"
OUT="${H1312_OUT:-$ROOT/run_logs/gaudi/device}"
OUT_CONT="${H1312_OUT_CONT:-/mnt/run_logs/gaudi/device}"
MODEL_CONT="${H1312_MODEL_CONT:-/mnt/models}"
REV_MERGE="${H1312_REV_MERGE:-5480eb2578}"
REV_ANCHOR="${H1312_REV_ANCHOR:-07e4aafc28}"
DOCKER="${H1312_DOCKER:-docker}"
STUB="${H1312_STUB:-0}"
MODE="${H1312_MODE:-knob}"
SUMDIR="${H1312_SUMDIR:-$ROOT/run_logs/gaudi}"

M27="$MODEL_DIR/Qwen3.8-27B-q4.gguf"
M1B="$MODEL_DIR/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf"
M27_CONT="$MODEL_CONT/Qwen3.8-27B-q4.gguf"
M1B_CONT="$MODEL_CONT/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf"

BENCH_ARGS='-p 512 -n 16,64,256 -r 3 -ngl 99 -lm dio -v'
TRACE_ARGS='-p 0 -n 64 -r 1 -ngl 99 -lm dio -v'
PROMPT='The capital of France is'
HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|no usable device|device reset|repack: reading the weight back failed|upload failed|submit_at: ioctl failed|staging_upload submit rejected|Device or resource busy|hlthunk_device_memory_alloc failed|needs a TPC LUT payload|std::bad_alloc|Segmentation fault|Aborted \(core'

EXPECT_BRINGUP=eeb7bc0d864394ae0c00dca7f32b6215
EXPECT_BENCH=ef118abc96ef58c591c43dd1b95c2a6b
EXPECT_LIB=a9540ddfe8f9049f5d9514d3c9e37dde
EXPECT_ANCHOR_BENCH=1b79380e75e7c8557bbe34565686aa79

ARMS_DONE=0
FAULTS=0
NREQ=0
CUR_LOG=''
SUMLOG=''

usage() {
    sed -n '2,/^set -u/p' "$0" | sed -n 's/^# \{0,1\}//p'
    echo
    echo "usage: $0 timing <27b|1b> | trace <27b|1b> | text | anchor | summary | all"
}

die() { echo "$PFX: $*" >&2; exit 1; }
case "$MODE" in knob|flip) ;; *) die "H1312_MODE must be knob or flip (got '$MODE')" ;; esac
md5of() { md5sum "$1" 2>/dev/null | awk '{print $1}'; }
last_line() { grep -a -F -- "$2" "$1" 2>/dev/null | tail -1; }
knob_val() { grep -a -o "$2=[^ ]*" "$1" 2>/dev/null | tail -1; }

# The arm's knob assignment and the state its [gaudi-knobs] line must read.
# knob mode: the fold is opt-in, so OLD sets nothing and NEW sets =1.
# flip mode: the source default is ON, so OLD is the OFF arm (=0) and NEW is
# the DEFAULT arm (nothing set).  Labels stay OLD/NEW on purpose.
arm_extra() { # <OLD|NEW> -> env assignment words (may be empty)
    case "$MODE:$1" in
        knob:OLD) echo '' ;;
        knob:NEW) echo 'GGML_GAUDI_BATCH_MERGE_WAIT=1' ;;
        flip:OLD) echo 'GGML_GAUDI_BATCH_MERGE_WAIT=0' ;;
        flip:NEW) echo '' ;;
    esac
}
arm_expect() { # <OLD|NEW> -> expected knob value text
    case "$MODE:$1" in
        knob:OLD) echo '(unset)' ;;
        knob:NEW) echo '1' ;;
        flip:OLD) echo '0' ;;
        flip:NEW) echo '(unset)' ;;
    esac
}
mode_desc() {
    if [ "$MODE" = flip ]; then
        echo 'OLD=OFF (GGML_GAUDI_BATCH_MERGE_WAIT=0) NEW=DEFAULT (knob unset)'
    else
        echo 'OLD=knob absent NEW=GGML_GAUDI_BATCH_MERGE_WAIT=1'
    fi
}

say() {
    echo "$@"
    [ -n "$SUMLOG" ] && echo "$@" >> "$SUMLOG"
    return 0
}

model_host() {
    case "$1" in
        27b) echo "$M27" ;;
        1b)  echo "$M1B" ;;
        *) return 1 ;;
    esac
}
model_cont() {
    case "$1" in
        27b) echo "$M27_CONT" ;;
        1b)  echo "$M1B_CONT" ;;
        *) return 1 ;;
    esac
}

# ---- container transport ---------------------------------------------------
# The inner script is passed as ONE argv element to bash -c inside the
# container.  In stub mode the same argv is handed to the stub `docker`, which
# writes fake rows into $OUT/$H1312_LOG_NAME and exits 0.
run_cont() { # <inner> [mount args...]
    local inner=$1
    shift
    if [ "$STUB" = 1 ]; then
        H1312_LOG_NAME="$CUR_LOG" H1312_STUB_OUT="$OUT" "$DOCKER" "$@"
    else
        ( cd "$COMPOSE_DIR" && "$DOCKER" compose -f docker-compose-run.yml \
            --profile device run --rm -T "$@" gaudi-device bash -c "$inner" )
    fi
}

# bench/trace inner script.  $1 tree in-container, $2 model in-container,
# $3 llama-bench args, $4 extra env words, $5 log path in-container.
inner_bench() {
    printf '%s\n' \
        "cd $1 || exit 91" \
        'u=""' \
        'for n in $(env | grep -oE "^GGML_GAUDI_[A-Za-z0-9_]*=" | tr -d "=" | sort -u); do u="$u -u $n"; done' \
        'unset GAUDI_SUBMIT' \
        "env \$u GGML_GAUDI_KERNEL_PATH=$1/kernels GGML_GAUDI_REQUIRE_LUTS=1 GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_PASS_CACHE=1 $4 LD_LIBRARY_PATH=$1:/usr/local/lib ./llama-bench -m $2 $3 > $5 2>&1" \
        'rc=$?' \
        "echo \$rc > $5.rc" \
        'exit $rc'
}

# text inner script: run the merge tree's own llama-cli with the merge tree's
# libraries.  $1 extra env words, $2 log path.
inner_text() {
    printf '%s\n' \
        'cd /mnt/build_gaudi_merge || exit 92' \
        'u=""' \
        'for n in $(env | grep -oE "^GGML_GAUDI_[A-Za-z0-9_]*=" | tr -d "=" | sort -u); do u="$u -u $n"; done' \
        'unset GAUDI_SUBMIT' \
        "env \$u GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi_merge/kernels GGML_GAUDI_REQUIRE_LUTS=1 GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_PASS_CACHE=1 $1 LD_LIBRARY_PATH=/mnt/build_gaudi_merge:/usr/local/lib ./llama-cli -m /mnt/models/Qwen3.8-27B-q4.gguf -c 512 -p '$PROMPT' -n 16 --ignore-eos -ngl 99 --temp 0 -st -nkvo -v 1> $2.out 2> $2.err" \
        'rc=$?' \
        "cat $2.out $2.err > $2 2>/dev/null || :" \
        "echo \$rc > $2.rc" \
        'exit $rc'
}

# ---- gates ----------------------------------------------------------------
census_num() { # <log> <submitted|flushes>
    local l
    l="$(last_line "$1" 'L10 census:')"
    [ -n "$l" ] || return 0
    case "$2" in
        submitted) printf '%s\n' "$l" | sed -n 's/.*submitted \([0-9][0-9]*\) chunks.*/\1/p' ;;
        flushes)   printf '%s\n' "$l" | sed -n 's/.*over \([0-9][0-9]*\) flushes.*/\1/p' ;;
    esac
}

gate_proc() { # <logname> <arm> <rc> <kind>
    local logname=$1 arm=$2 rc=$3 kind=$4
    local path="$OUT/$logname"
    local att mock fault hostmiss keep knobs mw cap bad=0 m want

    say "  RUN rc=$rc log=$logname kind=$kind arm=$arm"
    if [ ! -s "$path" ]; then
        FAULTS=$((FAULTS + 1))
        ARMS_DONE=$((ARMS_DONE + 1))
        say "  !! log missing or empty: $path"
        say "ARM $arm kind=$kind RESULT=fault (no log)"
        return 1
    fi
    say "  BYTES $(stat -c %s "$path" 2>/dev/null || echo '?')"

    att=$(grep -aF -c '[gaudi-device] hlthunk launcher: card' "$path" 2>/dev/null) || att=0
    mock=$(grep -a -c 'MOCK launcher' "$path" 2>/dev/null) || mock=0
    fault=$(grep -aEc "$HARD_RE" "$path" 2>/dev/null) || fault=0
    hostmiss=$(grep -a -c 'mailbox host wait missed' "$path" 2>/dev/null) || hostmiss=0
    keep=$(grep -a -c 'keeping the CS wait' "$path" 2>/dev/null) || keep=0
    knobs="$(last_line "$path" '[gaudi-knobs]')"
    mw="$(knob_val "$path" GGML_GAUDI_BATCH_MERGE_WAIT)"
    cap="$(knob_val "$path" GGML_GAUDI_BATCH_CHUNKS)"

    say "  BUILD $(grep -a -m1 -E '(^| )build: ' "$path" | sed 's/.*build: //')"
    say "  ATTEST count=$att last=$(last_line "$path" 'hlthunk launcher: card')"
    say "  SCAN mock=$mock fault=$fault host_miss=$hostmiss cs_wait=$keep"
    say "  KNOBS_MERGE ${mw:-ABSENT}"
    say "  KNOBS_CHUNKS ${cap:-ABSENT}"
    say "  CENSUS $(last_line "$path" 'L10 census:')"
    say "  CHUNKS $(last_line "$path" 'gaudi-timing] --- chunks:')"
    say "  PCFINAL $(last_line "$path" 'L10 pass cache FINAL')"

    if [ "$kind" != text ]; then
        for m in pp512 tg16 tg64 tg256; do
            say "  BENCH $m $(grep -a " $m " "$path" | tail -1)"
        done
    fi

    [ "$rc" -eq 0 ] || { say "  !! container rc=$rc"; bad=1; }
    [ "$mock" -eq 0 ] || { say "  !! MOCK launcher lines=$mock"; bad=1; }
    [ "$fault" -eq 0 ] || { say "  !! fault strings=$fault"; bad=1; }
    [ "$hostmiss" -eq 0 ] || { say "  !! ENGAGEMENT: $hostmiss mailbox-host-wait-missed lines"; bad=1; }
    [ "$att" -ge 1 ] || { say "  !! no card attestation line"; bad=1; }

    if [ -z "$knobs" ]; then
        say "  !! ENGAGEMENT: no [gaudi-knobs] line"; bad=1
    fi
    case "$kind" in
        anchor)
            [ -z "$mw" ] || { say "  !! anchor merge knob reads '$mw' (release tree must not know it)"; bad=1; }
            ;;
        *)
            want="$(arm_expect "$arm")"
            [ "$mw" = "GGML_GAUDI_BATCH_MERGE_WAIT=$want" ] \
                || { say "  !! ENGAGEMENT: $arm merge knob reads '${mw:-ABSENT}', expected $want"; bad=1; }
            ;;
    esac
    case "$cap" in
        ''|'GGML_GAUDI_BATCH_CHUNKS=(unset)') ;;
        *) say "  !! ENGAGEMENT: GGML_GAUDI_BATCH_CHUNKS is set ($cap) -- the A/B must not set it"; bad=1 ;;
    esac

    case "$kind" in
        bench|anchor)
            for m in pp512 tg16 tg64 tg256; do
                grep -aq " $m " "$path" || { say "  !! no $m bench row"; bad=1; }
            done
            ;;
        trace)
            grep -aq 'ggml-gaudi: batch pass:' "$path" || { say "  !! no 'batch pass:' line"; bad=1; }
            ;;
        text)
            [ -s "$path.out" ] || { say "  !! no generated stdout ($logname.out)"; bad=1; }
            ;;
    esac

    if [ "$bad" -ne 0 ]; then
        FAULTS=$((FAULTS + 1))
        ARMS_DONE=$((ARMS_DONE + 1))
        say "ARM $arm kind=$kind rc=$rc att=$att fault=$fault RESULT=fault"
        return 1
    fi
    ARMS_DONE=$((ARMS_DONE + 1))
    say "ARM $arm kind=$kind rc=$rc att=$att fault=0 RESULT=ok"
    return 0
}

finish_guard() { # <label>
    if [ "$ARMS_DONE" -ne "$NREQ" ]; then
        say "!! INCOMPLETE: $ARMS_DONE of $NREQ arms reached their gates -- this invocation is NOT a result"
        say "[$PFX $1] FAILED arms_done=$ARMS_DONE arms_requested=$NREQ faults=$FAULTS"
        exit 3
    fi
    say "[$PFX $1] DONE arms=$ARMS_DONE faults=$FAULTS"
    exit 0
}

# ---- init / first contact -------------------------------------------------
require_tree() { # <dir>
    [ -d "$1" ] || die "no such tree: $1"
    [ -x "$1/llama-bench" ] || die "$1/llama-bench missing or not executable"
    [ -f "$1/build_rev.txt" ] || die "$1 has no build_rev.txt"
}

lut_gate() { # <kernels dir>
    local kd=$1
    [ -s "$kd/tpc_func_lut.bin" ] || { echo "  !! LUT MISSING $kd/tpc_func_lut.bin -- no model load" >&2; return 1; }
    [ -s "$kd/tpc_func_lut32.bin" ] || { echo "  !! LUT MISSING $kd/tpc_func_lut32.bin -- no model load" >&2; return 1; }
    [ "$(stat -c %s "$kd/tpc_func_lut.bin")" -ge 868352 ] || { echo "  !! tpc_func_lut.bin < 0xD4000 B" >&2; return 1; }
    return 0
}

card_idle_gate() {
    [ "$STUB" = 1 ] && return 0
    local ps busy
    busy=$(docker ps --format '{{.Names}}' 2>/dev/null) || busy=''
    ps=$(pgrep -af 'llama-bench|llama-cli|gaudi-bringup' 2>/dev/null) || ps=''
    if [ -n "$busy" ] || [ -n "$ps" ]; then
        echo "  !! CARD NOT IDLE"
        [ -n "$busy" ] && printf '     docker ps: %s\n' "$busy"
        [ -n "$ps" ] && printf '     proc: %s\n' "$ps"
        return 1
    fi
    return 0
}

first_contact() {
    say "== $PFX $(date -u +%Y-%m-%dT%H:%M:%SZ) host=$(hostname) =="
    if [ "$STUB" = 1 ]; then
        say "  STUB MODE: docker=$DOCKER out=$OUT"
        return 0
    fi
    require_tree "$TREE_MERGE"
    require_tree "$TREE_ANCHOR"
    [ -f "$M27" ] || die "$M27 missing"
    [ -f "$M1B" ] || die "$M1B missing"
    lut_gate "$TREE_MERGE/kernels" || die "merge-tree LUT gate failed"
    lut_gate "$TREE_ANCHOR/kernels" || die "anchor-tree LUT gate failed"
    card_idle_gate || die "card is busy -- refusing to run alongside another session"

    local b1 b2 b3 a1
    b1=$(md5of "$TREE_MERGE/gaudi-bringup")
    b2=$(md5of "$TREE_MERGE/llama-bench")
    b3=$(md5of "$TREE_MERGE/libggml-gaudi.so")
    a1=$(md5of "$TREE_ANCHOR/llama-bench")
    say "  MERGE tree $TREE_MERGE rev_label=$(cat "$TREE_MERGE/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
    say "    gaudi-bringup=$b1"
    say "    llama-bench=$b2"
    say "    libggml-gaudi.so=$b3"
    say "  ANCHOR tree $TREE_ANCHOR rev_label=$(cat "$TREE_ANCHOR/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
    say "    llama-bench=$a1"
    say "  MODEL 27b $M27 $(stat -c %s "$M27") B"
    say "  MODEL 1b  $M1B $(stat -c %s "$M1B") B"
    say "  LUT merge tpc_func_lut.bin $(stat -c %s "$TREE_MERGE/kernels/tpc_func_lut.bin") B md5=$(md5of "$TREE_MERGE/kernels/tpc_func_lut.bin")"
    say "  LUT merge tpc_func_lut32.bin $(stat -c %s "$TREE_MERGE/kernels/tpc_func_lut32.bin") B md5=$(md5of "$TREE_MERGE/kernels/tpc_func_lut32.bin")"

    if [ "${H1312_SKIP_MD5:-0}" != 1 ]; then
        [ "$b1" = "$EXPECT_BRINGUP" ] || die "gaudi-bringup md5 $b1 != $EXPECT_BRINGUP"
        [ "$b2" = "$EXPECT_BENCH" ]   || die "merge llama-bench md5 $b2 != $EXPECT_BENCH"
        [ "$b3" = "$EXPECT_LIB" ]     || die "merge libggml-gaudi.so md5 $b3 != $EXPECT_LIB"
        [ "$a1" = "$EXPECT_ANCHOR_BENCH" ] || die "anchor llama-bench md5 $a1 != $EXPECT_ANCHOR_BENCH"
        say "  MD5 ATTEST: all four expected values match"
    fi
}

begin_phase() { # <phase>
    mkdir -p "$SUMDIR" 2>/dev/null || :
    SUMLOG="$SUMDIR/${PFX}_$1.$REV_MERGE.log"
    : > "$SUMLOG" 2>/dev/null || SUMLOG=''
    ARMS_DONE=0
    FAULTS=0
    NREQ=0
}

# ---- timing ---------------------------------------------------------------
run_bench_arm() { # <tag> <arm> <n>
    local tag=$1 arm=$2 n=$3
    local log extra=''
    log="${PFX}_${tag}_${arm}_${n}.${REV_MERGE}.log"
    extra="$(arm_extra "$arm")"
    CUR_LOG="$log"
    local inner
    inner="$(inner_bench /mnt/build_gaudi_merge "$(model_cont "$tag")" "$BENCH_ARGS" "$extra" "$OUT_CONT/$log")"
    say ""
    say "== arm $arm model=$tag n=$n tree=merge rev=$REV_MERGE =="
    say "  CMD: (cd $TREE_MERGE) env -u(all GGML_GAUDI_*) KERNEL_PATH=$TREE_MERGE/kernels REQUIRE_LUTS=1 LAUNCH=hlthunk PASS_CACHE=1 $extra ./llama-bench -m $M27 $BENCH_ARGS"
    local rc=0
    run_cont "$inner" -v "$TREE_MERGE:/mnt/build_gaudi_merge:rx" -v "$MODEL_DIR:/mnt/models:rx" || rc=$?
    gate_proc "$log" "$arm" "$rc" bench
}

run_timing() { # <tag>
    local tag=$1 order='' a n n_old=0 n_new=0
    case "$tag" in
        27b) order='OLD NEW OLD NEW NEW OLD NEW OLD' ;;
        1b)  order='OLD NEW NEW OLD' ;;
        *) die "timing: model tag must be 27b or 1b" ;;
    esac
    begin_phase "timing_$tag"
    first_contact
    # requested count comes from the authored order, NOT from the loop, so a
    # loop that ends early (or an arm that never reaches its gates) is visible.
    NREQ=$(printf '%s\n' $order | wc -l | tr -d ' ')
    for a in $order; do
        case "$a" in
            OLD) n_old=$((n_old + 1)); n=$n_old ;;
            NEW) n_new=$((n_new + 1)); n=$n_new ;;
        esac
        if ! run_bench_arm "$tag" "$a" "$n"; then
            say "[$PFX timing $tag] STOPPED at $a$n -- not a result"
            exit 3
        fi
    done
    finish_guard "timing $tag"
}

# ---- traced engagement ----------------------------------------------------
run_trace() { # <tag>
    local tag=$1 arm extra log inner rc ae
    begin_phase "trace_$tag"
    first_contact
    NREQ=2
    for arm in OLD NEW; do
        extra='GGML_GAUDI_BATCH_TRACE=1 GGML_GAUDI_LAUNCH_TIMING=1'
        ae="$(arm_extra "$arm")"
        [ -n "$ae" ] && extra="$extra $ae"
        log="${PFX}_trace_${tag}_${arm}.${REV_MERGE}.log"
        CUR_LOG="$log"
        inner="$(inner_bench /mnt/build_gaudi_merge "$(model_cont "$tag")" "$TRACE_ARGS" "$extra" "$OUT_CONT/$log")"
        say ""
        say "== trace arm $arm model=$tag tree=merge rev=$REV_MERGE =="
        say "  CMD: ./llama-bench -m $(model_cont "$tag") $TRACE_ARGS  env: $extra"
        rc=0
        run_cont "$inner" -v "$TREE_MERGE:/mnt/build_gaudi_merge:rx" -v "$MODEL_DIR:/mnt/models:rx" || rc=$?
        if ! gate_proc "$log" "$arm" "$rc" trace; then
            say "[$PFX trace $tag] STOPPED at $arm -- not a result"
            exit 3
        fi
    done
    finish_guard "trace $tag"
}

# ---- text ----------------------------------------------------------------
text_extract() { # <stdout file> <prompt>  -> body on stdout
    sed -e 's/\x1b\[[0-9;]*[A-Za-z]//g' "$1" 2>/dev/null \
        | sed -e '/^[[:space:]]*\[gaudi-/d' \
        | awk -v p="> $2" '
            {
                line = $0
                gsub(/^[ \t]+|[ \t]+$/, "", line)
                if (!inb && line == p) { inb = 1; next }
                if (inb && line ~ /^\[ Prompt:/) { exit }
                if (inb) print
            }'
}

run_text() {
    local arm extra log inner rc body sha chars
    begin_phase text
    first_contact
    NREQ=2
    for arm in OLD NEW; do
        extra="$(arm_extra "$arm")"
        log="${PFX}_text_27b_${arm}.${REV_MERGE}.log"
        CUR_LOG="$log"
        inner="$(inner_text "$extra" "$OUT_CONT/$log")"
        say ""
        say "== text arm $arm model=27b rev=$REV_MERGE (merge tree binary) =="
        say "  CMD: llama-cli -m Qwen3.8-27B-q4.gguf -c 512 -p '$PROMPT' -n 16 --ignore-eos -ngl 99 --temp 0 -st -nkvo -v  env: ${extra:-none}"
        rc=0
        run_cont "$inner" -v "$TREE_MERGE:/mnt/build_gaudi_merge:rx" -v "$TREE_ANCHOR:/mnt/build_gaudi_new:rx" -v "$MODEL_DIR:/mnt/models:rx" || rc=$?
        if ! gate_proc "$log" "$arm" "$rc" text; then
            say "[$PFX text] STOPPED at $arm -- not a result"
            exit 3
        fi
        body=$(text_extract "$OUT/$log.out" "$PROMPT")
        # the device log dir is root-owned (written by the container); the body
        # file goes to the driver's writable summary dir instead.
        printf '%s\n' "$body" > "$SUMDIR/${log}.body" 2>/dev/null || :
        sha=$(printf '%s' "$body" | sha256sum | cut -c1-16)
        chars=$(printf '%s' "$body" | wc -c | tr -d ' ')
        say "  TEXT sha=$sha chars=$chars"
        if [ "$chars" -eq 0 ] 2>/dev/null; then
            say "  !! empty generation -- not a result"
            exit 3
        fi
    done
    local fo fn so sn
    fo="$SUMDIR/${PFX}_text_27b_OLD.${REV_MERGE}.log.body"
    fn="$SUMDIR/${PFX}_text_27b_NEW.${REV_MERGE}.log.body"
    so=$(sha256sum "$fo" 2>/dev/null | cut -c1-16)
    sn=$(sha256sum "$fn" 2>/dev/null | cut -c1-16)
    say "TEXTGATE OLD=$so NEW=$sn"
    if [ -n "$so" ] && [ "$so" = "$sn" ]; then
        say "TEXTGATE IDENTICAL"
    else
        say "TEXTGATE DIFFER"
    fi
    finish_guard "text"
}

# ---- anchor ---------------------------------------------------------------
run_anchor() {
    local log='' inner rc
    begin_phase anchor
    SUMLOG="$SUMDIR/${PFX}_anchor.${REV_ANCHOR}.log"
    : > "$SUMLOG" 2>/dev/null || SUMLOG=''
    first_contact
    log="${PFX}_anchor_27b_OLD_1.${REV_ANCHOR}.log"
    CUR_LOG="$log"
    inner="$(inner_bench /mnt/build_gaudi_new "$M27_CONT" "$BENCH_ARGS" '' "$OUT_CONT/$log")"
    say ""
    say "== anchor OLD model=27b tree=release rev=$REV_ANCHOR =="
    say "  CMD: (cd $TREE_ANCHOR) env -u(all GGML_GAUDI_*) KERNEL_PATH=$TREE_ANCHOR/kernels REQUIRE_LUTS=1 LAUNCH=hlthunk PASS_CACHE=1 ./llama-bench -m $M27 $BENCH_ARGS"
    rc=0
    run_cont "$inner" -v "$TREE_ANCHOR:/mnt/build_gaudi_new:rx" -v "$MODEL_DIR:/mnt/models:rx" || rc=$?
    NREQ=1
    if ! gate_proc "$log" OLD "$rc" anchor; then
        say "[$PFX anchor] STOPPED -- not a result"
        exit 3
    fi
    finish_guard "anchor"
}

# ---- summary --------------------------------------------------------------
row_ts() { # <log> <test> -> t/s mean column
    grep -a " $2 " "$1" 2>/dev/null | tail -1 \
        | awk -F'|' -v t="$2" '{
            for (i = 1; i <= NF; i++) {
                x = $i; gsub(/^[ \t]+|[ \t]+$/, "", x);
                if (x == t && i < NF) {
                    y = $(i + 1); gsub(/^[ \t]+|[ \t]+$/, "", y);
                    split(y, a, " ");
                    if (a[1] ~ /^[0-9]+\.?[0-9]*$/) print a[1];
                    exit
                }
            }
        }'
}

mean_of() {
    awk 'BEGIN{ n=0; s=0; for (i=1; i<ARGC; i++) { if (ARGV[i] != "" && ARGV[i] != "-") { s += ARGV[i]; n++ } } if (n>0) printf "%.3f", s/n; else print "-" }' "$@"
}

pct_diff() { # <old> <new>
    awk -v o="$1" -v n="$2" 'BEGIN{ if (o != "" && o != "-" && o+0 != 0 && n != "" && n != "-") printf "%+.2f%%", 100*(n-o)/o; else print "n/a" }'
}

arm_logs() { # <tag> <arm> <count>
    local tag=$1 arm=$2 cnt=$3 i
    for i in $(seq 1 "$cnt"); do
        echo "$OUT/${PFX}_${tag}_${arm}_${i}.${REV_MERGE}.log"
    done
}

arm_rows() { # <tag> <arm> <count> <metric>
    local f v out=''
    for f in $(arm_logs "$1" "$2" "$3"); do
        v=$(row_ts "$f" "$4")
        out="$out ${v:-?}"
    done
    echo "$out"
}

summary_model() { # <tag> <count>
    local tag=$1 cnt=$2 m arm vals mean
    say ""
    say "---- $tag (merge tree $REV_MERGE, $cnt processes per arm) ----"
    say "  mode=$MODE: $(mode_desc)"
    for m in pp512 tg16 tg64 tg256; do
        local om nm
        om=$(mean_of $(arm_rows "$tag" OLD "$cnt" "$m"))
        nm=$(mean_of $(arm_rows "$tag" NEW "$cnt" "$m"))
        say "  $m OLD rows:$(arm_rows "$tag" OLD "$cnt" "$m") mean=$om"
        say "  $m NEW rows:$(arm_rows "$tag" NEW "$cnt" "$m") mean=$nm"
        say "  $m NEW/OLD-1 = 100*($nm-$om)/$om = $(pct_diff "$om" "$nm")"
    done
    if [ "$cnt" -ge 2 ]; then
        local o1 o2 n1 n2 n3 n4 o3 o4
        local half=$((cnt / 2))
        say "  tg64 halves in process order:"
        if [ "$cnt" -eq 4 ]; then
            o1=$(row_ts "$(arm_logs "$tag" OLD 4 | sed -n 1p)" tg64)
            o2=$(row_ts "$(arm_logs "$tag" OLD 4 | sed -n 2p)" tg64)
            o3=$(row_ts "$(arm_logs "$tag" OLD 4 | sed -n 3p)" tg64)
            o4=$(row_ts "$(arm_logs "$tag" OLD 4 | sed -n 4p)" tg64)
            n1=$(row_ts "$(arm_logs "$tag" NEW 4 | sed -n 1p)" tg64)
            n2=$(row_ts "$(arm_logs "$tag" NEW 4 | sed -n 2p)" tg64)
            n3=$(row_ts "$(arm_logs "$tag" NEW 4 | sed -n 3p)" tg64)
            n4=$(row_ts "$(arm_logs "$tag" NEW 4 | sed -n 4p)" tg64)
            say "    half1 OLD=($o1,$o2) mean=$(mean_of "$o1" "$o2") NEW=($n1,$n2) mean=$(mean_of "$n1" "$n2") delta=$(pct_diff "$(mean_of "$o1" "$o2")" "$(mean_of "$n1" "$n2")")"
            say "    half2 OLD=($o3,$o4) mean=$(mean_of "$o3" "$o4") NEW=($n3,$n4) mean=$(mean_of "$n3" "$n4") delta=$(pct_diff "$(mean_of "$o3" "$o4")" "$(mean_of "$n3" "$n4")")"
        elif [ "$cnt" -eq 2 ]; then
            o1=$(row_ts "$(arm_logs "$tag" OLD 2 | sed -n 1p)" tg64)
            o2=$(row_ts "$(arm_logs "$tag" OLD 2 | sed -n 2p)" tg64)
            n1=$(row_ts "$(arm_logs "$tag" NEW 2 | sed -n 1p)" tg64)
            n2=$(row_ts "$(arm_logs "$tag" NEW 2 | sed -n 2p)" tg64)
            say "    OLD=($o1,$o2) NEW=($n1,$n2) delta_of_means=$(pct_diff "$(mean_of "$o1" "$o2")" "$(mean_of "$n1" "$n2")")"
        fi
    fi
    say "  census per process (submitted chunks / flushes / per-flush):"
    local arm2 f s fl
    for arm2 in OLD NEW; do
        for f in $(arm_logs "$tag" "$arm2" "$cnt"); do
            s=$(census_num "$f" submitted)
            fl=$(census_num "$f" flushes)
            say "    $arm2 $(basename "$f"): submitted=${s:-?} flushes=${fl:-?} per_flush=$(awk -v a="${s:-0}" -v b="${fl:-0}" 'BEGIN{ if (b+0>0) printf "%.3f", a/b; else print "?" }')"
        done
    done
}

trace_stats() { # <log>
    local f=$1 n cs med mx hist chunksl census pc
    n=$(grep -a -c 'ggml-gaudi: batch pass:' "$f" 2>/dev/null) || n=0
    cs=$(grep -a -o 'batch pass: [0-9][0-9]* ops, [0-9][0-9]* chunks' "$f" 2>/dev/null \
         | sed 's/.*, //; s/ chunks//' | sort -n)
    if [ -n "$cs" ]; then
        med=$(printf '%s\n' "$cs" | awk '{a[NR]=$1} END{ if (NR%2) printf "%d", a[(NR+1)/2]; else printf "%.1f", (a[NR/2]+a[NR/2+1])/2 }')
        mx=$(printf '%s\n' "$cs" | tail -1)
        cs=$(printf '%s\n' "$cs" | head -1)
    else
        cs='?'; med='?'; mx='?'
    fi
    hist=$(grep -a -o 'max CB [0-9][0-9]* B' "$f" 2>/dev/null | sed 's/max CB //; s/ B//' | sort -n | uniq -c | awk '{printf "%s:%s ", $2, $1}')
    chunksl=$(last_line "$f" 'gaudi-timing] --- chunks:')
    census=$(last_line "$f" 'L10 census:')
    pc=$(last_line "$f" 'L10 pass cache FINAL')
    say "  passes=$n chunks_per_pass min=$cs median=$med max=$mx"
    say "  maxCB histogram {bytes:count}: ${hist:-none}"
    say "  CHUNKS $chunksl"
    say "  CENSUS $census"
    say "  PCFINAL $pc"
}

run_summary() {
    begin_phase summary
    say "== $PFX SUMMARY $(date -u +%Y-%m-%dT%H:%M:%SZ) merge_rev=$REV_MERGE anchor_rev=$REV_ANCHOR =="
    summary_model 27b 4
    summary_model 1b 2
    say ""
    say "---- traced engagement (merge tree) ----"
    local tag arm f
    for tag in 27b 1b; do
        for arm in OLD NEW; do
            f="$OUT/${PFX}_trace_${tag}_${arm}.${REV_MERGE}.log"
            say ""
            say "  [$tag $arm] $(basename "$f") $(stat -c %s "$f" 2>/dev/null || echo MISSING) B"
            if [ -s "$f" ]; then
                trace_stats "$f"
            else
                say "  (log missing)"
            fi
        done
    done
    say ""
    say "---- text pair (27b) ----"
    local fo fn so sn
    fo="$SUMDIR/${PFX}_text_27b_OLD.${REV_MERGE}.log.body"
    fn="$SUMDIR/${PFX}_text_27b_NEW.${REV_MERGE}.log.body"
    if [ -s "$fo" ] && [ -s "$fn" ]; then
        so=$(sha256sum "$fo" | cut -c1-16)
        sn=$(sha256sum "$fn" | cut -c1-16)
        say "  OLD body sha=$so chars=$(wc -c < "$fo")"
        say "  NEW body sha=$sn chars=$(wc -c < "$fn")"
        if [ "$so" = "$sn" ]; then say "  TEXTGATE IDENTICAL"; else say "  TEXTGATE DIFFER"; fi
    else
        say "  TEXTGATE pending (missing body files)"
    fi
    say ""
    say "---- anchor (release tree $REV_ANCHOR) ----"
    f="$OUT/${PFX}_anchor_27b_OLD_1.${REV_ANCHOR}.log"
    if [ -s "$f" ]; then
        say "  pp512 $(grep -a ' pp512 ' "$f" | tail -1)"
        say "  tg16  $(grep -a ' tg16 ' "$f" | tail -1)"
        say "  tg64  $(grep -a ' tg64 ' "$f" | tail -1)"
        say "  tg256 $(grep -a ' tg256 ' "$f" | tail -1)"
        say "  KNOBS_MERGE $(knob_val "$f" GGML_GAUDI_BATCH_MERGE_WAIT)"
        say "  CENSUS $(last_line "$f" 'L10 census:')"
    else
        say "  (anchor log missing)"
    fi
    say ""
    say "[$PFX summary] DONE"
}

# ---- dispatch -------------------------------------------------------------
CMD="${1:-}"
case "$CMD" in
    timing)
        run_timing "${2:-}" ;;
    trace)
        run_trace "${2:-}" ;;
    text)
        run_text ;;
    anchor)
        run_anchor ;;
    summary)
        run_summary ;;
    all)
        run_timing 27b
        run_timing 1b
        run_trace 27b
        run_trace 1b
        run_text
        run_anchor
        run_summary ;;
    ''|help|-h|--help)
        usage
        exit 2 ;;
    *)
        echo "$PFX: unknown subcommand '$CMD'" >&2
        usage
        exit 2 ;;
esac
