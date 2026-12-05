#!/bin/bash
# h1293 -- Route A: the decode-gated CONCAT + SSM_CONV conv-cluster claim, in
# the PRODUCT configuration (release tree, GGML_GAUDI_PASS_CACHE=1).
# ZERO build, ZERO sync.  AUTHORING: this file builds nothing and runs nothing
# on its own; it is copied to the card and run INSIDE the device container
# (the release tree is mounted read-only at /mnt/build_gaudi; the 27B lives in
# its models/ dir).  It writes only under $RUN_LOG_PATH/gaudi.
#
#   bench <arm>[,<arm>...]   <= 2 model loads per container invocation (an RA
#                            arm is two llama-bench processes = two loads).
#
# BASE_ENV for every arm: KERNEL_PATH=$TREE/kernels REQUIRE_LUTS=1 LAUNCH=hlthunk
# PASS_CACHE=1.  No profile CSV exists on the release tree; no profiling knobs.
#   RA_off    llama-bench -p 512 -n 16 -r 3 -ngl 99 -lm dio   (pp512 + tg16)
#             llama-bench -p 0   -n 64 -r 3 -ngl 99 -lm dio   (tg64)
#   RA_on     same two processes, + GGML_GAUDI_CONCAT_DECODE=1
#   RAT_off   llama-cli -c 512 -p 'The capital of France is' -n 16 --ignore-eos
#             -ngl 99 --temp 0 -st -v
#   RAT_on    same, + GGML_GAUDI_CONCAT_DECODE=1
#   RAE_off   llama-bench -p 0 -n 16 -r 3 -ngl 99 -lm dio -v + OP_TRACE=1
#   RAE_on    same, + GGML_GAUDI_CONCAT_DECODE=1
#
# Gates, checked at the first occurrence with NO retry: rc 0; one card
# attestation per model load; zero `MOCK launcher`; zero hard-fault strings;
# the arm's bench rows present (pp512+tg16+tg64 / tg16); RAT text non-empty;
# and, once both have run, RAT_off and RAT_on generated text identical.
#
# Engagement evidence (not a gate): `sched_reserve: graph` splits and the
# `[gaudi-op] CONCAT` count on each RAE arm.  A PASS_CACHE hit skips the node
# loop, so the CONCAT count is a lower bound; the split count is the structural
# evidence (expected: decode lower on RAE_on, prefill is not in this arm).
#
# Test seam: H1293_TREE, H1293_MODEL, H1293_OUT, H1293_NOLUT.
set -u

PFX=h1293
TREE="${H1293_TREE:-/mnt/build_gaudi}"
M27="${H1293_MODEL:-/mnt/build_gaudi/models/Qwen3.8-27B-q4.gguf}"
PROMPT="The capital of France is"
BENCH_A='-p 512 -n 16 -r 3 -ngl 99 -lm dio'
BENCH_B='-p 0 -n 64 -r 3 -ngl 99 -lm dio'
BENCH_E='-p 0 -n 16 -r 3 -ngl 99 -lm dio -v'
CLI_ARGS=(-c 512 -p "$PROMPT" -n 16 --ignore-eos -ngl 99 --temp 0 -st -v)
HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|no usable device|device reset|repack: reading the weight back failed|upload failed|submit_at: ioctl failed|staging_upload submit rejected|Device or resource busy|hlthunk_device_memory_alloc failed|needs a TPC LUT payload|std::bad_alloc|Segmentation fault|Aborted \(core'
ALL_ARMS='RA_off RA_on RAT_off RAT_on RAE_off RAE_on'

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
    echo "usage: $0 bench <arm[,arm...]>   (<= 2 model loads per invocation)"
}

die() { echo "$PFX: $*" >&2; exit 1; }
md5of() { md5sum "$1" 2>/dev/null | awk '{print $1}'; }
last_line() { grep -a -F -- "$2" "$1" | tail -1; }

# The exact knob diff for an arm (on top of BASE_ENV).
arm_knob() {
    case "$1" in
        RA_off)  : ;;
        RA_on)   printf '%s\n' 'GGML_GAUDI_CONCAT_DECODE=1' ;;
        RAT_off) : ;;
        RAT_on)  printf '%s\n' 'GGML_GAUDI_CONCAT_DECODE=1' ;;
        RAE_off) printf '%s\n' 'GGML_GAUDI_OP_TRACE=1' ;;
        RAE_on)  printf '%s\n' 'GGML_GAUDI_CONCAT_DECODE=1 GGML_GAUDI_OP_TRACE=1' ;;
        *) return 1 ;;
    esac
}
# model loads for one arm: an RA arm runs two llama-bench processes.
arm_loads() { case "$1" in RA_*) echo 2 ;; *) echo 1 ;; esac; }
arm_kind() { case "$1" in RA_*) echo bench ;; RAT_*) echo text ;; RAE_*) echo engage ;; *) return 1 ;; esac; }

lut_gate() {   # <kernels dir>
    [ "${H1293_NOLUT:-0}" = 1 ] && return 0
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
    OUT="${H1293_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi}"
    mkdir -p "$OUT" || die "cannot create $OUT"
    # the release tree's own libraries FIRST
    export LD_LIBRARY_PATH="$TREE_ABS:/usr/local/lib"
    BASE_ENV=(GGML_GAUDI_KERNEL_PATH="$TREE_ABS/kernels" GGML_GAUDI_REQUIRE_LUTS=1
              GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_PASS_CACHE=1)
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

# The validated generated-text extract: build_check/h1237/i4_census/filter_cli.py
# clean() + docker-gaudi/tools/cli_text_diff.py extract(), verbatim regexes.
text_sha() { # <stdout file> -> "<sha16> <chars>"
    python3 -I - "$1" "$PROMPT" <<'PY'
import hashlib, re, sys
path, prompt = sys.argv[1], sys.argv[2]
s = open(path, encoding="utf-8", errors="replace").read()
s = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", s)
s = re.sub(r"\[gaudi-[^\n]*\n?", "", s)  # cache/timing lines, incl. mid-line
s = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", s)
lines = s.splitlines()
start = next((i for i, l in enumerate(lines) if l.strip() == "> " + prompt), None)
if start is None:
    start = next((i for i, l in enumerate(lines) if l.strip().endswith(prompt)), None)
end = None
if start is not None:
    end = next((i for i, l in enumerate(lines) if i > start and l.lstrip().startswith("[ Prompt:")), None)
body = [l.rstrip() for l in lines[start + 1:end]] if (start is not None and end is not None) else []
while body and not body[0]:
    body.pop(0)
while body and not body[-1]:
    body.pop()
t = "\n".join(body)
print(f"{hashlib.sha256(t.encode('utf-8')).hexdigest()[:16]} {len(t)}")
PY
}

run_arm() {
    local a=$1 kind log out err rc att mock fault knobs loads
    kind="$(arm_kind "$a")" || return 2
    loads="$(arm_loads "$a")"
    log="$OUT/${PFX}_${a}.$REV.log"
    out="$log.out"; err="$log.err"
    N=$((N + 1))
    rm -f "$log" "$out" "$err"
    local knob; knob="$(arm_knob "$a")" || return 2
    local -a EXTRA=($knob)
    merge_env ${EXTRA[@]+"${EXTRA[@]}"}

    say ""
    say "== arm $a ($N, $kind, loads=$loads): knob=[$knob] =="
    local rca=0 rcb=0
    case "$kind" in
        bench)
            say "  CMD: env -u(all GGML_GAUDI_*) ${RUN_ENV[*]} ./llama-bench -m $M27 $BENCH_A"
            say "  CMD: env -u(all GGML_GAUDI_*) ${RUN_ENV[*]} ./llama-bench -m $M27 $BENCH_B"
            : > "$log"
            { echo "===== llama-bench $BENCH_A ====="
              env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
                  ./llama-bench -m "$M27" $BENCH_A
            } >> "$log" 2>&1
            rca=$?
            { echo "===== llama-bench $BENCH_B ====="
              env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
                  ./llama-bench -m "$M27" $BENCH_B
            } >> "$log" 2>&1
            rcb=$?
            rc=0; { [ "$rca" -eq 0 ] && [ "$rcb" -eq 0 ]; } || rc=1
            ;;
        text)
            say "  CMD: env -u(all GGML_GAUDI_*) ${RUN_ENV[*]} ./llama-cli -m $M27 ${CLI_ARGS[*]}"
            env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
                ./llama-cli -m "$M27" "${CLI_ARGS[@]}" > "$out" 2> "$err" < /dev/null
            rc=$?
            cp "$out" "$log" 2>/dev/null || : > "$log"
            ;;
        engage)
            say "  CMD: env -u(all GGML_GAUDI_*) ${RUN_ENV[*]} ./llama-bench -m $M27 $BENCH_E"
            env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
                ./llama-bench -m "$M27" $BENCH_E > "$log" 2>&1
            rc=$?
            ;;
    esac

    # stderr is part of the evidence for text arms too
    if [ "$kind" = text ] && [ -s "$err" ]; then cat "$err" >> "$log"; fi

    att=$(grep -aF -c '[gaudi-device] hlthunk launcher: card' "$log" 2>/dev/null) || att=0
    mock=$(grep -a -c 'MOCK launcher' "$log" 2>/dev/null) || mock=0
    fault=$(grep -aEc "$HARD_RE" "$log" 2>/dev/null) || fault=0
    knobs="$(last_line "$log" '[gaudi-knobs]')"

    say "  RUN rc=$rc log=$(basename "$log") bytes=$(stat -c %s "$log" 2>/dev/null || echo '?')"
    say "  ATTEST count=$att (loads=$loads) last=$(last_line "$log" 'hlthunk launcher: card')"
    say "  SCAN mock=$mock fault=$fault"
    say "  KNOBS $knobs"

    # --- evidence rows --------------------------------------------------------
    local tsha='' chars='' tfile=''
    case "$kind" in
        bench)
            say "  BENCH pp512 $(grep -a ' pp512 ' "$log" | tail -1)"
            say "  BENCH tg16  $(grep -a ' tg16 ' "$log" | tail -1)"
            say "  BENCH tg64  $(grep -a ' tg64 ' "$log" | tail -1)"
            ;;
        text)
            read -r tsha chars <<< "$(text_sha "$out")"
            tfile="$OUT/${PFX}_routeA_text_${a}.$REV.txt"
            echo "arm=$a text_sha=$tsha chars=$chars rc=$rc rev=$REV" >> "$tfile"
            say "  TEXT sha=$tsha chars=$chars (stored $(basename "$tfile"))"
            ;;
        engage)
            say "  SPLITS $(last_line "$log" 'sched_reserve: graph')"
            say "  SPLIT_MARKERS $(grep -a -c '^## SPLIT #' "$log" 2>/dev/null) "
            say "  CONCAT_OPS $(grep -a -c '\[gaudi-op\] CONCAT ' "$log" 2>/dev/null) "
            say "  CONCAT_LAST $(last_line "$log" '[gaudi-op] CONCAT ')"
            say "  BENCH tg16  $(grep -a ' tg16 ' "$log" | tail -1)"
            ;;
    esac

    # --- gates (the plan's list, first occurrence stops the campaign) ---------
    local bad=0
    [ "$rc" -eq 0 ] || { say "  !! rc=$rc"; bad=1; }
    [ "$att" -ge "$loads" ] || { say "  !! attestation count=$att < loads=$loads"; bad=1; }
    [ "$mock" -eq 0 ] || { say "  !! MOCK launcher lines=$mock"; bad=1; }
    [ "$fault" -eq 0 ] || { say "  !! fault strings=$fault"; bad=1; }
    case "$kind" in
        bench)
            grep -aq ' pp512 ' "$log" || { say "  !! no pp512 bench row"; bad=1; }
            grep -aq ' tg16 '  "$log" || { say "  !! no tg16 bench row"; bad=1; }
            grep -aq ' tg64 '  "$log" || { say "  !! no tg64 bench row"; bad=1; }
            ;;
        text)
            if [ -z "$chars" ] || [ "$chars" -eq 0 ]; then
                say "  !! empty generation (chars=${chars:-?}) -- not a result"; bad=1
            fi
            ;;
        engage)
            grep -aq ' tg16 ' "$log" || { say "  !! no tg16 bench row"; bad=1; }
            ;;
    esac

    if [ "$bad" -ne 0 ]; then
        FAULTS=$((FAULTS + 1))
        say "ARM $a rev=$REV rc=$rc att=$att fault=$fault RESULT=fault"
        say "[$PFX arm $a] STOPPED faults=$FAULTS"
        return 1
    fi
    say "ARM $a rev=$REV rc=$rc att=$att fault=0 RESULT=ok"
    return 0
}

# Both text arms must agree; checked once both result files exist.
text_pair_gate() {
    local fo="$OUT/${PFX}_routeA_text_RAT_off.$REV.txt"
    local fn="$OUT/${PFX}_routeA_text_RAT_on.$REV.txt"
    if [ ! -f "$fo" ] || [ ! -f "$fn" ]; then
        say "TEXTGATE pending (run RAT_off and RAT_on)"
        return 0
    fi
    local so sn
    so=$(sed -n 's/.* text_sha=\([^ ]*\).*/\1/p' "$fo" | tail -1)
    sn=$(sed -n 's/.* text_sha=\([^ ]*\).*/\1/p' "$fn" | tail -1)
    say "TEXTGATE RAT_off=$so RAT_on=$sn"
    if [ "$so" != "$sn" ]; then
        say "TEXTGATE DIFFER -- Route A is not exact on this text"
        return 1
    fi
    say "TEXTGATE IDENTICAL"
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
    case " $ALL_ARMS " in *" $_a "*) ;; *) die "bench: '$_a' is not an arm" ;; esac
    NLOADS=$((NLOADS + $(arm_loads "$_a")))
done
[ "$NLOADS" -le 2 ] || die "$NLOADS model loads in ONE container invocation (<= 2); split the list."

init_tree
[ -f "$M27" ] || die "$M27 missing (the 27B lives in the release tree)"
lut_gate "$TREE_ABS/kernels" || { say "!! LUT gate failed -- no model load"; exit 1; }

say "== $PFX $CMD $(date -u +%Y-%m-%dT%H:%M:%SZ) tree=$TREE_ABS rev=$REV container=$(hostname) arms=$ARMS =="
say "  binaries: llama-bench=$(md5of ./llama-bench) llama-cli=$(md5of ./llama-cli) libggml-gaudi.so=$(md5of ./libggml-gaudi.so)"
say "  model $M27 $(stat -c %s "$M27" 2>/dev/null || echo '?') B"
say "  build_rev.txt $(cat build_rev.txt 2>/dev/null | tr -d '\r\n')"
for _f in tpc_func_lut.bin tpc_func_lut32.bin; do
    say "  LUT $TREE_ABS/kernels/$_f $(stat -c %s "$TREE_ABS/kernels/$_f" 2>/dev/null || echo MISSING) B md5=$(md5of "$TREE_ABS/kernels/$_f")"
done
say "  env at entry: $(env | grep -E '^(GGML_GAUDI_|GAUDI_)' | sort | tr '\n' ' ' | cut -c1-900)"

for _a in ${ARMS//,/ }; do
    run_arm "$_a" || exit 3
done

text_pair_gate || exit 3
say "[$PFX $CMD $ARMS] DONE arms=$N faults=$FAULTS"
exit 0
