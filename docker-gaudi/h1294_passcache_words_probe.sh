#!/bin/bash
# h1294 -- the cache-on word-wait A/B: does GGML_GAUDI_PASS_CACHE_WORDS let the
# prepared pass (L10) and GGML_GAUDI_BATCH_WAIT=words coexist, and is the
# result equal to the cache-on CS wait?  ZERO build, ZERO sync.
# AUTHORING: this file builds nothing and runs nothing on its own; it is copied
# to the card under ~/gaudi-device/run_logs/gaudi/h1294/ and run INSIDE the
# device container (the profiling tree is mounted read-only at
# /mnt/build_gaudi_prof; the 27B model stays in the MME lane's tree, mounted
# read-only at /mnt/build_gaudi).  It writes only under $RUN_LOG_PATH/gaudi.
#
#   bench <arm>[,<arm>...]   <= 2 model loads per container invocation, one
#                            process per arm, never two at once.
#
# Bench arms (llama-bench -m $M27 -p 0 -n 64 -r 3 -ngl 99 -lm dio, profiling):
#   PW_off    PASS_CACHE=1 + PROFILE, LAUNCH_TIMING, LPRE_SPLIT
#             (h1291's PR_prof configuration, re-measured for one campaign pair)
#   PW_words  the same four + BATCH_WAIT=words + PASS_CACHE_WORDS=1
# Text arms (llama-cli -c 512 -p 'The capital of France is' -n 16 --ignore-eos
#            -ngl 99 --temp 0 -st -v, NO profiling knobs):
#   PWT_off   PASS_CACHE=1
#   PWT_words PASS_CACHE=1 BATCH_WAIT=words PASS_CACHE_WORDS=1
# No arm carries BATCH_WAIT_TRACE (it printed ~8,750 lines/token and cost
# 7.6 ms/token in h1292), OP_TRACE, Q8_TRACE or PERF_LOGGER.
#
# Base env (as h1291): KERNEL_PATH=$TREE/kernels REQUIRE_LUTS=1 LAUNCH=hlthunk.
#
# Gates, checked at the first occurrence with NO retry and NO next arm: rc 0;
# one `[gaudi-device] hlthunk launcher: card` attestation per load; zero
# `MOCK launcher`; zero hard-fault strings (h1291's regex); a ` tg64 ` bench
# row; a `pass` and a `graph` row in the profile CSV; an l_pre `seg,ALL` row;
# non-empty generated text on each text arm; and, once both text arms have run,
# PWT_off and PWT_words generated text identical (h1293's validated extraction).
#
# Engagement evidence (recorded per arm, NOT gated): the [gaudi-knobs] values
# of PASS_CACHE / BATCH_WAIT / PASS_CACHE_WORDS; the count of
# `[gaudi-h667-words]` lines; the count of `keeping the CS wait` lines; the
# last `L10 census:` line and the last `L10 pass cache FINAL` line (the hits
# are what prove a cache hit under the word wait; use OP_TRACE=OFF arms only);
# the last `S20:` line; and the profile CSV's `op`-row count (~4,600 with the
# cache hitting, ~326,000 with it off).
#
# Test seam: H1294_TREE, H1294_MODEL, H1294_OUT, H1294_NOLUT.
set -u

PFX=h1294
TREE="${H1294_TREE:-/mnt/build_gaudi_prof}"
M27="${H1294_MODEL:-/mnt/build_gaudi/models/Qwen3.8-27B-q4.gguf}"
PROMPT="The capital of France is"
BENCH_ARGS='-p 0 -n 64 -r 3 -ngl 99 -lm dio'
CLI_ARGS=(-c 512 -p "$PROMPT" -n 16 --ignore-eos -ngl 99 --temp 0 -st -v)
HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|no usable device|device reset|repack: reading the weight back failed|upload failed|submit_at: ioctl failed|staging_upload submit rejected|Device or resource busy|hlthunk_device_memory_alloc failed|needs a TPC LUT payload|std::bad_alloc|Segmentation fault|Aborted \(core'
ALL_ARMS='PW_off PW_words PWT_off PWT_words'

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
# pull one knob's value out of the [gaudi-knobs] line: "NAME=value" (value may
# be "(unset)"); empty if the line/name is absent.
knob_val() {   # <log> <NAME>
    grep -a -o "$2=[^ ]*" "$1" 2>/dev/null | tail -1
}

# The exact knob diff for an arm.  Both bench arms carry PASS_CACHE=1; the
# profiling words arm adds the word wait and the PASS_CACHE_WORDS seam.  The
# text arms carry the same knob pair and no profiling knobs.
arm_knob() {
    case "$1" in
        PW_off)   printf '%s\n' 'GGML_GAUDI_PASS_CACHE=1' ;;
        PW_words) printf '%s\n' 'GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_BATCH_WAIT=words GGML_GAUDI_PASS_CACHE_WORDS=1' ;;
        PWT_off)  printf '%s\n' 'GGML_GAUDI_PASS_CACHE=1' ;;
        PWT_words)printf '%s\n' 'GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_BATCH_WAIT=words GGML_GAUDI_PASS_CACHE_WORDS=1' ;;
        *) return 1 ;;
    esac
}
is_prof_arm() { case "$1" in PW_off|PW_words) return 0 ;; *) return 1 ;; esac; }
is_text_arm() { case "$1" in PWT_off|PWT_words) return 0 ;; *) return 1 ;; esac; }

lut_gate() {   # <kernels dir>
    [ "${H1294_NOLUT:-0}" = 1 ] && return 0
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
    OUT="${H1294_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi}"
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

# The validated generated-text extract (h1293's driver, itself verbatim from
# build_check/h1237/i4_census/filter_cli.py clean() + tools/cli_text_diff.py
# extract()). Returns "<sha16> <chars>".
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
    local a=$1 log rc att mock fault knobs csv lpre lprerow tsha='' chars=''
    local kind=bench
    is_text_arm "$a" && kind=text
    if [ "$kind" = bench ]; then
        log="$OUT/${PFX}_${a}.$REV.log"
        csv="$OUT/${PFX}_prof_${a}.$REV.csv"
        lpre="$OUT/${PFX}_lpre_${a}.$REV.csv"
    else
        log="$OUT/${PFX}_${a}.$REV.log"
        csv=''; lpre=''
    fi
    local out="$log.out" err="$log.err"
    N=$((N + 1))
    rm -f "$log" "$out" "$err"
    [ -n "$csv" ]  && rm -f "$csv"
    [ -n "$lpre" ] && rm -f "$lpre"
    local knob; knob="$(arm_knob "$a")" || return 2

    local -a EXTRA=($knob)
    if is_prof_arm "$a"; then
        EXTRA+=(GGML_GAUDI_PROFILE="$csv" GGML_GAUDI_LAUNCH_TIMING=1
                GGML_GAUDI_LPRE_SPLIT="$lpre")
    fi
    merge_env "${EXTRA[@]}"

    say ""
    say "== arm $a ($N, $kind): knob=[$knob] prof=$(is_prof_arm "$a" && echo yes || echo no) =="
    if [ "$kind" = bench ]; then
        say "  CMD: env -u(all GGML_GAUDI_*) ${RUN_ENV[*]} ./llama-bench -m $M27 $BENCH_ARGS"
        env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
            ./llama-bench -m "$M27" $BENCH_ARGS > "$log" 2>&1
        rc=$?
    else
        say "  CMD: env -u(all GGML_GAUDI_*) ${RUN_ENV[*]} ./llama-cli -m $M27 ${CLI_ARGS[*]}"
        env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
            ./llama-cli -m "$M27" "${CLI_ARGS[@]}" > "$out" 2> "$err" < /dev/null
        rc=$?
        cp "$out" "$log" 2>/dev/null || : > "$log"
        [ -s "$err" ] && cat "$err" >> "$log"
    fi

    att=$(grep -aF -c '[gaudi-device] hlthunk launcher: card' "$log" 2>/dev/null) || att=0
    mock=$(grep -a -c 'MOCK launcher' "$log" 2>/dev/null) || mock=0
    fault=$(grep -aEc "$HARD_RE" "$log" 2>/dev/null) || fault=0
    knobs="$(last_line "$log" '[gaudi-knobs]')"

    say "  RUN rc=$rc log=$(basename "$log") bytes=$(stat -c %s "$log" 2>/dev/null || echo '?')"
    say "  BUILD $(grep -a -m1 -E '(^| )build: ' "$log" | sed 's/.*build: //')"
    say "  ATTEST count=$att last=$(last_line "$log" 'hlthunk launcher: card')"
    say "  SCAN mock=$mock fault=$fault"
    say "  KNOBS $knobs"
    # the three engagement knobs, named individually
    say "  ENG_KNOBS PASS_CACHE=$(knob_val "$log" GGML_GAUDI_PASS_CACHE)"
    say "            BATCH_WAIT=$(knob_val "$log" GGML_GAUDI_BATCH_WAIT)"
    say "            PASS_CACHE_WORDS=$(knob_val "$log" GGML_GAUDI_PASS_CACHE_WORDS)"

    # --- engagement evidence (never gated) ----------------------------------
    local wordpass fallback opn have_pass have_graph
    wordpass=$(grep -a -c '\[gaudi-h667-words\]' "$log" 2>/dev/null) || wordpass=0
    fallback=$(grep -a -c 'keeping the CS wait' "$log" 2>/dev/null) || fallback=0
    say "  ENG_WORDS word_pass_lines=$wordpass fallback_lines=$fallback"
    say "  CENSUS $(last_line "$log" 'L10 census:')"
    say "  PCFINAL $(last_line "$log" 'L10 pass cache FINAL')"
    say "  S20 $(last_line "$log" '--- S20:')"

    lprerow=''
    opn=0; have_pass=0; have_graph=0
    if is_prof_arm "$a"; then
        lprerow="$(grep -a '^seg,ALL,' "$lpre" 2>/dev/null | tail -1)"
        say "  LPRE $(basename "$lpre"): ${lprerow:-MISSING}"
        opn=$(grep -a -c '^op,' "$csv" 2>/dev/null || true)
        have_pass=$(grep -a -c '^pass,' "$csv" 2>/dev/null || true)
        have_graph=$(grep -a -c '^graph,' "$csv" 2>/dev/null || true)
        say "  CSV rows op=$opn pass=$have_pass graph=$have_graph file=$(basename "$csv") bytes=$(stat -c %s "$csv" 2>/dev/null || echo '?')"
        say "  BENCH_TG $(grep -a ' tg64 ' "$log" | tail -1)"
    else
        local tfile
        read -r tsha chars <<< "$(text_sha "$out")"
        tfile="$OUT/${PFX}_text_${a}.$REV.txt"
        echo "arm=$a text_sha=$tsha chars=$chars rc=$rc rev=$REV" >> "$tfile"
        say "  TEXT sha=$tsha chars=$chars (stored $(basename "$tfile"))"
        say "  BENCH_TG none (text arm)"
    fi

    # --- gates (first occurrence stops the campaign) ------------------------
    local bad=0
    [ "$rc" -eq 0 ] || { say "  !! rc=$rc"; bad=1; }
    [ "$att" -ge 1 ] || { say "  !! attestation count=$att"; bad=1; }
    [ "$mock" -eq 0 ] || { say "  !! MOCK launcher lines=$mock"; bad=1; }
    [ "$fault" -eq 0 ] || { say "  !! fault strings=$fault"; bad=1; }
    if [ "$kind" = bench ]; then
        grep -aq ' tg64 ' "$log" || { say "  !! no tg64 bench row"; bad=1; }
        [ -n "$lprerow" ] || { say "  !! no l_pre seg,ALL row"; bad=1; }
        { [ "$have_pass" -ge 1 ] && [ "$have_graph" -ge 1 ]; } || { say "  !! CSV missing pass/graph rows"; bad=1; }
    else
        if [ -z "${chars:-}" ] || [ "${chars:-0}" -eq 0 ]; then
            say "  !! empty generation (chars=${chars:-?}) -- not a result"; bad=1
        fi
    fi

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
    local fo="$OUT/${PFX}_text_PWT_off.$REV.txt"
    local fn="$OUT/${PFX}_text_PWT_words.$REV.txt"
    if [ ! -f "$fo" ] || [ ! -f "$fn" ]; then
        say "TEXTGATE pending (run PWT_off and PWT_words)"
        return 0
    fi
    local so sn
    so=$(sed -n 's/.* text_sha=\([^ ]*\).*/\1/p' "$fo" | tail -1)
    sn=$(sed -n 's/.* text_sha=\([^ ]*\).*/\1/p' "$fn" | tail -1)
    say "TEXTGATE PWT_off=$so PWT_words=$sn"
    if [ "$so" != "$sn" ]; then
        say "TEXTGATE DIFFER -- the word wait is not exact on this text"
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
    arm_knob "$_a" >/dev/null || die "unknown arm '$_a'"
    case " $ALL_ARMS " in *" $_a "*) ;; *) die "bench: '$_a' is not an arm" ;; esac
    NLOADS=$((NLOADS + 1))
done
[ "$NLOADS" -le 2 ] || die "$NLOADS model loads in ONE container invocation (<= 2); split the list."

init_tree
[ -f "$M27" ] || die "$M27 missing (the 27B lives in the MME tree, mounted rx)"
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
