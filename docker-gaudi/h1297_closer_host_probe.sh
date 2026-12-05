#!/bin/bash
# h1297 -- the host-page word-wait A/B: does GGML_GAUDI_MAILBOX_HOST=1 (poll one
# host-page dword with a plain CPU load instead of a D2H copy CS per poll) close
# the word-wait regression h1294 measured?  ZERO build, ZERO sync.
# AUTHORING: this file builds nothing and runs nothing on its own; it is copied
# to the card under ~/gaudi-device/run_logs/gaudi/h1297/ and run INSIDE the
# device container (the profiling tree is mounted read-only at
# /mnt/build_gaudi_prof; the 27B model stays in the MME lane's tree, mounted
# read-only at /mnt/build_gaudi).  It writes only under $RUN_LOG_PATH/gaudi.
#
#   bench <arm>[,<arm>...]   <= 2 model loads per container invocation, one
#                            process per arm, never two at once.
#
# Bench arms (llama-bench -m $M27 -p 0 -n 64 -r 3 -ngl 99 -lm dio, profiling):
#   CH_off    PASS_CACHE=1 + PROFILE, LAUNCH_TIMING, LPRE_SPLIT
#             (the control: h1294's PR_prof configuration, re-measured in
#             session; the number to beat is 59.396 ms/token, tg64 16.60 +-0.10)
#   CH_host   the same four + BATCH_WAIT=words + PASS_CACHE_WORDS=1
#             + MAILBOX_HOST=1             (the host-page dword poll)
#   CH_words  the same four + BATCH_WAIT=words + PASS_CACHE_WORDS=1
#             (h1294's losing arm at 71.447 ms/token; it is here so a null
#             CH_host result cannot be a build that silently lacks the word wait)
# Text arms (llama-cli -c 512 -p 'The capital of France is' -n 16 --ignore-eos
#            -ngl 99 --temp 0 -st -v, NO profiling knobs):
#   CHT_off   PASS_CACHE=1
#   CHT_host  PASS_CACHE=1 BATCH_WAIT=words PASS_CACHE_WORDS=1 MAILBOX_HOST=1
# No arm carries BATCH_WAIT_TRACE (it printed ~8,750 lines/token and cost
# 7.6 ms/token in h1292), OP_TRACE, Q8_TRACE or PERF_LOGGER.
#
# Base env (as h1294): KERNEL_PATH=$TREE/kernels REQUIRE_LUTS=1 LAUNCH=hlthunk.
#
# Gates, checked at the first occurrence with NO retry and NO next arm: rc 0;
# one `[gaudi-device] hlthunk launcher: card` attestation per load; zero
# `MOCK launcher`; zero hard-fault strings (h1291's regex); a ` tg64 ` bench
# row (a bench arm that does not produce one STOPS the campaign with an explicit
# message); a `pass` and a `graph` row in the profile CSV; an l_pre `seg,ALL`
# row; non-empty generated text on each text arm; and, once both text arms have
# run, CHT_off and CHT_host generated text identical (h1293's validated extract).
# ENGAGEMENT (bench and host arms): CH_words must show BATCH_WAIT=words, >=1
# `[gaudi-h667-words]` line and zero `keeping the CS wait` (h1294's word wait).
# CH_host and CHT_host must show BATCH_WAIT=words, MAILBOX_HOST=1 in
# `[gaudi-knobs]`, zero `keeping the CS wait` and zero host-page miss lines.  The
# host path replaces the old [gaudi-h667-words] line, so that line is recorded
# but not required there; the host-page exit summary is required on CH_host.
# The exit summary is printed only when launch timing is on, and a text arm runs
# without it, so CHT_host is gated on the `MAILBOX_HOST ready` line instead.
# (h1297: CHT_host stopped on the summary gate for exactly that reason; its
# engagement was proven by the ready line, the knobs and zero miss lines.)
# The blocking controls (CH_off/CHT_off) must show zero word-wait lines.
#
# The launcher's exit summary line is the teardown report of the host-page wait
# (passes / hits / fallbacks / polls).  Its exact tag belongs to the closer who
# writes the knob; this driver does not pin a string the tree does not carry yet
# -- it matches a mailbox/host-page/host-wait tag or a `passes`/`polls`/`fallbacks`
# counter line that carries at least three of the four counters (mb_summary below).
# The line is recorded per arm as MB_SUMMARY and gated on the host arms.
#
# Engagement evidence (recorded per arm, NOT all gated): the [gaudi-knobs] values
# of PASS_CACHE / BATCH_WAIT / PASS_CACHE_WORDS / MAILBOX_HOST; the count of
# `[gaudi-h667-words]` lines; the count of `keeping the CS wait` lines; the last
# `L10 census:` line and the last `L10 pass cache FINAL` line (the hits are what
# prove a cache hit under the word wait; use OP_TRACE=OFF arms only); and the
# last `S20:` line.
#
# Test seam: H1297_TREE, H1297_MODEL, H1297_OUT, H1297_NOLUT.
set -u

PFX=h1297
TREE="${H1297_TREE:-/mnt/build_gaudi_prof}"
M27="${H1297_MODEL:-/mnt/build_gaudi/models/Qwen3.8-27B-q4.gguf}"
PROMPT="The capital of France is"
BENCH_ARGS='-p 0 -n 64 -r 3 -ngl 99 -lm dio'
CLI_ARGS=(-c 512 -p "$PROMPT" -n 16 --ignore-eos -ngl 99 --temp 0 -st -v)
HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|no usable device|device reset|repack: reading the weight back failed|upload failed|submit_at: ioctl failed|staging_upload submit rejected|Device or resource busy|hlthunk_device_memory_alloc failed|needs a TPC LUT payload|std::bad_alloc|Segmentation fault|Aborted \(core'
ALL_ARMS='CH_off CH_host CH_words CHT_off CHT_host'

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
# be "(unset)"/"(empty)"); empty if the line/name is absent.
knob_val() {   # <log> <NAME>
    grep -a -o "$2=[^ ]*" "$1" 2>/dev/null | tail -1
}

# h1297's host-page exit summary.  The tag is the closer's; match the words any
# such line must carry rather than a string this tree does not have yet.  A line
# qualifies if it names the mailbox / host page / host wait (or a passes/polls/
# fallbacks counter) AND carries at least THREE of passes, hits, fallbacks,
# polls.  That rejects the two near-misses: `[gaudi-h667-words] ... N polls`
# (one counter) and `L10 pass cache FINAL: H hits ...` (pass + hits = two).
MB_TAG_RE='mailbox|host[ -]?page|host[ -]?wait|h667-host|h1297'
mb_summary() { # <log> -> the last matching summary line, or empty
    grep -aEi "$MB_TAG_RE|passes|polls|fallbacks|hits" "$1" 2>/dev/null \
      | awk '{ n = tolower($0); c = 0;
               if (n ~ /pass/)     c++;
               if (n ~ /hit/)      c++;
               if (n ~ /fallback/) c++;
               if (n ~ /poll/)     c++;
               if (c >= 3) last = $0 }
             END { if (last != "") print last }'
}

# The exact knob diff for an arm.  Every bench/text arm carries PASS_CACHE=1.
# The word-wait arms add BATCH_WAIT=words and the PASS_CACHE_WORDS seam; the
# host arms add MAILBOX_HOST=1.  The text arms carry no profiling knobs.
arm_knob() {
    case "$1" in
        CH_off)   printf '%s\n' 'GGML_GAUDI_PASS_CACHE=1' ;;
        CH_words) printf '%s\n' 'GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_BATCH_WAIT=words GGML_GAUDI_PASS_CACHE_WORDS=1' ;;
        CH_host)  printf '%s\n' 'GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_BATCH_WAIT=words GGML_GAUDI_PASS_CACHE_WORDS=1 GGML_GAUDI_MAILBOX_HOST=1' ;;
        CHT_off)  printf '%s\n' 'GGML_GAUDI_PASS_CACHE=1' ;;
        CHT_host) printf '%s\n' 'GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_BATCH_WAIT=words GGML_GAUDI_PASS_CACHE_WORDS=1 GGML_GAUDI_MAILBOX_HOST=1' ;;
        *) return 1 ;;
    esac
}
is_prof_arm() { case "$1" in CH_off|CH_host|CH_words) return 0 ;; *) return 1 ;; esac; }
is_text_arm() { case "$1" in CHT_off|CHT_host) return 0 ;; *) return 1 ;; esac; }

lut_gate() {   # <kernels dir>
    [ "${H1297_NOLUT:-0}" = 1 ] && return 0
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
    OUT="${H1297_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi}"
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
    # the four engagement knobs, named individually
    say "  ENG_KNOBS PASS_CACHE=$(knob_val "$log" GGML_GAUDI_PASS_CACHE)"
    say "            BATCH_WAIT=$(knob_val "$log" GGML_GAUDI_BATCH_WAIT)"
    say "            PASS_CACHE_WORDS=$(knob_val "$log" GGML_GAUDI_PASS_CACHE_WORDS)"
    say "            MAILBOX_HOST=$(knob_val "$log" GGML_GAUDI_MAILBOX_HOST)"

    # --- engagement evidence (gated only where the arm enables the feature) --
    local wordpass fallback hostmiss mbsum
    wordpass=$(grep -a -c '\[gaudi-h667-words\]' "$log" 2>/dev/null) || wordpass=0
    fallback=$(grep -a -c 'keeping the CS wait' "$log" 2>/dev/null) || fallback=0
    # the host-page wait's own miss line (one per pass that fell back to the
    # copy read); the exit summary counts the same events
    hostmiss=$(grep -a -c 'mailbox host wait missed' "$log" 2>/dev/null) || hostmiss=0
    mbsum="$(mb_summary "$log")"
    say "  ENG_WORDS word_pass_lines=$wordpass fallback_lines=$fallback host_miss_lines=$hostmiss"
    say "  MB_SUMMARY ${mbsum:-NONE}"
    say "  CENSUS $(last_line "$log" 'L10 census:')"
    say "  PCFINAL $(last_line "$log" 'L10 pass cache FINAL')"
    say "  S20 $(last_line "$log" '--- S20:')"

    lprerow=''
    if is_prof_arm "$a"; then
        lprerow="$(grep -a '^seg,ALL,' "$lpre" 2>/dev/null | tail -1)"
        say "  LPRE $(basename "$lpre"): ${lprerow:-MISSING}"
        local opn=0 have_pass=0 have_graph=0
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
        if ! grep -aq ' tg64 ' "$log"; then
            say "  !! STOP: arm $a produced NO tg64 bench row -- the campaign does NOT continue"
            bad=1
        fi
        [ -n "$lprerow" ] || { say "  !! no l_pre seg,ALL row"; bad=1; }
        { [ "${have_pass:-0}" -ge 1 ] && [ "${have_graph:-0}" -ge 1 ]; } || { say "  !! CSV missing pass/graph rows"; bad=1; }
    else
        if [ -z "${chars:-}" ] || [ "${chars:-0}" -eq 0 ]; then
            say "  !! empty generation (chars=${chars:-?}) -- not a result"; bad=1
        fi
    fi

    # engagement: the A/B is only a result if the arm ran the wait it names
    case "$a" in
        CH_words)
            knob_val "$log" GGML_GAUDI_BATCH_WAIT | grep -q '=words$' \
                || { say "  !! ENGAGEMENT: BATCH_WAIT is not words"; bad=1; }
            [ "$wordpass" -ge 1 ] \
                || { say "  !! ENGAGEMENT: no [gaudi-h667-words] line -- word wait did NOT run"; bad=1; }
            [ "$fallback" -eq 0 ] \
                || { say "  !! ENGAGEMENT: fallback line present"; bad=1; }
            ;;
        CH_host)
            knob_val "$log" GGML_GAUDI_BATCH_WAIT | grep -q '=words$' \
                || { say "  !! ENGAGEMENT: BATCH_WAIT is not words"; bad=1; }
            [ "$(knob_val "$log" GGML_GAUDI_MAILBOX_HOST)" = "GGML_GAUDI_MAILBOX_HOST=1" ] \
                || { say "  !! ENGAGEMENT: MAILBOX_HOST is not 1 in [gaudi-knobs]"; bad=1; }
            # the old [gaudi-h667-words] line is h1294's; the host path may
            # replace it with its own summary, so the summary (above) is the
            # host engagement proof and word_pass_lines is only recorded.
            [ "$fallback" -eq 0 ] \
                || { say "  !! ENGAGEMENT: fallback line present"; bad=1; }
            [ "$hostmiss" -eq 0 ] \
                || { say "  !! ENGAGEMENT: $hostmiss host-page wait miss lines -- the poll did NOT hold"; bad=1; }
            [ -n "$mbsum" ] \
                || { say "  !! ENGAGEMENT: no host-page exit summary line"; bad=1; }
            ;;
        CHT_host)
            [ "$(knob_val "$log" GGML_GAUDI_BATCH_WAIT)" = "GGML_GAUDI_BATCH_WAIT=words" ] \
                || { say "  !! ENGAGEMENT: BATCH_WAIT is not words"; bad=1; }
            [ "$(knob_val "$log" GGML_GAUDI_MAILBOX_HOST)" = "GGML_GAUDI_MAILBOX_HOST=1" ] \
                || { say "  !! ENGAGEMENT: MAILBOX_HOST is not 1 in [gaudi-knobs]"; bad=1; }
            [ "$fallback" -eq 0 ] \
                || { say "  !! ENGAGEMENT: fallback line present"; bad=1; }
            [ "$hostmiss" -eq 0 ] \
                || { say "  !! ENGAGEMENT: $hostmiss host-page wait miss lines -- the poll did NOT hold"; bad=1; }
            [ -n "$mbsum" ] || grep -aq 'MAILBOX_HOST ready' "$log" \
                || { say "  !! ENGAGEMENT: no host-page exit summary and no MAILBOX_HOST ready line"; bad=1; }
            ;;
        CH_off|CHT_off)
            [ "$wordpass" -eq 0 ] \
                || { say "  !! CONTROL: [gaudi-h667-words] lines on the blocking arm"; bad=1; }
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
    local fo="$OUT/${PFX}_text_CHT_off.$REV.txt"
    local fn="$OUT/${PFX}_text_CHT_host.$REV.txt"
    if [ ! -f "$fo" ] || [ ! -f "$fn" ]; then
        say "TEXTGATE pending (run CHT_off and CHT_host)"
        return 0
    fi
    local so sn
    so=$(sed -n 's/.* text_sha=\([^ ]*\).*/\1/p' "$fo" | tail -1)
    sn=$(sed -n 's/.* text_sha=\([^ ]*\).*/\1/p' "$fn" | tail -1)
    say "TEXTGATE CHT_off=$so CHT_host=$sn"
    if [ "$so" != "$sn" ]; then
        say "TEXTGATE DIFFER -- the host-page wait is not exact on this text"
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
