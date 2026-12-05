#!/bin/bash
# h1302 -- CONFIRM the default flip: the launcher's word wait is now the DEFAULT.
# The flip makes three knobs take their ON value with NOTHING set:
#   GGML_GAUDI_BATCH_WAIT=words GGML_GAUDI_PASS_CACHE_WORDS=1
#   GGML_GAUDI_MAILBOX_HOST=1
# The OLD product behaviour is now reached only by turning the three OFF
# explicitly (any BATCH_WAIT value other than `words` keeps the blocking CS
# wait):
#   GGML_GAUDI_BATCH_WAIT=cs GGML_GAUDI_PASS_CACHE_WORDS=0
#   GGML_GAUDI_MAILBOX_HOST=0
# This gate runs on the RELEASE tree (the product configuration) with NO
# profiling and NO timing knobs.  ZERO build, ZERO sync.
# AUTHORING: this file builds nothing and runs nothing on its own; it is copied
# to the card and run INSIDE the device container (the release tree is mounted
# read-only at /mnt/build_gaudi; the 27B lives in its models/ dir).  It writes
# only under $RUN_LOG_PATH/gaudi.
#
#   bench <arm>[,<arm>...]   <= 2 model loads per container invocation.
#   compare                  read the four bench logs of this rev and print the
#                            two-rep A/B + the L10 census per arm (no model load;
#                            record only).
#
# BASE_ENV for EVERY arm (the product configuration, exactly h1299/h1293):
#   KERNEL_PATH=$TREE/kernels REQUIRE_LUTS=1 LAUNCH=hlthunk PASS_CACHE=1
# PASS_CACHE=1 is the shipped default (docker-compose-run.yml: ${...-1}); the
# source default is OFF, so the product config MUST set it.  "flagless" below
# means flagless for the THREE CANDIDATE knobs, not for the product base.
#
# Bench arms -- llama-bench -m $M27 -p 512 -n 16,64,256 -r 3 -ngl 99 -lm dio.
# ONE process = ONE model load that emits pp512 + tg16 + tg64 + tg256 (llama-
# bench -p/-n build independent pp-only and tg-only tests in one load; the
# tg tests are at n_prompt=0).  Each arm is run in TWO processes (two reps),
# interleaved so a drift between processes cannot be read as an effect:
#   F_default     rep 1, UNDER TEST: BASE_ENV only        (the new default)
#   F_legacy      rep 1, control:    BASE_ENV + three off (the old product)
#   F_default_r2  rep 2, under test: BASE_ENV only
#   F_legacy_r2   rep 2, control:    BASE_ENV + three off
# Invocation plan (interleaved, two loads each):
#   h1302 bench F_default,F_legacy          # rep 1: F_default then F_legacy
#   h1302 bench F_default_r2,F_legacy_r2    # rep 2: F_default then F_legacy
# Flattened over time the process order is F_default, F_legacy, F_default,
# F_legacy.
#
# Text arms -- llama-cli -c 512 -p 'The capital of France is' -n 16 --ignore-eos
#             -ngl 99 --temp 0 -st -v  (same prompt as h1299, no profiling):
#   FT_default  BASE_ENV only
#   FT_legacy   BASE_ENV + three off
#   h1302 bench FT_default,FT_legacy        # one invocation, two loads
#
# GATES (checked at the first occurrence, NO retry, NO next arm):
#   every arm: rc 0; zero `MOCK launcher`; zero hard-fault strings (h1291
#   regex); and, if the tree prints it, the build rev is recorded (attestation
#   recorded, NOT gated -- the release tree may not print one).
#   bench arm: a pp512, a tg16, a tg64 AND a tg256 row are present.
#   text arm: non-empty generated text.
#   F_default / F_default_r2 / FT_default (engagement -- the arm only proves the
#   flip if it ran the new default): zero `mailbox host wait missed`; zero
#   `keeping the CS wait`; the `[gaudi-knobs]` line shows BATCH_WAIT,
#   PASS_CACHE_WORDS and MAILBOX_HOST as unset or empty (either spelling
#   accepted); and, on the TEXT arm only, a `MAILBOX_HOST ready` launcher line.
#   llama-bench has no -v and prints no launcher INFO, so a bench arm cannot
#   show that line (h1297's CH_host log has none) and is not gated on it.
#   F_legacy / F_legacy_r2 / FT_legacy (control): zero `[gaudi-h667-words]`
#   lines and zero `mailbox host wait missed` lines.
#   once both text arms have run: FT_default and FT_legacy generated text
#   compared and reported IDENTICAL or DIFFER (DIFFER stops the campaign).
# NOT gated: the launcher's `mailbox host: ... hits ... fallbacks ... polls`
# exit summary -- it prints only when launch timing is on, and the release tree
# runs without it.  It is RECORDED per arm if it appears (mb_summary below).
# Also NOT gated: the attestation line (recorded) and the exact L10 submitted-
# chunk count (recorded; see below).
#
# Engagement evidence recorded per arm (not all gated): the [gaudi-knobs] values
# of PASS_CACHE / BATCH_WAIT / PASS_CACHE_WORDS / MAILBOX_HOST; the count of
# `[gaudi-h667-words]` lines; `keeping the CS wait`; `mailbox host wait missed`;
# the `MAILBOX_HOST ready` line; the exit summary; the last `L10 census:` and
# `L10 pass cache FINAL` lines.  With the closer (h1297) the default arm's
# submitted-chunk count is about 2 per flush higher than the legacy arm's -- that
# difference is the bench-arm engagement evidence; `compare` prints it and does
# NOT gate on an exact number.
#
# Test seam: H1302_TREE, H1302_MODEL, H1302_OUT, H1302_NOLUT.
set -u

PFX=h1302
TREE="${H1302_TREE:-/mnt/build_gaudi}"
M27="${H1302_MODEL:-/mnt/build_gaudi/models/Qwen3.8-27B-q4.gguf}"
PROMPT="The capital of France is"
BENCH_ARGS='-p 512 -n 16,64,256 -r 3 -ngl 99 -lm dio'
CLI_ARGS=(-c 512 -p "$PROMPT" -n 16 --ignore-eos -ngl 99 --temp 0 -st -v)
HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|no usable device|device reset|repack: reading the weight back failed|upload failed|submit_at: ioctl failed|staging_upload submit rejected|Device or resource busy|hlthunk_device_memory_alloc failed|needs a TPC LUT payload|std::bad_alloc|Segmentation fault|Aborted \(core'
ALL_ARMS='F_default F_legacy F_default_r2 F_legacy_r2 FT_default FT_legacy'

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
    echo "       $0 compare                 (two-rep A/B + census from this rev's bench logs)"
    echo "campaign (interleaved, two loads each):"
    echo "  $0 bench F_default,F_legacy"
    echo "  $0 bench F_default_r2,F_legacy_r2"
    echo "  $0 bench FT_default,FT_legacy"
    echo "  $0 compare"
}

die() { echo "$PFX: $*" >&2; exit 1; }
md5of() { md5sum "$1" 2>/dev/null | awk '{print $1}'; }
last_line() { grep -a -F -- "$2" "$1" | tail -1; }
# pull one knob's value out of the [gaudi-knobs] line: "NAME=value" (value may
# be "(unset)"/"(empty)"); empty if the line/name is absent.
knob_val() {   # <log> <NAME>
    grep -a -o "$2=[^ ]*" "$1" 2>/dev/null | tail -1
}
# True when the [gaudi-knobs] line shows <NAME> with NO value: "(unset)",
# "(empty)" or a bare "NAME=".  The exact spelling is not pinned.
knob_off_or_unset() {   # <log> <NAME>
    local kv v
    kv="$(knob_val "$1" "$2")"
    [ -n "$kv" ] || return 1
    v="${kv#*=}"
    case "$v" in
        '(unset)'|'(empty)'|'') return 0 ;;
        *) return 1 ;;
    esac
}

# the launcher's teardown report of the word wait (passes / hits / fallbacks /
# polls).  It prints ONLY with launch timing on, which the release tree does not
# run, so this is recorded and NOT gated.  The tag is matched by the counters it
# must carry (>= 3 of passes/hits/fallbacks/polls) rather than a pinned string.
MB_TAG_RE='mailbox|host[ -]?page|host[ -]?wait|h667-host|h1302'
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

# The exact knob diff for an arm (on top of BASE_ENV).  F_default carries NO
# candidate knob (the flip must engage on nothing set).  F_legacy turns the
# three OFF explicitly -- the old product behaviour.  rep 2 is the same arm
# under a distinct token so its log does not overwrite rep 1.
arm_knob() {
    case "$1" in
        F_default|F_default_r2|FT_default) : ;;
        F_legacy|F_legacy_r2|FT_legacy)
            printf '%s\n' 'GGML_GAUDI_BATCH_WAIT=cs GGML_GAUDI_PASS_CACHE_WORDS=0 GGML_GAUDI_MAILBOX_HOST=0' ;;
        *) return 1 ;;
    esac
}
arm_loads() { echo 1; }   # every arm is one process (one llama-bench or one llama-cli)
is_text_arm() { case "$1" in FT_*) return 0 ;; *) return 1 ;; esac; }
is_default_arm() { case "$1" in F_default|F_default_r2|FT_default) return 0 ;; *) return 1 ;; esac; }

lut_gate() {   # <kernels dir>
    [ "${H1302_NOLUT:-0}" = 1 ] && return 0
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
    OUT="${H1302_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi}"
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
# clean() + docker-gaudi/tools/cli_text_diff.py extract(), verbatim regexes
# (identical to h1299's text_sha).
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
    local a=$1 kind=bench rc=0
    is_text_arm "$a" && kind=text
    local log="$OUT/${PFX}_${a}.$REV.log"
    local out="$log.out" err="$log.err"
    N=$((N + 1))
    rm -f "$log" "$out" "$err"
    local knob; knob="$(arm_knob "$a")" || return 2
    local -a EXTRA=($knob)
    merge_env ${EXTRA[@]+"${EXTRA[@]}"}

    say ""
    say "== arm $a ($N, $kind): knob=[${knob:-none}] =="
    # the log carries the arm, the rev and the requested env up front
    { printf '# %s arm=%s rev=%s kind=%s\n# env: %s\n' \
          "$PFX" "$a" "$REV" "$kind" "${RUN_ENV[*]}"; } > "$log"

    if [ "$kind" = bench ]; then
        say "  CMD: env -u(all GGML_GAUDI_*) ${RUN_ENV[*]} ./llama-bench -m $M27 $BENCH_ARGS"
        env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
            ./llama-bench -m "$M27" $BENCH_ARGS >> "$log" 2>&1
        rc=$?
    else
        say "  CMD: env -u(all GGML_GAUDI_*) ${RUN_ENV[*]} ./llama-cli -m $M27 ${CLI_ARGS[*]}"
        env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
            ./llama-cli -m "$M27" "${CLI_ARGS[@]}" > "$out" 2> "$err" < /dev/null
        rc=$?
        cat "$out" >> "$log" 2>/dev/null || :
        if [ -s "$err" ]; then cat "$err" >> "$log"; fi
    fi

    local att mock fault knobs
    att=$(grep -aF -c '[gaudi-device] hlthunk launcher: card' "$log" 2>/dev/null) || att=0
    mock=$(grep -a -c 'MOCK launcher' "$log" 2>/dev/null) || mock=0
    fault=$(grep -aEc "$HARD_RE" "$log" 2>/dev/null) || fault=0
    knobs="$(last_line "$log" '[gaudi-knobs]')"

    say "  RUN rc=$rc log=$(basename "$log") bytes=$(stat -c %s "$log" 2>/dev/null || echo '?')"
    say "  BUILD $(grep -a -m1 -E '(^| )build: ' "$log" | sed 's/.*build: //')"
    say "  ATTEST count=$att (recorded, NOT gated) last=$(last_line "$log" 'hlthunk launcher: card')"
    say "  SCAN mock=$mock fault=$fault"
    say "  KNOBS $knobs"
    say "  ENG_KNOBS PASS_CACHE=$(knob_val "$log" GGML_GAUDI_PASS_CACHE)"
    say "            BATCH_WAIT=$(knob_val "$log" GGML_GAUDI_BATCH_WAIT)"
    say "            PASS_CACHE_WORDS=$(knob_val "$log" GGML_GAUDI_PASS_CACHE_WORDS)"
    say "            MAILBOX_HOST=$(knob_val "$log" GGML_GAUDI_MAILBOX_HOST)"

    # --- engagement evidence --------------------------------------------------
    local wordpass fallback hostmiss mbready mbsum census
    wordpass=$(grep -a -c '\[gaudi-h667-words\]' "$log" 2>/dev/null) || wordpass=0
    fallback=$(grep -a -c 'keeping the CS wait' "$log" 2>/dev/null) || fallback=0
    hostmiss=$(grep -a -c 'mailbox host wait missed' "$log" 2>/dev/null) || hostmiss=0
    mbready="$(last_line "$log" 'MAILBOX_HOST ready')"
    mbsum="$(mb_summary "$log")"
    census="$(last_line "$log" 'L10 census:')"
    say "  ENG_WORDS word_pass_lines=$wordpass fallback_lines=$fallback host_miss_lines=$hostmiss"
    say "  MAILBOX_READY ${mbready:-NONE}"
    say "  MB_SUMMARY ${mbsum:-NONE} (recorded, NOT gated)"
    say "  CENSUS ${census:-NONE} (recorded; default-vs-legacy printed by compare, NOT gated)"
    say "  PCFINAL $(last_line "$log" 'L10 pass cache FINAL')"

    # --- bench rows / text sha -----------------------------------------------
    local tsha='' chars='' tfile=''
    if [ "$kind" = bench ]; then
        local m
        for m in pp512 tg16 tg64 tg256; do
            say "  BENCH $m $(grep -a " $m " "$log" | tail -1)"
        done
    else
        read -r tsha chars <<< "$(text_sha "$out")"
        tfile="$OUT/${PFX}_text_${a}.$REV.txt"
        echo "arm=$a text_sha=$tsha chars=$chars rc=$rc rev=$REV" >> "$tfile"
        say "  TEXT sha=$tsha chars=$chars (stored $(basename "$tfile"))"
    fi

    # --- gates (first failure stops the campaign) ----------------------------
    local bad=0
    [ "$rc" -eq 0 ] || { say "  !! rc=$rc"; bad=1; }
    [ "$mock" -eq 0 ] || { say "  !! MOCK launcher lines=$mock"; bad=1; }
    [ "$fault" -eq 0 ] || { say "  !! fault strings=$fault"; bad=1; }

    if [ "$kind" = bench ]; then
        for m in pp512 tg16 tg64 tg256; do
            grep -aq " $m " "$log" || { say "  !! no $m bench row"; bad=1; }
        done
    else
        if [ -z "${chars:-}" ] || [ "${chars:-0}" -eq 0 ]; then
            say "  !! empty generation (chars=${chars:-?}) -- not a result"; bad=1
        fi
    fi

    if is_default_arm "$a"; then
        # The flip's engagement: on NOTHING set, the three knobs must read
        # unset/empty in [gaudi-knobs], the host poll must not miss, and the
        # launcher must not fall back to the CS wait.  ([gaudi-h667-words] is
        # recorded but not required: the closer's host path replaces it.)
        local k
        for k in GGML_GAUDI_BATCH_WAIT GGML_GAUDI_PASS_CACHE_WORDS GGML_GAUDI_MAILBOX_HOST; do
            knob_off_or_unset "$log" "$k" \
                || { say "  !! ENGAGEMENT: $k not unset/empty in [gaudi-knobs] ($(knob_val "$log" "$k"))"; bad=1; }
        done
        [ "$hostmiss" -eq 0 ] \
            || { say "  !! ENGAGEMENT: $hostmiss mailbox-host-wait-missed lines -- the poll did NOT hold"; bad=1; }
        [ "$fallback" -eq 0 ] \
            || { say "  !! ENGAGEMENT: $fallback keeping-the-CS-wait lines -- the default did NOT flip"; bad=1; }
        if [ "$kind" = text ]; then
            # llama-cli runs with -v, so the launcher's INFO lines are in the log.
            [ -n "$mbready" ] \
                || { say "  !! ENGAGEMENT: no launcher MAILBOX_HOST ready line"; bad=1; }
        else
            # llama-bench has no -v and prints no launcher INFO, so the ready line
            # cannot appear on a bench arm and is not gated on it.
            say "  (bench arm: the ready line is not printed by llama-bench and is not gated here)"
        fi
    else
        # Legacy control: the blocking CS wait; nothing word-wait may run.
        [ "$wordpass" -eq 0 ] \
            || { say "  !! CONTROL: $wordpass [gaudi-h667-words] lines on the legacy arm"; bad=1; }
        [ "$hostmiss" -eq 0 ] \
            || { say "  !! CONTROL: $hostmiss mailbox-host-wait-missed lines on the legacy arm"; bad=1; }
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
    local fo="$OUT/${PFX}_text_FT_default.$REV.txt"
    local fn="$OUT/${PFX}_text_FT_legacy.$REV.txt"
    if [ ! -f "$fo" ] || [ ! -f "$fn" ]; then
        say "TEXTGATE pending (run FT_default and FT_legacy)"
        return 0
    fi
    local so sn
    so=$(sed -n 's/.* text_sha=\([^ ]*\).*/\1/p' "$fo" | tail -1)
    sn=$(sed -n 's/.* text_sha=\([^ ]*\).*/\1/p' "$fn" | tail -1)
    say "TEXTGATE FT_default=$so FT_legacy=$sn"
    if [ "$so" != "$sn" ]; then
        say "TEXTGATE DIFFER -- the default word wait is not exact on this text"
        return 1
    fi
    say "TEXTGATE IDENTICAL"
    return 0
}

# avg t/s for one test row ("| ... | tg64 | 17.13 +- 0.14 |"); empty if absent.
# Split on '|', find the field equal to the test name, take the first token of
# the NEXT field (the t/s column) -- avoids matching a size/params number and
# avoids a literal multibyte '+-' in the regex.
row_ts() { # <log> <test>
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
mean2() { awk -v a="$1" -v b="$2" 'BEGIN{ if(a!=""&&b!="") printf "%.3f",(a+b)/2; else print "-" }'; }

# submitted-chunk count from the last L10 census line.  The release line's own
# format is not pinned: take the number right after the word `submitted`.
# Empty when the line or the number is absent (compare then prints n/a).
census_chunks() { # <log>
    local l; l="$(last_line "$1" 'L10 census:')"
    [ -n "$l" ] || return 0
    printf '%s\n' "$l" | sed -n 's/.*submitted[^0-9]*\([0-9][0-9]*\).*/\1/p' | tail -1
}

# Two-rep A/B + the census per bench arm (record only; no model load).
compare() {
    local a miss=''
    for a in F_default F_legacy F_default_r2 F_legacy_r2; do
        [ -f "$OUT/${PFX}_${a}.$REV.log" ] || miss="$miss $a"
    done
    if [ -n "$miss" ]; then
        say "COMPARE pending: missing bench logs for$miss"
        return 0
    fi
    say "COMPARE rev=$REV (two reps per arm; higher t_s is faster)"
    local m d1 d2 l1 l2 dm lm d
    for m in pp512 tg16 tg64 tg256; do
        d1=$(row_ts "$OUT/${PFX}_F_default.$REV.log" "$m")
        d2=$(row_ts "$OUT/${PFX}_F_default_r2.$REV.log" "$m")
        l1=$(row_ts "$OUT/${PFX}_F_legacy.$REV.log" "$m")
        l2=$(row_ts "$OUT/${PFX}_F_legacy_r2.$REV.log" "$m")
        dm=$(mean2 "$d1" "$d2"); lm=$(mean2 "$l1" "$l2")
        d=$(awk -v o="$lm" -v h="$dm" 'BEGIN{ if(o!="-"&&h!="-"&&o+0>0) printf "%+.2f%%",100*(h-o)/o; else print "n/a" }')
        say "  $m legacy=${lm} (${l1:-?}/${l2:-?}) default=${dm} (${d1:-?}/${d2:-?}) default-vs-legacy=${d}"
    done
    say "  (ms/token = 1000/t_s)"
    # census: the bench-arm engagement evidence.  With the closer the default
    # arm submits about 2 more chunks per flush than the legacy arm.  Printed,
    # NOT gated on an exact number.
    say "CENSUS last 'L10 census:' line per bench arm:"
    for a in F_default F_legacy F_default_r2 F_legacy_r2; do
        say "  $a: $(last_line "$OUT/${PFX}_${a}.$REV.log" 'L10 census:')"
    done
    local c1 c2 k1 k2 x1 x2 dl1 dl2
    c1=$(census_chunks "$OUT/${PFX}_F_default.$REV.log")
    k1=$(census_chunks "$OUT/${PFX}_F_legacy.$REV.log")
    c2=$(census_chunks "$OUT/${PFX}_F_default_r2.$REV.log")
    k2=$(census_chunks "$OUT/${PFX}_F_legacy_r2.$REV.log")
    dl1=$(awk -v a="$c1" -v b="$k1" 'BEGIN{ if(a!=""&&b!="") printf "%+d",a-b; else print "n/a" }')
    dl2=$(awk -v a="$c2" -v b="$k2" 'BEGIN{ if(a!=""&&b!="") printf "%+d",a-b; else print "n/a" }')
    say "CENSUS submitted-chunks default-legacy: rep1=$dl1 rep2=$dl2 (expected about +2 per flush; NOT gated)"
    return 0
}

# ---------------------------------------------------------------------------
CMD="${1:-}"
ARMS="${2:-}"
case "$CMD" in
    bench|compare) ;;
    ''|help|-h|--help) usage; exit 2 ;;
    *) echo "$PFX: unknown subcommand '$CMD'" >&2; usage; exit 2 ;;
esac

if [ "$CMD" = bench ]; then
    [ -n "$ARMS" ] || { echo "$PFX: need an arm list" >&2; usage; exit 2; }
    NLOADS=0
    for _a in ${ARMS//,/ }; do
        arm_knob "$_a" >/dev/null || die "unknown arm '$_a'"
        case " $ALL_ARMS " in *" $_a "*) ;; *) die "bench: '$_a' is not an arm" ;; esac
        NLOADS=$((NLOADS + $(arm_loads "$_a")))
    done
    [ "$NLOADS" -le 2 ] || die "$NLOADS model loads in ONE container invocation (<= 2); split the list."
fi

init_tree
if [ "$CMD" = compare ]; then
    compare || exit 3
    say "[$PFX compare] DONE"
    exit 0
fi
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
