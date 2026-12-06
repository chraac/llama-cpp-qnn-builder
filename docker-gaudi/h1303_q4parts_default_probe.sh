#!/bin/bash
# h1303 -- GATE the Q4_0 blk128 decode-GEMV default: the launcher now gives the
# Q4_0 blk128 decode GEMV 24 partitions by DEFAULT.  The hint returns 24 when
# GGML_GAUDI_Q4_DECODE_PARTS is unset; an explicit 0 restores the old per-graph
# policy.  This gate measures the DEFAULT itself on TWO RELEASE TREES, both run
# FLAGLESS (the candidate knob is NEVER set):
#   OLD -- the launcher BEFORE the change (the hint's default was 0)
#   NEW -- the launcher WITH the hint's default at 24
# Both trees are built from the same backend apart from that one default, and
# both have the word wait as the default.  ZERO build, ZERO sync.
# AUTHORING: this file builds nothing and runs nothing on its own; it is copied
# to the card and run INSIDE the device container.  BOTH release trees must be
# mounted READ-ONLY in the SAME container invocation.  The stock run compose
# mounts only ../build_gaudi at /mnt/build_gaudi; the SECOND tree needs one
# added mount (see the campaign note at the bottom).  It writes only under
# $RUN_LOG_PATH/gaudi.
#
#   bench <arm>[,<arm>...]   <= 2 model loads per container invocation.
#   compare                  read the four bench logs of this rev pair and print
#                            the two-rep OLD-vs-NEW A/B + the L10 census per arm
#                            + the NEW-minus-OLD submitted-chunk delta (no model
#                            load; record only).
#
# BASE_ENV for EVERY arm (the product configuration, the same base as h1302):
#   KERNEL_PATH=$TREE/kernels REQUIRE_LUTS=1 LAUNCH=hlthunk PASS_CACHE=1
# PASS_CACHE=1 is the shipped default (docker-compose-run.yml: ${...-1}); the
# source default is OFF, so the product config MUST set it.  "flagless" means
# flagless for the CANDIDATE knob (GGML_GAUDI_Q4_DECODE_PARTS is NEVER set), not
# for the product base.  LD_LIBRARY_PATH points at the arm's own tree first.
#
# Bench arms -- llama-bench -m $M27 -p 512 -n 16,64,256 -r 3 -ngl 99 -lm dio.
# ONE process = ONE model load that emits pp512 + tg16 + tg64 + tg256.  Each arm
# is run in TWO processes (two reps), interleaved so process drift cannot read
# as an effect:
#   OLD      rep 1, tree OLD, BASE_ENV only (flagless)
#   NEW      rep 1, tree NEW, BASE_ENV only (flagless)
#   OLD_r2   rep 2, tree OLD, BASE_ENV only (flagless)
#   NEW_r2   rep 2, tree NEW, BASE_ENV only (flagless)
# Invocation plan (interleaved, two loads each):
#   h1303 bench OLD,NEW            # rep 1: OLD then NEW
#   h1303 bench OLD_r2,NEW_r2      # rep 2: OLD then NEW
# Flattened over time the process order is OLD, NEW, OLD, NEW.
#
# Text arms -- llama-cli -c 512 -p 'The capital of France is' -n 16 --ignore-eos
#             -ngl 99 --temp 0 -st -v  (same prompt as h1302, no profiling):
#   TOLD   tree OLD, BASE_ENV only (flagless)
#   TNEW   tree NEW, BASE_ENV only (flagless)
#   h1303 bench TOLD,TNEW          # one invocation, two loads
#
# GATES (checked at the first occurrence, NO retry, NO next arm):
#   every arm: rc 0; zero `MOCK launcher`; zero hard-fault strings (h1291
#   regex); and, if the tree prints it, the build rev is recorded (attestation
#   recorded, NOT gated -- the release tree may not print one).
#   every arm: FLAGLESS GGML_GAUDI_Q4_DECODE_PARTS -- the knob is NEVER set and
#   is unset from the child env (`env -u GGML_GAUDI_Q4_DECODE_PARTS`).  If the
#   knob is named in [gaudi-knobs] it MUST read (unset)/(empty); any real value
#   fails.  It is normally ABSENT from that line: the line resolves only the
#   knobs READ during the FIRST graph (a prefill), and the hint is read only on
#   the n_tok == 1 GEMV, so absence is consistent with flagless (confirmed in
#   the h1302 release logs).  ABSENT and (unset)/(empty) both pass.
#   every arm: zero `mailbox host wait missed` lines and zero `keeping the CS
#   wait` lines (the word wait is the default on BOTH trees).
#   bench arm: a pp512, a tg16, a tg64 AND a tg256 row are present.
#   text arm: non-empty generated text; AND the launcher's hint line is present
#   and reads `Q4 decode GEMV parts hint = 0` on TOLD and `... = 24` on TNEW.
#   (llama-bench has no -v and prints no launcher INFO, so a bench arm cannot
#   show that line; a bench arm is NOT gated on it.)
#   once both text arms have run: TOLD and TNEW generated text compared and
#   reported IDENTICAL or DIFFER.  DIFFER is REPORTED only, NOT a fault: the
#   default widens the GEMV fan-out, which can shift the reduction order.
# NOT gated: the attestation line (recorded); the exact L10 submitted-chunk
# count (recorded; the NEW-minus-OLD delta is printed by `compare`).
#
# Engagement evidence recorded per arm (not all gated): the [gaudi-knobs] Q4
# parts status; the hint line; the count of `[gaudi-h667-words]` lines;
# `keeping the CS wait`; `mailbox host wait missed`; the attestation; the build
# rev; the last `L10 census:` and `L10 pass cache FINAL` lines.
#
# Test seam: H1303_TREE_OLD, H1303_TREE_NEW, H1303_MODEL, H1303_OUT,
#            H1303_NOLUT.
set -u

PFX=h1303
TREE_OLD="${H1303_TREE_OLD:-/mnt/build_gaudi}"
TREE_NEW="${H1303_TREE_NEW:-/mnt/build_gaudi_new}"
PROMPT="The capital of France is"
BENCH_ARGS='-p 512 -n 16,64,256 -r 3 -ngl 99 -lm dio'
CLI_ARGS=(-c 512 -p "$PROMPT" -n 16 --ignore-eos -ngl 99 --temp 0 -st -v)
HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|no usable device|device reset|repack: reading the weight back failed|upload failed|submit_at: ioctl failed|staging_upload submit rejected|Device or resource busy|hlthunk_device_memory_alloc failed|needs a TPC LUT payload|std::bad_alloc|Segmentation fault|Aborted \(core'
ALL_ARMS='OLD NEW OLD_r2 NEW_r2 TOLD TNEW'

TREE_OLD_ABS=''
TREE_NEW_ABS=''
REV_OLD=''
REV_NEW=''
M27=''
OUT=''
SUMLOG=''
N=0
# arms that reached the END of the gate block (ok or fault). A bash expansion
# error inside run_arm aborts the function and the arm loop and then lets the
# script continue at top level with rc 0, so the DONE line counts this, not N.
ARMS_DONE=0
FAULTS=0
BASE_ENV=()
RUN_ENV=()
UNSET_ARGS=()

usage() {
    sed -n '2,/^set -u/p' "$0" | sed -n 's/^# \{0,1\}//p'
    echo
    echo "arms: $ALL_ARMS"
    echo "usage: $0 bench <arm[,arm...]>   (<= 2 model loads per invocation)"
    echo "       $0 compare                 (two-rep OLD-vs-NEW + census from this rev pair's logs)"
    echo "campaign (interleaved, two loads each):"
    echo "  $0 bench OLD,NEW"
    echo "  $0 bench OLD_r2,NEW_r2"
    echo "  $0 bench TOLD,TNEW"
    echo "  $0 compare"
    echo "second-tree mount (read-only, SAME container invocation). Either add to"
    echo "the gaudi-run service's volumes, beside ../build_gaudi:"
    echo "  - ../build_gaudi_new:/mnt/build_gaudi_new:rx"
    echo "or pass it at run time:"
    echo "  docker compose -f docker-compose-run.yml run --rm \\"
    echo "    -v \"\$PWD/../build_gaudi_new:/mnt/build_gaudi_new:rx\" gaudi-run \\"
    echo "    bash /mnt/h1303_q4parts_default_probe.sh bench OLD,NEW"
    echo "the OLD tree and the 27B (models/Qwen3.8-27B-q4.gguf) stay at /mnt/build_gaudi."
}

die() { echo "$PFX: $*" >&2; exit 1; }
md5of() { md5sum "$1" 2>/dev/null | awk '{print $1}'; }
last_line() { grep -a -F -- "$2" "$1" | tail -1; }
# pull one knob's value out of the [gaudi-knobs] line: "NAME=value" (value may
# be "(unset)"/"(empty)"); empty if the line/name is absent.
knob_val() {   # <log> <NAME>
    grep -a -o "$2=[^ ]*" "$1" 2>/dev/null | tail -1
}

arm_tree() {
    case "$1" in
        OLD|OLD_r2|TOLD) echo old ;;
        NEW|NEW_r2|TNEW) echo new ;;
        *) return 1 ;;
    esac
}
arm_abs() {
    case "$(arm_tree "$1")" in
        old) echo "$TREE_OLD_ABS" ;;
        new) echo "$TREE_NEW_ABS" ;;
    esac
}
arm_rev() {
    case "$(arm_tree "$1")" in
        old) echo "$REV_OLD" ;;
        new) echo "$REV_NEW" ;;
    esac
}
blog() { echo "$OUT/${PFX}_${1}.$(arm_rev "$1").log"; }   # bench-arm log path
arm_loads() { echo 1; }   # every arm is one process (one llama-bench or one llama-cli)
is_text_arm() { case "$1" in T*) return 0 ;; *) return 1 ;; esac; }

# The hint line's resolved value (0 on OLD, 24 on NEW).  The line is
#   "ggml-gaudi: Q4 decode GEMV parts hint = %u (GGML_GAUDI_Q4_DECODE_PARTS)".
hint_val() { # <log>
    grep -a -o 'Q4 decode GEMV parts hint = [0-9][0-9]*' "$1" 2>/dev/null \
        | tail -1 | sed 's/.*= //'
}
hint_line() { last_line "$1" 'Q4 decode GEMV parts hint'; }
hint_want() { case "$1" in TOLD) echo 0 ;; TNEW) echo 24 ;; *) return 1 ;; esac; }

# The Q4 decode-parts knob MUST be flagless.  The [gaudi-knobs] line resolves
# only the knobs READ during the first graph (a prefill); the hint is read only
# on the n_tok == 1 GEMV, so the name is normally ABSENT from that line.  We
# accept ABSENT and (unset)/(empty); any real value FAILS.
q4_parts_status() { # <log> -> ABSENT|UNSET|<value>
    local kv v
    kv="$(knob_val "$1" GGML_GAUDI_Q4_DECODE_PARTS)"
    if [ -z "$kv" ]; then echo ABSENT; return 0; fi
    v="${kv#*=}"
    case "$v" in
        '(unset)'|'(empty)'|'') echo UNSET ;;
        *) echo "$v" ;;
    esac
}

lut_gate() {   # <kernels dir>
    [ "${H1303_NOLUT:-0}" = 1 ] && return 0
    local kd="$1"
    [ -s "$kd/tpc_func_lut.bin" ]   || { echo "  !! LUT MISSING $kd/tpc_func_lut.bin -- refusing any model load" >&2; return 1; }
    [ -s "$kd/tpc_func_lut32.bin" ] || { echo "  !! LUT MISSING $kd/tpc_func_lut32.bin -- refusing any model load" >&2; return 1; }
    [ "$(stat -c %s "$kd/tpc_func_lut.bin")" -ge 868352 ] || { echo "  !! tpc_func_lut.bin < 0xD4000 B -- refusing" >&2; return 1; }
    return 0
}

rev_of() { head -n 1 "$1/build_rev.txt" 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g'; }

init_trees() {
    [ -d "$TREE_OLD" ] || die "no such OLD tree: $TREE_OLD"
    [ -d "$TREE_NEW" ] || die "no such NEW tree: $TREE_NEW"
    TREE_OLD_ABS="$(cd "$TREE_OLD" && pwd -P)" || die "cannot enter $TREE_OLD"
    TREE_NEW_ABS="$(cd "$TREE_NEW" && pwd -P)" || die "cannot enter $TREE_NEW"
    [ "$TREE_OLD_ABS" != "$TREE_NEW_ABS" ] || die "OLD and NEW resolve to the same tree: $TREE_OLD_ABS"
    local t
    for t in "$TREE_OLD_ABS" "$TREE_NEW_ABS"; do
        [ -f "$t/build_rev.txt" ] || die "$t has no build_rev.txt (is this a build tree?)"
        [ -x "$t/llama-bench" ]   || die "$t/llama-bench missing or not executable"
        [ -x "$t/llama-cli" ]     || die "$t/llama-cli missing or not executable"
    done
    REV_OLD="$(rev_of "$TREE_OLD_ABS")"; [ -n "$REV_OLD" ] || REV_OLD=unknown
    REV_NEW="$(rev_of "$TREE_NEW_ABS")"; [ -n "$REV_NEW" ] || REV_NEW=unknown
    M27="${H1303_MODEL:-$TREE_OLD_ABS/models/Qwen3.8-27B-q4.gguf}"
    OUT="${H1303_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi}"
    mkdir -p "$OUT" || die "cannot create $OUT"
    # the two release trees FIRST
    UNSET_ARGS=()
    local _k
    for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
        UNSET_ARGS+=(-u "$_k")
    done
    # the candidate knob is removed explicitly, so no inherited value can survive
    UNSET_ARGS+=(-u GAUDI_SUBMIT -u GGML_GAUDI_Q4_DECODE_PARTS)
    SUMLOG="$OUT/${PFX}_summary.${REV_OLD}__${REV_NEW}.log"
}

say() { echo "$@" | tee -a "$SUMLOG"; }

# per-tree BASE_ENV (the product base; LD_LIBRARY_PATH points at the arm's tree)
make_base_env() {   # <tree abs>
    BASE_ENV=(GGML_GAUDI_KERNEL_PATH="$1/kernels" GGML_GAUDI_REQUIRE_LUTS=1
              GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_PASS_CACHE=1
              LD_LIBRARY_PATH="$1:/usr/local/lib")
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

# The validated generated-text extract: build_check/h1237/i4_census/filter_cli.py
# clean() + docker-gaudi/tools/cli_text_diff.py extract(), verbatim regexes
# (identical to h1302's text_sha).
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
    local tree tdir rev log out err
    tree="$(arm_tree "$a")" || return 2
    tdir="$(arm_abs "$a")"
    rev="$(arm_rev "$a")"
    log="$OUT/${PFX}_${a}.${rev}.log"
    out="$log.out"; err="$log.err"
    N=$((N + 1))
    rm -f "$log" "$out" "$err"
    make_base_env "$tdir"
    merge_env

    say ""
    say "== arm $a ($N, $kind, tree=$tree rev=$rev): knob=[none] =="
    # the log carries the arm, the tree, the rev and the requested env up front
    { printf '# %s arm=%s tree=%s tdir=%s rev=%s kind=%s\n# env: %s\n' \
          "$PFX" "$a" "$tree" "$tdir" "$rev" "$kind" "${RUN_ENV[*]}"; } > "$log"

    if [ "$kind" = bench ]; then
        say "  CMD: (cd $tdir) env -u(all GGML_GAUDI_*) ${RUN_ENV[*]} ./llama-bench -m $M27 $BENCH_ARGS"
        ( cd "$tdir" && env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
            ./llama-bench -m "$M27" $BENCH_ARGS ) >> "$log" 2>&1
        rc=$?
    else
        say "  CMD: (cd $tdir) env -u(all GGML_GAUDI_*) ${RUN_ENV[*]} ./llama-cli -m $M27 ${CLI_ARGS[*]}"
        ( cd "$tdir" && env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
            ./llama-cli -m "$M27" "${CLI_ARGS[@]}" ) > "$out" 2> "$err" < /dev/null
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

    # --- engagement evidence --------------------------------------------------
    local q4 hostmiss fallback wordpass hint census pcfinal
    q4="$(q4_parts_status "$log")"
    hostmiss=$(grep -a -c 'mailbox host wait missed' "$log" 2>/dev/null) || hostmiss=0
    fallback=$(grep -a -c 'keeping the CS wait' "$log" 2>/dev/null) || fallback=0
    wordpass=$(grep -a -c '\[gaudi-h667-words\]' "$log" 2>/dev/null) || wordpass=0
    hint="$(hint_val "$log")"
    census="$(last_line "$log" 'L10 census:')"
    pcfinal="$(last_line "$log" 'L10 pass cache FINAL')"
    say "  Q4_FLAGLESS q4_decode_parts=$q4 (ABSENT = not resolved on the prefill graph; knob is read only on the decode GEMV; env passed with -u GGML_GAUDI_Q4_DECODE_PARTS)"
    say "  HINT $(hint_line "$log")"
    say "  ENG_WORDS host_miss_lines=$hostmiss cs_wait_lines=$fallback word_pass_lines=$wordpass"
    say "  CENSUS ${census:-NONE} (recorded; NEW-vs-OLD printed by compare, NOT gated)"
    say "  PCFINAL ${pcfinal:-NONE}"

    # --- bench rows / text sha -----------------------------------------------
    local tsha='' chars='' tfile=''
    if [ "$kind" = bench ]; then
        local m
        for m in pp512 tg16 tg64 tg256; do
            say "  BENCH $m $(grep -a " $m " "$log" | tail -1)"
        done
    else
        read -r tsha chars <<< "$(text_sha "$out")"
        tfile="$OUT/${PFX}_text_${a}.${rev}.txt"
        echo "arm=$a tree=$tree text_sha=$tsha chars=$chars rc=$rc rev=$rev" >> "$tfile"
        say "  TEXT sha=$tsha chars=$chars (stored $(basename "$tfile"))"
    fi

    # --- gates (first failure stops the campaign) ----------------------------
    local bad=0
    [ "$rc" -eq 0 ] || { say "  !! rc=$rc"; bad=1; }
    [ "$mock" -eq 0 ] || { say "  !! MOCK launcher lines=$mock"; bad=1; }
    [ "$fault" -eq 0 ] || { say "  !! fault strings=$fault"; bad=1; }

    # FLAGLESS candidate knob: never set.  ABSENT from [gaudi-knobs] is expected
    # (first-graph prefill); any real value fails.
    case "$q4" in
        ABSENT|UNSET) ;;
        *) say "  !! ENGAGEMENT: GGML_GAUDI_Q4_DECODE_PARTS is SET ($q4) -- the arm is not flagless"; bad=1 ;;
    esac

    # Word wait is the default on BOTH trees: no miss, no CS fallback.
    [ "$hostmiss" -eq 0 ] \
        || { say "  !! ENGAGEMENT: $hostmiss mailbox-host-wait-missed lines"; bad=1; }
    [ "$fallback" -eq 0 ] \
        || { say "  !! ENGAGEMENT: $fallback keeping-the-CS-wait lines -- the word wait is not the default"; bad=1; }

    if [ "$kind" = bench ]; then
        for m in pp512 tg16 tg64 tg256; do
            grep -aq " $m " "$log" || { say "  !! no $m bench row"; bad=1; }
        done
    else
        if [ -z "${chars:-}" ] || [ "${chars:-0}" -eq 0 ]; then
            say "  !! empty generation (chars=${chars:-?}) -- not a result"; bad=1
        fi
        # The default change's engagement: the launcher's hint line must read 0
        # on the OLD tree and 24 on the NEW tree (both flagless).
        local want
        want="$(hint_want "$a")" || want=''
        if [ -z "${hint:-}" ]; then
            say "  !! ENGAGEMENT: no 'Q4 decode GEMV parts hint' launcher line"; bad=1
        elif [ -n "$want" ] && [ "$hint" != "$want" ]; then
            say "  !! ENGAGEMENT: hint=$hint but tree=$tree (arm $a) must read $want"; bad=1
        fi
    fi

    if [ "$bad" -ne 0 ]; then
        FAULTS=$((FAULTS + 1))
        ARMS_DONE=$((ARMS_DONE + 1))
        say "ARM $a tree=$tree rev=$rev rc=$rc att=$att fault=$fault RESULT=fault"
        say "[$PFX arm $a] STOPPED faults=$FAULTS"
        return 1
    fi
    ARMS_DONE=$((ARMS_DONE + 1))
    say "ARM $a tree=$tree rev=$rev rc=$rc att=$att fault=0 RESULT=ok"
    return 0
}

# Both text arms are compared; the verdict is REPORTED (DIFFER is not a fault:
# the default widens the fan-out, which can shift the reduction order).
text_pair_gate() {
    local fo fn
    fo="$OUT/${PFX}_text_TOLD.${REV_OLD}.txt"
    fn="$OUT/${PFX}_text_TNEW.${REV_NEW}.txt"
    if [ ! -f "$fo" ] || [ ! -f "$fn" ]; then
        say "TEXTGATE pending (run TOLD and TNEW)"
        return 0
    fi
    local so sn
    so=$(sed -n 's/.* text_sha=\([^ ]*\).*/\1/p' "$fo" | tail -1)
    sn=$(sed -n 's/.* text_sha=\([^ ]*\).*/\1/p' "$fn" | tail -1)
    say "TEXTGATE TOLD=$so TNEW=$sn"
    if [ "$so" != "$sn" ]; then
        say "TEXTGATE DIFFER (reported, NOT a fault -- the default widens the GEMV fan-out)"
    else
        say "TEXTGATE IDENTICAL"
    fi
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

# submitted-chunk count from the last L10 census line.  Take the number right
# after the word `submitted`; empty when absent (compare then prints n/a).
census_chunks() { # <log>
    local l; l="$(last_line "$1" 'L10 census:')"
    [ -n "$l" ] || return 0
    printf '%s\n' "$l" | sed -n 's/.*submitted[^0-9]*\([0-9][0-9]*\).*/\1/p' | tail -1
}

# Two-rep OLD-vs-NEW + the census per bench arm (record only; no model load).
compare() {
    local a miss=''
    for a in OLD NEW OLD_r2 NEW_r2; do
        [ -f "$(blog "$a")" ] || miss="$miss $a"
    done
    if [ -n "$miss" ]; then
        say "COMPARE pending: missing bench logs for$miss"
        return 0
    fi
    say "COMPARE trees: OLD=$TREE_OLD_ABS rev=$REV_OLD | NEW=$TREE_NEW_ABS rev=$REV_NEW"
    say "COMPARE (two reps per tree; higher t/s is faster)"
    local m o1 o2 n1 n2 om nm d
    for m in pp512 tg16 tg64 tg256; do
        o1=$(row_ts "$(blog OLD)" "$m")
        o2=$(row_ts "$(blog OLD_r2)" "$m")
        n1=$(row_ts "$(blog NEW)" "$m")
        n2=$(row_ts "$(blog NEW_r2)" "$m")
        om=$(mean2 "$o1" "$o2"); nm=$(mean2 "$n1" "$n2")
        d=$(awk -v o="$om" -v h="$nm" 'BEGIN{ if(o!="-"&&h!="-"&&o+0>0) printf "%+.2f%%",100*(h-o)/o; else print "n/a" }')
        say "  $m OLD=${om} (${o1:-?}/${o2:-?}) NEW=${nm} (${n1:-?}/${n2:-?}) NEW-vs-OLD=${d}"
    done
    say "  (ms/token = 1000/t_s)"
    # census: the bench-arm engagement evidence.  The wider NEW body submits more
    # chunks per token.  Printed, NOT gated on an exact number.
    say "CENSUS last 'L10 census:' line per bench arm:"
    for a in OLD NEW OLD_r2 NEW_r2; do
        say "  $a: $(last_line "$(blog "$a")" 'L10 census:')"
    done
    local c1 c2 k1 k2 dl1 dl2
    k1=$(census_chunks "$(blog OLD)");    c1=$(census_chunks "$(blog NEW)")
    k2=$(census_chunks "$(blog OLD_r2)"); c2=$(census_chunks "$(blog NEW_r2)")
    dl1=$(awk -v a="$c1" -v b="$k1" 'BEGIN{ if(a!=""&&b!="") printf "%+d",a-b; else print "n/a" }')
    dl2=$(awk -v a="$c2" -v b="$k2" 'BEGIN{ if(a!=""&&b!="") printf "%+d",a-b; else print "n/a" }')
    say "CENSUS submitted-chunks NEW-OLD: rep1=$dl1 rep2=$dl2 (the wider NEW body submits more per token; NOT gated)"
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
        arm_tree "$_a" >/dev/null || die "unknown arm '$_a'"
        case " $ALL_ARMS " in *" $_a "*) ;; *) die "bench: '$_a' is not an arm" ;; esac
        NLOADS=$((NLOADS + $(arm_loads "$_a")))
    done
    [ "$NLOADS" -le 2 ] || die "$NLOADS model loads in ONE container invocation (<= 2); split the list."
fi

init_trees
if [ "$CMD" = compare ]; then
    compare || exit 3
    say "[$PFX compare] DONE"
    exit 0
fi
[ -f "$M27" ] || die "$M27 missing (the 27B lives in the OLD tree's models/ dir; override with H1303_MODEL)"
lut_gate "$TREE_OLD_ABS/kernels" || { say "!! OLD-tree LUT gate failed -- no model load"; exit 1; }
lut_gate "$TREE_NEW_ABS/kernels" || { say "!! NEW-tree LUT gate failed -- no model load"; exit 1; }

say "== $PFX $CMD $(date -u +%Y-%m-%dT%H:%M:%SZ) container=$(hostname) arms=$ARMS =="
say "  OLD tree $TREE_OLD_ABS rev=$REV_OLD"
say "    llama-bench=$(md5of "$TREE_OLD_ABS/llama-bench") llama-cli=$(md5of "$TREE_OLD_ABS/llama-cli") libggml-gaudi.so=$(md5of "$TREE_OLD_ABS/libggml-gaudi.so")"
say "    build_rev.txt $(cat "$TREE_OLD_ABS/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
say "  NEW tree $TREE_NEW_ABS rev=$REV_NEW"
say "    llama-bench=$(md5of "$TREE_NEW_ABS/llama-bench") llama-cli=$(md5of "$TREE_NEW_ABS/llama-cli") libggml-gaudi.so=$(md5of "$TREE_NEW_ABS/libggml-gaudi.so")"
say "    build_rev.txt $(cat "$TREE_NEW_ABS/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
say "  model $M27 $(stat -c %s "$M27" 2>/dev/null || echo '?') B"
for _t in "$TREE_OLD_ABS" "$TREE_NEW_ABS"; do
    for _f in tpc_func_lut.bin tpc_func_lut32.bin; do
        say "  LUT $_t/kernels/$_f $(stat -c %s "$_t/kernels/$_f" 2>/dev/null || echo MISSING) B md5=$(md5of "$_t/kernels/$_f")"
    done
done
say "  env at entry: $(env | grep -E '^(GGML_GAUDI_|GAUDI_)' | sort | tr '\n' ' ' | cut -c1-900)"

for _a in ${ARMS//,/ }; do
    run_arm "$_a" || exit 3
done

text_pair_gate
# No silent partial run: every requested arm must have reached the end of its
# gate block. Anything less (an aborted function, a skipped arm) is a failure.
NREQ=0
for _a in ${ARMS//,/ }; do NREQ=$((NREQ + 1)); done
if [ "$ARMS_DONE" -ne "$NREQ" ]; then
    say "!! INCOMPLETE: $ARMS_DONE of $NREQ arms reached their gates -- this invocation is NOT a result"
    say "[$PFX $CMD $ARMS] FAILED arms_done=$ARMS_DONE arms_requested=$NREQ faults=$FAULTS"
    exit 3
fi
say "[$PFX $CMD $ARMS] DONE arms=$ARMS_DONE faults=$FAULTS"
exit 0
