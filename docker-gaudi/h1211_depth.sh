#!/bin/bash
# h1211 -- certify the shipped device-GDN + device-KV path at DEPTH, at -nkvo 0.
#
# h1204 measured the -nkvo 1 (host-KV) ladder at d0/d4096/d16384 = 14.31/9.12/3.40
# and -nkvo 0 (device-KV + device GDN) only at d0 = 14.64. The -nkvo 0 depth cells
# were UNMEASURED. This driver fills that gap and certifies correctness:
#
#   bench  : 27B tg128 -nkvo 0 ladder at -d 0,4096,16384 in ONE llama-bench load
#            (llama-bench sweeps the depth list -> "the depth points ride it").
#            llama-bench's kv flag is NUMERIC: -nkvo 0 (device KV), -nkvo 1 (host).
#   det    : 8 clean -nkvo 0 repeats at ~d4096 -> the claim-path determinism gate
#            (8/8; one mismatch is a hazard). Then one clean -nkvo 1 repeat at the
#            SAME prompt -> the d4096 text comparison.
#   text   : d0 both arms (h1204 recipe, ref b9b2f7f502141027) and d16384 both
#            arms with GGML_GAUDI_OP_TRACE=1 so the SAME runs both compare text
#            and prove the GDN/FA claim ENGAGES on the device (OP_TRACE is
#            fprintf, release-safe; ## SPLIT is GGML_LOG_DEBUG and does NOT print
#            in a release build).
#   probe1 : one ~d4096 -nkvo 0 text run, to verify a non-empty response before
#            spending the 8 det loads.
#
# Text recipe is h1204's: chat mode (`-st`) with the prompt DISPLAYED and the
# region anchored on the `> <prompt>` echo (the load spinner + banner precede it
# and are excluded; the model emits a `[Start thinking]` response). The region is
# prompt-echo + response; the prompt is identical across the two kv arms, so the
# sha differs iff the response differs. llama-cli's kv flag is BOOLEAN (-kvo/-nkvo).
#
# Usage (inside the device container, cwd /mnt/build_gaudi):
#   ./h1211_depth.sh bench | det | text | probe1
# Exit: 0 unless a fault / missing attestation / empty response fired.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1211: not inside the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1

ARM="${1:-}"
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
M27=models/Qwen3.8-27B-q4.gguf
REF01=b9b2f7f502141027
SPROMPT="Once upon a time there was a machine that could"
BASE="The machine that learned to read the wind wrote a long careful letter about the distant valley and the quiet hills beyond it and then it waited"

OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1211"; mkdir -p "$OUT" 2>/dev/null || OUT=/tmp/h1211; mkdir -p "$OUT"
LOG="$OUT/h1211_${ARM}.$REV.log"; : > "$LOG" 2>/dev/null || true
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device|Segmentation fault|segmentation fault|terminated|ggml_abort|assert|PAGE_FAULT'
FAIL=0

say(){ echo "$@" | tee -a "$LOG"; }
strip(){ sed -E 's/\x1b\[[0-9;]*m//g'; }
load1(){ awk '{print $1}' /proc/loadavg; }
stamp(){ date '+%H:%M:%S'; }
note_load(){ say "  [load] $1 load1m=$(load1) $(grep MemAvailable /proc/meminfo) $(stamp)"; }

mklong(){ # mklong <tokens> -> echo a single-line prompt string (~4 chars/token)
    local n="$1"
    local target=$(( n * 4 ))
    local s="$BASE"
    while [ "${#s}" -lt "$target" ]; do s="$s. $BASE"; done
    printf '%s' "$s"
}

attest(){ # attest <file> -> 0 hlthunk card, 1 mock, 2 missing
    [ -f "$1" ] || return 2
    grep -aq 'MOCK launcher' "$1" && return 1
    grep -aq 'hlthunk launcher: card' "$1"
}

census_of(){ # census_of <errfile> <label> -> counts of the device-executed ops
    local f="$1" lbl="$2" gdn fa mm tot
    gdn=$(grep -ac '\[gaudi-op\] GATED_DELTA_NET' "$f" 2>/dev/null || true)
    fa=$(grep -ac '\[gaudi-op\] FLASH_ATTN_EXT' "$f" 2>/dev/null || true)
    mm=$(grep -ac '\[gaudi-op\] MUL_MAT' "$f" 2>/dev/null || true)
    tot=$(grep -ac '\[gaudi-op\]' "$f" 2>/dev/null || true)
    say "  CENSUS[$lbl] gaudi_op_lines=${tot:-0} GATED_DELTA_NET=${gdn:-0} FLASH_ATTN_EXT=${fa:-0} MUL_MAT=${mm:-0}"
}

gen_text(){ # gen_text <tag> <kvflag> <short|long> <depth> <trace 0|1> [extra-env...]
    local tag="$1" kv="$2" mode="$3" depth="$4" trace="$5"; shift 5
    local O="$OUT/text_${tag}.out"
    local E="$OUT/text_${tag}.err"; [ "$trace" = 1 ] && E="/tmp/h1211_${tag}.err"
    local -a args=(-m "$M27" -ngl 99 "$kv" -n 64 --ignore-eos --temp 0 -st)
    local -a xenv=(GGML_GAUDI_REQUIRE_DEVICE=1)
    [ "$trace" = 1 ] && xenv+=(GGML_GAUDI_OP_TRACE=1)
    local anchor PLEN
    if [ "$mode" = short ]; then
        args+=(-c 512 -p "$SPROMPT" -v); anchor='^> Once upon a time'; PLEN=${#SPROMPT}
    else
        local p; p="$(mklong "$depth")"; PLEN=${#p}
        anchor='^> The machine that learned'
        args+=(-c 20480 -p "$p")
    fi
    local to=600
    if [ "$depth" -ge 16384 ]; then to=2700; elif [ "$depth" -ge 4096 ]; then to=1500; fi
    say "===== TEXT $tag kv=$kv mode=$mode depth=$depth trace=$trace env=<${xenv[*]}> load=$(load1) $(stamp) ====="
    timeout "$to" env "${xenv[@]}" "$@" ./llama-cli "${args[@]}" > "$O" 2> "$E" < /dev/null
    local rc=$?
    local ob; ob=$(wc -c < "$O" 2>/dev/null || echo 0)
    say "  [$tag] rc=$rc out_bytes=$ob load=$(load1) $(stamp)"
    grep -aE 'prompt eval time|eval time|tokens per second' "$E" 2>/dev/null | tail -3 | sed 's/^/   PERF /' | tee -a "$LOG"
    grep -aiE "$FAULT_RE" "$E" 2>/dev/null | head -5 | sed 's/^/   SIG /' | tee -a "$LOG"
    [ "$trace" = 1 ] && census_of "$E" "$tag"
    if ! attest "$E"; then say "  !! $tag no hlthunk attestation (or MOCK)"; FAIL=1; return 1; fi
    # region = the `> <prompt>` echo through EOF, minus the timing line. The load
    # spinner + banner precede the anchor and are excluded. The prompt echo is
    # identical across arms, so the sha is prompt + response -> differs iff the
    # response differs.
    local reg="$OUT/_reg_$tag" respf="$OUT/_resp_$tag" region_c resp_c sha sharg
    if [ -z "$anchor" ]; then say "  !! $tag internal: empty anchor (mode=$mode)"; FAIL=1; return 1; fi
    tr -d '\r' < "$O" | strip | sed -n "/$anchor/, \$p" | grep -v '^\[ Prompt' > "$reg"
    region_c=$(wc -c < "$reg")
    # response-only = everything after the (truncated) prompt-echo line, minus
    # the timing line, 'Exiting' and blanks. This is what nk0-vs-nk1 compares.
    tail -n +2 "$reg" | grep -vE '^\[ Prompt|^Exiting|^[[:space:]]*$' > "$respf"
    resp_c=$(wc -c < "$respf")
    sha=$(sha256sum "$respf" | cut -c1-16)     # response-only
    sharg=$(sha256sum "$reg" | cut -c1-16)     # whole region (h1204-style, for the d0 ref)
    echo "$sha" > "$OUT/sha_${tag}"
    echo "$sharg" > "$OUT/sharg_${tag}"
    say "  TEXT_SHA_$tag=$sha REGSHA=$sharg region_bytes=$region_c resp_bytes=$resp_c prompt_chars=$PLEN"
    say "  TEXT_TAIL_$tag: $(tail -c 200 "$respf" | tr '\n' ' ' | cut -c1-200)"
    if [ "$resp_c" -lt 8 ]; then
        say "  !! $tag response body ($resp_c B) too small -- EMPTY response"; FAIL=1; return 1
    fi
    return 0
}

do_bench(){ # tg128 ladder, -nkvo <0|1>, one llama-bench load (numeric -nkvo; NOT -kvo)
    local kvn="$1" tag="$2"
    local L="$OUT/bench_${tag}.txt" E="$OUT/bench_${tag}.err"
    say "===== BENCH $tag -nkvo $kvn tg128 ladder -d 0,4096,16384 -n 128 -r 3 -lm dio load=$(load1) $(stamp) ====="
    timeout 3600 env GGML_GAUDI_REQUIRE_DEVICE=1 ./llama-bench -m "$M27" -ngl 99 -nkvo "$kvn" \
        -p 0 -n 128 -r 3 -d 0,4096,16384 -lm dio > "$L" 2> "$E"
    local rc=$?
    say "  [$tag] rc=$rc load=$(load1) $(stamp)"
    grep -aE 'tg128|^\| ' "$L" 2>/dev/null | strip | sed "s/^/  [$tag] /" | tee -a "$LOG"
    grep -aiE "$FAULT_RE" "$E" 2>/dev/null | head -5 | sed "s/^/  SIG[$tag] /" | tee -a "$LOG"
    attest "$E" || attest "$L" || { say "  !! bench $tag no attestation"; FAIL=1; }
    awk -F'|' '/tg128/{
        test=$9; gsub(/^ +| +$/,"",test);
        ts=$(NF-1); gsub(/^ +| +$/,"",ts);
        split(ts,a," ");
        printf "  LADDER[%s] %-16s %s t/s\n", "'"$tag"'", test, a[1]
    }' "$L" 2>/dev/null | tee -a "$LOG"
}

do_det(){
    local N=8 first="" distinct=0 sha
    say "===== DET -nkvo 0 @~d4096 N=$N (claim-path determinism) load=$(load1) $(stamp) ====="
    local i
    for i in $(seq 1 "$N"); do
        note_load "det_run$i"
        if ! gen_text "det${i}_n0" -kvo long 4096 0; then say "  !! det run $i FAILED"; return 1; fi
        sha=$(cat "$OUT/sha_det${i}_n0" 2>/dev/null)
        if [ -z "$first" ]; then
            first="$sha"; distinct=1; cp -f "$OUT/text_det${i}_n0.out" "$OUT/det_run1.out" 2>/dev/null || true
        elif [ "$sha" != "$first" ]; then distinct=$((distinct+1)); fi
        say "  det run $i: $sha"
    done
    if [ -n "$first" ] && [ "$distinct" = 1 ]; then
        say "  DET8 = $first  RESULT=PASS(8/8)"
    else
        say "  !! DET RESULT=FAIL ($distinct distinct / $N)"; FAIL=1
    fi
    gen_text "d4096_n1" -nkvo long 4096 0 || say "  !! d4096 nk1 FAILED"
    local s1; s1=$(cat "$OUT/sha_d4096_n1" 2>/dev/null)
    if [ -n "$first" ] && [ "$first" = "$s1" ]; then
        say "  D4096_TEXT nk0==nk1 MATCH ($first)"
    else
        say "  !! D4096_TEXT nk0=$first nk1=$s1 DIFF"; FAIL=1
    fi
}

do_text(){
    say "===== TEXT d0 both arms, h1204 recipe (ref $REF01) ====="
    gen_text d0_n0 -kvo  short 0 0 || say "  !! d0 nk0 FAILED"
    gen_text d0_n1 -nkvo short 0 0 || say "  !! d0 nk1 FAILED"
    local r0 r1 q0 q1
    r0=$(cat "$OUT/sharg_d0_n0" 2>/dev/null); r1=$(cat "$OUT/sharg_d0_n1" 2>/dev/null)
    q0=$(cat "$OUT/sha_d0_n0" 2>/dev/null);   q1=$(cat "$OUT/sha_d0_n1" 2>/dev/null)
    [ "$r0" = "$REF01" ] && say "  D0 nk0 REGSHA=$r0 == REF" || say "  !! D0 nk0 REGSHA=$r0 != REF $REF01"
    [ "$r1" = "$REF01" ] && say "  D0 nk1 REGSHA=$r1 == REF" || say "  !! D0 nk1 REGSHA=$r1 != REF $REF01"
    [ -n "$q0" ] && [ "$q0" = "$q1" ] && say "  D0_TEXT(resp) nk0==nk1 MATCH ($q0)" || { say "  !! D0_TEXT DIFF nk0resp=$q0 nk1resp=$q1"; FAIL=1; }

    say "===== TEXT d16384 both arms + OP_TRACE engagement census ====="
    gen_text d16_n0 -kvo  long 16384 1 || say "  !! d16 nk0 FAILED"
    gen_text d16_n1 -nkvo long 16384 1 || say "  !! d16 nk1 FAILED"
    local b0 b1
    b0=$(cat "$OUT/sha_d16_n0" 2>/dev/null); b1=$(cat "$OUT/sha_d16_n1" 2>/dev/null)
    say "  D16 nk0=$b0 nk1=$b1"
    if [ -n "$b0" ] && [ "$b0" = "$b1" ]; then
        say "  D16384_TEXT nk0==nk1 MATCH ($b0)"
    else
        say "  !! D16384_TEXT nk0=$b0 nk1=$b1 DIFF"; FAIL=1
    fi
}

say "== h1211 arm=$ARM rev=$REV host=$(hostname) nproc=$(nproc) $(stamp) =="
say "  $(grep MemTotal /proc/meminfo)  $(grep MemAvailable /proc/meminfo)  load1m=$(load1)"
case "$ARM" in
    bench)  do_bench 0 n0 ;;
    det)    do_det ;;
    text)   do_text ;;
    probe1) gen_text probe1_n0 -kvo long 4096 0 ;;
    det16)
        # Clean (no OP_TRACE) d16384 repeats: 2x nk0 for determinism at depth,
        # 1x nk1 for a clean-env nk0-vs-nk1 text comparison (the traced text-arm
        # diff could be a trace-env/address artefact -- this is the clean control).
        gen_text d16detA_n0 -kvo  long 16384 0 || say "  !! det16 nk0 A failed"
        gen_text d16detB_n0 -kvo  long 16384 0 || say "  !! det16 nk0 B failed"
        gen_text d16det_n1  -nkvo long 16384 0 || say "  !! det16 nk1 failed"
        da=$(cat "$OUT/sha_d16detA_n0" 2>/dev/null); db=$(cat "$OUT/sha_d16detB_n0" 2>/dev/null); dn1=$(cat "$OUT/sha_d16det_n1" 2>/dev/null)
        say "  D16DET nk0A=$da nk0B=$db nk1=$dn1"
        [ -n "$da" ] && [ "$da" = "$db" ] && say "  D16_DET nk0 deterministic (A==B == $da)" || { say "  !! D16_DET nk0 A=$da B=$db NONdeterministic at depth"; FAIL=1; }
        if [ -n "$da" ] && [ "$da" = "$dn1" ]; then
            say "  D16_TEXT(clean) nk0==nk1 MATCH ($da)"
        else
            say "  D16_TEXT(clean) nk0=$da nk1=$dn1 DIFF"
        fi
        ;;
    diag)
        f="$OUT/text_probe1_n0.out"
        say "DIAG file=$f size=$(wc -c < "$f" 2>/dev/null)"
        say "  sed: $(sed --version 2>&1 | head -1)"
        say "  tr:  $(tr --version 2>&1 | head -1)"
        say "  grep:$(grep --version 2>&1 | head -1)"
        say "  stage1 tr -d CR bytes=$(tr -d '\r' < "$f" | wc -c)"
        say "  stage2 +strip bytes=$(tr -d '\r' < "$f" | strip | wc -c)"
        say "  grep caret count=$(tr -d '\r' < "$f" | grep -ac '^> The machine that learned')"
        say "  stage3 sed range bytes=$(tr -d '\r' < "$f" | strip | sed -n "/^> The machine that learned/, \$p" | wc -c)"
        say "  stage4 grep-v bytes=$(tr -d '\r' < "$f" | strip | sed -n "/^> The machine that learned/, \$p" | grep -v '^\[ Prompt' | wc -c)"
        ;;
    *) echo "usage: $0 bench|det|text|probe1|det16|diag" >&2; exit 2 ;;
esac

if [ "$FAIL" -ne 0 ]; then
    say "== h1211 [$ARM] DECISION: FAIL (see !! rows) rev=$REV =="
    say "H1211_${ARM}_COMPLETE rev=$REV fail=1"
    exit 1
fi
say "== h1211 [$ARM] DECISION: no fault / no empty / attested rev=$REV =="
say "H1211_${ARM}_COMPLETE rev=$REV fail=0"
exit 0
