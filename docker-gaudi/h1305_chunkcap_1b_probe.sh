#!/bin/bash
# h1305 -- with BOTH shipped defaults on (the word wait with the host-page poll,
# and 24 partitions for the Q4_0 blk128 decode GEMV), is the 1B's loss the batch
# carrier's 256-chunk pass cap?  h1303 measured the 1B at -1.37 % tg64 with the
# 24-partition default, and its census showed the flush count rising 7,205 ->
# 9,227: the launcher flushes a pass when it reaches GGML_GAUDI_BATCH_CHUNKS
# (default 256, gaudi-launch-hlthunk.cpp:1238), so the wider GEMV's extra chunks
# become extra submissions and waits.  This probe raises the cap to 448 (the
# driver's per-CS limit is 512) and measures the same workload.  ZERO build,
# ZERO sync.
# AUTHORING: this file builds nothing and runs nothing on its own; it is copied
# to the card and run INSIDE the device container.  It writes only under
# $RUN_LOG_PATH/gaudi.  The tree must be one whose backend has both defaults on
# (dev 07e4aafc28 or later); the default tree is /mnt/build_gaudi_new.
#
#   bench <arm>[,<arm>...]   <= 2 model loads per container invocation.
#   compare                  two-rep C256-vs-C448 + the flush and chunk census
#                            per arm (no model load; record only).
#
# BASE_ENV for EVERY arm (the product configuration, as h1302/h1303):
#   KERNEL_PATH=$TREE/kernels REQUIRE_LUTS=1 LAUNCH=hlthunk PASS_CACHE=1
# and every other GGML_GAUDI_* variable is removed from the child env, so both
# shipped defaults are taken from the binary, not from the environment.
#
# Arms -- llama-bench -m $M1B -p 512 -n 16,64,256 -r 3 -ngl 99 -lm dio.
# ONE process = ONE model load that emits pp512 + tg16 + tg64 + tg256.  Each arm
# is run in TWO processes, interleaved so process drift cannot read as an
# effect:
#   C256     rep 1, BASE_ENV only (the cap at its default 256)
#   C448     rep 1, BASE_ENV + GGML_GAUDI_BATCH_CHUNKS=448
#   C256_r2  rep 2, BASE_ENV only
#   C448_r2  rep 2, BASE_ENV + GGML_GAUDI_BATCH_CHUNKS=448
# Invocation plan (interleaved, two loads each):
#   h1305 bench C256,C448
#   h1305 bench C256_r2,C448_r2
#   h1305 compare
#
# GATES (checked at the first occurrence, NO retry, NO next arm):
#   every arm: rc 0; at least one card attestation line; zero `MOCK launcher`;
#   zero hard-fault strings (h1291 regex); a pp512, a tg16, a tg64 AND a tg256
#   row; zero `mailbox host wait missed` and zero `keeping the CS wait` lines.
#   every arm: FLAGLESS candidate knob -- GGML_GAUDI_Q4_DECODE_PARTS is never
#   set; if the [gaudi-knobs] line names it, it must read (unset)/(empty).  It
#   is normally ABSENT from that line (the line resolves the knobs read during
#   the first graph, a prefill; the hint is read only on the n_tok == 1 GEMV).
#   every arm: the cap itself -- the [gaudi-knobs] line must read
#   GGML_GAUDI_BATCH_CHUNKS=(unset) on C256 and GGML_GAUDI_BATCH_CHUNKS=448 on
#   C448.  A missing [gaudi-knobs] line fails both arms.
# NOT gated: the flush count and the submitted-chunk count (recorded; `compare`
# prints them and their C448-minus-C256 delta).
#
# Test seam: H1305_TREE, H1305_MODEL, H1305_OUT, H1305_NOLUT.
set -u

PFX=h1305
TREE="${H1305_TREE:-/mnt/build_gaudi_new}"
M1B="${H1305_MODEL:-/mnt/build_gaudi/models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf}"
BENCH_ARGS='-p 512 -n 16,64,256 -r 3 -ngl 99 -lm dio'
HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|no usable device|device reset|repack: reading the weight back failed|upload failed|submit_at: ioctl failed|staging_upload submit rejected|Device or resource busy|hlthunk_device_memory_alloc failed|needs a TPC LUT payload|std::bad_alloc|Segmentation fault|Aborted \(core'
ALL_ARMS='C256 C448 C256_r2 C448_r2'

TREE_ABS=''
OUT=''
REV=''
SUMLOG=''
N=0
# arms that reached the END of the gate block. A bash expansion error inside
# run_arm aborts the function and the arm loop and then lets the script
# continue at top level with rc 0 (h1303), so the DONE line counts this, not N.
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
    echo "       $0 compare                 (two-rep C256-vs-C448 + the census)"
    echo "campaign (interleaved, two loads each):"
    echo "  $0 bench C256,C448"
    echo "  $0 bench C256_r2,C448_r2"
    echo "  $0 compare"
}

die() { echo "$PFX: $*" >&2; exit 1; }
md5of() { md5sum "$1" 2>/dev/null | awk '{print $1}'; }
last_line() { grep -a -F -- "$2" "$1" | tail -1; }
knob_val() {   # <log> <NAME> -> "NAME=value" or empty
    grep -a -o "$2=[^ ]*" "$1" 2>/dev/null | tail -1
}

is_cap_arm() { case "$1" in C448*) return 0 ;; *) return 1 ;; esac; }
blog() { echo "$OUT/${PFX}_${1}.$REV.log"; }

lut_gate() {   # <kernels dir>
    [ "${H1305_NOLUT:-0}" = 1 ] && return 0
    local kd="$1"
    [ -s "$kd/tpc_func_lut.bin" ]   || { echo "  !! LUT MISSING $kd/tpc_func_lut.bin -- refusing any model load" >&2; return 1; }
    [ -s "$kd/tpc_func_lut32.bin" ] || { echo "  !! LUT MISSING $kd/tpc_func_lut32.bin -- refusing any model load" >&2; return 1; }
    [ "$(stat -c %s "$kd/tpc_func_lut.bin")" -ge 868352 ] || { echo "  !! tpc_func_lut.bin < 0xD4000 B -- refusing" >&2; return 1; }
    return 0
}

init_tree() {
    [ -d "$TREE" ] || die "no such tree: $TREE"
    TREE_ABS="$(cd "$TREE" && pwd -P)" || die "cannot enter $TREE"
    [ -f "$TREE_ABS/build_rev.txt" ] || die "$TREE_ABS has no build_rev.txt (is this a build tree?)"
    [ -x "$TREE_ABS/llama-bench" ]    || die "$TREE_ABS/llama-bench missing or not executable"
    REV="$(head -n 1 "$TREE_ABS/build_rev.txt" 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
    [ -n "$REV" ] || REV=unknown
    OUT="${H1305_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi}"
    mkdir -p "$OUT" || die "cannot create $OUT"
    BASE_ENV=(GGML_GAUDI_KERNEL_PATH="$TREE_ABS/kernels" GGML_GAUDI_REQUIRE_LUTS=1
              GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_PASS_CACHE=1
              LD_LIBRARY_PATH="$TREE_ABS:/usr/local/lib")
    UNSET_ARGS=()
    local _k
    for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
        UNSET_ARGS+=(-u "$_k")
    done
    UNSET_ARGS+=(-u GAUDI_SUBMIT -u GGML_GAUDI_Q4_DECODE_PARTS)
    SUMLOG="$OUT/${PFX}_summary.$REV.log"
}

say() { echo "$@" | tee -a "$SUMLOG"; }

run_arm() {
    local a=$1 log rc=0 att mock fault knobs q4 cap hostmiss fallback census pcfinal m bad=0
    log="$(blog "$a")"
    N=$((N + 1))
    rm -f "$log"
    RUN_ENV=("${BASE_ENV[@]}")
    if is_cap_arm "$a"; then RUN_ENV+=(GGML_GAUDI_BATCH_CHUNKS=448); fi

    say ""
    say "== arm $a ($N): knob=[${RUN_ENV[*]}] =="
    { printf '# %s arm=%s tree=%s rev=%s\n# env: %s\n' "$PFX" "$a" "$TREE_ABS" "$REV" "${RUN_ENV[*]}"; } > "$log"
    say "  CMD: (cd $TREE_ABS) env -u(all GGML_GAUDI_*) ${RUN_ENV[*]} ./llama-bench -m $M1B $BENCH_ARGS"
    ( cd "$TREE_ABS" && env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
        ./llama-bench -m "$M1B" $BENCH_ARGS ) >> "$log" 2>&1
    rc=$?

    att=$(grep -aF -c '[gaudi-device] hlthunk launcher: card' "$log" 2>/dev/null) || att=0
    mock=$(grep -a -c 'MOCK launcher' "$log" 2>/dev/null) || mock=0
    fault=$(grep -aEc "$HARD_RE" "$log" 2>/dev/null) || fault=0
    knobs="$(last_line "$log" '[gaudi-knobs]')"
    q4="$(knob_val "$log" GGML_GAUDI_Q4_DECODE_PARTS)"
    cap="$(knob_val "$log" GGML_GAUDI_BATCH_CHUNKS)"
    hostmiss=$(grep -a -c 'mailbox host wait missed' "$log" 2>/dev/null) || hostmiss=0
    fallback=$(grep -a -c 'keeping the CS wait' "$log" 2>/dev/null) || fallback=0
    census="$(last_line "$log" 'L10 census:')"
    pcfinal="$(last_line "$log" 'L10 pass cache FINAL')"

    say "  RUN rc=$rc log=$(basename "$log") bytes=$(stat -c %s "$log" 2>/dev/null || echo '?')"
    say "  BUILD $(grep -a -m1 -E '(^| )build: ' "$log" | sed 's/.*build: //')"
    say "  ATTEST count=$att last=$(last_line "$log" 'hlthunk launcher: card')"
    say "  SCAN mock=$mock fault=$fault"
    say "  Q4_FLAGLESS q4_decode_parts=${q4:-ABSENT}"
    say "  CAP ${cap:-MISSING}"
    say "  ENG_WORDS host_miss_lines=$hostmiss cs_wait_lines=$fallback"
    say "  CENSUS ${census:-NONE} (recorded; compare prints the flush and chunk delta)"
    say "  PCFINAL ${pcfinal:-NONE}"
    for m in pp512 tg16 tg64 tg256; do
        say "  BENCH $m $(grep -a " $m " "$log" | tail -1)"
    done

    # --- gates (first failure stops the campaign) ----------------------------
    [ "$rc" -eq 0 ] || { say "  !! rc=$rc"; bad=1; }
    [ "$att" -ge 1 ] || { say "  !! no card attestation line"; bad=1; }
    [ "$mock" -eq 0 ] || { say "  !! MOCK launcher lines=$mock"; bad=1; }
    [ "$fault" -eq 0 ] || { say "  !! fault strings=$fault"; bad=1; }
    for m in pp512 tg16 tg64 tg256; do
        grep -aq " $m " "$log" || { say "  !! no $m bench row"; bad=1; }
    done
    case "${q4#*=}" in
        ''|'(unset)'|'(empty)') ;;
        *) say "  !! ENGAGEMENT: GGML_GAUDI_Q4_DECODE_PARTS is SET (${q4#*=}) -- the arm is not flagless"; bad=1 ;;
    esac
    [ "$hostmiss" -eq 0 ] || { say "  !! ENGAGEMENT: $hostmiss mailbox-host-wait-missed lines"; bad=1; }
    [ "$fallback" -eq 0 ] || { say "  !! ENGAGEMENT: $fallback keeping-the-CS-wait lines -- the word wait is not the default"; bad=1; }
    if [ -z "$knobs" ]; then
        say "  !! ENGAGEMENT: no [gaudi-knobs] line, so the cap cannot be proven"; bad=1
    elif is_cap_arm "$a"; then
        [ "$cap" = "GGML_GAUDI_BATCH_CHUNKS=448" ] \
            || { say "  !! ENGAGEMENT: cap reads '${cap:-MISSING}', expected GGML_GAUDI_BATCH_CHUNKS=448"; bad=1; }
    else
        [ "$cap" = "GGML_GAUDI_BATCH_CHUNKS=(unset)" ] \
            || { say "  !! ENGAGEMENT: cap reads '${cap:-MISSING}', expected GGML_GAUDI_BATCH_CHUNKS=(unset)"; bad=1; }
    fi

    if [ "$bad" -ne 0 ]; then
        FAULTS=$((FAULTS + 1))
        ARMS_DONE=$((ARMS_DONE + 1))
        say "ARM $a rev=$REV rc=$rc att=$att fault=$fault RESULT=fault"
        say "[$PFX arm $a] STOPPED faults=$FAULTS"
        return 1
    fi
    ARMS_DONE=$((ARMS_DONE + 1))
    say "ARM $a rev=$REV rc=$rc att=$att fault=0 RESULT=ok"
    return 0
}

# avg t/s for one test row ("| ... | tg64 | 17.13 +- 0.14 |"); empty if absent.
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
census_num() {  # <log> <submitted|flushes>
    local l; l="$(last_line "$1" 'L10 census:')"
    [ -n "$l" ] || return 0
    case "$2" in
        submitted) printf '%s\n' "$l" | sed -n 's/.*submitted \([0-9][0-9]*\) chunks.*/\1/p' | tail -1 ;;
        flushes)   printf '%s\n' "$l" | sed -n 's/.*over \([0-9][0-9]*\) flushes.*/\1/p' | tail -1 ;;
    esac
}

compare() {
    local a miss='' m o1 o2 n1 n2 om nm d
    for a in C256 C448 C256_r2 C448_r2; do
        [ -f "$(blog "$a")" ] || miss="$miss $a"
    done
    if [ -n "$miss" ]; then
        say "COMPARE pending: missing bench logs for$miss"
        return 0
    fi
    say "COMPARE tree=$TREE_ABS rev=$REV (two reps per arm; higher t/s is faster)"
    for m in pp512 tg16 tg64 tg256; do
        o1=$(row_ts "$(blog C256)" "$m");    o2=$(row_ts "$(blog C256_r2)" "$m")
        n1=$(row_ts "$(blog C448)" "$m");    n2=$(row_ts "$(blog C448_r2)" "$m")
        om=$(mean2 "$o1" "$o2"); nm=$(mean2 "$n1" "$n2")
        d=$(awk -v o="$om" -v h="$nm" 'BEGIN{ if(o!="-"&&h!="-"&&o+0>0) printf "%+.2f%%",100*(h-o)/o; else print "n/a" }')
        say "  $m C256=${om} (${o1:-?}/${o2:-?}) C448=${nm} (${n1:-?}/${n2:-?}) C448-vs-C256=${d}"
    done
    say "  (ms/token = 1000/t_s)"
    local s1 s2 f1 f2
    for a in C256 C448 C256_r2 C448_r2; do
        s1=$(census_num "$(blog "$a")" submitted); f1=$(census_num "$(blog "$a")" flushes)
        say "  CENSUS $a: submitted=${s1:-?} flushes=${f1:-?} per-flush=$(awk -v s="${s1:-0}" -v f="${f1:-0}" 'BEGIN{ if(f+0>0) printf "%.3f", s/f; else print "n/a" }')"
    done
    s1=$(census_num "$(blog C256)" submitted); s2=$(census_num "$(blog C448)" submitted)
    f1=$(census_num "$(blog C256)" flushes);   f2=$(census_num "$(blog C448)" flushes)
    say "  CENSUS C448-minus-C256 (rep 1): submitted=$(awk -v a="$s2" -v b="$s1" 'BEGIN{ if(a!=""&&b!="") printf "%+d",a-b; else print "n/a" }') flushes=$(awk -v a="$f2" -v b="$f1" 'BEGIN{ if(a!=""&&b!="") printf "%+d",a-b; else print "n/a" }')"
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
        case " $ALL_ARMS " in *" $_a "*) ;; *) die "bench: '$_a' is not an arm" ;; esac
        NLOADS=$((NLOADS + 1))
    done
    [ "$NLOADS" -le 2 ] || die "$NLOADS model loads in ONE container invocation (<= 2); split the list."
fi

init_tree
if [ "$CMD" = compare ]; then
    compare || exit 3
    say "[$PFX compare] DONE"
    exit 0
fi
[ -f "$M1B" ] || die "$M1B missing (override with H1305_MODEL)"
lut_gate "$TREE_ABS/kernels" || { say "!! LUT gate failed -- no model load"; exit 1; }

say "== $PFX $CMD $(date -u +%Y-%m-%dT%H:%M:%SZ) container=$(hostname) arms=$ARMS =="
say "  tree $TREE_ABS rev=$REV"
say "    llama-bench=$(md5of "$TREE_ABS/llama-bench") libggml-gaudi.so=$(md5of "$TREE_ABS/libggml-gaudi.so")"
say "    build_rev.txt $(cat "$TREE_ABS/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
say "  model $M1B $(stat -c %s "$M1B" 2>/dev/null || echo '?') B"
for _f in tpc_func_lut.bin tpc_func_lut32.bin; do
    say "  LUT $TREE_ABS/kernels/$_f $(stat -c %s "$TREE_ABS/kernels/$_f" 2>/dev/null || echo MISSING) B md5=$(md5of "$TREE_ABS/kernels/$_f")"
done
say "  env at entry: $(env | grep -E '^(GGML_GAUDI_|GAUDI_)' | sort | tr '\n' ' ' | cut -c1-900)"

for _a in ${ARMS//,/ }; do
    run_arm "$_a" || exit 3
done
# No silent partial run: every requested arm must have reached its gates.
NREQ=0
for _a in ${ARMS//,/ }; do NREQ=$((NREQ + 1)); done
if [ "$ARMS_DONE" -ne "$NREQ" ]; then
    say "!! INCOMPLETE: $ARMS_DONE of $NREQ arms reached their gates -- this invocation is NOT a result"
    say "[$PFX $CMD $ARMS] FAILED arms_done=$ARMS_DONE arms_requested=$NREQ faults=$FAULTS"
    exit 3
fi
say "[$PFX $CMD $ARMS] DONE arms=$ARMS_DONE faults=$FAULTS"
exit 0
