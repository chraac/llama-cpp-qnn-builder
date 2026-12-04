#!/bin/bash
# h1287 -- the launcher's host-time split at the default fan-out and at 24 parts
# (plan plans/h1287-lpre-split-at-24-parts-handover.md).  ZERO build, ZERO sync.
# AUTHORING: this file builds nothing and runs nothing on its own; it is moved
# into the card's build tree and run INSIDE the device container (cwd
# /mnt/build_gaudi).  It writes only under $RUN_LOG_PATH/gaudi.
#
# One question: how much more host time does the launcher spend per launch at
# 24 parts, and in which of the five l_pre segments.  Seven arms, one process
# each, never two at once (the 14 GB card host); the caller batches <= 2 arms
# per container invocation (h1251's measured cap):
#
#   arm <tree> <arm>[,<arm>...]     run the named arms (<= 2)
#   stub                            self-test the whole harness against a fake
#                                   tree + fake llama-bench (no card, no model)
#
# Arms (llama-bench -m models/Qwen3.8-27B-q4.gguf -p 256 -n 64 -r 3 -ngl 99 -lm dio):
#   D_off   PASS_CACHE=0                       build path at the shipped fan-out
#   D_on    PASS_CACHE=1                       hit path at the shipped fan-out
#   G24_off GGML_GAUDI_DECODE_PARTS=24  PASS_CACHE=0
#   G24_on  GGML_GAUDI_DECODE_PARTS=24  PASS_CACHE=1
#   Q24_off GGML_GAUDI_Q4_DECODE_PARTS=24 PASS_CACHE=0
#   Q24_on  GGML_GAUDI_Q4_DECODE_PARTS=24 PASS_CACHE=1
#   P8_off  GGML_GAUDI_DECODE_PARTS=8   PASS_CACHE=0   (ties to the 8-partition row)
#
# Every arm: BASE_ENV (KERNEL_PATH=$TREE/kernels, REQUIRE_LUTS=1, LAUNCH=hlthunk,
# PASS_CACHE=1) + GGML_GAUDI_LPRE_SPLIT=$OUT/h1287_lpre_<arm>.csv +
# GGML_GAUDI_LAUNCH_TIMING=1 + the arm's knob.  Every inherited GGML_GAUDI_* is
# removed first (compose forwards unset knobs as empty strings).
#
# Per arm the driver records: the l_pre CSV "seg,ALL,..." row; the LAUNCH_TIMING
# bucket lines (us/launch, us/call, calls) and the L10 census / pass-cache FINAL;
# the bench pp256 and tg64 rows; the binary build line; the card attestation; and
# the MOCK / fault scan.
#
# THE MIXED PAIR (h1287, the narrow-build rev trap): the card tree pairs a
# llama-bench executable built at 54c75e6dfb with the MME lane's 20:39 rebuild of
# libggml-gaudi.so (the launcher: l_pre + LAUNCH_TIMING) attributed to
# build_rev.txt = e5f9c6851e.  Log names carry BOTH.  A pair md5 mismatch or a
# bench build line that is not EXPECT_BENCH_BUILD STOPS before any model load.
#
# A hard-fault string, a MOCK line, a missing card attestation, a non-zero rc, a
# missing l_pre row or a pass-cache regime violation STOPS the invocation at the
# first occurrence -- no retry, no next arm.
#
# Test seam: H1287_TREE, H1287_OUT, H1287_SKIP_PAIR=1, H1287_NOLUT=1.
set -u

PFX=h1287
M27=models/Qwen3.8-27B-q4.gguf
BENCH_ARGS='-p 256 -n 64 -r 3 -ngl 99 -lm dio'
EXPECT_BENCH_BUILD="${H1287_EXPECT_BENCH:-54c75e6dfb}"
EXPECT_GAUDI_MD5="${H1287_EXPECT_GAUDI_MD5:-9ab809109f840aa03f79c4b013e5376d}"
HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|no usable device|device reset|repack: reading the weight back failed|upload failed|submit_at: ioctl failed|staging_upload submit rejected|Device or resource busy|hlthunk_device_memory_alloc failed|needs a TPC LUT payload|std::bad_alloc|Segmentation fault|Aborted \(core'
ALL_ARMS='D_off D_on G24_off G24_on Q24_off Q24_on P8_off'

TREE_ABS=''
OUT=''
REV_TREE=''
REV_BENCH="$EXPECT_BENCH_BUILD"
SUMLOG=''
N=0
FAULTS=0

usage() {
    sed -n '2,/^set -u/p' "$0" | sed -n 's/^# \{0,1\}//p'
    echo
    echo "arms: $ALL_ARMS"
    echo "usage: $0 arm <tree> <arm>[,<arm>...]   |   $0 stub"
}

die() { echo "$PFX: $*" >&2; exit 1; }

strip_ansi() { sed -E 's/\x1b\[[0-9;]*m//g' "$1"; }
md5of() { md5sum "$1" 2>/dev/null | awk '{print $1}'; }
last_line() { grep -a -F -- "$2" "$1" | tail -1; }

# The exact one-knob-plus-cache diff for an arm (empty for none).
arm_knob() {
    case "$1" in
        D_off)   printf '%s\n' 'GGML_GAUDI_PASS_CACHE=0' ;;
        D_on)    printf '%s\n' 'GGML_GAUDI_PASS_CACHE=1' ;;
        G24_off) printf '%s\n' 'GGML_GAUDI_DECODE_PARTS=24 GGML_GAUDI_PASS_CACHE=0' ;;
        G24_on)  printf '%s\n' 'GGML_GAUDI_DECODE_PARTS=24 GGML_GAUDI_PASS_CACHE=1' ;;
        Q24_off) printf '%s\n' 'GGML_GAUDI_Q4_DECODE_PARTS=24 GGML_GAUDI_PASS_CACHE=0' ;;
        Q24_on)  printf '%s\n' 'GGML_GAUDI_Q4_DECODE_PARTS=24 GGML_GAUDI_PASS_CACHE=1' ;;
        P8_off)  printf '%s\n' 'GGML_GAUDI_DECODE_PARTS=8 GGML_GAUDI_PASS_CACHE=0' ;;
        *) return 1 ;;
    esac
}
cache_on_arm() { case "$1" in D_on|G24_on|Q24_on) return 0 ;; *) return 1 ;; esac; }

lut_gate() {   # <tree>
    [ "${H1287_NOLUT:-0}" = 1 ] && return 0
    local kd="$1/kernels"
    [ -s "$kd/tpc_func_lut.bin" ]   || { echo "  !! LUT MISSING $kd/tpc_func_lut.bin -- refusing any model load" >&2; return 1; }
    [ -s "$kd/tpc_func_lut32.bin" ] || { echo "  !! LUT MISSING $kd/tpc_func_lut32.bin -- refusing any model load" >&2; return 1; }
    [ "$(stat -c %s "$kd/tpc_func_lut.bin")" -ge 868352 ] || { echo "  !! tpc_func_lut.bin < 0xD4000 B -- refusing" >&2; return 1; }
    return 0
}

# Tree gate + BASE_ENV.  Called once per invocation.
init_tree() {
    TREE_ABS="${H1287_TREE:-$1}"
    [ -n "$TREE_ABS" ] || die "need a build tree"
    [ -d "$TREE_ABS" ] || die "no such build tree: $TREE_ABS"
    TREE_ABS="$(cd "$TREE_ABS" && pwd -P)" || die "cannot enter $TREE_ABS"
    cd "$TREE_ABS" || exit 1
    [ -f build_rev.txt ] || die "$TREE_ABS has no build_rev.txt (is this a build tree?)"
    [ -x ./llama-bench ] || die "$TREE_ABS/llama-bench missing or not executable"
    [ -f "$M27" ] || die "$TREE_ABS/$M27 missing"
    REV_TREE="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
    [ -n "$REV_TREE" ] || REV_TREE=unknown
    OUT="${H1287_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi}"
    mkdir -p "$OUT" || die "cannot create $OUT"
    export LD_LIBRARY_PATH="$TREE_ABS:${LD_LIBRARY_PATH:-}"
    BASE_ENV=(GGML_GAUDI_KERNEL_PATH="$TREE_ABS/kernels" GGML_GAUDI_REQUIRE_LUTS=1
              GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_PASS_CACHE=1)
    # remove every inherited GGML_GAUDI_* and the transport override
    UNSET_ARGS=()
    for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
        UNSET_ARGS+=(-u "$_k")
    done
    UNSET_ARGS+=(-u GAUDI_SUBMIT)
    SUMLOG="$OUT/${PFX}_summary.$REV_BENCH-$REV_TREE.log"
    lut_gate "$TREE_ABS" || die "LUT gate failed -- no model load"
}

say() { echo "$@" | tee -a "$SUMLOG"; }

# The mixed-pair gate (card only): the launcher must be the pinned library and
# the bench must be the pinned executable, or the run is not this plan's.
pair_gate() {
    [ "${H1287_SKIP_PAIR:-0}" = 1 ] && { say "  PAIR gate skipped (test seam)"; return 0; }
    local bmd gmd
    bmd="$(md5of ./llama-bench)"
    gmd="$(md5of ./libggml-gaudi.so)"
    say "  PAIR llama-bench md5=$bmd libggml-gaudi.so md5=$gmd build_rev.txt=$REV_TREE"
    [ "$bmd" = "d50bd559c35b487937bdd4f5fb72a0c0" ] || { say "  !! llama-bench md5 != d50bd559c35b487937bdd4f5fb72a0c0 -- STOP (mixed pair moved)"; return 1; }
    [ "$gmd" = "$EXPECT_GAUDI_MD5" ] || { say "  !! libggml-gaudi.so md5 != $EXPECT_GAUDI_MD5 -- STOP (mixed pair moved)"; return 1; }
    return 0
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

# One arm, one process.  Returns non-zero on any gate failure.
run_arm() {
    local a=$1 knob log csv rc att mock fault lprerow pcn pcfin bench_build
    knob="$(arm_knob "$a")" || { echo "$PFX: unknown arm '$a'" >&2; return 2; }
    log="$OUT/${PFX}_${a}.$REV_BENCH-$REV_TREE.log"
    csv="$OUT/${PFX}_lpre_${a}.csv"
    N=$((N + 1))
    rm -f "$log" "$csv"
    # shellcheck disable=SC2086
    EXTRA=($knob GGML_GAUDI_LPRE_SPLIT="$csv" GGML_GAUDI_LAUNCH_TIMING=1)
    merge_env "${EXTRA[@]}"

    say ""
    say "== arm $a ($N): knob=[$knob] cache=$(cache_on_arm "$a" && echo ON || echo OFF) =="
    say "  CMD: env -u(all GGML_GAUDI_*) ${RUN_ENV[*]} ./llama-bench -m $M27 $BENCH_ARGS"
    env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
        ./llama-bench -m "$M27" $BENCH_ARGS > "$log" 2>&1
    rc=$?

    att=ok;  grep -aq '\[gaudi-device\] hlthunk launcher: card' "$log" || att=NO_ATTEST
    mock=$(grep -a -c 'MOCK launcher' "$log")
    [ "$mock" -gt 0 ] && att=MOCK
    fault=$(grep -aEc "$HARD_RE" "$log")
    bench_build="$(grep -a -m1 -E '(^| )build: ' "$log" | sed 's/.*build: //')"

    say "  RUN rc=$rc log=$(basename "$log")"
    say "  BUILD ${bench_build:-NONE}"
    say "  ATTEST $(last_line "$log" 'hlthunk launcher: card')"
    say "  SCAN mock=$mock fault=$fault"

    # --- the l_pre CSV row (one per process) --------------------------------
    lprerow="$(grep -a '^seg,ALL,' "$csv" 2>/dev/null | tail -1)"
    say "  LPRE $(basename "$csv"): ${lprerow:-MISSING}"
    [ -n "$lprerow" ] || { say "  !! no l_pre row in $csv"; }

    # --- LAUNCH_TIMING: the per-call bill (last block wins) ------------------
    local b
    for b in build stage compute host_map unmap submit wait unmap_cb unmap_stg unmap_cpy unmap_d2h; do
        say "  TIMING $(last_line "$log" "] $b " | sed 's/^\[gaudi-timing\] //')"
    done
    say "  CENSUS $(last_line "$log" 'L10 census:' | sed 's/.*--- L10 census: //; s/ ---$//')"
    say "  MULTICACHE $(last_line "$log" 'L10 multicache:' | sed 's/.*--- L10 multicache: //; s/ ---$//')"
    say "  CHUNKS $(last_line "$log" '--- chunks:' | sed 's/.*--- chunks: //; s/ ---$//')"
    say "  DEPS $(last_line "$log" '--- deps:' | sed 's/.*--- deps: //; s/ ---$//')"
    say "  PCFINAL $(last_line "$log" 'L10 pass cache FINAL' | sed 's/.*--- L10 pass cache FINAL: //; s/ ---$//')"
    say "  PCPROD $(last_line "$log" 'graph(s) stored' | sed 's/^\[gaudi-pass-cache\] //')"
    say "  PCFIRST $(last_line "$log" 'first hit:' | sed 's/^\[gaudi-pass-cache\] //')"

    # --- bench result rows --------------------------------------------------
    say "  BENCH_PP $(grep -a ' pp256 ' "$log" | tail -1)"
    say "  BENCH_TG $(grep -a ' tg64 ' "$log" | tail -1)"

    # --- gates --------------------------------------------------------------
    local bad=0
    [ "$rc" -eq 0 ] || { say "  !! rc=$rc"; bad=1; }
    [ "$att" = ok ] || { say "  !! attestation=$att"; bad=1; }
    [ "$fault" -eq 0 ] || { say "  !! fault strings=$fault"; bad=1; }
    [ -n "$lprerow" ] || bad=1
    printf '%s' "${bench_build:-}" | grep -aq "$EXPECT_BENCH_BUILD" || { say "  !! bench build line is not $EXPECT_BENCH_BUILD"; bad=1; }
    grep -aq ' tg64 ' "$log" || { say "  !! no tg64 bench row"; bad=1; }
    pcn=$(grep -a -c '\[gaudi-pass-cache\]' "$log")
    pcfin=$(grep -a -c 'L10 pass cache FINAL' "$log")
    if cache_on_arm "$a"; then
        [ "$pcfin" -ge 1 ] || { say "  !! cache requested ON but no FINAL line"; bad=1; }
    else
        { [ "$pcn" -eq 0 ] && [ "$pcfin" -eq 0 ]; } || { say "  !! cache requested OFF but cache lines exist ($pcn/$pcfin)"; bad=1; }
    fi
    if [ "$bad" -ne 0 ]; then
        FAULTS=$((FAULTS + 1))
        say "ARM $a rev_bench=$REV_BENCH rev_tree=$REV_TREE rc=$rc att=$att fault=$fault RESULT=fault"
        say "[$PFX arm $a] STOPPED faults=$FAULTS"
        return 1
    fi
    say "ARM $a rev_bench=$REV_BENCH rev_tree=$REV_TREE rc=$rc att=ok fault=0 RESULT=ok"
    return 0
}

# ---------------------------------------------------------------------------
# stub: exercise the whole harness against a fake tree + fake llama-bench.
# ---------------------------------------------------------------------------
write_fake_bench() {   # <path>
    cat > "$1" <<'FAKE_EOF'
#!/bin/bash
# fake llama-bench: synthetic, deterministic; honours the arm's knobs so the
# harness exercises env plumbing, CSV extraction and the pass-cache regime.
g=24; [ -n "${GGML_GAUDI_DECODE_PARTS:-}" ] && g=${GGML_GAUDI_DECODE_PARTS}
q=24; [ -n "${GGML_GAUDI_Q4_DECODE_PARTS:-}" ] && q=${GGML_GAUDI_Q4_DECODE_PARTS}
case "${GGML_GAUDI_PASS_CACHE:-}" in ''|0) on=0 ;; *) on=1 ;; esac
# segment values drift with the fan-out so the stub is not all-identical
plan=$(awk -v g="$g" 'BEGIN{printf "%.3f", 3.416 + (g-8)*0.012}')
parts=$(awk -v g="$g" 'BEGIN{printf "%.3f", 0.809 + (g-8)*0.008}')
n=19000
echo "build: 54c75e6dfb (13775)"
echo "[gaudi-device] hlthunk launcher: card \"HL225\", device_id 0x1020, fd 4, 95.2 GiB HBM, SRAM 49152 KiB, TPC mask 0xffffff"
if [ "$on" = 1 ]; then
  echo "[gaudi-pass-cache] 1 graph(s) stored, 0 hits, 1 misses, 1 keys"
  echo "[gaudi-pass-cache] first hit: 1 pass(es), 180 chunks, 313-word record, 1 fill(s), at pass 833"
else
  echo "[gaudi-pass-cache] 0 graph(s) stored, 0 hits, 0 misses, 0 keys" >/dev/null
fi
echo "[gaudi-timing] --- hlthunk launcher: $n launches ---"
for pair in "build 3.1 20.7 7626" "stage 0.4 28.5 676" "compute 0.0 0.0 0" "host_map 0.2 451.9 20" "unmap 0.0 0.0 0" "submit 22.2 10.9 104547" "wait 557.5 273.4 104547" "unmap_cb 0.0 167.6 4" "unmap_stg 0.1 1123.6 3" "unmap_cpy 0.0 204.3 4" "unmap_d2h 0.0 0.0 0"; do
  set -- $pair; printf '[gaudi-timing] %-8s %9.1f us/launch (%8.1f us/call, %s calls)\n' "$1" "$2" "$3" "$4"
done
echo "[gaudi-timing] --- L10 census: 50819 graphs, submitted 3775399 chunks, 296294 ops over 51265 flushes, 382 host fills; refused: 0 holds, 290 repack-gen, 0 xgen, 0 caps ---"
echo "[gaudi-timing] --- L10 multicache: 1.009 passes/graph, 0 multi-pass stored, 0 multi-pass hit ---"
if [ "$on" = 1 ]; then
  echo "[gaudi-timing] --- L10 pass cache FINAL: 49601 hits, 1218 misses (97.60 % hit), 928 stored, 353 keys ---"
else
  echo "[gaudi-timing] --- L10 pass cache FINAL: 0 hits, 0 misses (0.00 % hit), 0 stored, 0 keys ---" >/dev/null
fi
echo "[gaudi-timing] --- chunks: 3775399 total, 120000 publish, 1250000 wait, 2405399 op ---"
echo "[gaudi-timing] --- deps: 5000000 edges, 6290000 wait words over 51265 passes (97.5 edges/pass, 122.7 words/pass) ---"
printf '| qwen35 27B Q4_0                |  14.63 GiB |    27.32 B | GAUDI      |  99 |        dio |            pp256 |        42.10 ± 0.40 |\n'
printf '| qwen35 27B Q4_0                |  14.63 GiB |    27.32 B | GAUDI      |  99 |        dio |            tg64 |         17.59 ± 0.08 |\n'
if [ -n "${GGML_GAUDI_LPRE_SPLIT:-}" ] && [ "${GGML_GAUDI_LPRE_SPLIT}" != 1 ] && [ "${GGML_GAUDI_LPRE_SPLIT}" != csv ]; then
  {
    echo "#h579 l_pre internal split, cyc/us 2.500"
    echo "seg,op,n,l_pre_deps_us,l_pre_idx_us,l_pre_plan_us,l_pre_emit_us,l_pre_parts_us,l_pre_total_us"
    printf 'seg,ALL,%s,0.619,0.685,%s,0.419,%s,%.3f\n' "$n" "$plan" "$parts" "$(awk -v a="$plan" -v b="$parts" 'BEGIN{print 0.619+0.685+a+0.419+b}')"
  } > "$GGML_GAUDI_LPRE_SPLIT"
fi
exit 0
FAKE_EOF
    chmod +x "$1"
}

run_stub() {
    local st; st="$(mktemp -d "${TMPDIR:-/tmp}/h1287stub.XXXXXX")" || die "mktemp failed"
    mkdir -p "$st/models" "$st/kernels" "$st/out"
    printf 'e5f9c6851e\n' > "$st/build_rev.txt"
    : > "$st/models/Qwen3.8-27B-q4.gguf"
    dd if=/dev/zero of="$st/kernels/tpc_func_lut.bin"   bs=1000 count=900 2>/dev/null
    dd if=/dev/zero of="$st/kernels/tpc_func_lut32.bin" bs=1000 count=1   2>/dev/null
    write_fake_bench "$st/llama-bench"
    H1287_TREE="$st" H1287_OUT="$st/out" H1287_SKIP_PAIR=1 \
        init_tree "$st"
    say "== $PFX STUB (self-test; no card, no model) tree=$TREE_ABS out=$OUT =="
    local a rc=0
    for a in $ALL_ARMS; do
        run_arm "$a" || { rc=1; break; }
    done
    say "[$PFX stub] DONE arms=$N faults=$FAULTS"
    if [ "$rc" -eq 0 ] && [ "$FAULTS" -eq 0 ]; then
        echo "STUB PASS (all $N arms clean)"
        rm -rf "$st"
        return 0
    fi
    echo "STUB FAIL (tree kept at $st)"
    return 1
}

# ---------------------------------------------------------------------------
# dispatch
# ---------------------------------------------------------------------------
CMD="${1:-}"
case "$CMD" in
    arm|stub) ;;
    ''|help|-h|--help) usage; exit 2 ;;
    *) echo "$PFX: unknown subcommand '$CMD'" >&2; usage; exit 2 ;;
esac

if [ "$CMD" = stub ]; then
    run_stub
    exit $?
fi

TREE="${2:-}"
ARMS="${3:-}"
[ -n "$TREE" ] || { echo "$PFX: need a build tree" >&2; usage; exit 2; }
[ -n "$ARMS" ] || { echo "$PFX: need an arm list" >&2; usage; exit 2; }

NLOADS=0
for _a in ${ARMS//,/ }; do
    NLOADS=$((NLOADS + 1))
    arm_knob "$_a" >/dev/null || die "unknown arm '$_a'"
done
[ "$NLOADS" -le 2 ] || die "$NLOADS arms = $NLOADS x 27B loads in ONE container; the host has 14 GB RAM (<= 2 per invocation). Split the list."

init_tree "$TREE"
pair_gate || { say "[$PFX arm $ARMS] STOPPED pair-gate"; exit 4; }

say "== $PFX $(date -u +%Y-%m-%dT%H:%M:%SZ) tree=$TREE_ABS =="
say "  rev_bench=$REV_BENCH (llama-bench self-reported build; the executable actually run)"
say "  rev_tree=$REV_TREE (build_rev.txt; names the MME lane's narrow rebuild of libggml-gaudi.so)"
say "  binaries: llama-bench=$(md5of ./llama-bench) libggml-gaudi.so=$(md5of ./libggml-gaudi.so) llama-cli=$(md5of ./llama-cli)"
say "  model $M27 $(stat -c %s "$M27" 2>/dev/null || echo '?') B"
say "  LUT $(stat -c %s "$TREE_ABS/kernels/tpc_func_lut.bin" 2>/dev/null || echo '?') B"
say "  harness env: KERNEL_PATH=$TREE_ABS/kernels REQUIRE_LUTS=1 LAUNCH=hlthunk PASS_CACHE=1 (+ per-arm knob)"
say "  arms=$ARMS (<= 2 loads)"
for _a in ${ARMS//,/ }; do
    run_arm "$_a" || exit 3
done
say "[$PFX arm $ARMS] DONE arms=$N faults=$FAULTS"
exit 0
