#!/bin/bash
# h1370 -- the ~21 us cache-on per-pass row ladder, model-free.  ONE container
# invocation runs the whole ladder (each arm its own process; the backend's
# knobs are process-lifetime statics read once in the launcher constructor).
#
# AUTHORING: this file builds nothing and runs nothing on its own; copy it into
# the PROFILING tree (GGML_GAUDI_PROFILING=on, e.g. build_gaudi_prof) and run it
# INSIDE the device container.  The pass row needs the profiling build
# (GGML_GAUDI_PROFILE=<csv>); every arm also enables GGML_GAUDI_LAUNCH_TIMING
# (mailbox host poll census + L10 cache census) and GGML_GAUDI_SCAL_PASS_TIMING
# (host prep/unit/tail split).
#
#   ./h1370_probe.sh [arm ...]        (default: all arms, in the order below)
#
# Every arm runs `./gaudi-pass21-probe --ops N --k K --rows R --iters I --warmup W`
# with all inherited GGML_GAUDI_* / GAUDI_SUBMIT removed, then:
#   GGML_GAUDI_KERNEL_PATH=<tree>/kernels  GGML_GAUDI_REQUIRE_LUTS=1
#   GGML_GAUDI_LAUNCH=hlthunk  GGML_GAUDI_PROFILE=<csv>
#   GGML_GAUDI_LAUNCH_TIMING=1  GGML_GAUDI_SCAL_PASS_TIMING=1
# and exactly the arm's knob(s):
#
# Axis A (N identical fused rms_norm_scale_f32 launches in ONE graph/pass, the
# 27B's dominant norm shape K=5120 x 1, pass cache ON):
#   a_n01 a_n02 a_n04 a_n08 a_n13 a_n16
#     -> pass_us(N) = a + b*N; pass row a=N, b=chunks (expected 4 chunks/op at
#        this shape, 1 TPC).
# Axis C (the cache-off twin of the same rung; PASS_CACHE=0 rebuilds the pass):
#   c_n01 c_n08 c_n16
# Axis C diagnostic: the same N=8 cache pair with the S20 deferred-wait
# overlap off (GGML_GAUDI_BATCH_PIPE=0): the pass row is then a pure
# submit->wait of that pass, with no next-graph build or key fold folded
# into it (c_n08_p0on vs c_n08_p0off).
# Axis B (shape / chunk / TPC sweep at N=1, cache ON; RR=rows, K=hidden):
#   b_5120x1    k=5120 rows=1   (expects 4 chunks, 1 TPC)
#   b_256x4     k=256  rows=4   (expects 4 chunks, 1 TPC)
#   b_128x48    k=128  rows=48  (expects 14 chunks, 6 TPCs: 48 items / 8 floor)
#   b_128x48_p1 k=128  rows=48  GGML_GAUDI_TPC_PARTS=1 (1 TPC)
#   b_128x48_p16 k=128 rows=48  GGML_GAUDI_TPC_PARTS=16 GGML_GAUDI_MIN_ITEMS_PER_PART=0 (16 TPCs)
#   b_128x48_n04 k=128 rows=48  4 ops (multi-TPC slope check)
# Axis D (minimal-body / 1-work-item bound, cache ON; same 4-chunk pass as
# a_n01, so a_n01 - d_64x1 bounds the kernel body + 20 KiB data movement):
#   d_64x1      k=64 rows=1
#   d_64x1_n08  k=64 rows=1, 8 ops (minimal-body marginal per dispatch)
#
# Outputs under $H1370_OUT (default /mnt/run_logs/gaudi/h1370):
#   h1370_<arm>.<rev>.log    probe stdout/stderr + teardown census/timing
#   h1370_<arm>.<rev>.csv    GGML_GAUDI_PROFILE (pass rows: a=ops, b=chunks, c=bytes)
#
# Seams: H1370_TREE (default /mnt/build_gaudi -- run_device.sh --build-dir
# ../build_gaudi_prof mounts that tree there), H1370_OUT, H1370_ITERS (30),
# H1370_WARMUP (5).  A cache-on arm is gated on `L10 pass cache FINAL ... hits`
# > 0; every arm requires rc=0, the [H1370 CHECK] ok=1 and [H1370 PASS21] line,
# and exactly H1370_WARMUP+H1370_ITERS pass rows (one pass per graph, a=ops) in its CSV.
set -u

PFX=h1370
TREE="${H1370_TREE:-/mnt/build_gaudi}"
OUT="${H1370_OUT:-/mnt/run_logs/gaudi/h1370}"
ITERS="${H1370_ITERS:-30}"
WARMUP="${H1370_WARMUP:-5}"
BIN=./gaudi-pass21-probe
ALL_ARMS='a_n01 a_n02 a_n04 a_n08 a_n13 a_n16 c_n01 c_n08 c_n16 c_n08_p0on c_n08_p0off b_5120x1 b_256x4 b_128x48 b_128x48_p1 b_128x48_p16 b_128x48_n04 d_64x1 d_64x1_n08'

die() { echo "$PFX: $*" >&2; exit 1; }

arm_spec() {  # <arm> -> "OPS K ROWS CACHE [extra env...]"
    case "$1" in
        a_n01)         echo "1 5120 1 1" ;;
        a_n02)         echo "2 5120 1 1" ;;
        a_n04)         echo "4 5120 1 1" ;;
        a_n08)         echo "8 5120 1 1" ;;
        a_n13)         echo "13 5120 1 1" ;;
        a_n16)         echo "16 5120 1 1" ;;
        c_n01)         echo "1 5120 1 0" ;;
        c_n08)         echo "8 5120 1 0" ;;
        c_n16)         echo "16 5120 1 0" ;;
        c_n08_p0on)    echo "8 5120 1 1 GGML_GAUDI_BATCH_PIPE=0" ;;
        c_n08_p0off)   echo "8 5120 1 0 GGML_GAUDI_BATCH_PIPE=0" ;;
        b_5120x1)      echo "1 5120 1 1" ;;
        b_256x4)       echo "1 256 4 1" ;;
        b_128x48)      echo "1 128 48 1" ;;
        b_128x48_p1)   echo "1 128 48 1 GGML_GAUDI_TPC_PARTS=1" ;;
        b_128x48_p16)  echo "1 128 48 1 GGML_GAUDI_TPC_PARTS=16 GGML_GAUDI_MIN_ITEMS_PER_PART=0" ;;
        b_128x48_n04)  echo "4 128 48 1" ;;
        d_64x1)        echo "1 64 1 1" ;;
        d_64x1_n08)    echo "8 64 1 1" ;;
        *) return 1 ;;
    esac
}

ARMS="$*"
[ -n "$ARMS" ] || ARMS="$ALL_ARMS"

[ -d "$TREE" ] || die "no such tree: $TREE"
TREE_ABS="$(cd "$TREE" && pwd -P)" || die "cannot enter $TREE"
cd "$TREE_ABS" || exit 1
[ -x "$BIN" ] || die "$TREE_ABS/$BIN missing or not executable (build gaudi-pass21-probe, profiling tree)"
[ -f build_rev.txt ] || die "$TREE_ABS has no build_rev.txt"
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV=unknown
for _f in tpc_func_lut.bin tpc_func_lut32.bin; do
    [ -s "$TREE_ABS/kernels/$_f" ] || die "LUT missing: kernels/$_f"
done
mkdir -p "$OUT" || die "cannot create $OUT"

# never inherit a knob: every GGML_GAUDI_* and GAUDI_SUBMIT is removed per arm
UNSET_ARGS=()
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    UNSET_ARGS+=(-u "$_k")
done
UNSET_ARGS+=(-u GAUDI_SUBMIT)
export LD_LIBRARY_PATH="$TREE_ABS:/usr/local/lib"

say() { echo "$@" | tee -a "$SUMLOG"; }

SUMLOG="$OUT/${PFX}_summary.$REV.log"
say "== $PFX $(date -u +%Y-%m-%dT%H:%M:%SZ) tree=$TREE_ABS rev=$REV container=$(hostname) arms=$ARMS =="
say "  binaries: gaudi-pass21-probe=$(md5sum "$BIN" 2>/dev/null | awk '{print $1}') libggml-gaudi.so=$(md5sum libggml-gaudi.so 2>/dev/null | awk '{print $1}')"
say "  iters=$ITERS warmup=$WARMUP"

FAULTS=0
for a in $ARMS; do
    spec="$(arm_spec "$a")" || die "unknown arm '$a' (want: $ALL_ARMS)"
    set -- $spec
    ops=$1; k=$2; rows=$3; cache=$4; shift 4
    extra=("$@")
    log="$OUT/${PFX}_${a}.$REV.log"
    csv="$OUT/${PFX}_${a}.$REV.csv"
    rm -f "$log" "$csv"
    run_env=("GGML_GAUDI_KERNEL_PATH=$TREE_ABS/kernels" "GGML_GAUDI_REQUIRE_LUTS=1"
             "GGML_GAUDI_LAUNCH=hlthunk" "GGML_GAUDI_PASS_CACHE=$cache"
             "GGML_GAUDI_PROFILE=$csv" "GGML_GAUDI_LAUNCH_TIMING=1"
             "GGML_GAUDI_SCAL_PASS_TIMING=1" ${extra[@]+"${extra[@]}"})
    env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${run_env[@]+"${run_env[@]}"} \
        "$BIN" --ops "$ops" --k "$k" --rows "$rows" --iters "$ITERS" --warmup "$WARMUP" > "$log" 2>&1
    rc=$?
    cfgline="$(grep -a '^\[H1370 CFG\]' "$log" | tail -1)"
    chkline="$(grep -a '^\[H1370 CHECK\]' "$log" | tail -1)"
    passline="$(grep -a '^\[H1370 PASS21\]' "$log" | tail -1)"
    l10="$(grep -a 'L10 pass cache FINAL:' "$log" | tail -1 | sed 's/^\[gaudi-timing\] --- //')"
    mb="$(grep -a 'mailbox host:' "$log" | tail -1 | sed 's/^\[gaudi-timing\] --- //')"
    spt="$(grep -a '^\[scal-pass-timing\]' "$log" | tail -1)"
    chunkline="$(grep -a -e '--- chunks:' "$log" | tail -1 | sed 's/^\[gaudi-timing\] --- //')"
    npass=$(grep -a -c '^pass,' "$csv" 2>/dev/null || true)
    npass=${npass:-0}
    rowstat="$(awk -v want="$ops" -F, '$1=="pass"{n++; s+=$4; if(n==1||$4<mn)mn=$4; if(n==1||$4>mx)mx=$4; b[$6]++; if($5!=want) bada++}
                       END{if(!n){print "n=0"; exit}
                           printf "n=%d mean=%.2f min=%.2f max=%.2f a_want=%s bada=%d b=", n, s/n, mn, mx, want, bada+0;
                           for(k in b) printf "%s:%d ", k, b[k]}' "$csv" 2>/dev/null | sed 's/ $//')"
    [ -n "$rowstat" ] || rowstat="n=0"

    bad=0
    [ "$rc" -eq 0 ] || bad=1
    printf '%s\n' "$chkline" | grep -q 'ok=1$' || bad=1
    printf '%s\n' "$passline" | grep -q 'ok=1$' || bad=1
    [ "$npass" -eq "$((ITERS + WARMUP))" ] || bad=1
    printf '%s\n' "$rowstat" | grep -q ' bada=0 ' || bad=1
    if [ "$cache" = 1 ]; then
        printf '%s\n' "$l10" | grep -Eq 'FINAL: [1-9][0-9]* hits' || bad=1
    fi
    say "ARM $a rev=$REV rc=$rc cache=$cache ops=$ops k=$k rows=$rows passrows=$npass result=$([ $bad -eq 0 ] && echo ok || echo fault)"
    say "  CFG   $cfgline"
    say "  CHECK $chkline"
    say "  PASS21 $passline"
    say "  ROWS  pass $rowstat"
    say "  L10   ${l10:-none}"
    say "  MAIL  ${mb:-none}"
    say "  SPT   ${spt:-none}"
    say "  CHUNKS $chunkline"
    if [ "$bad" -ne 0 ]; then
        FAULTS=$((FAULTS + 1))
        say "  !! FAULT detail: $(grep -aE 'FAIL|ERROR|not completed|STALLED|Segmentation|Aborted' "$log" | tail -3 | tr '\n' ' ')"
    fi
done
say "[$PFX DONE] faults=$FAULTS arms=$(echo $ARMS | wc -w)"
[ "$FAULTS" -eq 0 ]
