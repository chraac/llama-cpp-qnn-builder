#!/bin/bash
# h1331 -- the scal-pass ablation ladder as an IN-CONTAINER runner. ONE arm per
# invocation; every arm is a BURST SWEEP at K = 4, 16, 64, 200 of the h1325
# price rung (`gaudi-bringup h1325_price`). This replaces the print-only
# h1331_ablation.sh, which produced no usable numbers for two measured reasons:
#
#  1. THE BURST. The old ladder ran every arm at GAUDI_H1325_BURST=1. One
#     sample was one pass, so the wait was a single sync-object poll with a
#     ~61.8 us floor and all nine scal arms read 63.7-64.4 us whether they held
#     1, 2 or 8 dependent kernels -- everything sat inside the poll's shadow.
#     The rung's burst submits K passes back to back, waits ONCE and divides
#     the sample by K, so the poll floor is paid once per K passes and the
#     per-pass figure is the slope against K.
#  2. THE LOG NAME. The old ladder put each arm's whole recipe in the `--`
#     command, and run_device.sh derives its log file name from that command
#     (`_cmd_log_name=$(printf '%s' "$_cmd" | tr ' /' '__')`, run_device.sh:336).
#     The `legacy` arms' env prefix was 344 characters, the derived name
#     exceeded the 255-byte file-name limit, the log redirection failed, the
#     rung never started, and the ladder stopped there. This runner puts only a
#     short command in `--` and writes its own per-K logs under $OUT.
#
# HOST-SIDE ONE-LINER (copy this script into build_gaudi/ first; run_device.sh
# syncs build_gaudi/ and only three files out of docker-gaudi/):
#   cp docker-gaudi/h1331_probe.sh build_gaudi/
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi -- \
#       env H1331_OUT=/mnt/run_logs/gaudi/h1331_759adaa3e1 \
#           GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
#           timeout 1800 ./h1331_probe.sh <arm>
# The `--` command is 146 characters for the longest arm (`legacy_chain_a_d8`);
# run_device.sh's `tr ' /' '__'` preserves the length, and the appended
# `.<build_rev>.log` is 15 more (a 10-char rev) -> 161 bytes, far below 255.
#
# ARMS, in ladder order (ONE arm per invocation):
#   floor                    the launch floor (the rung forces R=E=C=1)
#   notail                   base minus the protocol chunk
#   oneeng_d2 / _d4 / _d8    D dependent descriptors in ONE static list
#   sep_d2 / _d4 / _d8       D one-descriptor lists in ONE program
#   legacy_e<E>_c<C>         the legacy control: E engines x C chunks in one
#                            command stream, one session CS wait;
#                            E in 1,2,4,8,24 and C in 1,7
#   legacy_chain_a_d2/_d4/_d8  D dependent kernels, D command streams, one wait
#   legacy_chain_b_d2/_d4/_d8  D dependent kernels, ONE command stream, one wait
#   notail_launch            notail + scal_pass_bracket::launch (the burst-able
#                            twin of base_launch)
#   notail_dispatch          notail + scal_pass_bracket::dispatch (the burst-able
#                            twin of base_dispatch)
#   base                     the full production-shaped pass (protocol chunk)
#   base_launch              base + the vendor per-launch bracket
#   base_dispatch            base + the per-dispatch bracket
# base/base_launch/base_dispatch carry the protocol chunk, so the rung refuses
# a burst > 1 for them: they run at K = 1 only and the summary prints k1=.
#
# THE SWEEP (every other arm): one `gaudi-bringup h1325_price` process per K in
#   K = 4 16 64 200
# with its own log $OUT/<arm>_k<K>.log. The rung bounds the sync object at
# 16000 increments: (WARMUP + REPS) x n_ops x K <= 16000 (n_ops is the arm's
# kernel count per pass; the rung counts the warmup reps too). REPS is the
# largest value up to 20 that fits; when even REPS=1 does not fit (a large
# legacy shape at a large K), REPS floors at 1 and the rung's own
# 16000-increment refusal (exit 2) is recorded as that K's failure.
# WARMUP is 3 at K <= 16 and 2 above. n_ops per arm: floor / notail /
# notail_launch / notail_dispatch / base* = 1; oneeng / sep / legacy_chain_* =
# D; legacy = E x C (rounds stays 1).
#
# OUTPUT: one summary line per arm. `pass_us med` is the rung's [H1325 PRICE]
# line's `pass_us med`, already divided by the burst:
#   [H1331 SUMMARY] arm=<arm> k4=<us> k16=<us> k64=<us> k200=<us> \
#       slope_64_200=<us> ok=<0|1>
# K = 1 arms print `k1=<us>` instead of the four k fields. A K with no timed
# samples (e.g. the rung refused the shape) prints -1. slope_64_200 is
# k64 - k200 -- how much of the poll floor still contributes at K = 64 -- or
# `na` when either is -1. An arm is ok=1 only if EVERY K exited 0 and its
# [H1325 OUT] line says `bad_slots=0 bad_elems=0 read=ok`.
#
# ENVIRONMENT PER ARM (set here, never inherited):
#   every arm   GGML_GAUDI_TPC_LAUNCH_FORM and GGML_GAUDI_SCAL_PASS_BARRIERS
#               unset. The rung refuses a non-vendor launch form, and it builds
#               through the PURE scal_tpc_pass_build, which resolves the bracket
#               from scal_pass_opts (the GGML_GAUDI_SCAL_PASS_BARRIERS override
#               lives in scal_tpc_pass_submit, which the rung never calls). So
#               the new arms set opts.bracket directly and the knob stays off.
#   legacy*     GAUDI_SUBMIT=legacy; GGML_GAUDI_SCAL_OPERANDS, _SCAL_COPY and
#               _SCAL_PASS unset (a legacy CS never retires under scal_init, B1)
#   scal arms   GAUDI_SUBMIT unset
#   per K       GAUDI_H1325_ARM / _BURST / _REPS / _WARMUP and the arm's
#               _DESC (oneeng, sep, legacy_chain_*) or _ENGINES/_CHUNKS (legacy)
# Output directory: H1331_OUT (default /mnt/run_logs/gaudi/h1331, under the
# mounted run_logs root, so run_device.sh fetches the per-K logs too).
#
# FAILURE PATHS (each a distinct message; the sweep continues so the remaining
# Ks are still evidence, the arm summary prints ok=0 and the script exits 3):
#   unknown arm          `[H1331 FAIL] unknown arm '<a>' ...` (exit 2)
#   non-zero K           `[H1331 FAIL] arm=<a> k=<K> gaudi-bringup exited rc=<n> ...`
#   failed output check  `[H1331 FAIL] arm=<a> k=<K> output check failed: <[H1325 OUT] line>`
#   missing log          `[H1331 FAIL] arm=<a> k=<K> missing log <path>`
# A per-process hang is a non-zero K via `timeout` (exit 124).
#
# Test seams: H1331_TREE (default /mnt/build_gaudi), H1331_OUT,
# H1331_K_TIMEOUT (per-K process bound, default 600 s).
set -u

PFX=h1331
TREE="${H1331_TREE:-/mnt/build_gaudi}"
OUT="${H1331_OUT:-/mnt/run_logs/gaudi/h1331}"
K_TIMEOUT="${H1331_K_TIMEOUT:-600}"
BIN=./gaudi-bringup
RUNG=h1325_price
SWEEP_KS='4 16 64 200'
ALL_ARMS=(
    floor
    notail
    oneeng_d2 oneeng_d4 oneeng_d8
    sep_d2 sep_d4 sep_d8
    legacy_e1_c1  legacy_e1_c7
    legacy_e2_c1  legacy_e2_c7
    legacy_e4_c1  legacy_e4_c7
    legacy_e8_c1  legacy_e8_c7
    legacy_e24_c1 legacy_e24_c7
    legacy_chain_a_d2 legacy_chain_a_d4 legacy_chain_a_d8
    legacy_chain_b_d2 legacy_chain_b_d4 legacy_chain_b_d8
    notail_launch
    notail_dispatch
    base
    base_launch
    base_dispatch
)

TREE_ABS=''
REV=''
# Arm spec globals, filled by arm_spec:
R_RUNG=''
R_DESC=0
R_ENG=0
R_CHUNKS=0
R_LEGACY=0
R_NOPS=0
R_KIND=''
# Per-K result globals, filled by run_one:
RK_MED=-1
RK_OK=0

usage() {
    sed -n '2,/^set -u/p' "$0" | sed -n 's/^# \{0,1\}//p'
    echo
    echo "usage: $0 <arm>   (ONE arm per invocation)"
    echo "arms: ${ALL_ARMS[*]}"
}

die() { echo "$PFX: $*" >&2; exit 2; }
say() { echo "$@"; }
md5of() { md5sum "$1" 2>/dev/null | awk '{print $1}'; }

# <arm> -> R_RUNG R_DESC R_ENG R_CHUNKS R_LEGACY R_NOPS R_KIND
# n_ops mirrors the rung's own n_ops64: the scal fuser's R*E*C, oneeng/sep/
# legacy_chain's D, and the legacy parallel arm's E*C (rounds stays 1).
arm_spec() {
    R_RUNG=''; R_DESC=0; R_ENG=0; R_CHUNKS=0; R_LEGACY=0; R_NOPS=0; R_KIND=sweep
    case "$1" in
        floor)               R_RUNG=floor ;;
        notail)              R_RUNG=notail ;;
        oneeng_d2|oneeng_d4|oneeng_d8)
                             R_RUNG=oneeng; R_DESC=${1#oneeng_d} ;;
        sep_d2|sep_d4|sep_d8)
                             R_RUNG=sep; R_DESC=${1#sep_d} ;;
        legacy_e1_c1)        R_RUNG=legacy; R_ENG=1;  R_CHUNKS=1; R_LEGACY=1 ;;
        legacy_e1_c7)        R_RUNG=legacy; R_ENG=1;  R_CHUNKS=7; R_LEGACY=1 ;;
        legacy_e2_c1)        R_RUNG=legacy; R_ENG=2;  R_CHUNKS=1; R_LEGACY=1 ;;
        legacy_e2_c7)        R_RUNG=legacy; R_ENG=2;  R_CHUNKS=7; R_LEGACY=1 ;;
        legacy_e4_c1)        R_RUNG=legacy; R_ENG=4;  R_CHUNKS=1; R_LEGACY=1 ;;
        legacy_e4_c7)        R_RUNG=legacy; R_ENG=4;  R_CHUNKS=7; R_LEGACY=1 ;;
        legacy_e8_c1)        R_RUNG=legacy; R_ENG=8;  R_CHUNKS=1; R_LEGACY=1 ;;
        legacy_e8_c7)        R_RUNG=legacy; R_ENG=8;  R_CHUNKS=7; R_LEGACY=1 ;;
        legacy_e24_c1)       R_RUNG=legacy; R_ENG=24; R_CHUNKS=1; R_LEGACY=1 ;;
        legacy_e24_c7)       R_RUNG=legacy; R_ENG=24; R_CHUNKS=7; R_LEGACY=1 ;;
        legacy_chain_a_d2|legacy_chain_a_d4|legacy_chain_a_d8)
                             R_RUNG=legacy_chain_a; R_DESC=${1#legacy_chain_a_d}; R_LEGACY=1 ;;
        legacy_chain_b_d2|legacy_chain_b_d4|legacy_chain_b_d8)
                             R_RUNG=legacy_chain_b; R_DESC=${1#legacy_chain_b_d}; R_LEGACY=1 ;;
        notail_launch)       R_RUNG=notail_launch ;;
        notail_dispatch)     R_RUNG=notail_dispatch ;;
        base)                R_RUNG=base;         R_KIND=k1 ;;
        base_launch)         R_RUNG=base_launch;  R_KIND=k1 ;;
        base_dispatch)       R_RUNG=base_dispatch; R_KIND=k1 ;;
        *) return 1 ;;
    esac
    case "$R_RUNG" in
        floor|notail|notail_launch|notail_dispatch|base|base_launch|base_dispatch)
                             R_NOPS=1 ;;
        oneeng|sep|legacy_chain_a|legacy_chain_b)
                             R_NOPS=$R_DESC ;;
        legacy)              R_NOPS=$(( R_ENG * R_CHUNKS )) ;;
    esac
    return 0
}

# <n_ops> <K> <warm> -> largest REPS in 1..20 with
# (warm + REPS) * n_ops * K <= 16000 (the rung's own total_reps bound).
# When even REPS=1 does not fit this floors at 1 and the rung refuses the run.
pick_reps() {
    local n=$1 k=$2 w=$3 cap r
    cap=$(( 16000 / (n * k) ))
    r=$(( cap - w ))
    [ "$r" -gt 20 ] && r=20
    [ "$r" -lt 1 ] && r=1
    echo "$r"
}

# <arm> <K> -> RK_MED (the [H1325 PRICE] pass_us med or -1) RK_OK (1 on pass).
run_one() {
    local arm=$1 K=$2 log="$OUT/${1}_k${2}.log"
    local warm reps rc out
    if [ "$K" -le 16 ]; then warm=3; else warm=2; fi
    reps=$(pick_reps "$R_NOPS" "$K" "$warm")
    local -a UN=( -u GGML_GAUDI_TPC_LAUNCH_FORM -u GGML_GAUDI_SCAL_PASS_BARRIERS )
    local -a EN=( "GAUDI_H1325_ARM=$R_RUNG" "GAUDI_H1325_BURST=$K"
                  "GAUDI_H1325_REPS=$reps" "GAUDI_H1325_WARMUP=$warm" )
    case "$R_RUNG" in
        oneeng|sep|legacy_chain_a|legacy_chain_b)
            EN+=( "GAUDI_H1325_DESC=$R_DESC" ) ;;
        legacy)
            EN+=( "GAUDI_H1325_ENGINES=$R_ENG" "GAUDI_H1325_CHUNKS=$R_CHUNKS" ) ;;
    esac
    if [ "$R_LEGACY" -eq 1 ]; then
        EN+=( GAUDI_SUBMIT=legacy )
        UN+=( -u GGML_GAUDI_SCAL_OPERANDS -u GGML_GAUDI_SCAL_COPY -u GGML_GAUDI_SCAL_PASS )
    else
        UN+=( -u GAUDI_SUBMIT )
    fi

    RK_MED=-1
    RK_OK=0
    say "== arm $arm k=$K: rung=$R_RUNG n_ops=$R_NOPS reps=$reps warmup=$warm log=$(basename "$log") =="
    say "   env: ${EN[*]}"
    rm -f "$log"
    env "${UN[@]}" "${EN[@]}" timeout "$K_TIMEOUT" "$BIN" "$RUNG" > "$log" 2>&1
    rc=$?

    if [ ! -f "$log" ]; then
        say "  [H1331 FAIL] arm=$arm k=$K missing log $log"
        return 1
    fi
    RK_MED=$(grep -a -F '[H1325 PRICE]' "$log" | tail -1 | \
             sed -n 's/.*pass_us med=\([-0-9.]*\).*/\1/p')
    [ -n "$RK_MED" ] || RK_MED=-1
    say "  $(grep -a -F '[H1325 CFG]' "$log" | tail -1)"
    out=$(grep -a -F '[H1325 OUT]' "$log" | tail -1)
    say "  ${out:-<no [H1325 OUT] line>}"

    if [ "$rc" -ne 0 ]; then
        say "  [H1331 FAIL] arm=$arm k=$K gaudi-bringup exited rc=$rc (log $(basename "$log"))"
        return 1
    fi
    if ! grep -aq 'bad_slots=0 bad_elems=0 read=ok' "$log"; then
        say "  [H1331 FAIL] arm=$arm k=$K output check failed: ${out:-<no [H1325 OUT] line>}"
        return 1
    fi
    RK_OK=1
    return 0
}

# <arm> -> 0 when every K passed, 1 otherwise. Prints the one summary line.
run_arm() {
    local arm=$1 ok=1 m4=-1 m16=-1 m64=-1 m200=-1 slope=na K
    arm_spec "$arm" || die "unknown arm '$arm' (see: $0 help)"
    say ""
    say "== $PFX arm=$arm rung=$R_RUNG n_ops=$R_NOPS kind=$R_KIND rev=$REV out=$OUT =="

    if [ "$R_KIND" = k1 ]; then
        # The protocol-chunk arms cannot burst (the rung refuses burst > 1).
        run_one "$arm" 1 || ok=0
        say "[H1331 SUMMARY] arm=$arm k1=$RK_MED ok=$ok"
    else
        for K in $SWEEP_KS; do
            run_one "$arm" "$K" || ok=0
            case "$K" in
                4)   m4=$RK_MED ;;
                16)  m16=$RK_MED ;;
                64)  m64=$RK_MED ;;
                200) m200=$RK_MED ;;
            esac
        done
        if [ "$m64" != -1 ] && [ "$m200" != -1 ]; then
            slope=$(awk -v a="$m64" -v b="$m200" 'BEGIN{printf "%.3f", a - b}')
        fi
        say "[H1331 SUMMARY] arm=$arm k4=$m4 k16=$m16 k64=$m64 k200=$m200 slope_64_200=$slope ok=$ok"
    fi

    [ "$ok" -eq 1 ]
}

# ---------------------------------------------------------------------------
CMD="${1:-}"
case "$CMD" in
    ''|-h|--help|help) usage; exit 2 ;;
esac
known=0
for a in "${ALL_ARMS[@]}"; do
    [ "$a" = "$CMD" ] && known=1
done
[ "$known" -eq 1 ] || die "unknown arm '$CMD' (one of: ${ALL_ARMS[*]})"

[ -d "$TREE" ] || die "no such tree: $TREE"
TREE_ABS="$(cd "$TREE" && pwd -P)" || die "cannot enter $TREE"
cd "$TREE_ABS" || exit 1
[ -x "$BIN" ] || die "$TREE_ABS/gaudi-bringup missing or not executable"
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV=unknown
mkdir -p "$OUT" || die "cannot create $OUT"
export LD_LIBRARY_PATH="$TREE_ABS:${LD_LIBRARY_PATH:-/usr/local/lib}"
if [ -z "${GGML_GAUDI_KERNEL_PATH:-}" ] && [ -d "$TREE_ABS/kernels" ]; then
    export GGML_GAUDI_KERNEL_PATH="$TREE_ABS/kernels"
fi

say "== $PFX $CMD $(date -u +%Y-%m-%dT%H:%M:%SZ) tree=$TREE_ABS rev=$REV out=$OUT container=$(hostname) =="
say "  build_rev.txt=$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
say "  binaries: gaudi-bringup=$(md5of "$BIN")"
say "  env at entry: $(env | grep -E '^(GGML_GAUDI_|GAUDI_)' | sort | tr '\n' ' ' | cut -c1-900)"

if run_arm "$CMD"; then
    say "[$PFX $CMD] DONE"
    exit 0
fi
say "[$PFX $CMD] STOPPED (arm failed; see the [H1331 FAIL] lines and $OUT)"
exit 3
