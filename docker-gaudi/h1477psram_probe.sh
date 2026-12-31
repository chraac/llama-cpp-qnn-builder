#!/bin/bash
# h1477psram_probe.sh -- in-container probe for the h1477 Q8_0 pair/SRAM
# falsifier rung: two-strip cumulative-SOB pair passes of Q8_0 strip chains
# with dequantized f16 B slots in SRAM (pair_sram) vs pair passes in HBM
# (pair_hbm) vs the single full-M strip HBM chain after the one shared A cast
# (chain_hbm), plus the existing cast-inside chain control.
#
# One invocation = one fresh device process = one (N, K, n_tok, mode, label,
# strip_rows, tag) cell. All three arms use the tree-local product kernel
# dequant_q8_0_f16 (the shipped un4 body, GAUDI_PROF_DQ_KERNEL unset).
#
#   label verify     -> GAUDI_PROF_ARMS=chain_hbm,pair_hbm,pair_sram, verify
#                       block ON (runs=1, warmup=0, tag v2|v512): 7
#                       [PROF VERIFY] PASS lines (cast, mme, chain, dequant,
#                       chain_hbm, pair_hbm, pair_sram; pair_sram bit-compares
#                       the full dst against pair_hbm: hbm_bitdiff=0)
#   label chain_hbm  -> GAUDI_PROF_ARMS=chain_hbm (timed, cast excluded)
#   label chain      -> GAUDI_PROF_ARMS=chain (existing control, cast inside)
#   label pair_hbm   -> GAUDI_PROF_ARMS=pair_hbm
#   label pair_sram  -> GAUDI_PROF_ARMS=pair_sram (2 reserved SRAM B slots)
#
# usage: h1477psram_probe.sh preflight
#        h1477psram_probe.sh <N> <K> <n_tok> <verify|timed> <label> <strip_rows> [runs] [warmup] [tag]
#
# Env: H1477PSRAM_TREE (default /mnt/build_gaudi), H1477PSRAM_EXPECT_MD5
# (required; equals the pinned un4 kernel object md5), H1477PSRAM_OUT
# (default ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1477psram).
# Every inherited GGML_GAUDI_*/GAUDI_* knob is cleared before the base env is
# set (GGML_GAUDI_Q8_KXN included and left unset); GGML_GAUDI_BATCH=1 is set
# explicitly in every arm.
set -u

md5_of() { md5sum "$1" 2>/dev/null | awk '{print $1}' | tr -d '\r\n'; }
MD5_FILES="gaudi-bringup libggml-gaudi.so libscal.so libhl_logger.so kernels/dequant_q8_0_f16_gaudi2.o kernels/cast_f32_to_f16_gaudi2.o kernels/cast_f16_to_f32_gaudi2.o"
LUT_FILES="kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin"
PREFLIGHT_FILES="$MD5_FILES $LUT_FILES test-backend-ops"
PIN_OBJ="5999af9cccb7761cbbbab68884490ec0"
KERNEL="dequant_q8_0_f16"
OBJ="kernels/${KERNEL}_gaudi2.o"
REV_FILE="q8psram_rev.txt"
FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|Going to reset|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed|DEVICE FAULT'

# ---- preflight mode: verify the synced tree's runtime files and objects ----
if [ "${1:-}" = preflight ]; then
    TREE="${H1477PSRAM_TREE:-/mnt/build_gaudi}"
    cd "$TREE" || { echo "PREFLIGHT_FAIL tree $TREE"; exit 1; }
    for f in $PREFLIGHT_FILES; do
        [ -f "$f" ] || { echo "PREFLIGHT_FAIL missing $f"; exit 1; }
    done
    for f in $PREFLIGHT_FILES; do
        m="$(md5_of "$f")"
        [ -n "$m" ] || { echo "PREFLIGHT_FAIL md5 $f"; exit 1; }
        echo "PREFLIGHT_MD5 $f $m"
    done
    rv="$(head -n 1 "$REV_FILE" 2>/dev/null | tr -d '\r\n')"
    [ -n "$rv" ] || { echo "PREFLIGHT_FAIL $REV_FILE blank/missing"; exit 1; }
    echo "PREFLIGHT_REV $rv"
    exp="${H1477PSRAM_EXPECT_MD5:-}"
    case "$exp" in
        ''|*[!0-9a-f]*) echo "PREFLIGHT_FAIL missing/bad H1477PSRAM_EXPECT_MD5 '$exp'"; exit 2 ;;
    esac
    [ "${#exp}" -eq 32 ] || { echo "PREFLIGHT_FAIL EXPECT_MD5 not 32 hex"; exit 2; }
    [ "$exp" = "$PIN_OBJ" ] || { echo "PREFLIGHT_FAIL EXPECT_MD5 '$exp' != pinned '$PIN_OBJ'"; exit 2; }
    got="$(md5_of "$OBJ")"
    [ "$got" = "$PIN_OBJ" ] || { echo "PREFLIGHT_FAIL object md5 '$got' != pinned '$PIN_OBJ'"; exit 1; }
    echo "PREFLIGHT_OK"
    exit 0
fi

# ---- arm mode ---------------------------------------------------------------
NN="${1:-}"
KK="${2:-}"
NTOK="${3:-}"
MODE="${4:-}"
LABEL="${5:-}"
WW="${6:-}"
RUNS_ARG="${7:-}"
WARM_ARG="${8:-}"
TAG_ARG="${9:-}"
usage() {
    echo "usage: h1477psram_probe.sh preflight | <N> <K> <n_tok> <verify|timed> <verify|chain_hbm|chain|pair_hbm|pair_sram> <strip_rows> [runs] [warmup] [tag]" >&2
    exit 2
}
case "$NN" in ''|*[!0-9]*|0) echo "h1477psram: bad N '$NN'" >&2; exit 2 ;; esac
case "$KK" in ''|*[!0-9]*|0) echo "h1477psram: bad K '$KK'" >&2; exit 2 ;; esac
case "$NTOK" in ''|*[!0-9]*|0) echo "h1477psram: bad n_tok '$NTOK'" >&2; exit 2 ;; esac
case "$MODE" in verify|timed) ;; *) echo "h1477psram: bad mode '$MODE'" >&2; exit 2 ;; esac
case "$LABEL" in verify|chain_hbm|chain|pair_hbm|pair_sram) ;; *) echo "h1477psram: bad label '$LABEL'" >&2; exit 2 ;; esac
case "$WW" in ''|*[!0-9]*|0) echo "h1477psram: bad strip_rows '$WW'" >&2; exit 2 ;; esac
if [ "$MODE" = verify ]; then
    [ "$LABEL" = verify ] || { echo "h1477psram: verify mode requires label verify" >&2; exit 2; }
    runs="${RUNS_ARG:-1}"
    warm="${WARM_ARG:-0}"
else
    [ "$LABEL" != verify ] || { echo "h1477psram: timed mode requires an arm label" >&2; exit 2; }
    runs="${RUNS_ARG:-${H1477PSRAM_RUNS:-20}}"
    warm="${WARM_ARG:-${H1477PSRAM_WARMUP:-5}}"
fi
tag="${TAG_ARG:-t0}"
case "$runs" in ''|*[!0-9]*|0) echo "h1477psram: bad runs '$runs'" >&2; exit 2 ;; esac
case "$warm" in ''|*[!0-9]*) echo "h1477psram: bad warmup '$warm'" >&2; exit 2 ;; esac
case "$tag" in ''|*[!A-Za-z0-9._-]*) echo "h1477psram: bad tag '$tag'" >&2; exit 2 ;; esac
if [ "$MODE" = verify ] && { [ "$runs" != 1 ] || [ "$warm" != 0 ]; }; then
    echo "h1477psram: verify mode requires runs=1 warmup=0 (got $runs/$warm)" >&2
    exit 2
fi

EXPECT_MD5="${H1477PSRAM_EXPECT_MD5:-}"
case "$EXPECT_MD5" in
    ''|*[!0-9a-f]*) echo "h1477psram: H1477PSRAM_EXPECT_MD5 missing/bad ('$EXPECT_MD5')" >&2; exit 2 ;;
esac
[ "${#EXPECT_MD5}" -eq 32 ] || { echo "h1477psram: EXPECT_MD5 not 32 hex" >&2; exit 2; }
[ "$EXPECT_MD5" = "$PIN_OBJ" ] || { echo "h1477psram: EXPECT_MD5 '$EXPECT_MD5' != pinned '$PIN_OBJ'" >&2; exit 2; }

TREE="${H1477PSRAM_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1477psram: build tree missing ($TREE)" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(head -n 1 "$REV_FILE" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV="h1477psram_unknown"
REV="$(printf '%s' "$REV" | sed 's/[^A-Za-z0-9._-]/_/g')"
OUT="${H1477PSRAM_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1477psram}"
mkdir -p "$OUT" || exit 1
BIN=./gaudi-bringup
[ -x "$BIN" ] || { echo "h1477psram: gaudi-bringup not found in $TREE" >&2; exit 1; }
[ -f "$OBJ" ] || { echo "h1477psram: kernel object missing: $TREE/$OBJ" >&2; exit 1; }

ARM="${NN}x${KK}_w${WW}_nt${NTOK}_${tag}_${LABEL}"
ACT_BEFORE="$(md5_of "$OBJ")"
if [ "$ACT_BEFORE" != "$PIN_OBJ" ] || [ "$ACT_BEFORE" != "$EXPECT_MD5" ]; then
    echo "h1477psram: kernel object md5 mismatch before run: actual=$ACT_BEFORE expect=$EXPECT_MD5 pinned=$PIN_OBJ" >&2
    exit 2
fi
LOG="$OUT/${ARM}.${REV}.log"

# Clear inherited gaudi knobs (GGML_GAUDI_Q8_KXN included, left unset;
# GAUDI_PROF_DQ_KERNEL left unset so every arm loads the product-name ELF).
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\|GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    unset "$_k"
done
unset GGML_SCHED_DEBUG
if env | grep -q '^GAUDI_PROF_DQ_KERNEL='; then
    echo "h1477psram: GAUDI_PROF_DQ_KERNEL unexpectedly set" >&2
    exit 2
fi

BASE=(
    "LD_LIBRARY_PATH=$TREE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "GGML_GAUDI_LAUNCH=hlthunk"
    "GGML_GAUDI_KERNEL_PATH=$TREE/kernels"
    "GGML_GAUDI_REQUIRE_DEVICE=1"
    "GGML_GAUDI_REQUIRE_LUTS=1"
    "GGML_GAUDI_BATCH=1"
)
if [ "$LABEL" = verify ]; then
    ARMS="chain_hbm,pair_hbm,pair_sram"
else
    ARMS="$LABEL"
fi
ENV=("${BASE[@]}")
if [ "$MODE" = verify ]; then
    VEXP=run
    NOVER=0
    EXPECT_VERIFY=7
    EXPECT_PASS_VERIFIED=6
    EXPECT_TIME=3
    EXPECT_SRAM=1
    EXPECT_PAIR=1
else
    VEXP=skip
    NOVER=1
    EXPECT_VERIFY=0
    EXPECT_PASS_VERIFIED=0
    EXPECT_TIME=1
    case "$ARMS" in
        *pair_sram*) EXPECT_SRAM=1 ;;
        *) EXPECT_SRAM=0 ;;
    esac
    case "$ARMS" in
        *pair_hbm*|*pair_sram*) EXPECT_PAIR=1 ;;
        *) EXPECT_PAIR=0 ;;
    esac
    ENV+=("GAUDI_PROF_NOVERIFY=1")
fi
EXPECT_RUNS="$runs"
EXPECT_WARM="$warm"
ENV+=(
    "GAUDI_PROF_SWEEP=grid"
    "GAUDI_PROF_N=$NN"
    "GAUDI_PROF_K=$KK"
    "GAUDI_PROF_NTOK=$NTOK"
    "GAUDI_PROF_ARMS=$ARMS"
    "GAUDI_PROF_STRIP_ROWS=$WW"
    "GAUDI_PROF_RUNS=$runs"
    "GAUDI_PROF_WARMUP=$warm"
    "GAUDI_PROF_VERIFY_N=$NN"
    "GAUDI_PROF_VERIFY_K=$KK"
    "GAUDI_PROF_VERIFY_NTOK=$NTOK"
)

# strip decomposition (for the [PROF PAIR] and [PROF SRAM] gates)
NST=$(( (NN + WW - 1) / WW ))
if [ "$NN" -lt "$WW" ]; then MAXR="$NN"; else MAXR="$WW"; fi
PAIRS=$(( NST / 2 ))
TAIL=$(( NST % 2 ))
PASSES=$(( (NST + 1) / 2 ))
SLOT_BYTES=$(( MAXR * KK * 2 ))
RES_BYTES=$(( SLOT_BYTES * 2 ))
CMP_TOKS="$NTOK"
[ "$NTOK" -gt 128 ] && CMP_TOKS=4
CMP_CAST=$((NTOK * KK))
CMP_DQ=$((NN * KK))
CMP_MC=$((CMP_TOKS * NN))

{
    echo "=== h1477psram $ARM N=$NN K=$KK n_tok=$NTOK mode=$MODE label=$LABEL w=$WW tag=$tag @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
    echo "arm: $ARM N=$NN K=$KK n_tok=$NTOK mode=$MODE label=$LABEL w=$WW tag=$tag arms=$ARMS runs=$runs warmup=$warm"
    echo "kernel_dequant: $KERNEL"
    echo "kernel_object: $OBJ"
    echo "kernel_object_md5: $ACT_BEFORE"
    echo "expect_kernel_object_md5: $EXPECT_MD5"
    echo "pinned_kernel_object_md5: $PIN_OBJ"
    echo "expect_verify: $VEXP lines=$EXPECT_VERIFY pass_verified=$EXPECT_PASS_VERIFIED"
    echo "expect_time_lines: $EXPECT_TIME expect_sram_lines: $EXPECT_SRAM expect_pair_lines: $EXPECT_PAIR"
    echo "strip_decomp: nstrips=$NST pairs=$PAIRS tail=$TAIL passes=$PASSES slot_bytes=$SLOT_BYTES reserved_bytes=$RES_BYTES"
    echo "binary_md5: $(md5sum $MD5_FILES 2>/dev/null | tr '\r\n' '  ')"
    echo "luts_md5: $(md5sum $LUT_FILES 2>/dev/null | tr '\r\n' '  ')"
    for _e in "${ENV[@]}"; do echo "  env $_e"; done
    echo "--- BEGIN $ARM ---"
} >"$LOG" 2>&1

timeout 2400 env "${ENV[@]}" "$BIN" q8_strip_profile </dev/null >>"$LOG" 2>&1
rc=$?
echo "--- END $ARM rc=$rc ---" >>"$LOG"

ACT_AFTER="$(md5_of "$OBJ")"
dqok=0
[ -n "$ACT_AFTER" ] && [ "$ACT_BEFORE" = "$PIN_OBJ" ] && [ "$ACT_AFTER" = "$PIN_OBJ" ] && [ "$EXPECT_MD5" = "$PIN_OBJ" ] && dqok=1
fault=0; grep -aqE "$FAULT_RE" "$LOG" && fault=1
mock=0; grep -aq 'MOCK launcher' "$LOG" && mock=1
fail=0; grep -aq '^\[PROF FAIL\]' "$LOG" && fail=1
passline=0; grep -aq "^\[PROF PASS\] cells=1 refused=0 verified=${EXPECT_PASS_VERIFIED}$" "$LOG" && passline=1
endline=$(grep -a "^--- END $ARM rc=" "$LOG" 2>/dev/null | tail -1 | tr -d '\r')
era=0
case "$endline" in *rc=0*) era=1 ;; esac

prof_grep() { awk '/^--- SUMMARY /{exit} {print}' "$1" 2>/dev/null | grep -aE "$2" 2>/dev/null || true; }
prof_cnt_re() { prof_grep "$1" "$2" | wc -l | tr -d ' '; }
ntime=$(prof_cnt_re "$LOG" '^\[PROF TIME\]')
nmme=$(prof_cnt_re "$LOG" '^\[PROF MME\]')
nsum=$(prof_cnt_re "$LOG" '^\[PROF SUM\]')
nref=$(prof_cnt_re "$LOG" '^\[PROF REFUSE\]')
npair=$(prof_cnt_re "$LOG" '^\[PROF PAIR\]')
nverpass=$(prof_cnt_re "$LOG" '^\[PROF VERIFY\].*result=PASS')
nverfail=$(prof_cnt_re "$LOG" '^\[PROF VERIFY\].*result=FAIL')
nverall=$(prof_cnt_re "$LOG" '^\[PROF VERIFY\]')
nsram=$(prof_cnt_re "$LOG" "^\[PROF SRAM\] base=0x[1-9a-fA-F][0-9a-fA-F]* reserved_bytes=${RES_BYTES} ")
nsram1=$(prof_cnt_re "$LOG" "^\[PROF SRAM\] .*slot_bytes=${SLOT_BYTES} sram1=0x[1-9a-fA-F][0-9a-fA-F]")
ntime_arm=0
if [ "$MODE" = verify ]; then
    for _a in chain_hbm pair_hbm pair_sram; do
        _c=$(prof_cnt_re "$LOG" "^\[PROF TIME\] shape=${NN}x${KK} N=${NN} K=${KK} n_tok=${NTOK} arm=${_a} median=[0-9.]+ min=[0-9.]+ max=[0-9.]+ runs=${EXPECT_RUNS} warmup=${EXPECT_WARM} ok=1$")
        [ "$_c" -eq 1 ] && ntime_arm=$((ntime_arm + 1))
    done
else
    _c=$(prof_cnt_re "$LOG" "^\[PROF TIME\] shape=${NN}x${KK} N=${NN} K=${KK} n_tok=${NTOK} arm=${LABEL} median=[0-9.]+ min=[0-9.]+ max=[0-9.]+ runs=${EXPECT_RUNS} warmup=${EXPECT_WARM} ok=1$")
    [ "$_c" -eq 1 ] && ntime_arm=1
fi
npair_ok=0
if [ "$EXPECT_PAIR" = 1 ]; then
    if [ "$EXPECT_SRAM" = 1 ]; then
        npair_ok=$(prof_cnt_re "$LOG" "^\[PROF PAIR\] shape=${NN}x${KK} N=${NN} K=${KK} strip_rows=${WW} nstrips=${NST} pairs=${PAIRS} tail=${TAIL} passes=${PASSES} pair_bytes=${RES_BYTES} sram_reserved_bytes=${RES_BYTES} sram_slot_bytes=${SLOT_BYTES} sram0=0x[1-9a-fA-F][0-9a-fA-F]* sram1=0x[1-9a-fA-F][0-9a-fA-F]* cb_arena_kib=[0-9]+ ok=1$")
    else
        npair_ok=$(prof_cnt_re "$LOG" "^\[PROF PAIR\] shape=${NN}x${KK} N=${NN} K=${KK} strip_rows=${WW} nstrips=${NST} pairs=${PAIRS} tail=${TAIL} passes=${PASSES} pair_bytes=${RES_BYTES} sram_reserved_bytes=0 sram_slot_bytes=0 sram0=0x0 sram1=0x0 cb_arena_kib=0 ok=1$")
    fi
else
    npair_ok=0
fi
kgrep=0; grep -aq "^kernel_dequant: ${KERNEL}$" "$LOG" && kgrep=1
reg_ok=0; prof_grep "$LOG" "^\[PROF REGIME\] carrier=scal-pass-in-pass-mme .*mme_in_pass_ready=1 mme_buffers_fenced=1 .*kernel_dequant=${KERNEL} .*runs=${EXPECT_RUNS} warmup=${EXPECT_WARM} sweep=grid noverify=${NOVER}$" | grep -qa . && reg_ok=1
dqline_ok=0; prof_grep "$LOG" "^\[PROF DQ\] kernel_dequant=${KERNEL} verify=${VEXP} noverify=${NOVER} shape_match=1 verify_ntoks=1$" | grep -qa . && dqline_ok=1

nv_cast=0; nv_mme=0; nv_chain=0; nv_dq=0; nv_ch=0; nv_ph=0; nv_ps=0
if [ "$MODE" = verify ]; then
    nv_cast=$(prof_cnt_re "$LOG" "^\[PROF VERIFY\] shape=${NN}x${KK} n_tok=${NTOK} check=cast result=PASS compared=${CMP_CAST} mismatches=0 tol=bit-exact$")
    nv_mme=$(prof_cnt_re "$LOG" "^\[PROF VERIFY\] shape=${NN}x${KK} n_tok=${NTOK} check=mme result=PASS tokens=${CMP_TOKS}/${NTOK} compared=${CMP_MC} mismatches=0 bitdiff=[0-9]+ nans=0 sentinel_left=0 ")
    nv_chain=$(prof_cnt_re "$LOG" "^\[PROF VERIFY\] shape=${NN}x${KK} n_tok=${NTOK} check=chain result=PASS tokens=${CMP_TOKS}/${NTOK} compared=${CMP_MC} mismatches=0 outside_bad=0 nans=0 ")
    nv_dq=$(prof_cnt_re "$LOG" "^\[PROF VERIFY\] shape=${NN}x${KK} n_tok=${NTOK} check=dequant result=PASS compared=${CMP_DQ} mismatches=0 negzero_ref=[0-9]+ negzero_to_poszero=[0-9]+ ")
    nv_ch=$(prof_cnt_re "$LOG" "^\[PROF VERIFY\] shape=${NN}x${KK} n_tok=${NTOK} check=chain_hbm result=PASS tokens=${CMP_TOKS}/${NTOK} compared=${CMP_MC} mismatches=0 outside_bad=0 nans=0 ")
    nv_ph=$(prof_cnt_re "$LOG" "^\[PROF VERIFY\] shape=${NN}x${KK} n_tok=${NTOK} check=pair_hbm result=PASS tokens=${CMP_TOKS}/${NTOK} compared=${CMP_MC} mismatches=0 outside_bad=0 nans=0 ")
    nv_ps=$(prof_cnt_re "$LOG" "^\[PROF VERIFY\] shape=${NN}x${KK} n_tok=${NTOK} check=pair_sram result=PASS tokens=${CMP_TOKS}/${NTOK} compared=${CMP_MC} mismatches=0 outside_bad=0 hbm_bitdiff=0 hbm_mismatches=0 nans=0 nmse=[0-9.e+-]+ max_abs=[0-9.e+-]+ sram_base=0x[0-9a-f]+ tol=2e-3\*\|ref\|\+0.05 nmse_max=1e-4$")
fi

emptyfail=0
[ "$ntime" -ne "$EXPECT_TIME" ] && emptyfail=1
[ "$ntime_arm" -ne "$EXPECT_TIME" ] && emptyfail=1
[ "$nmme" -ne 0 ] && emptyfail=1
[ "$nsum" -ne 0 ] && emptyfail=1
[ "$nref" -ne 0 ] && emptyfail=1
[ "$npair" -ne "$EXPECT_PAIR" ] && emptyfail=1
[ "$npair_ok" -ne "$EXPECT_PAIR" ] && emptyfail=1
[ "$nsram" -ne "$EXPECT_SRAM" ] && emptyfail=1
if [ "$EXPECT_SRAM" = 1 ]; then [ "$nsram1" -ne 1 ] && emptyfail=1; fi
[ "$nverpass" -ne "$EXPECT_VERIFY" ] && emptyfail=1
[ "$nverfail" -ne 0 ] && emptyfail=1
[ "$nverall" -ne "$EXPECT_VERIFY" ] && emptyfail=1
if [ "$MODE" = verify ]; then
    for _v in "$nv_cast" "$nv_mme" "$nv_chain" "$nv_dq" "$nv_ch" "$nv_ph" "$nv_ps"; do
        [ "$_v" -ne 1 ] && emptyfail=1
    done
fi
[ "$kgrep" -ne 1 ] && emptyfail=1
[ "$reg_ok" -ne 1 ] && emptyfail=1
[ "$dqline_ok" -ne 1 ] && emptyfail=1
[ "$passline" -ne 1 ] && emptyfail=1

pass=0
if [ "$rc" = 0 ] && [ "$era" = 1 ] && [ "$fault" = 0 ] && [ "$mock" = 0 ] && [ "$fail" = 0 ] \
   && [ "$emptyfail" = 0 ] && [ "$dqok" = 1 ]; then
    pass=1
fi

TMP="$(mktemp "${TMPDIR:-/tmp}/h1477psram.XXXXXX")" || exit 1
trap 'rm -f "$TMP"' EXIT
{
    echo "--- SUMMARY $ARM ---"
    echo "cell: N=$NN K=$KK n_tok=$NTOK mode=$MODE label=$LABEL w=$WW tag=$tag arms=$ARMS kernel=$KERNEL verify=$VEXP expect_verify_lines=$EXPECT_VERIFY expect_pass_verified=$EXPECT_PASS_VERIFIED expect_time_lines=$EXPECT_TIME runs=$EXPECT_RUNS warmup=$EXPECT_WARM"
    echo "pair: nstrips=$NST pairs=$PAIRS tail=$TAIL passes=$PASSES slot_bytes=$SLOT_BYTES reserved_bytes=$RES_BYTES"
    echo "sram: $(grep -a '^\[PROF SRAM\]' "$LOG" | head -1 | tr -d '\r')"
    echo "pairline: $(grep -a '^\[PROF PAIR\]' "$LOG" | head -1 | tr -d '\r')"
    echo "regime: $(grep -a '^\[PROF REGIME\]' "$LOG" | head -1 | tr -d '\r')"
    echo "dqline: $(grep -a '^\[PROF DQ\]' "$LOG" | head -1 | tr -d '\r')"
    echo ""
    echo "timing table (us/run): label | shape | n_tok | mode | tag | arm | median | min | max | runs | warmup"
    awk -v mode="$MODE" -v tag="$tag" '
        /^--- SUMMARY /{exit}
        /^\[PROF TIME\]/ {
            delete v
            for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
            printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s\n", "h1477psram", v["shape"], v["n_tok"], mode, tag, v["arm"], v["median"], v["min"], v["max"], v["runs"], v["warmup"]
        }' "$LOG"
    echo ""
    echo "verify lines:"
    grep -a '^\[PROF VERIFY\]' "$LOG" | tr -d '\r' | sed 's/^/  /'
    echo "counts: time=$ntime time_arms=$ntime_arm mme=$nmme sum=$nsum refuse=$nref pair_lines=$npair pair_ok=$npair_ok sram_lines=$nsram sram1_ok=$nsram1"
    echo "        verify_pass=$nverpass verify_fail=$nverfail verify_all=$nverall want_pass=$EXPECT_VERIFY"
    echo "        verify_checks cast=$nv_cast mme=$nv_mme chain=$nv_chain dequant=$nv_dq chain_hbm=$nv_ch pair_hbm=$nv_ph pair_sram=$nv_ps"
    echo "        kernel_name_ok=$kgrep regime_ok=$reg_ok dqline_ok=$dqline_ok passline_ok=$passline"
    echo "kernel_object_md5 before=$ACT_BEFORE after=$ACT_AFTER expect=$EXPECT_MD5 pinned=$PIN_OBJ match=$dqok"
    if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
    [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
    [ "$fail" = 1 ] && echo "  !! [PROF FAIL] lines present"
    [ "$dqok" = 0 ] && echo "  !! KERNEL OBJECT MD5 MISMATCH -- actual=$ACT_AFTER expect=$EXPECT_MD5 pinned=$PIN_OBJ"
    [ "$emptyfail" = 1 ] && echo "  !! EMPTY/INCOMPLETE/COUNT/NAME/VERIFY MISMATCH (want time=$EXPECT_TIME arms_ok=$EXPECT_TIME mme=0 sum=0 refuse=0 pair=$EXPECT_PAIR pair_ok=$EXPECT_PAIR sram=$EXPECT_SRAM verify_lines=$EXPECT_VERIFY pass_verified=$EXPECT_PASS_VERIFIED; runs=$EXPECT_RUNS warmup=$EXPECT_WARM)"
    echo "  end: ${endline:-'(none)'}"
    echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
    echo "  log: $LOG"
} >"$TMP"
cat "$TMP" >>"$LOG"
cat "$TMP"
awk '/^--- SUMMARY /{exit} {print}' "$LOG" 2>/dev/null | \
    grep -aE '^\[PROF (SRAM|PAIR|REGIME|DQ|TIME|VERIFY)\]' 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' || true
[ "$pass" = 1 ] || exit 1
