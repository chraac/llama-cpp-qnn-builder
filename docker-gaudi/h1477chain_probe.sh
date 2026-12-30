#!/bin/bash
# h1477chain_probe.sh -- in-container probe for the h1477 Q8_0 dequant chain
# A/B (shipped r2 product kernel vs h1477un un8 manual 8-window kernel), each
# tree carrying its own kernels/dequant_q8_0_f16_gaudi2.o under the fixed
# product kernel name dequant_q8_0_f16, via gaudi-bringup q8_strip_profile.
#
# One invocation = one fresh device process = one (label, N, K, n_tok, mode,
# tag) cell. Four arms run in that one process (GAUDI_PROF_ARMS=
# dequant,dequant_sram,chain,chain_sram), which reserves the SRAM strip
# window (N*K*2 bytes, 20 MiB at N=2048, 40 MiB at N=4096; NEVER N=17408):
#   dequant       dequant_q8_0_f16 (HBM B) alone
#   dequant_sram  dequant_q8_0_f16 into the reserved SRAM window alone
#   chain         cast -> dequant_dequant_q8_0_f16 -> MME (B in HBM) ->
#                 widen fence -> strip store   (rung's fixed product kernel)
#   chain_sram    same chain with dequant -> SRAM and MME B at sram_base
#
# The rung's chain and chain_sram arms call product_dq_kernel ("dequant_q8_0_f16")
# literally (gaudi-bringup.cpp rung_q8_strip_profile, b47226900b), and the
# dequant arms use GAUDI_PROF_DQ_KERNEL which defaults to the same name; the
# probe leaves GAUDI_PROF_DQ_KERNEL unset, so all four arms load this tree's
# kernels/dequant_q8_0_f16_gaudi2.o. GGML_GAUDI_KERNEL_PATH is this tree's
# kernels/ dir and the header records its md5.
#
#   label  u2   -> control tree (shipped r2 product kernel, md5 09544057...)
#          un8  -> candidate tree (un8 manual 8-window body, md5 c370b06...)
#   mode   verify -> verification block ON (runs=1, warmup=0; tag v0 at n_tok=2
#                    or v512 at n_tok=512): 7 [PROF VERIFY] PASS lines
#                    (cast, mme, chain, dequant, dequant_sram, mme_sram,
#                    chain_sram)
#          timed  -> GAUDI_PROF_NOVERIFY=1 (0 [PROF VERIFY] lines; timing loop
#                    is identical, verify block runs before timing)
#   runs   timed default 20, warmup 5; verify fixed 1 / 0
#
# usage: h1477chain_probe.sh preflight
#        h1477chain_probe.sh <u2|un8> <N> <K> <n_tok> <verify|timed> [runs] [warmup] [tag]
#
# Env: H1477CHAIN_TREE (default /mnt/build_gaudi), H1477CHAIN_LABEL (preflight),
# H1477CHAIN_EXPECT_MD5 (required; must equal the pinned tree object md5),
# H1477CHAIN_OUT (default ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1477chain/<label>).
# Every inherited GGML_GAUDI_*/GAUDI_* knob is cleared before the base env is
# set (GGML_GAUDI_Q8_KXN included and left unset); the base sets
# GGML_GAUDI_BATCH=1 explicitly.
#
# Gate: rc 0, END rc=0, no [PROF FAIL] / [PROF REFUSE] / fault / MOCK,
# [PROF PASS] cells=1 refused=0 verified=<7 verify | 0 timed>, exactly 4
# [PROF TIME] lines (dequant, dequant_sram, chain, chain_sram) with the
# expected runs/warmup/ok=1, 0 MME/SUM/REFUSE lines, exactly 1 [PROF SRAM]
# line with reserved_bytes == N*K*2 and a nonzero base, expected verify PASS
# count (7 verify / 0 timed) and 0 FAIL, each of the 7 verify checks at this
# N/K/n_tok present with zero mismatches/hbm mismatches/hbm bitdiff/outside_bad
# as applicable, kernel_dequant=dequant_q8_0_f16 in [PROF REGIME] and [PROF DQ]
# with verify/noverify/shape_match matching the mode, and the tree kernel
# object md5 before and after the run equal to the expected pinned md5.
set -u

md5_of() { md5sum "$1" 2>/dev/null | awk '{print $1}' | tr -d '\r\n'; }
MD5_FILES="gaudi-bringup libggml-gaudi.so libscal.so libhl_logger.so kernels/dequant_q8_0_f16_gaudi2.o kernels/cast_f32_to_f16_gaudi2.o kernels/cast_f16_to_f32_gaudi2.o"
LUT_FILES="kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin"
PREFLIGHT_FILES="$MD5_FILES $LUT_FILES test-backend-ops"
PIN_U2_OBJ="095440575458ea232ac6e99d281cc49c"
PIN_UN8_OBJ="c370b062ca28e87079406dd01097f940"
KERNEL="dequant_q8_0_f16"
OBJ="kernels/${KERNEL}_gaudi2.o"
FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|Going to reset|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed|DEVICE FAULT'

# ---- preflight mode: verify the synced tree's runtime files and objects ----
if [ "${1:-}" = preflight ]; then
    TREE="${H1477CHAIN_TREE:-/mnt/build_gaudi}"
    LABEL="${H1477CHAIN_LABEL:-}"
    case "$LABEL" in
        u2|un8) ;;
        *) echo "PREFLIGHT_FAIL bad label '$LABEL'"; exit 2 ;;
    esac
    PIN_MD5="$PIN_U2_OBJ"
    [ "$LABEL" = un8 ] && PIN_MD5="$PIN_UN8_OBJ"
    cd "$TREE" || { echo "PREFLIGHT_FAIL tree $TREE"; exit 1; }
    for f in $PREFLIGHT_FILES; do
        [ -f "$f" ] || { echo "PREFLIGHT_FAIL missing $f"; exit 1; }
    done
    for f in $PREFLIGHT_FILES; do
        m="$(md5_of "$f")"
        [ -n "$m" ] || { echo "PREFLIGHT_FAIL md5 $f"; exit 1; }
        echo "PREFLIGHT_MD5 $f $m"
    done
    REV_FILE="chain${LABEL}_rev.txt"
    rv="$(head -n 1 "$REV_FILE" 2>/dev/null | tr -d '\r\n')"
    [ -n "$rv" ] || { echo "PREFLIGHT_FAIL $REV_FILE blank/missing"; exit 1; }
    case "$rv" in
        *${LABEL}*) ;;
        *) echo "PREFLIGHT_FAIL $REV_FILE rev '$rv' does not name label $LABEL"; exit 1 ;;
    esac
    echo "PREFLIGHT_REV $rv"
    exp="${H1477CHAIN_EXPECT_MD5:-}"
    case "$exp" in
        ''|*[!0-9a-f]*) echo "PREFLIGHT_FAIL missing/bad H1477CHAIN_EXPECT_MD5 '$exp'"; exit 2 ;;
    esac
    [ "${#exp}" -eq 32 ] || { echo "PREFLIGHT_FAIL EXPECT_MD5 not 32 hex"; exit 2; }
    [ "$exp" = "$PIN_MD5" ] || { echo "PREFLIGHT_FAIL EXPECT_MD5 '$exp' != pinned $LABEL '$PIN_MD5'"; exit 2; }
    got="$(md5_of "$OBJ")"
    [ "$got" = "$PIN_MD5" ] || { echo "PREFLIGHT_FAIL object md5 '$got' != pinned '$PIN_MD5'"; exit 1; }
    echo "PREFLIGHT_OK"
    exit 0
fi

# ---- arm mode ---------------------------------------------------------------
LABEL="${1:-}"
NN="${2:-}"
KK="${3:-}"
NTOK="${4:-}"
MODE="${5:-}"
RUNS_ARG="${6:-}"
WARM_ARG="${7:-}"
TAG_ARG="${8:-}"
usage() {
    echo "usage: h1477chain_probe.sh preflight | <u2|un8> <N> <K> <n_tok> <verify|timed> [runs] [warmup] [tag]" >&2
    exit 2
}
case "$LABEL" in u2|un8) ;; *) usage ;; esac
case "$NN" in ''|*[!0-9]*|0) echo "h1477chain: bad N '$NN'" >&2; exit 2 ;; esac
case "$KK" in ''|*[!0-9]*|0) echo "h1477chain: bad K '$KK'" >&2; exit 2 ;; esac
case "$NTOK" in ''|*[!0-9]*|0) echo "h1477chain: bad n_tok '$NTOK'" >&2; exit 2 ;; esac
case "$MODE" in verify|timed) ;; *) echo "h1477chain: bad mode '$MODE'" >&2; exit 2 ;; esac
if [ "$MODE" = verify ]; then
    runs="${RUNS_ARG:-1}"
    warm="${WARM_ARG:-0}"
else
    runs="${RUNS_ARG:-${H1477CHAIN_RUNS:-20}}"
    warm="${WARM_ARG:-${H1477CHAIN_WARMUP:-5}}"
fi
tag="${TAG_ARG:-${H1477CHAIN_TAG:-t0}}"
case "$runs" in ''|*[!0-9]*|0) echo "h1477chain: bad runs '$runs'" >&2; exit 2 ;; esac
case "$warm" in ''|*[!0-9]*) echo "h1477chain: bad warmup '$warm'" >&2; exit 2 ;; esac
case "$tag" in ''|*[!A-Za-z0-9._-]*) echo "h1477chain: bad tag '$tag'" >&2; exit 2 ;; esac
if [ "$MODE" = verify ] && { [ "$runs" != 1 ] || [ "$warm" != 0 ]; }; then
    echo "h1477chain: verify mode requires runs=1 warmup=0 (got $runs/$warm)" >&2
    exit 2
fi

PIN_MD5="$PIN_U2_OBJ"
[ "$LABEL" = un8 ] && PIN_MD5="$PIN_UN8_OBJ"
EXPECT_MD5="${H1477CHAIN_EXPECT_MD5:-}"
case "$EXPECT_MD5" in
    ''|*[!0-9a-f]*) echo "h1477chain: H1477CHAIN_EXPECT_MD5 missing/bad ('$EXPECT_MD5')" >&2; exit 2 ;;
esac
[ "${#EXPECT_MD5}" -eq 32 ] || { echo "h1477chain: EXPECT_MD5 not 32 hex" >&2; exit 2; }
[ "$EXPECT_MD5" = "$PIN_MD5" ] || { echo "h1477chain: EXPECT_MD5 '$EXPECT_MD5' != pinned $LABEL md5 '$PIN_MD5'" >&2; exit 2; }

TREE="${H1477CHAIN_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1477chain: build tree missing ($TREE)" >&2; exit 1; }
cd "$TREE" || exit 1
REV_FILE="chain${LABEL}_rev.txt"
REV="$(head -n 1 "$REV_FILE" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV="h1477chain_${LABEL}_unknown"
REV="$(printf '%s' "$REV" | sed 's/[^A-Za-z0-9._-]/_/g')"
OUT="${H1477CHAIN_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1477chain/$LABEL}"
mkdir -p "$OUT" || exit 1
BIN=./gaudi-bringup
[ -x "$BIN" ] || { echo "h1477chain: gaudi-bringup not found in $TREE" >&2; exit 1; }
[ -f "$OBJ" ] || { echo "h1477chain: kernel object missing: $TREE/$OBJ" >&2; exit 1; }

ARM="${LABEL}_${NN}x${KK}_nt${NTOK}_${MODE}_${tag}"
ACT_BEFORE="$(md5_of "$OBJ")"
if [ "$ACT_BEFORE" != "$PIN_MD5" ] || [ "$ACT_BEFORE" != "$EXPECT_MD5" ]; then
    echo "h1477chain: kernel object md5 mismatch before run: actual=$ACT_BEFORE expect=$EXPECT_MD5 pinned=$PIN_MD5" >&2
    exit 2
fi
LOG="$OUT/${ARM}.${REV}.log"

# Clear inherited gaudi knobs (GGML_GAUDI_Q8_KXN included, left unset;
# GAUDI_PROF_DQ_KERNEL left unset so all four arms load the product-name ELF).
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\|GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    unset "$_k"
done
unset GGML_SCHED_DEBUG
if env | grep -q '^GAUDI_PROF_DQ_KERNEL='; then
    echo "h1477chain: GAUDI_PROF_DQ_KERNEL unexpectedly set" >&2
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
ARMS="dequant,dequant_sram,chain,chain_sram"
ENV=("${BASE[@]}")
if [ "$MODE" = verify ]; then
    VEXP=run
    NOVER=0
    EXPECT_VERIFY=7
    EXPECT_PASS_VERIFIED=6
else
    VEXP=skip
    NOVER=1
    EXPECT_VERIFY=0
    EXPECT_PASS_VERIFIED=0
    ENV+=("GAUDI_PROF_NOVERIFY=1")
fi
EXPECT_TIME=4
EXPECT_RUNS="$runs"
EXPECT_WARM="$warm"
ENV+=(
    "GAUDI_PROF_SWEEP=grid"
    "GAUDI_PROF_N=$NN"
    "GAUDI_PROF_K=$KK"
    "GAUDI_PROF_NTOK=$NTOK"
    "GAUDI_PROF_ARMS=$ARMS"
    "GAUDI_PROF_RUNS=$runs"
    "GAUDI_PROF_WARMUP=$warm"
    "GAUDI_PROF_VERIFY_N=$NN"
    "GAUDI_PROF_VERIFY_K=$KK"
    "GAUDI_PROF_VERIFY_NTOK=$NTOK"
)
RES_BYTES=$((NN * KK * 2))
CMP_TOKS="$NTOK"
[ "$NTOK" -gt 128 ] && CMP_TOKS=4
CMP_CAST=$((NTOK * KK))
CMP_DQ=$((NN * KK))
CMP_MC=$((CMP_TOKS * NN))

{
    echo "=== h1477chain $ARM label=$LABEL N=$NN K=$KK n_tok=$NTOK mode=$MODE tag=$tag @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
    echo "arm: $ARM label=$LABEL N=$NN K=$KK n_tok=$NTOK mode=$MODE tag=$tag arms=$ARMS runs=$runs warmup=$warm"
    echo "kernel_dequant: $KERNEL"
    echo "kernel_object: $OBJ"
    echo "kernel_object_md5: $ACT_BEFORE"
    echo "expect_kernel_object_md5: $EXPECT_MD5"
    echo "pinned_kernel_object_md5: $PIN_MD5"
    echo "expect_verify: $VEXP lines=$EXPECT_VERIFY pass_verified=$EXPECT_PASS_VERIFIED"
    echo "expect_time_lines: $EXPECT_TIME"
    echo "expect_sram_lines: 1 reserved_bytes: $RES_BYTES"
    echo "binary_md5: $(md5sum $MD5_FILES 2>/dev/null | tr '\r\n' '  ')"
    echo "luts_md5: $(md5sum $LUT_FILES 2>/dev/null | tr '\r\n' '  ')"
    for _e in "${ENV[@]}"; do echo "  env $_e"; done
    echo "--- BEGIN $ARM ---"
} >"$LOG" 2>&1

timeout 1800 env "${ENV[@]}" "$BIN" q8_strip_profile </dev/null >>"$LOG" 2>&1
rc=$?
echo "--- END $ARM rc=$rc ---" >>"$LOG"

ACT_AFTER="$(md5_of "$OBJ")"
dqok=0
[ -n "$ACT_AFTER" ] && [ "$ACT_BEFORE" = "$PIN_MD5" ] && [ "$ACT_AFTER" = "$PIN_MD5" ] && [ "$EXPECT_MD5" = "$PIN_MD5" ] && dqok=1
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
nsram=$(prof_cnt_re "$LOG" "^\[PROF SRAM\] base=0x[1-9a-fA-F][0-9a-fA-F]* reserved_bytes=${RES_BYTES} ")
nverpass=$(prof_cnt_re "$LOG" '^\[PROF VERIFY\].*result=PASS')
nverfail=$(prof_cnt_re "$LOG" '^\[PROF VERIFY\].*result=FAIL')
nverall=$(prof_cnt_re "$LOG" '^\[PROF VERIFY\]')
ntime_arm=0
for _a in dequant dequant_sram chain chain_sram; do
    _c=$(prof_cnt_re "$LOG" "^\[PROF TIME\] shape=${NN}x${KK} N=${NN} K=${KK} n_tok=${NTOK} arm=${_a} median=[0-9.]+ min=[0-9.]+ max=[0-9.]+ runs=${EXPECT_RUNS} warmup=${EXPECT_WARM} ok=1$")
    [ "$_c" -eq 1 ] && ntime_arm=$((ntime_arm + 1))
done
kgrep=0; grep -aq "^kernel_dequant: ${KERNEL}$" "$LOG" && kgrep=1
reg_ok=0; prof_grep "$LOG" "^\[PROF REGIME\] carrier=scal-pass-in-pass-mme .*mme_in_pass_ready=1 mme_buffers_fenced=1 .*kernel_dequant=${KERNEL} .*runs=${EXPECT_RUNS} warmup=${EXPECT_WARM} sweep=grid noverify=${NOVER}$" | grep -qa . && reg_ok=1
dqline_ok=0; prof_grep "$LOG" "^\[PROF DQ\] kernel_dequant=${KERNEL} verify=${VEXP} noverify=${NOVER} shape_match=1 verify_ntoks=1$" | grep -qa . && dqline_ok=1

nv_cast=0; nv_mme=0; nv_chain=0; nv_dq=0; nv_dqs=0; nv_ms=0; nv_cs=0
if [ "$MODE" = verify ]; then
    nv_cast=$(prof_cnt_re "$LOG" "^\[PROF VERIFY\] shape=${NN}x${KK} n_tok=${NTOK} check=cast result=PASS compared=${CMP_CAST} mismatches=0 tol=bit-exact$")
    nv_mme=$(prof_cnt_re "$LOG" "^\[PROF VERIFY\] shape=${NN}x${KK} n_tok=${NTOK} check=mme result=PASS tokens=${CMP_TOKS}/${NTOK} compared=${CMP_MC} mismatches=0 bitdiff=[0-9]+ nans=0 sentinel_left=0 ")
    nv_chain=$(prof_cnt_re "$LOG" "^\[PROF VERIFY\] shape=${NN}x${KK} n_tok=${NTOK} check=chain result=PASS tokens=${CMP_TOKS}/${NTOK} compared=${CMP_MC} mismatches=0 outside_bad=0 nans=0 ")
    nv_dq=$(prof_cnt_re "$LOG" "^\[PROF VERIFY\] shape=${NN}x${KK} n_tok=${NTOK} check=dequant result=PASS compared=${CMP_DQ} mismatches=0 negzero_ref=[0-9]+ negzero_to_poszero=[0-9]+ ")
    nv_dqs=$(prof_cnt_re "$LOG" "^\[PROF VERIFY\] shape=${NN}x${KK} n_tok=${NTOK} check=dequant_sram result=PASS compared=${CMP_DQ} mismatches=0 hbm_mismatches=0 negzero_to_poszero=[0-9]+ sram_base=0x[0-9a-f]+ ")
    nv_ms=$(prof_cnt_re "$LOG" "^\[PROF VERIFY\] shape=${NN}x${KK} n_tok=${NTOK} check=mme_sram result=PASS tokens=${CMP_TOKS}/${NTOK} compared=${CMP_MC} mismatches=0 ref_bitdiff=[0-9]+ hbm_bitdiff=0 nans=0 sentinel_left=0 ")
    nv_cs=$(prof_cnt_re "$LOG" "^\[PROF VERIFY\] shape=${NN}x${KK} n_tok=${NTOK} check=chain_sram result=PASS tokens=${CMP_TOKS}/${NTOK} compared=${CMP_MC} mismatches=0 outside_bad=0 hbm_bitdiff=0 nans=0 ")
fi

emptyfail=0
[ "$ntime" -ne "$EXPECT_TIME" ] && emptyfail=1
[ "$ntime_arm" -ne 4 ] && emptyfail=1
[ "$nmme" -ne 0 ] && emptyfail=1
[ "$nsum" -ne 0 ] && emptyfail=1
[ "$nref" -ne 0 ] && emptyfail=1
[ "$nsram" -ne 1 ] && emptyfail=1
[ "$nverpass" -ne "$EXPECT_VERIFY" ] && emptyfail=1
[ "$nverfail" -ne 0 ] && emptyfail=1
[ "$nverall" -ne "$EXPECT_VERIFY" ] && emptyfail=1
if [ "$MODE" = verify ]; then
    for _v in "$nv_cast" "$nv_mme" "$nv_chain" "$nv_dq" "$nv_dqs" "$nv_ms" "$nv_cs"; do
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

TMP="$(mktemp "${TMPDIR:-/tmp}/h1477chain.XXXXXX")" || exit 1
trap 'rm -f "$TMP"' EXIT
{
    echo "--- SUMMARY $ARM ---"
    echo "cell: label=$LABEL N=$NN K=$KK n_tok=$NTOK mode=$MODE tag=$tag arms=$ARMS kernel=$KERNEL verify=$VEXP expect_verify_lines=$EXPECT_VERIFY expect_pass_verified=$EXPECT_PASS_VERIFIED expect_time_lines=$EXPECT_TIME runs=$EXPECT_RUNS warmup=$EXPECT_WARM"
    echo "sram: $(grep -a '^\[PROF SRAM\]' "$LOG" | head -1 | tr -d '\r')"
    echo "regime: $(grep -a '^\[PROF REGIME\]' "$LOG" | head -1 | tr -d '\r')"
    echo "dqline: $(grep -a '^\[PROF DQ\]' "$LOG" | head -1 | tr -d '\r')"
    echo ""
    echo "timing table (us/run): label | shape | n_tok | mode | tag | arm | median | min | max | runs | warmup"
    awk -v label="$LABEL" -v mode="$MODE" -v tag="$tag" '
        /^--- SUMMARY /{exit}
        /^\[PROF TIME\]/ {
            delete v
            for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
            printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s\n", label, v["shape"], v["n_tok"], mode, tag, v["arm"], v["median"], v["min"], v["max"], v["runs"], v["warmup"]
        }' "$LOG"
    echo ""
    echo "verify lines:"
    grep -a '^\[PROF VERIFY\]' "$LOG" | tr -d '\r' | sed 's/^/  /'
    echo "counts: time=$ntime time_arms=$ntime_arm mme=$nmme sum=$nsum refuse=$nref sram_lines=$nsram"
    echo "        verify_pass=$nverpass verify_fail=$nverfail verify_all=$nverall want_pass=$EXPECT_VERIFY"
    echo "        verify_checks cast=$nv_cast mme=$nv_mme chain=$nv_chain dequant=$nv_dq dequant_sram=$nv_dqs mme_sram=$nv_ms chain_sram=$nv_cs"
    echo "        kernel_name_ok=$kgrep regime_ok=$reg_ok dqline_ok=$dqline_ok passline_ok=$passline"
    echo "kernel_object_md5 before=$ACT_BEFORE after=$ACT_AFTER expect=$EXPECT_MD5 pinned=$PIN_MD5 match=$dqok"
    echo "dequant_md5 actual=$ACT_AFTER expect=$EXPECT_MD5 match=$dqok kernel=$KERNEL object=$OBJ"
    if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
    [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
    [ "$fail" = 1 ] && echo "  !! [PROF FAIL] lines present"
    [ "$dqok" = 0 ] && echo "  !! KERNEL OBJECT MD5 MISMATCH -- actual=$ACT_AFTER expect=$EXPECT_MD5 pinned=$PIN_MD5"
    [ "$emptyfail" = 1 ] && echo "  !! EMPTY/INCOMPLETE/COUNT/NAME/VERIFY MISMATCH (want time=$EXPECT_TIME arms=4 mme=0 sum=0 refuse=0 sram=1 verify_lines=$EXPECT_VERIFY pass_verified=$EXPECT_PASS_VERIFIED; runs=$EXPECT_RUNS warmup=$EXPECT_WARM)"
    echo "  end: ${endline:-'(none)'}"
    echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
    echo "  log: $LOG"
} >"$TMP"
cat "$TMP" >>"$LOG"
cat "$TMP"
awk '/^--- SUMMARY /{exit} {print}' "$LOG" 2>/dev/null | \
    grep -aE '^\[PROF (SRAM|REGIME|DQ|TIME|VERIFY)\]' 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' || true
[ "$pass" = 1 ] || exit 1
