#!/bin/bash
# h1477un_probe.sh -- in-container probe for the Q8_0 dequant unroll test
# (gaudi-bringup q8_strip_profile; tree build_gaudi_h1477un).
#
# One invocation = one fresh device process = one (body, shape, mode) arm:
#   body   product | un4 | un8
#            product -> dequant_q8_0_f16      (product r2 control)
#            un4     -> dequant_q8_0_f16_un4  (unroll_count(4) on both k loops)
#            un8     -> dequant_q8_0_f16_un8  (manual 8-window paired loop)
#   shape  N x K (K = 5120, n_tok = 2), target always hbm
#   mode   check : verification ON. Runs the host-reference check (r2 -0->+0
#                  rule) AND the cross-kernel bit-exact check against the
#                  PRODUCT dequant_q8_0_f16 ELF's output in the same HBM slot
#                  (check=dequant_xkernel, mismatches must be 0). 5 PASS lines:
#                  cast, mme, chain, dequant_xkernel, dequant.
#          timed : GAUDI_PROF_NOVERIFY=1, clean timing only (0 verify lines).
# The selected ELF is passed via GAUDI_PROF_DQ_KERNEL.
#
# usage: h1477un_probe.sh preflight
#        h1477un_probe.sh <product|un4|un8> <N> <K> <check|timed> <rep> [runs] [warmup]
#
# Env: H1477UN_TREE (default /mnt/build_gaudi), H1477UN_EXPECT_MD5 (required
# for an arm: md5 of the selected kernels/<kernel>_gaudi2.o),
# H1477UN_RUNS / H1477UN_WARMUP (defaults: check 1/0, timed 20/5),
# H1477UN_OUT (default ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1477un).
# Every inherited GGML_GAUDI_*/GAUDI_* knob is cleared before the base env is
# set; GGML_GAUDI_BATCH=1 is passed explicitly on every arm.
set -u

md5_of() { md5sum "$1" 2>/dev/null | awk '{print $1}' | tr -d '\r\n'; }
KERNEL_MD5_FILES="kernels/dequant_q8_0_f16_gaudi2.o kernels/dequant_q8_0_f16_un4_gaudi2.o kernels/dequant_q8_0_f16_un8_gaudi2.o kernels/cast_f32_to_f16_gaudi2.o kernels/cast_f16_to_f32_gaudi2.o"
MD5_FILES="gaudi-bringup libggml-gaudi.so libscal.so libhl_logger.so $KERNEL_MD5_FILES"
PREFLIGHT_FILES="$MD5_FILES kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin"

# ---- preflight mode: verify the synced tree's runtime files and objects ----
if [ "${1:-}" = preflight ]; then
    TREE="${H1477UN_TREE:-/mnt/build_gaudi}"
    cd "$TREE" || { echo "PREFLIGHT_FAIL tree $TREE"; exit 1; }
    for f in $PREFLIGHT_FILES; do
        [ -f "$f" ] || { echo "PREFLIGHT_FAIL missing $f"; exit 1; }
    done
    for f in $PREFLIGHT_FILES; do
        m="$(md5_of "$f")"
        [ -n "$m" ] || { echo "PREFLIGHT_FAIL md5 $f"; exit 1; }
        echo "PREFLIGHT_MD5 $f $m"
    done
    rv="$(head -n 1 h1477un_rev.txt 2>/dev/null | tr -d '\r\n')"
    [ -n "$rv" ] || { echo "PREFLIGHT_FAIL h1477un_rev.txt blank"; exit 1; }
    echo "PREFLIGHT_REV $rv"
    echo "PREFLIGHT_OK"
    exit 0
fi

BODY="${1:-}"
NN="${2:-}"
KK="${3:-}"
MODE="${4:-}"
REP="${5:-}"
RUNS_ARG="${6:-}"
WARM_ARG="${7:-}"
usage() {
    echo "usage: h1477un_probe.sh preflight | <product|un4|un8> <N> <K> <check|timed> <rep> [runs] [warmup]" >&2
    exit 2
}
case "$BODY" in
    product) KERNEL="dequant_q8_0_f16" ;;
    un4)     KERNEL="dequant_q8_0_f16_un4" ;;
    un8)     KERNEL="dequant_q8_0_f16_un8" ;;
    *) usage ;;
esac
case "$NN" in ''|*[!0-9]*|0) echo "h1477un: bad N '$NN'" >&2; exit 2 ;; esac
case "$KK" in ''|*[!0-9]*|0) echo "h1477un: bad K '$KK'" >&2; exit 2 ;; esac
[ $((KK % 32)) -eq 0 ] || { echo "h1477un: K '$KK' not a multiple of 32" >&2; exit 2; }
case "$MODE" in check|timed) ;; *) usage ;; esac
case "$REP" in ''|*[!0-9]*) echo "h1477un: bad rep '$REP'" >&2; exit 2 ;; esac
if [ "$MODE" = check ]; then
    [ "$REP" = 0 ] || { echo "h1477un: check mode requires rep 0" >&2; exit 2; }
    default_runs="${H1477UN_RUNS:-1}"
    default_warm="${H1477UN_WARMUP:-0}"
else
    [ "$REP" -ge 1 ] || { echo "h1477un: timed mode requires rep >= 1" >&2; exit 2; }
    default_runs="${H1477UN_RUNS:-20}"
    default_warm="${H1477UN_WARMUP:-5}"
fi
runs="${RUNS_ARG:-$default_runs}"
warm="${WARM_ARG:-$default_warm}"
case "$runs" in ''|*[!0-9]*|0) echo "h1477un: bad runs '$runs'" >&2; exit 2 ;; esac
case "$warm" in ''|*[!0-9]*) echo "h1477un: bad warmup '$warm'" >&2; exit 2 ;; esac

TREE="${H1477UN_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1477un: build tree missing ($TREE)" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(head -n 1 h1477un_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV="h1477un_unknown"
REV="$(printf '%s' "$REV" | sed 's/[^A-Za-z0-9._-]/_/g')"
OUT="${H1477UN_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1477un}"
mkdir -p "$OUT" || exit 1
BIN=./gaudi-bringup
[ -x "$BIN" ] || { echo "h1477un: gaudi-bringup not found in $TREE" >&2; exit 1; }

if [ "$MODE" = check ]; then
    ARM="check_${BODY}_${NN}x${KK}"
else
    ARM="timed_${BODY}_${NN}x${KK}_p${REP}"
fi
OBJ="kernels/${KERNEL}_gaudi2.o"
[ -f "$OBJ" ] || { echo "h1477un: kernel object missing: $TREE/$OBJ" >&2; exit 1; }
EXPECT_MD5="${H1477UN_EXPECT_MD5:-}"
case "$EXPECT_MD5" in
    *[!0-9a-f]*|'') echo "h1477un: H1477UN_EXPECT_MD5 missing/bad ('$EXPECT_MD5')" >&2; exit 2 ;;
esac
[ "${#EXPECT_MD5}" -eq 32 ] || { echo "h1477un: H1477UN_EXPECT_MD5 not 32 hex" >&2; exit 2; }
ACT_BEFORE="$(md5_of "$OBJ")"
LOG="$OUT/${ARM}.${REV}.log"
FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|Going to reset|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed|DEVICE FAULT'

# Clear inherited gaudi knobs so the product defaults are what the rung reads.
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\|GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    unset "$_k"
done
unset GGML_SCHED_DEBUG

BASE=(
    "LD_LIBRARY_PATH=$TREE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "GGML_GAUDI_LAUNCH=hlthunk"
    "GGML_GAUDI_KERNEL_PATH=$TREE/kernels"
    "GGML_GAUDI_REQUIRE_DEVICE=1"
    "GGML_GAUDI_REQUIRE_LUTS=1"
    "GGML_GAUDI_BATCH=1"
)
ENV=("${BASE[@]}")
if [ "$MODE" = check ]; then
    VEXP=run
    NOVERIFY_EXP=0
    EXPECT_VERIFY=5
else
    VEXP=skip
    NOVERIFY_EXP=1
    EXPECT_VERIFY=0
    ENV+=("GAUDI_PROF_NOVERIFY=1")
fi
ENV+=(
    "GAUDI_PROF_SWEEP=grid"
    "GAUDI_PROF_N=$NN"
    "GAUDI_PROF_K=$KK"
    "GAUDI_PROF_NTOK=2"
    "GAUDI_PROF_ARMS=dequant"
    "GAUDI_PROF_RUNS=$runs"
    "GAUDI_PROF_WARMUP=$warm"
    "GAUDI_PROF_DQ_KERNEL=$KERNEL"
    "GAUDI_PROF_VERIFY_N=$NN"
    "GAUDI_PROF_VERIFY_K=$KK"
    "GAUDI_PROF_VERIFY_NTOK=2"
)

{
    echo "=== h1477un $ARM body=$BODY mode=$MODE rep=$REP target=hbm @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
    echo "arm: $ARM body=$BODY mode=$MODE rep=$REP target=hbm N=$NN K=$KK n_tok=2 arms=dequant runs=$runs warmup=$warm"
    echo "kernel_dequant: $KERNEL"
    echo "kernel_object: $OBJ"
    echo "kernel_object_md5: $ACT_BEFORE"
    echo "expect_kernel_object_md5: $EXPECT_MD5"
    echo "expect_verify: $VEXP lines=$EXPECT_VERIFY"
    echo "binary_md5: $(md5sum $MD5_FILES 2>/dev/null | tr '\r\n' '  ')"
    echo "luts_md5: $(md5sum kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin 2>/dev/null | tr '\r\n' '  ')"
    for _e in "${ENV[@]}"; do echo "  env $_e"; done
    echo "--- BEGIN $ARM ---"
} >"$LOG" 2>&1

timeout 1800 env "${ENV[@]}" "$BIN" q8_strip_profile </dev/null >>"$LOG" 2>&1
rc=$?
echo "--- END $ARM rc=$rc ---" >>"$LOG"

ACT_AFTER="$(md5_of "$OBJ")"
md5ok=0
[ -n "$ACT_AFTER" ] && [ "$ACT_BEFORE" = "$EXPECT_MD5" ] && [ "$ACT_AFTER" = "$EXPECT_MD5" ] && md5ok=1
fault=0; grep -aqE "$FAULT_RE" "$LOG" && fault=1
mock=0; grep -aq 'MOCK launcher' "$LOG" && mock=1
fail=0; grep -aq '^\[PROF FAIL\]' "$LOG" && fail=1
passline=0; grep -aq '^\[PROF PASS\]' "$LOG" && passline=1
endline=$(grep -a "^--- END $ARM rc=" "$LOG" 2>/dev/null | tail -1 | tr -d '\r')
era=0
case "$endline" in *rc=0*) era=1 ;; esac
ntime=$(grep -ac '^\[PROF TIME\]' "$LOG" 2>/dev/null || true); ntime=${ntime:-0}
nmme=$(grep -ac '^\[PROF MME\]' "$LOG" 2>/dev/null || true); nmme=${nmme:-0}
nsum=$(grep -ac '^\[PROF SUM\]' "$LOG" 2>/dev/null || true); nsum=${nsum:-0}
nref=$(grep -ac '^\[PROF REFUSE\]' "$LOG" 2>/dev/null || true); nref=${nref:-0}
nsram=$(grep -ac '^\[PROF SRAM\]' "$LOG" 2>/dev/null || true); nsram=${nsram:-0}
nverpass=$(grep -ac '^\[PROF VERIFY\].*result=PASS' "$LOG" 2>/dev/null || true); nverpass=${nverpass:-0}
nverfail=$(grep -ac '^\[PROF VERIFY\].*result=FAIL' "$LOG" 2>/dev/null || true); nverfail=${nverfail:-0}
nverall=$(grep -ac '^\[PROF VERIFY\]' "$LOG" 2>/dev/null || true); nverall=${nverall:-0}
nxk=0; ndq=0
if [ "$MODE" = check ]; then
    nxk=$(grep -ac "^\[PROF VERIFY\].*check=dequant_xkernel kernel=${KERNEL} ref_kernel=dequant_q8_0_f16 result=PASS.*mismatches=0 " "$LOG" 2>/dev/null || true); nxk=${nxk:-0}
    ndq=$(grep -ac '^\[PROF VERIFY\].*check=dequant result=PASS.*mismatches=0 ' "$LOG" 2>/dev/null || true); ndq=${ndq:-0}
fi
kgrep=0; grep -aq "^kernel_dequant: ${KERNEL}$" "$LOG" && kgrep=1
reg_ok=0; grep -aqE "^\[PROF REGIME\].*kernel_dequant=${KERNEL}( |\$)" "$LOG" && reg_ok=1
dqline_ok=0; grep -aqE "^\[PROF DQ\] kernel_dequant=${KERNEL} verify=${VEXP} noverify=${NOVERIFY_EXP}( |\$)" "$LOG" && dqline_ok=1
emptyfail=0
[ "$ntime" -ne 1 ] && emptyfail=1
[ "$nmme" -ne 0 ] && emptyfail=1
[ "$nsum" -ne 0 ] && emptyfail=1
[ "$nref" -ne 0 ] && emptyfail=1
[ "$nsram" -ne 0 ] && emptyfail=1
[ "$nverpass" -ne "$EXPECT_VERIFY" ] && emptyfail=1
[ "$nverfail" -ne 0 ] && emptyfail=1
[ "$nverall" -ne "$EXPECT_VERIFY" ] && emptyfail=1
if [ "$MODE" = check ]; then
    [ "$nxk" -ne 1 ] && emptyfail=1
    [ "$ndq" -ne 1 ] && emptyfail=1
fi
[ "$kgrep" -ne 1 ] && emptyfail=1
[ "$reg_ok" -ne 1 ] && emptyfail=1
[ "$dqline_ok" -ne 1 ] && emptyfail=1
pass=0
if [ "$rc" = 0 ] && [ "$era" = 1 ] && [ "$fault" = 0 ] && [ "$mock" = 0 ] && [ "$fail" = 0 ] \
   && [ "$passline" = 1 ] && [ "$emptyfail" = 0 ] && [ "$md5ok" = 1 ]; then
    pass=1
fi

# every body reads q + d (N*K*17/16) and writes the f16 strip (2*N*K)
READ_Q=1; READ_D=1; WRITES=1

TMP="$(mktemp "${TMPDIR:-/tmp}/h1477un.XXXXXX")" || exit 1
trap 'rm -f "$TMP"' EXIT
{
    echo "--- SUMMARY $ARM ---"
    echo "cell: body=$BODY mode=$MODE rep=$REP target=hbm N=$NN K=$KK n_tok=2 arm=dequant kernel=$KERNEL verify=$VEXP expect_verify_lines=$EXPECT_VERIFY"
    echo "regime: $(grep -a '^\[PROF REGIME\]' "$LOG" | head -1 | tr -d '\r')"
    echo "dqline: $(grep -a '^\[PROF DQ\]' "$LOG" | head -1 | tr -d '\r')"
    echo ""
    echo "timing table (us/run): body | shape | target | arm | median | min | max"
    awk -v body="$BODY" -v tgt="hbm" '
        /^--- SUMMARY /{exit}
        /^\[PROF TIME\]/ {
            delete v
            for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
            printf "  %s | %s | %s | %s | %s | %s | %s\n", body, v["shape"], tgt, v["arm"], v["median"], v["min"], v["max"]
        }' "$LOG"
    echo ""
    echo "traffic table (bytes moved; read = N*K*17/16, write = 2*N*K; rates over median):"
    echo "  body | shape | target | arm | median_us | min_us | max_us | read_bytes | write_bytes | read_gbs | write_gbs | agg_gbs"
    awk -v rq="$READ_Q" -v rd="$READ_D" -v wrf="$WRITES" -v body="$BODY" -v tgt="hbm" '
        /^--- SUMMARY /{exit}
        /^\[PROF TIME\]/ {
            delete v
            for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
            N = v["N"] + 0; K = v["K"] + 0; med = v["median"] + 0
            rdb = rq * N * K * (16.0 + rd) / 16.0; wrb = wrf * 2.0 * N * K
            rg = med > 0 ? rdb / med / 1000.0 : 0
            wg = med > 0 ? wrb / med / 1000.0 : 0
            ag = med > 0 ? (rdb + wrb) / med / 1000.0 : 0
            printf "  %s | %s | %s | %s | %s | %s | %s | %.0f | %.0f | %.2f | %.2f | %.2f\n",
                body, v["shape"], tgt, v["arm"], v["median"], v["min"], v["max"], rdb, wrb, rg, wg, ag
        }' "$LOG"
    echo ""
    echo "verify lines:"
    grep -a '^\[PROF VERIFY\]' "$LOG" | tr -d '\r' | sed 's/^/  /'
    echo "counts: time=$ntime mme=$nmme sum=$nsum refuse=$nref sram_lines=$nsram"
    echo "        verify_pass=$nverpass verify_fail=$nverfail verify_all=$nverall want_pass=$EXPECT_VERIFY xkernel_ok=$nxk dequant_ok=$ndq"
    echo "        kernel_name_ok=$kgrep regime_ok=$reg_ok dqline_ok=$dqline_ok"
    echo "kernel_object_md5 before=$ACT_BEFORE after=$ACT_AFTER expect=$EXPECT_MD5 match=$md5ok"
    echo "dequant_md5 actual=$ACT_AFTER expect=$EXPECT_MD5 match=$md5ok kernel=$KERNEL object=$OBJ"
    if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
    [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
    [ "$fail" = 1 ] && echo "  !! [PROF FAIL] lines present"
    [ "$md5ok" = 0 ] && echo "  !! KERNEL OBJECT MD5 MISMATCH -- actual=$ACT_AFTER expect=$EXPECT_MD5 kernel=$KERNEL"
    [ "$emptyfail" = 1 ] && echo "  !! EMPTY/INCOMPLETE/COUNT/NAME MISMATCH (want time=1 mme=0 sum=0 refuse=0 sram=0 verify=$EXPECT_VERIFY kernel=$KERNEL verify=$VEXP xkernel=$([ "$MODE" = check ] && echo 1 || echo 0) dequant=$([ "$MODE" = check ] && echo 1 || echo 0))"
    echo "  end: ${endline:-'(none)'}"
    echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
    echo "  log: $LOG"
} >"$TMP"
cat "$TMP" >>"$LOG"
cat "$TMP"
awk '/^--- SUMMARY /{exit} {print}' "$LOG" 2>/dev/null | \
    grep -aE '^\[PROF (REGIME|DQ|TIME|VERIFY)\]' 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' || true
[ "$pass" = 1 ] || exit 1
