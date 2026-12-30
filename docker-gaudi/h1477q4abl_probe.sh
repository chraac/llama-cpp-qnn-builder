#!/bin/bash
# h1477q4abl_probe.sh -- in-container probe for the h1477q4 Q4_0 blk128-plane
# dequant instruction-removal ablation (gaudi-bringup
# dequant_q4_0_f16_blk128; tree build_gaudi_h1477_q4abl).
#
# One invocation = one fresh device process = one (body, shape) cell:
#   body   full nostore nodecode noconvert nomath nomul nosign loadonly storeonly
#   shape  N x K (single cell, row0 = 0, rows = N; K default 5120, N % 512 == 0)
# The selected ELF is dequant_q4_0_f16_blk128_abl_<body> via
# GAUDI_DQ4B_KERNEL. Only body=full runs the host-reference verification block
# ([DQ4B VERIFY] ... result=PASS, mismatches=0 slack_bad=0, [DQ4B PASS]); every
# other body runs with GAUDI_DQ4B_NOREF=1 (wrong output by design, 0 PASS
# lines, [DQ4B VERIFY] ... result=SKIP, [DQ4B TIMING-ONLY]).
# The rung forces GGML_GAUDI_BATCH=1, GGML_GAUDI_BATCH_WAIT=words and
# GAUDI_SUBMIT=legacy and times launch + flush_pass + synchronize per run;
# [DQ4B REGIME] and [DQ4B TIME] print the kernel, regime and cell timing.
#
# usage: h1477q4abl_probe.sh preflight
#        h1477q4abl_probe.sh <body> <N> <K> [runs] [warmup]
#
# Env: H1477Q4ABL_TREE (default /mnt/build_gaudi), H1477Q4ABL_EXPECT_MD5
# (required for an arm: md5 of kernels/dequant_q4_0_f16_blk128_abl_<body>_gaudi2.o),
# H1477Q4ABL_RUNS / H1477Q4ABL_WARMUP (defaults 20 / 5),
# H1477Q4ABL_OUT (default ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1477q4abl).
# Every inherited GGML_GAUDI_*/GAUDI_* knob is cleared before the base env is
# set; GGML_GAUDI_BATCH=1 is set explicitly.
#
# Gate: rc 0, no [DQ4B FAIL], final [DQ4B PASS] (full) or [DQ4B TIMING-ONLY]
# (others), no fault line, no MOCK launcher, [DQ4B REGIME] names the selected
# kernel and the expected noverify mode, exactly 1 [DQ4B TIME] line, the
# expected verify result lines (full: 1 PASS, 0 SKIP, 0 FAIL; others: 1 SKIP,
# 0 PASS, 0 FAIL), the selected kernel object's md5 (header before, post-run
# after) equals H1477Q4ABL_EXPECT_MD5, and binary/luts md5s match the header.
set -u

md5_of() { md5sum "$1" 2>/dev/null | awk '{print $1}' | tr -d '\r\n'; }
MD5_FILES="gaudi-bringup libggml-gaudi.so libscal.so libhl_logger.so kernels/dequant_q4_0_f16_blk128_gaudi2.o kernels/dequant_q4_0_f16_blk128_abl_full_gaudi2.o kernels/dequant_q4_0_f16_blk128_abl_loadonly_gaudi2.o kernels/dequant_q4_0_f16_blk128_abl_noconvert_gaudi2.o kernels/dequant_q4_0_f16_blk128_abl_nodecode_gaudi2.o kernels/dequant_q4_0_f16_blk128_abl_nomath_gaudi2.o kernels/dequant_q4_0_f16_blk128_abl_nomul_gaudi2.o kernels/dequant_q4_0_f16_blk128_abl_nosign_gaudi2.o kernels/dequant_q4_0_f16_blk128_abl_nostore_gaudi2.o kernels/dequant_q4_0_f16_blk128_abl_storeonly_gaudi2.o"
PREFLIGHT_FILES="$MD5_FILES kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin"

# ---- preflight mode: verify the synced tree's runtime files and objects ----
if [ "${1:-}" = preflight ]; then
    TREE="${H1477Q4ABL_TREE:-/mnt/build_gaudi}"
    cd "$TREE" || { echo "PREFLIGHT_FAIL tree $TREE"; exit 1; }
    for f in $PREFLIGHT_FILES; do
        [ -f "$f" ] || { echo "PREFLIGHT_FAIL missing $f"; exit 1; }
    done
    for f in $PREFLIGHT_FILES; do
        m="$(md5_of "$f")"
        [ -n "$m" ] || { echo "PREFLIGHT_FAIL md5 $f"; exit 1; }
        echo "PREFLIGHT_MD5 $f $m"
    done
    rv="$(head -n 1 h1477q4abl_rev.txt 2>/dev/null | tr -d '\r\n')"
    [ -n "$rv" ] || { echo "PREFLIGHT_FAIL h1477q4abl_rev.txt blank"; exit 1; }
    echo "PREFLIGHT_REV $rv"
    echo "PREFLIGHT_OK"
    exit 0
fi

BODY="${1:-}"
NN="${2:-}"
KK="${3:-}"
RUNS_ARG="${4:-}"
WARM_ARG="${5:-}"
usage() {
    echo "usage: h1477q4abl_probe.sh preflight | <full|nostore|nodecode|noconvert|nomath|nomul|nosign|loadonly|storeonly> <N> <K> [runs] [warmup]" >&2
    exit 2
}
case "$BODY" in
    full|nostore|nodecode|noconvert|nomath|nomul|nosign|loadonly|storeonly) ;;
    *) usage ;;
esac
case "$NN" in ''|*[!0-9]*|0) echo "h1477q4abl: bad N '$NN'" >&2; exit 2 ;; esac
case "$KK" in ''|*[!0-9]*|0) echo "h1477q4abl: bad K '$KK'" >&2; exit 2 ;; esac
runs="${RUNS_ARG:-${H1477Q4ABL_RUNS:-20}}"
warm="${WARM_ARG:-${H1477Q4ABL_WARMUP:-5}}"
case "$runs" in ''|*[!0-9]*|0) echo "h1477q4abl: bad runs '$runs'" >&2; exit 2 ;; esac
case "$warm" in ''|*[!0-9]*) echo "h1477q4abl: bad warmup '$warm'" >&2; exit 2 ;; esac

TREE="${H1477Q4ABL_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1477q4abl: build tree missing ($TREE)" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(head -n 1 h1477q4abl_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV="h1477q4abl_unknown"
REV="$(printf '%s' "$REV" | sed 's/[^A-Za-z0-9._-]/_/g')"
OUT="${H1477Q4ABL_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1477q4abl}"
mkdir -p "$OUT" || exit 1
BIN=./gaudi-bringup
[ -x "$BIN" ] || { echo "h1477q4abl: gaudi-bringup not found in $TREE" >&2; exit 1; }

ARM="${BODY}_${NN}x${KK}"
KERNEL="dequant_q4_0_f16_blk128_abl_${BODY}"
OBJ="kernels/${KERNEL}_gaudi2.o"
[ -f "$OBJ" ] || { echo "h1477q4abl: kernel object missing: $TREE/$OBJ" >&2; exit 1; }
EXPECT_MD5="${H1477Q4ABL_EXPECT_MD5:-}"
case "$EXPECT_MD5" in
    *[!0-9a-f]*|'') echo "h1477q4abl: H1477Q4ABL_EXPECT_MD5 missing/bad ('$EXPECT_MD5')" >&2; exit 2 ;;
esac
[ "${#EXPECT_MD5}" -eq 32 ] || { echo "h1477q4abl: H1477Q4ABL_EXPECT_MD5 not 32 hex" >&2; exit 2; }
ACT_BEFORE="$(md5_of "$OBJ")"
LOG="$OUT/${ARM}.${REV}.log"
FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|Going to reset|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Segmentation fault|SIGSEGV|ggml_abort|DEVICE FAULT|kernel ELF not found|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|upload failed|upload failed|ctx_init failed|scal_init failed|Compute error'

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
if [ "$BODY" = full ]; then
    VEXP=run
    NOVERIFY_N=0
    EXPECT_PASS=1
    EXPECT_SKIP=0
    EXPECT_VERIFY=1
else
    VEXP=skip
    NOVERIFY_N=1
    EXPECT_PASS=0
    EXPECT_SKIP=1
    EXPECT_VERIFY=0
    ENV+=("GAUDI_DQ4B_NOREF=1")
fi
ENV+=(
    "GAUDI_DQ4B_KERNEL=$KERNEL"
    "GAUDI_DQ4B_N=$NN"
    "GAUDI_DQ4B_K=$KK"
    "GAUDI_DQ4B_RUNS=$runs"
    "GAUDI_DQ4B_WARMUP=$warm"
    "GAUDI_DQ4B_PARTS=24"
)

{
    echo "=== h1477q4abl $ARM body=$BODY @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
    echo "arm: $ARM body=$BODY N=$NN K=$KK runs=$runs warmup=$warm parts=24"
    echo "kernel_dequant: $KERNEL"
    echo "kernel_object: $OBJ"
    echo "kernel_object_md5: $ACT_BEFORE"
    echo "expect_kernel_object_md5: $EXPECT_MD5"
    echo "expect_verify: $VEXP lines=$EXPECT_VERIFY noverify=$NOVERIFY_N"
    echo "binary_md5: $(md5sum $MD5_FILES 2>/dev/null | tr '\r\n' '  ')"
    echo "luts_md5: $(md5sum kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin 2>/dev/null | tr '\r\n' '  ')"
    for _e in "${ENV[@]}"; do echo "  env $_e"; done
    echo "--- BEGIN $ARM ---"
} >"$LOG" 2>&1

timeout 1800 env "${ENV[@]}" "$BIN" dequant_q4_0_f16_blk128 </dev/null >>"$LOG" 2>&1
rc=$?
echo "--- END $ARM rc=$rc ---" >>"$LOG"

ACT_AFTER="$(md5_of "$OBJ")"
dqok=0
[ -n "$ACT_AFTER" ] && [ "$ACT_BEFORE" = "$EXPECT_MD5" ] && [ "$ACT_AFTER" = "$EXPECT_MD5" ] && dqok=1
fault=0; grep -aqE "$FAULT_RE" "$LOG" && fault=1
mock=0; grep -aq 'MOCK launcher' "$LOG" && mock=1
fail=0; grep -aq '^\[DQ4B FAIL\]' "$LOG" && fail=1
endline=$(grep -a "^--- END $ARM rc=" "$LOG" 2>/dev/null | tail -1 | tr -d '\r')
era=0; case "$endline" in *rc=0*) era=1 ;; esac
npassline=$(grep -ac '^\[DQ4B PASS\]$' "$LOG" 2>/dev/null || true); npassline=${npassline:-0}
ntimonly=$(grep -ac '^\[DQ4B TIMING-ONLY\]$' "$LOG" 2>/dev/null || true); ntimonly=${ntimonly:-0}
ntime=$(grep -ac '^\[DQ4B TIME\]' "$LOG" 2>/dev/null || true); ntime=${ntime:-0}
nperf=$(grep -ac '^\[DQ4B PERF\]' "$LOG" 2>/dev/null || true); nperf=${nperf:-0}
nregime=$(grep -ac '^\[DQ4B REGIME\]' "$LOG" 2>/dev/null || true); nregime=${nregime:-0}
nverpass=$(grep -ac '^\[DQ4B VERIFY\].*result=PASS' "$LOG" 2>/dev/null || true); nverpass=${nverpass:-0}
nverfail=$(grep -ac '^\[DQ4B VERIFY\].*result=FAIL' "$LOG" 2>/dev/null || true); nverfail=${nverfail:-0}
nverskip=$(grep -ac '^\[DQ4B VERIFY\].*result=SKIP' "$LOG" 2>/dev/null || true); nverskip=${nverskip:-0}
nverall=$(grep -ac '^\[DQ4B VERIFY\]' "$LOG" 2>/dev/null || true); nverall=${nverall:-0}
kgrep=0; grep -aq "^\[DQ4B KERNEL\] ${KERNEL}$" "$LOG" && kgrep=1
reg_ok=0
if [ "$NOVERIFY_N" = 0 ]; then
    grep -aqE "^\[DQ4B REGIME\].*kernel_dequant=${KERNEL}( |$).*noverify=0( |$)" "$LOG" && reg_ok=1
else
    grep -aqE "^\[DQ4B REGIME\].*noverify=1( |$)" "$LOG" && grep -aqE "^\[DQ4B REGIME\].*kernel_dequant=${KERNEL}( |$)" "$LOG" && reg_ok=1
fi
regbatch_ok=0
grep -aqE "^\[DQ4B REGIME\].*batch_forced=1 batch_wait=words submit=legacy parts_hint=24" "$LOG" && regbatch_ok=1
ndqline=0
if [ "$BODY" = full ]; then
    ndqline=$(grep -ac '^\[DQ4B VERIFY\].*check=dequant result=PASS.*mismatches=0 slack_bad=0' "$LOG" 2>/dev/null || true); ndqline=${ndqline:-0}
else
    ndqline=$(grep -ac '^\[DQ4B VERIFY\].*check=dequant result=SKIP noverify=1' "$LOG" 2>/dev/null || true); ndqline=${ndqline:-0}
fi
timreg_ok=0
if [ "$BODY" = full ]; then
    grep -aqE "^\[DQ4B TIME\] shape=${NN}x${KK} N=${NN} K=${KK} rows=${NN} .*verify=run ok=1$" "$LOG" && timreg_ok=1
else
    grep -aqE "^\[DQ4B TIME\] shape=${NN}x${KK} N=${NN} K=${KK} rows=${NN} .*verify=skip ok=1$" "$LOG" && timreg_ok=1
fi
emptyfail=0
[ "$ntime" -ne 1 ] && emptyfail=1
[ "$nperf" -ne 1 ] && emptyfail=1
[ "$nregime" -ne 1 ] && emptyfail=1
[ "$npassline" -ne "$EXPECT_PASS" ] && emptyfail=1
[ "$ntimonly" -ne "$EXPECT_SKIP" ] && emptyfail=1
[ "$nverpass" -ne "$EXPECT_VERIFY" ] && emptyfail=1
[ "$nverfail" -ne 0 ] && emptyfail=1
[ "$nverskip" -ne "$EXPECT_SKIP" ] && emptyfail=1
[ "$nverall" -ne 1 ] && emptyfail=1
[ "$kgrep" -ne 1 ] && emptyfail=1
[ "$reg_ok" -ne 1 ] && emptyfail=1
[ "$regbatch_ok" -ne 1 ] && emptyfail=1
[ "$ndqline" -ne 1 ] && emptyfail=1
[ "$timreg_ok" -ne 1 ] && emptyfail=1
pass=0
if [ "$rc" = 0 ] && [ "$era" = 1 ] && [ "$fault" = 0 ] && [ "$mock" = 0 ] && [ "$fail" = 0 ] \
   && [ "$emptyfail" = 0 ] && [ "$dqok" = 1 ]; then
    pass=1
fi

# effective bytes each body actually moves (verified against the built .tpcasm;
# see the summary note): nomath's w_d scale loads are DCE'd (reads q only);
# storeonly reads nothing; nostore/loadonly write nothing (sink store
# unreachable); the convert/decode/math removals keep both planes live.
case "$BODY" in
    storeonly) READ_Q=0; READ_D=0; WRITES=1 ;;
    nomath)    READ_Q=1; READ_D=0; WRITES=1 ;;
    nostore)   READ_Q=1; READ_D=1; WRITES=0 ;;
    loadonly)  READ_Q=1; READ_D=1; WRITES=0 ;;
    *)         READ_Q=1; READ_D=1; WRITES=1 ;;
esac

TMP="$(mktemp "${TMPDIR:-/tmp}/h1477q4abl.XXXXXX")" || exit 1
trap 'rm -f "$TMP"' EXIT
{
    echo "--- SUMMARY $ARM ---"
    echo "cell: body=$BODY N=$NN K=$KK arm=$ARM kernel=$KERNEL verify=$VEXP noverify=$NOVERIFY_N runs=$runs warmup=$warm"
    echo "regime: $(grep -a '^\[DQ4B REGIME\]' "$LOG" | head -1 | tr -d '\r')"
    echo "kernel: $(grep -a '^\[DQ4B KERNEL\]' "$LOG" | head -1 | tr -d '\r')"
    echo "verify_line: $(grep -a '^\[DQ4B VERIFY\]' "$LOG" | head -1 | tr -d '\r')"
    echo ""
    echo "timing table (us/run): body | shape | arm | median | min | max"
    awk -v body="$BODY" -v arm="$ARM" '
        /^--- SUMMARY /{exit}
        /^\[DQ4B TIME\]/ {
            delete v
            for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
            printf "  %s | %s | %s | %s | %s | %s\n", body, v["shape"], arm, v["median"], v["min"], v["max"]
        }' "$LOG"
    echo ""
    echo "traffic table (bytes the body actually moves: read = N*K*(8*reads_q + reads_d)/16 (q = N*K/2, d = N*K/16), write = 2*N*K if it stores; rates over median):"
    echo "  body | shape | arm | median_us | min_us | max_us | read_bytes | write_bytes | read_gbs | write_gbs | agg_gbs"
    awk -v rq="$READ_Q" -v rd="$READ_D" -v wrf="$WRITES" -v body="$BODY" -v arm="$ARM" '
        /^--- SUMMARY /{exit}
        /^\[DQ4B TIME\]/ {
            delete v
            for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
            N = v["N"] + 0; K = v["K"] + 0; med = v["median"] + 0
            rdb = rq * N * K * 8.0 / 16.0 + rd * N * K / 16.0
            wrb = wrf * 2.0 * N * K
            rg = med > 0 ? rdb / med / 1000.0 : 0
            wg = med > 0 ? wrb / med / 1000.0 : 0
            ag = med > 0 ? (rdb + wrb) / med / 1000.0 : 0
            printf "  %s | %s | %s | %s | %s | %s | %.0f | %.0f | %.2f | %.2f | %.2f\n",
                body, v["shape"], arm, v["median"], v["min"], v["max"], rdb, wrb, rg, wg, ag
        }' "$LOG"
    echo ""
    echo "verify lines:"
    grep -a '^\[DQ4B VERIFY\]' "$LOG" | tr -d '\r' | sed 's/^/  /'
    echo "counts: time=$ntime perf=$nperf regime=$nregime pass_marker=$npassline timing_only_marker=$ntimonly"
    echo "        verify_pass=$nverpass verify_skip=$nverskip verify_fail=$nverfail verify_all=$nverall"
    echo "        kernel_name_ok=$kgrep regime_ok=$reg_ok regime_batch_ok=$regbatch_ok verify_line_ok=$ndqline time_shape_ok=$timreg_ok"
    echo "kernel_object_md5 before=$ACT_BEFORE after=$ACT_AFTER expect=$EXPECT_MD5 match=$dqok"
    echo "dequant_md5 actual=$ACT_AFTER expect=$EXPECT_MD5 match=$dqok kernel=$KERNEL object=$OBJ"
    if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
    [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
    [ "$fail" = 1 ] && echo "  !! [DQ4B FAIL] lines present"
    [ "$dqok" = 0 ] && echo "  !! KERNEL OBJECT MD5 MISMATCH -- actual=$ACT_AFTER expect=$EXPECT_MD5 kernel=$KERNEL"
    [ "$emptyfail" = 1 ] && echo "  !! EMPTY/INCOMPLETE/COUNT/NAME MISMATCH (want time=1 perf=1 regime=1 pass=$EXPECT_PASS timing_only=$EXPECT_SKIP verify_pass=$EXPECT_VERIFY verify_skip=$EXPECT_SKIP kernel=$KERNEL verify=$VEXP)"
    echo "  end: ${endline:-'(none)'}"
    echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
    echo "  log: $LOG"
} >"$TMP"
cat "$TMP" >>"$LOG"
cat "$TMP"
awk '/^--- SUMMARY /{exit} {print}' "$LOG" 2>/dev/null | \
    grep -aE '^\[DQ4B (REGIME|KERNEL|TIME|VERIFY|PERF)\]' 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' || true
[ "$pass" = 1 ] || exit 1
