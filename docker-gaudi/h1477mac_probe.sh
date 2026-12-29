#!/bin/bash
# h1477mac_probe.sh -- in-container probe for the h1477 Q8_0 dequant
# MAC-permutation prototype (gaudi-bringup q8_strip_profile; tree
# build_gaudi_h1477_mac).
#
# One invocation = one fresh device process = one (body, shape) cell:
#   body   full  -> dequant_q8_0_f16_abl_full (product control), verify ON
#          r1    -> dequant_q8_0_f16_macperm_r1 (bit-exact),     verify ON
#          r2v   -> dequant_q8_0_f16_macperm_r2, verify ON: the rung's
#                   bit-exact dequant check is expected to report a FAIL whose
#                   mismatches are the sign-of-zero elements (the rung aborts
#                   before timing on a verify failure, so there is no
#                   [PROF TIME] line in this arm)
#          r2t   -> dequant_q8_0_f16_macperm_r2, NOVERIFY timing companion
#                   (GAUDI_PROF_NOVERIFY=1; the verify failure of r2 aborts
#                   before the timing block, so r2 timing runs here)
#   shape  N x K (K = 5120, n_tok = 2)
# Target is always HBM: GAUDI_PROF_ARMS=dequant (output to the HBM B slot).
# The selected ELF is chosen by GAUDI_PROF_DQ_KERNEL: dequant_q8_0_f16_abl_full,
# dequant_q8_0_f16_macperm_r1 or dequant_q8_0_f16_macperm_r2.
#
# usage: h1477mac_probe.sh preflight
#        h1477mac_probe.sh <full|r1|r2v|r2t> <N> <K> <hbm> [runs] [warmup]
#
# Env: H1477MAC_TREE (default /mnt/build_gaudi), H1477MAC_EXPECT_MD5 (required
# for an arm: md5 of the selected kernels/<kernel>_gaudi2.o),
# H1477MAC_RUNS / H1477MAC_WARMUP (defaults 20 / 5),
# H1477MAC_OUT (default ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1477mac).
# Every inherited GGML_GAUDI_*/GAUDI_* knob is cleared before the base env is
# set; the rung itself forces GGML_GAUDI_BATCH=1, GGML_GAUDI_BATCH_WAIT=words
# and GAUDI_SUBMIT=legacy.
#
# Gate: summary appended to the raw log carries verify_result/dequant
# mismatches, timing, traffic, counts and gate PASS/FAIL. full/r1: rc 0, 4
# verify PASS lines including dequant mismatch 0, 1 [PROF TIME]. r2v: verify
# check=dequant result=FAIL with mismatches>0 (the expected sign-of-zero
# result), 3 other verify PASS lines, 0 [PROF TIME], rung may exit nonzero on
# that verify mismatch. r2t: 0 verify lines, 1 [PROF TIME], rc 0, [PROF PASS].
# All arms: no [PROF REFUSE], no MME/SUM/SRAM lines, no fault line, no MOCK
# launcher, selected kernel object md5 (header before, post-run after) equals
# H1477MAC_EXPECT_MD5, and binary/luts md5s match the header.
set -u

md5_of() { md5sum "$1" 2>/dev/null | awk '{print $1}' | tr -d '\r\n'; }
MD5_FILES="gaudi-bringup libggml-gaudi.so libscal.so libhl_logger.so kernels/dequant_q8_0_f16_gaudi2.o kernels/cast_f32_to_f16_gaudi2.o kernels/dequant_q8_0_f16_abl_full_gaudi2.o kernels/dequant_q8_0_f16_macperm_r1_gaudi2.o kernels/dequant_q8_0_f16_macperm_r2_gaudi2.o"
PREFLIGHT_FILES="$MD5_FILES kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin"

# ---- preflight mode: verify the synced tree's runtime files and objects ----
if [ "${1:-}" = preflight ]; then
    TREE="${H1477MAC_TREE:-/mnt/build_gaudi}"
    cd "$TREE" || { echo "PREFLIGHT_FAIL tree $TREE"; exit 1; }
    for f in $PREFLIGHT_FILES; do
        [ -f "$f" ] || { echo "PREFLIGHT_FAIL missing $f"; exit 1; }
    done
    for f in $PREFLIGHT_FILES; do
        m="$(md5_of "$f")"
        [ -n "$m" ] || { echo "PREFLIGHT_FAIL md5 $f"; exit 1; }
        echo "PREFLIGHT_MD5 $f $m"
    done
    rv="$(head -n 1 h1477mac_rev.txt 2>/dev/null | tr -d '\r\n')"
    [ -n "$rv" ] || { echo "PREFLIGHT_FAIL h1477mac_rev.txt blank"; exit 1; }
    echo "PREFLIGHT_REV $rv"
    echo "PREFLIGHT_OK"
    exit 0
fi

BODY="${1:-}"
NN="${2:-}"
KK="${3:-}"
TGT="${4:-}"
RUNS_ARG="${5:-}"
WARM_ARG="${6:-}"
usage() {
    echo "usage: h1477mac_probe.sh preflight | <full|r1|r2v|r2t> <N> <K> <hbm> [runs] [warmup]" >&2
    exit 2
}
case "$BODY" in
    full|r1|r2v|r2t) ;;
    *) usage ;;
esac
case "$NN" in ''|*[!0-9]*|0) echo "h1477mac: bad N '$NN'" >&2; exit 2 ;; esac
case "$KK" in ''|*[!0-9]*|0) echo "h1477mac: bad K '$KK'" >&2; exit 2 ;; esac
case "$TGT" in hbm|sram) ;; *) echo "h1477mac: bad target '$TGT' (hbm|sram)" >&2; exit 2 ;; esac
runs="${RUNS_ARG:-${H1477MAC_RUNS:-20}}"
warm="${WARM_ARG:-${H1477MAC_WARMUP:-5}}"
case "$runs" in ''|*[!0-9]*|0) echo "h1477mac: bad runs '$runs'" >&2; exit 2 ;; esac
case "$warm" in ''|*[!0-9]*) echo "h1477mac: bad warmup '$warm'" >&2; exit 2 ;; esac

TREE="${H1477MAC_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1477mac: build tree missing ($TREE)" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(head -n 1 h1477mac_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV="h1477mac_unknown"
REV="$(printf '%s' "$REV" | sed 's/[^A-Za-z0-9._-]/_/g')"
OUT="${H1477MAC_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1477mac}"
mkdir -p "$OUT" || exit 1
BIN=./gaudi-bringup
[ -x "$BIN" ] || { echo "h1477mac: gaudi-bringup not found in $TREE" >&2; exit 1; }

ARM="${BODY}_${NN}x${KK}_${TGT}"
case "$BODY" in
    full) KERNEL="dequant_q8_0_f16_abl_full" ;;
    r1)   KERNEL="dequant_q8_0_f16_macperm_r1" ;;
    r2v|r2t) KERNEL="dequant_q8_0_f16_macperm_r2" ;;
esac
OBJ="kernels/${KERNEL}_gaudi2.o"
[ -f "$OBJ" ] || { echo "h1477mac: kernel object missing: $TREE/$OBJ" >&2; exit 1; }
EXPECT_MD5="${H1477MAC_EXPECT_MD5:-}"
case "$EXPECT_MD5" in
    *[!0-9a-f]*|'') echo "h1477mac: H1477MAC_EXPECT_MD5 missing/bad ('$EXPECT_MD5')" >&2; exit 2 ;;
esac
[ "${#EXPECT_MD5}" -eq 32 ] || { echo "h1477mac: H1477MAC_EXPECT_MD5 not 32 hex" >&2; exit 2; }
ACT_BEFORE="$(md5_of "$OBJ")"
LOG="$OUT/${ARM}.${REV}.log"
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Segmentation fault|SIGSEGV|ggml_abort|DEVICE FAULT|completion STALLED'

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
MODE=""
if [ "$TGT" = sram ]; then
    EXPECT_SRAM=1
    ARMS=dequant_sram
    case "$BODY" in
        full|r1)
            MODE=verify_sram
            VEXP=run; EXPECT_VERIFY=7; EXPECT_TIME=1; EXPECT_FAIL=0; EXPECT_PASS=7 ;;
        r2t)
            MODE=timing_only
            VEXP=skip; EXPECT_VERIFY=0; EXPECT_TIME=1; EXPECT_FAIL=0; EXPECT_PASS=0
            ENV+=("GAUDI_PROF_NOVERIFY=1") ;;
        *)
            echo "h1477mac: body '$BODY' not supported on sram target (full|r1|r2t)" >&2
            exit 2 ;;
    esac
else
    EXPECT_SRAM=0
    ARMS=dequant
    case "$BODY" in
        full|r1)
            MODE=verify_hbm
            VEXP=run; EXPECT_VERIFY=4; EXPECT_TIME=1; EXPECT_FAIL=0; EXPECT_PASS=4 ;;
        r2v)
            MODE=verify_r2v
            VEXP=run; EXPECT_VERIFY=4; EXPECT_TIME=0; EXPECT_FAIL=1; EXPECT_PASS=3 ;;
        r2t)
            MODE=timing_only
            VEXP=skip; EXPECT_VERIFY=0; EXPECT_TIME=1; EXPECT_FAIL=0; EXPECT_PASS=0
            ENV+=("GAUDI_PROF_NOVERIFY=1") ;;
    esac
fi
ENV+=(
    "GAUDI_PROF_SWEEP=grid"
    "GAUDI_PROF_N=$NN"
    "GAUDI_PROF_K=$KK"
    "GAUDI_PROF_NTOK=2"
    "GAUDI_PROF_ARMS=$ARMS"
    "GAUDI_PROF_RUNS=$runs"
    "GAUDI_PROF_WARMUP=$warm"
    "GAUDI_PROF_DQ_KERNEL=$KERNEL"
    "GAUDI_PROF_VERIFY_N=$NN"
    "GAUDI_PROF_VERIFY_K=$KK"
    "GAUDI_PROF_VERIFY_NTOK=2"
)

{
    echo "=== h1477mac $ARM body=$BODY target=$TGT @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
    echo "arm: $ARM body=$BODY target=$TGT N=$NN K=$KK n_tok=2 arms=$ARMS runs=$runs warmup=$warm"
    echo "kernel_dequant: $KERNEL"
    echo "kernel_object: $OBJ"
    echo "kernel_object_md5: $ACT_BEFORE"
    echo "expect_kernel_object_md5: $EXPECT_MD5"
    echo "expect_verify: $VEXP lines=$EXPECT_VERIFY pass=$EXPECT_PASS fail=$EXPECT_FAIL time=$EXPECT_TIME"
    echo "expect_sram_lines: $EXPECT_SRAM"
    echo "binary_md5: $(md5sum $MD5_FILES 2>/dev/null | tr '\r\n' '  ')"
    echo "luts_md5: $(md5sum kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin 2>/dev/null | tr '\r\n' '  ')"
    for _e in "${ENV[@]}"; do echo "  env $_e"; done
    echo "--- BEGIN $ARM ---"
} >"$LOG" 2>&1

timeout 1800 env "${ENV[@]}" "$BIN" q8_strip_profile </dev/null >>"$LOG" 2>&1
rc=$?
echo "--- END $ARM rc=$rc ---" >>"$LOG"

ACT_AFTER="$(md5_of "$OBJ")"
dqok=0
[ -n "$ACT_AFTER" ] && [ "$ACT_BEFORE" = "$EXPECT_MD5" ] && [ "$ACT_AFTER" = "$EXPECT_MD5" ] && dqok=1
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
nsram=$(grep -ac '^\[PROF SRAM\] base=0x[1-9a-fA-F]' "$LOG" 2>/dev/null || true); nsram=${nsram:-0}
nverpass=$(grep -ac '^\[PROF VERIFY\].*result=PASS' "$LOG" 2>/dev/null || true); nverpass=${nverpass:-0}
nverfail=$(grep -ac '^\[PROF VERIFY\].*result=FAIL' "$LOG" 2>/dev/null || true); nverfail=${nverfail:-0}
nverall=$(grep -ac '^\[PROF VERIFY\]' "$LOG" 2>/dev/null || true); nverall=${nverall:-0}
kgrep=0; grep -aq "^kernel_dequant: ${KERNEL}$" "$LOG" && kgrep=1
reg_ok=0; grep -aqE "^\[PROF REGIME\].*kernel_dequant=${KERNEL}( |$)" "$LOG" && reg_ok=1
dqline_ok=0; grep -aqE "^\[PROF DQ\] kernel_dequant=${KERNEL} verify=${VEXP}( |$)" "$LOG" && dqline_ok=1

# dequant verify line (the one check=dequant line)
deq_line=$(grep -a '^\[PROF VERIFY\].*check=dequant ' "$LOG" 2>/dev/null | head -1 | tr -d '\r')
deq_result=""
deq_compared=""
deq_mismatches=""
if [ -n "$deq_line" ]; then
    deq_result=$(printf '%s\n' "$deq_line" | sed -n 's/.*result=\([A-Z]*\).*/\1/p')
    deq_compared=$(printf '%s\n' "$deq_line" | sed -n 's/.*compared=\([0-9]*\).*/\1/p')
    deq_mismatches=$(printf '%s\n' "$deq_line" | sed -n 's/.*mismatches=\([0-9]*\).*/\1/p')
fi
ndqline=0
if [ "$deq_result" = PASS ] && [ "$deq_mismatches" = 0 ]; then ndqline=1; fi
ndqfail=0
if [ "$deq_result" = FAIL ] && [ -n "$deq_mismatches" ] && [ "$deq_mismatches" != 0 ]; then ndqfail=1; fi

# SRAM verify line (check=dequant_sram; sram cells only)
dsram_line=$(grep -a '^\[PROF VERIFY\].*check=dequant_sram ' "$LOG" 2>/dev/null | head -1 | tr -d '\r')
ds_result=""
ds_compared=""
ds_mismatches=""
ds_hbm_mismatches=""
if [ -n "$dsram_line" ]; then
    ds_result=$(printf '%s\n' "$dsram_line" | sed -n 's/.*result=\([A-Z]*\).*/\1/p')
    ds_compared=$(printf '%s\n' "$dsram_line" | sed -n 's/.*compared=\([0-9]*\).*/\1/p')
    ds_mismatches=$(printf '%s\n' "$dsram_line" | sed -n 's/.*mismatches=\([0-9]*\).*/\1/p')
    ds_hbm_mismatches=$(printf '%s\n' "$dsram_line" | sed -n 's/.*hbm_mismatches=\([0-9]*\).*/\1/p')
fi
ndsline=0
if [ "$ds_result" = PASS ] && [ "$ds_mismatches" = 0 ] && [ "$ds_hbm_mismatches" = 0 ]; then ndsline=1; fi
verify_result="MISSING"
if [ "$VEXP" = skip ] && [ "$nverall" = 0 ]; then
    verify_result=skip
elif [ "$nverall" -gt 0 ]; then
    if [ "$nverfail" = 0 ] && [ "$nverpass" = "$nverall" ]; then verify_result=PASS; else verify_result=FAIL; fi
fi

emptyfail=0
[ "$ntime" -ne "$EXPECT_TIME" ] && emptyfail=1
[ "$nmme" -ne 0 ] && emptyfail=1
[ "$nsum" -ne 0 ] && emptyfail=1
[ "$nref" -ne 0 ] && emptyfail=1
[ "$nsram" -ne "$EXPECT_SRAM" ] && emptyfail=1
[ "$nverpass" -ne "$EXPECT_PASS" ] && emptyfail=1
[ "$nverfail" -ne "$EXPECT_FAIL" ] && emptyfail=1
[ "$nverall" -ne "$EXPECT_VERIFY" ] && emptyfail=1
[ "$kgrep" -ne 1 ] && emptyfail=1
[ "$reg_ok" -ne 1 ] && emptyfail=1
[ "$dqline_ok" -ne 1 ] && emptyfail=1
case "$MODE" in
    verify_hbm)
        [ "$ndqline" -ne 1 ] && emptyfail=1 ;;
    verify_sram)
        [ "$ndqline" -ne 1 ] && emptyfail=1
        [ "$ndsline" -ne 1 ] && emptyfail=1 ;;
    verify_r2v)
        [ "$ndqfail" -ne 1 ] && emptyfail=1 ;;
    timing_only) ;;
esac

# Mode-specific pass criteria.
mode_ok=0
case "$MODE" in
    verify_hbm)
        # rung completed, timings present, all 4 verify lines PASS, dequant 0.
        [ "$era" = 1 ] && [ "$passline" = 1 ] && [ "$fail" = 0 ] && [ "$ndqline" = 1 ] && mode_ok=1 ;;
    verify_sram)
        # rung completed, timings present, 7 verify PASS lines incl. the
        # SRAM bit-exact checks with mismatches=0 and hbm_mismatches=0.
        [ "$era" = 1 ] && [ "$passline" = 1 ] && [ "$fail" = 0 ] && [ "$ndqline" = 1 ] && [ "$ndsline" = 1 ] && mode_ok=1 ;;
    verify_r2v)
        # expected result: the rung's bit-exact dequant check FAILs with
        # mismatches > 0 (sign-of-zero) and aborts before timing. Require the
        # dequant FAIL line, the 3 earlier PASS lines, and the PROF FAIL reason.
        [ "$ndqfail" = 1 ] && [ "$fail" = 1 ] && [ "$ntime" = 0 ] && mode_ok=1
        if [ "$mode_ok" = 1 ]; then
            grep -aq '^\[PROF FAIL\].*verify dequant bit-exact mismatch' "$LOG" || mode_ok=0
        fi ;;
    timing_only)
        # timing companion: NOVERIFY, rung completed with PASS, timings present.
        [ "$era" = 1 ] && [ "$passline" = 1 ] && [ "$fail" = 0 ] && [ "$nverall" = 0 ] && mode_ok=1 ;;
esac

pass=0
if [ "$fault" = 0 ] && [ "$mock" = 0 ] && [ "$emptyfail" = 0 ] && [ "$dqok" = 1 ] && [ "$mode_ok" = 1 ]; then
    pass=1
fi

# effective bytes the body actually moves: read = q plane N*K + scales
# N*(K/32)*2 = N*K*17/16; write = f16 strip 2*N*K.
READ_Q=1; READ_D=1; WRITES=1

TMP="$(mktemp "${TMPDIR:-/tmp}/h1477mac.XXXXXX")" || exit 1
trap 'rm -f "$TMP"' EXIT
{
    echo "--- SUMMARY $ARM ---"
    echo "cell: body=$BODY target=$TGT N=$NN K=$KK n_tok=2 arm=$ARMS kernel=$KERNEL verify=$VEXP expect_verify_lines=$EXPECT_VERIFY expect_time_lines=$EXPECT_TIME"
    echo "sram: $(grep -a '^\[PROF SRAM\]' "$LOG" | head -1 | tr -d '\r')"
    echo "regime: $(grep -a '^\[PROF REGIME\]' "$LOG" | head -1 | tr -d '\r')"
    echo "dqline: $(grep -a '^\[PROF DQ\]' "$LOG" | head -1 | tr -d '\r')"
    echo "verify_result: $verify_result deq_result=${deq_result:-none} deq_compared=${deq_compared:-0} deq_mismatches=${deq_mismatches:-0}"
    echo "dequant_sram: result=${ds_result:-none} compared=${ds_compared:-0} mismatches=${ds_mismatches:-0} hbm_mismatches=${ds_hbm_mismatches:-0}"
    echo "run_rc: $rc end: ${endline:-'(none)'}"
    echo ""
    echo "timing table (us/run): body | shape | target | arm | median | min | max"
    awk -v body="$BODY" -v tgt="$TGT" '
        /^--- SUMMARY /{exit}
        /^\[PROF TIME\]/ {
            delete v
            for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
            printf "  %s | %s | %s | %s | %s | %s | %s\n", body, v["shape"], tgt, v["arm"], v["median"], v["min"], v["max"]
        }' "$LOG"
    echo ""
    echo "traffic table (bytes the body actually moves; read = N*K*17/16, write = 2*N*K; rates over median):"
    echo "  body | shape | target | arm | median_us | min_us | max_us | read_bytes | write_bytes | read_gbs | write_gbs | agg_gbs"
    awk -v rq="$READ_Q" -v rd="$READ_D" -v wrf="$WRITES" -v body="$BODY" -v tgt="$TGT" '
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
    echo "        verify_pass=$nverpass verify_fail=$nverfail verify_all=$nverall want_pass=$EXPECT_PASS want_fail=$EXPECT_FAIL"
    echo "        verify_result=$verify_result deq_result=${deq_result:-none} deq_mismatches=${deq_mismatches:-0}"
    echo "        dequant_sram_result=${ds_result:-none} dequant_sram_mismatches=${ds_mismatches:-0} dequant_sram_hbm_mismatches=${ds_hbm_mismatches:-0}"
    echo "        kernel_name_ok=$kgrep regime_ok=$reg_ok dqline_ok=$dqline_ok check_dequant_pass=$ndqline check_dequant_fail=$ndqfail check_dequant_sram_pass=$ndsline"
    echo "kernel_object_md5 before=$ACT_BEFORE after=$ACT_AFTER expect=$EXPECT_MD5 match=$dqok"
    echo "dequant_md5 actual=$ACT_AFTER expect=$EXPECT_MD5 match=$dqok kernel=$KERNEL object=$OBJ"
    if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
    [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
    [ "$fail" = 1 ] && echo "  !! [PROF FAIL] lines present"
    [ "$dqok" = 0 ] && echo "  !! KERNEL OBJECT MD5 MISMATCH -- actual=$ACT_AFTER expect=$EXPECT_MD5 kernel=$KERNEL"
    [ "$emptyfail" = 1 ] && echo "  !! EMPTY/INCOMPLETE/COUNT/NAME MISMATCH (want time=$EXPECT_TIME mme=0 sum=0 refuse=0 sram=$EXPECT_SRAM verify=$EXPECT_VERIFY pass=$EXPECT_PASS fail=$EXPECT_FAIL kernel=$KERNEL verify=$VEXP)"
    [ "$mode_ok" = 0 ] && echo "  !! MODE RESULT MISMATCH (body=$BODY target=$TGT mode=$MODE)"
    echo "  end: ${endline:-'(none)'}"
    echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
    echo "  log: $LOG"
} >"$TMP"
cat "$TMP" >>"$LOG"
cat "$TMP"
awk '/^--- SUMMARY /{exit} {print}' "$LOG" 2>/dev/null | \
    grep -aE '^\[PROF (REGIME|DQ|SRAM|TIME|VERIFY)\]' 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' || true
[ "$pass" = 1 ] || exit 1
