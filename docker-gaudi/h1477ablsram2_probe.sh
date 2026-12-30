#!/bin/bash
# h1477ablsram2_probe.sh -- in-container probe for the h1477 additive ladder of
# the macperm r2 Q8_0 dequant body into SRAM (gaudi-bringup q8_strip_profile;
# tree build_gaudi_h1477_abl2). Copy of h1477abl2_probe.sh with the SRAM
# target (GAUDI_PROF_ARMS=dequant_sram) and run_logs/gaudi/device/h1477ablsram2.
#
# One invocation = one fresh device process = one (body, shape) cell:
#   body   add_load add_mac add_conv add_mul add_narrow add_full
#          rem_nozero rem_nomul
#   shape  N x K (K = 5120, n_tok = 2)
#   target hbm  -> GAUDI_PROF_ARMS=dequant,      output to the HBM B slot
#          sram -> GAUDI_PROF_ARMS=dequant_sram, output to the reserved SRAM
#                  window (N*K*2 f16 `ab` strip at the SRAM aperture top)
# The selected ELF is dequant_q8_0_f16_abl_<body> via GAUDI_PROF_DQ_KERNEL.
# Only body=add_full (the verbatim product r2 control) runs the host-reference
# verification block (4 PASS lines on hbm, 7 on sram, r2 -0->+0 rule); every
# other body runs
# with GAUDI_PROF_NOVERIFY=1 (0 verify lines).
#
# usage: h1477abl2_probe.sh preflight
#        h1477ablsram2_probe.sh <body> <N> <K> <hbm|sram> [runs] [warmup]
#
# Env: H1477ABL2_TREE (default /mnt/build_gaudi), H1477ABL2_EXPECT_MD5
# (required for an arm: md5 of kernels/dequant_q8_0_f16_abl_<body>_gaudi2.o),
# H1477ABL2_RUNS / H1477ABL2_WARMUP (defaults 20 / 5),
# H1477ABL2_OUT (default ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1477abl2).
# Every inherited GGML_GAUDI_*/GAUDI_* knob is cleared before the base env is
# set; the rung itself forces GGML_GAUDI_BATCH=1, GGML_GAUDI_BATCH_WAIT=words
# and GAUDI_SUBMIT=legacy.
#
# Gate: rc 0, no [PROF FAIL], final [PROF PASS], no fault line, no MOCK
# launcher, [PROF REGIME] and [PROF DQ] name the selected kernel and the
# expected verify mode, exactly 1 [PROF TIME] line, 0 MME / SUM / REFUSE
# lines, [PROF SRAM] present on sram cells only (1/0), the expected verify
# PASS count (add_full: 7 sram / 4 hbm, 0 otherwise)
# and 0 FAIL, check=dequant PASS mismatches=0 for add_full, the selected
# kernel object md5 (header before, post-run after) equals
# H1477ABL2_EXPECT_MD5, and binary/luts md5s match the header.
set -u

md5_of() { md5sum "$1" 2>/dev/null | awk '{print $1}' | tr -d '\r\n'; }
MD5_FILES="gaudi-bringup libggml-gaudi.so libscal.so libhl_logger.so kernels/dequant_q8_0_f16_gaudi2.o kernels/cast_f32_to_f16_gaudi2.o kernels/cast_f16_to_f32_gaudi2.o kernels/dequant_q8_0_f16_abl_add_load_gaudi2.o kernels/dequant_q8_0_f16_abl_add_mac_gaudi2.o kernels/dequant_q8_0_f16_abl_add_conv_gaudi2.o kernels/dequant_q8_0_f16_abl_add_mul_gaudi2.o kernels/dequant_q8_0_f16_abl_add_narrow_gaudi2.o kernels/dequant_q8_0_f16_abl_add_full_gaudi2.o kernels/dequant_q8_0_f16_abl_rem_nozero_gaudi2.o kernels/dequant_q8_0_f16_abl_rem_nomul_gaudi2.o"
PREFLIGHT_FILES="$MD5_FILES kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin"

# ---- preflight mode: verify the synced tree's runtime files and objects ----
if [ "${1:-}" = preflight ]; then
    TREE="${H1477ABL2_TREE:-/mnt/build_gaudi}"
    cd "$TREE" || { echo "PREFLIGHT_FAIL tree $TREE"; exit 1; }
    for f in $PREFLIGHT_FILES; do
        [ -f "$f" ] || { echo "PREFLIGHT_FAIL missing $f"; exit 1; }
    done
    for f in $PREFLIGHT_FILES; do
        m="$(md5_of "$f")"
        [ -n "$m" ] || { echo "PREFLIGHT_FAIL md5 $f"; exit 1; }
        echo "PREFLIGHT_MD5 $f $m"
    done
    rv="$(head -n 1 h1477abl2_rev.txt 2>/dev/null | tr -d '\r\n')"
    [ -n "$rv" ] || { echo "PREFLIGHT_FAIL h1477abl2_rev.txt blank"; exit 1; }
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
    echo "usage: h1477ablsram2_probe.sh preflight | <add_load|add_mac|add_conv|add_mul|add_narrow|add_full|rem_nozero|rem_nomul> <N> <K> <hbm|sram> [runs] [warmup]" >&2
    exit 2
}
case "$BODY" in
    add_load|add_mac|add_conv|add_mul|add_narrow|add_full|rem_nozero|rem_nomul) ;;
    *) usage ;;
esac
case "$NN" in ''|*[!0-9]*|0) echo "h1477abl2: bad N '$NN'" >&2; exit 2 ;; esac
case "$KK" in ''|*[!0-9]*|0) echo "h1477abl2: bad K '$KK'" >&2; exit 2 ;; esac
case "$TGT" in hbm|sram) ;; *) echo "h1477abl2: bad target '$TGT'" >&2; exit 2 ;; esac
runs="${RUNS_ARG:-${H1477ABL2_RUNS:-20}}"
warm="${WARM_ARG:-${H1477ABL2_WARMUP:-5}}"
case "$runs" in ''|*[!0-9]*|0) echo "h1477abl2: bad runs '$runs'" >&2; exit 2 ;; esac
case "$warm" in ''|*[!0-9]*) echo "h1477abl2: bad warmup '$warm'" >&2; exit 2 ;; esac

TREE="${H1477ABL2_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1477abl2: build tree missing ($TREE)" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(head -n 1 h1477abl2_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV="h1477abl2_unknown"
REV="$(printf '%s' "$REV" | sed 's/[^A-Za-z0-9._-]/_/g')"
OUT="${H1477ABL2_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1477ablsram2}"
mkdir -p "$OUT" || exit 1
BIN=./gaudi-bringup
[ -x "$BIN" ] || { echo "h1477abl2: gaudi-bringup not found in $TREE" >&2; exit 1; }

ARM="${BODY}_${NN}x${KK}_${TGT}"
KERNEL="dequant_q8_0_f16_abl_${BODY}"
OBJ="kernels/${KERNEL}_gaudi2.o"
[ -f "$OBJ" ] || { echo "h1477abl2: kernel object missing: $TREE/$OBJ" >&2; exit 1; }
EXPECT_MD5="${H1477ABL2_EXPECT_MD5:-}"
case "$EXPECT_MD5" in
    *[!0-9a-f]*|'') echo "h1477abl2: H1477ABL2_EXPECT_MD5 missing/bad ('$EXPECT_MD5')" >&2; exit 2 ;;
esac
[ "${#EXPECT_MD5}" -eq 32 ] || { echo "h1477abl2: H1477ABL2_EXPECT_MD5 not 32 hex" >&2; exit 2; }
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
if [ "$TGT" = sram ]; then ARMS=dequant_sram; EXPECT_SRAM=1; else ARMS=dequant; EXPECT_SRAM=0; fi
if [ "$BODY" = add_full ]; then
    VEXP=run
    if [ "$TGT" = sram ]; then EXPECT_VERIFY=7; else EXPECT_VERIFY=4; fi
else
    VEXP=skip
    EXPECT_VERIFY=0
    ENV+=("GAUDI_PROF_NOVERIFY=1")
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
    echo "=== h1477ablsram2 $ARM body=$BODY target=$TGT @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
    echo "arm: $ARM body=$BODY target=$TGT N=$NN K=$KK n_tok=2 arms=$ARMS runs=$runs warmup=$warm"
    echo "kernel_dequant: $KERNEL"
    echo "kernel_object: $OBJ"
    echo "kernel_object_md5: $ACT_BEFORE"
    echo "expect_kernel_object_md5: $EXPECT_MD5"
    echo "expect_verify: $VEXP lines=$EXPECT_VERIFY"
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
ndqline=0
if [ "$BODY" = add_full ]; then
    if [ "$TGT" = sram ]; then
        ndqline=$(grep -ac '^\[PROF VERIFY\].*check=dequant_sram result=PASS.*hbm_mismatches=0' "$LOG" 2>/dev/null || true); ndqline=${ndqline:-0}
    else
        ndqline=$(grep -ac '^\[PROF VERIFY\].*check=dequant result=PASS.*mismatches=0 ' "$LOG" 2>/dev/null || true); ndqline=${ndqline:-0}
    fi
fi
emptyfail=0
[ "$ntime" -ne 1 ] && emptyfail=1
[ "$nmme" -ne 0 ] && emptyfail=1
[ "$nsum" -ne 0 ] && emptyfail=1
[ "$nref" -ne 0 ] && emptyfail=1
[ "$nsram" -ne "$EXPECT_SRAM" ] && emptyfail=1
[ "$nverpass" -ne "$EXPECT_VERIFY" ] && emptyfail=1
[ "$nverfail" -ne 0 ] && emptyfail=1
[ "$nverall" -ne "$EXPECT_VERIFY" ] && emptyfail=1
if [ "$BODY" = add_full ]; then
    [ "$ndqline" -ne 1 ] && emptyfail=1
fi
[ "$kgrep" -ne 1 ] && emptyfail=1
[ "$reg_ok" -ne 1 ] && emptyfail=1
[ "$dqline_ok" -ne 1 ] && emptyfail=1
pass=0
if [ "$rc" = 0 ] && [ "$era" = 1 ] && [ "$fault" = 0 ] && [ "$mock" = 0 ] && [ "$fail" = 0 ] \
   && [ "$passline" = 1 ] && [ "$emptyfail" = 0 ] && [ "$dqok" = 1 ]; then
    pass=1
fi

# effective bytes the body actually moves:
#   add_load..add_narrow: read q+d (N*K*17/16), write 0 (sink store unreachable)
#   add_full, rem_nozero: read q+d, write 2*N*K
#   rem_nomul: read q only (scale loads DCE'd with the mul), write 2*N*K
case "$BODY" in
    add_load|add_mac|add_conv|add_mul|add_narrow) READ_Q=1; READ_D=1; WRITES=0 ;;
    add_full|rem_nozero)                          READ_Q=1; READ_D=1; WRITES=1 ;;
    rem_nomul)                                    READ_Q=1; READ_D=0; WRITES=1 ;;
esac

TMP="$(mktemp "${TMPDIR:-/tmp}/h1477abl2.XXXXXX")" || exit 1
trap 'rm -f "$TMP"' EXIT
{
    echo "--- SUMMARY $ARM ---"
    echo "cell: body=$BODY target=$TGT N=$NN K=$KK n_tok=2 arm=$ARMS kernel=$KERNEL verify=$VEXP expect_verify_lines=$EXPECT_VERIFY"
    echo "sram: $(grep -a '^\[PROF SRAM\]' "$LOG" | head -1 | tr -d '\r')"
    echo "regime: $(grep -a '^\[PROF REGIME\]' "$LOG" | head -1 | tr -d '\r')"
    echo "dqline: $(grep -a '^\[PROF DQ\]' "$LOG" | head -1 | tr -d '\r')"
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
    echo "traffic table (bytes the body actually moves; read = N*K*(16+has_d)/16 when it reads, write = 2*N*K if it stores; rates over median):"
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
    echo "        verify_pass=$nverpass verify_fail=$nverfail verify_all=$nverall want_pass=$EXPECT_VERIFY"
    echo "        kernel_name_ok=$kgrep regime_ok=$reg_ok dqline_ok=$dqline_ok check_dequant_ok=$ndqline"
    echo "kernel_object_md5 before=$ACT_BEFORE after=$ACT_AFTER expect=$EXPECT_MD5 match=$dqok"
    echo "dequant_md5 actual=$ACT_AFTER expect=$EXPECT_MD5 match=$dqok kernel=$KERNEL object=$OBJ"
    if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
    [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
    [ "$fail" = 1 ] && echo "  !! [PROF FAIL] lines present"
    [ "$dqok" = 0 ] && echo "  !! KERNEL OBJECT MD5 MISMATCH -- actual=$ACT_AFTER expect=$EXPECT_MD5 kernel=$KERNEL"
    [ "$emptyfail" = 1 ] && echo "  !! EMPTY/INCOMPLETE/COUNT/NAME MISMATCH (want time=1 mme=0 sum=0 refuse=0 sram=$EXPECT_SRAM verify=$EXPECT_VERIFY kernel=$KERNEL verify=$VEXP)"
    echo "  end: ${endline:-'(none)'}"
    echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
    echo "  log: $LOG"
} >"$TMP"
cat "$TMP" >>"$LOG"
cat "$TMP"
awk '/^--- SUMMARY /{exit} {print}' "$LOG" 2>/dev/null | \
    grep -aE '^\[PROF (SRAM|REGIME|DQ|TIME|VERIFY)\]' 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' || true
[ "$pass" = 1 ] || exit 1
