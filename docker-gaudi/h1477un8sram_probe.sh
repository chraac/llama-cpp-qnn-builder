#!/bin/bash
# h1477un8sram_probe.sh -- in-container probe for the Q8_0 dequant un8 probe
# body (dequant_q8_0_f16_un8, manual 8-window) and the r2 product control
# (dequant_q8_0_f16) into SRAM vs HBM, via gaudi-bringup q8_strip_profile.
#
# COMPOSITE BINARY TREE: tree build_gaudi_h1477_un8sram is NOT a git-rev
# build. Its gaudi-bringup (md5 833faebf01293547a953a7f895480656) and
# libggml-gaudi.so (md5 dc6e692cad14c486761f591f6fda6469) come from the
# b47226900b rung (build_gaudi_h1477_abl2); the two dequant kernel objects are
# dropped in from build_gaudi_h1477un (source worktree llama.cpp-h1477un @
# 677763801b):
#   control: kernels/dequant_q8_0_f16_gaudi2.o     md5 095440575458ea232ac6e99d281cc49c (r2)
#   un8:     kernels/dequant_q8_0_f16_un8_gaudi2.o md5 55ebe41742c5d32639c85b0b2c86064a
# The selected ELF is named by GAUDI_PROF_DQ_KERNEL, which the rung uses for
# BOTH the dequant arm (HBM) and the dequant_sram arm (SRAM) and for the
# check=dequant HBM refresh inside the dequant_sram verify block.
#
# One invocation = one fresh device process = one (body, shape, target, mode,
# tag) cell:
#   body   control | un8
#   shape  N x K (K = 5120, n_tok = 2)
#   target hbm  -> GAUDI_PROF_ARMS=dequant,      output to the HBM B slot
#          sram -> GAUDI_PROF_ARMS=dequant_sram, output to the reserved SRAM
#                  window (N*K*2 f16 `ab` strip at the SRAM aperture top)
#   mode   verify -> verification block ON (no GAUDI_PROF_NOVERIFY); sram runs
#                    7 [PROF VERIFY] PASS lines, hbm 4. The sram line
#                    `check=dequant_sram result=PASS ... mismatches=0
#                    hbm_mismatches=0` proves the SRAM output equals the HBM
#                    output bit-for-bit (same kernel, same inputs, HBM run
#                    refreshed in the same process); `mismatches=0` is the
#                    host-reference check under the r2 tolerance (only
#                    reference -0.0 -> +0.0 accepted, counted in
#                    negzero_to_poszero).
#          timed  -> GAUDI_PROF_NOVERIFY=1 (host-reference block skipped, 0
#                    [PROF VERIFY] lines); the timing loop is identical in
#                    both modes (the verify block runs BEFORE timing), timed
#                    cells exist so timing is clean and uniform.
#   tag    log/cell tag (v0 for verify, p1/p2 for timed passes)
#
# usage: h1477un8sram_probe.sh preflight
#        h1477un8sram_probe.sh <control|un8> <N> <K> <hbm|sram> <verify|timed> [runs] [warmup] [tag]
#
# Env: H1477UN8SRAM_TREE (default /mnt/build_gaudi), H1477UN8SRAM_EXPECT_MD5
# (required for an arm: md5 of the selected kernel object; must equal the
# pinned md5 for the body), H1477UN8SRAM_RUNS / H1477UN8SRAM_WARMUP
# (defaults 20 / 5), H1477UN8SRAM_OUT (default
# ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1477un8sram).
# Every inherited GGML_GAUDI_*/GAUDI_* knob is cleared before the base env is
# set (GGML_GAUDI_Q8_KXN included and left unset); the base sets
# GGML_GAUDI_BATCH=1 explicitly. The rung itself forces
# GGML_GAUDI_BATCH_WAIT=words and GAUDI_SUBMIT=legacy.
#
# Gate: rc 0, no [PROF FAIL], final [PROF PASS], no fault line, no MOCK
# launcher, [PROF REGIME] and [PROF DQ] name the selected kernel and the
# expected verify mode, exactly 1 [PROF TIME] line (the selected arm, n_tok=2),
# 0 MME / SUM / REFUSE lines, [PROF SRAM] present on sram cells only (1/0),
# the expected verify PASS count (sram 7 / hbm 4 when verify; 0 when timed)
# and 0 FAIL, check=dequant_sram PASS mismatches=0 hbm_mismatches=0 on sram
# verify cells and check=dequant PASS mismatches=0 on every verify cell, the
# selected kernel object md5 (header before, post-run after) equals the pinned
# body md5, and binary/luts md5s match the header.
set -u

md5_of() { md5sum "$1" 2>/dev/null | awk '{print $1}' | tr -d '\r\n'; }
MD5_FILES="gaudi-bringup libggml-gaudi.so libscal.so libhl_logger.so kernels/dequant_q8_0_f16_gaudi2.o kernels/cast_f32_to_f16_gaudi2.o kernels/cast_f16_to_f32_gaudi2.o kernels/dequant_q8_0_f16_un8_gaudi2.o"
PREFLIGHT_FILES="$MD5_FILES kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin"
PIN_PRODUCT_MD5="095440575458ea232ac6e99d281cc49c"
PIN_UN8_MD5="55ebe41742c5d32639c85b0b2c86064a"

# ---- preflight mode: verify the synced tree's runtime files and objects ----
if [ "${1:-}" = preflight ]; then
    TREE="${H1477UN8SRAM_TREE:-/mnt/build_gaudi}"
    cd "$TREE" || { echo "PREFLIGHT_FAIL tree $TREE"; exit 1; }
    for f in $PREFLIGHT_FILES; do
        [ -f "$f" ] || { echo "PREFLIGHT_FAIL missing $f"; exit 1; }
    done
    for f in $PREFLIGHT_FILES; do
        m="$(md5_of "$f")"
        [ -n "$m" ] || { echo "PREFLIGHT_FAIL md5 $f"; exit 1; }
        echo "PREFLIGHT_MD5 $f $m"
    done
    rv="$(head -n 1 h1477un8sram_rev.txt 2>/dev/null | tr -d '\r\n')"
    [ -n "$rv" ] || { echo "PREFLIGHT_FAIL h1477un8sram_rev.txt blank"; exit 1; }
    echo "PREFLIGHT_REV $rv"
    echo "PREFLIGHT_OK"
    exit 0
fi

BODY="${1:-}"
NN="${2:-}"
KK="${3:-}"
TGT="${4:-}"
MODE="${5:-}"
RUNS_ARG="${6:-}"
WARM_ARG="${7:-}"
TAG_ARG="${8:-}"
usage() {
    echo "usage: h1477un8sram_probe.sh preflight | <control|un8> <N> <K> <hbm|sram> <verify|timed> [runs] [warmup] [tag]" >&2
    exit 2
}
case "$BODY" in control|un8) ;; *) usage ;; esac
case "$NN" in ''|*[!0-9]*|0) echo "h1477un8sram: bad N '$NN'" >&2; exit 2 ;; esac
case "$KK" in ''|*[!0-9]*|0) echo "h1477un8sram: bad K '$KK'" >&2; exit 2 ;; esac
case "$TGT" in hbm|sram) ;; *) echo "h1477un8sram: bad target '$TGT'" >&2; exit 2 ;; esac
case "$MODE" in verify|timed) ;; *) echo "h1477un8sram: bad mode '$MODE'" >&2; exit 2 ;; esac
runs="${RUNS_ARG:-${H1477UN8SRAM_RUNS:-20}}"
warm="${WARM_ARG:-${H1477UN8SRAM_WARMUP:-5}}"
tag="${TAG_ARG:-${H1477UN8SRAM_TAG:-t0}}"
case "$runs" in ''|*[!0-9]*|0) echo "h1477un8sram: bad runs '$runs'" >&2; exit 2 ;; esac
case "$warm" in ''|*[!0-9]*) echo "h1477un8sram: bad warmup '$warm'" >&2; exit 2 ;; esac
case "$tag" in ''|*[!A-Za-z0-9._-]*) echo "h1477un8sram: bad tag '$tag'" >&2; exit 2 ;; esac

if [ "$BODY" = control ]; then
    KERNEL="dequant_q8_0_f16"
    PIN_MD5="$PIN_PRODUCT_MD5"
else
    KERNEL="dequant_q8_0_f16_un8"
    PIN_MD5="$PIN_UN8_MD5"
fi

TREE="${H1477UN8SRAM_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1477un8sram: build tree missing ($TREE)" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(head -n 1 h1477un8sram_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV="h1477un8sram_unknown"
REV="$(printf '%s' "$REV" | sed 's/[^A-Za-z0-9._-]/_/g')"
OUT="${H1477UN8SRAM_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1477un8sram}"
mkdir -p "$OUT" || exit 1
BIN=./gaudi-bringup
[ -x "$BIN" ] || { echo "h1477un8sram: gaudi-bringup not found in $TREE" >&2; exit 1; }

ARM="${BODY}_${NN}x${KK}_${TGT}_${MODE}_${tag}"
OBJ="kernels/${KERNEL}_gaudi2.o"
[ -f "$OBJ" ] || { echo "h1477un8sram: kernel object missing: $TREE/$OBJ" >&2; exit 1; }
EXPECT_MD5="${H1477UN8SRAM_EXPECT_MD5:-}"
case "$EXPECT_MD5" in
    *[!0-9a-f]*|'') echo "h1477un8sram: H1477UN8SRAM_EXPECT_MD5 missing/bad ('$EXPECT_MD5')" >&2; exit 2 ;;
esac
[ "${#EXPECT_MD5}" -eq 32 ] || { echo "h1477un8sram: H1477UN8SRAM_EXPECT_MD5 not 32 hex" >&2; exit 2; }
[ "$EXPECT_MD5" = "$PIN_MD5" ] || { echo "h1477un8sram: EXPECT_MD5 '$EXPECT_MD5' != pinned $BODY md5 '$PIN_MD5'" >&2; exit 2; }
ACT_BEFORE="$(md5_of "$OBJ")"
LOG="$OUT/${ARM}.${REV}.log"
FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|Going to reset|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed|DEVICE FAULT'

# Clear inherited gaudi knobs (GGML_GAUDI_Q8_KXN included, left unset) so the
# product defaults are what the rung reads.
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
if [ "$MODE" = verify ]; then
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
    echo "=== h1477un8sram $ARM body=$BODY target=$TGT mode=$MODE tag=$tag @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
    echo "arm: $ARM body=$BODY target=$TGT N=$NN K=$KK n_tok=2 mode=$MODE tag=$tag arms=$ARMS runs=$runs warmup=$warm"
    echo "kernel_dequant: $KERNEL"
    echo "kernel_object: $OBJ"
    echo "kernel_object_md5: $ACT_BEFORE"
    echo "expect_kernel_object_md5: $EXPECT_MD5"
    echo "pinned_kernel_object_md5: $PIN_MD5"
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
[ -n "$ACT_AFTER" ] && [ "$ACT_BEFORE" = "$PIN_MD5" ] && [ "$ACT_AFTER" = "$PIN_MD5" ] && dqok=1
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
ndq=0
nref_check=0
if [ "$MODE" = verify ]; then
    # host-reference dequant check with the r2 -0->+0 tolerance
    ndq=$(grep -ac '^\[PROF VERIFY\].*check=dequant result=PASS.*mismatches=0 ' "$LOG" 2>/dev/null || true); ndq=${ndq:-0}
    if [ "$TGT" = sram ]; then
        # bit-exact SRAM vs HBM, plus host reference under the r2 tolerance
        nref_check=$(grep -ac '^\[PROF VERIFY\].*check=dequant_sram result=PASS.*mismatches=0 hbm_mismatches=0' "$LOG" 2>/dev/null || true); nref_check=${nref_check:-0}
    else
        nref_check=1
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
if [ "$MODE" = verify ]; then
    [ "$ndq" -ne 1 ] && emptyfail=1
    [ "$nref_check" -ne 1 ] && emptyfail=1
fi
[ "$kgrep" -ne 1 ] && emptyfail=1
[ "$reg_ok" -ne 1 ] && emptyfail=1
[ "$dqline_ok" -ne 1 ] && emptyfail=1
pass=0
if [ "$rc" = 0 ] && [ "$era" = 1 ] && [ "$fault" = 0 ] && [ "$mock" = 0 ] && [ "$fail" = 0 ] \
   && [ "$passline" = 1 ] && [ "$emptyfail" = 0 ] && [ "$dqok" = 1 ]; then
    pass=1
fi

TMP="$(mktemp "${TMPDIR:-/tmp}/h1477un8sram.XXXXXX")" || exit 1
trap 'rm -f "$TMP"' EXIT
{
    echo "--- SUMMARY $ARM ---"
    echo "cell: body=$BODY target=$TGT N=$NN K=$KK n_tok=2 arm=$ARMS kernel=$KERNEL mode=$MODE tag=$tag verify=$VEXP expect_verify_lines=$EXPECT_VERIFY runs=$runs warmup=$warm"
    echo "sram: $(grep -a '^\[PROF SRAM\]' "$LOG" | head -1 | tr -d '\r')"
    echo "regime: $(grep -a '^\[PROF REGIME\]' "$LOG" | head -1 | tr -d '\r')"
    echo "dqline: $(grep -a '^\[PROF DQ\]' "$LOG" | head -1 | tr -d '\r')"
    echo ""
    echo "timing table (us/run): body | shape | target | mode | tag | arm | median | min | max | runs | warmup"
    awk -v body="$BODY" -v tgt="$TGT" -v mode="$MODE" -v tag="$tag" '
        /^--- SUMMARY /{exit}
        /^\[PROF TIME\]/ {
            delete v
            for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
            printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s\n", body, v["shape"], tgt, mode, tag, v["arm"], v["median"], v["min"], v["max"], v["runs"], v["warmup"]
        }' "$LOG"
    echo ""
    echo "traffic table (bytes: read = q+d = N*K*17/16, write = 2*N*K; rates over median):"
    echo "  body | shape | target | mode | tag | arm | median_us | min_us | max_us | read_bytes | write_bytes | read_gbs | write_gbs | agg_gbs"
    awk -v body="$BODY" -v tgt="$TGT" -v mode="$MODE" -v tag="$tag" '
        /^--- SUMMARY /{exit}
        /^\[PROF TIME\]/ {
            delete v
            for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
            N = v["N"] + 0; K = v["K"] + 0; med = v["median"] + 0
            rdb = N * K * 17.0 / 16.0; wrb = 2.0 * N * K
            rg = med > 0 ? rdb / med / 1000.0 : 0
            wg = med > 0 ? wrb / med / 1000.0 : 0
            ag = med > 0 ? (rdb + wrb) / med / 1000.0 : 0
            printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s | %.0f | %.0f | %.2f | %.2f | %.2f\n",
                body, v["shape"], tgt, mode, tag, v["arm"], v["median"], v["min"], v["max"], rdb, wrb, rg, wg, ag
        }' "$LOG"
    echo ""
    echo "verify lines:"
    grep -a '^\[PROF VERIFY\]' "$LOG" | tr -d '\r' | sed 's/^/  /'
    echo "counts: time=$ntime mme=$nmme sum=$nsum refuse=$nref sram_lines=$nsram"
    echo "        verify_pass=$nverpass verify_fail=$nverfail verify_all=$nverall want_pass=$EXPECT_VERIFY"
    echo "        kernel_name_ok=$kgrep regime_ok=$reg_ok dqline_ok=$dqline_ok check_dequant_ok=$ndq check_dequant_sram_ok=$nref_check"
    echo "kernel_object_md5 before=$ACT_BEFORE after=$ACT_AFTER expect=$EXPECT_MD5 pinned=$PIN_MD5 match=$dqok"
    echo "dequant_md5 actual=$ACT_AFTER expect=$EXPECT_MD5 match=$dqok kernel=$KERNEL object=$OBJ"
    if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
    [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
    [ "$fail" = 1 ] && echo "  !! [PROF FAIL] lines present"
    [ "$dqok" = 0 ] && echo "  !! KERNEL OBJECT MD5 MISMATCH -- actual=$ACT_AFTER expect=$EXPECT_MD5 pinned=$PIN_MD5 kernel=$KERNEL"
    [ "$emptyfail" = 1 ] && echo "  !! EMPTY/INCOMPLETE/COUNT/NAME MISMATCH (want time=1 mme=0 sum=0 refuse=0 sram=$EXPECT_SRAM verify=$EXPECT_VERIFY kernel=$KERNEL verify=$VEXP check_dequant=1 check_dequant_sram=$([ "$MODE" = verify ] && { [ "$TGT" = sram ] && echo 1 || echo n/a; } || echo n/a))"
    echo "  end: ${endline:-'(none)'}"
    echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
    echo "  log: $LOG"
} >"$TMP"
cat "$TMP" >>"$LOG"
cat "$TMP"
awk '/^--- SUMMARY /{exit} {print}' "$LOG" 2>/dev/null | \
    grep -aE '^\[PROF (SRAM|REGIME|DQ|TIME|VERIFY)\]' 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' || true
[ "$pass" = 1 ] || exit 1
