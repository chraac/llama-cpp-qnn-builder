#!/bin/bash
# h1477sram_probe.sh -- in-container probe for the h1477 Q8_0 strip SRAM
# experiment (gaudi-bringup q8_strip_profile; tree build_gaudi_h1477_sram).
#
# ARMS (one arm = one gaudi-bringup process; inside the device container from
# /mnt/build_gaudi). Stage 1 is the minimal isolating comparison (same MUL_MAT
# twice: B in HBM vs identical B in SRAM, same f16 A in HBM, same fp16 C slot
# in HBM), stage 2 the full flow (dequant into SRAM, MME from SRAM, result to
# HBM) beside the HBM controls:
#   mme_512x1024     N=512  K=1024 n_tok=2,512 ARMS=mme,mme_sram   (setup floor)
#   mme_1024x5120    N=1024 K=5120 n_tok=2,512 ARMS=mme,mme_sram   (10.5 MB B)
#   mme_2048x5120    N=2048 K=5120 n_tok=2,512 ARMS=mme,mme_sram   (21 MB B)
#   flow_1024x5120   N=1024 K=5120 n_tok=2,512
#                    ARMS=all,dequant_sram,mme_sram,chain_sram
#   flow_2048x5120   N=2048 K=5120 n_tok=2,512
#                    ARMS=all,dequant_sram,mme_sram,chain_sram
#   flow_512x1024    N=512  K=1024 n_tok=2,512
#                    ARMS=all,dequant_sram,mme_sram,chain_sram
# Placement (all arms): only B moves to SRAM. The Q8 q/d planes stay in HBM;
# A (a16_va) and C (c_va) and dst stay in HBM. mme_sram fills B in SRAM by a
# host staging upload (scal PDMA h2d); dequant_sram/chain_sram use the TPC
# dequant kernel writing into SRAM.
#
# Every arm sets GAUDI_PROF_VERIFY_N/K to its own shape and
# GAUDI_PROF_VERIFY_NTOK=2,512, so both cells are verify cells: the existing
# cast/dequant/mme/chain host-reference checks PLUS the SRAM checks
# check=dequant_sram (bit-exact vs host and vs HBM dequant),
# check=mme_sram (host reference + hbm_bitdiff=0) and check=chain_sram
# (host reference + hbm_bitdiff=0) -> 7 verify PASS lines per cell, 14 per arm.
#
# Env (defaults): H1477S_RUNS=20 H1477S_WARMUP=5
#   optional overrides: H1477SRAM_RUNS / H1477SRAM_WARMUP / H1477SRAM_TREE /
#   H1477SRAM_OUT.
# Every inherited GGML_GAUDI_*/GAUDI_* knob is cleared before the base env is
# set (so product defaults apply). The rung itself forces GGML_GAUDI_BATCH=1,
# GGML_GAUDI_BATCH_WAIT=words and GAUDI_SUBMIT=legacy.
#
# Per-arm canonical log (fetched by run_device.sh to
# run_logs/gaudi/device/h1477sram/):
#   ${H1477SRAM_OUT:-/mnt/run_logs}/gaudi/h1477sram/<arm>.<rev>.log
# Contains the header, verbatim gaudi-bringup output, END line, and the
# [PROF ...] summary tables including [PROF SRAM]. Every timing line is echoed
# to stdout.
#
# Gate: rc 0, no [PROF FAIL], final [PROF PASS], no fault line, no MOCK
# launcher, [PROF SRAM] present with a non-zero base, exact [PROF TIME] /
# [PROF MME] / [PROF SUM] counts, 14 verify PASS lines (0 FAIL), the three
# SRAM bit-exact fields (hbm_mismatches=0 / hbm_bitdiff=0) present twice each,
# and binary md5s == local.
#
# usage: h1477sram_probe.sh <arm> [runs] [warmup]
set -u
ARM="${1:-}"
RUNS_ARG="${2:-}"
WARM_ARG="${3:-}"
case "$ARM" in
    mme_512x1024|mme_1024x5120|mme_2048x5120|\
    flow_512x1024|flow_1024x5120|flow_2048x5120|\
    dq_512x1024|dq_1024x5120|dq_2048x5120|dq_4096x5120) ;;
    *)
        echo "usage: h1477sram_probe.sh <mme_512x1024|mme_1024x5120|mme_2048x5120|flow_512x1024|flow_1024x5120|flow_2048x5120|dq_512x1024|dq_1024x5120|dq_2048x5120|dq_4096x5120> [runs] [warmup]" >&2
        exit 2
        ;;
esac
# h1477sram phase 3: stage shipped|r4 selects the dequant object the tree must
# carry; DQ_EXPECT is the md5 the probe proves ran (header + post-run check).
STAGE="${H1477SRAM_STAGE:-shipped}"
case "$STAGE" in shipped|r0|r1|r2|r3|r4|r4lane|r4prod) ;; *) echo "h1477sram: bad stage '$STAGE'" >&2; exit 2 ;; esac
DQ_EXPECT="${H1477SRAM_EXPECT_DQ_MD5:-}"
if [ -z "$DQ_EXPECT" ]; then
    case "$STAGE" in
        shipped|r0) DQ_EXPECT=17825cf425bc909a1a1e6ba6a6e7a847 ;;
        r1)         DQ_EXPECT=8361b4785d7779ec9cdee5f213b45556 ;;
        r2)         DQ_EXPECT=31ebf9bd4bb659886baa6969c1ca6411 ;;
        r3)         DQ_EXPECT=1e7c923241c9008d6be4fc8581cce7de ;;
        r4lane)     DQ_EXPECT=e9e2b4090e6d167fae8a2c8d79ec2e57 ;;
        r4|r4prod)  DQ_EXPECT=1f629733e1fe41593e15009275700d77 ;;
    esac
fi
runs="${RUNS_ARG:-${H1477SRAM_RUNS:-${H1477S_RUNS:-20}}}"
warm="${WARM_ARG:-${H1477SRAM_WARMUP:-${H1477S_WARMUP:-5}}}"
case "$runs" in ''|*[!0-9]*|0) echo "h1477sram: bad runs '$runs'" >&2; exit 2 ;; esac
case "$warm" in ''|*[!0-9]*) echo "h1477sram: bad warmup '$warm'" >&2; exit 2 ;; esac

TREE="${H1477SRAM_TREE:-${H1477S_TREE:-/mnt/build_gaudi}}"
[ -d "$TREE" ] || { echo "h1477sram: build tree missing ($TREE)" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(head -n 1 h1477sram_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV="h1477_unknown"
REV="$(printf '%s' "$REV" | sed 's/[^A-Za-z0-9._-]/_/g')"
OUT="${H1477SRAM_OUT:-${H1477S_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1477sram}}"
mkdir -p "$OUT" || exit 1
BIN=./gaudi-bringup
[ -x "$BIN" ] || { echo "h1477sram: gaudi-bringup not found in $TREE" >&2; exit 1; }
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
NN="" KK="" NTOK="" ARMS="" KIND=""
EXPECT_TIME=0 EXPECT_MME=0 EXPECT_MME_SRAM=0 EXPECT_SUM=0 EXPECT_VERIFY=14
case "$ARM" in
    mme_512x1024)
        KK=1024; NN=512; NTOK="2,512"; ARMS="mme,mme_sram"; KIND=mme
        EXPECT_TIME=4 EXPECT_MME=4 EXPECT_MME_SRAM=2 EXPECT_SUM=0 ;;
    mme_1024x5120)
        KK=5120; NN=1024; NTOK="2,512"; ARMS="mme,mme_sram"; KIND=mme
        EXPECT_TIME=4 EXPECT_MME=4 EXPECT_MME_SRAM=2 EXPECT_SUM=0 ;;
    mme_2048x5120)
        KK=5120; NN=2048; NTOK="2,512"; ARMS="mme,mme_sram"; KIND=mme
        EXPECT_TIME=4 EXPECT_MME=4 EXPECT_MME_SRAM=2 EXPECT_SUM=0 ;;
    flow_512x1024)
        KK=1024; NN=512; NTOK="2,512"; ARMS="all,dequant_sram,mme_sram,chain_sram"; KIND=flow
        EXPECT_TIME=18 EXPECT_MME=4 EXPECT_MME_SRAM=2 EXPECT_SUM=2 ;;
    flow_1024x5120)
        KK=5120; NN=1024; NTOK="2,512"; ARMS="all,dequant_sram,mme_sram,chain_sram"; KIND=flow
        EXPECT_TIME=18 EXPECT_MME=4 EXPECT_MME_SRAM=2 EXPECT_SUM=2 ;;
    flow_2048x5120)
        KK=5120; NN=2048; NTOK="2,512"; ARMS="all,dequant_sram,mme_sram,chain_sram"; KIND=flow
        EXPECT_TIME=18 EXPECT_MME=4 EXPECT_MME_SRAM=2 EXPECT_SUM=2 ;;
    dq_512x1024)
        KK=1024; NN=512; NTOK="2,512"; ARMS="dequant,dequant_sram"; KIND=dq
        EXPECT_TIME=4 EXPECT_MME=0 EXPECT_MME_SRAM=0 EXPECT_SUM=0 ;;
    dq_1024x5120)
        KK=5120; NN=1024; NTOK="2,512"; ARMS="dequant,dequant_sram"; KIND=dq
        EXPECT_TIME=4 EXPECT_MME=0 EXPECT_MME_SRAM=0 EXPECT_SUM=0 ;;
    dq_2048x5120)
        KK=5120; NN=2048; NTOK="2,512"; ARMS="dequant,dequant_sram"; KIND=dq
        EXPECT_TIME=4 EXPECT_MME=0 EXPECT_MME_SRAM=0 EXPECT_SUM=0 ;;
    dq_4096x5120)
        KK=5120; NN=4096; NTOK="2,512"; ARMS="dequant,dequant_sram"; KIND=dq
        EXPECT_TIME=4 EXPECT_MME=0 EXPECT_MME_SRAM=0 EXPECT_SUM=0 ;;
esac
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
    "GAUDI_PROF_VERIFY_NTOK=2,512"
)

LOG="$OUT/${ARM}.${REV}.log"
[ "$STAGE" = shipped ] || LOG="$OUT/${ARM}.${STAGE}.${REV}.log"
MD5_FILES="./gaudi-bringup ./libggml-gaudi.so ./kernels/dequant_q8_0_f16_gaudi2.o ./kernels/cast_f32_to_f16_gaudi2.o ./kernels/cast_f16_to_f32_gaudi2.o ./libscal.so ./libhl_logger.so"
{
    echo "=== h1477sram $ARM stage=$STAGE @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
    echo "arm: $ARM kind=$KIND stage=$STAGE N=$NN K=$KK n_tok=$NTOK arms=$ARMS runs=$runs warmup=$warm"
    echo "binary_md5: $(md5sum $MD5_FILES 2>/dev/null | tr '\r\n' '  ')"
    echo "luts_md5: $(md5sum kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin 2>/dev/null | tr '\r\n' '  ')"
    echo "kernel_dequant_md5: $(md5sum kernels/dequant_q8_0_f16_gaudi2.o 2>/dev/null | tr '\r\n' '  ')"
    echo "expect_dequant_md5: $DQ_EXPECT stage=$STAGE"
    for _e in "${ENV[@]}"; do echo "  env $_e"; done
    echo "--- BEGIN $ARM ---"
} >"$LOG" 2>&1

timeout 1800 env "${ENV[@]}" "$BIN" q8_strip_profile </dev/null >>"$LOG" 2>&1
rc=$?
echo "--- END $ARM rc=$rc ---" >>"$LOG"

DQ_ACT="$(md5sum kernels/dequant_q8_0_f16_gaudi2.o 2>/dev/null | awk '{print $1}' | tr -d '\r\n')"
dqok=0
[ -n "$DQ_ACT" ] && [ "$DQ_ACT" = "$DQ_EXPECT" ] && dqok=1
fault=0; grep -aqE "$FAULT_RE" "$LOG" && fault=1
mock=0; grep -aq 'MOCK launcher' "$LOG" && mock=1
fail=0; grep -aq '^\[PROF FAIL\]' "$LOG" && fail=1
passline=0; grep -aq '^\[PROF PASS\]' "$LOG" && passline=1
endline=$(grep -a "^--- END $ARM rc=" "$LOG" 2>/dev/null | tail -1 | tr -d '\r')
era=0
case "$endline" in *rc=0*) era=1 ;; esac
ntime=$(grep -ac '^\[PROF TIME\]' "$LOG" 2>/dev/null || true); ntime=${ntime:-0}
nmme=$(grep -ac '^\[PROF MME\]' "$LOG" 2>/dev/null || true); nmme=${nmme:-0}
nmme_sram=$(grep -ac '^\[PROF MME\].*arm=mme_sram' "$LOG" 2>/dev/null || true); nmme_sram=${nmme_sram:-0}
nsum=$(grep -ac '^\[PROF SUM\]' "$LOG" 2>/dev/null || true); nsum=${nsum:-0}
nref=$(grep -ac '^\[PROF REFUSE\]' "$LOG" 2>/dev/null || true); nref=${nref:-0}
nsram=$(grep -ac '^\[PROF SRAM\] base=0x[1-9a-fA-F]' "$LOG" 2>/dev/null || true); nsram=${nsram:-0}
nverpass=$(grep -ac '^\[PROF VERIFY\].*result=PASS' "$LOG" 2>/dev/null || true); nverpass=${nverpass:-0}
nverfail=$(grep -ac '^\[PROF VERIFY\].*result=FAIL' "$LOG" 2>/dev/null || true); nverfail=${nverfail:-0}
ndq_ok=$(grep -ac '^\[PROF VERIFY\].*check=dequant_sram result=PASS.*hbm_mismatches=0' "$LOG" 2>/dev/null || true); ndq_ok=${ndq_ok:-0}
nmme_ok=$(grep -ac '^\[PROF VERIFY\].*check=mme_sram result=PASS.*hbm_bitdiff=0' "$LOG" 2>/dev/null || true); nmme_ok=${nmme_ok:-0}
nch_ok=$(grep -ac '^\[PROF VERIFY\].*check=chain_sram result=PASS.*hbm_bitdiff=0' "$LOG" 2>/dev/null || true); nch_ok=${nch_ok:-0}
emptyfail=0
[ "$ntime" -ne "$EXPECT_TIME" ] && emptyfail=1
[ "$nmme" -ne "$EXPECT_MME" ] && emptyfail=1
[ "$nmme_sram" -ne "$EXPECT_MME_SRAM" ] && emptyfail=1
[ "$nsum" -ne "$EXPECT_SUM" ] && emptyfail=1
[ "$nref" -ne 0 ] && emptyfail=1
[ "$nsram" -ne 1 ] && emptyfail=1
[ "$nverpass" -ne "$EXPECT_VERIFY" ] && emptyfail=1
[ "$nverfail" -ne 0 ] && emptyfail=1
[ "$ndq_ok" -ne 2 ] && emptyfail=1
[ "$nmme_ok" -ne 2 ] && emptyfail=1
[ "$nch_ok" -ne 2 ] && emptyfail=1
pass=0
if [ "$rc" = 0 ] && [ "$era" = 1 ] && [ "$fault" = 0 ] && [ "$mock" = 0 ] && [ "$fail" = 0 ] \
   && [ "$passline" = 1 ] && [ "$emptyfail" = 0 ] && [ "$dqok" = 1 ]; then
    pass=1
fi

TMP="$(mktemp "${TMPDIR:-/tmp}/h1477sram.XXXXXX")" || exit 1
trap 'rm -f "$TMP"' EXIT
{
    echo "--- SUMMARY $ARM ---"
    echo "sram: $(grep -a '^\[PROF SRAM\]' "$LOG" | head -1 | tr -d '\r')"
    echo ""
    echo "timing table (us/run): n_tok | arm | median | min | max"
    awk '
        /^\[PROF TIME\]/ {
            delete v
            for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
            printf "  %s | %s | %s | %s | %s\n", v["n_tok"], v["arm"], v["median"], v["min"], v["max"]
        }' "$LOG"
    echo ""
    echo "dequant traffic table (read = Q8 q+d planes = N*K*17/16; write = f16 = 2*N*K; rates over median):"
    echo "  shape | n_tok | arm | median_us | min_us | max_us | read_bytes | write_bytes | write_gbs | agg_gbs"
    awk '
        /^\[PROF TIME\]/ {
            delete v
            for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
            if (v["arm"] == "dequant" || v["arm"] == "dequant_sram") {
                N = v["N"] + 0; K = v["K"] + 0; med = v["median"] + 0
                rd = N * K * 17.0 / 16.0; wr = 2.0 * N * K
                wg = med > 0 ? wr / med / 1000.0 : 0
                ag = med > 0 ? (rd + wr) / med / 1000.0 : 0
                printf "  %s | %s | %s | %s | %s | %s | %.0f | %.0f | %.2f | %.2f\n",
                    v["shape"], v["n_tok"], v["arm"], v["median"], v["min"], v["max"], rd, wr, wg, ag
            }
        }' "$LOG"
    echo ""
    echo "MME table: arm | N | K | n_tok | median_us | bytes | b_bytes | gbs | b_gbs | tflops"
    awk '
        /^\[PROF MME\]/ {
            delete v
            for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
            if (!("arm" in v)) v["arm"] = "mme"
            printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s | %s\n",
                v["arm"], v["N"], v["K"], v["n_tok"], v["median"], v["bytes"], (("b_bytes" in v) ? v["b_bytes"] : "-"),
                v["gbs"], (("b_gbs" in v) ? v["b_gbs"] : "-"), v["tflops"]
        }' "$LOG"
    echo ""
    echo "verify lines:"
    grep -a '^\[PROF VERIFY\]' "$LOG" | tr -d '\r' | sed 's/^/  /'
    echo "counts: time=$ntime mme=$nmme mme_sram=$nmme_sram sum=$nsum refuse=$nref sram_lines=$nsram"
    echo "        verify_pass=$nverpass verify_fail=$nverfail dequant_sram_ok=$ndq_ok mme_sram_ok=$nmme_ok chain_sram_ok=$nch_ok"
    echo "dequant_md5 actual=$DQ_ACT expect=$DQ_EXPECT match=$dqok stage=$STAGE"
    if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
    [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
    [ "$fail" = 1 ] && echo "  !! [PROF FAIL] lines present"
    [ "$dqok" = 0 ] && echo "  !! DEQUANT OBJECT MD5 MISMATCH -- actual=$DQ_ACT expect=$DQ_EXPECT stage=$STAGE (wrong body for stage)"
    [ "$emptyfail" = 1 ] && echo "  !! EMPTY/INCOMPLETE/COUNT MISMATCH (want time=$EXPECT_TIME mme=$EXPECT_MME mme_sram=$EXPECT_MME_SRAM sum=$EXPECT_SUM verify=$EXPECT_VERIFY sram=1)"
    echo "  end: ${endline:-'(none)'}"
    echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
    echo "  log: $LOG"
} >"$TMP"
cat "$TMP" >>"$LOG"
cat "$TMP"
awk '/^--- SUMMARY /{exit} {print}' "$LOG" 2>/dev/null | \
    grep -aE '^\[PROF (REGIME|SRAM|VERIFY|GUARD|REFUSE|DESC|MME|SUM)\]' 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' || true
[ "$pass" = 1 ] || exit 1
