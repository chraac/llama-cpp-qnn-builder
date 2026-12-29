#!/bin/bash
# h1476prof_probe.sh -- in-container probe for the h1476 Q8_0 prefill strip
# pass profile (gaudi-bringup q8_strip_profile; tree build_gaudi_h1476_prof).
#
# ARMS (one arm = one gaudi-bringup process; inside the device container from
# /mnt/build_gaudi):
#   grid_<rows>x<k>   for the seven 27B Q8 shapes:
#                     grid_17408x5120 grid_5120x17408 grid_6144x5120
#                     grid_5120x12288 grid_5120x10240 grid_5120x6144
#                     grid_5120x1024
#                     each runs n_tok = 2,8,32,64,128,256,512 with all six
#                     timing arms (null, cast, dequant, mme, store, chain).
#                     grid_5120x1024 also runs the correctness verify cells
#                     at n_tok = 2 and 128 (cast/dequant bit-exact; MME C and
#                     chain dst vs host f32 reference).
#   sweeps            the addendum MME-only decomposition in one process:
#                     rows (1024..17408 at K=5120, n=8 & 128), ntok
#                     (2..512 at 17408x5120), k (256..5120 at 17408, n=8),
#                     tiny (128x256, n=2).
#   sweep_rows|sweep_ntok|sweep_k|sweep_tiny   one sweep subset each.
#
# Env (defaults): GAUDI_PROF_RUNS=20 GAUDI_PROF_WARMUP=5
#   optional overrides: H1476PROF_RUNS / H1476PROF_WARMUP / H1476PROF_TREE.
# Every inherited GGML_GAUDI_*/GAUDI_* knob is cleared before the base env is
# set (so product defaults apply: Q8_KXN AUTO, full-M strip, shipped cast
# bodies, MME_MUL_MAT/MME_IN_PASS ON). The rung itself forces
# GGML_GAUDI_BATCH=1, GGML_GAUDI_BATCH_WAIT=words and GAUDI_SUBMIT=legacy.
#
# Per-arm canonical log (fetched by run_device.sh to
# run_logs/gaudi/device/h1476prof/):
#   ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1476prof/<arm>.<rev>.log
# Contains the header, the verbatim gaudi-bringup output, the END line, and a
# [PROF ...] summary table. Every timing line is also echoed to stdout.
#
# Gate: rc 0, no [PROF FAIL], final [PROF PASS], no fault line, no MOCK
# launcher, non-empty result (grid: [PROF SUM]+[PROF REFUSE] == 7 cells and
# >=6 [PROF TIME] lines; sweeps: [PROF SWEEP]+[PROF REFUSE] == 23 points),
# verify PASS lines present on grid_5120x1024. Any [PROF FAIL] fails the gate.
#
# usage: h1476prof_probe.sh <arm> [runs] [warmup]
set -u
ARM="${1:-}"
RUNS_ARG="${2:-}"
WARM_ARG="${3:-}"
case "$ARM" in
    grid_17408x5120|grid_5120x17408|grid_6144x5120|grid_5120x12288|grid_5120x10240|grid_5120x6144|\
    grid_5120x1024|sweeps|sweep_rows|sweep_ntok|sweep_k|sweep_tiny) ;;
    *)
        echo "usage: h1476prof_probe.sh <grid_<rows>x<k>|sweeps|sweep_rows|sweep_ntok|sweep_k|sweep_tiny> [runs] [warmup]" >&2
        exit 2
        ;;
esac
runs="${RUNS_ARG:-${H1476PROF_RUNS:-20}}"
warm="${WARM_ARG:-${H1476PROF_WARMUP:-5}}"
case "$runs" in ''|*[!0-9]*|0) echo "h1476prof: bad runs '$runs'" >&2; exit 2 ;; esac
case "$warm" in ''|*[!0-9]*) echo "h1476prof: bad warmup '$warm'" >&2; exit 2 ;; esac

TREE="${H1476PROF_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1476prof: build tree missing ($TREE)" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(head -n 1 h1476prof_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV="h1476_unknown"
REV="$(printf '%s' "$REV" | sed 's/[^A-Za-z0-9._-]/_/g')"
OUT="${H1476PROF_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1476prof}"
mkdir -p "$OUT" || exit 1
BIN=./gaudi-bringup
[ -x "$BIN" ] || { echo "h1476prof: gaudi-bringup not found in $TREE" >&2; exit 1; }
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Segmentation fault|SIGSEGV|ggml_abort|DEVICE FAULT'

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
EXPECT_SUM=""
EXPECT_SWEEP=""
VERIFY_ARM=0
SWEEP_NAME=""
case "$ARM" in
    grid_*)
        SHAPE="${ARM#grid_}"
        NN="${SHAPE%%x*}"
        KK="${SHAPE##*x}"
        ENV+=(
            "GAUDI_PROF_SWEEP=grid"
            "GAUDI_PROF_N=$NN"
            "GAUDI_PROF_K=$KK"
            "GAUDI_PROF_NTOK=2,8,32,64,128,256,512"
            "GAUDI_PROF_ARMS=all"
            "GAUDI_PROF_RUNS=$runs"
            "GAUDI_PROF_WARMUP=$warm"
            "GAUDI_PROF_VERIFY_N=5120"
            "GAUDI_PROF_VERIFY_K=1024"
            "GAUDI_PROF_VERIFY_NTOK=2,128"
        )
        EXPECT_SUM=7
        if [ "$SHAPE" = "5120x1024" ]; then
            VERIFY_ARM=1
        fi
        ;;
    sweeps)
        SWEEP_NAME=sweeps
        ENV+=(
            "GAUDI_PROF_SWEEP=sweeps"
            "GAUDI_PROF_ARMS=mme"
            "GAUDI_PROF_RUNS=$runs"
            "GAUDI_PROF_WARMUP=$warm"
        )
        EXPECT_SWEEP=23
        ;;
    sweep_*)
        SWEEP_NAME="${ARM#sweep_}"
        ENV+=(
            "GAUDI_PROF_SWEEP=$SWEEP_NAME"
            "GAUDI_PROF_ARMS=mme"
            "GAUDI_PROF_RUNS=$runs"
            "GAUDI_PROF_WARMUP=$warm"
        )
        case "$SWEEP_NAME" in
            rows) EXPECT_SWEEP=10 ;;
            ntok) EXPECT_SWEEP=7 ;;
            k)    EXPECT_SWEEP=5 ;;
            tiny) EXPECT_SWEEP=1 ;;
        esac
        ;;
esac

LOG="$OUT/${ARM}.${REV}.log"
MD5_FILES="./gaudi-bringup ./libggml-gaudi.so ./kernels/dequant_q8_0_f16_gaudi2.o ./kernels/cast_f32_to_f16_gaudi2.o ./kernels/cast_f16_to_f32_gaudi2.o ./libscal.so ./libhl_logger.so"
{
    echo "=== h1476prof $ARM @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
    echo "arm: $ARM sweep=${SWEEP_NAME:-grid} runs=$runs warmup=$warm"
    echo "binary_md5: $(md5sum $MD5_FILES 2>/dev/null | tr '\r\n' '  ')"
    echo "luts_md5: $(md5sum kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin 2>/dev/null | tr '\r\n' '  ')"
    echo "kernel_dequant_md5: $(md5sum kernels/dequant_q8_0_f16_gaudi2.o 2>/dev/null | tr '\r\n' '  ')"
    for _e in "${ENV[@]}"; do echo "  env $_e"; done
    echo "--- BEGIN $ARM ---"
} >"$LOG" 2>&1

timeout 1800 env "${ENV[@]}" "$BIN" q8_strip_profile </dev/null >>"$LOG" 2>&1
rc=$?
echo "--- END $ARM rc=$rc ---" >>"$LOG"

fault=0; grep -aqE "$FAULT_RE" "$LOG" && fault=1
mock=0; grep -aq 'MOCK launcher' "$LOG" && mock=1
fail=0; grep -aq '^\[PROF FAIL\]' "$LOG" && fail=1
passline=0; grep -aq '^\[PROF PASS\]' "$LOG" && passline=1
endrc=0
endline=$(grep -a "^--- END $ARM rc=" "$LOG" 2>/dev/null | tail -1 | tr -d '\r')
era=0
case "$endline" in *rc=0*) era=1 ;; esac
ntime=$(grep -ac '^\[PROF TIME\]' "$LOG" 2>/dev/null || true); ntime=${ntime:-0}
nsum=$(grep -ac '^\[PROF SUM\]' "$LOG" 2>/dev/null || true); nsum=${nsum:-0}
nref=$(grep -ac '^\[PROF REFUSE\]' "$LOG" 2>/dev/null || true); nref=${nref:-0}
nsw=$(grep -ac '^\[PROF SWEEP\]' "$LOG" 2>/dev/null || true); nsw=${nsw:-0}
nverpass=$(grep -ac '^\[PROF VERIFY\].*result=PASS' "$LOG" 2>/dev/null || true); nverpass=${nverpass:-0}
nverfail=$(grep -ac '^\[PROF VERIFY\].*result=FAIL' "$LOG" 2>/dev/null || true); nverfail=${nverfail:-0}
emptyfail=0
if [ -n "$EXPECT_SUM" ]; then
    if [ "$ntime" -le 0 ] || [ "$nsum" -le 0 ]; then emptyfail=1; fi
    if [ $((nsum + nref)) -ne "$EXPECT_SUM" ]; then emptyfail=1; fi
    if [ "$ntime" -lt $((6 * nsum)) ]; then emptyfail=1; fi
fi
if [ -n "$EXPECT_SWEEP" ]; then
    if [ "$nsw" -le 0 ]; then emptyfail=1; fi
    if [ $((nsw + nref)) -ne "$EXPECT_SWEEP" ]; then emptyfail=1; fi
fi
if [ "$VERIFY_ARM" = 1 ]; then
    if [ "$nverpass" -lt 8 ] || [ "$nverfail" -ne 0 ]; then emptyfail=1; fi
fi
pass=0
if [ "$rc" = 0 ] && [ "$era" = 1 ] && [ "$fault" = 0 ] && [ "$mock" = 0 ] && [ "$fail" = 0 ] \
   && [ "$passline" = 1 ] && [ "$emptyfail" = 0 ]; then
    pass=1
fi

TMP="$(mktemp "${TMPDIR:-/tmp}/h1476prof.XXXXXX")" || exit 1
trap 'rm -f "$TMP"' EXIT
{
    echo "--- SUMMARY $ARM ---"
    if [ -n "$EXPECT_SUM" ]; then
        echo "n_tok | null | cast | dequant | mme | store | sum | chain | chain-sum"
        awk '
            /^\[PROF SUM\]/ {
                delete v
                for (i = 1; i <= NF; i++) { split($i, a, "="); v[a[1]] = a[2] }
                printf "%s | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %+.2f (%+.2f%%)\n",
                    v["n_tok"], v["null"], v["cast"], v["dequant"], v["mme"], v["store"], v["sum"], v["chain"], v["diff"], v["pct"]
            }' "$LOG"
        echo "cells_sum=$nsum cells_refused=$nref timing_lines=$ntime"
    fi
    if [ -n "$EXPECT_SWEEP" ]; then
        echo "sweep | N | K | n_tok | median_us | min_us | max_us | bytes | flops | GB/s | TFLOPS"
        awk '
            /^\[PROF SWEEP\]/ {
                delete v
                for (i = 1; i <= NF; i++) { split($i, a, "="); v[a[1]] = a[2] }
                printf "%s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s\n",
                    v["sweep"], v["N"], v["K"], v["n_tok"], v["median"], v["min"], v["max"], v["bytes"], v["flops"], v["gbs"], v["tflops"]
            }' "$LOG"
        echo "points_sweep=$nsw points_refused=$nref"
    fi
    if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
    [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
    [ "$fail" = 1 ] && echo "  !! [PROF FAIL] lines present"
    [ "$emptyfail" = 1 ] && echo "  !! EMPTY/INCOMPLETE RESULT (timing=$( [ -n "$EXPECT_SUM" ] && echo "$ntime" || echo "$nsw" ) refuse=$nref verify_pass=$nverpass verify_fail=$nverfail)"
    echo "  end: ${endline:-'(none)'}"
    echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
    echo "  log: $LOG"
} >"$TMP"
cat "$TMP" >>"$LOG"
cat "$TMP"
# The rung output (verbatim) is already in the log before the summary block;
# echo the key non-timing lines to stdout for the console copy only.
awk '/^--- SUMMARY /{exit} {print}' "$LOG" 2>/dev/null | \
    grep -aE '^\[PROF (REGIME|VERIFY|GUARD|REFUSE|DESC|FIT|DOMINANT|SWEEP|MME)\]' 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' || true
[ "$pass" = 1 ] || exit 1
