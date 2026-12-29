#!/bin/bash
# h1477pipe_probe.sh -- in-container probe for the h1477 Q8_0 prefill strip
# pipeline experiment (gaudi-bringup q8_strip_profile; tree build_gaudi_h1477_pipe).
#
# ARMS (one arm = one gaudi-bringup process; inside the device container from
# /mnt/build_gaudi):
#   grid_17408x5120         N=17408 K=5120, strip_rows=4096 (5 strips: 4x4096+1024),
#                           n_tok = 2,8,32,128,512
#   grid_17408x5120_s2048   N=17408 K=5120, strip_rows=2048 (9 strips: 8x2048+1024),
#                           n_tok = 2,8,32,128,512
#   grid_5120x17408         N=5120 K=17408, strip_rows=4096 (2 strips: 4096+1024),
#                           n_tok = 2,8,32,128,512
#   grid_6144x5120          N=6144 K=5120, strip_rows=4096 (2 strips: 4096+2048),
#                           n_tok = 2,8,32,128,512
#   grid_5120x1024          N=5120 K=1024, strip_rows=4096 (2 strips: 4096+1024),
#                           n_tok = 2,128; the verify cells (cast/dequant
#                           bit-exact, MME C and chain dst vs host reference,
#                           plus serialK, pipeL<L> and pipepair dst vs the same
#                           reference with the same tolerance/sentinels).
# Every grid arm runs GAUDI_PROF_ARMS=all,serialK,pipeL,pipepair,
# GAUDI_PROF_LANES=1,2,3,K, GAUDI_PROF_VERIFY_N=5120 VERIFY_K=1024
# VERIFY_NTOK=2,128.
#
# Stage: H1477P_STAGE (shipped|r4; default shipped) names the dequant body in
# the tree. H1477P_EXPECT_DQ_MD5 (default the shipped body md5
# 17825cf425bc909a1a1e6ba6a6e7a847) is checked against
# kernels/dequant_q8_0_f16_gaudi2.o; a mismatch fails the gate.
#
# Env (defaults): H1477P_RUNS=20 H1477P_WARMUP=5, H1477P_TREE=/mnt/build_gaudi,
#   H1477P_OUT=${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1477pipe.
# Every inherited GGML_GAUDI_*/GAUDI_* knob is cleared before the base env is
# set (product defaults apply). The rung itself forces GGML_GAUDI_BATCH=1,
# GGML_GAUDI_BATCH_WAIT=words and GAUDI_SUBMIT=legacy.
#
# Per-arm canonical log (fetched by run_device.sh to
# run_logs/gaudi/device/h1477pipe/):
#   ${H1477P_OUT}/<arm>.<stage>.<rev>.log
# Contains header + md5s, verbatim gaudi-bringup output, END line, and the
# [PROF ...] summary tables. Every timing line is echoed to stdout.
#
# Gate: rc 0, no [PROF FAIL], final [PROF PASS], no fault line, no MOCK
# launcher, dequant md5 == expected, [PROF STRIPS] valid, [PROF LANES] ok=1,
# exact cell/timing/pipe counts, 0 cell refusals, verify PASS lines on
# grid_5120x1024 (and none elsewhere).
#
# usage: h1477pipe_probe.sh <arm> [runs] [warmup]
set -u
ARM="${1:-}"
RUNS_ARG="${2:-}"
WARM_ARG="${3:-}"
case "$ARM" in
    grid_17408x5120|grid_17408x5120_s2048|grid_5120x17408|grid_6144x5120|grid_5120x1024) ;;
    *)
        echo "usage: h1477pipe_probe.sh <grid_17408x5120|grid_17408x5120_s2048|grid_5120x17408|grid_6144x5120|grid_5120x1024> [runs] [warmup]" >&2
        exit 2
        ;;
esac
runs="${RUNS_ARG:-${H1477P_RUNS:-20}}"
warm="${WARM_ARG:-${H1477P_WARMUP:-5}}"
case "$runs" in ''|*[!0-9]*|0) echo "h1477pipe: bad runs '$runs'" >&2; exit 2 ;; esac
case "$warm" in ''|*[!0-9]*) echo "h1477pipe: bad warmup '$warm'" >&2; exit 2 ;; esac

TREE="${H1477P_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1477pipe: build tree missing ($TREE)" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(head -n 1 h1477pipe_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV="h1477_unknown"
REV="$(printf '%s' "$REV" | sed 's/[^A-Za-z0-9._-]/_/g')"
OUT="${H1477P_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1477pipe}"
mkdir -p "$OUT" || exit 1
BIN=./gaudi-bringup
[ -x "$BIN" ] || { echo "h1477pipe: gaudi-bringup not found in $TREE" >&2; exit 1; }
STAGE="${H1477P_STAGE:-shipped}"
case "$STAGE" in shipped|r4) ;; *) echo "h1477pipe: bad stage '$STAGE'" >&2; exit 2 ;; esac
DQ_EXPECT="${H1477P_EXPECT_DQ_MD5:-17825cf425bc909a1a1e6ba6a6e7a847}"
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Segmentation fault|SIGSEGV|ggml_abort|DEVICE FAULT|completion STALLED'

# Clear inherited gaudi knobs so the product defaults are what the rung reads.
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\|GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    unset "$_k"
done
unset GGML_SCHED_DEBUG

ENV=(
    "LD_LIBRARY_PATH=$TREE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "GGML_GAUDI_LAUNCH=hlthunk"
    "GGML_GAUDI_KERNEL_PATH=$TREE/kernels"
    "GGML_GAUDI_REQUIRE_DEVICE=1"
    "GGML_GAUDI_REQUIRE_LUTS=1"
    "GGML_GAUDI_BATCH=1"
)
NN="" KK="" NTOK="" STRIPROWS=""
EXPECT_CELLS=0 EXPECT_TIME=0 EXPECT_PIPE_OK=0 EXPECT_PIPE_REF=0 EXPECT_VERIFY=0
case "$ARM" in
    grid_17408x5120)
        NN=17408; KK=5120; NTOK="2,8,32,128,512"; STRIPROWS=4096
        EXPECT_CELLS=5 EXPECT_TIME=8 EXPECT_PIPE_OK=2 EXPECT_PIPE_REF=4 ;;
    grid_17408x5120_s2048)
        NN=17408; KK=5120; NTOK="2,8,32,128,512"; STRIPROWS=2048
        EXPECT_CELLS=5 EXPECT_TIME=8 EXPECT_PIPE_OK=2 EXPECT_PIPE_REF=4 ;;
    grid_5120x17408)
        NN=5120; KK=17408; NTOK="2,8,32,128,512"; STRIPROWS=4096
        EXPECT_CELLS=5 EXPECT_TIME=11 EXPECT_PIPE_OK=5 EXPECT_PIPE_REF=1 ;;
    grid_6144x5120)
        NN=6144; KK=5120; NTOK="2,8,32,128,512"; STRIPROWS=4096
        EXPECT_CELLS=5 EXPECT_TIME=11 EXPECT_PIPE_OK=5 EXPECT_PIPE_REF=1 ;;
    grid_5120x1024)
        NN=5120; KK=1024; NTOK="2,128"; STRIPROWS=4096
        EXPECT_CELLS=2 EXPECT_TIME=11 EXPECT_PIPE_OK=5 EXPECT_PIPE_REF=1 EXPECT_VERIFY=18 ;;
esac
ENV+=(
    "GAUDI_PROF_SWEEP=grid"
    "GAUDI_PROF_N=$NN"
    "GAUDI_PROF_K=$KK"
    "GAUDI_PROF_NTOK=$NTOK"
    "GAUDI_PROF_ARMS=all,serialK,pipeL,pipepair"
    "GAUDI_PROF_STRIP_ROWS=$STRIPROWS"
    "GAUDI_PROF_LANES=1,2,3,K"
    "GAUDI_PROF_RUNS=$runs"
    "GAUDI_PROF_WARMUP=$warm"
    "GAUDI_PROF_VERIFY_N=5120"
    "GAUDI_PROF_VERIFY_K=1024"
    "GAUDI_PROF_VERIFY_NTOK=2,128"
)

LOG="$OUT/${ARM}.${STAGE}.${REV}.log"
MD5_FILES="./gaudi-bringup ./libggml-gaudi.so ./kernels/dequant_q8_0_f16_gaudi2.o ./kernels/cast_f32_to_f16_gaudi2.o ./kernels/cast_f16_to_f32_gaudi2.o ./libscal.so ./libhl_logger.so"
{
    echo "=== h1477pipe $ARM stage=$STAGE @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
    echo "arm: $ARM N=$NN K=$KK n_tok=$NTOK strip_rows=$STRIPROWS runs=$runs warmup=$warm lanes=1,2,3,K"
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
case "$endline" in *"rc=0 ---"*) era=1 ;; esac
ntime=$(grep -ac '^\[PROF TIME\]' "$LOG" 2>/dev/null || true); ntime=${ntime:-0}
nsum=$(grep -ac '^\[PROF SUM\]' "$LOG" 2>/dev/null || true); nsum=${nsum:-0}
nref=$(grep -ac '^\[PROF REFUSE\]' "$LOG" 2>/dev/null || true); nref=${nref:-0}
npipe=$(grep -ac '^\[PROF PIPE\]' "$LOG" 2>/dev/null || true); npipe=${npipe:-0}
npipok=$(grep -ac '^\[PROF PIPE\].* ok=1' "$LOG" 2>/dev/null || true); npipok=${npipok:-0}
npipref=$(grep -ac '^\[PROF PIPE\].* ok=0' "$LOG" 2>/dev/null || true); npipref=${npipref:-0}
nstripok=$(grep -ac '^\[PROF STRIPS\].* K=[1-9]' "$LOG" 2>/dev/null || true); nstripok=${nstripok:-0}
nlanesok=$(grep -ac '^\[PROF LANES\].* ok=1' "$LOG" 2>/dev/null || true); nlanesok=${nlanesok:-0}
nverpass=$(grep -ac '^\[PROF VERIFY\].*result=PASS' "$LOG" 2>/dev/null || true); nverpass=${nverpass:-0}
nverfail=$(grep -ac '^\[PROF VERIFY\].*result=FAIL' "$LOG" 2>/dev/null || true); nverfail=${nverfail:-0}
emptyfail=0
[ "$nsum" -ne "$EXPECT_CELLS" ] && emptyfail=1
[ "$nref" -ne 0 ] && emptyfail=1
[ "$ntime" -ne $((EXPECT_CELLS * EXPECT_TIME)) ] && emptyfail=1
[ "$npipe" -ne $((EXPECT_CELLS * 6)) ] && emptyfail=1
[ "$npipok" -ne $((EXPECT_CELLS * EXPECT_PIPE_OK)) ] && emptyfail=1
[ "$npipref" -ne $((EXPECT_CELLS * EXPECT_PIPE_REF)) ] && emptyfail=1
[ "$nstripok" -lt 1 ] && emptyfail=1
[ "$nlanesok" -ne 1 ] && emptyfail=1
if [ "$EXPECT_VERIFY" -gt 0 ]; then
    [ "$nverpass" -ne "$EXPECT_VERIFY" ] && emptyfail=1
    [ "$nverfail" -ne 0 ] && emptyfail=1
else
    [ "$nverpass" -ne 0 ] && emptyfail=1
    [ "$nverfail" -ne 0 ] && emptyfail=1
fi
pass=0
if [ "$rc" = 0 ] && [ "$era" = 1 ] && [ "$fault" = 0 ] && [ "$mock" = 0 ] && [ "$fail" = 0 ] \
   && [ "$passline" = 1 ] && [ "$emptyfail" = 0 ] && [ "$dqok" = 1 ]; then
    pass=1
fi

TMP="$(mktemp "${TMPDIR:-/tmp}/h1477pipe.XXXXXX")" || exit 1
trap 'rm -f "$TMP"' EXIT
{
    echo "--- SUMMARY $ARM stage=$STAGE ---"
    echo "phase1_step_table (us/run medians): n_tok | null | cast | dequant | mme | store | sum | chain | chain-sum | pct"
    awk '
        /^\[PROF SUM\]/ {
            delete v
            for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
            printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s | %s\n",
                v["n_tok"], v["null"], v["cast"], v["dequant"], v["mme"], v["store"], v["sum"], v["chain"], v["diff"], v["pct"]
        }' "$LOG"
    echo "cells_sum=$nsum cells_refused=$nref timing_lines=$ntime pipe_lines=$npipe pipe_ok=$npipok pipe_refused=$npipref"
    echo ""
    echo "pipeline_table (us/run medians; vs chain and vs serialK in us and %):"
    echo "shape | n_tok | strip_rows | strips | arm | median_us | vs_chain_us | vs_chain_pct | vs_serialK_us | vs_serialK_pct | L_req | L_eff | mechanism"
    awk '
        /^\[PROF STRIPS\]/ {
            for (i = 1; i <= NF; i++) {
                if ($i ~ /^strip_rows=/) { split($i, a, "="); srows = a[2] }
                if ($i ~ /^K=/) { split($i, a, "="); nstrips = a[2] }
            }
        }
        /^\[PROF TIME\]/ {
            delete v
            for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
            k = v["shape"] "|" v["n_tok"];
            med[k "," v["arm"]] = v["median"];
            if (!(k in seen)) { seen[k] = 1; order[++nk] = k }
        }
        /^\[PROF PIPE\]/ {
            if (index($0, " ok=1") > 0) {
                delete v
                for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
                k = v["shape"] "|" v["n_tok"];
                mech[k "," v["arm"]] = v["mechanism"];
                lreq[k "," v["arm"]] = v["L_req"];
                leff[k "," v["arm"]] = v["L_eff"];
            }
        }
        END {
            split("chain serialK pipeL1 pipeL2 pipeL3 pipeLK pipepair", arms, " ");
            for (i = 1; i <= nk; i++) {
                k = order[i];
                split(k, kp, "|");
                chain = med[k ",chain"] + 0;
                serial = med[k ",serialK"] + 0;
                for (j = 1; j <= 7; j++) {
                    arm = arms[j];
                    ka = k "," arm;
                    if (!(ka in med)) continue;
                    m = med[ka] + 0;
                    vc = "-"; pvc = "-"; vs = "-"; pvs = "-";
                    if (chain > 0) { vc = sprintf("%+.2f", m - chain); pvc = sprintf("%+.2f", (m - chain) / chain * 100.0); }
                    if (serial > 0) { vs = sprintf("%+.2f", m - serial); pvs = sprintf("%+.2f", (m - serial) / serial * 100.0); }
                    mch = (ka in mech) ? mech[ka] : "-";
                    lr = (ka in lreq) ? lreq[ka] : "-";
                    le = (ka in leff) ? leff[ka] : "-";
                    printf "  %s | %s | %s | %s | %s | %.2f | %s | %s | %s | %s | %s | %s | %s\n",
                        kp[1], kp[2], srows, nstrips, arm, m, vc, pvc, vs, pvs, lr, le, mch
                }
            }
        }' "$LOG"
    echo ""
    echo "pipe_refusals ([PROF PIPE] ok=0):"
    local_n="$(grep -ac '^\[PROF PIPE\].* ok=0' "$LOG" 2>/dev/null || true)"; local_n=${local_n:-0}
    if [ "$local_n" -gt 0 ]; then
        echo "shape | n_tok | arm | L_req | L_eff | reason"
        awk '
            /^\[PROF PIPE\]/ {
                if (index($0, " ok=0") > 0) {
                    delete v
                    for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
                    printf "  %s | %s | %s | %s | %s | %s\n", v["shape"], v["n_tok"], v["arm"], v["L_req"], v["L_eff"], v["reason"]
                }
            }' "$LOG"
    else
        echo "  (none)"
    fi
    echo ""
    echo "verify_summary pass=$nverpass fail=$nverfail (expected pass=$EXPECT_VERIFY on verify shape)"
    grep -a '^\[PROF VERIFY\]' "$LOG" 2>/dev/null | tr -d '\r' | sed 's/^/  /'
    grep -aE '^\[PROF (REGIME|STRIPS|LANES|GUARD|REFUSE|DESC|FIT)\]' "$LOG" 2>/dev/null | tr -d '\r' | sed 's/^/  /'
    echo "dequant_md5 actual=$DQ_ACT expect=$DQ_EXPECT match=$dqok stage=$STAGE"
    if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
    [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
    [ "$fail" = 1 ] && echo "  !! [PROF FAIL] lines present"
    [ "$dqok" = 0 ] && echo "  !! DEQUANT OBJECT MD5 MISMATCH -- wrong body for stage $STAGE"
    [ "$emptyfail" = 1 ] && echo "  !! EMPTY/INCOMPLETE RESULT (cells=$nsum/$EXPECT_CELLS ref=$nref time=$ntime/$((EXPECT_CELLS * EXPECT_TIME)) pipe=$npipe/$((EXPECT_CELLS * 6)) ok=$npipok/$((EXPECT_CELLS * EXPECT_PIPE_OK)) ref=$npipref/$((EXPECT_CELLS * EXPECT_PIPE_REF)) verify_pass=$nverpass/$EXPECT_VERIFY verify_fail=$nverfail stripok=$nstripok lanesok=$nlanesok)"
    echo "  end: ${endline:-'(none)'}"
    echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
    echo "  log: $LOG"
} >"$TMP"
cat "$TMP" >>"$LOG"
cat "$TMP"
[ "$pass" = 1 ] || exit 1
