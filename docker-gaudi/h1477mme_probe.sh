#!/bin/bash
# h1477mme_probe.sh -- in-container probe for splitting the in-pass MME
# dispatch floor (gaudi-bringup q8_strip_profile; tree build_gaudi_h1477_mme).
#
# ARMS (one arm = one gaudi-bringup process; inside the device container from
# /mnt/build_gaudi):
#   split    GAUDI_PROF_SWEEP=split: MME-only arm at the tiny 128x256 n=2
#            geometry and 17408x5120 n=2 and n=512, running BOTH the legacy
#            prepare path (allow_resident=0) and the resident path
#            (mme_resident, allow_resident=1) on each cell. Prints per point:
#            two [PROF SWEEP] lines, two [PROF SPLIT] lines (prepare,
#            host_other, flush_sync, total + fine legacy timers plan/bind/
#            cb_build/h2d/stash + host_other components) and one
#            [PROF RESIDENT] line with the acquire status counts.
#   hostgen  GAUDI_PROF_SWEEP=hostgen: card-free pure-CPU timing of the
#            descriptor generation path (plan_fp16_ab_pair + bind_seam_operands
#            + build_mme_cb_fenced x2) at tiny 128x256 n=2 and
#            17408x5120 / 5120x17408 / 6144x5120 at n=2 and 512; prints one
#            [PROF HOSTGEN] line per geometry.
#
# Env (defaults): H1477MME_RUNS=20 H1477MME_WARMUP=5 (override with args too);
#   H1477MME_TREE=/mnt/build_gaudi. Inherited GGML_GAUDI_*/GAUDI_* knobs are
#   cleared before the base env is set (product defaults; the rung forces
#   GGML_GAUDI_BATCH=1, GGML_GAUDI_BATCH_WAIT=words, GAUDI_SUBMIT=legacy).
#   GGML_GAUDI_MME_CB_RESIDENT stays at its product default (ON) so the
#   resident arm engages.
#
# Log: ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1477mme/<arm>.<rev>.log
# Gate: rc 0, no [PROF FAIL], [PROF PASS], no fault, no MOCK, non-empty
# result (split: 6 [PROF SWEEP], 6 [PROF SPLIT], 3 [PROF RESIDENT];
# hostgen: 7 [PROF HOSTGEN]).
#
# usage: h1477mme_probe.sh <split|hostgen> [runs] [warmup]
set -u
ARM="${1:-}"
RUNS_ARG="${2:-}"
WARM_ARG="${3:-}"
case "$ARM" in
    split|hostgen) ;;
    *) echo "usage: h1477mme_probe.sh <split|hostgen> [runs] [warmup]" >&2; exit 2 ;;
esac
runs="${RUNS_ARG:-${H1477MME_RUNS:-20}}"
warm="${WARM_ARG:-${H1477MME_WARMUP:-5}}"
case "$runs" in ''|*[!0-9]*|0) echo "h1477mme: bad runs '$runs'" >&2; exit 2 ;; esac
case "$warm" in ''|*[!0-9]*) echo "h1477mme: bad warmup '$warm'" >&2; exit 2 ;; esac

TREE="${H1477MME_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1477mme: build tree missing ($TREE)" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(head -n 1 h1477mme_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV="h1477_unknown"
REV="$(printf '%s' "$REV" | sed 's/[^A-Za-z0-9._-]/_/g')"
OUT="${H1477MME_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1477mme}"
mkdir -p "$OUT" || exit 1
BIN=./gaudi-bringup
[ -x "$BIN" ] || { echo "h1477mme: gaudi-bringup not found in $TREE" >&2; exit 1; }
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Segmentation fault|SIGSEGV|ggml_abort|DEVICE FAULT'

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
if [ "$ARM" = split ]; then
    ENV+=(
        "GAUDI_PROF_SWEEP=split"
        "GAUDI_PROF_ARMS=mme"
        "GAUDI_PROF_RUNS=$runs"
        "GAUDI_PROF_WARMUP=$warm"
    )
else
    ENV+=(
        "GAUDI_PROF_SWEEP=hostgen"
        "GAUDI_PROF_RUNS=$runs"
        "GAUDI_PROF_WARMUP=$warm"
    )
fi

LOG="$OUT/${ARM}.${REV}.log"
MD5_FILES="./gaudi-bringup ./libggml-gaudi.so ./kernels/dequant_q8_0_f16_gaudi2.o ./kernels/cast_f32_to_f16_gaudi2.o ./kernels/cast_f16_to_f32_gaudi2.o ./libscal.so ./libhl_logger.so"
{
    echo "=== h1477mme $ARM @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
    echo "arm: $ARM sweep=$ARM runs=$runs warmup=$warm"
    echo "binary_md5: $(md5sum $MD5_FILES 2>/dev/null | tr '\r\n' '  ')"
    echo "luts_md5: $(md5sum kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin 2>/dev/null | tr '\r\n' '  ')"
    for _e in "${ENV[@]}"; do echo "  env $_e"; done
    echo "--- BEGIN $ARM ---"
} >"$LOG" 2>&1

timeout 1200 env "${ENV[@]}" "$BIN" q8_strip_profile </dev/null >>"$LOG" 2>&1
rc=$?
echo "--- END $ARM rc=$rc ---" >>"$LOG"

fault=0; grep -aqE "$FAULT_RE" "$LOG" && fault=1
mock=0; grep -aq 'MOCK launcher' "$LOG" && mock=1
fail=0; grep -aq '^\[PROF FAIL\]' "$LOG" && fail=1
passline=0; grep -aq '^\[PROF PASS\]' "$LOG" && passline=1
endline=$(grep -a "^--- END $ARM rc=" "$LOG" 2>/dev/null | tail -1 | tr -d '\r')
era=0
case "$endline" in *rc=0*) era=1 ;; esac
body() { awk '/^--- SUMMARY /{exit} {print}' "$1" 2>/dev/null; }
nsw=$(body "$LOG" | grep -ac '^\[PROF SWEEP\]' || true); nsw=${nsw:-0}
nsp=$(body "$LOG" | grep -ac '^\[PROF SPLIT\]' || true); nsp=${nsp:-0}
nres=$(body "$LOG" | grep -ac '^\[PROF RESIDENT\]' || true); nres=${nres:-0}
nhost=$(body "$LOG" | grep -ac '^\[PROF HOSTGEN\]' || true); nhost=${nhost:-0}
nref=$(body "$LOG" | grep -ac '^\[PROF REFUSE\]' || true); nref=${nref:-0}
emptyfail=0
if [ "$ARM" = split ]; then
    [ "$nsw" -eq 6 ] || emptyfail=1
    [ "$nsp" -eq 6 ] || emptyfail=1
    [ "$nres" -eq 3 ] || emptyfail=1
    [ "$nref" -eq 0 ] || emptyfail=1
else
    [ "$nhost" -eq 7 ] || emptyfail=1
fi
pass=0
if [ "$rc" = 0 ] && [ "$era" = 1 ] && [ "$fault" = 0 ] && [ "$mock" = 0 ] && [ "$fail" = 0 ] \
   && [ "$passline" = 1 ] && [ "$emptyfail" = 0 ]; then
    pass=1
fi

TMP="$(mktemp "${TMPDIR:-/tmp}/h1477mme.XXXXXX")" || exit 1
trap 'rm -f "$TMP"' EXIT
{
    echo "--- SUMMARY $ARM ---"
    if [ "$ARM" = split ]; then
        echo "sweep lines (median us):"
        body "$LOG" | awk '
            /^\[PROF SWEEP\]/ {
                delete v
                for (i = 1; i <= NF; i++) { split($i, a, "="); v[a[1]] = a[2] }
                printf "  %s | N=%s K=%s n_tok=%s arm=%s | median=%s min=%s max=%s | bytes=%s flops=%s GB/s=%s TFLOPS=%s\n",
                    v["sweep"], v["N"], v["K"], v["n_tok"], v["arm"], v["median"], v["min"], v["max"], v["bytes"], v["flops"], v["gbs"], v["tflops"]
            }'
        echo "split table (median us): n_tok | arm | total | prepare | host_other | flush_sync | plan | bind | cb_build | h2d | stash | cs | prod | queue | fence | cons"
        body "$LOG" | awk '
            /^\[PROF SPLIT\]/ {
                delete v
                for (i = 1; i <= NF; i++) { split($i, a, "="); v[a[1]] = a[2] }
                printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s\n",
                    v["n_tok"], v["arm"], v["total_med"], v["prepare_med"], v["host_other_med"], v["flush_sync_med"],
                    v["plan_med"], v["bind_med"], v["cb_build_med"], v["h2d_med"], v["stash_med"],
                    v["cs_med"], v["prod_med"], v["queue_med"], v["fence_med"], v["cons_med"]
            }'
        echo "resident acquire statuses:"
        body "$LOG" | awk '/^\[PROF RESIDENT\]/ { print "  " $0 }'
        echo "refusals: $nref"
    else
        echo "hostgen table (median us): N | K | n_tok | plan | bind | cb_build | total"
        body "$LOG" | awk '
            /^\[PROF HOSTGEN\]/ {
                delete v
                for (i = 1; i <= NF; i++) { split($i, a, "="); v[a[1]] = a[2] }
                printf "  %s | %s | %s | %s | %s | %s | %s (total min %s max %s)\n",
                    v["N"], v["K"], v["n_tok"], v["plan_med"], v["bind_med"], v["cb_med"], v["total_med"], v["total_min"], v["total_max"]
            }'
    fi
    if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
    [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
    [ "$fail" = 1 ] && echo "  !! [PROF FAIL] lines present"
    [ "$emptyfail" = 1 ] && echo "  !! EMPTY/INCOMPLETE RESULT (sweep=$nsw split=$nsp resident=$nres hostgen=$nhost refuse=$nref)"
    echo "  end: ${endline:-'(none)'}"
    echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
    echo "  log: $LOG"
} >"$TMP"
cat "$TMP" >>"$LOG"
cat "$TMP"
body "$LOG" | grep -aE '^\[PROF (REGIME|SPLIT|RESIDENT|SWEEP|HOSTGEN)\]' 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' || true
[ "$pass" = 1 ] || exit 1
