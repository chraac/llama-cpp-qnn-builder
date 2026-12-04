#!/bin/bash
# h1225 item 0 -- the same-stream twin of the shipped blk128 decode body.
#
# SUPERSEDED by h1265 (2026-12-04): the stage-probe staged ELFs (stage3_blk128,
# GAUDI_STAGE=3 with an empty body) were retired; the rung now REFUSES an empty
# body. Kept for the round's log only.
#
# QUESTION: the four per-block f16 scale loads (256 B each, w_d) cost the
# epilogue ~70-80 ns/block at 10 TPCs (h1220/h1224). If those SAME loads, at the
# SAME issue points, read instead from the weight plane (w_q) inside the block's
# own 8 KiB span -- what interleaving the scale plane would deliver physically --
# does the epilogue's cost collapse to the const twin's no-load floor?
#
# Zero tree build (h1220's KERNEL_PATH trick): the twin is one scratch .c
# compiled with tpc-clang and placed under the shuf body's name in its own
# kernel dir; the const object is likewise re-named. Arms (k=17408/8704,
# items=10, parts=10, mask=0xF, GGML_GAUDI_MIN_ITEMS_PER_PART=1, runs 20/5):
#   A  shuf control   shipped body, default ./kernels      (must reproduce
#                                                           h1220/h1224: ~127-130 us)
#   B  same-stream    twin: same 4 loads/convert/FMA, w_q addresses  (scratch dir)
#   C  const          h1067's constant-scale object under the shuf name
#                                                           (must read ~86 us @17408)
# plus stage3 (no epilogue) once at k=17408 for the baseline.
#
# Pre-registered reading:
#   B within ~10 % of C  -> the stream separation is the cost; interleaving can pay.
#   B within ~10 % of A  -> the loads' presence is the cost regardless of address;
#                           interleaving cannot pay; CLOSE.
#   B in between         -> report the ratio, no verdict without saying what it implies.
# Sanity: A out of +-10 % of its expected value or C out of +-10 % of 86 us means
# the apparatus is off -- say so, do not interpret.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1225: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1225_same_stream.$REV.log"; : > "$LOG"
SAMEDIR=/mnt/build_gaudi/kernels_h1225
CONSTDIR=/mnt/build_gaudi/kernels_h1225const
FAULT_RE='spills to VLM|tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache'
FAULTS=0
N=0

echo "== h1225 item0 -- same-stream twin (blk128 epilogue perf probe; synthetic planes; outputs WRONG by construction, never diffed), rev=$REV ==" | tee -a "$LOG"
ls -la "$SAMEDIR" "$CONSTDIR" 2>&1 | sed 's/^/  /' | tee -a "$LOG"
./gaudi-bringup smoke > "$OUT/h1225_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1225_smoke.$REV.log" || { echo "  !! smoke (no HL2 card)" | tee -a "$LOG"; exit 2; }
echo "  smoke OK ($(grep -aoE 'card: HL[0-9]+' "$OUT/h1225_smoke.$REV.log" | head -1))" | tee -a "$LOG"
echo "arm  body      k      i    p   minitems  median_us   min_us   max_us  GB/s_tot  GB/s/TPC  rc" | tee -a "$LOG"

# run <arm> <dir: default|same|const> <3|shuf> <k> <items> <parts> <mask> <mip>
run() {
    local arm=$1 dir=$2 body=$3 k=$4 items=$5 parts=$6 mask=$7 mip=$8
    local path="./kernels"
    [ "$dir" = same ]  && path=$SAMEDIR
    [ "$dir" = const ] && path=$CONSTDIR
    local log="$OUT/h1225_${arm}_${body}_k${k}_i${items}_p${parts}_x${mip}.$REV.log"
    local stage_env="GAUDI_STAGE=$body"
    case "$body" in
        shuf) stage_env="GAUDI_STAGE=4 GAUDI_STAGE_BODY=shuf" ;;
    esac
    # shellcheck disable=SC2086
    env GGML_GAUDI_KERNEL_PATH="$path" GGML_GAUDI_MIN_ITEMS_PER_PART="$mip" \
        $stage_env GAUDI_STAGE_K="$k" GAUDI_STAGE_ITEMS="$items" \
        GAUDI_STAGE_PARTS="$parts" GAUDI_STAGE_DCORE_MASK="$mask" GAUDI_STAGE_RUNS=20 \
        GAUDI_STAGE_WARMUP=5 ./gaudi-bringup stage_probe > "$log" 2>&1
    local rc=$?
    N=$((N + 1))
    local med min max tot tpc
    read -r med min max tot tpc < <(sed -n 's/^\[STAGE\] median \([0-9.]*\) us\/run (min \([0-9.]*\) max \([0-9.]*\)) | \([0-9.]*\) GB\/s total, \([0-9.]*\) GB\/s\/TPC.*/\1 \2 \3 \4 \5/p' "$log" | head -1)
    local fault=""
    if grep -Eq "$FAULT_RE" "$log"; then fault="FAULT"; FAULTS=$((FAULTS + 1)); fi
    printf "%-4s %-9s %-6s %-4s %-3s %-9s %10s %9s %9s %9s %9s  %s %s\n" \
        "$arm" "$body" "$k" "$items" "$parts" "$mip" "${med:-NOVAL}" "${min:--}" "${max:--}" "${tot:--}" "${tpc:--}" "$rc" "$fault" | tee -a "$LOG"
    # quote the [STAGE] header (the requested parts + kernel as printed)
    sed -n 's/^\(\[STAGE\] body=.*\)$/  HEADER \1/p' "$log" | head -1 | tee -a "$LOG"
}

M=0xF; MIP=1
# stage 3 -- no epilogue (the h1220 baseline). Default kernels.
run S stage 3 17408 10 10 $M $MIP
# A/B/C at the production point (k=17408) and the second point (k=8704).
for k in 17408 8704; do
    run A default shuf "$k" 10 10 $M $MIP
    run B same    shuf "$k" 10 10 $M $MIP
    run C const   shuf "$k" 10 10 $M $MIP
done

echo "[h1225] DONE arms=$N faults=$FAULTS" | tee -a "$LOG"
[ "$FAULTS" = 0 ] || exit 3
exit 0
