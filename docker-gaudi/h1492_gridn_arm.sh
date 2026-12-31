#!/bin/bash
# h1491 per-op Q8 floor grid: 5 shapes x 7 Ns (2 4 8 12 16 24 32) x 2 arms
#   tpc    Q8_0 weight, GGML_GAUDI_Q8_KXN=0  (TPC Q8 GEMM)
#   strip  Q8_0 weight, GGML_GAUDI_Q8_KXN=1  (MME Q8 strip)
# = 10 test files (7 case lines each), 2 interleaved passes = 20 fresh
# test-backend-ops perf processes.
#
# Runs INSIDE the device container with cwd /mnt/build_gaudi (the synced
# build_gaudi_p3_ctrl tree; the launcher stages this file into it).
#
# usage: bash /mnt/build_gaudi/h1491_grid_arm.sh <stage>
#   grid    full 20-run grid (needs the card / /dev/accel)
#   drygen  offline: write the 10 case files into
#           ${GAUDI_H1491_CASE_DIR:-/tmp/h1491_cases} and exit 0; touches no
#           device, no docker libs, no env, no cwd
#
# Case line generator = h1476_q8grid_arm.sh:55-62; byte-equal (N=2,4,8, all
# 5 shapes) to the `case:` lines in run_logs/gaudi/device/h1476_q8grid_r2/.
# Case file content is identical for both arms (arm is env only).
#
# Raw logs:     /mnt/run_logs/gaudi/h1491grid/g_p<P>_<ROWS>x<K>_<arm>.log
# Summary rows: /mnt/run_logs/gaudi/h1491grid/summary.tsv (tab separated)
#   GRIDROW\tpass\tshape\tarm\tn\thus_run\tengaged_est
#   engaged_est = count of 'mme-mulmat seam: Q8 strip ENGAGED' lines in the raw
#   log (h1476_q8grid_arm.sh's exact grep pattern); 0 on the tpc arm.
# Every inherited GGML_GAUDI_*/GAUDI_* knob is cleared first; GGML_GAUDI_BATCH=1
# and GGML_GAUDI_CLAIM_TRACE=1 explicit; pass cache left unset (default ON).
# Exit 0 only if all 20 runs returned rc=0, matched 7/7 N rows and hit 0 faults.
set -u

STAGE="${1:?usage: h1491_grid_arm.sh <grid|drygen>}"
SHAPES=("17408:5120" "5120:17408" "6144:5120" "5120:12288" "5120:10240" "5120:6144")
NS=(2 3 4 5 6 8 12)
ARMS=(tpc strip)
CASEDIR="${GAUDI_H1492N_CASE_DIR:-/tmp/h1492n_cases}"
TREE="${H1491_TREE:-/mnt/build_gaudi}"

# One MUL_MAT case line, field order from tests/test-backend-ops.cpp
# make_test_cases_from_file:
#   op=28 (MUL_MAT) out_type=0 (f32) out_ne=[rows,n,1,1] n_op_params=16 <zeros>
#   num_src=2  src0 Q8_0 (type 8) ne=[k,rows,1,1] nb=[34,b1,b2,b2]
#   src1 f32 (type 0) ne=[k,n,1,1] nb=[4,4k,4kn,4kn]  name "-"
# h1476_q8grid_arm.sh:55-62 (WT=8, B0=34), verified byte-equal to the r2 logs.
gen_line() { # gen_line <rows> <k> <n>
    local ROWS="$1" K="$2" N="$3"
    local B1=$(( (K / 32) * 34 ))
    local B2=$(( ROWS * B1 ))
    local A1=$(( 4 * K ))
    local A2=$(( 4 * K * N ))
    printf '28 0 %s %s 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 8 %s %s 1 1 34 %s %s %s 0 %s %s 1 1 4 %s %s %s -\n' \
        "$ROWS" "$N" "$K" "$ROWS" "$B1" "$B2" "$B2" "$K" "$N" "$A1" "$A2" "$A2"
}

gen_cases() {
    mkdir -p "$CASEDIR" || return 1
    local spec ROWS K arm N f
    for spec in "${SHAPES[@]}"; do
        ROWS="${spec%%:*}"; K="${spec##*:}"
        for arm in "${ARMS[@]}"; do
            f="$CASEDIR/${ROWS}x${K}_${arm}.txt"
            : > "$f" || return 1
            for N in "${NS[@]}"; do
                gen_line "$ROWS" "$K" "$N" >> "$f" || return 1
            done
        done
    done
    return 0
}

case "$STAGE" in
    drygen)
        gen_cases || { echo "drygen: cannot write case files in $CASEDIR" >&2; exit 1; }
        for spec in "${SHAPES[@]}"; do
            ROWS="${spec%%:*}"; K="${spec##*:}"
            for arm in "${ARMS[@]}"; do
                echo "$CASEDIR/${ROWS}x${K}_${arm}.txt"
            done
        done
        exit 0
        ;;
    grid) ;;
    *) echo "h1491_grid_arm: unknown stage '$STAGE' (grid|drygen)" >&2; exit 2 ;;
esac

# ------------------------------------------------------------------ grid
cd "$TREE" || exit 1
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1492ngrid"
mkdir -p "$OUT" || exit 1
SUMMARY="$OUT/summary.tsv"
: > "$SUMMARY" || exit 1

# clear every inherited backend knob; pass cache stays at its default (ON)
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\|GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    unset "$_k"
done
unset GGML_SCHED_DEBUG

gen_cases || { echo "grid: cannot write case files in $CASEDIR" >&2; exit 1; }

# BASE env copied verbatim from h1476_q8grid_arm.sh:69-77
BASE=(
    "LD_LIBRARY_PATH=$TREE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "GGML_GAUDI_LAUNCH=hlthunk"
    "GGML_GAUDI_KERNEL_PATH=$TREE/kernels"
    "GGML_GAUDI_REQUIRE_DEVICE=1"
    "GGML_GAUDI_REQUIRE_LUTS=1"
    "GGML_GAUDI_BATCH=1"
    "GGML_GAUDI_CLAIM_TRACE=1"
)

# FAULT token set (phase3 1.1) + MOCK launcher (h1476:139); validated 0 hits
# across all 89 historical h1476_q8grid_r2 logs.
FAULT_RE='tpc_hbw_rresp_err|PMMU|completion STALLED|not completed|Compute error|Segmentation fault|device fault|exceeds LUT cache|MOCK launcher'
# test-backend-ops perf console row (common.cpp print_perf_console):
#   "  MUL_MAT(type=f32,ne=[rows,n,1,1],op_params=[],sources=q8_0[k,rows,1,1],f32[k,n,1,1]):  N runs -  X.XX us/run - ..."
PERF_ROW_RE='^[[:space:]]+MUL_MAT\(type=f32,ne=\[[0-9]+,[0-9]+,1,1\].*: +[0-9]+ runs - +[0-9.]+ us/run'

TOTAL=0
BAD=0
FAULTS=0

run_one() { # run_one <pass> <rows> <k> <arm>
    local P="$1" ROWS="$2" K="$3" ARM="$4"
    local SHAPE="${ROWS}x${K}"
    local TAG="p${P}_${SHAPE}_${ARM}"
    local LOG="$OUT/g_${TAG}.log"
    local CF="$CASEDIR/${SHAPE}_${ARM}.txt"
    local EXTRA=()
    case "$ARM" in
        tpc)   EXTRA=("GGML_GAUDI_Q8_KXN=0") ;;
        strip) EXTRA=("GGML_GAUDI_Q8_KXN=1") ;;
    esac
    local ALLENV=("${BASE[@]}" "${EXTRA[@]}")

    {
        echo "=== h1491 grid pass=$P shape=$SHAPE arm=$ARM $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
        echo "case_file: $CF"
        echo "cmd: ./test-backend-ops perf -b GAUDI0 --test-file $CF"
        for _e in "${ALLENV[@]}"; do echo "  env $_e"; done
        echo "--- BEGIN $TAG ---"
    } > "$LOG" 2>&1

    timeout 600 env "${ALLENV[@]}" ./test-backend-ops perf -b GAUDI0 --test-file "$CF" </dev/null >> "$LOG" 2>&1
    local rc=$?
    echo "--- END $TAG rc=$rc ---" >> "$LOG"
    TOTAL=$(( TOTAL + 1 ))

    # engagement: h1476_q8grid_arm.sh:111-112 exact grep patterns
    local q8_total q8_eng
    q8_total=$(grep -ac 'mme-mulmat seam: Q8 strip' "$LOG")
    q8_eng=$(grep -ac 'mme-mulmat seam: Q8 strip ENGAGED' "$LOG")

    local fault=0 fhit=""
    if grep -aqE "$FAULT_RE" "$LOG"; then
        fault=1
        fhit="$(grep -aE "$FAULT_RE" "$LOG" | head -1 | tr -d '\r' | tr '\t' ' ' | cut -c1-240)"
        FAULTS=$(( FAULTS + 1 ))
        echo "FAULT_HIT pass=$P shape=$SHAPE arm=$ARM sample: $fhit"
    fi

    # perf rows -> "<n> <us>" (n is the 2nd element of the out ne bracket)
    local perf_rows nrows
    perf_rows=$(grep -aE "$PERF_ROW_RE" "$LOG" \
        | sed -E 's/^[[:space:]]+MUL_MAT\(type=f32,ne=\[[0-9]+,([0-9]+),1,1\].*: +([0-9]+) runs - +([0-9.]+) us\/run.*/\1 \3/')
    nrows=$(printf '%s\n' "$perf_rows" | grep -c . || true)

    local N us nseen=0
    for N in "${NS[@]}"; do
        us=$(printf '%s\n' "$perf_rows" | awk -v want="$N" '$1 == want { print $2; exit }')
        if [ -n "$us" ]; then
            nseen=$(( nseen + 1 ))
            printf 'GRIDROW\t%s\t%s\t%s\t%s\t%s\t%s\n' "$P" "$SHAPE" "$ARM" "$N" "$us" "$q8_eng" \
                | tee -a "$SUMMARY"
        else
            echo "MISSING_ROW pass=$P shape=$SHAPE arm=$ARM n=$N rc=$rc rows=$nrows"
        fi
    done

    echo "RUN_DONE pass=$P shape=$SHAPE arm=$ARM rc=$rc rows=$nrows matched=$nseen fault=$fault q8_total=$q8_total q8_eng=$q8_eng log=$LOG"
    if [ "$rc" != 0 ] || [ "$nrows" -lt "${#NS[@]}" ] || [ "$nseen" != "${#NS[@]}" ] || [ "$fault" != 0 ]; then
        BAD=$(( BAD + 1 ))
    fi
}

# pass 1: forward (shape1 tpc, shape1 strip, shape2 tpc, shape2 strip, ...)
for spec in "${SHAPES[@]}"; do
    ROWS="${spec%%:*}"; K="${spec##*:}"
    run_one 1 "$ROWS" "$K" tpc
    run_one 1 "$ROWS" "$K" strip
done
# pass 2: reverse (shape5 strip, shape5 tpc, shape4 strip, shape4 tpc, ...)
for (( _i=${#SHAPES[@]}-1; _i>=0; _i-- )); do
    spec="${SHAPES[$_i]}"
    ROWS="${spec%%:*}"; K="${spec##*:}"
    run_one 2 "$ROWS" "$K" strip
    run_one 2 "$ROWS" "$K" tpc
done

echo "GRID_DONE total=$TOTAL bad=$BAD faults=$FAULTS summary=$SUMMARY"
if [ "$TOTAL" = 24 ] && [ "$BAD" = 0 ] && [ "$FAULTS" = 0 ]; then
    exit 0
fi
exit 1
