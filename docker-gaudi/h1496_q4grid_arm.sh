#!/bin/bash
# h1496 Q4_0 per-op grid: 6 shapes x 8 Ns (2 3 4 8 16 32 64 128) x 2 arms:
#   tpc    Q4_0 weight, Q4_KXN=0 (Q4_F16_COPY=0, Q4_F16_TPC=1 -> pure TPC Q4_0 GEMV)
#   strip  Q4_0 weight, Q4_KXN=1 (forced Q4 strip; Q4_F16_COPY=0, Q4_F16_TPC=1)
# Both arms also Q8_KXN=0 so the Q8 strip never claims. 6 shapes x 2 arms = 12
# test files (8 case lines each), 2 passes = 24 fresh test-backend-ops perf procs.
#
# Runs INSIDE device container, cwd /mnt/build_gaudi.
# usage: bash h1496_q4grid_arm.sh <grid|drygen>
#   drygen: writes 12 case files into ${GAUDI_H1496_CASE_DIR:-/tmp/h1496q4_cases}, no device.
# Raw logs:     $RUN_LOG_PATH/gaudi/h1496q4grid/g_p<P>_<ROWS>x<K>_<arm>.log
# Summary rows: .../summary.tsv
#   GRIDROW <pass> <shape> <arm> <n> <us_run> <q4_eng_log_total>
set -u

STAGE="${1:?usage: h1496_q4grid_arm.sh <grid|drygen>}"
SHAPES=("17408:5120" "5120:17408" "6144:5120" "5120:12288" "5120:10240" "5120:6144")
NS=(2 3 4 8 16 32 64 128)
ARMS=(tpc strip)
CASEDIR="${GAUDI_H1496_CASE_DIR:-/tmp/h1496q4_cases}"
TREE="${H1491_TREE:-/mnt/build_gaudi}"

gen_line() { # gen_line <rows> <k> <n> ; Q4_0 type 2, block 18 B per 32 weights
    local ROWS="$1" K="$2" N="$3"
    local B0=18
    local B1=$(( (K / 32) * 18 ))
    local B2=$(( ROWS * B1 ))
    local A1=$(( 4 * K ))
    local A2=$(( 4 * K * N ))
    printf '28 0 %s %s 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 2 %s %s 1 1 18 %s %s %s 0 %s %s 1 1 4 %s %s %s -\n' \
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
    *) echo "h1496_q4grid_arm: unknown stage '$STAGE' (grid|drygen)" >&2; exit 2 ;;
esac

cd "$TREE" || exit 1
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1496q4grid"
mkdir -p "$OUT" || exit 1
SUMMARY="$OUT/summary.tsv"
: > "$SUMMARY" || exit 1

for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\|GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    unset "$_k"
done
unset GGML_SCHED_DEBUG

gen_cases || { echo "grid: cannot write case files in $CASEDIR" >&2; exit 1; }

BASE=(
    "LD_LIBRARY_PATH=$TREE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "GGML_GAUDI_LAUNCH=hlthunk"
    "GGML_GAUDI_KERNEL_PATH=$TREE/kernels"
    "GGML_GAUDI_REQUIRE_DEVICE=1"
    "GGML_GAUDI_REQUIRE_LUTS=1"
    "GGML_GAUDI_BATCH=1"
    "GGML_GAUDI_CLAIM_TRACE=1"
    "GGML_GAUDI_Q8_KXN=0"
    "GGML_GAUDI_Q4_F16_COPY=0"
    "GGML_GAUDI_Q4_F16_TPC=1"
)

FAULT_RE='tpc_hbw_rresp_err|PMMU|completion STALLED|not completed|Compute error|Segmentation fault|device fault|exceeds LUT cache|MOCK launcher|no usable device'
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
        tpc)   EXTRA=("GGML_GAUDI_Q4_KXN=0") ;;
        strip) EXTRA=("GGML_GAUDI_Q4_KXN=1") ;;
    esac
    local ALLENV=("${BASE[@]}" "${EXTRA[@]}")

    {
        echo "=== h1496 q4grid pass=$P shape=$SHAPE arm=$ARM $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
        echo "lib_md5: $(md5sum ./libggml-gaudi.so | awk '{print $1}')"
        echo "q4_deq_obj_md5: $(md5sum ./kernels/dequant_q4_0_f16_blk128_gaudi2.o | awk '{print $1}')"
        echo "case_file: $CF"
        echo "cmd: ./test-backend-ops perf -b GAUDI0 --test-file $CF"
        for _e in "${ALLENV[@]}"; do echo "  env $_e"; done
        echo "--- BEGIN $TAG ---"
    } > "$LOG" 2>&1

    timeout 600 env "${ALLENV[@]}" ./test-backend-ops perf -b GAUDI0 --test-file "$CF" </dev/null >> "$LOG" 2>&1
    local rc=$?
    echo "--- END $TAG rc=$rc ---" >> "$LOG"
    TOTAL=$(( TOTAL + 1 ))

    local q4_eng q4_ref q4_rsn
    q4_eng=$(grep -ac 'mme-mulmat seam: strip ENGAGED' "$LOG" || true)
    q4_ref=$(grep -ac 'mme-mulmat seam: strip claim refused' "$LOG" || true)
    q4_rsn="$(grep -a 'mme-mulmat seam: strip claim refused' "$LOG" 2>/dev/null \
        | sed -E 's/.*refused [^ ]+ \(([^)]*)\).*/\1/' | sort | uniq -c \
        | sed 's/^ *//' | tr '\n' ';' | tr '\t\r' '  ' || true)"

    local fault=0 fhit=""
    if grep -aqE "$FAULT_RE" "$LOG"; then
        fault=1
        fhit="$(grep -aE "$FAULT_RE" "$LOG" | head -1 | tr -d '\r' | tr '\t' ' ' | cut -c1-240)"
        FAULTS=$(( FAULTS + 1 ))
        echo "FAULT_HIT pass=$P shape=$SHAPE arm=$ARM sample: $fhit"
    fi

    local perf_rows nrows
    perf_rows=$(grep -aE "$PERF_ROW_RE" "$LOG" \
        | sed -E 's/^[[:space:]]+MUL_MAT\(type=f32,ne=\[[0-9]+,([0-9]+),1,1\].*: +([0-9]+) runs - +([0-9.]+) us\/run.*/\1 \3/')
    nrows=$(printf '%s\n' "$perf_rows" | grep -c . || true)

    local N us nseen=0
    for N in "${NS[@]}"; do
        us=$(printf '%s\n' "$perf_rows" | awk -v want="$N" '$1 == want { print $2; exit }')
        if [ -n "$us" ]; then
            nseen=$(( nseen + 1 ))
            printf 'GRIDROW\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$P" "$SHAPE" "$ARM" "$N" "$us" "$q4_eng" "$q4_ref" "$q4_rsn" \
                | tee -a "$SUMMARY"
        else
            echo "MISSING_ROW pass=$P shape=$SHAPE arm=$ARM n=$N rc=$rc rows=$nrows"
        fi
    done

    echo "RUN_DONE pass=$P shape=$SHAPE arm=$ARM rc=$rc rows=$nrows matched=$nseen fault=$fault q4_eng=$q4_eng q4_ref=$q4_ref log=$LOG rsn=$q4_rsn"
    if [ "$rc" != 0 ] || [ "$nrows" -lt "${#NS[@]}" ] || [ "$nseen" != "${#NS[@]}" ] || [ "$fault" != 0 ]; then
        BAD=$(( BAD + 1 ))
    fi
}

for spec in "${SHAPES[@]}"; do
    ROWS="${spec%%:*}"; K="${spec##*:}"
    run_one 1 "$ROWS" "$K" tpc
    run_one 1 "$ROWS" "$K" strip
done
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
