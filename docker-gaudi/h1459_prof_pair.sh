#!/bin/bash
# h1459 diagnosis only: one profiled pair (new = PASS_CACHE empty, old = 0) on
# the aligned F8 fixture, recording GGML_GAUDI_PROFILE CSVs for the per-row
# copy,h2d latency metric. Runs inside the device container from the profiling
# tree build_gaudi_h1459_prof.
set -u
TREE="${H1459_PROF_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV=h1459_prof
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1459_prof"
mkdir -p "$OUT" || exit 1
MODEL=/mnt/models/h1409_qwen4_lossless_l0_39_f8_aligned.gguf
[ -f "$MODEL" ] || { echo "h1459_prof: model missing $MODEL" >&2; exit 1; }
perf_n=$(grep -ao 'PERF_LOGGER' ./libggml-gaudi.so 2>/dev/null | wc -l | tr -d ' \r\n')
[ "${perf_n:-0}" -gt 0 ] || { echo "h1459_prof: not a profiling tree" >&2; exit 1; }

UNSET_ARGS=(-u GGML_SCHED_DEBUG)
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\|GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    UNSET_ARGS+=(-u "$_k")
    unset "$_k"
done

for arm in new old; do
    if [ "$arm" = new ]; then PC_ENV=("GGML_GAUDI_PASS_CACHE="); else PC_ENV=("GGML_GAUDI_PASS_CACHE=0"); fi
    log="$OUT/h1459_prof_${arm}.${REV}.log"
    csv="$OUT/h1459_prof_${arm}.${REV}.csv"
    rm -f "$log" "$csv"
    GENV=(
        "LD_LIBRARY_PATH=${TREE}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        "GGML_GAUDI_LAUNCH=hlthunk"
        "GGML_GAUDI_KERNEL_PATH=${TREE}/kernels"
        "GGML_GAUDI_REQUIRE_DEVICE=1"
        "GGML_GAUDI_REQUIRE_LUTS=1"
        "GGML_GAUDI_SET_ROWS_STRIDED=1"
        "GGML_GAUDI_WEIGHT_ON_DEVICE=1"
        "GGML_GAUDI_LAUNCH_TIMING=1"
        "GGML_GAUDI_PROFILE=$csv"
        "${PC_ENV[@]}"
    )
    {
        echo "=== h1459 prof diagnosis arm=$arm @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary_md5: $(md5sum ./llama-bench ./libggml-gaudi.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
        echo "lib_perf_logger_strings: $perf_n"
        echo "cmd: ./llama-bench -m $MODEL -p 0 -n 32 -r 1 -ngl 99 -nkvo 0 -lm mmap -v"
        echo "env: ${GENV[*]}"
        echo "--- BEGIN $arm ---"
    } > "$log" 2>&1
    timeout 1200 env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${GENV[@]}" \
        ./llama-bench -m "$MODEL" -p 0 -n 32 -r 1 -ngl 99 -nkvo 0 -lm mmap -v </dev/null >>"$log" 2>&1
    rc=$?
    echo "--- END $arm rc=$rc ---" >>"$log"
    echo "arm=$arm rc=$rc log=$log csv=$csv size=$(wc -c <"$csv" 2>/dev/null || echo 0)"
done
