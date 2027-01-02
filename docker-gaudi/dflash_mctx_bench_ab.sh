#!/bin/bash
# Runs inside container at /mnt/build_gaudi — paired single-context llama-bench ABBA
set -uo pipefail
cd /mnt/build_gaudi || exit 2

for v in $(env | cut -d= -f1); do
    case "$v" in GGML_GAUDI_*|GAUDI_*) unset "$v" ;; esac
done
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GGML_GAUDI_REQUIRE_DEVICE=1
export GGML_GAUDI_REQUIRE_LUTS=1
export GGML_GAUDI_BATCH=1
export GGML_GAUDI_ATTN_PREFILL=1
export GGML_GAUDI_Q8_KXN=0

OUTD=/mnt/run_logs/gaudi/mctx_bench_ab
mkdir -p "$OUTD"
M=models/Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf

echo "PATCHED_LDD: $(LD_LIBRARY_PATH=/mnt/build_gaudi ldd ./llama-bench | grep libggml-gaudi.so.1)" > "$OUTD/ldd.txt"
echo "PREPATCH_LDD: $(LD_LIBRARY_PATH=/mnt/build_gaudi/prepatch_lib:/mnt/build_gaudi ldd ./llama-bench | grep libggml-gaudi.so.1)" >> "$OUTD/ldd.txt"
md5sum ./libggml-gaudi.so.1.3.0 ./prepatch_lib/libggml-gaudi.so.1.3.0 >> "$OUTD/ldd.txt"
cat "$OUTD/ldd.txt"

run_one() {
    local tag="$1" which="$2" lp
    if [ "$which" = "patched" ]; then
        lp="/mnt/build_gaudi"
    else
        lp="/mnt/build_gaudi/prepatch_lib:/mnt/build_gaudi"
    fi
    env LD_LIBRARY_PATH="$lp" ./llama-bench -m "$M" -ngl 99 -p 512 -n 64 -r 2 -lm dio \
        > "$OUTD/$tag.log" 2>&1
    local r=$?
    echo "BENCH_RC tag=$tag which=$which rc=$r"
    awk '!/\[gaudi-knobs\]/' "$OUTD/$tag.log" | grep -E "pp512|tg64|hlthunk launcher:|batch-closer|L10 pass cache"
    return "$r"
}

rc=0
run_one ab_p1 patched || rc=1
run_one ab_r1 pre || rc=1
run_one ab_r2 pre || rc=1
run_one ab_p2 patched || rc=1
echo "MCTX_BENCH_AB_RC=$rc"
exit "$rc"
