#!/bin/bash
# h1322 lever E2 -- the scal pass's list-layer cache. Build-free; runs INSIDE
# the device container (cwd /mnt/build_gaudi, the only mount with the binaries
# and models). ONE arm per invocation, so every perf process is its own
# container and every model run is one load.
#
#   h1322E_list_cache.sh <arm>
#
# Arms:
#   add        test-backend-ops -b GAUDI0 -o ADD            (the smallest pass)
#   mulmat     test-backend-ops -b GAUDI0 -o MUL_MAT        (cross-engine waits)
#   suite      test-backend-ops -b GAUDI0                   (the whole census)
#   text1b     llama-cli 1B  -c 512 -p France -n 16 -ngl 99 -nkvo -st --temp 0
#   text27b    llama-cli 27B -c 512 -p France -n 16 -ngl 99 -nkvo -st --temp 0
#   det27b     llama-cli 27B -c 512 -p France -n 64 -ngl 99 --temp 0 -kvo -st
#   bench27b   llama-bench 27B -p 512 -n 64 -r 3 -ngl 99 -lm dio
#   bench1b    llama-bench 1B  -p 512 -n 64 -r 3 -ngl 99 -lm dio
#
# The route and the cache are chosen by the HARNESS via --env, not here:
#   PASSON  = GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_PASS=1
#             GGML_GAUDI_SCAL_COPY=1 GGML_GAUDI_SCAL_PASS_ROUTE=vendor
#   cache   = GGML_GAUDI_SCAL_PASS_LIST_CACHE=<budget>
# GGML_GAUDI_TPC_LAUNCH_FORM and the TPC_CMD knobs are NEVER set: under the scal
# pass the vendor launch form (the default) is the only safe one.
#
# This driver does not judge; the caller gates on the fetched log. The header
# line below makes the arm and the two decisive env values recoverable from the
# log itself.
set -u

TREE="${H1322E_TREE:-/mnt/build_gaudi}"
M1="${H1322E_M1:-$TREE/models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf}"
M27="${H1322E_M27:-$TREE/models/Qwen3.8-27B-q4.gguf}"

arm="${1:?usage: h1322E_list_cache.sh <arm>}"
echo "=== h1322E_list_cache arm=$arm tree=$TREE ==="
echo "=== pass=${GGML_GAUDI_SCAL_PASS:-<unset>} cache=${GGML_GAUDI_SCAL_PASS_LIST_CACHE:-<unset>} route=${GGML_GAUDI_SCAL_PASS_ROUTE:-<unset>} form=${GGML_GAUDI_TPC_LAUNCH_FORM:-<unset>} ==="

case "$arm" in
    add)    exec ./test-backend-ops -b GAUDI0 -o ADD ;;
    mulmat) exec ./test-backend-ops -b GAUDI0 -o MUL_MAT ;;
    suite)  exec ./test-backend-ops -b GAUDI0 ;;
    text1b) exec ./llama-cli -m "$M1"  -c 512 -p France -n 16 -ngl 99 -nkvo -st --temp 0 ;;
    text27b) exec ./llama-cli -m "$M27" -c 512 -p France -n 16 -ngl 99 -nkvo -st --temp 0 ;;
    det27b) exec ./llama-cli -m "$M27" -c 512 -p France -n 64 -ngl 99 --temp 0 -kvo -st ;;
    bench27b) exec ./llama-bench -m "$M27" -p 512 -n 64 -r 3 -ngl 99 -lm dio ;;
    bench1b)  exec ./llama-bench -m "$M1"  -p 512 -n 64 -r 3 -ngl 99 -lm dio ;;
    *) echo "h1322E_list_cache: unknown arm '$arm'" >&2; exit 2 ;;
esac
