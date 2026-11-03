#!/bin/bash
# K42 end-to-end: the shipped K2 split-K body vs the rolled one, same binary,
# on the model that actually runs q8_0 prefill (1B Q8_0). No 27B loads.
#
#   ./h43_e2e.sh bench    four llama-bench arms
#   ./h43_e2e.sh det      text hash, K2 vs rolled (must be identical)
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GGML_GAUDI_REQUIRE_DEVICE=1
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
ROLLED=ggml_gemv_q8_0_lanes_splitk4_rolled
LM="-lm dio"
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"

bench() { # tag [ENV=VAL ...] -- args
    local tag="$1"; shift
    local -a envs=()
    while [ "$1" != "--" ]; do envs+=("$1"); shift; done
    shift
    echo "=== $tag ==="
    env "${envs[@]}" ./llama-bench "$@" >"/tmp/h43e_$tag.log" 2>&1 || {
        echo "!! $tag failed"; tail -10 "/tmp/h43e_$tag.log"; return 1; }
    grep -E '\| +(pp[0-9]+|tg[0-9]+) +\| +[0-9]' "/tmp/h43e_$tag.log" | sed 's/^/  /'
    grep -q 'hlthunk launcher: card' "/tmp/h43e_$tag.log" || echo "  !! not on the card"
    cp "/tmp/h43e_$tag.log" "$OUT/h43e_$tag.$REV.log" 2>/dev/null || true
}

case "${1:-bench}" in
bench)
    bench k2_pp32      -- -m $M1 -p 32  -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    bench rolled_pp32  GGML_GAUDI_SPLITK=$ROLLED -- -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    bench k2_pp512     -- -m $M1 -p 512 -n 16 -ngl 99 -nkvo 0 -r 2 $LM
    bench rolled_pp512 GGML_GAUDI_SPLITK=$ROLLED -- -m $M1 -p 512 -n 16 -ngl 99 -nkvo 0 -r 2 $LM
    ;;
det)
    echo "=== determinism: shipped K2 ==="
    env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL=$M1 P1_RUNS=4 P1_TOK=64         ./p1_race.sh -c 512 | grep -E "^run |determinism:"
    echo "=== determinism: rolled ==="
    env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL=$M1 P1_RUNS=4 P1_TOK=64         GGML_GAUDI_SPLITK=$ROLLED ./p1_race.sh -c 512 | grep -E "^run |determinism:"
    ;;
*) echo "unknown arm '$1'"; exit 1 ;;
esac
