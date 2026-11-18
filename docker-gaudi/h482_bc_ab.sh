#!/usr/bin/env bash
# h482 — the build-skip cache A/B on the 27B Q4_0 tg16, shipped regime.
# Runs the named arms sequentially in ONE container (two 27B loads max —
# the card host has 14 GB RAM). Copies into build_gaudi/ before the run.
#
#   usage: ./h482_bc_ab.sh <off|on> [off|on ...] [timing]
#     off|on   GGML_GAUDI_BUILD_CACHE=0|1   (an arm; repeatable)
#     timing   optional trailing word: GGML_GAUDI_LAUNCH_TIMING=1
set -u

M=${BC_MODEL:-models/Qwen3.8-27B-q4.gguf}
timing=
arms=()
for a in "$@"; do
    case "$a" in
        timing) timing=1 ;;
        off|on) arms+=("$a") ;;
        *) echo "usage: $0 <off|on> [off|on ...] [timing]" >&2; exit 2 ;;
    esac
done
[ ${#arms[@]} -gt 0 ] || { echo "no arm" >&2; exit 2; }

mkdir -p /mnt/run_logs/gaudi
for arm in "${arms[@]}"; do
    if [ "$arm" = on ]; then bc=1; else bc=0; fi
    log=/mnt/run_logs/gaudi/h482_bc_${arm}${timing:+_timing}.log
    echo "== h482 arm=$arm BUILD_CACHE=$bc timing=${timing:-off} $(date -u +%FT%TZ)"
    if [ -n "$timing" ]; then
        env GGML_GAUDI_BUILD_CACHE=$bc GGML_GAUDI_LAUNCH_TIMING=1 \
            ./llama-bench -m "$M" -p 32 -n 16 -ngl 99 -nkvo 1 -r 3 -lm dio 2>&1 | tee "$log"
    else
        env GGML_GAUDI_BUILD_CACHE=$bc \
            ./llama-bench -m "$M" -p 32 -n 16 -ngl 99 -nkvo 1 -r 3 -lm dio 2>&1 | tee "$log"
    fi
    echo "== h482 arm=$arm rc=${PIPESTATUS[0]}"
done
