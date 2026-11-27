#!/bin/bash
# h977 -- the GDN block on the 27B, re-tested with the copy counter (0 builds).
#   stock : llama-cli -v, shipped defaults, Q8_TRACE + LAUNCH_TIMING
#   gdn   : same + GGML_GAUDI_GDN_BLOCK=1
# Prints each arm's d2h copy/size histogram and the L10 census; the verdict is
# the copy count fall (>= 192 for beta/gate + z) and whether the token moves.
set -u
[ -d /mnt/build_gaudi ] || { echo "h977: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
M=models/Qwen3.8-27B-q4.gguf

./gaudi-bringup smoke > "$OUT/h977_smoke.$REV.log" 2>&1
grep -aq 'card: HL' "$OUT/h977_smoke.$REV.log" || { echo "  !! smoke" >&2; exit 2; }

arm() { # tag  extra-env
    local tag="$1"; shift
    local log="$OUT/h977_$tag.$REV.log"
    env GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_LAUNCH_TIMING=1 "$@" \
        ./llama-cli -m "$M" -c 512 -p "Once upon a time there was a machine" -n 4 \
        -ngl 99 -nkvo --ignore-eos --temp 0 -v > "$log" 2>&1 </dev/null
    echo "== $tag rc=$? =="
    echo "  get_tensor total: $(grep -ac 'ggml-gaudi: get_tensor:' "$log")"
    echo "  by size:"
    grep -a 'ggml-gaudi: get_tensor:' "$log" | sed -E 's/.* size ([0-9]+) va.*/\1/' \
        | sort -n | uniq -c | awk '{printf "    %4d x %s\n",$1,$2}' | head -10
    echo "  192B: $(grep -ac 'get_tensor:.* size 192 va' "$log")  24576: $(grep -ac 'get_tensor:.* size 24576 va' "$log")  8192: $(grep -ac 'get_tensor:.* size 8192 va' "$log")"
    grep -a 'L10 census' "$log" | tail -1 | sed -E 's/.*L10 census: /  census: /'
    grep -aE 'MOCK|repack: reading|not completed' "$log" | head -2
}

arm stock
arm gdn GGML_GAUDI_GDN_BLOCK=1
echo "[h977] done"
exit 0
