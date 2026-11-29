#!/bin/bash
# h1146 -- the ordering carrier's per-launch cost on the 27B interleaved (DIRECT).
#
# Three-arm ladder; the source names it verbatim (gaudi-launch-hlthunk.cpp:2641-2643):
#   shipped - NOSPIN  = the price of the SERIALIZATION (the dependency/spin).
#   NOSPIN  - NOORDER = the price of the CHUNKS (launch + barrier, no dependency).
#   shipped - NOORDER = the total.
#     A shipped : knobs UNSET                 (env_on("0")==ON, so OFF == unset, never =0).
#     B NOSPIN  : GGML_GAUDI_ORDER_NOSPIN=1    (wait_nop kernel; same chunks, no dependency).
#     C NOORDER : GGML_GAUDI_BATCH_NOORDER=1   (no publish/wait chunks at all).
# All arms: 27B Q4_0, -nkvo 1, tg128 -r 3, TPC_PARTS=16, PASS_CACHE=1, d0 (today's
# 73.5 ms / 13.61 t/s token). B/C are incoherent by construction -- a MEASUREMENT,
# never a mode (NOORDER is non-deterministic). A fault names the arm and voids only
# that delta.
#
# ordering_launches/token is recomputed from the submitted-chunk census, NOT h1134's
# borrowed 7,861: g_l10.chunks ("--- L10 census: ... submitted N chunks") counts every
# submitted chunk and is CACHE-INDEPENDENT (a pass-cache hit replays the same list --
# h1134 cacheon and cacheoff both submit 5,595,590). So
#   ordering_launches/token = (chunks_submitted_B - chunks_submitted_C) / tokens,
#   tokens = flushes / 401   (27B = 401 graphs/token).
# per_launch_us = (ms_B - ms_C) * 1000 / ordering_launches/token ;  ms = 1000/tg_t_s.
# serialization_ms = ms_A - ms_B ; launches_ms = ms_B - ms_C ; total_ms = ms_A - ms_C.
#
# ARMS via H1146_ARMS. Run A+B in one container, C in a second (the 14 GB host allows
# ~2 27B loads per container). Set -u only; never abort the whole run on one arm.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1146: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
M27=models/Qwen3.8-27B-q4.gguf
FAULT_RE='upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|no usable device|segmentation|out of memory|MemoryError'
stamp() { echo "host load $(awk '{print $1"/"$2"/"$3}' /proc/loadavg) | $(grep MemAvailable /proc/meminfo | awk '{print $2"kB"}')"; }
ARMS="${H1146_ARMS:-shipped,nospin}"

echo "== h1146 ordering per-launch ladder rev=$REV arms=[$ARMS] =="
echo "  pre-run $(stamp)"
[ -f "$M27" ] || { echo "  !! model missing: $M27" >&2; exit 3; }

for arm in ${ARMS//,/ }; do
    case "$arm" in
        shipped) extra="";                            tag="shipped" ;;
        nospin)  extra="GGML_GAUDI_ORDER_NOSPIN=1";   tag="nospin" ;;
        noorder) extra="GGML_GAUDI_BATCH_NOORDER=1";  tag="noorder" ;;
        *)       echo "  unknown arm '$arm'"; continue ;;
    esac
    log="$OUT/h1146_${tag}_p16.$REV.log"; err="${log%.log}.err"
    echo "  [$tag] pre $(stamp)"
    # shellcheck disable=SC2086
    env GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_TPC_PARTS=16 GGML_GAUDI_LAUNCH_TIMING=1 $extra \
        ./llama-bench -m "$M27" -p 0 -n 128 -r 3 -ngl 99 -nkvo 1 -lm dio -d 0 > "$log" 2> "$err"
    rc=$?
    echo "[h1146 $tag extra='${extra:-UNSET}'] rc=$rc  post $(stamp)"
    grep -aq '\[gaudi-device\] hlthunk launcher: card' "$err" || echo "  !! NO ATTESTATION ($tag)"
    grep -Eq "$FAULT_RE" "$err" && echo "  !! FAULT pattern ($tag)"
    grep -aq 'MOCK launcher' "$err" && echo "  !! MOCK launcher (nothing computed)"
    grep -aE '\| *tg128' "$log" | sed 's/^/   /'
    grep -aE 'wait +[0-9]'    "$err" | tail -1 | sed 's/^/   /'
    grep -a '--- chunks:'     "$err" | tail -1 | sed 's/^/   /'
    grep -a '--- L10 census:' "$err" | tail -1 | sed 's/^/   /'
    grep -a '--- deps:'       "$err" | tail -1 | sed 's/^/   /'
done

echo "== h1146 done =="
echo "  post-run $(stamp)"
