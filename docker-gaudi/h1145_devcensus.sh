#!/bin/bash
# h1145 -- the fill's device side: can a BATCH=0 per-op census price the fill's
# 9.46 ms/pass device wait, and does it transfer to the shipped BATCH=1 carrier?
#
# Plan: h1145-fill-device-batch0.md. The BATCH=1 per-op `device` column in the
# perf logger is the *host enqueue* time (h492): on the batch carrier every op's
# device delta is 0 (the device work happens once, at the pass flush), so the
# per-op table only shows host. BATCH=0 (one CS per op) populates the device
# column from the `pass` spans (submit..wait round trip per op). This script
# runs BOTH carriers on the SAME fill (`build_gaudi_h1137`, the profiling tree,
# PERF_LOGGER compiled in) so the per-class SHARES can be compared.
#
# Two arms, TWO 27B loads (one per arm), ONE container. BATCH=0 first (long).
#   arm b0: GGML_GAUDI_BATCH=0  -- per-op CS, device column populated
#   arm b1: GGML_GAUDI_BATCH=1  -- shipped carrier, device column == host enqueue
#
# Each arm is ONE fill: `--no-warmup -r 1`, so the LAUNCH_TIMING summary, the
# PERF_LOGGER tables and the wall all describe exactly one pp16384 fill (the
# 248.4 s reference is one fill, h1084). Cold build caches cost <1 % of a 16K
# fill (h1109: L10 earns 1.08 s of 248), so no-warmup is within the band.
#
# Outputs under $RUN_LOG_PATH/gaudi/ (fetched to run_logs/gaudi/device/):
#   h1145_{b0,b1}.<rev>.log    -- llama-bench + PERF_LOGGER tables + timing summary
#   h1145_smoke.<rev>.log      -- card attestation
#   h1145_devcensus.<rev>.log  -- this script's run log (the tee'd summary)
#
# Usage (host):
#   ./docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir build_gaudi_h1137 -- bash h1145_devcensus.sh
set -u

[ -d /mnt/build_gaudi ] || { echo "h1145: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1

REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1145_devcensus.$REV.log"; : > "$LOG"

M27=models/Qwen3.8-27B-q4.gguf
KPATH=/mnt/build_gaudi/kernels
FAULT_RE='no usable device|segmentation fault|Segmentation|repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|completion STALLED|not completed|abort|terminate called|std::bad_'

stamp() { echo "host: load $(awk '{print $1}' /proc/loadavg)  $(grep MemAvailable /proc/meminfo)"; }
say()   { echo "$@" | tee -a "$LOG"; }

echo "== h1145 fill device census  rev=$REV  nproc=$(nproc)  $(stamp) ==" | tee -a "$LOG"

# ---- preflight: model + card attestation ----------------------------------
[ -f "$M27" ] || { say "  !! model missing: $M27"; exit 3; }
env GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_KERNEL_PATH="$KPATH" \
    LD_LIBRARY_PATH="$KPATH:$KPATH/..:${LD_LIBRARY_PATH:-}" \
    ./gaudi-bringup smoke > "$OUT/h1145_smoke.$REV.log" 2>&1
grep -aqE 'card "HL|card: HL' "$OUT/h1145_smoke.$REV.log" \
    || { say "  !! smoke: no card attestation (see h1145_smoke.$REV.log)"; exit 2; }
say "  smoke OK (card attested)  $(stamp)"

# ---- one arm: <tag> <BATCH> <timeout_s> -----------------------------------
run_arm() {
    local tag="$1" batch="$2" tmo="$3"
    local sl="$OUT/h1145_${tag}.$REV.log"
    : > "$sl"
    say "  [$tag] BATCH=$batch pre $(stamp)"
    env GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_KERNEL_PATH="$KPATH" \
        LD_LIBRARY_PATH="$KPATH:$KPATH/..:${LD_LIBRARY_PATH:-}" \
        GGML_GAUDI_BATCH="$batch" \
        GGML_GAUDI_PERF_LOGGER=1 GGML_GAUDI_PERF_LOGGER_FREQUENCY=250 \
        GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_HOST_CPU_TIMER=1 \
        ./llama-bench -m "$M27" -p 16384 -n 0 -r 1 -ngl 99 -nkvo 1 -lm dio --no-warmup \
        > "$sl" 2>&1 &
    local pid=$! wd rc
    ( sleep "$tmo"; echo "[h1145] TIMEOUT ${tag} after ${tmo}s -- killing" >> "$sl"
      kill -TERM "$pid" 2>/dev/null; sleep 5; kill -KILL "$pid" 2>/dev/null ) &
    wd=$!
    wait "$pid"; rc=$?
    kill "$wd" 2>/dev/null; wait "$wd" 2>/dev/null
    say "  [$tag] rc=$rc post $(stamp)"
    grep -aE 'pp16384|fill_wall_us' "$sl" | tee -a "$LOG"
    grep -aq 'card "HL\|card: HL' "$sl" || say "  !! $tag: NO card attestation in llama-bench log"
    grep -Eq "$FAULT_RE" "$sl" && say "  !! FAULT pattern in $tag log"
    grep -aE 'TIMEOUT' "$sl" >/dev/null && say "  !! $tag hit the timeout"
    return "$rc"
}

# ---- arm 1: BATCH=0 per-op carrier (the long one) -------------------------
run_arm b0 0 2400
# ---- arm 2: BATCH=1 shipped carrier (same fill, the device anchor) --------
run_arm b1 1 1500

say "== h1145 done $(stamp) =="
say "  logs: $OUT/h1145_b0.$REV.log  $OUT/h1145_b1.$REV.log"
