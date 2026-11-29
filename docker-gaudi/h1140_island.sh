#!/bin/bash
# h1140 -- is the 16K fill's CPU island on the critical path?
#
# Runs INSIDE the device container (cwd /mnt/build_gaudi). For each of TWO
# llama-bench pp16384 fills it starts an external per-thread sampler
# (h1140_sampler.py, a companion file shipped in build_gaudi/) and, from the
# sample CSV, reports the leader thread's R (running the CPU island) vs D/S
# (blocked in hlthunk_wait_for_cs) wall share, the peak simultaneous busy-thread
# count, and the sampler's CPU integral vs the backend timer's fill_cpu_us.
#
# Arm 1: the shipped recipe (warmup + one rep), GGML_GAUDI_HOST_CPU_TIMER=1.
# Arm 2: the same fill with the CPU backend threads forced to 1 (-t 1
#        --no-warmup) -- the causal test: a flat wall = island hidden
#        (device-bound); a wall grown toward the serialised island = island on
#        the critical path (CPU-bound).
#
# Budget: 2 x 27B loads, one container. Do NOT add a third.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1140: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1140.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
KPATH=/mnt/build_gaudi/kernels
SAMP=/mnt/build_gaudi/h1140_sampler.py
FAULT_RE='no usable device|segmentation fault|Segmentation|repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|completion STALLED'

load1() { awk '{print $1}' /proc/loadavg; }
stamp() { echo "host: load $(load1) (5m $(awk '{print $2}' /proc/loadavg) 15m $(awk '{print $3}' /proc/loadavg)) $(grep MemAvailable /proc/meminfo)"; }

echo "== h1140 island critical path  rev=$REV  nproc=$(nproc) ==" | tee -a "$LOG"
echo "  $(stamp)" | tee -a "$LOG"

# ---- preflight -------------------------------------------------------------
[ -f "$M27" ] || { echo "  !! model missing: $M27" | tee -a "$LOG"; exit 3; }
[ -f "$SAMP" ] || { echo "  !! sampler missing: $SAMP" | tee -a "$LOG"; exit 4; }
command -v python3 >/dev/null || { echo "  !! python3 missing" | tee -a "$LOG"; exit 4; }
env GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_KERNEL_PATH="$KPATH" \
    LD_LIBRARY_PATH="$KPATH:$KPATH/..:${LD_LIBRARY_PATH:-}" \
    ./gaudi-bringup smoke > "$OUT/h1140_smoke.$REV.log" 2>&1
grep -aqE 'card: HL|card "HL' "$OUT/h1140_smoke.$REV.log" || { echo "  !! smoke: no card attestation (see h1140_smoke.$REV.log)" | tee -a "$LOG"; exit 2; }
echo "  smoke OK (card attested)  $(stamp)" | tee -a "$LOG"

# ---- one arm ---------------------------------------------------------------
# run_arm <tag> <timeout_s> <llama-bench args...>
run_arm() {
    local tag="$1" tmo="$2"; shift 2
    local sl="$OUT/h1140_${tag}.$REV.log"
    local csv="$OUT/h1140_sampler.$REV.${tag}.csv"
    local sum="$OUT/h1140_summary.$REV.${tag}.log"
    local wd pid spid rc=0
    : > "$sl"
    echo "  [$tag] pre  $(stamp)" | tee -a "$LOG"
    env GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_KERNEL_PATH="$KPATH" \
        GGML_GAUDI_HOST_CPU_TIMER=1 \
        LD_LIBRARY_PATH="$KPATH:$KPATH/..:${LD_LIBRARY_PATH:-}" \
        ./llama-bench "$@" > "$sl" 2>&1 &
    pid=$!
    python3 "$SAMP" "$pid" "$csv" "$sl" "$tag" > "$sum" 2>&1 &
    spid=$!
    ( sleep "$tmo"; kill -TERM "$pid" 2>/dev/null; sleep 5; kill -KILL "$pid" 2>/dev/null ) &
    wd=$!
    wait "$pid"; rc=$?
    kill "$wd" 2>/dev/null
    wait "$spid" 2>/dev/null
    echo "[$tag] rc=$rc  post $(stamp)" | tee -a "$LOG"
    grep -aE 'pp16384|fill_cpu_us' "$sl" | tee -a "$LOG"
    if grep -Eq "$FAULT_RE" "$sl"; then echo "  !! FAULT pattern in $tag log" | tee -a "$LOG"; fi
    if ! grep -aq 'card "HL\|card: HL' "$sl"; then echo "  !! $tag: NO hlthunk card attestation in llama-bench log (mock launcher?)" | tee -a "$LOG"; fi
    echo "---- sampler summary $tag ----" | tee -a "$LOG"
    cat "$sum" 2>/dev/null | tee -a "$LOG"
    return "$rc"
}

arm_present() { grep -aq 'prompt run' "$OUT/h1140_$1.$REV.log"; }

# ---- arm 1: shipped recipe (warmup + 1 rep) --------------------------------
run_arm arm1 1200 -m "$M27" -p 16384 -n 0 -r 1 -ngl 99 -nkvo 1 -lm dio --progress
if ! arm_present arm1 && grep -qa 'no usable device' "$OUT/h1140_arm1.$REV.log"; then
    echo "  arm1 fault (no usable device) -- waiting 60 s for the FW-reload window, retry once" | tee -a "$LOG"
    sleep 60
    run_arm arm1 1200 -m "$M27" -p 16384 -n 0 -r 1 -ngl 99 -nkvo 1 -lm dio --progress
fi

# ---- arm 2: threads forced to 1, single fill (cold) ------------------------
run_arm arm2 1500 -m "$M27" -p 16384 -n 0 -r 1 -ngl 99 -nkvo 1 -lm dio --progress -t 1 --no-warmup
if ! arm_present arm2 && grep -qa 'no usable device' "$OUT/h1140_arm2.$REV.log"; then
    echo "  arm2 fault (no usable device) -- waiting 60 s, retry once" | tee -a "$LOG"
    sleep 60
    run_arm arm2 1500 -m "$M27" -p 16384 -n 0 -r 1 -ngl 99 -nkvo 1 -lm dio --progress -t 1 --no-warmup
fi

echo "== h1140 done  $(stamp) ==" | tee -a "$LOG"
echo "  summaries under $OUT/h1140_summary.$REV.*, csv $OUT/h1140_sampler.$REV.*.csv" | tee -a "$LOG"
