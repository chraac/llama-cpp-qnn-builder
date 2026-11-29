#!/bin/bash
# h1150 -- does raising llama-bench n_threads cut the 16K fill wall?
#
# A -t ladder on the h1140 island probe. Every arm is the h1140 arm1 recipe
# (llama-bench warmup + one rep, GGML_GAUDI_HOST_CPU_TIMER=1) with the SAME
# h1140_sampler.py; only -t changes. Two arms per container (the host's 2x27B
# load budget):
#   A:  -t 2  then  -t 6   (t6 = the default control)
#   B:  -t 8  then  -t 12  (HT / over-subscribe arms)
#
# ---- item 0: the Amdahl pre-card gate (card-free, evaluated before the slot) --
# Two-endpoint model T(n)=W_serial+W_parallel/n from h1140 (a478efd44):
#   T(6)=249.0 s, T(1)=842.8 s
#   W_parallel*(1-1/6)=842.8-249.0=593.8  =>  W_parallel=712.56 s
#   W_serial = 842.8-712.56 = 130.24 s   (< 249 s => model consistent, no R-share fallback)
#   T(8)=130.24+712.56/8 = 219.3 s ;  T(12)=130.24+712.56/12 = 189.6 s
#   T(12)/T(6) = 189.6/249.0 = 0.762  (< 0.90 => PROCEED, >10% obtainable)
#   T(8)/T(6)  = 219.3/249.0 = 0.881  (~12% at -t8)
# GATE: PROCEED.  (Caveat: h1140 -t1 arm used --no-warmup, so the serial fraction
# is model-derived, not measured on a warm curve; the ladder is the test.)
#
# Budget: 2 x 27B loads per container (one per arm). Never stack a third.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1150: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1150.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
KPATH=/mnt/build_gaudi/kernels
SAMP=/mnt/build_gaudi/h1140_sampler.py
FAULT_RE='no usable device|segmentation fault|Segmentation|repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|completion STALLED'

ARM="${1:-A}"

load1() { awk '{print $1}' /proc/loadavg; }
stamp() { echo "host: load $(load1) (5m $(awk '{print $2}' /proc/loadavg) 15m $(awk '{print $3}' /proc/loadavg)) $(grep MemAvailable /proc/meminfo)"; }

echo "== h1150 threads ladder  arm=$ARM  rev=$REV  nproc=$(nproc) ==" | tee -a "$LOG"
echo "  $(stamp)" | tee -a "$LOG"

# ---- preflight -------------------------------------------------------------
[ -f "$M27" ] || { echo "  !! model missing: $M27" | tee -a "$LOG"; exit 3; }
[ -f "$SAMP" ] || { echo "  !! sampler missing: $SAMP" | tee -a "$LOG"; exit 4; }
command -v python3 >/dev/null || { echo "  !! python3 missing" | tee -a "$LOG"; exit 4; }
env GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_KERNEL_PATH="$KPATH" \
    LD_LIBRARY_PATH="$KPATH:$KPATH/..:${LD_LIBRARY_PATH:-}" \
    ./gaudi-bringup smoke > "$OUT/h1150_smoke.$REV.log" 2>&1
grep -aqE 'card: HL|card "HL' "$OUT/h1150_smoke.$REV.log" || { echo "  !! smoke: no card attestation (see h1150_smoke.$REV.log)" | tee -a "$LOG"; exit 2; }
echo "  smoke OK (card attested)  $(stamp)" | tee -a "$LOG"

# ---- one arm ---------------------------------------------------------------
# run_arm <tag:tN> <timeout_s> <llama-bench args...>
run_arm() {
    local tag="$1" tmo="$2"; shift 2
    local sl="$OUT/h1150_${tag}.$REV.log"
    local csv="$OUT/h1150_sampler.$REV.${tag}.csv"
    local sum="$OUT/h1150_summary.$REV.${tag}.log"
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
    # Redirect the watchdog's fds to /dev/null: if the kill below orphans its
    # `sleep`, the orphan must NOT inherit the tee pipe's write end or `tee`
    # never sees EOF and the device container hangs Up after the arm finishes.
    ( sleep "$tmo"; kill -TERM "$pid" 2>/dev/null; sleep 5; kill -KILL "$pid" 2>/dev/null ) >/dev/null 2>&1 &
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

arm_present() { grep -aq 'prompt run' "$OUT/h1150_$1.$REV.log"; }

# retry once through the FW-reload window on a no-usable-device fault
try_arm() { # try_arm <tag> <timeout> <t> <extra...>
    local tag="$1" tmo="$2" t="$3"; shift 3
    run_arm "$tag" "$tmo" -m "$M27" -p 16384 -n 0 -r 1 -ngl 99 -nkvo 1 -lm dio --progress -t "$t" "$@"
    if ! arm_present "$tag" && grep -qa 'no usable device' "$OUT/h1150_$tag.$REV.log"; then
        echo "  $tag fault (no usable device) -- waiting 60 s for the FW-reload window, retry once" | tee -a "$LOG"
        sleep 60
        run_arm "$tag" "$tmo" -m "$M27" -p 16384 -n 0 -r 1 -ngl 99 -nkvo 1 -lm dio --progress -t "$t" "$@"
    fi
}

case "$ARM" in
    A)
        try_arm t2 2400 2
        try_arm t6 1500 6
        ;;
    B)
        try_arm t8 1500 8
        try_arm t12 1500 12
        ;;
    *)
        echo "h1150: unknown arm '$ARM' (A|-t2,-t6  B|-t8,-t12)" | tee -a "$LOG"; exit 1 ;;
esac

echo "== h1150 done arm=$ARM  $(stamp) ==" | tee -a "$LOG"
echo "  summaries under $OUT/h1150_summary.$REV.*, csv $OUT/h1150_sampler.$REV.*.csv" | tee -a "$LOG"
