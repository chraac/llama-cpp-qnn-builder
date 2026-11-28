#!/bin/bash
# h1046 -- the 1B drift: stamp every cell with the host state and look for a
# correlation. h1036 measured the SIZE (A/A 0.70 %, cross-container 1.2 %, the
# cell 3.6 % below its 370f87fb7 reference with nothing shipped); this looks
# for a CAUSE.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1046: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1046.$REV.log"; : > "$LOG"
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device'

stamp() { # tag -- the host state beside the cell
    local gov load mem cid
    gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo "not-readable")
    load=$(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null || echo "?")
    mem=$(awk '/MemAvailable/{print $2}' /proc/meminfo 2>/dev/null || echo "?")
    cid=$(hostname 2>/dev/null || echo "?")
    echo "  [stamp $1] governor=$gov nproc=$(nproc 2>/dev/null) load=$load MemAvailKB=$mem" | tee -a "$LOG"
}

cell() { # tag
    local tag=$1
    local log="$OUT/h1046_${tag}.$REV.log" err="$OUT/h1046_${tag}.$REV.err"
    stamp "$tag"
    env GGML_GAUDI_LAUNCH_TIMING=1 \
        ./llama-bench -m "$M1" -p 0 -n 128 -r 3 -ngl 99 -nkvo 1 -lm dio \
        > "$log" 2> "$err"
    echo "[$tag] rc=$?  $(grep -a tg128 "$log" | grep -oE '[0-9]+\.[0-9]+ ± [0-9.]+' | head -1)" | tee -a "$LOG"
    grep -Eq "$FAULT_RE" "$err" && echo "  !! FAULT in $tag" | tee -a "$LOG"
    grep -a 'L10 census' "$err" | tail -1 | sed 's/^/  /' | tee -a "$LOG"
    stamp "$tag-end"
}

echo "== h1046 drift rev=$REV ==" | tee -a "$LOG"
./gaudi-bringup smoke > "$OUT/h1046_smoke.$REV.log" 2>&1
grep -aq 'card: HL' "$OUT/h1046_smoke.$REV.log" || { echo "  !! smoke" | tee -a "$LOG"; exit 2; }
echo "  smoke OK" | tee -a "$LOG"

cell idle1
# a deliberate CPU load: 4 spinners for the duration of one cell
PIDS=""
for i in 1 2 3 4; do (while :; do :; done) & PIDS="$PIDS $!"; done
cell loaded
for p in $PIDS; do kill "$p" 2>/dev/null; done
wait 2>/dev/null
cell idle2
cell idle3

echo "== h1046 done ==" | tee -a "$LOG"
