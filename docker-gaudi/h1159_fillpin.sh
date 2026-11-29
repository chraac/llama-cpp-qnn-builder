#!/bin/bash
# h1159 -- the 16K fill pin, card-armed assertion arm.
#
# Runs INSIDE the gaudi-device container (cwd /mnt/build_gaudi), invoked by
# h1156 (copy this file into build_gaudi/ first: run_device.sh syncs build_gaudi/
# only). It is NOT run by the card-free h1159 session.
#
# One pp16384 fill of the 27B (-nkvo 1, -t 6, the shipped default), with the
# backend host-CPU timer on and h1140's external per-thread sampler attached.
# Pinned targets (docker-gaudi/fill_pins.def, seeded from h1140):
#   * WALL         249.0 s +- 2 %   -- the assertion (the product's number)
#   * THREAD-EQUIV 3.76   +- 5 %   -- the record (how many CPU threads the fill
#                                     kept busy; sanity-gated, never widened)
#   * MAX-BUSY     6      (exact)  -- the record
#   * FILL-CPU     ~939.6 s        -- the record only (single --no-warmup fill;
#                                     the pin's 1879168411 us is a TWO-fill value)
#   * LEADER-R     ~0.561          -- the record only
#
# A cell is asserted only at load(1m) < 1.0. A fill taken at load >= 1.0 is a
# SKIP -- recorded, NEVER asserted as a pass (h1139/h1142: a loaded absolute
# drifts). The wall is derived from the bench pp16384 rate (16384 / t_s), the
# same source the pin was seeded from. Exit: 0 = clean pass or a DECLINED
# (all-skip) run; 1 = a clean cell left its band; 2 = a fault (no card / no
# sampler summary).
set -u
[ -d /mnt/build_gaudi ] || { echo "h1159: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1159_fillpin.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
KPATH=/mnt/build_gaudi/kernels
SAMP=/mnt/build_gaudi/h1140_sampler.py
FAULT_RE='no usable device|segmentation fault|Segmentation|repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|completion STALLED'

# pinned targets (docker-gaudi/fill_pins.def)
WALL_T=249.0; WALL_BAND=2.0
THR_T=3.76;   THR_BAND=5.0
BUSY_T=6

load1() { awk '{print $1}' /proc/loadavg; }
stamp() { echo "host: load $(load1) (5m $(awk '{print $2}' /proc/loadavg) 15m $(awk '{print $3}' /proc/loadavg)) $(grep MemAvailable /proc/meminfo)"; }
wait_clean() { # poll load(1m) every 5 s until < 1.0 (bounded)
    local i=0 max="${1:-24}" l
    while [ "$i" -lt "$max" ]; do
        l=$(load1); awk "BEGIN{exit !($l < 1.0)}" && return 0
        sleep 5; i=$((i+1))
    done
    return 1
}
in_band() { awk -v v="$1" -v t="$2" -v p="$3" 'BEGIN{lo=t*(1-p/100); hi=t*(1+p/100); exit !(v>=lo && v<=hi)}'; }

echo "== h1159 16K fill pin (pp16384, -t 6) rev=$REV nproc=$(nproc) ==" | tee -a "$LOG"
echo "  $(stamp)" | tee -a "$LOG"
echo "  assert wall=$WALL_T +-${WALL_BAND}% ; thread-equiv=$THR_T +-${THR_BAND}% ; busy==$BUSY_T ; a cell at load>=1.0 is SKIP" | tee -a "$LOG"

# ---- preflight -------------------------------------------------------------
[ -f "$M27" ]  || { echo "  !! model missing: $M27"  | tee -a "$LOG"; exit 2; }
[ -f "$SAMP" ] || { echo "  !! sampler missing: $SAMP" | tee -a "$LOG"; exit 2; }
command -v python3 >/dev/null || { echo "  !! python3 missing" | tee -a "$LOG"; exit 2; }

# ---- the one fill ----------------------------------------------------------
LB="$OUT/h1159_fill.$REV.log"
SUM="$OUT/h1159_sampler.$REV.summary.log"
CSV="$OUT/h1159_sampler.$REV.csv"

if wait_clean 24; then preL=$(load1); isclean=1; else preL=$(load1); isclean=0; fi
echo "  [fill] pre load=$preL clean=$isclean  $(stamp)" | tee -a "$LOG"

: > "$LB"
env GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_KERNEL_PATH="$KPATH" \
    GGML_GAUDI_HOST_CPU_TIMER=1 \
    LD_LIBRARY_PATH="$KPATH:$KPATH/..:${LD_LIBRARY_PATH:-}" \
    ./llama-bench -m "$M27" -p 16384 -n 0 -r 1 -ngl 99 -nkvo 1 -lm dio --progress --no-warmup -t 6 \
    > "$LB" 2>&1 &
pid=$!
python3 "$SAMP" "$pid" "$CSV" "$LB" fill > "$SUM" 2>&1 &
spid=$!
( sleep 1200; kill -TERM "$pid" 2>/dev/null; sleep 5; kill -KILL "$pid" 2>/dev/null ) &
wd=$!
wait "$pid"; rc=$?
kill "$wd" 2>/dev/null; wait "$spid" 2>/dev/null
postL=$(load1)
echo "[fill] rc=$rc post load=$postL  $(stamp)" | tee -a "$LOG"
grep -aE 'pp16384|fill_cpu_us' "$LB" | tee -a "$LOG"
echo "---- sampler summary ----" | tee -a "$LOG"
cat "$SUM" 2>/dev/null | tee -a "$LOG"

# ---- attestation -----------------------------------------------------------
if grep -aq 'card "HL225"\|card: HL' "$LB" && ! grep -aq 'MOCK launcher' "$LB"; then
    att=1
else
    att=0
    echo "  FAULT   no hlthunk card attestation in the fill log (mock launcher?)" | tee -a "$LOG"
fi
if grep -Eq "$FAULT_RE" "$LB"; then
    echo "  FAULT   fault pattern in the fill log" | tee -a "$LOG"; att=0
fi
[ "$att" -eq 1 ] || { echo "== h1159 DECISION: FAULT (no card attestation) ==" | tee -a "$LOG"; exit 2; }

# ---- read the numbers ------------------------------------------------------
pp=$(grep -aE 'pp16384' "$LB" | grep -aE '\|' | tail -1 | awk -F'|' '{print $(NF-1)}' | grep -oE '[0-9]+\.[0-9]+' | head -1)
wall=$(awk -v r="${pp:-0}" 'BEGIN{if(r>0)printf "%.1f", 16384/r; else print "0"}')
thr=$(grep -aoE 'thread_equiv_total=[0-9.]+' "$SUM" | tail -1 | cut -d= -f2)
busy=$(grep -aoE 'max_busy_threads\(overall\)=[0-9]+' "$SUM" | tail -1 | cut -d= -f2)
cpu_us=$(grep -aoE 'fill_cpu_us=[0-9]+' "$LB" | tail -1 | cut -d= -f2)
lead=$(grep -aoE 'R=[0-9.]+%' "$SUM" | tail -1 | sed 's/[R=%]//g')
perfill_s=$(awk -v c="${cpu_us:-0}" 'BEGIN{if(c>0)printf "%.1f", c/1e6; else print "0"}')
echo "  wall=${wall}s (pp=$pp t/s)  thread-equiv=${thr:-NONE}  busy=${busy:-NONE}  fill_cpu=${perfill_s}s (single fill)  leader-R=${lead:-NONE}%" | tee -a "$LOG"

# ---- assertions (clean cell only) ------------------------------------------
if [ "$isclean" -ne 1 ]; then
    echo "== h1159 DECISION: DECLINED (fill taken at load ${preL} >= 1.0; recorded, not asserted) ==" | tee -a "$LOG"
    exit 0
fi
fail=0; asserted=0
if awk -v r="${pp:-0}" 'BEGIN{exit !(r>0)}'; then
    asserted=$((asserted+1))
    if in_band "$wall" "$WALL_T" "$WALL_BAND"; then
        echo "  WALL       $wall s  (pinned $WALL_T +-${WALL_BAND}%)  PASS" | tee -a "$LOG"
    else
        echo "  WALL       $wall s  OUTSIDE $WALL_T +-${WALL_BAND}%  FAIL (re-seed via a clean run; do not widen)" | tee -a "$LOG"; fail=1
    fi
else
    echo "  WALL       -- no pp16384 rate parsed  FAIL" | tee -a "$LOG"; fail=1
fi
if [ -n "${thr:-}" ]; then
    asserted=$((asserted+1))
    if in_band "$thr" "$THR_T" "$THR_BAND"; then
        echo "  THREAD-EQ  $thr  (pinned $THR_T +-${THR_BAND}%)  PASS" | tee -a "$LOG"
    else
        echo "  THREAD-EQ  $thr  OUTSIDE $THR_T +-${THR_BAND}%  FAIL (thread count moved; a real input to the wall)" | tee -a "$LOG"; fail=1
    fi
else
    echo "  THREAD-EQ  -- sampler summary has no thread_equiv_total  FAULT" | tee -a "$LOG"; fail=1
fi
if [ "${busy:-}" = "$BUSY_T" ]; then
    echo "  MAX-BUSY   $busy  (pinned $BUSY_T exact)  PASS" | tee -a "$LOG"
else
    echo "  MAX-BUSY   ${busy:-NONE}  != pinned $BUSY_T  FAIL" | tee -a "$LOG"; fail=1
fi

echo "  cells=1 asserted=$asserted" | tee -a "$LOG"
if [ "$fail" -ne 0 ]; then
    echo "== h1159 DECISION: FAIL (a clean fill left its pinned band) ==" | tee -a "$LOG"; exit 1
fi
echo "== h1159 DECISION: PIN CONFIRMED (wall/thread-equiv/busy match the h1140 floor) ==" | tee -a "$LOG"
exit 0
