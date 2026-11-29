#!/bin/bash
# h1142 -- the 1B gate re-pin, card-armed confirming run + assertion.
#
# Runs INSIDE the gaudi-device container (cwd /mnt/build_gaudi), invoked as:
#   ./docker-gaudi/run_device.sh --host chraac@192.168.1.115 -- ./h1142_repin.sh
# (copy this file into build_gaudi/ first: run_device.sh syncs build_gaudi/ only).
#
# Four cells: Q8/Q4 x -d 0/-d 512, llama-bench -p 0 -n 128 -r 5 -ngl 99
# -nkvo 1 -lm dio. The 1B d0 ABSOLUTE is load-clamped (h1132/h1139), so:
#   * each cell waits (bounded) for load(1m) < 1.0 and is stamped pre/post;
#   * a cell taken at load >= 1.0 is a SKIP -- recorded, but NEVER asserted as
#     a pass (h1139's rule; the plan's second falsifier: SKIP != PASS);
#   * the ASSERTION is the Q4/Q8 d0 RATIO (0.916 +- 0.70%) plus the Q8 d512
#     value (67.63 +- 0.70%, load-insensitive). The d0 absolutes are recorded
#     against docker-gaudi/1b_pins.def but not failed on.
#
# Exit: 0 = every assertable (clean) cell passed; 1 = a clean cell left its
# band; a SKIP-only or all-skip run still exits 0 but is marked DECLINED, never
# PASS. Attestation: each cell's log must carry the hlthunk HL225 line and no
# MOCK -- a cell without it is a fault, not a pass.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1142: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1142_repin.$REV.log"; : > "$LOG"
M1Q8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1Q4=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf

# pinned targets (docker-gaudi/1b_pins.def)
RATIO_T=0.916;  RATIO_BAND=0.70
Q8D512_T=67.63; D512_BAND=0.70

load1() { awk '{print $1}' /proc/loadavg; }
stamp() { echo "host: load $(load1) (5m $(awk '{print $2}' /proc/loadavg) 15m $(awk '{print $3}' /proc/loadavg))  $(grep MemAvailable /proc/meminfo)"; }
# wait_clean <max_iterations> -- poll load(1m) every 5 s until < 1.0
wait_clean() {
    local i=0 max="${1:-24}" l
    while [ "$i" -lt "$max" ]; do
        l=$(load1); awk "BEGIN{exit !($l < 1.0)}" && return 0
        sleep 5; i=$((i+1))
    done
    return 1
}
# cell_value <logfile> -- the t/s from the single tg128 row (value before +-)
cell_value() { grep -aE 'tg128' "$1" | tail -1 | awk -F'|' '{print $(NF-1)}' | grep -oE '[0-9]+\.[0-9]+' | head -1; }

echo "== h1142 1B gate re-pin (Q8/Q4 x d0/d512) rev=$REV ==" | tee -a "$LOG"
echo "  $(stamp)" | tee -a "$LOG"
echo "  assertion: Q4/Q8 d0 ratio = $RATIO_T +- ${RATIO_BAND}% ; Q8 d512 = $Q8D512_T +- ${D512_BAND}% ; a cell at load>=1.0 is SKIP" | tee -a "$LOG"

declare -A VAL=() CLEAN=() ATTEST=()
for cell in q8:0 q4:0 q8:512 q4:512; do
    tag=${cell%%:*}; d=${cell##*:}
    if [ "$tag" = q8 ]; then M="$M1Q8"; else M="$M1Q4"; fi
    LB="$OUT/h1142_1b_${tag}_d${d}.$REV.log"
    # bounded wait for a clean host, then stamp the pre-load actually achieved
    if wait_clean 24; then preL=$(load1); isclean=1
    else preL=$(load1); isclean=0; fi
    echo "  [1b $tag d$d] pre  load=$preL clean=$isclean  $(stamp)" | tee -a "$LOG"
    # run for a record in every case (cheap); a non-clean cell is recorded, not asserted
    env GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M" -p 0 -n 128 -r 5 -ngl 99 -nkvo 1 -lm dio -d "$d" \
        > "$LB" 2>&1
    rc=$?
    postL=$(load1)
    v=$(cell_value "$LB")
    # attestation: the hlthunk HL225 line, and never a MOCK launcher
    if grep -aq 'hlthunk launcher: card "HL225"' "$LB" && ! grep -aq 'MOCK launcher' "$LB"; then
        att=1
    else
        att=0
    fi
    VAL[$cell]="${v:-}"; CLEAN[$cell]=$isclean; ATTEST[$cell]=$att
    state="PASS-eligible"; [ "$isclean" -eq 1 ] || state="SKIP (load>=1.0)"
    [ "$att" -eq 1 ] || state="FAULT (no hlthunk HL225 / MOCK launcher)"
    echo "[1b $tag d$d] rc=$rc value=${v:-NONE} post-load=$postL attest=$att  $state" | tee -a "$LOG"
    grep -aE 'tg128' "$LB" | sed 's/^/   /' | tee -a "$LOG"
done

# ---- assertions on the CLEAN cells only --------------------------------------
fail=0; asserted=0; skipped=0
for c in q8:0 q4:0 q8:512 q4:512; do
    [ "${ATTEST[$c]:-0}" -eq 1 ] || { echo "  FAULT  $c: no card attestation" | tee -a "$LOG"; fail=1; }
    [ "${CLEAN[$c]:-0}" -eq 1 ] || skipped=$((skipped+1))
done

# ratio -- only if BOTH d0 cells are clean
if [ "${CLEAN[q8:0]:-0}" -eq 1 ] && [ "${CLEAN[q4:0]:-0}" -eq 1 ] \
   && [ -n "${VAL[q8:0]:-}" ] && [ -n "${VAL[q4:0]:-}" ]; then
    r=$(awk -v a="${VAL[q4:0]}" -v b="${VAL[q8:0]}" 'BEGIN{printf "%.4f", a/b}')
    lo=$(awk -v t="$RATIO_T" -v p="$RATIO_BAND" 'BEGIN{printf "%.4f", t*(1-p/100)}')
    hi=$(awk -v t="$RATIO_T" -v p="$RATIO_BAND" 'BEGIN{printf "%.4f", t*(1+p/100)}')
    asserted=$((asserted+1))
    if awk -v r="$r" -v lo="$lo" -v hi="$hi" 'BEGIN{exit !(r>=lo && r<=hi)}'; then
        echo "  RATIO  Q4/Q8 d0 = $r  (pinned $RATIO_T, band ${RATIO_BAND}%: $lo..$hi)  PASS" | tee -a "$LOG"
    else
        echo "  RATIO  Q4/Q8 d0 = $r  OUTSIDE $lo..$hi  FAIL (re-pin the pair, do not quote an absolute)" | tee -a "$LOG"
        fail=1
    fi
else
    echo "  RATIO  Q4/Q8 d0 -- SKIP (a d0 cell was not clean at load<1.0)" | tee -a "$LOG"
fi

# Q8 d512 -- only if that cell is clean
if [ "${CLEAN[q8:512]:-0}" -eq 1 ] && [ -n "${VAL[q8:512]:-}" ]; then
    v="${VAL[q8:512]}"
    lo=$(awk -v t="$Q8D512_T" -v p="$D512_BAND" 'BEGIN{printf "%.4f", t*(1-p/100)}')
    hi=$(awk -v t="$Q8D512_T" -v p="$D512_BAND" 'BEGIN{printf "%.4f", t*(1+p/100)}')
    asserted=$((asserted+1))
    if awk -v v="$v" -v lo="$lo" -v hi="$hi" 'BEGIN{exit !(v>=lo && v<=hi)}'; then
        echo "  D512   Q8 d512 = $v  (pinned $Q8D512_T, band ${D512_BAND}%: $lo..$hi)  PASS" | tee -a "$LOG"
    else
        echo "  D512   Q8 d512 = $v  OUTSIDE $lo..$hi  FAIL (d512 is load-insensitive -- a real move, re-pin)" | tee -a "$LOG"
        fail=1
    fi
else
    echo "  D512   Q8 d512 -- SKIP (cell was not clean at load<1.0)" | tee -a "$LOG"
fi

echo "  cells=4 asserted=$asserted skipped=$skipped" | tee -a "$LOG"
if [ "$fail" -ne 0 ]; then
    echo "== h1142 DECISION: FAIL (a clean cell left its band) ==" | tee -a "$LOG"; exit 1
fi
if [ "$asserted" -eq 0 ]; then
    echo "== h1142 DECISION: DECLINED (no cell was clean; pin not confirmed, nothing asserted) ==" | tee -a "$LOG"; exit 0
fi
echo "== h1142 DECISION: PIN CONFIRMED (asserted=$asserted, skipped=$skipped) ==" | tee -a "$LOG"
exit 0
