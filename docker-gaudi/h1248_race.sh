#!/bin/bash
# h1248 item 1 -- the model-free claimed-unary race rung (card, 0 model loads, one
# container; plans/h1248-claimed-unaries-determinism-handover.md item 1).
#
# The hazard (memory gaudi-claim-extra-unaries-broken; h1190/h1192 at 0bbb53e1b):
# two or more of SILU / SIGMOID / SOFTPLUS claimed in flight -> the 64-token greedy
# text is nondeterministic; each unary alone is deterministic. This driver asks
# whether it needs a MODEL: `gaudi-bringup unirace` launches the three shipped ELFs
# through the production descriptor into ONE batched pass (the triple, the three
# pairs, the three singles; layouts shared / distinct / produced -- `produced` puts
# an add_f32 producer per unary in the same pass, so the unaries are ordered by a
# true RAW edge and sit in flight together) and compares GAUDI_UNIRACE_RUNS
# repetitions bitwise against the first. One process per arm (the launcher's knobs
# are read once per process):
#
#   batch   GGML_GAUDI_BATCH=1 GGML_GAUDI_PASS_CACHE=0   the batched pass, no replay
#   cache   GGML_GAUDI_BATCH=1 GGML_GAUDI_PASS_CACHE=1   rep 1 builds, the rest replay (L10)
#   perop   GGML_GAUDI_BATCH=0 GGML_GAUDI_PASS_CACHE=0   the per-op path: the plan's M1 test
#
# Both cache knobs are set EXPLICITLY in every arm: compose forwards
# GGML_GAUDI_PASS_CACHE with a default of 1 (${GGML_GAUDI_PASS_CACHE-1}), so an
# `env -u` "off" arm would silently run WITH the cache.
#
# Reading (pre-registered by the plan; printed with the per-arm arithmetic):
#   a DIFFER in batch and/or cache, every cell SAME in perop  -> M1 (carrier: the batched pass)
#   a DIFFER in perop as well                                 -> M3 (kernel / per-op path)
#   every cell SAME in every arm                              -> NOT REPRODUCED model-free
#                                                                -> item 2 (M2: the graph)
# A DIFFER is the measurement (the rung's exit 1), never a driver fault.
#
# Usage (inside the device container; run_device.sh's `-- ./h1248_race.sh REV` form
# after copying this file into build_gaudi/):
#   bash h1248_race.sh REV [arm ...]
#     REV          the prefix build_rev.txt must start with (the rung must be in that build)
#     arms         batch | cache | perop (default: all three, in that order)
#     H1248_RUNS   repetitions per cell (20)      H1248_PARTS  the parts hint (3; 0 = the
#     H1248_N      f32 elements (65536)                         launcher policy; 8/12/16 = production-like)
#     H1248_LAYOUT all|shared|distinct|produced   H1248_COMBOS all|triple|pairs|singles
#     H1248_EXTRA  extra "VAR=VAL" tokens appended to every arm's env (diagnostics only)
# Exit: 0 = every arm completed (SAME or DIFFER); 2 = a VOID arm (proves nothing); 3 = a fault.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1248: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV_WANT="${1:-}"
[ -n "$REV_WANT" ] || { echo "usage: h1248_race.sh REV [batch|cache|perop ...]   (build_rev.txt must start with REV)" >&2; exit 1; }
case "$REV_WANT" in *[!0-9a-fA-F]*|'') echo "h1248: REV must be a hex prefix (got '$REV_WANT')" >&2; exit 1 ;; esac
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
case "$REV" in
    "$REV_WANT"*) ;;
    *) echo "h1248: build_rev.txt is '$REV', not a '$REV_WANT' prefix -- refuse (the unirace rung must be in this build)" >&2
       exit 1 ;;
esac
shift || true
ARMS="${*:-batch cache perop}"
for a in $ARMS; do
    case "$a" in batch|cache|perop) ;; *) echo "h1248: unknown arm '$a' (batch|cache|perop)" >&2; exit 1 ;; esac
done

OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1248_race_summary.$REV.log"; : > "$LOG"
export LD_LIBRARY_PATH="/mnt/build_gaudi:${LD_LIBRARY_PATH:-}"
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels

HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|no usable device|device reset|PMMU|PAGE_FAULT|ggml_abort'
RUNS="${H1248_RUNS:-20}"; PARTS="${H1248_PARTS:-3}"; NEL="${H1248_N:-65536}"
LAYOUT="${H1248_LAYOUT:-all}"; COMBOS="${H1248_COMBOS:-all}"; EXTRA="${H1248_EXTRA:-}"
N=0; VOIDS=0; FAULTS=0; HARDSTOP=0
declare -A RC CELLS SAME DIFFER FAULT REPLAYED BATCH_L CACHE_L FLAG
say() { echo "$@" | tee -a "$LOG"; }

say "== h1248 item 1 -- the claimed-unary race, model-free: rev=$REV runs=$RUNS parts=$PARTS n=$NEL layouts=$LAYOUT combos=$COMBOS arms=[$ARMS] =="
say "== object identity: $(md5sum ./gaudi-bringup ./libggml-gaudi.so 2>/dev/null | awk '{printf "%s(%s) ", substr($1,1,8), $2}') =="
for k in ggml_unary_silu ggml_unary_sigmoid ggml_unary_softplus ggml_add_f32; do
    f="./kernels/${k}_gaudi2.o"
    say "  elf $k: $( [ -f "$f" ] && printf 'md5=%s bytes=%s' "$(md5sum "$f" | cut -c1-8)" "$(stat -c %s "$f")" || echo MISSING)"
done
./gaudi-bringup smoke > "$OUT/h1248_race_smoke.$REV.log" 2>&1
if ! grep -aqE 'card: HL2' "$OUT/h1248_race_smoke.$REV.log"; then
    say "  !! smoke: no HL2 card -- refusing every arm"; say "[h1248 race] STOPPED arms=0 (no card)"; exit 2
fi
say "  smoke OK ($(grep -aoE 'card: HL[0-9]+ +dram: [0-9]+ MB +tpcs: [0-9]+' "$OUT/h1248_race_smoke.$REV.log" | head -1))"

# run_arm <batch|cache|perop> -- ONE gaudi-bringup process; every knob is set HERE,
# inside the in-container command (compose's forwarded empties never reach it)
run_arm() {
    local arm=$1 log rc
    log="$OUT/h1248_race_${arm}.$REV.log"
    local -a E=(GGML_GAUDI_REQUIRE_DEVICE=1
                GAUDI_UNIRACE_RUNS="$RUNS" GAUDI_UNIRACE_PARTS="$PARTS" GAUDI_UNIRACE_N="$NEL"
                GAUDI_UNIRACE_LAYOUT="$LAYOUT" GAUDI_UNIRACE_COMBOS="$COMBOS")
    case "$arm" in
        batch) E+=(GGML_GAUDI_BATCH=1 GGML_GAUDI_PASS_CACHE=0) ;;
        cache) E+=(GGML_GAUDI_BATCH=1 GGML_GAUDI_PASS_CACHE=1) ;;
        perop) E+=(GGML_GAUDI_BATCH=0 GGML_GAUDI_PASS_CACHE=0) ;;
    esac
    [ -n "$EXTRA" ] && E+=($EXTRA)
    env "${E[@]}" ./gaudi-bringup unirace > "$log" 2>&1
    rc=$?
    N=$((N + 1))
    local engaged batch_l cache_l gate cells same differ fault replayed flag="" c_same c_differ c_fault
    engaged=$(grep -ac '^\[UNIRACE\] ENGAGED kernel=ggml_unary_' "$log")
    batch_l=$(sed -n 's/^\[UNIRACE\] launcher batch=\([01]\) .*/\1/p' "$log" | head -1)
    cache_l=$(sed -n 's/^\[UNIRACE\] launcher batch=[01] pass_cache_requested=[01] pass_cache_live=\([01]\) .*/\1/p' "$log" | head -1)
    gate=$(grep -a '^\[UNIRACE\] GATE ' "$log" | head -1)
    cells=$(printf '%s' "$gate"  | sed -n 's/.*cells=\([0-9]*\).*/\1/p')
    same=$(printf '%s' "$gate"  | sed -n 's/.* same=\([0-9]*\).*/\1/p')
    differ=$(printf '%s' "$gate" | sed -n 's/.* differ=\([0-9]*\).*/\1/p')
    fault=$(printf '%s' "$gate" | sed -n 's/.* fault=\([0-9]*\).*/\1/p')
    replayed=$(grep -a '^\[UNIRACE\] cell ' "$log" | sed -n 's/.* replayed=\([0-9]*\).*/\1/p' | awk '{s+=$1} END{print s+0}')
    # the verdict is counted from the CELL lines, never taken from the GATE tally
    # alone: a GATE that disagrees with its own cells is a VOID arm (dry-run lesson)
    c_same=$(grep -ac '^\[UNIRACE\] cell .* -> SAME$' "$log")
    c_differ=$(grep -ac '^\[UNIRACE\] cell .* -> DIFFER$' "$log")
    c_fault=$(grep -ac '^\[UNIRACE\] cell .* -> FAULT$' "$log")
    if [ -n "$cells" ] && { [ "$c_same" != "$same" ] || [ "$c_differ" != "$differ" ] || [ "$c_fault" != "$fault" ] || [ $((c_same + c_differ + c_fault)) -ne "$cells" ]; }; then
        flag="INCONSISTENT(gate same=$same differ=$differ fault=$fault vs cells same=$c_same differ=$c_differ fault=$c_fault)"
    fi
    if [ -z "$flag" ] && [ "$c_differ" -gt 0 ] && [ "$rc" -eq 0 ]; then
        flag="INCONSISTENT(DIFFER cells=$c_differ but rc=0)"
    elif [ -z "$flag" ] && [ "$c_differ" -eq 0 ] && [ "$c_fault" -eq 0 ] && [ "$rc" -eq 1 ]; then
        flag="INCONSISTENT(no DIFFER cell but rc=1)"
    fi
    if grep -Eq "$HARD_RE" "$log"; then
        flag="HARD-FAULT"; FAULTS=$((FAULTS + 1)); HARDSTOP=1
    elif [ -z "$gate" ]; then
        flag="NOGATE(rc=$rc)"; VOIDS=$((VOIDS + 1))
    elif [ "$c_same" != "$same" ] || [ "$c_differ" != "$differ" ] || [ "$c_fault" != "$fault" ] || [ $((c_same + c_differ + c_fault)) -ne "$cells" ]; then
        flag="INCONSISTENT(gate same=$same differ=$differ fault=$fault vs cells same=$c_same differ=$c_differ fault=$c_fault)"; VOIDS=$((VOIDS + 1))
    elif [ "$c_differ" -gt 0 ] && [ "$rc" -eq 0 ]; then
        flag="INCONSISTENT(DIFFER cells=$c_differ but rc=0)"; VOIDS=$((VOIDS + 1))
    elif [ "$c_differ" -eq 0 ] && [ "$c_fault" -eq 0 ] && [ "$rc" -eq 1 ]; then
        flag="INCONSISTENT(no DIFFER cell but rc=1)"; VOIDS=$((VOIDS + 1))
    elif [ "$engaged" -ne 3 ]; then
        flag="VOID(engaged=$engaged/3)"; VOIDS=$((VOIDS + 1))
    elif [ "$arm" = perop ] && [ "$batch_l" != 0 ]; then
        flag="VOID(batch=$batch_l)"; VOIDS=$((VOIDS + 1))
    elif [ "$arm" != perop ] && [ "$batch_l" != 1 ]; then
        flag="VOID(batch=$batch_l)"; VOIDS=$((VOIDS + 1))
    elif [ "$arm" = cache ] && { [ "$cache_l" != 1 ] || [ "$replayed" -eq 0 ]; }; then
        flag="VOID(cache_live=$cache_l replayed=$replayed)"; VOIDS=$((VOIDS + 1))
    elif [ "$arm" != cache ] && [ "$cache_l" != 0 ]; then
        flag="VOID(cache_live=$cache_l)"; VOIDS=$((VOIDS + 1))
    elif [ "${fault:-1}" -ne 0 ] || [ "$rc" -eq 2 ]; then
        flag="FAULT"; FAULTS=$((FAULTS + 1))
    elif [ "$rc" -ne 0 ] && [ "$rc" -ne 1 ]; then
        flag="RC$rc"; FAULTS=$((FAULTS + 1))
    fi
    # the table and the verdict carry the CELL-line counts (the GATE tally is only
    # cross-checked above)
    RC[$arm]=$rc; CELLS[$arm]=$((c_same + c_differ + c_fault)); SAME[$arm]=$c_same; DIFFER[$arm]=$c_differ
    FAULT[$arm]=$c_fault; REPLAYED[$arm]=${replayed:-0}; BATCH_L[$arm]=${batch_l:-?}; CACHE_L[$arm]=${cache_l:-?}; FLAG[$arm]=$flag
    printf "%-8s batch=%s cache=%s cells=%s same=%s differ=%s fault=%s replayed=%s rc=%s %s\n" \
        "$arm" "${batch_l:-?}" "${cache_l:-?}" "$((c_same + c_differ + c_fault))" "$c_same" "$c_differ" "$c_fault" "${replayed:-0}" "$rc" "$flag" | tee -a "$LOG"
    grep -a '^\[UNIRACE\] knobs ' "$log" | cut -c1-400 | sed 's/^/  KNOB /' | tee -a "$LOG"
    grep -a '^\[UNIRACE\] ENGAGED ' "$log" | cut -c1-200 | sed 's/^/  /' | tee -a "$LOG"
    grep -a '^\[UNIRACE\] cell ' "$log" | sed 's/^\[UNIRACE\] /  CELL /' | tee -a "$LOG"
    grep -a '^\[UNIRACE\]   first_diff ' "$log" | sed 's/^\[UNIRACE\] /  /' | head -8 | tee -a "$LOG"
    grep -a '^\[UNIRACE\] LAUNCHED ' "$log" | sed 's/^\[UNIRACE\] /  /' | tee -a "$LOG"
    say "  LOGF $log"
    if [ "$HARDSTOP" = 1 ]; then
        say "!! HARD FAULT in $arm -- stopping (do not retry the arm)"; say "[h1248 race] STOPPED arms=$N voids=$VOIDS faults=$FAULTS"; exit 3
    fi
}

for a in $ARMS; do run_arm "$a"; done

# ---- the verdict (pre-registered; nothing else decides) -----------------------
vd() { printf '%s' "${DIFFER[$1]:-0}"; }   # the DIFFER cells of an arm (0 when absent)
say "-- verdict --"
if [ "$VOIDS" -ne 0 ] || [ "$FAULTS" -ne 0 ]; then
    say "VERDICT INCOMPLETE: voids=$VOIDS faults=$FAULTS -- the DIFFER/SAME counts of a VOID or FAULT arm are not evidence"
fi
db=$(vd batch); dc=$(vd cache); dp=$(vd perop)
if [ "$VOIDS" -eq 0 ] && [ "$FAULTS" -eq 0 ]; then
    if [ "$db" -eq 0 ] && [ "$dc" -eq 0 ] && [ "$dp" -eq 0 ]; then
        say "VERDICT NOT REPRODUCED model-free: every cell SAME in every arm (batch differ=$db cache differ=$dc perop differ=$dp) -> item 2 (the model graph, M2)"
    elif [ "$dp" -ne 0 ]; then
        say "VERDICT REPRODUCED model-free on the PER-OP path too (batch differ=$db cache differ=$dc perop differ=$dp) -> M3 (kernel / per-op path): dump the DIFFER cell vs the sim"
    else
        say "VERDICT REPRODUCED model-free in the BATCHED PASS only (batch differ=$db cache differ=$dc perop differ=$dp) -> M1 (carrier: the batched pass)"
    fi
fi
for a in $ARMS; do
    say "ARM $a batch=${BATCH_L[$a]} cache=${CACHE_L[$a]} cells=${CELLS[$a]} same=${SAME[$a]} differ=${DIFFER[$a]} fault=${FAULT[$a]} replayed=${REPLAYED[$a]} rc=${RC[$a]} flag=[${FLAG[$a]}]"
done
say "[h1248 race] DONE arms=$N voids=$VOIDS faults=$FAULTS"
[ "$FAULTS" -ne 0 ] && exit 3
[ "$VOIDS" -ne 0 ] && exit 2
exit 0
