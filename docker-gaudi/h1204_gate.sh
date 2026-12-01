#!/bin/bash
# h1204 item 3 -- the full gate for the flipped defaults (POST-flip binary).
# Claims are default-ON; at -nkvo 0 (device KV) both fire, at -nkvo 1 (host KV)
# the residency gate keeps them OFF, so the nk1 ladder must be UNCHANGED and the
# nk0 decode must move UP.
#
# One invocation (arm=all), run in the item-2 slot:
#   apparatus: 1B cells + smoke + battery + determinism 8/8
#   ladder:    27B nk1 d0/4096/16384 + nk0 d0 + d4chk
#
# Baselines (h1203 GREEN, fold default-ON, claims OFF):
#   27B nk1 d0/4096/16384 = 14.30 / 9.08 / 3.37 ; nk0 d0 = 10.05
#   1B: Q8 109.11 / Q4 104.72 (ratio 0.9598) / Q8 d512 69.50 ; ratio old pin 0.916
#   battery GREEN (2/2 backends, no failing list) ; det 8/8 ; d4chk 0/129
#
# usage: h1204_gate.sh [all|apparatus|ladder]
set -u
[ -d /mnt/build_gaudi ] || { echo "h1204_gate: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
ARM="${1:-all}"
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1204_${ARM}.$REV.log"; : > "$LOG"

M27=models/Qwen3.8-27B-q4.gguf
M1Q8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1Q4=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf

# 1B re-pin targets (h1139 old pin; fold-ON baseline for context: 0.9598 / 69.50)
RATIO_T=0.916;  RATIO_BAND=0.70
Q8D512_T=67.63; D512_BAND=0.70
# 27B ladder: fold-ON GREEN baseline (h1203). nk1 must stay; nk0 should move UP.
BOFF_D0=14.30; BOFF_D4096=9.08; BOFF_D16384=3.37; BOFF_NK0=10.05
NKS_BAND=8.0        # nk1 "unchanged" band (residency gate -> claims off at host KV)
NK0_BAND=12.0       # nk0 must not drop beyond this vs the fold-ON baseline

FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device|segmentation|PAGE_FAULT|ggml_abort|prepared pass submission failed'
load1() { awk '{print $1}' /proc/loadavg; }
stamp() { echo "host: load $(load1) (5m $(awk '{print $2}' /proc/loadavg) 15m $(awk '{print $3}' /proc/loadavg))  $(grep MemAvailable /proc/meminfo)"; }
wait_clean() { local i=0 max="${1:-24}" l; while [ "$i" -lt "$max" ]; do l=$(load1); awk "BEGIN{exit !($l < 1.0)}" && return 0; sleep 5; i=$((i+1)); done; return 1; }
cell_value() { grep -aE 'tg128' "$1" | tail -1 | awk -F'|' '{print $(NF-1)}' | grep -oE '[0-9]+\.[0-9]+' | head -1; }
nth_value() { grep -aE 'tg128' "$1" | sed -n "${2}p" | awk -F'|' '{print $(NF-1)}' | grep -oE '[0-9]+\.[0-9]+' | head -1; }
row_val() { grep -aE "\\| *$2 *\\|" "$1" | tail -1 | awk -F'|' '{print $(NF-1)}' | grep -oE '[0-9]+\.[0-9]+' | head -1; }
attest() { local f ok=1; for f in "$@"; do grep -aq 'MOCK launcher' "$f" && return 1; done
           for f in "$@"; do grep -aq 'hlthunk launcher: card "HL225"' "$f" && ok=0; done; return $ok; }
pct() { awk -v v="$1" -v t="$2" 'BEGIN{if(t) printf "%+.2f",(v-t)/t*100}'; }

fail=0
note() { echo "$@" | tee -a "$LOG"; }

do_apparatus() {
    note "== h1204 [apparatus] 1B cells + battery + determinism (claims default-ON)  rev=$REV =="
    note "  $(stamp)"
    declare -A VAL=() CLEAN=()
    run1b() {  # run1b <model> <d> <outtag>
        local M="$1" d="$2" outtag="$3"
        local LB="$OUT/h1204_1b_${outtag}.$REV.log"
        local isclean preL
        if wait_clean 24; then preL=$(load1); isclean=1; else preL=$(load1); isclean=0; fi
        note "  [1b $outtag] pre load=$preL clean=$isclean  $(stamp)"
        env GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M" -p 0 -n 128 -r 5 -ngl 99 -nkvo 1 -lm dio -d "$d" \
            > "$LB" 2>&1
        local rc=$? v att=0; attest "$LB" && att=1
        v=$(cell_value "$LB")
        VAL[$outtag]="${v:-}"; CLEAN[$outtag]=$isclean
        local state="assert-eligible"; [ "$isclean" -eq 1 ] || state="SKIP (load>=1.0)"
        [ "$att" -eq 1 ] || { state="FAULT (no hlthunk HL225 / MOCK)"; fail=1; }
        note "[1b $outtag] rc=$rc value=${v:-NONE} post-load=$(load1) attest=$att  $state"
    }
    run1b "$M1Q8" 0   q8_d0
    run1b "$M1Q4" 0   q4_d0
    run1b "$M1Q8" 512 q8_d512
    run1b "$M1Q4" 512 q4_d512
    if [ "${CLEAN[q8_d0]:-0}" -eq 1 ] && [ "${CLEAN[q4_d0]:-0}" -eq 1 ] \
       && [ -n "${VAL[q8_d0]:-}" ] && [ -n "${VAL[q4_d0]:-}" ]; then
        r=$(awk -v a="${VAL[q4_d0]}" -v b="${VAL[q8_d0]}" 'BEGIN{printf "%.4f", a/b}')
        note "  RATIO Q4/Q8 d0 = $r (old pin $RATIO_T +-${RATIO_BAND}%)"
    else note "  RATIO SKIP (a d0 cell not clean)"; fi
    if [ "${CLEAN[q8_d512]:-0}" -eq 1 ] && [ -n "${VAL[q8_d512]:-}" ]; then
        note "  D512  Q8 d512 = ${VAL[q8_d512]} (old pin $Q8D512_T +-${D512_BAND}% ; fold-ON 69.50)"
    else note "  D512  SKIP (not clean)"; fi

    ./gaudi-bringup smoke > "$OUT/h1204_smoke.$REV.log" 2>&1
    if grep -aq 'card: HL' "$OUT/h1204_smoke.$REV.log"; then note "  smoke OK  $(stamp)"
    else note "  !! smoke: no attestation"; fail=1; fi

    BAT="$OUT/h1204_battery.$REV.log"
    ./test-backend-ops test -b GAUDI0 > "$BAT" 2>&1
    brc=$?
    passed=$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$BAT" | tail -1)
    note "  battery rc=$brc  [$passed]  $(stamp)"
    grep -aE 'tests passed|backends passed' "$BAT" | tail -2 | sed 's/^/   /' | tee -a "$LOG"
    refused=$(grep -aE 'MUL_MAT(_FUSION)?\(' "$BAT" | grep -ac 'not supported')
    note "  REFUSED total(MUL_MAT*)=$refused"
    if [ "$brc" -eq 0 ] && grep -aq '2/2 backends passed' "$BAT" && ! grep -aq 'Failing tests:' "$BAT"; then
        note "  battery GREEN (rc=0, 2/2 backends, no failing list)"
    else note "  !! battery NOT green (rc=$brc / backends / failing list)"; fail=1; fi

    DET="$OUT/h1204_det.$REV.log"
    env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL="$M1Q8" P1_RUNS=8 P1_TOK=64 ./p1_race.sh -c 512 > "$DET" 2>&1
    trc=$?
    grep -aE '^run |determinism:' "$DET" | sed 's/^/   /' | tee -a "$LOG"
    note "[det] rc=$trc"
    if grep -aq 'determinism: OK (8/8 = ' "$DET" && ! grep -aq 'e3b0c442' "$DET"; then
        note "  DET 8/8 deterministic ($(grep -aoE '8/8 = [0-9a-f]+' "$DET" | head -1)) PASS"
    else note "  !! DET not 8/8 or an empty hash"; fail=1; fi
}

do_ladder() {
    note "== h1204 [ladder] 27B nk1 d0/4096/16384 + nk0 d0 + d4chk (claims default-ON)  rev=$REV =="
    note "  nk1 fold-ON baseline: d0 $BOFF_D0 / d4096 $BOFF_D4096 / d16384 $BOFF_D16384 / nk0 $BOFF_NK0"
    note "  $(stamp)"

    L1="$OUT/h1204_27b_nk1_ladder.$REV.log"; E1="$OUT/h1204_27b_nk1_ladder.$REV.err"
    env GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M27" -p 0 -n 128 -r 3 -ngl 99 -nkvo 1 -lm dio \
        -d 0,4096,16384 > "$L1" 2> "$E1"
    note "[27b nk1 -d 0,4096,16384] rc=$?  $(stamp)"
    grep -Eq "$FAULT_RE" "$E1" && { note "  !! FAULT 27b nk1"; fail=1; }
    grep -aE 'tg128 @|tg128 \|' "$L1" | sed 's/^/   /' | tee -a "$LOG"
    attest "$L1" "$E1" || { note "  !! 27b nk1: no hlthunk HL225 attestation"; fail=1; }
    d0=$(nth_value "$L1" 1); d4=$(nth_value "$L1" 2); d16=$(nth_value "$L1" 3)
    nk_eval() {  # nk_eval <label> <value> <base> <band>
        local lbl="$1" v="$2" b="$3" p="$4"
        if [ -z "$v" ]; then note "  NK $lbl = NONE  !! no row"; fail=1; return; fi
        local d; d=$(pct "$v" "$b")
        local lo; lo=$(awk -v b="$b" -v p="$p" 'BEGIN{printf "%.3f",b*(1-p/100)}')
        if awk -v v="$v" -v lo="$lo" 'BEGIN{exit !(v<lo)}'; then
            note "  NK $lbl = $v vs fold-ON $b ($d %)  !! DOWN beyond -${p}%"; fail=1
        else
            note "  NK $lbl = $v vs fold-ON $b ($d %)  ok (within -${p}% / up)"
        fi
    }
    nk_eval nk1_d0     "$d0"  "$BOFF_D0"     "$NKS_BAND"
    nk_eval nk1_d4096  "$d4"  "$BOFF_D4096"  "$NKS_BAND"
    nk_eval nk1_d16384 "$d16" "$BOFF_D16384" "$NKS_BAND"

    L0B="$OUT/h1204_27b_nk0.$REV.log"; E0="$OUT/h1204_27b_nk0.$REV.err"
    env GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M27" -p 0 -n 128 -r 3 -ngl 99 -nkvo 0 -lm dio -d 0 \
        > "$L0B" 2> "$E0"
    note "[27b nk0 d0] rc=$?  $(stamp)"
    grep -Eq "$FAULT_RE" "$E0" && { note "  !! FAULT 27b nk0"; fail=1; }
    attest "$L0B" "$E0" || { note "  !! 27b nk0: no hlthunk HL225 attestation"; fail=1; }
    grep -aE 'tg128' "$L0B" | sed 's/^/   /' | tee -a "$LOG"
    nk0=$(cell_value "$L0B")
    local dnk0; dnk0=$(pct "$nk0" "$BOFF_NK0")
    if [ -z "$nk0" ]; then note "  NK nk0_d0 = NONE !! no row"; fail=1
    elif awk -v v="$nk0" -v b="$BOFF_NK0" -v p="$NK0_BAND" 'BEGIN{exit !(v < b*(1-p/100))}'; then
        note "  NK nk0_d0 = $nk0 vs fold-ON $BOFF_NK0 ($dnk0 %)  !! DOWN beyond -${NK0_BAND}% (claims hurt device-KV)"; fail=1
    else
        note "  NK nk0_d0 = $nk0 vs fold-ON $BOFF_NK0 ($dnk0 %)  ok (claims at device-KV; expected UP -> re-pin)"
    fi

    echo "=== d4chk (27B pair, D4_Q4=1, -n 1) ===" | tee -a "$LOG"
    D4="$OUT/h1204_d4chk.$REV.log"
    env GGML_GAUDI_D4_Q4=1 GGML_GAUDI_D4_Q4_CHECK=1 timeout 1200 ./llama-cli \
        -m "$M27" -c 512 -p France -n 1 -ngl 99 -nkvo -lm dio -st --temp 0 \
        </dev/null > "$D4" 2>&1
    note "[d4chk] rc=$? self-checks=$(grep -c 'gaudi-d4chk' "$D4") fused!=single=$(grep 'gaudi-d4chk' "$D4" | grep -cE 'up bad [1-9]|gate bad [1-9]') ctl-fail=$(grep 'gaudi-d4chk' "$D4" | grep -cE 'ctl bad [1-9]')  $(stamp)"
    attest "$D4" || { note "  !! d4chk: no hlthunk HL225 attestation"; fail=1; }
    nchk=$(grep -c 'gaudi-d4chk' "$D4")
    nbad=$(grep 'gaudi-d4chk' "$D4" | grep -cE 'up bad [1-9]|gate bad [1-9]')
    nctl=$(grep 'gaudi-d4chk' "$D4" | grep -cE 'ctl bad [1-9]')
    [ "$nchk" -ge 100 ] || { note "  !! d4chk self-checks $nchk < 100"; fail=1; }
    [ "$nbad" -eq 0 ]   || { note "  !! d4chk $nbad fused!=single"; fail=1; }
    [ "$nctl" -eq 0 ]   || { note "  !! d4chk $nctl control fails"; fail=1; }
}

case "$ARM" in
    apparatus) do_apparatus ;;
    ladder)    do_ladder ;;
    all)
        do_apparatus
        # gate the ladder on apparatus passing so a red battery/det stops early
        if [ "$fail" -eq 0 ]; then do_ladder; else note "  (apparatus already red -- skipping ladder)"; fi
        ;;
    *) echo "usage: $0 [all|apparatus|ladder]" >&2; exit 2 ;;
esac

if [ "$fail" -ne 0 ]; then
    note "== h1204 [$ARM] DECISION: FAIL (see !! rows) rev=$REV =="
    exit 1
fi
note "== h1204 [$ARM] DECISION: GREEN rev=$REV =="
exit 0
