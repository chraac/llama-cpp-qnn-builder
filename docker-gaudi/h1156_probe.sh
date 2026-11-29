#!/bin/bash
# h1156 -- the closing gate of the h1149-h1159 round, with the h1159 fill pin.
#
# The round shipped NO perf-moving dev change (h1143 sim-ctest registration,
# h1144/h1155/h1157 card-free tools/docs, h1159 the fill-pin apparatus), so the
# gate must read UNMOVED within band against the round's own re-pins and add the
# NEW h1159 fill-pin assertion. This is a copy of the h1149 gate driver with the
# d4096 dual-band rule and the fill arm.
#
# The host holds ~2 27B loads per container (h1150: "never stack a third"), and
# BOTH the ladder and the fill need a QUIET start (each drives load to ~6). So it
# runs as TWO invocations, each <= 2 27B reads, with a load-settle wait between:
#
#   ./h1156_probe.sh fillreg   fill pin (pristine host) -> d4chk -> determinism
#   ./h1156_probe.sh main      1B cells (4x1B) -> battery -> 27B nk1 ladder
#                              (-d 0,4096,16384) -> 27B nk0 d0
#
# ORDER: main runs the 1B cells FIRST, before any 27B load poisons the shared
# host (h1132/h1139). A 1B d0 cell taken at load(1m) >= 1.0 is a SKIP, never a
# pass; the ASSERTION is the Q4/Q8 d0 RATIO plus the load-insensitive d512.
#
# Pins (1B: docker-gaudi/1b_pins.def @ a478efd44; 27B: h1132 @ a478efd44;
# fill: docker-gaudi/fill_pins.def @ a478efd44):
#   1B  Q8 d0 110.49 (rec) Q4 d0 101.23 (rec) ratio 0.916 +-0.70%
#       Q8 d512 67.63 +-0.70%  (all load<1.0 else SKIP)
#   27B nk1 d0 13.52 / d16384 3.31 +-1.18% hard; d4096 8.64 +-1.18% (old)
#       AND widened 8.75 +-2.7% (the round's pre-registered re-pin). Inside old
#       -> PASS; inside widened only -> RE-PIN (upward is not a regression);
#       outside widened -> a named band exit.
#   27B nk0 d0 9.79 +-1.18%
#   fill  wall 249.0 +-2% ; thread-equiv 3.76 +-5% ; busy==6 (load<1.0 else SKIP)
#
# Exit: 0 = every asserted cell inside band + apparatus green; 1 = a named band
# exit / fault (still fetches all logs; the DECISION line names it).
set -u
[ -d /mnt/build_gaudi ] || { echo "h1156: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
ARM="${1:-main}"
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1156_${ARM}.$REV.log"; : > "$LOG"

M27=models/Qwen3.8-27B-q4.gguf
M1Q8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1Q4=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf

# 1B pins (docker-gaudi/1b_pins.def)
RATIO_T=0.916;  RATIO_BAND=0.70
Q8D512_T=67.63; D512_BAND=0.70
# 27B pins (h1132)
LAD_D0=13.52; LAD_D4096=8.64; LAD_D16384=3.31; LAD_BAND=1.18
# the round's pre-registered widened d4096 re-pin (the cell's ~2.5% variance
# exceeds the 1.18% band; an upward read is a re-pin, not a regression)
D4096_WIDE=8.75; D4096_WIDE_BAND=2.7
NK0_D0=9.79

FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device|segmentation'
load1() { awk '{print $1}' /proc/loadavg; }
stamp() { echo "host: load $(load1) (5m $(awk '{print $2}' /proc/loadavg) 15m $(awk '{print $3}' /proc/loadavg))  $(grep MemAvailable /proc/meminfo)"; }
wait_clean() { local i=0 max="${1:-24}" l; while [ "$i" -lt "$max" ]; do l=$(load1); awk "BEGIN{exit !($l < 1.0)}" && return 0; sleep 5; i=$((i+1)); done; return 1; }
cell_value() { grep -aE 'tg128' "$1" | tail -1 | awk -F'|' '{print $(NF-1)}' | grep -oE '[0-9]+\.[0-9]+' | head -1; }
nth_value() { grep -aE 'tg128' "$1" | sed -n "${2}p" | awk -F'|' '{print $(NF-1)}' | grep -oE '[0-9]+\.[0-9]+' | head -1; }
attest() { local f ok=1; for f in "$@"; do grep -aq 'MOCK launcher' "$f" && return 1; done
           for f in "$@"; do grep -aq 'hlthunk launcher: card "HL225"' "$f" && ok=0; done; return $ok; }
inband() { awk -v v="$1" -v t="$2" -v p="$3" 'BEGIN{ lo=t*(1-p/100); hi=t*(1+p/100); exit !(v>=lo && v<=hi) }'; }

fail=0
note() { echo "$@" | tee -a "$LOG"; }

regress_body() {
    # ---- d4chk: 27B fused-vs-single in-run oracle (h40/h41 arm) --------------
    echo "=== d4chk (27B pair, D4_Q4=1, -n 1) ===" | tee -a "$LOG"
    D4="$OUT/h1156_d4chk.$REV.log"
    # NB llama-cli's -nkvo is BOOLEAN: '-nkvo 1' makes "1" a positional arg.
    env GGML_GAUDI_D4_Q4=1 GGML_GAUDI_D4_Q4_CHECK=1 timeout 1200 ./llama-cli \
        -m "$M27" -c 512 -p France -n 1 -ngl 99 -nkvo -lm dio -st --temp 0 \
        </dev/null > "$D4" 2>&1
    drc=$?
    nchk=$(grep -c 'gaudi-d4chk' "$D4")
    nbad=$(grep 'gaudi-d4chk' "$D4" | grep -cE 'up bad [1-9]|gate bad [1-9]')
    nctl=$(grep 'gaudi-d4chk' "$D4" | grep -cE 'ctl bad [1-9]')
    note "[d4chk] rc=$drc self-checks=$nchk fused!=single=$nbad ctl-fail=$nctl  $(stamp)"
    if attest "$D4"; then :; else note "  !! d4chk: no hlthunk HL225 attestation"; fail=1; fi
    [ "$nchk" -ge 100 ] || { note "  !! d4chk self-checks $nchk < 100 (the check did not engage)"; fail=1; }
    [ "$nbad" -eq 0 ]   || { note "  !! d4chk $nbad fused!=single"; fail=1; }
    [ "$nctl" -eq 0 ]   || { note "  !! d4chk $nctl control fails"; fail=1; }

    # ---- determinism 8/8 on the 1B Q8_0 (guard non-empty) -------------------
    echo "=== determinism (1B Q8_0, 8/8) ===" | tee -a "$LOG"
    DET="$OUT/h1156_det.$REV.log"
    env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL="$M1Q8" P1_RUNS=8 P1_TOK=64 \
        ./p1_race.sh -c 512 > "$DET" 2>&1
    trc=$?
    grep -aE '^run |determinism:' "$DET" | sed 's/^/   /' | tee -a "$LOG"
    note "[det] rc=$trc"
    if grep -aq 'determinism: OK (8/8 = ' "$DET" && ! grep -aq 'e3b0c442' "$DET"; then
        note "  DET    8/8 deterministic ($(grep -aoE '8/8 = [0-9a-f]+' "$DET" | head -1))  PASS"
    else
        note "  !! DET not 8/8 or an empty-generation hash -- a real regression, name the flip"; fail=1
    fi
}

case "$ARM" in
main)
    note "== h1156 closing gate [main] rev=$REV =="
    note "  $(stamp)"

    # ---- PART A: 1B cells first (host idle) ----------------------------------
    L0=$(load1); CLEAN0=0; awk "BEGIN{exit !($L0 < 1.0)}" && CLEAN0=1
    note "[1b] pre-run load=$L0 clean=$CLEAN0 (asserts need load<1.0; a loaded cell is SKIP)"

    declare -A VAL=() CLEAN=() ATTEST=()
    for cell in q8:0 q4:0 q8:512 q4:512; do
        tag=${cell%%:*}; d=${cell##*:}
        if [ "$tag" = q8 ]; then M="$M1Q8"; else M="$M1Q4"; fi
        LB="$OUT/h1156_1b_${tag}_d${d}.$REV.log"
        if wait_clean 24; then preL=$(load1); isclean=1; else preL=$(load1); isclean=0; fi
        note "  [1b $tag d$d] pre load=$preL clean=$isclean  $(stamp)"
        env GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M" -p 0 -n 128 -r 5 -ngl 99 -nkvo 1 -lm dio -d "$d" \
            > "$LB" 2>&1
        rc=$?
        v=$(cell_value "$LB")
        att=0; attest "$LB" && att=1
        VAL[$cell]="${v:-}"; CLEAN[$cell]=$isclean; ATTEST[$cell]=$att
        state="assert-eligible"; [ "$isclean" -eq 1 ] || state="SKIP (load>=1.0)"
        [ "$att" -eq 1 ] || { state="FAULT (no hlthunk HL225 / MOCK)"; fail=1; }
        note "[1b $tag d$d] rc=$rc value=${v:-NONE} post-load=$(load1) attest=$att  $state"
        grep -aE 'tg128' "$LB" | sed 's/^/   /' | tee -a "$LOG"
    done

    # ratio assertion -- only if BOTH d0 cells are clean
    if [ "${CLEAN[q8:0]:-0}" -eq 1 ] && [ "${CLEAN[q4:0]:-0}" -eq 1 ] \
       && [ -n "${VAL[q8:0]:-}" ] && [ -n "${VAL[q4:0]:-}" ]; then
        r=$(awk -v a="${VAL[q4:0]}" -v b="${VAL[q8:0]}" 'BEGIN{printf "%.4f", a/b}')
        if inband "$r" "$RATIO_T" "$RATIO_BAND"; then
            note "  RATIO  Q4/Q8 d0 = $r  (pin $RATIO_T +-${RATIO_BAND}%)  PASS"
        else
            note "  RATIO  Q4/Q8 d0 = $r  OUTSIDE $RATIO_T +-${RATIO_BAND}%  FAIL (clean pair moved -- a named flip, not a re-pin of an absolute)"; fail=1
        fi
    else
        note "  RATIO  Q4/Q8 d0 -- SKIP (a d0 cell was not clean at load<1.0)"
    fi
    # d512 assertion -- load-insensitive, only if the cell is clean
    if [ "${CLEAN[q8:512]:-0}" -eq 1 ] && [ -n "${VAL[q8:512]:-}" ]; then
        v="${VAL[q8:512]}"
        if inband "$v" "$Q8D512_T" "$D512_BAND"; then
            note "  D512   Q8 d512 = $v  (pin $Q8D512_T +-${D512_BAND}%)  PASS"
        else
            note "  D512   Q8 d512 = $v  OUTSIDE $Q8D512_T +-${D512_BAND}%  FAIL (d512 is load-insensitive -- a real move)"; fail=1
        fi
    else
        note "  D512   Q8 d512 -- SKIP (cell was not clean at load<1.0)"
    fi

    # ---- PART B: smoke + battery --------------------------------------------
    ./gaudi-bringup smoke > "$OUT/h1156_smoke.$REV.log" 2>&1
    if grep -aq 'card: HL' "$OUT/h1156_smoke.$REV.log"; then note "  smoke OK  $(stamp)"
    else note "  !! smoke: no attestation"; fail=1; fi

    ./test-backend-ops test -b GAUDI0 > "$OUT/h1156_battery.$REV.log" 2>&1
    brc=$?
    bfail=$(grep -ac FAIL "$OUT/h1156_battery.$REV.log" 2>/dev/null || true)
    note "  battery rc=$brc FAIL=$bfail  $(stamp)"
    grep -aE 'tests passed|backends passed' "$OUT/h1156_battery.$REV.log" | tail -2 | sed 's/^/   /' | tee -a "$LOG"
    grep -aq '1057/1057 tests passed' "$OUT/h1156_battery.$REV.log" && grep -aq '2/2 backends passed' "$OUT/h1156_battery.$REV.log" && [ "$brc" -eq 0 ] \
        || { note "  !! battery not 1057/1057 2/2 rc=0"; fail=1; }

    # ---- 27B -nkvo 1 three-point ladder (ONE load) --------------------------
    L1="$OUT/h1156_27b_nk1_ladder.$REV.log"; E1="$OUT/h1156_27b_nk1_ladder.$REV.err"
    env GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M27" -p 0 -n 128 -r 3 -ngl 99 -nkvo 1 -lm dio \
        -d 0,4096,16384 > "$L1" 2> "$E1"
    lrc=$?
    note "[27b nk1 -d 0,4096,16384] rc=$lrc  $(stamp)"
    grep -Eq "$FAULT_RE" "$E1" && { note "  !! FAULT 27b nk1"; fail=1; }
    grep -aE 'tg128 @|tg128 \|' "$L1" | sed 's/^/   /' | tee -a "$LOG"
    if attest "$L1" "$E1"; then :; else note "  !! 27b nk1: no hlthunk HL225 attestation"; fail=1; fi
    d0=$(nth_value "$L1" 1); d4=$(nth_value "$L1" 2); d16=$(nth_value "$L1" 3)
    # d0 and d16384: hard +-1.18%
    for pair in "d0:$d0:$LAD_D0" "d16384:$d16:$LAD_D16384"; do
        lbl=${pair%%:*}; rest=${pair#*:}; val=${rest%%:*}; tgt=${rest##*:}
        if [ -n "$val" ] && inband "$val" "$tgt" "$LAD_BAND"; then note "  LADDER $lbl = $val  (pin $tgt +-${LAD_BAND}%)  PASS"
        else note "  LADDER $lbl = ${val:-NONE}  OUTSIDE $tgt +-${LAD_BAND}%  FAIL"; fail=1; fi
    done
    # d4096: dual band (old 8.64 +-1.18% and widened 8.75 +-2.7%)
    if [ -z "${d4:-}" ]; then note "  LADDER d4096 = NONE  FAIL"; fail=1
    elif inband "$d4" "$LAD_D4096" "$LAD_BAND"; then
        note "  LADDER d4096 = $d4  (old pin $LAD_D4096 +-${LAD_BAND}%)  PASS"
    elif inband "$d4" "$D4096_WIDE" "$D4096_WIDE_BAND"; then
        note "  LADDER d4096 = $d4  RE-PIN (outside old $LAD_D4096 +-${LAD_BAND}%, inside widened $D4096_WIDE +-${D4096_WIDE_BAND}%; upward is a re-pin, not a regression)  PASS/RE-PIN"
    else
        note "  LADDER d4096 = $d4  OUTSIDE BOTH old $LAD_D4096 +-${LAD_BAND}% and widened $D4096_WIDE +-${D4096_WIDE_BAND}%  FAIL (named band exit -- down=$([ "${d4%.*}" -lt 8 ] && echo downward))"; fail=1
    fi

    # ---- 27B -nkvo 0 d0 arm -------------------------------------------------
    L0B="$OUT/h1156_27b_nk0.$REV.log"; E0="$OUT/h1156_27b_nk0.$REV.err"
    env GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M27" -p 0 -n 128 -r 3 -ngl 99 -nkvo 0 -lm dio -d 0 \
        > "$L0B" 2> "$E0"
    nrc=$?
    note "[27b nk0 d0] rc=$nrc  $(stamp)"
    grep -Eq "$FAULT_RE" "$E0" && { note "  !! FAULT 27b nk0"; fail=1; }
    if attest "$L0B" "$E0"; then :; else note "  !! 27b nk0: no hlthunk HL225 attestation"; fail=1; fi
    grep -aE 'tg128' "$L0B" | sed 's/^/   /' | tee -a "$LOG"
    nv=$(cell_value "$L0B")
    if [ -n "$nv" ] && inband "$nv" "$NK0_D0" "$LAD_BAND"; then note "  NK0    d0 = $nv  (pin $NK0_D0 +-${LAD_BAND}%)  PASS"
    else note "  NK0    d0 = ${nv:-NONE}  OUTSIDE $NK0_D0 +-${LAD_BAND}%  FAIL"; fail=1; fi
    ;;

regress)
    note "== h1156 closing gate [regress] rev=$REV =="
    note "  $(stamp)"
    regress_body
    ;;

fill)
    note "== h1156 closing gate [fill] rev=$REV =="
    note "  $(stamp)"
    bash ./h1159_fillpin.sh; frc=$?
    note "[fill] h1159_fillpin.sh rc=$frc"
    [ "$frc" -eq 0 ] || fail=1
    ;;

fillreg)
    # fill FIRST on the pristine host (the new assertion needs load<1.0), then
    # the regress set (d4chk is a correctness check -- load-insensitive).
    note "== h1156 closing gate [fillreg] rev=$REV =="
    note "  $(stamp)"
    bash ./h1159_fillpin.sh; frc=$?
    note "[fill] h1159_fillpin.sh rc=$frc (0=pass/declined 1=band-fail 2=fault)"
    [ "$frc" -eq 0 ] || fail=1
    echo "---- regress body ----" | tee -a "$LOG"
    regress_body
    ;;

*) echo "usage: $0 [main|regress|fill|fillreg]" >&2; exit 2 ;;
esac

if [ "$fail" -ne 0 ]; then
    note "== h1156 [$ARM] DECISION: BAND EXIT / FAULT (see the !! rows above) rev=$REV =="
    exit 1
fi
note "== h1156 [$ARM] DECISION: GREEN (every asserted cell inside band; apparatus clean) rev=$REV =="
exit 0
