#!/bin/bash
# h1149 -- the closing attribution gate of the h1140-h1149 round.
#
# The round shipped NO perf-moving dev change (h1143 registered the sim gtests
# as ctest cases, +4 lines of kernels/CMakeLists.txt; h1144/h1145 are card-free
# compose/doc edits). So this gate must read UNMOVED within band against the
# round's own re-pins. It runs in TWO invocations (the 27B is 14.63 GiB on a
# 14 GB host; ~2 loads per container):
#
#   ./h1149_probe.sh main     1B cells (4 x 1B) -> battery -> 27B -nkvo 1
#                             ladder -d 0,4096,16384 -> 27B -nkvo 0 d0.
#   ./h1149_probe.sh regress  27B d4chk (fused-vs-single, 129 checks) ->
#                             1B determinism 8/8.
#
# ORDER: the 1B cells run FIRST, before any 27B load poisons the shared host
# (h1132/h1139). A 1B d0 cell taken at load(1m) >= 1.0 is a SKIP, never a pass
# (the d0 ABSOLUTE is load-clamped); the ASSERTION is the Q4/Q8 d0 RATIO plus
# the load-insensitive d512 (docker-gaudi/1b_pins.def).
#
# Pins (1B: docker-gaudi/1b_pins.def, h1139 @ a478efd44; 27B: h1132 @ a478efd44):
#   1B  Q8 d0 110.49 (record)  Q4 d0 101.23 (record)  ratio 0.916 +-0.70%
#        Q8 d512 67.63 +-0.70%  (all load<1.0 else SKIP)
#   27B nk1 d0 13.52 / d4096 8.64 / d16384 3.31  each +-1.18%
#   27B nk0 d0 9.79 +-1.18%
#
# Attribution: the run is stamped with build_rev.txt; a_dispatch-moving exit is
# a named flip, an upward one a re-pin (h1114's rule). Downward with no dev
# change -> a named flip/revert.
#
# Exit: 0 = every asserted cell inside band and the apparatus green; 1 = a
# named band exit (still fetches all logs; the DECISION line names it).
set -u
[ -d /mnt/build_gaudi ] || { echo "h1149: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
ARM="${1:-main}"
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1149_${ARM}.$REV.log"; : > "$LOG"

M27=models/Qwen3.8-27B-q4.gguf
M1Q8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1Q4=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf

# 1B pins (docker-gaudi/1b_pins.def)
RATIO_T=0.916;  RATIO_BAND=0.70
Q8D512_T=67.63; D512_BAND=0.70
# 27B pins (h1132)
LAD_D0=13.52; LAD_D4096=8.64; LAD_D16384=3.31; LAD_BAND=1.18
NK0_D0=9.79

FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device|segmentation'
load1() { awk '{print $1}' /proc/loadavg; }
stamp() { echo "host: load $(load1) (5m $(awk '{print $2}' /proc/loadavg) 15m $(awk '{print $3}' /proc/loadavg))  $(grep MemAvailable /proc/meminfo)"; }
wait_clean() { local i=0 max="${1:-24}" l; while [ "$i" -lt "$max" ]; do l=$(load1); awk "BEGIN{exit !($l < 1.0)}" && return 0; sleep 5; i=$((i+1)); done; return 1; }
# cell_value <log> -- the t/s from the single tg128 row (value before +-)
cell_value() { grep -aE 'tg128' "$1" | tail -1 | awk -F'|' '{print $(NF-1)}' | grep -oE '[0-9]+\.[0-9]+' | head -1; }
# nth_value <log> <n> -- the n'th tg128 row's t/s (ladder depths, in table order)
nth_value() { grep -aE 'tg128' "$1" | sed -n "${2}p" | awk -F'|' '{print $(NF-1)}' | grep -oE '[0-9]+\.[0-9]+' | head -1; }
# attest <file...> -> 1 if the hlthunk HL225 launcher ran and no MOCK
# (llama-bench sends INFO logs -- incl. the launcher banner -- to stderr, so a
# 27B arm whose stderr is split into a .err must pass BOTH the log and the err)
attest() { local f ok=1; for f in "$@"; do grep -aq 'MOCK launcher' "$f" && return 1; done
           for f in "$@"; do grep -aq 'hlthunk launcher: card "HL225"' "$f" && ok=0; done; return $ok; }
inband() { # value target band_pct -> 0 if |v-t|/t <= band/100
    awk -v v="$1" -v t="$2" -v p="$3" 'BEGIN{ lo=t*(1-p/100); hi=t*(1+p/100); exit !(v>=lo && v<=hi) }'
}

fail=0
note() { echo "$@" | tee -a "$LOG"; }

case "$ARM" in
main)
    note "== h1149 closing gate [main] rev=$REV =="
    note "  $(stamp)"

    # ---- PART A: 1B cells first (host idle) ----------------------------------
    L0=$(load1); CLEAN0=0; awk "BEGIN{exit !($L0 < 1.0)}" && CLEAN0=1
    note "[1b] pre-run load=$L0 clean=$CLEAN0 (asserts need load<1.0; a loaded cell is SKIP)"

    declare -A VAL=() CLEAN=() ATTEST=()
    for cell in q8:0 q4:0 q8:512 q4:512; do
        tag=${cell%%:*}; d=${cell##*:}
        if [ "$tag" = q8 ]; then M="$M1Q8"; else M="$M1Q4"; fi
        LB="$OUT/h1149_1b_${tag}_d${d}.$REV.log"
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
    ./gaudi-bringup smoke > "$OUT/h1149_smoke.$REV.log" 2>&1
    if grep -aq 'card: HL' "$OUT/h1149_smoke.$REV.log"; then note "  smoke OK  $(stamp)"
    else note "  !! smoke: no attestation"; fail=1; fi

    ./test-backend-ops test -b GAUDI0 > "$OUT/h1149_battery.$REV.log" 2>&1
    brc=$?
    bfail=$(grep -ac FAIL "$OUT/h1149_battery.$REV.log" 2>/dev/null || true)
    note "  battery rc=$brc FAIL=$bfail  $(stamp)"
    grep -aE 'tests passed|backends passed' "$OUT/h1149_battery.$REV.log" | tail -2 | sed 's/^/   /' | tee -a "$LOG"
    grep -aq '1057/1057 tests passed' "$OUT/h1149_battery.$REV.log" && grep -aq '2/2 backends passed' "$OUT/h1149_battery.$REV.log" && [ "$brc" -eq 0 ] \
        || { note "  !! battery not 1057/1057 2/2 rc=0"; fail=1; }

    # ---- 27B -nkvo 1 three-point ladder (ONE load) --------------------------
    L1="$OUT/h1149_27b_nk1_ladder.$REV.log"; E1="$OUT/h1149_27b_nk1_ladder.$REV.err"
    env GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M27" -p 0 -n 128 -r 3 -ngl 99 -nkvo 1 -lm dio \
        -d 0,4096,16384 > "$L1" 2> "$E1"
    lrc=$?
    note "[27b nk1 -d 0,4096,16384] rc=$lrc  $(stamp)"
    grep -Eq "$FAULT_RE" "$E1" && { note "  !! FAULT 27b nk1"; fail=1; }
    grep -aE 'tg128 @|tg128 \|' "$L1" | sed 's/^/   /' | tee -a "$LOG"
    if attest "$L1" "$E1"; then :; else note "  !! 27b nk1: no hlthunk HL225 attestation"; fail=1; fi
    d0=$(nth_value "$L1" 1); d4=$(nth_value "$L1" 2); d16=$(nth_value "$L1" 3)
    for pair in "d0:$d0:$LAD_D0" "d4096:$d4:$LAD_D4096" "d16384:$d16:$LAD_D16384"; do
        lbl=${pair%%:*}; rest=${pair#*:}; val=${rest%%:*}; tgt=${rest##*:}
        if [ -n "$val" ] && inband "$val" "$tgt" "$LAD_BAND"; then note "  LADDER $lbl = $val  (pin $tgt +-${LAD_BAND}%)  PASS"
        else note "  LADDER $lbl = ${val:-NONE}  OUTSIDE $tgt +-${LAD_BAND}%  FAIL"; fail=1; fi
    done

    # ---- 27B -nkvo 0 d0 arm -------------------------------------------------
    L0B="$OUT/h1149_27b_nk0.$REV.log"; E0="$OUT/h1149_27b_nk0.$REV.err"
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
    note "== h1149 closing gate [regress] rev=$REV =="
    note "  $(stamp)"

    # ---- d4chk: 27B fused-vs-single in-run oracle (h40/h41 arm) --------------
    echo "=== d4chk (27B pair, D4_Q4=1, -n 1) ===" | tee -a "$LOG"
    D4="$OUT/h1149_d4chk.$REV.log"
    # NB llama-cli's -nkvo is BOOLEAN (llama-bench's is numeric): '-nkvo 1'
    # makes "1" a positional arg. Pass the bare flag then -lm dio (h40/h41).
    env GGML_GAUDI_D4_Q4=1 GGML_GAUDI_D4_Q4_CHECK=1 timeout 1200 ./llama-cli \
        -m "$M27" -c 512 -p France -n 1 -ngl 99 -nkvo -lm dio -st --temp 0 \
        </dev/null > "$D4" 2>&1
    drc=$?
    nchk=$(grep -c 'gaudi-d4chk' "$D4")
    nbad=$(grep 'gaudi-d4chk' "$D4" | grep -cE 'up bad [1-9]|gate bad [1-9]')
    nctl=$(grep 'gaudi-d4chk' "$D4" | grep -cE 'ctl bad [1-9]')
    note "[d4chk] rc=$drc self-checks=$nchk fused!=single=$nbad ctl-fail=$nctl  $(stamp)"
    if attest "$D4"; then :; else note "  !! d4chk: no hlthunk HL225 attestation"; fail=1; fi
    # the count is a function of the token schedule (h70); assert n>=100 and 0 bad
    [ "$nchk" -ge 100 ] || { note "  !! d4chk self-checks $nchk < 100 (the check did not engage)"; fail=1; }
    [ "$nbad" -eq 0 ]   || { note "  !! d4chk $nbad fused!=single"; fail=1; }
    [ "$nctl" -eq 0 ]   || { note "  !! d4chk $nctl control fails"; fail=1; }

    # ---- determinism 8/8 on the 1B Q8_0 (guard non-empty) -------------------
    echo "=== determinism (1B Q8_0, 8/8) ===" | tee -a "$LOG"
    DET="$OUT/h1149_det.$REV.log"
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
    ;;

depth)
    # one tighter re-read of the noisy d4096 cell (h1149: a depth cell that is
    # off while d0/d16384 hold is depth-specific, not a dev move -- re-read once)
    note "== h1149 [depth] d0/d4096 re-read (-r 5) rev=$REV =="
    note "  $(stamp)"
    LD="$OUT/h1149_27b_depth_reread.$REV.log"; ED="$OUT/h1149_27b_depth_reread.$REV.err"
    env GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M27" -p 0 -n 128 -r 5 -ngl 99 -nkvo 1 -lm dio \
        -d 0,4096 > "$LD" 2> "$ED"
    drc=$?
    note "[27b depth re-read -d 0,4096 -r 5] rc=$drc  $(stamp)"
    grep -Eq "$FAULT_RE" "$ED" && { note "  !! FAULT depth re-read"; fail=1; }
    if attest "$LD" "$ED"; then :; else note "  !! depth re-read: no hlthunk HL225 attestation"; fail=1; fi
    grep -aE 'tg128 @|tg128 \|' "$LD" | sed 's/^/   /' | tee -a "$LOG"
    d0=$(nth_value "$LD" 1); d4=$(nth_value "$LD" 2)
    if [ -n "$d0" ] && inband "$d0" "$LAD_D0" "$LAD_BAND"; then note "  DEPTH d0 = $d0  (pin $LAD_D0 +-${LAD_BAND}%)  PASS"; else note "  DEPTH d0 = ${d0:-NONE}  OUTSIDE $LAD_D0 +-${LAD_BAND}%  FAIL"; fail=1; fi
    if [ -n "$d4" ] && inband "$d4" "$LAD_D4096" "$LAD_BAND"; then note "  DEPTH d4096 = $d4  (pin $LAD_D4096 +-${LAD_BAND}%)  PASS"; else note "  DEPTH d4096 = ${d4:-NONE}  OUTSIDE $LAD_D4096 +-${LAD_BAND}%  -- a stable upward move is a re-pin"; fail=1; fi
    ;;

*) echo "usage: $0 [main|regress|depth]" >&2; exit 2 ;;
esac

if [ "$fail" -ne 0 ]; then
    note "== h1149 [$ARM] DECISION: BAND EXIT / FAULT (see the !! rows above) rev=$REV =="
    exit 1
fi
note "== h1149 [$ARM] DECISION: GREEN (every asserted cell inside band; apparatus clean) rev=$REV =="
exit 0
