#!/bin/bash
# h1168 -- the closing gate of the h1160-h1169 round, at build_rev fd7df0e94.
#
# The round shipped ONE dev change since 98ed54a09: h1165's behavior-neutral
# refactor that moves the file-lifetime fd-keyed caches onto hlthunk_session
# (gaudi-hlthunk-session.{h,cpp}, gaudi-scal-stream.cpp). Outputs must be
# IDENTICAL, so every h1156 pin must read UNMOVED within band and the
# determinism hash should still be fa0b13e311c4763d.
#
# This is a copy of h1156_probe.sh with ONE apparatus fix: the 16K fill pin now
# requires a quiet 1m AND 5m host loadavg (< 1.0 both) BEFORE the fill runs.
# h1156's fillreg took its fill at 1m 0.81 but 5m 1.10 and read 301.4 s (a
# 21 % over-read, band-FAIL); the 5m gate is the correction the round's fill
# pin needs (a loaded absolute is a SKIP, never a FAIL). The fill is run only
# when both quiet rows hold; otherwise it is SKIPped and recorded.
#
# Two invocations, each <= 2 27B loads (the 14 GB host wedges on a third):
#   ./h1168_probe.sh fillreg   fill (only if 1m AND 5m quiet) -> d4chk -> determinism
#   ./h1168_probe.sh main      1B cells (4x1B) -> battery -> 27B nk1 ladder
#                              (-d 0,4096,16384) -> 27B nk0 d0
#
# Pins (unchanged from h1156 @ 98ed54a09): battery 1057/1057 2/2, d4chk 0/129,
# determinism 8/8 = fa0b13e311c4763d, ladder 13.61/8.75/3.31 (d0 pin 13.52
# +-1.18 %, d4096 dual-band 8.64 +-1.18 % / 8.75 +-2.7 %, d16384 3.31),
# nk0 d0 9.77 (pin 9.79 +-1.18 %), 1B Q4/Q8 d0 ratio 0.916 +-0.7 %,
# 1B Q8 d512 67.63 +-0.7 %, fill wall 249.0 +-2 % / thread-equiv 3.76 +-5 % /
# busy 6 (all fill rows load-gated).
#
# Exit: 0 = every asserted cell inside band + apparatus green; 1 = a named band
# exit / fault (still fetches all logs; the DECISION line names it).
set -u
[ -d /mnt/build_gaudi ] || { echo "h1168: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
ARM="${1:-main}"
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1168_${ARM}.$REV.log"; : > "$LOG"

M27=models/Qwen3.8-27B-q4.gguf
M1Q8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1Q4=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf

# 1B pins (docker-gaudi/1b_pins.def)
RATIO_T=0.916;  RATIO_BAND=0.70
Q8D512_T=67.63; D512_BAND=0.70
# 27B pins (h1132)
LAD_D0=13.52; LAD_D4096=8.64; LAD_D16384=3.31; LAD_BAND=1.18
D4096_WIDE=8.75; D4096_WIDE_BAND=2.7
NK0_D0=9.79
# determinism: the h1156 hash; this round's refactor is behavior-neutral, so an
# identical output sequence must reproduce it.
DET_HASH=fa0b13e311c4763d
# fill pin (docker-gaudi/fill_pins.def)
FILL_WALL=249.0; FILL_WALL_BAND=2.0
FILL_THR=3.76;   FILL_THR_BAND=5.0
FILL_BUSY=6

FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device|segmentation'
load1() { awk '{print $1}' /proc/loadavg; }
load5() { awk '{print $2}' /proc/loadavg; }
stamp() { echo "host: load $(load1) (5m $(awk '{print $2}' /proc/loadavg) 15m $(awk '{print $3}' /proc/loadavg))  $(grep MemAvailable /proc/meminfo)"; }
wait_clean() { local i=0 max="${1:-24}" l; while [ "$i" -lt "$max" ]; do l=$(load1); awk "BEGIN{exit !($l < 1.0)}" && return 0; sleep 5; i=$((i+1)); done; return 1; }
# fill gate: 1m AND 5m BOTH < 1.0 (the h1156 lesson: a 1m-clean / 5m-loaded
# fill over-read 21 %). Bounded wait; returns 1 if not quiet.
fill_quiet_gate() {
    local i=0 max="${1:-72}"
    while [ "$i" -lt "$max" ]; do
        awk -v a="$(load1)" -v b="$(load5)" 'BEGIN{exit !(a<1.0 && b<1.0)}' && return 0
        sleep 5; i=$((i+1))
    done
    return 1
}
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
    D4="$OUT/h1168_d4chk.$REV.log"
    env GGML_GAUDI_D4_Q4=1 GGML_GAUDI_D4_Q4_CHECK=1 timeout 1200 ./llama-cli \
        -m "$M27" -c 512 -p France -n 1 -ngl 99 -nkvo -lm dio -st --temp 0 \
        </dev/null > "$D4" 2>&1
    drc=$?
    nchk=$(grep -c 'gaudi-d4chk' "$D4")
    nbad=$(grep 'gaudi-d4chk' "$D4" | grep -cE 'up bad [1-9]|gate bad [1-9]')
    nctl=$(grep 'gaudi-d4chk' "$D4" | grep -cE 'ctl bad [1-9]')
    note "[d4chk] rc=$drc self-checks=$nchk fused!=single=$nbad ctl-fail=$nctl  $(stamp)"
    if attest "$D4"; then :; else note "  !! d4chk: no hlthunk HL225 attestation"; fail=1; fi
    [ "$nchk" -eq 129 ] || { note "  !! d4chk self-checks $nchk != 129 (the check did not engage as pinned)"; fail=1; }
    [ "$nbad" -eq 0 ]   || { note "  !! d4chk $nbad fused!=single"; fail=1; }
    [ "$nctl" -eq 0 ]   || { note "  !! d4chk $nctl control fails"; fail=1; }

    # ---- determinism 8/8 on the 1B Q8_0 (guard non-empty; hash vs h1156) -----
    echo "=== determinism (1B Q8_0, 8/8) ===" | tee -a "$LOG"
    DET="$OUT/h1168_det.$REV.log"
    env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL="$M1Q8" P1_RUNS=8 P1_TOK=64 \
        ./p1_race.sh -c 512 > "$DET" 2>&1
    trc=$?
    grep -aE '^run |determinism:' "$DET" | sed 's/^/   /' | tee -a "$LOG"
    note "[det] rc=$trc"
    if grep -aq 'determinism: OK (8/8 = ' "$DET" && ! grep -aq 'e3b0c442' "$DET"; then
        hash=$(grep -aoE '8/8 = [0-9a-f]+' "$DET" | head -1 | sed 's/.*= //')
        if [ "$hash" = "$DET_HASH" ]; then
            note "  DET    8/8 deterministic ($hash) == h1156; behavior-neutral refactor reproduced  PASS"
        else
            note "  !! DET hash $hash != h1156 $DET_HASH -- the behavior-neutral refactor moved an output; NAME this to fd7df0e94 (REAL finding)"; fail=1
        fi
    else
        note "  !! DET not 8/8 or an empty-generation hash -- a real regression, name the flip"; fail=1
    fi
}

case "$ARM" in
main)
    note "== h1168 closing gate [main] rev=$REV =="
    note "  $(stamp)"

    # ---- PART A: 1B cells first (host idle) ----------------------------------
    L0=$(load1); CLEAN0=0; awk "BEGIN{exit !($L0 < 1.0)}" && CLEAN0=1
    note "[1b] pre-run load=$L0 clean=$CLEAN0 (asserts need load<1.0; a loaded cell is SKIP)"

    declare -A VAL=() CLEAN=() ATTEST=()
    for cell in q8:0 q4:0 q8:512 q4:512; do
        tag=${cell%%:*}; d=${cell##*:}
        if [ "$tag" = q8 ]; then M="$M1Q8"; else M="$M1Q4"; fi
        LB="$OUT/h1168_1b_${tag}_d${d}.$REV.log"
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

    # RATIO assertion -- the RATIO is load-INVARIANT (1b_pins.def: 0.916 clean,
    # 0.918 loaded, both in band), so it is asserted whenever BOTH d0 values are
    # present and attested. The d0 ABSOLUTES are never asserted (a loaded d0
    # absolute is a SKIP, recorded only) -- this is the h1142 discipline the task
    # names ("assert ratio 0.916, SKIP a loaded d0 absolute").
    if [ -n "${VAL[q8:0]:-}" ] && [ -n "${VAL[q4:0]:-}" ] \
       && [ "${ATTEST[q8:0]:-0}" -eq 1 ] && [ "${ATTEST[q4:0]:-0}" -eq 1 ]; then
        r=$(awk -v a="${VAL[q4:0]}" -v b="${VAL[q8:0]}" 'BEGIN{printf "%.4f", a/b}')
        cl="both clean"; { [ "${CLEAN[q8:0]:-0}" -eq 1 ] && [ "${CLEAN[q4:0]:-0}" -eq 1 ]; } || cl="loaded pair (ratio is load-invariant)"
        if inband "$r" "$RATIO_T" "$RATIO_BAND"; then
            note "  RATIO  Q4/Q8 d0 = $r  (pin $RATIO_T +-${RATIO_BAND}%; $cl)  PASS"
        else
            note "  RATIO  Q4/Q8 d0 = $r  OUTSIDE $RATIO_T +-${RATIO_BAND}%  FAIL ($cl -- a named flip of the only load-invariant d0 comparison)"; fail=1
        fi
        note "  d0 abs Q8=${VAL[q8:0]} Q4=${VAL[q4:0]}  (record only; never asserted)"
    else
        note "  RATIO  Q4/Q8 d0 -- SKIP (a d0 value missing or unattested; recorded)"
    fi
    # d512 assertion -- load-INSENSITIVE (1b_pins.def: 67.53 across load 0.93-1.93),
    # asserted whenever present and attested.
    if [ -n "${VAL[q8:512]:-}" ] && [ "${ATTEST[q8:512]:-0}" -eq 1 ]; then
        v="${VAL[q8:512]}"
        if inband "$v" "$Q8D512_T" "$D512_BAND"; then
            note "  D512   Q8 d512 = $v  (pin $Q8D512_T +-${D512_BAND}%)  PASS"
        else
            note "  D512   Q8 d512 = $v  OUTSIDE $Q8D512_T +-${D512_BAND}%  FAIL (d512 is load-insensitive -- a real move)"; fail=1
        fi
    else
        note "  D512   Q8 d512 -- SKIP (value missing or unattested; recorded)"
    fi

    # ---- PART B: smoke + battery --------------------------------------------
    ./gaudi-bringup smoke > "$OUT/h1168_smoke.$REV.log" 2>&1
    if grep -aq 'card: HL' "$OUT/h1168_smoke.$REV.log"; then note "  smoke OK  $(stamp)"
    else note "  !! smoke: no attestation"; fail=1; fi

    ./test-backend-ops test -b GAUDI0 > "$OUT/h1168_battery.$REV.log" 2>&1
    brc=$?
    bfail=$(grep -ac FAIL "$OUT/h1168_battery.$REV.log" 2>/dev/null || true)
    note "  battery rc=$brc FAIL=$bfail  $(stamp)"
    grep -aE 'tests passed|backends passed' "$OUT/h1168_battery.$REV.log" | tail -2 | sed 's/^/   /' | tee -a "$LOG"
    grep -aq '1057/1057 tests passed' "$OUT/h1168_battery.$REV.log" && grep -aq '2/2 backends passed' "$OUT/h1168_battery.$REV.log" && [ "$brc" -eq 0 ] \
        || { note "  !! battery not 1057/1057 2/2 rc=0"; fail=1; }

    # ---- 27B -nkvo 1 three-point ladder (ONE load) --------------------------
    L1="$OUT/h1168_27b_nk1_ladder.$REV.log"; E1="$OUT/h1168_27b_nk1_ladder.$REV.err"
    env GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M27" -p 0 -n 128 -r 3 -ngl 99 -nkvo 1 -lm dio \
        -d 0,4096,16384 > "$L1" 2> "$E1"
    lrc=$?
    note "[27b nk1 -d 0,4096,16384] rc=$lrc  $(stamp)"
    grep -Eq "$FAULT_RE" "$E1" && { note "  !! FAULT 27b nk1"; fail=1; }
    grep -aE 'tg128 @|tg128 \|' "$L1" | sed 's/^/   /' | tee -a "$LOG"
    if attest "$L1" "$E1"; then :; else note "  !! 27b nk1: no hlthunk HL225 attestation"; fail=1; fi
    d0=$(nth_value "$L1" 1); d4=$(nth_value "$L1" 2); d16=$(nth_value "$L1" 3)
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
        note "  LADDER d4096 = $d4  RE-PIN (outside old $LAD_D4096 +-${LAD_BAND}%, inside widened $D4096_WIDE +-${D4096_WIDE_BAND}%)  PASS/RE-PIN"
    else
        note "  LADDER d4096 = $d4  OUTSIDE BOTH old $LAD_D4096 +-${LAD_BAND}% and widened $D4096_WIDE +-${D4096_WIDE_BAND}%  FAIL (named band exit)"; fail=1
    fi

    # ---- 27B -nkvo 0 d0 arm -------------------------------------------------
    L0B="$OUT/h1168_27b_nk0.$REV.log"; E0="$OUT/h1168_27b_nk0.$REV.err"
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
    note "== h1168 closing gate [regress] rev=$REV =="
    note "  $(stamp)"
    regress_body
    ;;

fill)
    note "== h1168 closing gate [fill] rev=$REV =="
    note "  $(stamp)"
    if fill_quiet_gate 72; then
        note "  [fill] host quiet (1m=$(load1) 5m=$(load5) < 1.0) -- running the pinned fill"
        bash ./h1159_fillpin.sh; frc=$?
        note "[fill] h1159_fillpin.sh rc=$frc (0=pass/declined 1=band-fail 2=fault)"
        [ "$frc" -eq 0 ] || fail=1
    else
        note "  [fill] SKIP -- host not quiet after wait (1m=$(load1) 5m=$(load5)); recorded, not asserted, not run"
    fi
    ;;

fillreg)
    # fill FIRST on the pristine host, but ONLY if BOTH 1m AND 5m are < 1.0
    # (h1156 read 301.4 s at a 1m-clean / 5m-loaded start). Then the regress
    # set (d4chk is a correctness check -- load-insensitive).
    note "== h1168 closing gate [fillreg] rev=$REV =="
    note "  $(stamp)"
    if fill_quiet_gate 72; then
        note "  [fill] host quiet (1m=$(load1) 5m=$(load5) < 1.0) -- running the pinned fill"
        bash ./h1159_fillpin.sh; frc=$?
        note "[fill] h1159_fillpin.sh rc=$frc (0=pass/declined 1=band-fail 2=fault)"
        [ "$frc" -eq 0 ] || fail=1
    else
        note "  [fill] SKIP -- host not quiet after wait (1m=$(load1) 5m=$(load5)); recorded, not asserted, not run"
    fi
    echo "---- regress body ----" | tee -a "$LOG"
    regress_body
    ;;

*) echo "usage: $0 [main|regress|fill|fillreg]" >&2; exit 2 ;;
esac

if [ "$fail" -ne 0 ]; then
    note "== h1168 [$ARM] DECISION: BAND EXIT / FAULT (see the !! rows above) rev=$REV =="
    exit 1
fi
note "== h1168 [$ARM] DECISION: GREEN (every asserted cell inside band; apparatus clean) rev=$REV =="
exit 0
