#!/bin/bash
# h1202 -- ship gate for the scalar l2-norm SCALE fold, at the FLIPPED default
# (GGML_GAUDI_RMS_NORM_SCALE_S default ON: absent/empty/anything-but-"0" is ON,
# "0" is the same-binary A/B). The fold is dispatch-only and bitwise -- it must
# not move the shipped -nkvo 1 text (b9b2f7f502141027), the 1B (no GDN tower),
# or the battery. It SHOULD help decode (the ladder d0/nk0 move UP -> re-pin).
#
# Three arms (one device invocation each; the 1B must run at host idle):
#   ./h1202_gate.sh apparatus  1B cells FIRST (load<1.0) -> battery -> determinism
#   ./h1202_gate.sh scell      27B S-cell A/B (text on/off + bench on,off,off,on)
#   ./h1202_gate.sh ladder     27B -nkvo 1 d0,4096,16384 + -nkvo 0 d0 + d4chk
#
# Pins: 27B 13.52 / 8.64 / 3.31 / nk0 9.79 (h1132); 1B Q8 110.49 / Q4 101.23 /
# ratio 0.916 +-0.70 / Q8 d512 67.63 +-0.70 (h1139); battery 1057/1057 2/2;
# d4chk 0/129; determinism 8/8 non-empty. Text S = b9b2f7f502141027.
#
# Rule: a DOWNWARD ladder exit, a red battery/det/d4chk, or any 1B move -> fail
# (revert). An UPWARD ladder exit -> re-pin (record), NOT a failure.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1202: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
ARM="${1:-apparatus}"
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1202_${ARM}.$REV.log"; : > "$LOG"

M27=models/Qwen3.8-27B-q4.gguf
M1Q8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1Q4=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
PROMPT="Once upon a time there was a machine that could"
REF_S=b9b2f7f502141027

# 1B pins (docker-gaudi/1b_pins.def, h1139)
RATIO_T=0.916;  RATIO_BAND=0.70
Q8D512_T=67.63; D512_BAND=0.70
# 27B pins (h1132)
LAD_D0=13.52; LAD_D4096=8.64; LAD_D16384=3.31; LAD_BAND=1.18
NK0_D0=9.79

# the fold A/B arm: "0" is OFF (the literal), default (empty) is ON
FOLD_OFF="GGML_GAUDI_RMS_NORM_SCALE_S=0"
FOLD_ON=""

FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device|segmentation|PAGE_FAULT|ggml_abort|prepared pass submission failed'
load1() { awk '{print $1}' /proc/loadavg; }
stamp() { echo "host: load $(load1) (5m $(awk '{print $2}' /proc/loadavg) 15m $(awk '{print $3}' /proc/loadavg))  $(grep MemAvailable /proc/meminfo)"; }
wait_clean() { local i=0 max="${1:-24}" l; while [ "$i" -lt "$max" ]; do l=$(load1); awk "BEGIN{exit !($l < 1.0)}" && return 0; sleep 5; i=$((i+1)); done; return 1; }
cell_value() { grep -aE 'tg128' "$1" | tail -1 | awk -F'|' '{print $(NF-1)}' | grep -oE '[0-9]+\.[0-9]+' | head -1; }
nth_value() { grep -aE 'tg128' "$1" | sed -n "${2}p" | awk -F'|' '{print $(NF-1)}' | grep -oE '[0-9]+\.[0-9]+' | head -1; }
# row_tg <log> <rowlabel>  -- the value from the row whose last table cell == label
row_val() { grep -aE "\\| *$2 *\\|" "$1" | tail -1 | awk -F'|' '{print $(NF-1)}' | grep -oE '[0-9]+\.[0-9]+' | head -1; }
attest() { local f ok=1; for f in "$@"; do grep -aq 'MOCK launcher' "$f" && return 1; done
           for f in "$@"; do grep -aq 'hlthunk launcher: card "HL225"' "$f" && ok=0; done; return $ok; }
inband() { awk -v v="$1" -v t="$2" -v p="$3" 'BEGIN{ lo=t*(1-p/100); hi=t*(1+p/100); exit !(v>=lo && v<=hi) }'; }
# per-graph '## SPLIT #' counts (h1192/h1201 form) -- the shipped-path fold census
split_census() {  # split_census <log> <label>
    echo "----- split census [$2] -----" | tee -a "$LOG"
    if ! grep -qaE '## SPLIT #' "$1" 2>/dev/null; then
        echo "  (NO '## SPLIT #' markers -- SCHED_DEBUG dump absent)" | tee -a "$LOG"; return
    fi
    grep -aoE '## SPLIT #[0-9]+' "$1" | grep -oE '[0-9]+$' \
      | awk '{ if ($1==0) { if (n) print n; n=1 } else n++ } END { if (n) print n }' \
      | sort -n | uniq -c | awk '{ printf "  %d graph(s): %d splits/graph\n", $1, $2 }' | tee -a "$LOG"
}
# trim any ±0.00 suffix -> plain number
num() { echo "$1" | grep -oE '[0-9]+\.[0-9]+' | head -1; }

fail=0
note() { echo "$@" | tee -a "$LOG"; }

case "$ARM" in
apparatus)
    note "== h1202 [apparatus] 1B + battery + determinism  rev=$REV =="
    note "  $(stamp)"

    # ---- PART A: 1B cells FIRST (host idle; loaded cell = SKIP, never a pass) --
    L0=$(load1); CLEAN0=0; awk "BEGIN{exit !($L0 < 1.0)}" && CLEAN0=1
    note "[1b] pre-run load=$L0 clean=$CLEAN0 (asserts need load<1.0; a loaded d0 is SKIP)"
    declare -A VAL=() CLEAN=() ATTEST=()
    for cell in q8:0 q4:0 q8:512 q4:512; do
        tag=${cell%%:*}; d=${cell##*:}
        if [ "$tag" = q8 ]; then M="$M1Q8"; else M="$M1Q4"; fi
        LB="$OUT/h1202_1b_${tag}_d${d}.$REV.log"
        if wait_clean 24; then preL=$(load1); isclean=1; else preL=$(load1); isclean=0; fi
        note "  [1b $tag d$d] pre load=$preL clean=$isclean  $(stamp)"
        env GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M" -p 0 -n 128 -r 5 -ngl 99 -nkvo 1 -lm dio -d "$d" \
            > "$LB" 2>&1
        rc=$?
        v=$(cell_value "$LB"); att=0; attest "$LB" && att=1
        VAL[$cell]="${v:-}"; CLEAN[$cell]=$isclean; ATTEST[$cell]=$att
        state="assert-eligible"; [ "$isclean" -eq 1 ] || state="SKIP (load>=1.0)"
        [ "$att" -eq 1 ] || { state="FAULT (no hlthunk HL225 / MOCK)"; fail=1; }
        note "[1b $tag d$d] rc=$rc value=${v:-NONE} post-load=$(load1) attest=$att  $state"
        grep -aE 'tg128' "$LB" | sed 's/^/   /' | tee -a "$LOG"
    done
    if [ "${CLEAN[q8:0]:-0}" -eq 1 ] && [ "${CLEAN[q4:0]:-0}" -eq 1 ] \
       && [ -n "${VAL[q8:0]:-}" ] && [ -n "${VAL[q4:0]:-}" ]; then
        r=$(awk -v a="${VAL[q4:0]}" -v b="${VAL[q8:0]}" 'BEGIN{printf "%.4f", a/b}')
        if inband "$r" "$RATIO_T" "$RATIO_BAND"; then note "  RATIO  Q4/Q8 d0 = $r  (pin $RATIO_T +-${RATIO_BAND}%)  PASS"
        else note "  RATIO  Q4/Q8 d0 = $r  OUTSIDE $RATIO_T +-${RATIO_BAND}%  FAIL (clean pair moved -- a 1B move is a red flag)"; fail=1; fi
    else
        note "  RATIO  Q4/Q8 d0 -- SKIP (a d0 cell was not clean at load<1.0)"
    fi
    if [ "${CLEAN[q8:512]:-0}" -eq 1 ] && [ -n "${VAL[q8:512]:-}" ]; then
        v="${VAL[q8:512]}"
        if inband "$v" "$Q8D512_T" "$D512_BAND"; then note "  D512   Q8 d512 = $v  (pin $Q8D512_T +-${D512_BAND}%)  PASS"
        else note "  D512   Q8 d512 = $v  OUTSIDE $Q8D512_T +-${D512_BAND}%  FAIL (d512 is load-insensitive -- a real move)"; fail=1; fi
    else
        note "  D512   Q8 d512 -- SKIP (cell was not clean at load<1.0)"
    fi

    # ---- PART B: smoke + battery ---------------------------------------------
    ./gaudi-bringup smoke > "$OUT/h1202_smoke.$REV.log" 2>&1
    if grep -aq 'card: HL' "$OUT/h1202_smoke.$REV.log"; then note "  smoke OK  $(stamp)"
    else note "  !! smoke: no attestation"; fail=1; fi

    ./test-backend-ops test -b GAUDI0 > "$OUT/h1202_battery.$REV.log" 2>&1
    brc=$?
    bfail=$(grep -ac FAIL "$OUT/h1202_battery.$REV.log" 2>/dev/null || true)
    note "  battery rc=$brc FAIL=$bfail  $(stamp)"
    grep -aE 'tests passed|backends passed' "$OUT/h1202_battery.$REV.log" | tail -2 | sed 's/^/   /' | tee -a "$LOG"
    grep -aq '1057/1057 tests passed' "$OUT/h1202_battery.$REV.log" && grep -aq '2/2 backends passed' "$OUT/h1202_battery.$REV.log" && [ "$brc" -eq 0 ] \
        || { note "  !! battery not 1057/1057 2/2 rc=0"; fail=1; }

    # ---- determinism 8/8 on the 1B Q8_0 (guard non-empty) ---------------------
    DET="$OUT/h1202_det.$REV.log"
    env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL="$M1Q8" P1_RUNS=8 P1_TOK=64 \
        ./p1_race.sh -c 512 > "$DET" 2>&1
    trc=$?
    grep -aE '^run |determinism:' "$DET" | sed 's/^/   /' | tee -a "$LOG"
    note "[det] rc=$trc"
    if grep -aq 'determinism: OK (8/8 = ' "$DET" && ! grep -aq 'e3b0c442' "$DET"; then
        note "  DET    8/8 deterministic ($(grep -aoE '8/8 = [0-9a-f]+' "$DET" | head -1))  PASS"
    else
        note "  !! DET not 8/8 or an empty-generation hash -- a real regression"; fail=1
    fi
    ;;

scell)
    note "== h1202 [scell] 27B S-cell A/B (-nkvo 1, PASS_CACHE=1, no claim env)  rev=$REV =="
    note "  $(stamp)"

    run_text() {  # run_text <tag> <fold_env>; asserts TEXT sha == REF_S
        local tag="$1" xenv="$2"
        local O="$OUT/h1202_scell_text_${tag}.$REV.out" E="$OUT/h1202_scell_text_${tag}.$REV.err"
        note "===================== TEXT $tag  FOLD=<$xenv> ====================="
        note "  pre $(stamp)"
        # shellcheck disable=SC2086
        env $xenv GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_LAUNCH_TIMING=1 GGML_SCHED_DEBUG=2 \
            timeout 900 ./llama-cli -m "$M27" -c 512 -p "$PROMPT" -n 64 --ignore-eos \
            -ngl 99 -nkvo --temp 0 -st \
            > "$O" 2> "$E" < /dev/null
        local rc=$?
        grep -aE 'eval time|prompt eval time|tokens per second' "$E" | tail -4 | sed 's/^/  PERF /' | tee -a "$LOG"
        grep -Eq "$FAULT_RE" "$E" && { note "  !! FAULT text_$tag"; fail=1; }
        if [ "$(wc -c < "$O")" -lt 10 ]; then note "  ERRDUMP[$tag]:"; head -20 "$E" | sed 's/^/    /' | tee -a "$LOG"; fi
        local sha
        sha=$(tr -d '\r' < "$O" | sed -E 's/\x1b\[[0-9;]*m//g' \
              | sed -n "/^> Once upon a time/,\$p" | grep -v '^\[ Prompt' | sha256sum | cut -c1-16)
        note "  TEXT_SHA_$tag=$sha  (ref=$REF_S)  rc=$rc"
        if [ "$sha" = "$REF_S" ]; then note "  TEXT_MATCH_$tag=REF"; else note "  !! TEXT_MATCH_$tag=OTHER (the fold is not bitwise on the shipped path)"; fail=1; fi
        split_census "$E" "text_$tag (shipped -nkvo 1)"
        note "  post $(stamp)"
    }

    run_bench() {  # run_bench <tag> <fold_env>
        local tag="$1" xenv="$2"
        local L="$OUT/h1202_scell_bench_${tag}.$REV.log" E="$OUT/h1202_scell_bench_${tag}.$REV.err"
        note "===================== BENCH $tag  FOLD=<$xenv>  (-p 32,128,512 -n 16 -r 5 -nkvo 1) ====================="
        note "  pre $(stamp)"
        # shellcheck disable=SC2086
        env $xenv GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_LAUNCH_TIMING=1 \
            timeout 900 ./llama-bench -m "$M27" -p 32,128,512 -n 16 -r 5 -ngl 99 -nkvo 1 -lm dio -v \
            > "$L" 2> "$E"
        local rc=$?
        grep -Eq "$FAULT_RE" "$E" && { note "  !! FAULT bench_$tag"; fail=1; }
        if ! grep -qE '\| *[0-9]+ *\|' "$L"; then
            note "  ERRDUMP[$tag] (tail):"; tail -30 "$E" | sed 's/^/    /' | tee -a "$LOG"; fail=1
        fi
        note "----- bench rows [$tag] -----"
        grep -aE '\| *[0-9]+ *\|' "$L" | sed "s/^/  [$tag] /" | tee -a "$LOG"
        attest "$L" "$E" || { note "  !! bench_$tag: no hlthunk HL225 attestation"; fail=1; }
        note "  post $(stamp)"
    }

    # text both arms (default ON vs "0" OFF) -- both must stay b9b2f7f502141027
    run_text on  "$FOLD_ON"
    run_text off "$FOLD_OFF"
    # reversed bench: on, off, off, on
    run_bench on1  "$FOLD_ON"
    run_bench off1 "$FOLD_OFF"
    run_bench off2 "$FOLD_OFF"
    run_bench on2  "$FOLD_ON"

    # ---- delta: tg16 (decode) and pp512, ON avg vs OFF avg ---------------------
    b() { echo "$OUT/h1202_scell_bench_$1.$REV.log"; }
    on_tg=$( awk -v a="$(row_val "$(b on1)" tg16)" -v c="$(row_val "$(b on2)" tg16)" 'BEGIN{if(a&&c) printf "%.3f",(a+c)/2}')
    off_tg=$(awk -v a="$(row_val "$(b off1)" tg16)" -v c="$(row_val "$(b off2)" tg16)" 'BEGIN{if(a&&c) printf "%.3f",(a+c)/2}')
    on_pp=$( awk -v a="$(row_val "$(b on1)" pp512)" -v c="$(row_val "$(b on2)" pp512)" 'BEGIN{if(a&&c) printf "%.3f",(a+c)/2}')
    off_pp=$(awk -v a="$(row_val "$(b off1)" pp512)" -v c="$(row_val "$(b off2)" pp512)" 'BEGIN{if(a&&c) printf "%.3f",(a+c)/2}')
    d_tg=$(awk -v o="$on_tg" -v f="$off_tg" 'BEGIN{if(f) printf "%+.2f",(o-f)/f*100}')
    d_pp=$(awk -v o="$on_pp" -v f="$off_pp" 'BEGIN{if(f) printf "%+.2f",(o-f)/f*100}')
    note "  SCELL_DELTA  tg16 on=$on_tg off=$off_tg  ($d_tg %)   pp512 on=$on_pp off=$off_pp  ($d_pp %)"
    # tg16 must NOT go down (the fold helps decode); pp512 must not regress
    awk -v d="$d_tg" 'BEGIN{exit !(d>=0)}' || { note "  !! SCELL tg16 DOWN ($d_tg %) -- revert the flip"; fail=1; }
    awk -v d="$d_pp" 'BEGIN{exit !(d>=-0.5)}' || { note "  !! SCELL pp512 DOWN ($d_pp %) beyond -0.5% -- revert"; fail=1; }
    ;;

ladder)
    note "== h1202 [ladder] 27B nk1 d0/4096/16384 + nk0 d0 + d4chk  rev=$REV =="
    note "  $(stamp)"

    L1="$OUT/h1202_27b_nk1_ladder.$REV.log"; E1="$OUT/h1202_27b_nk1_ladder.$REV.err"
    env GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M27" -p 0 -n 128 -r 3 -ngl 99 -nkvo 1 -lm dio \
        -d 0,4096,16384 > "$L1" 2> "$E1"
    lrc=$?
    note "[27b nk1 -d 0,4096,16384] rc=$lrc  $(stamp)"
    grep -Eq "$FAULT_RE" "$E1" && { note "  !! FAULT 27b nk1"; fail=1; }
    grep -aE 'tg128 @|tg128 \|' "$L1" | sed 's/^/   /' | tee -a "$LOG"
    attest "$L1" "$E1" || { note "  !! 27b nk1: no hlthunk HL225 attestation"; fail=1; }
    d0=$(nth_value "$L1" 1); d4=$(nth_value "$L1" 2); d16=$(nth_value "$L1" 3)
    # three-valued: DOWN -> fail; UP -> re-pin; in band -> PASS
    lad_eval() {  # lad_eval <label> <value> <pin>
        local lbl="$1" v="$2" t="$3"
        if [ -z "$v" ]; then note "  LADDER $lbl = NONE  !! no row"; fail=1; return; fi
        local lo hi; lo=$(awk -v t="$t" -v p="$LAD_BAND" 'BEGIN{printf "%.3f",t*(1-p/100)}')
        hi=$(awk -v t="$t" -v p="$LAD_BAND" 'BEGIN{printf "%.3f",t*(1+p/100)}')
        if awk -v v="$v" -v lo="$lo" 'BEGIN{exit !(v<lo)}'; then
            note "  LADDER $lbl = $v  BELOW $t-$lo (DOWN)  !! DOWNWARD EXIT -> revert the flip"; fail=1
        elif awk -v v="$v" -v hi="$hi" 'BEGIN{exit !(v>hi)}'; then
            awk -v v="$v" -v t="$t" -v lo="$lo" -v hi="$hi" -v lbl="$lbl" 'BEGIN{printf "  LADDER %s = %s  (pin %s band [%s,%s])  UP -> RE-PIN (%+.2f%%)  [not a failure: the fold helps decode]\n", lbl, v, t, lo, hi, (v-t)/t*100}' | tee -a "$LOG"
        else
            note "  LADDER $lbl = $v  (pin $t band [$lo,$hi])  PASS (in band)"
        fi
    }
    lad_eval d0     "$d0"  "$LAD_D0"
    lad_eval d4096  "$d4"  "$LAD_D4096"
    lad_eval d16384 "$d16" "$LAD_D16384"

    L0B="$OUT/h1202_27b_nk0.$REV.log"; E0="$OUT/h1202_27b_nk0.$REV.err"
    env GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M27" -p 0 -n 128 -r 3 -ngl 99 -nkvo 0 -lm dio -d 0 \
        > "$L0B" 2> "$E0"
    nrc=$?
    note "[27b nk0 d0] rc=$nrc  $(stamp)"
    grep -Eq "$FAULT_RE" "$E0" && { note "  !! FAULT 27b nk0"; fail=1; }
    attest "$L0B" "$E0" || { note "  !! 27b nk0: no hlthunk HL225 attestation"; fail=1; }
    grep -aE 'tg128' "$L0B" | sed 's/^/   /' | tee -a "$LOG"
    lad_eval nk0d0 "$(cell_value "$L0B")" "$NK0_D0"

    # ---- d4chk: 27B fused-vs-single in-run oracle ----------------------------
    echo "=== d4chk (27B pair, D4_Q4=1, -n 1) ===" | tee -a "$LOG"
    D4="$OUT/h1202_d4chk.$REV.log"
    env GGML_GAUDI_D4_Q4=1 GGML_GAUDI_D4_Q4_CHECK=1 timeout 1200 ./llama-cli \
        -m "$M27" -c 512 -p France -n 1 -ngl 99 -nkvo -lm dio -st --temp 0 \
        </dev/null > "$D4" 2>&1
    drc=$?
    nchk=$(grep -c 'gaudi-d4chk' "$D4")
    nbad=$(grep 'gaudi-d4chk' "$D4" | grep -cE 'up bad [1-9]|gate bad [1-9]')
    nctl=$(grep 'gaudi-d4chk' "$D4" | grep -cE 'ctl bad [1-9]')
    note "[d4chk] rc=$drc self-checks=$nchk fused!=single=$nbad ctl-fail=$nctl  $(stamp)"
    attest "$D4" || { note "  !! d4chk: no hlthunk HL225 attestation"; fail=1; }
    [ "$nchk" -ge 100 ] || { note "  !! d4chk self-checks $nchk < 100 (the check did not engage)"; fail=1; }
    [ "$nbad" -eq 0 ]   || { note "  !! d4chk $nbad fused!=single"; fail=1; }
    [ "$nctl" -eq 0 ]   || { note "  !! d4chk $nctl control fails"; fail=1; }
    ;;

*) echo "usage: $0 [apparatus|scell|ladder]" >&2; exit 2 ;;
esac

if [ "$fail" -ne 0 ]; then
    note "== h1202 [$ARM] DECISION: FAIL / DOWNWARD EXIT / FAULT (see !! rows) rev=$REV =="
    exit 1
fi
note "== h1202 [$ARM] DECISION: GREEN rev=$REV =="
exit 0
