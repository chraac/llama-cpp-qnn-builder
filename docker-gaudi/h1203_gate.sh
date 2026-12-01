#!/bin/bash
# h1203 -- ship gate for the scalar l2-norm SCALE fold, RE-PINNED at the merged
# tree (57beb7a23, origin/master 1f1e6cb26 merged in). The fold default is now
# ON (GGML_GAUDI_RMS_NORM_SCALE_S: "0" is the same-binary OFF A/B; unset/empty
# = ON). The fold is dispatch-only and bitwise -- it must not move the shipped
# -nkvo 1 text, the 1B (no GDN tower), or the battery. It SHOULD help decode.
#
# Three arms (one device invocation each):
#   ./h1203_gate.sh apparatus  1B cells (fold ON) + 1B fold-OFF A/B -> battery -> determinism
#   ./h1203_gate.sh scell      27B S-cell A/B (text on/off + bench on,off,off,on)
#   ./h1203_gate.sh ladder     27B -nkvo 1 d0,4096,16384 + -nkvo 0 d0 + d4chk (fold ON)
#
# Baselines:
#   27B @ 8a7a20bff FOLD-OFF (h1202 ladder): 14.30 / 9.08 / 3.37 / nk0 10.05,
#     d4chk 129/0/0.  Old h1132 pins: 13.52/8.64/3.31, nk0 9.79.
#   1B @ 8a7a20bff FOLD-OFF (h1202 apparatus): Q8 109.11 / Q4 104.72 (ratio
#     0.9598) / Q8 d512 69.50.  Old h1139 pins: 110.49 / 101.23 (0.916) / 67.63.
#   Battery @ 8a7a20bff: 1225/1234 (9 fail).  Merged tree baseline: 1215/1224
#     (same 9 fail).  After the h1203 refusal: 1195/1195 + a recorded refusal
#     set (9 + their variant families), 2/2 backends.
#   Text S = b9b2f7f502141027 (both fold arms must match; drift from the merge's
#     unicode/jinja changes is a tree fact, but the TWO ARMS MUST BE EQUAL).
#
# Rule: a downward ladder exit, a red battery/det/d4chk, a 1B fold-ON != OFF
# move, or the two text arms differing -> fail. An UPWARD ladder exit vs the
# old pin -> re-pin (record), NOT a failure (the fold helps decode; the tree
# also drifted up).
set -u
[ -d /mnt/build_gaudi ] || { echo "h1203: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
ARM="${1:-apparatus}"
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1203_${ARM}.$REV.log"; : > "$LOG"

M27=models/Qwen3.8-27B-q4.gguf
M1Q8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1Q4=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
PROMPT="Once upon a time there was a machine that could"
REF_S=b9b2f7f502141027

# 1B re-pin targets (h1139 old pin; 8a7a20bff fold-off baseline for context)
RATIO_T=0.916;  RATIO_BAND=0.70      # Q4/Q8 tg128 d0 ratio, old pin
Q8D512_T=67.63; D512_BAND=0.70       # Q8 d512, old pin
ONOFF_BAND=1.5                       # 1B fold ON vs OFF: same binary, must be inert
# 27B ladder old h1132 pins and the 8a7a20bff fold-off baseline (context)
LAD_D0=13.52; LAD_D4096=8.64; LAD_D16384=3.31; LAD_BAND=1.18
NK0_D0=9.79
BOFF_D0=14.30; BOFF_D4096=9.08; BOFF_D16384=3.37; BOFF_NK0=10.05

FOLD_OFF="GGML_GAUDI_RMS_NORM_SCALE_S=0"
FOLD_ON=""                            # default is now ON

FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device|segmentation|PAGE_FAULT|ggml_abort|prepared pass submission failed'
load1() { awk '{print $1}' /proc/loadavg; }
stamp() { echo "host: load $(load1) (5m $(awk '{print $2}' /proc/loadavg) 15m $(awk '{print $3}' /proc/loadavg))  $(grep MemAvailable /proc/meminfo)"; }
wait_clean() { local i=0 max="${1:-24}" l; while [ "$i" -lt "$max" ]; do l=$(load1); awk "BEGIN{exit !($l < 1.0)}" && return 0; sleep 5; i=$((i+1)); done; return 1; }
cell_value() { grep -aE 'tg128' "$1" | tail -1 | awk -F'|' '{print $(NF-1)}' | grep -oE '[0-9]+\.[0-9]+' | head -1; }
nth_value() { grep -aE 'tg128' "$1" | sed -n "${2}p" | awk -F'|' '{print $(NF-1)}' | grep -oE '[0-9]+\.[0-9]+' | head -1; }
# row_val <log> <rowlabel>  -- the value from the row whose last table cell == label
row_val() { grep -aE "\\| *$2 *\\|" "$1" | tail -1 | awk -F'|' '{print $(NF-1)}' | grep -oE '[0-9]+\.[0-9]+' | head -1; }
attest() { local f ok=1; for f in "$@"; do grep -aq 'MOCK launcher' "$f" && return 1; done
           for f in "$@"; do grep -aq 'hlthunk launcher: card "HL225"' "$f" && ok=0; done; return $ok; }
inband() { awk -v v="$1" -v t="$2" -v p="$3" 'BEGIN{ lo=t*(1-p/100); hi=t*(1+p/100); exit !(v>=lo && v<=hi) }'; }
split_census() {  # split_census <log> <label>
    echo "----- split census [$2] -----" | tee -a "$LOG"
    if ! grep -qaE '## SPLIT #' "$1" 2>/dev/null; then
        echo "  (NO '## SPLIT #' markers -- SCHED_DEBUG dump absent)" | tee -a "$LOG"; return
    fi
    grep -aoE '## SPLIT #[0-9]+' "$1" | grep -oE '[0-9]+$' \
      | awk '{ if ($1==0) { if (n) print n; n=1 } else n++ } END { if (n) print n }' \
      | sort -n | uniq -c | awk '{ printf "  %d graph(s): %d splits/graph\n", $1, $2 }' | tee -a "$LOG"
}

fail=0
note() { echo "$@" | tee -a "$LOG"; }

case "$ARM" in
apparatus)
    note "== h1203 [apparatus] 1B (fold ON + OFF A/B) + battery + determinism  rev=$REV =="
    note "  $(stamp)"

    # ---- PART A: 1B cells, fold ON (default), then a q8 d0 fold-OFF A/B ------
    declare -A VAL=() CLEAN=()
    run1b() {  # run1b <tag:d> <model> <fold_env> <tag>
        local tag="$1" M="$2" xenv="$3" outtag="$4"
        local LB="$OUT/h1203_1b_${outtag}.$REV.log"
        if wait_clean 24; then preL=$(load1); isclean=1; else preL=$(load1); isclean=0; fi
        note "  [1b $outtag] pre load=$preL clean=$isclean  $(stamp)"
        # shellcheck disable=SC2086
        env $xenv GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M" -p 0 -n 128 -r 5 -ngl 99 -nkvo 1 -lm dio -d "$d" \
            > "$LB" 2>&1
        local rc=$? v att=0; attest "$LB" && att=1
        v=$(cell_value "$LB")
        VAL[$outtag]="${v:-}"; CLEAN[$outtag]=$isclean
        local state="assert-eligible"; [ "$isclean" -eq 1 ] || state="SKIP (load>=1.0)"
        [ "$att" -eq 1 ] || { state="FAULT (no hlthunk HL225 / MOCK)"; fail=1; }
        note "[1b $outtag] rc=$rc value=${v:-NONE} post-load=$(load1) attest=$att  $state"
        grep -aE 'tg128' "$LB" | sed 's/^/   /' | tee -a "$LOG"
    }
    for cell in q8:0 q4:0 q8:512 q4:512; do
        tag=${cell%%:*}; d=${cell##*:}
        if [ "$tag" = q8 ]; then M="$M1Q8"; else M="$M1Q4"; fi
        run1b "$cell" "$M" "$FOLD_ON" "${tag}_d${d}"
    done
    # fold-OFF q8 d0: the 1B has no GDN tower -> the fold is inert; ON must == OFF
    d=0; run1b "q8:0" "$M1Q8" "$FOLD_OFF" "q8_d0_off"

    # ratio (both ON) -- re-pin vs old pin; a move here is the TREE (fold is common)
    if [ "${CLEAN[q8_d0]:-0}" -eq 1 ] && [ "${CLEAN[q4_d0]:-0}" -eq 1 ] \
       && [ -n "${VAL[q8_d0]:-}" ] && [ -n "${VAL[q4_d0]:-}" ]; then
        r=$(awk -v a="${VAL[q4_d0]}" -v b="${VAL[q8_d0]}" 'BEGIN{printf "%.4f", a/b}')
        if inband "$r" "$RATIO_T" "$RATIO_BAND"; then note "  RATIO  Q4/Q8 d0 = $r  (old pin $RATIO_T +-${RATIO_BAND}%)  in band"
        else note "  RATIO  Q4/Q8 d0 = $r  vs old pin $RATIO_T +-${RATIO_BAND}%  RE-PIN (tree drift; 8a7a20bff off=0.9598)"; fi
    else note "  RATIO  SKIP (a d0 cell was not clean at load<1.0)"; fi
    if [ "${CLEAN[q8_d512]:-0}" -eq 1 ] && [ -n "${VAL[q8_d512]:-}" ]; then
        v="${VAL[q8_d512]}"
        if inband "$v" "$Q8D512_T" "$D512_BAND"; then note "  D512   Q8 d512 = $v  (old pin $Q8D512_T +-${D512_BAND}%)  in band"
        else note "  D512   Q8 d512 = $v  vs old pin $Q8D512_T +-${D512_BAND}%  RE-PIN (tree drift; 8a7a20bff off=69.50)"; fi
    else note "  D512   SKIP (not clean at load<1.0)"; fi
    # the ONLY hard 1B assertion: fold ON vs OFF on the SAME binary (q8 d0)
    if [ "${CLEAN[q8_d0]:-0}" -eq 1 ] && [ "${CLEAN[q8_d0_off]:-0}" -eq 1 ] \
       && [ -n "${VAL[q8_d0]:-}" ] && [ -n "${VAL[q8_d0_off]:-}" ]; then
        dd=$(awk -v a="${VAL[q8_d0]}" -v b="${VAL[q8_d0_off]}" 'BEGIN{printf "%+.2f", (a-b)/b*100}')
        if awk -v d="$dd" -v p="$ONOFF_BAND" 'BEGIN{exit !(d<=p && d>=-p)}'; then
            note "  ONvsOFF Q8 d0 fold ON=${VAL[q8_d0]} OFF=${VAL[q8_d0_off]} ($dd %)  inert -- PASS"
        else
            note "  !! ONvsOFF Q8 d0 fold ON=${VAL[q8_d0]} OFF=${VAL[q8_d0_off]} ($dd %) OUTSIDE +-${ONOFF_BAND}% -- the fold MOVED the 1B"; fail=1
        fi
    else note "  ONvsOFF Q8 d0 -- SKIP (a cell not clean at load<1.0)"; fi

    # ---- PART B: smoke + battery (merged-tree honest set) --------------------
    ./gaudi-bringup smoke > "$OUT/h1203_smoke.$REV.log" 2>&1
    if grep -aq 'card: HL' "$OUT/h1203_smoke.$REV.log"; then note "  smoke OK  $(stamp)"
    else note "  !! smoke: no attestation"; fail=1; fi

    BAT="$OUT/h1203_battery.$REV.log"
    ./test-backend-ops test -b GAUDI0 > "$BAT" 2>&1
    brc=$?
    passed=$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$BAT" | tail -1)
    note "  battery rc=$brc  [$passed]  $(stamp)"
    grep -aE 'tests passed|backends passed' "$BAT" | tail -2 | sed 's/^/   /' | tee -a "$LOG"
    # the refusal set (MUL_MAT / MUL_MAT_FUSION the backend now declines)
    refused=$(grep -aE 'MUL_MAT(_FUSION)?\(' "$BAT" | grep -ac 'not supported')
    refused_prec=$(grep -aE 'MUL_MAT_PREC_SRC1_' "$BAT" | grep -ac 'not supported')
    refused_scale=$(grep -aE 'scale_gran=[12]' "$BAT" | grep -ac 'not supported')
    note "  REFUSED total(MUL_MAT*)=$refused  PREC_SRC1*=$refused_prec  scale_gran[12]*=$refused_scale"
    # gate: rc==0 AND 2/2 backends AND no "Failing tests:" list
    if [ "$brc" -eq 0 ] && grep -aq '2/2 backends passed' "$BAT" && ! grep -aq 'Failing tests:' "$BAT"; then
        note "  battery GREEN (rc=0, 2/2 backends, no failing-tests list)"
    else
        note "  !! battery NOT green (rc=$brc / backends / failing list)"; fail=1
    fi

    # ---- determinism 8/8 on the 1B Q8_0 -------------------------------------
    DET="$OUT/h1203_det.$REV.log"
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
    note "== h1203 [scell] 27B S-cell A/B (-nkvo 1, PASS_CACHE=1, no claim env)  rev=$REV =="
    note "  $(stamp)"

    run_text() {  # run_text <tag> <fold_env>
        local tag="$1" xenv="$2"
        local O="$OUT/h1203_scell_text_${tag}.$REV.out" E="$OUT/h1203_scell_text_${tag}.$REV.err"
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
        echo "$tag $sha" >> "$OUT/h1203_scell_shas.$REV.txt"
        split_census "$E" "text_$tag (shipped -nkvo 1)"
        note "  post $(stamp)"
    }

    run_bench() {  # run_bench <tag> <fold_env>
        local tag="$1" xenv="$2"
        local L="$OUT/h1203_scell_bench_${tag}.$REV.log" E="$OUT/h1203_scell_bench_${tag}.$REV.err"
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

    : > "$OUT/h1203_scell_shas.$REV.txt"
    run_text on  "$FOLD_ON"      # default (ON)
    run_text off "$FOLD_OFF"
    run_bench on1  "$FOLD_ON"
    run_bench off1 "$FOLD_OFF"
    run_bench off2 "$FOLD_OFF"
    run_bench on2  "$FOLD_ON"

    # ---- text: the two arms MUST be equal (the fold is bitwise) -------------
    on_sha=$(awk '$1=="on"{print $2}'  "$OUT/h1203_scell_shas.$REV.txt")
    off_sha=$(awk '$1=="off"{print $2}' "$OUT/h1203_scell_shas.$REV.txt")
    note "  TEXT on=$on_sha off=$off_sha ref=$REF_S"
    if [ -z "$on_sha" ] || [ -z "$off_sha" ]; then
        note "  !! TEXT sha missing (an arm produced no text)"; fail=1
    elif [ "$on_sha" != "$off_sha" ]; then
        note "  !! TEXT arms DIFFER -- the fold is NOT bitwise on the shipped path"; fail=1
    elif [ "$on_sha" = "$REF_S" ]; then
        note "  TEXT_MATCH=REF (both arms $REF_S)  PASS"
    else
        note "  TEXT both arms EQUAL ($on_sha) but != REF_S -- TREE drift (merge unicode/jinja); fold bitwise PASS"
    fi

    # ---- delta: tg16 (decode) and pp512, ON avg vs OFF avg -------------------
    b() { echo "$OUT/h1203_scell_bench_$1.$REV.log"; }
    on_tg=$( awk -v a="$(row_val "$(b on1)" tg16)" -v c="$(row_val "$(b on2)" tg16)" 'BEGIN{if(a&&c) printf "%.3f",(a+c)/2}')
    off_tg=$(awk -v a="$(row_val "$(b off1)" tg16)" -v c="$(row_val "$(b off2)" tg16)" 'BEGIN{if(a&&c) printf "%.3f",(a+c)/2}')
    on_pp=$( awk -v a="$(row_val "$(b on1)" pp512)" -v c="$(row_val "$(b on2)" pp512)" 'BEGIN{if(a&&c) printf "%.3f",(a+c)/2}')
    off_pp=$(awk -v a="$(row_val "$(b off1)" pp512)" -v c="$(row_val "$(b off2)" pp512)" 'BEGIN{if(a&&c) printf "%.3f",(a+c)/2}')
    d_tg=$(awk -v o="$on_tg" -v f="$off_tg" 'BEGIN{if(f) printf "%+.2f",(o-f)/f*100}')
    d_pp=$(awk -v o="$on_pp" -v f="$off_pp" 'BEGIN{if(f) printf "%+.2f",(o-f)/f*100}')
    note "  SCELL_DELTA  tg16 on=$on_tg off=$off_tg  ($d_tg %)   pp512 on=$on_pp off=$off_pp  ($d_pp %)"
    awk -v d="$d_tg" 'BEGIN{exit !(d>=0)}' || { note "  !! SCELL tg16 DOWN ($d_tg %) -- revert the flip"; fail=1; }
    awk -v d="$d_pp" 'BEGIN{exit !(d>=-0.5)}' || { note "  !! SCELL pp512 DOWN ($d_pp %) beyond -0.5% -- revert"; fail=1; }
    ;;

ladder)
    note "== h1203 [ladder] 27B nk1 d0/4096/16384 + nk0 d0 + d4chk (fold ON)  rev=$REV =="
    note "  8a7a20bff FOLD-OFF baseline: d0 $BOFF_D0 / d4096 $BOFF_D4096 / d16384 $BOFF_D16384 / nk0 $BOFF_NK0"
    note "  $(stamp)"

    L1="$OUT/h1203_27b_nk1_ladder.$REV.log"; E1="$OUT/h1203_27b_nk1_ladder.$REV.err"
    env GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M27" -p 0 -n 128 -r 3 -ngl 99 -nkvo 1 -lm dio \
        -d 0,4096,16384 > "$L1" 2> "$E1"
    lrc=$?
    note "[27b nk1 -d 0,4096,16384] rc=$lrc  $(stamp)"
    grep -Eq "$FAULT_RE" "$E1" && { note "  !! FAULT 27b nk1"; fail=1; }
    grep -aE 'tg128 @|tg128 \|' "$L1" | sed 's/^/   /' | tee -a "$LOG"
    attest "$L1" "$E1" || { note "  !! 27b nk1: no hlthunk HL225 attestation"; fail=1; }
    d0=$(nth_value "$L1" 1); d4=$(nth_value "$L1" 2); d16=$(nth_value "$L1" 3)
    lad_eval() {  # lad_eval <label> <value> <pin> <foldoff_baseline>
        local lbl="$1" v="$2" t="$3" base="$4"
        if [ -z "$v" ]; then note "  LADDER $lbl = NONE  !! no row"; fail=1; return; fi
        local lo hi; lo=$(awk -v t="$t" -v p="$LAD_BAND" 'BEGIN{printf "%.3f",t*(1-p/100)}')
        hi=$(awk -v t="$t" -v p="$LAD_BAND" 'BEGIN{printf "%.3f",t*(1+p/100)}')
        local vsbase; vsbase=$(awk -v v="$v" -v b="$base" 'BEGIN{if(b) printf "%+.2f",(v-b)/b*100}')
        if awk -v v="$v" -v lo="$lo" 'BEGIN{exit !(v<lo)}'; then
            note "  LADDER $lbl = $v  BELOW old pin $t-$lo (DOWN) vs fold-off baseline $base ($vsbase %)  !! DOWNWARD -> inspect (tree or fold)"
            # A DOWN vs the OLD pin is only a fold failure if it is ALSO below the
            # fold-OFF baseline on THIS tree; we do not have that here, so record
            # loudly. The 1B ON==OFF test and the S-cell delta bound the fold.
            fail=1
        elif awk -v v="$v" -v hi="$hi" 'BEGIN{exit !(v>hi)}'; then
            note "  LADDER $lbl = $v  (old pin $t band [$lo,$hi])  UP -> RE-PIN (vs old pin $(awk -v v="$v" -v t="$t" 'BEGIN{printf "%+.2f",(v-t)/t*100}') %; vs fold-off $base $vsbase %)  [not a failure: the fold helps decode]"
        else
            note "  LADDER $lbl = $v  (old pin $t band [$lo,$hi]; vs fold-off $base $vsbase %)  in band"
        fi
    }
    lad_eval d0     "$d0"  "$LAD_D0"     "$BOFF_D0"
    lad_eval d4096  "$d4"  "$LAD_D4096"  "$BOFF_D4096"
    lad_eval d16384 "$d16" "$LAD_D16384" "$BOFF_D16384"

    L0B="$OUT/h1203_27b_nk0.$REV.log"; E0="$OUT/h1203_27b_nk0.$REV.err"
    env GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M27" -p 0 -n 128 -r 3 -ngl 99 -nkvo 0 -lm dio -d 0 \
        > "$L0B" 2> "$E0"
    nrc=$?
    note "[27b nk0 d0] rc=$nrc  $(stamp)"
    grep -Eq "$FAULT_RE" "$E0" && { note "  !! FAULT 27b nk0"; fail=1; }
    attest "$L0B" "$E0" || { note "  !! 27b nk0: no hlthunk HL225 attestation"; fail=1; }
    grep -aE 'tg128' "$L0B" | sed 's/^/   /' | tee -a "$LOG"
    lad_eval nk0d0 "$(cell_value "$L0B")" "$NK0_D0" "$BOFF_NK0"

    # ---- d4chk: 27B fused-vs-single in-run oracle ----------------------------
    echo "=== d4chk (27B pair, D4_Q4=1, -n 1) ===" | tee -a "$LOG"
    D4="$OUT/h1203_d4chk.$REV.log"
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
    note "== h1203 [$ARM] DECISION: FAIL / DOWNWARD EXIT / FAULT (see !! rows) rev=$REV =="
    exit 1
fi
note "== h1203 [$ARM] DECISION: GREEN rev=$REV =="
exit 0
