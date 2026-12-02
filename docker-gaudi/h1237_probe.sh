#!/bin/bash
# h1237 -- items 0-3 (card, MODEL-FREE): can a READER-ONLY x_d elimination
# for the blk128 decode GEMV be EXACT under a NON-periodic scale pattern, and
# if so is it within 3 % of the shipped in-plane body at the production point?
#
#   s2            item 0 gate: (a) shipped k=8704 i=4 p=4 pattern off -> dump
#                 md5 8d087546... + header xd-pattern=0; (b) same with
#                 GAUDI_STAGE_XD_PATTERN=1 -> the verify line + a DIFFERENT md5;
#                 (c) formB k=17408 i=10 p=10 pattern 1 -> its xd-in-plane
#                 verify line shows plane == x_d at b0 and b(nb-1).
#   s3            item 1 witness: GAUDI_STAGE_BODY=xdrow at G=1 and G=3,
#                 k=8704, under both patterns (4 arms).
#   s4            item 2 dump gates: shipped / formB (control) / xr_a_dircast /
#                 xr_b_grpdircast / xr_c_bcast x pattern {0,1} x
#                 {k8704 i4 p4, k5120 i34 p16, k17408 i10 p10}.
#   s5 <body...>  item 3 price: the h1235 ladder, shipped / formB / <bodies>,
#                 medians [min,max] us, + an untimed Q8_TRACE arm per geometry.
#   all           s2 s3 s4 (s5 is a decision taken after reading s4: run it
#                 by hand with the exact candidates only).
#
# Bodies are substituted under the shipped kernel's name via
# GGML_GAUDI_KERNEL_PATH (the h1225/h1230/h1233b/h1236 zero-build recipe); the
# header always says gemv_q4_0_blk128shuf, so the object md5s in the identity
# block are the proof of which body ran. Every arm is ONE gaudi-bringup process
# (the knobs are read once per process).
# Every timed arm: GAUDI_STAGE_BODY=shuf RUNS=20 WARMUP=5 DCORE_MASK=0xF
# GGML_GAUDI_MIN_ITEMS_PER_PART=1 (the stage_probe kernel name lacks the
# ggml_gemv prefix, so the S13 min-items rule would otherwise collapse parts).
# GAUDI_STAGE_XD_IN_PLANE=1 ONLY for formB; GAUDI_STAGE_XD_PATTERN=1 ONLY in the
# pattern-1 arms; both are `env -u`'d in every other arm.
# Every in-container artefact lands under /mnt/run_logs/gaudi/ (the fetched
# tree), named by arm so nothing is overwritten.
#
# Usage: ./h1237_probe.sh s2|s3|s4|all|s5 <body...>
set -u

[ -d /mnt/build_gaudi ] || { echo "h1237: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1

MODE="${1:-all}"
case "$MODE" in
    all) DO_S2=1; DO_S3=1; DO_S4=1; DO_S5=0; shift $(( $# > 0 ? 1 : 0 )) ;;
    s2)  DO_S2=1; DO_S3=0; DO_S4=0; DO_S5=0; shift ;;
    s3)  DO_S2=0; DO_S3=1; DO_S4=0; DO_S5=0; shift ;;
    s4)  DO_S2=0; DO_S3=0; DO_S4=1; DO_S5=0; shift ;;
    s5)  DO_S2=0; DO_S3=0; DO_S4=0; DO_S5=1; shift ;;
    *) echo "usage: $0 s2|s3|s4|all|s5 <body...>" >&2; exit 1 ;;
esac

PFX=h1237
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/${PFX}_summary_${MODE}.$REV.log"; : > "$LOG"

KD=/mnt/build_gaudi/kernels
FB=/mnt/build_gaudi/kernels_h1232/formB
XRA=/mnt/build_gaudi/kernels_h1237/xr_a_dircast
XRB=/mnt/build_gaudi/kernels_h1237/xr_b_grpdircast
XRC=/mnt/build_gaudi/kernels_h1237/xr_c_bcast

HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|no usable device|device reset'
FAIL_RE='\[STAGE FAIL\]'
N=0; FAULTS=0; HARDSTOP=0; GATE_BAD=0
LAST_LOG=''; MED=''; MIN=''; MAX=''; TOT=''; TPC=''
HDR=''; VER_PAT=''; VER_IP=''

say() { echo "$@" | tee -a "$LOG"; }

# body -> substitution dir ; the in-plane knob only for formB
body_path() {
    case "$1" in
        shipped)         echo "$KD" ;;
        formB)           echo "$FB" ;;
        xr_a_dircast)    echo "$XRA" ;;
        xr_b_grpdircast) echo "$XRB" ;;
        xr_c_bcast)      echo "$XRC" ;;
        *)               echo "" ;;
    esac
}
body_knob() { [ "$1" = formB ] && echo 1 || echo 0; }

med_of()  { sed -n 's/^\[STAGE\] median \([0-9.]*\) us\/run.*/\1/p' "$1" | head -1; }
delta()   { awk -v a="$1" -v b="$2" 'BEGIN{if (a!="" && b!="") printf "%+.1f", a-b; else printf "NA"}'; }
pct()     { awk -v a="$1" -v b="$2" 'BEGIN{if (a ~ /^[0-9.]+$/ && b ~ /^[0-9.]+$/ && b+0!=0) printf "%+.2f", 100.0*(a-b)/b; else printf "NA"}'; }
dump_md5(){ md5sum "$1" 2>/dev/null | awk '{print $1}'; }

say "== $PFX mode=$MODE rev=$REV -- reader-only x_d elimination: exact under a non-periodic pattern? priced? =="
say "== object identity (in-container md5 / bytes; both LUT files must sit beside every object) =="
{
    md5sum ./gaudi-bringup ./libggml-gaudi.so
    for d in "$KD" "$FB" "$XRA" "$XRB" "$XRC"; do
        f="$d/gemv_q4_0_blk128shuf_gaudi2.o"
        printf '%s  %s\n' "$(dump_md5 "$f")" "$f"
        printf '  bytes=%s lut=%s lut32=%s\n' "$(stat -c %s "$f" 2>/dev/null || echo MISSING)" \
            "$([ -f "$d/tpc_func_lut.bin" ] && echo ok || echo MISSING)" \
            "$([ -f "$d/tpc_func_lut32.bin" ] && echo ok || echo MISSING)"
    done
    printf '%s  %s\n' "$(dump_md5 "$KD/xdrow_blk128_gaudi2.o")" "$KD/xdrow_blk128_gaudi2.o"
} | sed 's/^/  /' | tee -a "$LOG"

./gaudi-bringup smoke > "$OUT/${PFX}_${MODE}_smoke.$REV.log" 2>&1
if ! grep -aqE 'card: HL2' "$OUT/${PFX}_${MODE}_smoke.$REV.log"; then
    say "  !! smoke: no HL2 card"; exit 2
fi
say "  ATTEST $(grep -aoE 'hlthunk launcher: card [^|]*|card: HL[0-9]+ +dram: [0-9]+ MB +tpcs: [0-9]+' "$OUT/${PFX}_${MODE}_smoke.$REV.log" | head -1)"
say "  smoke OK ($(grep -aoE 'card: HL[0-9]+' "$OUT/${PFX}_${MODE}_smoke.$REV.log" | head -1))"

# --- one arm (one gaudi-bringup process) -----------------------------------
# run <tag> <body> <k> <items> <parts> <pattern 0|1> [EXTRA=VAL ...]
run() {
    local tag=$1 body=$2 k=$3 items=$4 parts=$5 pat=$6
    shift 6
    local -a extra=("$@")
    local path knob
    path=$(body_path "$body"); knob=$(body_knob "$body")
    local log="$OUT/${PFX}_${tag}.$REV.log"
    local -a E=(GGML_GAUDI_KERNEL_PATH="$path" GGML_GAUDI_MIN_ITEMS_PER_PART=1
                GAUDI_STAGE=4 GAUDI_STAGE_BODY=shuf
                GAUDI_STAGE_K="$k" GAUDI_STAGE_ITEMS="$items"
                GAUDI_STAGE_PARTS="$parts" GAUDI_STAGE_DCORE_MASK=0xF
                GAUDI_STAGE_RUNS=20 GAUDI_STAGE_WARMUP=5)
    [ "$knob" = 1 ] && E+=(GAUDI_STAGE_XD_IN_PLANE=1)
    [ "$pat" = 1 ] && E+=(GAUDI_STAGE_XD_PATTERN=1)
    [ "${#extra[@]}" -gt 0 ] && E+=("${extra[@]}")
    LAST_LOG=$log
    MED=''; MIN=''; MAX=''; TOT=''; TPC=''; HDR=''; VER_PAT=''; VER_IP=''
    env -u GAUDI_STAGE_XD_PATTERN -u GAUDI_STAGE_XD_IN_PLANE "${E[@]}" ./gaudi-bringup stage_probe > "$log" 2>&1
    local rc=$?
    N=$((N + 1))
    read -r MED MIN MAX TOT TPC < <(sed -n 's/^\[STAGE\] median \([0-9.]*\) us\/run (min \([0-9.]*\) max \([0-9.]*\)) | \([0-9.]*\) GB\/s total, \([0-9.]*\) GB\/s\/TPC.*/\1 \2 \3 \4 \5/p' "$log" | head -1)
    local flag=""
    HDR="$(grep -m1 '^\[STAGE\] body=' "$log")"
    VER_PAT="$(grep -m1 '^\[STAGE\] xd-pattern verify:' "$log")"
    VER_IP="$(grep -m1 '^\[STAGE\] xd-in-plane verify:' "$log")"
    if grep -Eq "$HARD_RE" "$log"; then
        flag="HARD-FAULT"; FAULTS=$((FAULTS + 1)); HARDSTOP=1
    elif grep -Eq "$FAIL_RE" "$log"; then
        flag="FAIL"; FAULTS=$((FAULTS + 1))
        grep -Eq 'STAGE FAIL\] (open|session attach|DRAM alloc|launcher)' "$log" && HARDSTOP=1
    elif [ -z "$path" ]; then
        flag="NOBODY"; FAULTS=$((FAULTS + 1))
    elif [ -z "${MED:-}" ]; then
        flag="NOVAL"; FAULTS=$((FAULTS + 1))
    elif ! printf '%s' "$HDR" | grep -q "xd-pattern=$pat"; then
        flag="VOID(pat)"; FAULTS=$((FAULTS + 1))
    elif [ "$knob" = 1 ]; then
        # formB must actually read the in-plane scale
        if ! printf '%s' "$HDR" | grep -q 'xd-in-plane=1' || [ -z "$VER_IP" ]; then
            flag="VOID(formB)"; FAULTS=$((FAULTS + 1))
        fi
    elif [ "$pat" = 1 ] && [ -z "$VER_PAT" ]; then
        flag="VOID(no verify line)"; FAULTS=$((FAULTS + 1))
    else
        # shipped / xr must read the ORDINARY x_d plane
        printf '%s' "$HDR" | grep -q 'xd-in-plane=0' || { flag="VOID(xd-in-plane)"; FAULTS=$((FAULTS + 1)); }
    fi
    printf "%-30s body=%-15s k=%-6s i=%-3s p=%-3s pat=%s med=%9s min=%8s max=%8s GB/s=%8s rc=%s %s\n" \
        "$tag" "$body" "$k" "$items" "$parts" "$pat" "${MED:-NOVAL}" "${MIN:--}" "${MAX:--}" "${TOT:--}" "$rc" "$flag" | tee -a "$LOG"
    say "HDR $HDR"
    [ -n "$VER_PAT" ] && say "VERP $VER_PAT"
    [ -n "$VER_IP" ] && say "VERI $VER_IP"
    say "MED $(grep -m1 '^\[STAGE\] median ' "$log")"
    say "LOGF $log"
    if [ "$HARDSTOP" = 1 ]; then
        say "!! HARD FAULT -- stopping the campaign (do not retry the arm)"
        say "[$PFX $MODE] STOPPED arms=$N faults=$FAULTS"
        exit 3
    fi
}

# --- the xdrow witness arm (GAUDI_STAGE_BODY=xdrow; one work item) ---------
# run_xdrow <tag> <G> <pattern 0|1>
run_xdrow() {
    local tag=$1 G=$2 pat=$3
    local log="$OUT/${PFX}_${tag}.$REV.log"
    local -a E=(GGML_GAUDI_KERNEL_PATH="$KD" GGML_GAUDI_MIN_ITEMS_PER_PART=1
                GAUDI_STAGE=4 GAUDI_STAGE_BODY=xdrow
                GAUDI_STAGE_K=8704 GAUDI_STAGE_ITEMS=1 GAUDI_STAGE_PARTS=1 GAUDI_STAGE_DCORE_MASK=0xF
                GAUDI_STAGE_XDROW_GROUP="$G"
                GAUDI_STAGE_RUNS=3 GAUDI_STAGE_WARMUP=1)
    [ "$pat" = 1 ] && E+=(GAUDI_STAGE_XD_PATTERN=1)
    LAST_LOG=$log
    MED=''; MIN=''; MAX=''; TOT=''; TPC=''; HDR=''; VER_PAT=''; VER_IP=''
    env -u GAUDI_STAGE_XD_PATTERN -u GAUDI_STAGE_XD_IN_PLANE "${E[@]}" ./gaudi-bringup stage_probe > "$log" 2>&1
    local rc=$?
    N=$((N + 1))
    HDR="$(grep -m1 '^\[STAGE\] body=' "$log")"
    VER_PAT="$(grep -m1 '^\[STAGE\] xd-pattern verify:' "$log")"
    local nlane nok flag=""
    nlane=$(grep -c '^\[STAGE\] xdrow lane=' "$log")
    nok=$(grep -c '^\[STAGE\] xdrow lane=.* ok=1$' "$log")
    if grep -Eq "$HARD_RE" "$log"; then
        flag="HARD-FAULT"; FAULTS=$((FAULTS + 1)); HARDSTOP=1
    elif grep -Eq "$FAIL_RE" "$log"; then
        flag="FAIL"; FAULTS=$((FAULTS + 1))
    elif [ "$nlane" != 64 ] || [ "$(grep -c '^\[STAGE\] xdrow cand=' "$log")" != 30 ]; then
        flag="INCOMPLETE"; FAULTS=$((FAULTS + 1))
    elif ! printf '%s' "$HDR" | grep -q "xd-pattern=$pat"; then
        flag="VOID(pat)"; FAULTS=$((FAULTS + 1))
    fi
    printf "%-30s body=xdrow G=%s pat=%s lane_ok=%s/64 rc=%s %s\n" "$tag" "$G" "$pat" "$nok" "$rc" "$flag" | tee -a "$LOG"
    say "HDR $HDR"
    say "XHDR $(grep -m1 '^\[STAGE\] xdrow group=' "$log")"
    [ -n "$VER_PAT" ] && say "VERP $VER_PAT"
    local c oklist badlist
    for c in 0 1 2; do
        # fields: [STAGE] xdrow cand=<c> N=<n> bits=.. val=.. expected=.. ok=<0|1>
        oklist=$(grep "^\[STAGE\] xdrow cand=$c " "$log" | awk '/ ok=1$/{printf "%s ", $4}')
        badlist=$(grep "^\[STAGE\] xdrow cand=$c " "$log" | awk '/ ok=0$/{printf "%s ", $4}')
        say "XCAND G=$G pat=$pat cand=$c ok=[${oklist% }] BAD=[${badlist% }]"
    done
    grep '^\[STAGE\] xdrow lane=' "$log" | sed -E 's/^\[STAGE\] xdrow //; s/^/XLANE G='"$G"' pat='"$pat"' /' | tee -a "$LOG"
    grep '^\[STAGE\] xdrow cand=' "$log" | sed -E 's/^\[STAGE\] xdrow //; s/^/XCANDROW G='"$G"' pat='"$pat"' /' | tee -a "$LOG"
    say "LOGF $log"
    if [ "$HARDSTOP" = 1 ]; then
        say "!! HARD FAULT -- stopping the campaign (do not retry the arm)"
        say "[$PFX $MODE] STOPPED arms=$N faults=$FAULTS"
        exit 3
    fi
}

# --- dump comparison -------------------------------------------------------
# G_cmp <a-body> <b-body> <pat> <k> <i>   (dumps are per body x pattern x geometry)
G_cmp() {
    local a=$1 b=$2 pat=$3 k=$4 i=$5
    local fa="$OUT/${PFX}_dump_${a}_pat${pat}_k${k}_i${i}.bin" fb="$OUT/${PFX}_dump_${b}_pat${pat}_k${k}_i${i}.bin"
    local sa sb ma mb res line ndiff w1
    sa=$(stat -c %s "$fa" 2>/dev/null || echo MISSING)
    sb=$(stat -c %s "$fb" 2>/dev/null || echo MISSING)
    ma=$(dump_md5 "$fa"); mb=$(dump_md5 "$fb")
    if [ ! -s "$fa" ] || [ ! -s "$fb" ]; then res=MISSING
    elif cmp -s "$fa" "$fb"; then res=SAME
    else res=DIFFER; fi
    line="S4 cand=$a ref=$b pat=$pat k=$k i=$i: $res cand_md5=${ma:0:8} ref_md5=${mb:0:8} bytes=$sa/$sb"
    if [ "$res" = DIFFER ]; then
        ndiff=$(cmp -l "$fa" "$fb" | wc -l)
        w1=$(( ( $(cmp -l "$fa" "$fb" | head -1 | awk '{print $1}') - 1 ) / 4 ))
        line="$line differing_words=$((ndiff / 4))/$((sa / 4)) first_word=$w1"
    fi
    say "$line"
    # DIFFER is the measurement (not a fault); a MISSING dump is a fault
    [ "$res" = MISSING ] && { FAULTS=$((FAULTS + 1)); return 2; }
    [ "$res" = SAME ] && return 0
    return 1
}

# ===========================================================================
if [ "$DO_S2" = 1 ]; then
    say "== S2: item 0 gate -- knob identity + pattern liveness =="
    DA="$OUT/${PFX}_dump_shipped_pat0_k8704_i4.bin"
    DB="$OUT/${PFX}_dump_shipped_pat1_k8704_i4.bin"
    run s2a_shipped_pat0 shipped 8704 4 4 0 "GAUDI_STAGE_DUMPFILE=$DA"
    ma=$(dump_md5 "$DA"); sa=$(stat -c %s "$DA" 2>/dev/null || echo MISSING)
    if [ "${ma:0:8}" = "8d087546" ] && printf '%s' "$HDR" | grep -q 'xd-pattern=0' && [ -z "$VER_PAT" ]; then
        say "S2a PASS shipped k=8704 i=4 p=4 pat=0: md5=$ma bytes=$sa (want 8d087546...) xd-pattern=0, no verify line"
    else
        say "S2a FAIL shipped k=8704 i=4 p=4 pat=0: md5=$ma bytes=$sa (want 8d087546...) HDR=[$HDR] VERP=[$VER_PAT] -- the knob changed the default bytes: STOP"
        GATE_BAD=1
    fi
    run s2b_shipped_pat1 shipped 8704 4 4 1 "GAUDI_STAGE_DUMPFILE=$DB"
    mb=$(dump_md5 "$DB"); sb=$(stat -c %s "$DB" 2>/dev/null || echo MISSING)
    if printf '%s' "$HDR" | grep -q 'xd-pattern=1' && [ -n "$VER_PAT" ] && [ "$mb" != "$ma" ] && [ -s "$DB" ]; then
        say "S2b PASS shipped k=8704 i=4 p=4 pat=1: md5=$mb bytes=$sb differs from pat0 ($ma) -- pattern live"
    else
        say "S2b FAIL pat=1: md5=$mb bytes=$sb vs pat0 $ma HDR=[$HDR] VERP=[$VER_PAT]"; GATE_BAD=1
    fi
    run s2c_formB_pat1 formB 17408 10 10 1 "GAUDI_STAGE_DUMPFILE=$OUT/${PFX}_dump_formB_pat1_k17408_i10.bin"
    # plane == x_d at b0 and b(nb-1): compare the two pairs on the verify line
    ip_ok=$(printf '%s\n' "$VER_IP" | awk '{
            for (i=1; i<=NF; i++) {
                if ($i ~ /^plane=/) { p[++n]=$i; sub(/^plane=/, "", p[n]) }
                if ($i ~ /^x_d=/)  { x[n]=$i;   sub(/^x_d=/,  "", x[n]) }
            }
            ok = (n==2 && p[1]==x[1] && p[2]==x[2] && p[1]!="" ) ? 1 : 0; print ok }')
    if printf '%s' "$HDR" | grep -q 'xd-in-plane=1' && [ "$ip_ok" = 1 ]; then
        say "S2c PASS formB k=17408 i=10 p=10 pat=1: plane == x_d at b0 and b(nb-1)"
    else
        say "S2c FAIL formB pat=1: HDR=[$HDR] VERI=[$VER_IP] ip_ok=$ip_ok"; GATE_BAD=1
    fi
    if [ "$GATE_BAD" = 1 ]; then
        say "S2 GATE FAILED -- the lane stops (item 0's knob or the stuffing is not what the plan assumes)"
        say "[$PFX $MODE] STOPPED arms=$N faults=$FAULTS gate_bad=$GATE_BAD"
        exit 2
    fi
    say "  S2 GATES PASS"
fi

# ===========================================================================
if [ "$DO_S3" = 1 ]; then
    say "== S3: item 1 witness -- xdrow_blk128, k=8704, G in {1,3}, both patterns =="
    run_xdrow s3_xdrow_G1_pat0 1 0
    run_xdrow s3_xdrow_G1_pat1 1 1
    run_xdrow s3_xdrow_G3_pat0 3 0
    run_xdrow s3_xdrow_G3_pat1 3 1
    # per-candidate tally across the two groups, per pattern
    for pat in 0 1; do
        for c in 0 1 2; do
            local_bad=""; local_ok=0; local_tot=0
            for G in 1 3; do
                lg="$OUT/${PFX}_s3_xdrow_G${G}_pat${pat}.$REV.log"
                b=$(grep "^\[STAGE\] xdrow cand=$c " "$lg" | awk '/ ok=0$/{printf "%s ", $4}')
                local_ok=$((local_ok + $(grep -c "^\[STAGE\] xdrow cand=$c .* ok=1$" "$lg")))
                local_tot=$((local_tot + $(grep -c "^\[STAGE\] xdrow cand=$c " "$lg")))
                [ -n "$b" ] && local_bad="$local_bad G$G:[$b]"
            done
            say "S3 TALLY pat=$pat cand=$c ok=$local_ok/$local_tot BAD=[${local_bad# }]"
        done
    done
fi

# ===========================================================================
if [ "$DO_S4" = 1 ]; then
    say "== S4: item 2 dump gates -- body x pattern x geometry vs shipped in the SAME pattern =="
    for pat in 0 1; do
        for geom in "8704 4 4" "5120 34 16" "17408 10 10"; do
            read -r k i p <<< "$geom"
            run "s4_shipped_pat${pat}_k${k}_i${i}_p${p}" shipped "$k" "$i" "$p" "$pat" \
                "GAUDI_STAGE_DUMPFILE=$OUT/${PFX}_dump_shipped_pat${pat}_k${k}_i${i}.bin"
            ref_md5=$(dump_md5 "$OUT/${PFX}_dump_shipped_pat${pat}_k${k}_i${i}.bin")
            say "S4 REF pat=$pat k=$k i=$i p=$p shipped md5=$ref_md5 bytes=$(stat -c %s "$OUT/${PFX}_dump_shipped_pat${pat}_k${k}_i${i}.bin" 2>/dev/null)"
            for body in formB xr_a_dircast xr_b_grpdircast xr_c_bcast; do
                run "s4_${body}_pat${pat}_k${k}_i${i}_p${p}" "$body" "$k" "$i" "$p" "$pat" \
                    "GAUDI_STAGE_DUMPFILE=$OUT/${PFX}_dump_${body}_pat${pat}_k${k}_i${i}.bin"
                G_cmp "$body" shipped "$pat" "$k" "$i" || true
            done
        done
    done
    for body in formB xr_a_dircast xr_b_grpdircast xr_c_bcast; do
        s0=0; s1=0
        for geom in "8704 4 4" "5120 34 16" "17408 10 10"; do
            read -r k i p <<< "$geom"
            cmp -s "$OUT/${PFX}_dump_${body}_pat0_k${k}_i${i}.bin" "$OUT/${PFX}_dump_shipped_pat0_k${k}_i${i}.bin" && s0=$((s0 + 1))
            cmp -s "$OUT/${PFX}_dump_${body}_pat1_k${k}_i${i}.bin" "$OUT/${PFX}_dump_shipped_pat1_k${k}_i${i}.bin" && s1=$((s1 + 1))
        done
        verdict=INEXACT; [ "$s1" = 3 ] && verdict=EXACT-under-pattern-1
        say "S4 TALLY $body: SAME pat0=$s0/3 pat1=$s1/3 -> $verdict"
    done
fi

# ===========================================================================
if [ "$DO_S5" = 1 ]; then
    BODIES="$*"
    [ -z "$BODIES" ] && { say "s5: give the exact candidate body/bodies (usage: $0 s5 <body...>)"; exit 1; }
    for b in $BODIES; do
        [ -n "$(body_path "$b")" ] && [ "$b" != shipped ] && [ "$b" != formB ] || { say "s5: unknown/non-candidate body '$b'"; exit 1; }
    done
    say "== S5: item 3 price -- the h1235 ladder; shipped / formB / $BODIES; % = vs formB =="
    # batch <k> <items> <parts> <class label>
    batch() {
        local k=$1 i=$2 p=$3 cls=$4
        local body m fb="" line=""
        run "s5_shipped_k${k}_i${i}_p${p}" shipped "$k" "$i" "$p" 0
        run "s5_formB_k${k}_i${i}_p${p}"   formB   "$k" "$i" "$p" 0
        fb=$(med_of "$LAST_LOG")
        for body in $BODIES; do
            run "s5_${body}_k${k}_i${i}_p${p}" "$body" "$k" "$i" "$p" 0
        done
        sh=$(med_of "$OUT/${PFX}_s5_shipped_k${k}_i${i}_p${p}.$REV.log")
        line="S5 CELL k=$k i=$i p=$p [$cls]: shipped=${sh:-NA}[$(grep -oE 'min [0-9.]+ max [0-9.]+' "$OUT/${PFX}_s5_shipped_k${k}_i${i}_p${p}.$REV.log" | head -1)] formB=${fb:-NA}[$(grep -oE 'min [0-9.]+ max [0-9.]+' "$OUT/${PFX}_s5_formB_k${k}_i${i}_p${p}.$REV.log" | head -1)]"
        for body in $BODIES; do
            m=$(med_of "$OUT/${PFX}_s5_${body}_k${k}_i${i}_p${p}.$REV.log")
            line="$line ${body}=${m:-NA}[$(grep -oE 'min [0-9.]+ max [0-9.]+' "$OUT/${PFX}_s5_${body}_k${k}_i${i}_p${p}.$REV.log" | head -1)] vs_formB=$(pct "$m" "$fb")%"
        done
        say "$line"
        # geometry proof (untimed, separate arm, never in the batch): the
        # launcher's ceil-quotient chunking, proven on the shipped body
        local ipc want
        ipc=$(( (i + p - 1) / p )); want=$(( (i + ipc - 1) / ipc ))
        run "s5_trace_k${k}_i${i}_p${p}" shipped "$k" "$i" "$p" 0 GGML_GAUDI_Q8_TRACE=1 GAUDI_STAGE_RUNS=2 GAUDI_STAGE_WARMUP=1
        local tl="$LAST_LOG" ns n count ok=1
        ns=$(grep -E 'launch trace: .* built [0-9]+ chunk\(s\)' "$tl" | sed -n 's/.* built \([0-9]*\) chunk(s).*/\1/p')
        for n in $ns; do [ "$n" = "$want" ] || ok=0; done
        count=$(printf '%s\n' "$ns" | grep -c .)
        if [ "$ok" = 1 ] && [ "$count" -gt 0 ]; then
            say "S5 GEOM k=$k i=$i p=$p: built=$want chunks (lines=$count) OK"
        else
            say "S5 GEOM k=$k i=$i p=$p: want=$want got=[$(echo $ns)] lines=$count MISMATCH"; FAULTS=$((FAULTS + 1)); GATE_BAD=1
        fi
    }
    # --- apparatus calibration (h1235: shipped k=17408 i=10 p=16 = 129.6, band 110-160)
    run s5_apparatus_shipped_k17408_i10_p16 shipped 17408 10 16 0
    app=${MED:-}
    if awk -v m="${app:-0}" 'BEGIN{exit !(m>=110 && m<=160)}'; then
        say "S5 APPARATUS shipped k=17408 i=10 p=16 = ${app} us in [110,160] OK (h1235: 129.6)"
    else
        say "S5 APPARATUS shipped k=17408 i=10 p=16 = ${app:-NA} us OUTSIDE [110,160] -- read absolutes with care"; GATE_BAD=1
    fi
    say "== production point (BAR cells) =="
    batch 17408 10 10 "prod-point;BAR"
    batch 8704  10 10 "prod-point;BAR"
    say "== production geometries (parts=16) =="
    batch 5120  34 16 "gate/up 12x3"
    batch 5120  20 16 "qkv 10x2"
    batch 5120  12 16 "12x1;BAR"
    batch 6144  10 16 "10x1"
    batch 6144  12 16 "12x1"
    batch 17408 10 16 "ffn-down 10x1"
    say "== scaling =="
    batch 17408 16 16 "i=p=16"
    batch 17408 24 24 "i=p=24"
    say "== low concurrency =="
    batch 17408 10 1  "1 TPC"
    batch 17408 2  2  "2x2"
    # --- bar arithmetic: within 3 % of formB on the production point, the
    # 12x3 cell (k=5120 i=34 p=16, the plan's reference arm) AND the 12x1 cell
    # (k=5120 i=12 p=16, the task text's "12 items"); no big class > 5 % slower ---
    for body in $BODIES; do
        for cell in "17408 10 10 prod-point" "8704 10 10 prod-point" "5120 34 16 12x3" "5120 12 16 12x1"; do
            read -r k i p cls <<< "$cell"
            m=$(med_of "$OUT/${PFX}_s5_${body}_k${k}_i${i}_p${p}.$REV.log")
            fb=$(med_of "$OUT/${PFX}_s5_formB_k${k}_i${i}_p${p}.$REV.log")
            pc=$(pct "$m" "$fb")
            verdict=FAIL; awk -v v="${pc#+}" 'BEGIN{if (v=="NA") exit 1; exit !(v+0 <= 3.0)}' && verdict=PASS
            say "S5 BAR $body [$cls] k=$k i=$i p=$p: cand=${m:-NA} formB=${fb:-NA} (${pc} % <= +3.00 %) -> $verdict"
        done
        say "S5 FALSIFIER (> +5.00 % slower than formB in any cell):"
        for cell in "17408 10 10" "8704 10 10" "5120 34 16" "5120 20 16" "5120 12 16" "6144 10 16" "6144 12 16" "17408 10 16" "17408 16 16" "17408 24 24" "17408 10 1" "17408 2 2"; do
            read -r k i p <<< "$cell"
            m=$(med_of "$OUT/${PFX}_s5_${body}_k${k}_i${i}_p${p}.$REV.log")
            fb=$(med_of "$OUT/${PFX}_s5_formB_k${k}_i${i}_p${p}.$REV.log")
            pc=$(pct "$m" "$fb")
            flag=ok; awk -v v="${pc#+}" 'BEGIN{if (v=="NA") exit 1; exit !(v+0 > 5.0)}' && flag="SLOWER>5%"
            say "S5 FALS $body k=$k i=$i p=$p: ${pc} % $flag"
        done
    done
fi

say "[$PFX $MODE] DONE arms=$N faults=$FAULTS gate_bad=$GATE_BAD"
[ "$FAULTS" = 0 ] && [ "$GATE_BAD" = 0 ] && exit 0
exit 3
