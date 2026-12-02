#!/bin/bash
# h1239 -- item 2 (card, MODEL-FREE, 0 loads): the fused residual body's
# (gemv_q4_0_blk128bias = blk128shuf matmul + bias-only epilogue, h1005; 128
# launches per 27B token) per-block x_d scale load sits AFTER its c0 loop, so
# its stall is NOT proven to be the plain body's (h1234: 38.8 / 17.0 us per
# launch removed).  This ladder decides by OBJECT SWAP (zero build):
#   fused       the built tree's own object (reference; md5 + time)
#   bias_const  the same body with the load replaced by a constant (WRONG
#               arithmetic by design) -- the blocker-decider twin
#   bias_xp     form (i): the in-plane extract (needs the stuffed plane)
#   bias_xr     form (ii): h1237's reader-only C (plain x_d, unstuffed plane)
#   plain       the shipped blk128shuf body at the same geometry -- the
#               same-session reference for the pre-registered 30 % rule
#
#   id           item-0 identity gate: the NEW gaudi-bringup binary must leave
#                the existing arms' bytes unchanged -- shipped shuf k=8704
#                i=4 p=4, pattern off -> dump md5 8d0875468702950e83df52a806357cab
#                (8192 B, h1237 S2a), pattern on -> e47c5a3e... (h1237 S2b).
#   s2           item 2: k=17408 i=10 p=10 / p=16 and k=6144 i=10 p=16 (n=5120
#                each), GAUDI_STAGE_XD_PATTERN=1 everywhere, one dump + one
#                timing per arm, + one untimed Q8_TRACE arm per geometry for
#                the chunk count.
#   all          id then s2.
#
# Pre-registered verdicts (plan h1239 "Gates"):
#   const twin  fused - bias_const >= 11.6 us (k=17408) / 5.1 us (k=6144);
#               below -> KILL: CLOSE, no registration
#   form        dump md5 == the shipped fused in EVERY arm AND its saving
#               (fused - form) >= 60 % of its const twin's (fused - bias_const)
#
# Bodies are substituted under the fused kernel's file name via
# GGML_GAUDI_KERNEL_PATH (the h1237 Item 3 recipe: a single-object dir with
# BOTH tpc_func_lut*.bin beside it; the loader strips the ggml_ prefix and opens
# gemv_q4_0_blk128bias_gaudi2.o).  The header always says
# kernel=gemv_q4_0_blk128bias, so the object md5s in the identity block are
# the proof of which body ran.  Every arm is ONE gaudi-bringup process (the
# knobs are read once per process).  Every timed arm: GAUDI_STAGE_BODY=bias
# RUNS=20 WARMUP=5 DCORE_MASK=0xF GGML_GAUDI_MIN_ITEMS_PER_PART=1 (the probe
# name lacks the ggml_gemv prefix, so the S13 min-items rule would otherwise
# collapse parts).  GAUDI_STAGE_XD_IN_PLANE=1 ONLY for bias_xp; both knobs are
# `env -u`'d in every other arm.
# Every in-container artefact lands under /mnt/run_logs/gaudi/ (the fetched
# tree), named by arm so nothing is overwritten.
#
# The arm hosts the 6-tensor body (h1239 item 1): GAUDI_STAGE_BODY=bias adds a
# sixth buffer -- a REAL non-zero {w_pad} f32 bias -- and sizes x_d EXACTLY
# nb*4 with the bias right behind it in ONE allocation, so the body's tail
# read past x_d[nb-1] crosses into the bias (the production over-read is
# tested, not hidden by slack).  The `bias verify` line is quoted per arm.
#
# Transport (the h1237 form): copy this script into build_gaudi/ before the
# sync and run it as ONE in-container command:
#   ./docker-gaudi/run_device.sh --host <h> -- ./h1239_probe.sh <rev> all
# It REFUSES to run unless build_rev.txt starts with <rev> (the orchestrator
# names the rev of the build that carries the item-1 arm).
#
# Usage: ./h1239_probe.sh <rev> id|s2|all
set -u

WANT_REV="${1:-}"
MODE="${2:-all}"
case "$MODE" in
    all) DO_ID=1; DO_S2=1 ;;
    id)  DO_ID=1; DO_S2=0 ;;
    s2)  DO_ID=0; DO_S2=1 ;;
    *) echo "usage: $0 <rev> id|s2|all" >&2; exit 1 ;;
esac
[ -n "$WANT_REV" ] || { echo "usage: $0 <rev> id|s2|all   (<rev>: the dev short hash build_rev.txt must start with)" >&2; exit 1; }

[ -d /mnt/build_gaudi ] || { echo "h1239: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1

REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
case "$REV" in
    "$WANT_REV"*) ;;
    *) echo "h1239: build_rev.txt='$REV' does not start with '$WANT_REV' -- refusing to run (rebuild / re-sync first)" >&2
       exit 1 ;;
esac

PFX=h1239
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/${PFX}_summary_${MODE}.$REV.log"; : > "$LOG"

KD=/mnt/build_gaudi/kernels                       # the built tree's objects (fused reference + plain)
KC=/mnt/build_gaudi/kernels_h1239/bias_const
KX=/mnt/build_gaudi/kernels_h1239/bias_xp
KR=/mnt/build_gaudi/kernels_h1239/bias_xr
ONAME=gemv_q4_0_blk128bias_gaudi2.o
# the hand-built objects' md5s (build_check/h1239/census_all.txt, tpc-clang 2.7.33)
WANT_MD5_const=ff4e4151a333fe8c53da1eb7a9fb34b1
WANT_MD5_xp=c5ca0717f4385c1d74485c9d837ba362
WANT_MD5_xr=38afdf6fcf10488658f4ea3b3da7467b

HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|no usable device|device reset'
FAIL_RE='\[STAGE FAIL\]'
N=0; FAULTS=0; HARDSTOP=0; GATE_BAD=0
LAST_LOG=''; MED=''; MIN=''; MAX=''; TOT=''; TPC=''
HDR=''; VER_PAT=''; VER_IP=''; VER_BIAS=''; DUMP_MD5=''; DUMP_BYTES=''

say() { echo "$@" | tee -a "$LOG"; }

# body -> substitution dir (empty = the built tree's own objects)
body_path() {
    case "$1" in
        plain|fused)  echo "$KD" ;;
        bias_const)   echo "$KC" ;;
        bias_xp)      echo "$KX" ;;
        bias_xr)      echo "$KR" ;;
        *)            echo "" ;;
    esac
}
body_env()  { case "$1" in plain) echo shuf ;; *) echo bias ;; esac; }
body_stuff(){ [ "$1" = bias_xp ] && echo 1 || echo 0; }

med_of()  { sed -n 's/^\[STAGE\] median \([0-9.]*\) us\/run.*/\1/p' "$1" | head -1; }
pct()     { awk -v a="$1" -v b="$2" 'BEGIN{if (a ~ /^-?[0-9.]+$/ && b ~ /^-?[0-9.]+$/ && b+0!=0) printf "%+.2f", 100.0*(a-b)/b; else printf "NA"}'; }
fnum()    { awk -v a="$1" -v b="$2" 'BEGIN{printf "%.1f", a-b}'; }
dump_md5(){ md5sum "$1" 2>/dev/null | awk '{print $1}'; }

say "== $PFX mode=$MODE rev=$REV (want ^$WANT_REV) -- the fused bias body's per-block x_d load: priced? removable exactly? =="
say "== object identity (in-container md5 / bytes; both LUT files must sit beside every swapped object) =="
{
    md5sum ./gaudi-bringup ./libggml-gaudi.so
    printf '%s  %s  (%s B)\n' "$(dump_md5 "$KD/$ONAME")" "$KD/$ONAME" "$(stat -c %s "$KD/$ONAME" 2>/dev/null || echo MISSING)"
    for d in "$KC" "$KX" "$KR"; do
        f="$d/$ONAME"
        printf '%s  %s  (%s B) lut=%s lut32=%s\n' "$(dump_md5 "$f")" "$f" "$(stat -c %s "$f" 2>/dev/null || echo MISSING)" \
            "$([ -f "$d/tpc_func_lut.bin" ] && echo ok || echo MISSING)" "$([ -f "$d/tpc_func_lut32.bin" ] && echo ok || echo MISSING)"
    done
    printf '%s  %s  (%s B)\n' "$(dump_md5 "$KD/gemv_q4_0_blk128shuf_gaudi2.o")" "$KD/gemv_q4_0_blk128shuf_gaudi2.o" "$(stat -c %s "$KD/gemv_q4_0_blk128shuf_gaudi2.o" 2>/dev/null || echo MISSING)"
} | sed 's/^/  /' | tee -a "$LOG"
# the staged objects must be the censused ones (a hand-built object is a gate, never a result)
for pair in "bias_const|$KC|$WANT_MD5_const" "bias_xp|$KX|$WANT_MD5_xp" "bias_xr|$KR|$WANT_MD5_xr"; do
    IFS='|' read -r nm d want <<< "$pair"
    got=$(dump_md5 "$d/$ONAME")
    if [ "$got" = "$want" ]; then say "  OBJ $nm md5=${got:0:8} == census -> ok"
    else say "  OBJ $nm md5=${got:-MISSING} != census $want -> NOT the censused object"; GATE_BAD=1; fi
done

./gaudi-bringup smoke > "$OUT/${PFX}_${MODE}_smoke.$REV.log" 2>&1
if ! grep -aqE 'card: HL2' "$OUT/${PFX}_${MODE}_smoke.$REV.log"; then
    say "  !! smoke: no HL2 card"; exit 2
fi
say "  ATTEST $(grep -aoE 'hlthunk launcher: card [^|]*|card: HL[0-9]+ +dram: [0-9]+ MB +tpcs: [0-9]+' "$OUT/${PFX}_${MODE}_smoke.$REV.log" | head -1)"
say "  smoke OK ($(grep -aoE 'card: HL[0-9]+' "$OUT/${PFX}_${MODE}_smoke.$REV.log" | head -1))"

# --- one arm (one gaudi-bringup process) -----------------------------------
# run <tag> <body> <k> <items> <parts> <pattern 0|1> <dumpfile> [EXTRA=VAL ...]
# plane stuffed iff body == bias_xp; GAUDI_STAGE_XD_PATTERN=1 iff pattern 1.
run() {
    local tag=$1 body=$2 k=$3 items=$4 parts=$5 pat=$6 dump=$7
    shift 7
    local -a extra=("$@")
    local path knob be log rc flag="" nb wp
    path=$(body_path "$body"); knob=$(body_stuff "$body"); be=$(body_env "$body")
    log="$OUT/${PFX}_${tag}.$REV.log"
    nb=$(( k / 32 )); wp=$(( items * 512 ))
    local -a E=(GGML_GAUDI_KERNEL_PATH="$path" GGML_GAUDI_MIN_ITEMS_PER_PART=1
                GAUDI_STAGE=4 GAUDI_STAGE_BODY="$be"
                GAUDI_STAGE_K="$k" GAUDI_STAGE_ITEMS="$items"
                GAUDI_STAGE_PARTS="$parts" GAUDI_STAGE_DCORE_MASK=0xF
                GAUDI_STAGE_RUNS=20 GAUDI_STAGE_WARMUP=5
                GAUDI_STAGE_DUMPFILE="$dump")
    [ "$knob" = 1 ] && E+=(GAUDI_STAGE_XD_IN_PLANE=1)
    [ "$pat" = 1 ] && E+=(GAUDI_STAGE_XD_PATTERN=1)
    [ "${#extra[@]}" -gt 0 ] && E+=("${extra[@]}")
    LAST_LOG=$log
    MED=''; MIN=''; MAX=''; TOT=''; TPC=''; HDR=''; VER_PAT=''; VER_IP=''; VER_BIAS=''; DUMP_MD5=''; DUMP_BYTES=''
    env -u GAUDI_STAGE_XD_PATTERN -u GAUDI_STAGE_XD_IN_PLANE "${E[@]}" ./gaudi-bringup stage_probe > "$log" 2>&1
    rc=$?
    N=$((N + 1))
    read -r MED MIN MAX TOT TPC < <(sed -n 's/^\[STAGE\] median \([0-9.]*\) us\/run (min \([0-9.]*\) max \([0-9.]*\)) | \([0-9.]*\) GB\/s total, \([0-9.]*\) GB\/s\/TPC.*/\1 \2 \3 \4 \5/p' "$log" | head -1)
    HDR="$(grep -m1 '^\[STAGE\] body=' "$log")"
    VER_PAT="$(grep -m1 '^\[STAGE\] xd-pattern verify:' "$log")"
    VER_IP="$(grep -m1 '^\[STAGE\] xd-in-plane verify:' "$log")"
    VER_BIAS="$(grep -m1 '^\[STAGE\] bias verify:' "$log")"
    DUMP_MD5=$(dump_md5 "$dump"); DUMP_BYTES=$(stat -c %s "$dump" 2>/dev/null || echo 0)
    local want_kernel=gemv_q4_0_blk128bias; [ "$be" = shuf ] && want_kernel=gemv_q4_0_blk128shuf
    # the header's field order: body= kernel= stage= k= items= witems= nb= parts= mask= runs= warmup= xd-in-plane= xd-pattern=
    local hdr_ok=1 h
    for h in "body=$be " "kernel=$want_kernel " "stage=4 " "k=$k " "items=$items " "witems=$items " "nb=$nb " "parts=$parts "; do
        printf '%s' "$HDR" | grep -qF -- " $h" || hdr_ok=0
    done
    if grep -Eq "$HARD_RE" "$log"; then
        flag="HARD-FAULT"; FAULTS=$((FAULTS + 1)); HARDSTOP=1
    elif grep -Eq "$FAIL_RE" "$log"; then
        flag="FAIL"; FAULTS=$((FAULTS + 1))
        grep -Eq 'STAGE FAIL\] (open|session attach|DRAM alloc|launcher)' "$log" && HARDSTOP=1
    elif ! grep -q '^\[STAGE PASS\]' "$log"; then
        flag="NO-PASS"; FAULTS=$((FAULTS + 1))
    elif [ -z "${MED:-}" ]; then
        flag="NOVAL"; FAULTS=$((FAULTS + 1))
    elif [ "$hdr_ok" = 0 ]; then
        flag="VOID(hdr)"; FAULTS=$((FAULTS + 1))
    elif ! printf '%s' "$HDR" | grep -q "xd-pattern=$pat"; then
        flag="VOID(pat)"; FAULTS=$((FAULTS + 1))
    elif ! printf '%s' "$HDR" | grep -q "xd-in-plane=$knob"; then
        flag="VOID(xd-in-plane)"; FAULTS=$((FAULTS + 1))
    elif [ "$pat" = 1 ] && [ -z "$VER_PAT" ]; then
        flag="VOID(no pattern verify line)"; FAULTS=$((FAULTS + 1))
    elif [ "$be" = bias ] && { [ -z "$VER_BIAS" ] || ! printf '%s' "$VER_BIAS" | grep -q "x_d=$(( nb * 4 )) B exact (nb\*4, no slack) bias_at=+$(( nb * 4 )) B same-allocation=1 tail-overread-crosses-into-bias=1"; }; then
        # the 6-tensor arm's two contracts: a REAL bias behind an EXACT x_d
        flag="VOID(bias verify)"; FAULTS=$((FAULTS + 1))
    elif [ "$be" = shuf ] && [ -n "$VER_BIAS" ]; then
        flag="VOID(bias line on a non-bias arm)"; FAULTS=$((FAULTS + 1))
    elif [ "$knob" = 1 ]; then
        # bias_xp must actually read the stuffed scale
        if [ -z "$VER_IP" ]; then flag="VOID(no in-plane verify line)"; FAULTS=$((FAULTS + 1)); fi
    elif [ "$knob" = 0 ] && [ -n "$VER_IP" ]; then
        flag="VOID(in-plane verify on an unstuffed arm)"; FAULTS=$((FAULTS + 1))
    elif [ "$DUMP_BYTES" != "$(( wp * 4 ))" ]; then
        flag="VOID(dump $DUMP_BYTES B != w_pad*4)"; FAULTS=$((FAULTS + 1))
    fi
    printf "%-34s body=%-10s k=%-6s i=%-3s p=%-3s pat=%s stuff=%s med=%9s [%s,%s] GB/s=%8s dump=%s(%s B) rc=%s %s\n" \
        "$tag" "$body" "$k" "$items" "$parts" "$pat" "$knob" "${MED:-NOVAL}" "${MIN:--}" "${MAX:--}" "${TOT:--}" "${DUMP_MD5:0:8}" "$DUMP_BYTES" "$rc" "$flag" | tee -a "$LOG"
    say "HDR $HDR"
    [ -n "$VER_PAT" ] && say "VERP $VER_PAT"
    [ -n "$VER_IP" ] && say "VERI $VER_IP"
    [ -n "$VER_BIAS" ] && say "VERB $VER_BIAS"
    say "MED $(grep -m1 '^\[STAGE\] median ' "$log")"
    [ "$DUMP_BYTES" -gt 0 ] && say "DUMP $tag md5=$DUMP_MD5 bytes=$DUMP_BYTES path=$dump"
    say "LOGF $log"
    if [ "$HARDSTOP" = 1 ]; then
        say "!! HARD FAULT -- stopping the campaign (do not retry the arm)"
        say "[$PFX $MODE] STOPPED arms=$N faults=$FAULTS"
        exit 3
    fi
}

# --- the untimed geometry proof (one per geometry, on the reference body) ---
# run_trace <tag> <k> <items> <parts>
run_trace() {
    local tag=$1 k=$2 items=$3 parts=$4
    local log="$OUT/${PFX}_${tag}.$REV.log" ipc want ns n count ok=1
    LAST_LOG=$log
    env -u GAUDI_STAGE_XD_PATTERN -u GAUDI_STAGE_XD_IN_PLANE \
        GGML_GAUDI_KERNEL_PATH="$KD" GGML_GAUDI_MIN_ITEMS_PER_PART=1 GGML_GAUDI_Q8_TRACE=1 \
        GAUDI_STAGE=4 GAUDI_STAGE_BODY=bias GAUDI_STAGE_K="$k" GAUDI_STAGE_ITEMS="$items" \
        GAUDI_STAGE_PARTS="$parts" GAUDI_STAGE_DCORE_MASK=0xF GAUDI_STAGE_XD_PATTERN=1 \
        GAUDI_STAGE_RUNS=2 GAUDI_STAGE_WARMUP=1 ./gaudi-bringup stage_probe > "$log" 2>&1
    local rc=$?
    N=$((N + 1))
    ipc=$(( (items + parts - 1) / parts )); want=$(( (items + ipc - 1) / ipc ))
    ns=$(grep -E 'launch trace: .* built [0-9]+ chunk\(s\)' "$log" | sed -n 's/.* built \([0-9]*\) chunk(s).*/\1/p')
    for n in $ns; do [ "$n" = "$want" ] || ok=0; done
    count=$(printf '%s\n' "$ns" | grep -c .)
    local flag=ok
    if grep -Eq "$HARD_RE" "$log"; then flag="HARD-FAULT"; FAULTS=$((FAULTS + 1)); HARDSTOP=1
    elif grep -Eq "$FAIL_RE" "$log" || ! grep -q '^\[STAGE PASS\]' "$log"; then flag="FAIL"; FAULTS=$((FAULTS + 1))
    elif [ "$ok" = 1 ] && [ "$count" -gt 0 ]; then :; else flag="MISMATCH"; FAULTS=$((FAULTS + 1)); GATE_BAD=1; fi
    say "TRACE $tag k=$k i=$items p=$parts: want=$want chunks (lines=$count) kernel=$(grep -m1 -oE 'launch trace: [a-z0-9_]+ entry' "$log" | head -1) rc=$rc $flag"
    if [ "$flag" != ok ]; then say "TRACE $tag chunk lines: [$(echo $ns)]"; fi
    say "LOGF $log"
    if [ "$HARDSTOP" = 1 ]; then
        say "!! HARD FAULT -- stopping the campaign (do not retry the arm)"
        say "[$PFX $MODE] STOPPED arms=$N faults=$FAULTS"
        exit 3
    fi
}

# --- dump comparison -------------------------------------------------------
# G_cmp <cand-tag> <ref-tag>   (dumps are per arm; prints SAME/DIFFER)
G_cmp() {
    local a=$1 b=$2
    local fa="$OUT/${PFX}_dump_${a}.bin" fb="$OUT/${PFX}_dump_${b}.bin"
    local sa sb ma mb res line ndiff w1
    sa=$(stat -c %s "$fa" 2>/dev/null || echo MISSING); sb=$(stat -c %s "$fb" 2>/dev/null || echo MISSING)
    ma=$(dump_md5 "$fa"); mb=$(dump_md5 "$fb")
    if [ ! -s "$fa" ] || [ ! -s "$fb" ]; then res=MISSING
    elif cmp -s "$fa" "$fb"; then res=SAME
    else res=DIFFER; fi
    line="CMP cand=$a ref=$b: $res cand_md5=${ma:0:8} ref_md5=${mb:0:8} bytes=$sa/$sb"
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
if [ "$DO_ID" = 1 ]; then
    say "== ID: item-0 identity gate -- the new binary leaves the existing arms' bytes unchanged (h1237 S2a/S2b) =="
    DA="$OUT/${PFX}_dump_id_shuf_pat0_k8704_i4.bin"
    DB="$OUT/${PFX}_dump_id_shuf_pat1_k8704_i4.bin"
    run id_shuf_pat0_k8704_i4_p4 plain 8704 4 4 0 "$DA"
    ma=$DUMP_MD5; sa=$DUMP_BYTES
    if [ "$ma" = "8d0875468702950e83df52a806357cab" ] && [ "$sa" = 8192 ] && printf '%s' "$HDR" | grep -q 'xd-pattern=0' && [ -z "$VER_PAT" ] && [ -z "$VER_BIAS" ]; then
        say "IDa PASS shipped shuf k=8704 i=4 p=4 pat=0: md5=$ma bytes=$sa (want 8d0875468702950e83df52a806357cab / 8192) xd-pattern=0, no verify lines"
    else
        say "IDa FAIL pat=0: md5=$ma bytes=$sa (want 8d0875468702950e83df52a806357cab / 8192) HDR=[$HDR] VERP=[$VER_PAT] VERB=[$VER_BIAS] -- the edit changed a knob-off arm's bytes: STOP"
        GATE_BAD=1
    fi
    run id_shuf_pat1_k8704_i4_p4 plain 8704 4 4 1 "$DB"
    mb=$DUMP_MD5; sb=$DUMP_BYTES
    if [ "${mb:0:8}" = "e47c5a3e" ] && [ "$sb" = 8192 ] && [ -n "$VER_PAT" ] && printf '%s' "$HDR" | grep -q 'xd-pattern=1' && [ "$mb" != "$ma" ]; then
        say "IDb PASS shipped shuf k=8704 i=4 p=4 pat=1: md5=$mb bytes=$sb (want e47c5a3e...) differs from pat0 -- pattern live"
    else
        say "IDb FAIL pat=1: md5=$mb bytes=$sb (want e47c5a3e...) HDR=[$HDR] VERP=[$VER_PAT]"; GATE_BAD=1
    fi
    if [ "$GATE_BAD" = 1 ]; then
        say "ID GATE FAILED -- the lane stops (the item-1 arm is not additive on this binary)"
        say "[$PFX $MODE] STOPPED arms=$N faults=$FAULTS gate_bad=$GATE_BAD"
        exit 2
    fi
    say "  ID GATES PASS"
fi

# ===========================================================================
if [ "$DO_S2" = 1 ]; then
    say "== S2: item 2 ladder -- fused / bias_const / bias_xp / bias_xr / plain, pattern 1, dump + time per arm =="
    for geom in "17408 10 10" "17408 10 16" "6144 10 16"; do
        read -r k i p <<< "$geom"
        cell="k${k}_i${i}_p${p}"
        say "-- cell $cell --"
        run "s2_plain_${cell}"        plain       "$k" "$i" "$p" 1 "$OUT/${PFX}_dump_s2_plain_${cell}.bin"
        run "s2_fused_${cell}"        fused       "$k" "$i" "$p" 1 "$OUT/${PFX}_dump_s2_fused_${cell}.bin"
        run "s2_bias_const_${cell}"   bias_const  "$k" "$i" "$p" 1 "$OUT/${PFX}_dump_s2_bias_const_${cell}.bin"
        run "s2_bias_xp_${cell}"      bias_xp     "$k" "$i" "$p" 1 "$OUT/${PFX}_dump_s2_bias_xp_${cell}.bin"
        run "s2_bias_xr_${cell}"      bias_xr     "$k" "$i" "$p" 1 "$OUT/${PFX}_dump_s2_bias_xr_${cell}.bin"
        run_trace "s2_trace_${cell}" "$k" "$i" "$p"
        G_cmp "s2_bias_const_${cell}" "s2_fused_${cell}" || true
        G_cmp "s2_bias_xp_${cell}"    "s2_fused_${cell}" || true
        G_cmp "s2_bias_xr_${cell}"    "s2_fused_${cell}" || true
    done
    # --- the pre-registered verdicts ---------------------------------------
    say "== S2 VERDICTS (medians us; saving = fused - arm) =="
    for geom in "17408 10 10" "17408 10 16" "6144 10 16"; do
        read -r k i p <<< "$geom"
        cell="k${k}_i${i}_p${p}"
        fm=$(med_of "$OUT/${PFX}_s2_fused_${cell}.$REV.log")
        cm=$(med_of "$OUT/${PFX}_s2_bias_const_${cell}.$REV.log")
        xm=$(med_of "$OUT/${PFX}_s2_bias_xp_${cell}.$REV.log")
        rr=$(med_of "$OUT/${PFX}_s2_bias_xr_${cell}.$REV.log")
        pm=$(med_of "$OUT/${PFX}_s2_plain_${cell}.$REV.log")
        thr=11.6; [ "$k" = 6144 ] && thr=5.1
        rec=$(fnum "$fm" "$cm"); recp=$(pct "$cm" "$fm")
        verdict=KILL-CLOSE; awk -v a="${rec:-0}" -v t="$thr" 'BEGIN{exit !(a+0 >= t)}' && verdict=PASS
        say "S2 CONST $cell: fused=${fm:-NA} bias_const=${cm:-NA} recovered=${rec} us (${recp} %; want >= $thr us = 30 % of the plain body's h1234 saving) -> $verdict"
        say "S2 PLAIN $cell: plain=${pm:-NA} fused=${fm:-NA} (fused - plain = $(fnum "${fm:-0}" "${pm:-0}") us: the bias epilogue's own price at this geometry)"
        for form in bias_xp bias_xr; do
            case "$form" in bias_xp) m=$xm; md5want=$WANT_MD5_xp ;; *) m=$rr; md5want=$WANT_MD5_xr ;; esac
            sav=$(fnum "$fm" "$m"); share=NA
            [ "${rec:-0}" != "0.0" ] && share=$(awk -v s="${sav:-0}" -v r="${rec:-0}" 'BEGIN{ if (r+0 > 0) printf "%.0f", 100.0*(s+0)/(r+0); else printf "NA" }')
            exact=INEXACT
            nsame=0
            for g2 in "17408 10 10" "17408 10 16" "6144 10 16"; do
                read -r k2 i2 p2 <<< "$g2"
                cmp -s "$OUT/${PFX}_dump_s2_${form}_k${k2}_i${i2}_p${p2}.bin" "$OUT/${PFX}_dump_s2_fused_k${k2}_i${i2}_p${p2}.bin" && nsame=$((nsame + 1))
            done
            [ "$nsame" = 3 ] && exact=EXACT-3/3
            v2=FAIL; [ "$exact" = EXACT-3/3 ] && awk -v s="${share:-NA}" 'BEGIN{if (s=="NA") exit 1; exit !(s+0 >= 60)}' && v2=PASS
            say "S2 FORM $form $cell: ${form}=${m:-NA} saving=${sav} us = ${share} % of the const twin (want >= 60 %); dump == fused in $nsame/3 cells -> $exact -> $v2"
        done
    done
    say "S2 NOTE: the fused reference's dump is the shipped object; the two forms must match it in EVERY cell. A KILL-CLOSE const twin closes the lane regardless of the forms."
fi

say "[$PFX $MODE] DONE arms=$N faults=$FAULTS gate_bad=$GATE_BAD"
[ "$FAULTS" = 0 ] && [ "$GATE_BAD" = 0 ] && exit 0
exit 3
