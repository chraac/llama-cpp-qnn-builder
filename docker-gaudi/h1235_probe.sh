#!/bin/bash
# h1235 -- one question: at the 27B's REAL decode-GEMV chunk geometries, how
# much per-launch time does the x_d-elimination body (formB) save vs the
# shipped blk128 shuf body -- above all the gate/up class (k=5120, items=34,
# parts=16 -> 12 chunks x 3, k=5120), which carries half the projected token
# gain? A prior body change (h155/h157) won at its measured shape and lost at
# the model's other shapes, netting flat; this sweep closes that risk.
#
# MODEL-FREE stage_probe rung. Zero build: bodies are substituted under the
# shipped kernel's name via GGML_GAUDI_KERNEL_PATH (the h1225/h1230/h1233b
# zero-build recipe); the header always says gemv_q4_0_blk128shuf, so the
# object md5s printed below are the proof of which body ran.
#
# Every arm: GAUDI_STAGE_BODY=shuf RUNS=20 WARMUP=5 DCORE_MASK=0xF
# GGML_GAUDI_MIN_ITEMS_PER_PART=1 GAUDI_STAGE_XD_IN_PLANE=1.
# (MIN_ITEMS=1 is required: the stage_probe kernel name lacks the ggml_gemv
# prefix, so the S13 min-items-per-part rule would otherwise collapse parts.)
#
# Run order: identity -> smoke -> G dump-exactness gates (timing ignored) ->
# T0 apparatus calibration (k=17408) -> A k=5120 classes -> B k=6144 classes
# -> geometry proof (Q8_TRACE, untimed, separate arms).
#
# Usage: ./h1235_probe.sh [all|g|t]   (default all)
set -u

[ -d /mnt/build_gaudi ] || { echo "h1235: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1

MODE="${1:-all}"
case "$MODE" in
    all) DO_G=1; DO_T=1 ;;
    g)   DO_G=1; DO_T=0 ;;
    t)   DO_G=0; DO_T=1 ;;
    *) echo "usage: $0 [all|g|t]" >&2; exit 1 ;;
esac

PFX=h1235
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/${PFX}_summary.$REV.log"; : > "$LOG"

KD=/mnt/build_gaudi/kernels
FB=/mnt/build_gaudi/kernels_h1232/formB
CX=/mnt/build_gaudi/kernels_h1230/constx

HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|no usable device|device reset'
FAIL_RE='\[STAGE FAIL\]'
N=0; FAULTS=0; HARDSTOP=0; GATE_BAD=0
LAST_LOG=''; MED=''; MIN=''; MAX=''; TOT=''; TPC=''

say() { echo "$@" | tee -a "$LOG"; }

say "== $PFX -- formB (x_d-in-plane body) vs shipped across the 27B's decode --"
say "== chunk geometries. mode=$MODE rev=$REV =="

# --- identity: binaries + every object we will run -------------------------
say "== object identity (in-container md5 / bytes) =="
{
    md5sum ./gaudi-bringup ./libggml-gaudi.so "$KD/gemv_q4_0_blk128shuf_gaudi2.o" 2>&1
    for d in "$FB" "$CX"; do
        md5sum "$d/gemv_q4_0_blk128shuf_gaudi2.o" 2>&1
    done
    for f in "$KD/gemv_q4_0_blk128shuf_gaudi2.o" "$FB/gemv_q4_0_blk128shuf_gaudi2.o" \
             "$CX/gemv_q4_0_blk128shuf_gaudi2.o"; do
        printf '%-84s %s\n' "$f" "$(stat -c %s "$f" 2>/dev/null || echo MISSING)"
    done
} | sed 's/^/  /' | tee -a "$LOG"

./gaudi-bringup smoke > "$OUT/${PFX}_smoke.$REV.log" 2>&1
if ! grep -aqE 'card: HL2' "$OUT/${PFX}_smoke.$REV.log"; then
    say "  !! smoke: no HL2 card"; exit 2
fi
say "  smoke OK ($(grep -aoE 'card: HL[0-9]+' "$OUT/${PFX}_smoke.$REV.log" | head -1))"

med_of() { sed -n 's/^\[STAGE\] median \([0-9.]*\) us\/run.*/\1/p' "$1" | head -1; }

# --- one arm (one process) -------------------------------------------------
# run <tag> <path> <k> <items> <parts> [EXTRA=VAL ...]
run() {
    local tag=$1 path=$2 k=$3 items=$4 parts=$5
    shift 5
    local -a extra=("$@")
    local log="$OUT/${PFX}_${tag}_k${k}_i${items}_p${parts}.$REV.log"
    local -a E=(GGML_GAUDI_KERNEL_PATH="$path" GGML_GAUDI_MIN_ITEMS_PER_PART=1
                GAUDI_STAGE=4 GAUDI_STAGE_BODY=shuf
                GAUDI_STAGE_K="$k" GAUDI_STAGE_ITEMS="$items"
                GAUDI_STAGE_PARTS="$parts" GAUDI_STAGE_DCORE_MASK=0xF
                GAUDI_STAGE_RUNS=20 GAUDI_STAGE_WARMUP=5
                GAUDI_STAGE_XD_IN_PLANE=1)
    [ "${#extra[@]}" -gt 0 ] && E+=("${extra[@]}")
    LAST_LOG=$log
    MED=''; MIN=''; MAX=''; TOT=''; TPC=''
    env "${E[@]}" ./gaudi-bringup stage_probe > "$log" 2>&1
    local rc=$?
    N=$((N + 1))
    read -r MED MIN MAX TOT TPC < <(sed -n 's/^\[STAGE\] median \([0-9.]*\) us\/run (min \([0-9.]*\) max \([0-9.]*\)) | \([0-9.]*\) GB\/s total, \([0-9.]*\) GB\/s\/TPC.*/\1 \2 \3 \4 \5/p' "$log" | head -1)
    local hdr ver flag=""
    hdr="$(grep -m1 '^\[STAGE\] body=' "$log")"
    ver="$(grep -m1 '^\[STAGE\] xd-in-plane verify:' "$log")"
    if grep -Eq "$HARD_RE" "$log"; then
        flag="HARD-FAULT"; FAULTS=$((FAULTS + 1)); HARDSTOP=1
    elif grep -Eq "$FAIL_RE" "$log"; then
        flag="FAIL"; FAULTS=$((FAULTS + 1))
        grep -Eq 'STAGE FAIL\] (open|session attach|DRAM alloc|launcher)' "$log" && HARDSTOP=1
    elif [ -z "${MED:-}" ]; then
        flag="NOVAL"; FAULTS=$((FAULTS + 1))
    elif ! printf '%s' "$hdr" | grep -q 'xd-in-plane=1' || [ -z "$ver" ]; then
        flag="VOID"; FAULTS=$((FAULTS + 1))
    fi
    printf "%-16s k=%-6s i=%-3s p=%-3s med=%9s min=%8s max=%8s GB/s=%8s GB/s/TPC=%8s rc=%s %s\n" \
        "$tag" "$k" "$items" "$parts" "${MED:-NOVAL}" "${MIN:--}" "${MAX:--}" "${TOT:--}" "${TPC:--}" "$rc" "$flag" | tee -a "$LOG"
    say "HDR3 $hdr"
    [ -n "$ver" ] && say "VER  $ver"
    say "MED6 $(grep -m1 '^\[STAGE\] median ' "$log")"
    say "LOGF $log"
    if [ "$HARDSTOP" = 1 ]; then
        say "!! HARD FAULT -- stopping the campaign (do not retry the arm)"
        say "[$PFX] STOPPED arms=$N faults=$FAULTS"
        exit 3
    fi
}

# --- apparatus calibration against the same-tree h1233b point --------------
check_med() { # check_med <log> <lo> <hi> <label>
    local log=$1 lo=$2 hi=$3 label=$4 med ok
    med=$(med_of "$log")
    if [ -z "$med" ]; then say "  APPARATUS $label: NO VALUE"; GATE_BAD=1; return; fi
    ok=$(awk -v m="$med" -v lo="$lo" -v hi="$hi" 'BEGIN{print (m>=lo && m<=hi)?1:0}')
    if [ "$ok" = 1 ]; then
        say "  APPARATUS $label: $med us in [$lo,$hi] OK"
    else
        say "  APPARATUS $label: $med us OUTSIDE [$lo,$hi] -- APPARATUS OFF"; GATE_BAD=1
    fi
}

# --- dump exactness gate ---------------------------------------------------
G_cmp() { # G_cmp <a-tag> <b-tag> <k> <items>
    local a=$1 b=$2 k=$3 i=$4
    local fa="$OUT/${PFX}_dump_$a.bin" fb="$OUT/${PFX}_dump_$b.bin"
    local sa sb ma mb res verdict
    sa=$(stat -c %s "$fa" 2>/dev/null || echo MISSING)
    sb=$(stat -c %s "$fb" 2>/dev/null || echo MISSING)
    ma=$(md5sum "$fa" 2>/dev/null | awk '{print $1}')
    mb=$(md5sum "$fb" 2>/dev/null | awk '{print $1}')
    if [ ! -s "$fa" ] || [ ! -s "$fb" ]; then res=MISSING
    elif cmp -s "$fa" "$fb"; then res=IDENTICAL
    else res=DIFFER; fi
    verdict=FAIL; [ "$res" = IDENTICAL ] && verdict=PASS
    say "G CMP k=$k i=$i $a vs $b: $res (expected IDENTICAL) bytes=$sa/$sb md5=$ma/$mb -> $verdict"
    if [ "$res" != IDENTICAL ]; then
        FAULTS=$((FAULTS + 1)); GATE_BAD=1
        if [ "$res" = DIFFER ]; then
            local off1 w
            off1=$(cmp -l "$fa" "$fb" 2>/dev/null | head -1 | awk '{print $1}')
            if [ -n "$off1" ]; then
                w=$(( (off1 - 1) / 4 ))
                say "  !! first differing byte: 1-based=$off1 offset=$((off1 - 1)) f32_word=$w"
                say "     differing lanes (word mod 64): $(cmp -l "$fa" "$fb" 2>/dev/null | awk '{w=int(($1-1)/4); print w%64}' | sort -n | uniq | tr '\n' ' ')"
            else
                say "  !! cmp -l gave no offset"
            fi
        fi
    fi
}

# ===========================================================================
if [ "$DO_G" = 1 ]; then
    say "== G: exactness dump gates at the new k (timing ignored) =="
    G_run() { run "$1" "$2" "$3" "$4" "$5" "GAUDI_STAGE_DUMPFILE=$OUT/${PFX}_dump_$1.bin"; }

    G_run g_shipped_k5120 "$KD" 5120 34 16
    G_run g_formB_k5120   "$FB" 5120 34 16
    G_cmp   g_shipped_k5120 g_formB_k5120 5120 34

    G_run g_shipped_k6144 "$KD" 6144 12 16
    G_run g_formB_k6144   "$FB" 6144 12 16
    G_cmp   g_shipped_k6144 g_formB_k6144 6144 12

    if [ "$GATE_BAD" = 1 ]; then
        say "GATE FAILED (see G CMP above) -- STOP; do not interpret timing"
        say "[$PFX] STOPPED arms=$N faults=$FAULTS"
        exit 2
    fi
    say "  GATES PASS (shipped == formB at k=5120 i=34 and k=6144 i=12)"
fi

# ===========================================================================
if [ "$DO_T" = 1 ]; then
    # pair <k> <items> <parts> [constx] -- shipped then formB, prints SAVING
    pair() {
        local k=$1 i=$2 p=$3 cx=${4:-0}
        run shipped "$KD" "$k" "$i" "$p"
        local a=$MED amin=$MIN amax=$MAX atot=$TOT atpc=$TPC
        run formB "$FB" "$k" "$i" "$p"
        local b=$MED bmin=$MIN bmax=$MAX btot=$TOT btpc=$TPC
        local sv
        sv=$(awk -v a="${a:-}" -v b="${b:-}" 'BEGIN{if (a!="" && b!="") printf "%.1f", a-b; else printf "NA"}')
        say "PAIR k=$k i=$i p=$p shipped_med=${a:-NA} formB_med=${b:-NA} SAVING=${sv} us"
        if [ "$cx" = 1 ]; then
            run constx "$CX" "$k" "$i" "$p"
            local c=$MED
            say "CONSTX k=$k i=$i p=$p med=${c:-NA} (x_d-removed ref) saving_vs_shipped=$(awk -v a="${a:-}" -v c="${c:-}" 'BEGIN{if (a!="" && c!="") printf "%.1f", a-c; else printf "NA"}') us"
        fi
    }

    # --- T0: apparatus calibration, k=17408 (10,16) == h1233b P (i=p=10) ---
    say "== T0: apparatus calibration k=17408 (10,16), h1233b P geometry =="
    run shipped "$KD" 17408 10 16
    check_med "$LAST_LOG" 116.1 142.1 "shipped k17408 i10 p16"
    if [ "$GATE_BAD" = 1 ]; then
        say "APPARATUS OFF -- stopping; do not interpret"
        say "[$PFX] STOPPED arms=$N faults=$FAULTS"
        exit 2
    fi
    run formB "$FB" 17408 10 16
    say "PAIR k=17408 i=10 p=16 shipped_med=$(med_of "$OUT/${PFX}_shipped_k17408_i10_p16.$REV.log") formB_med=$(med_of "$OUT/${PFX}_formB_k17408_i10_p16.$REV.log") SAVING=$(awk -v a="$(med_of "$OUT/${PFX}_shipped_k17408_i10_p16.$REV.log")" -v b="$(med_of "$OUT/${PFX}_formB_k17408_i10_p16.$REV.log")" 'BEGIN{printf "%.1f", a-b}') us"

    # --- A: k=5120, the 27B's real classes (parts=16 unless noted) ----------
    say "== A: k=5120 classes =="
    pair 5120 34 16 1     # 12 chunks x 3 -- gate/up halves, THE decisive arm
    pair 5120 20 16 1     # 10 x 2 -- qkv
    pair 5120 24 16 0     # 12 x 2 -- the 12288 projection
    pair 5120 12 16 0     # 12 x 1
    pair 5120 2  16 0     # 2 x 1
    pair 5120 1  1  0     # 1 x 1 -- the tiny N=48 class

    # --- B: k=6144 classes --------------------------------------------------
    say "== B: k=6144 classes =="
    pair 6144 10 16 0     # 10 x 1
    pair 6144 12 16 0     # 12 x 1

    # --- geometry proof (untimed, separate arms; Q8_TRACE never in a pair) --
    say "== GEOM: effective chunk count (Q8_TRACE=1, runs=2 warmup=1, untimed) =="
    Gtrace() { # Gtrace <items> <parts> <want>
        run trace "$KD" 5120 "$1" "$2" GGML_GAUDI_Q8_TRACE=1 GAUDI_STAGE_RUNS=2 GAUDI_STAGE_WARMUP=1
        local want=$3 log=$LAST_LOG lines ns n count ok=1
        lines=$(grep -E 'launch trace: .* built [0-9]+ chunk\(s\)' "$log")
        ns=$(printf '%s\n' "$lines" | sed -n 's/.* built \([0-9]*\) chunk(s).*/\1/p')
        for n in $ns; do [ "$n" = "$want" ] || ok=0; done
        count=$(printf '%s\n' "$ns" | grep -c .)
        if [ "$ok" = 1 ] && [ "$count" -gt 0 ]; then
            say "GEOM i=$1 p=$2: want=$want chunks lines=$count OK | $(printf '%s\n' "$lines" | tail -1)"
        else
            say "GEOM i=$1 p=$2: want=$want got=[$(echo $ns)] lines=$count MISMATCH"; FAULTS=$((FAULTS + 1)); GATE_BAD=1
        fi
    }
    Gtrace 34 16 12
    Gtrace 24 16 12
    Gtrace 20 16 10
fi

say "[$PFX] DONE arms=$N faults=$FAULTS gate_bad=$GATE_BAD"
[ "$FAULTS" = 0 ] && [ "$GATE_BAD" = 0 ] && exit 0
exit 3
