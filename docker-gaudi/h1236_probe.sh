#!/bin/bash
# h1236 -- ONE question: the "amortized scale read" form of the Q4_0 decode
# GEMV -- the per-block x_d scalar load hoisted out of the block loop into ONE
# 64-lane tensor read per 64 blocks, with a per-block lane broadcast -- performs
# how, against the shipped body AND against the already-shipped-candidate
# "scale-in-plane" body (formB), at the 27B's production geometries?
#
# formA was censused at h1232 (exact by construction, 40 printed VRF / 0 VLM,
# no per-block load) but never run on the card because it is +11.6..+14 % words.
# It is the KERNEL-ONLY exact alternative to formB (which needs a producer
# contract change). This probe settles whether the +words actually cost at the
# real chunk shapes.
#
# MODEL-FREE stage_probe rung. Zero build: bodies are substituted under the
# shipped kernel's name via GGML_GAUDI_KERNEL_PATH (the h1225/h1230/h1233b
# zero-build recipe); the header always says gemv_q4_0_blk128shuf, so the object
# md5s printed below are the proof of which body ran.
#
# Every arm: GAUDI_STAGE_BODY=shuf RUNS=20 WARMUP=5 DCORE_MASK=0xF
# GGML_GAUDI_MIN_ITEMS_PER_PART=1. (MIN_ITEMS=1 is required: the stage_probe
# kernel name lacks the ggml_gemv prefix, so the S13 min-items-per-part rule
# would otherwise collapse parts.)
# GAUDI_STAGE_XD_IN_PLANE is set ONLY for formB arms (formB reads the scale from
# the packed-activation plane). formA / shipped / constx read the ORDINARY x_d
# plane, so the knob stays UNSET for them (header must say xd-in-plane=0).
#
# Run order: identity -> smoke -> G dump-exactness gates (timing ignored) ->
# T2 production point -> T3 production geometries -> T4 scaling ->
# T5 low concurrency -> geometry proof (Q8_TRACE, untimed).
#
# Usage: ./h1236_probe.sh [all|g|t]   (default all)
set -u

[ -d /mnt/build_gaudi ] || { echo "h1236: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1

MODE="${1:-all}"
case "$MODE" in
    all) DO_G=1; DO_T=1 ;;
    g)   DO_G=1; DO_T=0 ;;
    t)   DO_G=0; DO_T=1 ;;
    *) echo "usage: $0 [all|g|t]" >&2; exit 1 ;;
esac

PFX=h1236
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/${PFX}_summary.$REV.log"; : > "$LOG"

KD=/mnt/build_gaudi/kernels
FDA=/mnt/build_gaudi/kernels_h1236/formA_dircast
FDS=/mnt/build_gaudi/kernels_h1236/formA_shared
FB=/mnt/build_gaudi/kernels_h1232/formB
CX=/mnt/build_gaudi/kernels_h1230/constx

HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|no usable device|device reset'
FAIL_RE='\[STAGE FAIL\]'
N=0; FAULTS=0; HARDSTOP=0; GATE_BAD=0
LAST_LOG=''; MED=''; MIN=''; MAX=''; TOT=''; TPC=''

say() { echo "$@" | tee -a "$LOG"; }

# body -> substitution dir ; knob 1 only for formB
body_path() {
    case "$1" in
        shipped)       echo "$KD" ;;
        formA_dircast) echo "$FDA" ;;
        formA_shared)  echo "$FDS" ;;
        formB)         echo "$FB" ;;
        constx)        echo "$CX" ;;
        *)             echo "" ;;
    esac
}
body_knob() { [ "$1" = formB ] && echo 1 || echo 0; }

med_of() { sed -n 's/^\[STAGE\] median \([0-9.]*\) us\/run.*/\1/p' "$1" | head -1; }
delta()  { awk -v a="$1" -v b="$2" 'BEGIN{if (a!="" && b!="") printf "%.1f", a-b; else printf "NA"}'; }

say "== $PFX -- amortized scale-read (formA) vs shipped vs formB across the =="
say "== 27B's decode-GEMV chunk geometries. mode=$MODE rev=$REV =="

# --- identity: binaries + every object we will run -------------------------
say "== object identity (in-container md5 / bytes / staged spill) =="
{
    md5sum ./gaudi-bringup ./libggml-gaudi.so \
        "$KD/gemv_q4_0_blk128shuf_gaudi2.o" \
        "$FDA/gemv_q4_0_blk128shuf_gaudi2.o" \
        "$FDS/gemv_q4_0_blk128shuf_gaudi2.o" \
        "$FB/gemv_q4_0_blk128shuf_gaudi2.o" \
        "$CX/gemv_q4_0_blk128shuf_gaudi2.o" 2>&1
    for d in "$KD" "$FDA" "$FDS" "$FB" "$CX"; do
        f="$d/gemv_q4_0_blk128shuf_gaudi2.o"
        printf '%-90s %s\n' "$f" "$(stat -c %s "$f" 2>/dev/null || echo MISSING)"
    done
    for f in "$FDA/formA_dircast.spill.txt" "$FDS/formA_shared.spill.txt"; do
        echo "  spill: $f"
        [ -f "$f" ] && grep -E 'VLM used|Spill VLM|VRF registers' "$f" \
            | sed -E 's/ VRF registers used:.*/ VRF registers used (want 40 = 39 gen + %V_LANE_ID_8)/; s/^/    /'
    done
} | sed 's/^/  /' | tee -a "$LOG"

./gaudi-bringup smoke > "$OUT/${PFX}_smoke.$REV.log" 2>&1
if ! grep -aqE 'card: HL2' "$OUT/${PFX}_smoke.$REV.log"; then
    say "  !! smoke: no HL2 card"; exit 2
fi
say "  smoke OK ($(grep -aoE 'card: HL[0-9]+' "$OUT/${PFX}_smoke.$REV.log" | head -1))"

# --- one arm (one gaudi-bringup process) -----------------------------------
# run <tag> <body> <k> <items> <parts> [EXTRA=VAL ...]
run() {
    local tag=$1 body=$2 k=$3 items=$4 parts=$5
    shift 5
    local -a extra=("$@")
    local path knob
    path=$(body_path "$body"); knob=$(body_knob "$body")
    local log="$OUT/${PFX}_${tag}_k${k}_i${items}_p${parts}.$REV.log"
    local -a E=(GGML_GAUDI_KERNEL_PATH="$path" GGML_GAUDI_MIN_ITEMS_PER_PART=1
                GAUDI_STAGE=4 GAUDI_STAGE_BODY=shuf
                GAUDI_STAGE_K="$k" GAUDI_STAGE_ITEMS="$items"
                GAUDI_STAGE_PARTS="$parts" GAUDI_STAGE_DCORE_MASK=0xF
                GAUDI_STAGE_RUNS=20 GAUDI_STAGE_WARMUP=5)
    [ "$knob" = 1 ] && E+=(GAUDI_STAGE_XD_IN_PLANE=1)
    [ "${#extra[@]}" -gt 0 ] && E+=("${extra[@]}")
    LAST_LOG=$log
    MED=''; MIN=''; MAX=''; TOT=''; TPC=''
    env "${E[@]}" ./gaudi-bringup stage_probe > "$log" 2>&1
    local rc=$?
    N=$((N + 1))
    read -r MED MIN MAX TOT TPC < <(sed -n 's/^\[STAGE\] median \([0-9.]*\) us\/run (min \([0-9.]*\) max \([0-9.]*\)) | \([0-9.]*\) GB\/s total, \([0-9.]*\) GB\/s\/TPC.*/\1 \2 \3 \4 \5/p' "$log" | head -1)
    local hdr flag=""
    hdr="$(grep -m1 '^\[STAGE\] body=' "$log")"
    if grep -Eq "$HARD_RE" "$log"; then
        flag="HARD-FAULT"; FAULTS=$((FAULTS + 1)); HARDSTOP=1
    elif grep -Eq "$FAIL_RE" "$log"; then
        flag="FAIL"; FAULTS=$((FAULTS + 1))
        grep -Eq 'STAGE FAIL\] (open|session attach|DRAM alloc|launcher)' "$log" && HARDSTOP=1
    elif [ -z "${MED:-}" ]; then
        flag="NOVAL"; FAULTS=$((FAULTS + 1))
    elif [ "$knob" = 1 ]; then
        # formB must actually read the in-plane scale
        if ! printf '%s' "$hdr" | grep -q 'xd-in-plane=1' || \
           ! grep -q '^\[STAGE\] xd-in-plane verify:' "$log"; then
            flag="VOID"; FAULTS=$((FAULTS + 1))
        fi
    else
        # formA / shipped / constx must read the ORDINARY x_d plane
        printf '%s' "$hdr" | grep -q 'xd-in-plane=0' || { flag="VOID"; FAULTS=$((FAULTS + 1)); }
    fi
    printf "%-16s body=%-13s k=%-6s i=%-3s p=%-3s med=%9s min=%8s max=%8s GB/s=%8s GB/s/TPC=%8s rc=%s %s\n" \
        "$tag" "$body" "$k" "$items" "$parts" "${MED:-NOVAL}" "${MIN:--}" "${MAX:--}" "${TOT:--}" "${TPC:--}" "$rc" "$flag" | tee -a "$LOG"
    say "HDR $hdr"
    [ "$knob" = 1 ] && say "VER $(grep -m1 '^\[STAGE\] xd-in-plane verify:' "$log")"
    say "MED $(grep -m1 '^\[STAGE\] median ' "$log")"
    say "LOGF $log"
    if [ "$HARDSTOP" = 1 ]; then
        say "!! HARD FAULT -- stopping the campaign (do not retry the arm)"
        say "[$PFX] STOPPED arms=$N faults=$FAULTS"
        exit 3
    fi
}

# --- dump exactness gate ---------------------------------------------------
G_run() { # <body> <k> <items> <parts>
    run "g_$1" "$1" "$2" "$3" "$4" \
        "GAUDI_STAGE_DUMPFILE=$OUT/${PFX}_dump_$1_k$2_i$3.bin"
}
G_cmp() { # <a-body> <b-body> <k> <items>
    local a=$1 b=$2 k=$3 i=$4
    local fa="$OUT/${PFX}_dump_${a}_k${k}_i${i}.bin" fb="$OUT/${PFX}_dump_${b}_k${k}_i${i}.bin"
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
gate_point() { # <k> <items> <parts>
    local k=$1 i=$2 p=$3
    G_run shipped       "$k" "$i" "$p"
    G_run formA_dircast "$k" "$i" "$p"
    G_cmp formA_dircast shipped "$k" "$i"
    G_run formA_shared  "$k" "$i" "$p"
    G_cmp formA_shared  shipped "$k" "$i"
}

# ===========================================================================
if [ "$DO_G" = 1 ]; then
    say "== G: exactness dump gates (timing ignored) -- formA vs shipped, 3 tails =="
    gate_point 8704  4  4
    gate_point 5120  34 16
    gate_point 17408 10 10
    if [ "$GATE_BAD" = 1 ]; then
        say "GATE FAILED (see G CMP above) -- STOP; do not interpret timing"
        say "[$PFX] STOPPED arms=$N faults=$FAULTS"
        exit 2
    fi
    say "  GATES PASS (formA_dircast and formA_shared byte-identical to shipped at all 3 points)"
fi

# ===========================================================================
if [ "$DO_T" = 1 ]; then
    # batch <k> <items> <parts> <body...> -- run each, print medians + deltas
    batch() {
        local k=$1 i=$2 p=$3; shift 3
        local body m
        for body in "$@"; do
            run "$body" "$body" "$k" "$i" "$p"
        done
        local sh fb line=""
        sh=$(med_of "$OUT/${PFX}_shipped_k${k}_i${i}_p${p}.$REV.log")
        fb=$(med_of "$OUT/${PFX}_formB_k${k}_i${i}_p${p}.$REV.log")
        for body in "$@"; do
            m=$(med_of "$OUT/${PFX}_${body}_k${k}_i${i}_p${p}.$REV.log")
            line="$line ${body}=${m:-NA}"
        done
        say "BATCH k=$k i=$i p=$p$line"
        for body in "$@"; do
            [ "$body" = shipped ] && continue
            m=$(med_of "$OUT/${PFX}_${body}_k${k}_i${i}_p${p}.$REV.log")
            local extra=""
            [ -n "$fb" ] && extra=" vs_formB=$(delta "$m" "$fb")"
            say "  D k=$k i=$i p=$p $body: med=${m:-NA} d_vs_shipped=$(delta "$m" "$sh")$extra"
        done
    }

    say "== T2: production point i=p=10, k=17408 and k=8704 =="
    batch 17408 10 10 shipped formA_dircast formA_shared formB constx
    batch 8704  10 10 shipped formA_dircast formA_shared formB constx

    say "== T3: production geometries (parts=16) =="
    batch 5120  34 16 shipped formA_dircast formA_shared formB
    batch 5120  20 16 shipped formA_dircast formA_shared
    batch 5120  12 16 shipped formA_dircast formA_shared
    batch 6144  10 16 shipped formA_dircast formA_shared
    batch 17408 10 16 shipped formA_dircast formA_shared

    app=$(med_of "$OUT/${PFX}_shipped_k17408_i10_p16.$REV.log")
    say "APPARATUS shipped k=17408 i=10 p=16 = ${app:-NA} us (h1235 same-tree ~129.6; band 110-160)"
    if ! awk -v m="${app:-0}" 'BEGIN{exit !(m>=110 && m<=160)}'; then
        say "  !! APPARATUS WARNING: shipped k17408 i10 p16 outside the band -- read the absolutes with care"
    fi

    say "== T4: scaling i=p=16 and i=p=24 at k=17408 =="
    batch 17408 16 16 shipped formA_dircast formA_shared
    batch 17408 24 24 shipped formA_dircast formA_shared

    say "== T5: low concurrency (one TPC, and 2x2) at k=17408 =="
    batch 17408 10 1 shipped formA_dircast formA_shared
    batch 17408 2  2 shipped formA_dircast formA_shared

    # --- geometry proof (untimed, separate arms; Q8_TRACE never in a batch) --
    say "== GEOM: effective chunk count (Q8_TRACE=1, runs=2 warmup=1, untimed) =="
    Gtrace() { # <items> <parts> <want>  (k=5120, the gate/up class)
        run "trace_i$1_p$2" shipped 5120 "$1" "$2" \
            GGML_GAUDI_Q8_TRACE=1 GAUDI_STAGE_RUNS=2 GAUDI_STAGE_WARMUP=1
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
    Gtrace 10 10 10
    Gtrace 34 16 12
fi

say "[$PFX] DONE arms=$N faults=$FAULTS gate_bad=$GATE_BAD"
[ "$FAULTS" = 0 ] && [ "$GATE_BAD" = 0 ] && exit 0
exit 3
