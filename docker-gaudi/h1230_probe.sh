#!/bin/bash
# h1230 -- split the blk128 decode epilogue stall: is it the four w_d tensor
# loads or the x_d scalar load, and can an exact prefetch hide it?
#
# MODEL-FREE stage_probe rung. Zero build: the staged scratch objects are
# substituted under the shipped kernel's name through GGML_GAUDI_KERNEL_PATH
# (the h1220/h1225/h1228 recipe); the rung prints kernel=gemv_q4_0_blk128shuf
# for every substituted arm.
#
# Run order (gates first): E dump-exactness, F geometry, B production point,
# A reproduction grid, C low-concurrency, D dcore placement.
#
# All arms: GAUDI_STAGE_RUNS=20 GAUDI_STAGE_WARMUP=5 GGML_GAUDI_MIN_ITEMS_PER_PART=1.
# (E/F pass their own runs/warmup; F also sets GGML_GAUDI_Q8_TRACE=1.)
#
# Usage: ./h1230_probe.sh [all|efb|acd]   (default all)
set -u

[ -d /mnt/build_gaudi ] || { echo "h1230: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
MODE="${1:-all}"
case "$MODE" in
    all) DO_E=1; DO_F=1; DO_B=1; DO_A=1; DO_C=1; DO_D=1 ;;
    efb) DO_E=1; DO_F=1; DO_B=1; DO_A=0; DO_C=0; DO_D=0 ;;
    acd) DO_E=0; DO_F=0; DO_B=0; DO_A=1; DO_C=1; DO_D=1 ;;
    *) echo "usage: $0 [all|efb|acd]" >&2; exit 1 ;;
esac

REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1230_summary.$REV.log"; : > "$LOG"

KD=/mnt/build_gaudi/kernels
KR=/mnt/build_gaudi/kernels_h1230
C=$KR/const; CX=$KR/constx; CW=$KR/constw
XT=$KR/pf_xtail; XH=$KR/pf_xhoist; WA=$KR/pf_wa; WB=$KR/pf_wb

HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|no usable device|device reset'
FAIL_RE='\[STAGE FAIL\]'
N=0; FAULTS=0; HARDSTOP=0; GATE_BAD=0

say() { echo "$@" | tee -a "$LOG"; }

say "== h1230 -- epilogue scale-load split (blk128 shuf body), mode=$MODE rev=$REV =="

# --- identity: binaries + every object we will run -------------------------
say "== object identity (in-container md5 / bytes) =="
{
    md5sum ./gaudi-bringup ./libggml-gaudi.so "$KD/gemv_q4_0_blk128shuf_gaudi2.o" 2>&1
    for d in const constx constw pf_xtail pf_xhoist pf_wa pf_wb; do
        md5sum "$KR/$d/gemv_q4_0_blk128shuf_gaudi2.o" 2>&1
    done
    for f in "$KD/gemv_q4_0_blk128shuf_gaudi2.o" "$KR"/*/gemv_q4_0_blk128shuf_gaudi2.o; do
        printf '%-80s %s\n' "$f" "$(stat -c %s "$f" 2>/dev/null || echo MISSING)"
    done
} | sed 's/^/  /' | tee -a "$LOG"

./gaudi-bringup smoke > "$OUT/h1230_smoke.$REV.log" 2>&1
if ! grep -aqE 'card: HL2' "$OUT/h1230_smoke.$REV.log"; then
    say "  !! smoke: no HL2 card"; exit 2
fi
say "  smoke OK ($(grep -aoE 'card: HL[0-9]+' "$OUT/h1230_smoke.$REV.log" | head -1))"

# --- one arm (one process) -------------------------------------------------
# run <tag> <path> <stage> <body> <k> <items> <parts> <mask> <runs> <warm> [EXTRA=VAL ...]
med_of() { sed -n 's/^\[STAGE\] median \([0-9.]*\) us\/run.*/\1/p' "$1" | head -1; }

run() {
    local tag=$1 path=$2 stage=$3 body=$4 k=$5 items=$6 parts=$7 mask=$8 runs=$9 warm=${10}
    shift 10
    local -a extra=("$@")
    local log="$OUT/h1230_${tag}_k${k}_i${items}_p${parts}_m${mask}.$REV.log"
    local -a E=(GGML_GAUDI_KERNEL_PATH="$path" GGML_GAUDI_MIN_ITEMS_PER_PART=1
                GAUDI_STAGE="$stage" GAUDI_STAGE_K="$k" GAUDI_STAGE_ITEMS="$items"
                GAUDI_STAGE_PARTS="$parts" GAUDI_STAGE_DCORE_MASK="$mask"
                GAUDI_STAGE_RUNS="$runs" GAUDI_STAGE_WARMUP="$warm")
    [ -n "$body" ] && E+=(GAUDI_STAGE_BODY="$body")
    [ "${#extra[@]}" -gt 0 ] && E+=("${extra[@]}")
    env "${E[@]}" ./gaudi-bringup stage_probe > "$log" 2>&1
    local rc=$?
    N=$((N + 1))
    local med min max tot tpc
    read -r med min max tot tpc < <(sed -n 's/^\[STAGE\] median \([0-9.]*\) us\/run (min \([0-9.]*\) max \([0-9.]*\)) | \([0-9.]*\) GB\/s total, \([0-9.]*\) GB\/s\/TPC.*/\1 \2 \3 \4 \5/p' "$log" | head -1)
    local hdr
    hdr="$(grep -m1 '^\[STAGE\] body=' "$log")"
    local flag=""
    if grep -Eq "$HARD_RE" "$log"; then
        flag="HARD-FAULT"; FAULTS=$((FAULTS + 1)); HARDSTOP=1
    elif grep -Eq "$FAIL_RE" "$log"; then
        flag="FAIL"; FAULTS=$((FAULTS + 1))
        grep -Eq 'STAGE FAIL\] (open|session attach|DRAM alloc|launcher)' "$log" && HARDSTOP=1
    elif [ -z "${med:-}" ]; then
        flag="NOVAL"; FAULTS=$((FAULTS + 1))
    fi
    local gbptpc=""
    [ -n "${tot:-}" ] && gbptpc=$(awk -v g="$tot" -v p="$parts" 'BEGIN{printf "%.1f", (p>0?g/p:0)}')
    printf "%-16s k=%-6s i=%-3s p=%-4s m=%-5s s=%-2s med=%9s min=%8s max=%8s GB/s=%8s GB/s/TPC=%8s %s/%s rc=%s %s\n" \
        "$tag" "$k" "$items" "$parts" "$mask" "$stage" "${med:-NOVAL}" "${min:--}" "${max:--}" "${tot:--}" "${gbptpc:--}" "$runs" "$warm" "$rc" "$flag" | tee -a "$LOG"
    say "HDR3 $hdr"
    say "MED6 $(grep -m1 '^\[STAGE\] median ' "$log")"
    say "LOGF $log"
    if [ "$HARDSTOP" = 1 ]; then
        say "!! HARD FAULT -- stopping the campaign (do not retry the arm)"
        say "[h1230] STOPPED arms=$N faults=$FAULTS"
        exit 3
    fi
}

# --- apparatus gate: shipped/const at P vs yesterday's same-tree values ------
check_med() { # check_med <log> <lo> <hi> <label>
    local log=$1 lo=$2 hi=$3 label=$4 med ok
    med=$(med_of "$log")
    if [ -z "$med" ]; then say "  GATE $label: NO VALUE"; GATE_BAD=1; return; fi
    ok=$(awk -v m="$med" -v lo="$lo" -v hi="$hi" 'BEGIN{print (m>=lo && m<=hi)?1:0}')
    if [ "$ok" = 1 ]; then
        say "  GATE $label: $med us in [$lo,$hi] OK"
    else
        say "  GATE $label: $med us OUTSIDE [$lo,$hi] -- APPARATUS OFF"; GATE_BAD=1
    fi
}

# ===========================================================================
if [ "$DO_E" = 1 ]; then
    say "== E: exactness dump gates (timing ignored), k=8704 i=p=4 mask 0xF =="
    E_run() { # E_run <tag> <path> <dumpname>
        run "$1" "$2" 4 shuf 8704 4 4 0xF 20 5 "GAUDI_STAGE_DUMPFILE=$OUT/h1230_dump_$3.bin"
    }
    Ecmp() { # Ecmp <a> <b> <EXPECTED: IDENTICAL|DIFFER>
        local fa="$OUT/h1230_dump_$1.bin" fb="$OUT/h1230_dump_$2.bin" res sz verdict
        if [ -s "$fa" ] && [ -s "$fb" ]; then sz="$(stat -c %s "$fa")/$(stat -c %s "$fb")"; else sz="MISSING"; fi
        if [ ! -s "$fa" ] || [ ! -s "$fb" ]; then res="MISSING"
        elif cmp -s "$fa" "$fb"; then res="IDENTICAL"
        else res="DIFFER"; fi
        verdict="FAIL"; [ "$res" = "$3" ] && verdict="PASS"
        say "E cmp $1 vs $2: $res (expected $3) bytes=$sz -> $verdict"
        if [ "$res" != "$3" ]; then
            FAULTS=$((FAULTS + 1))
            [ "$res" = MISSING ] && GATE_BAD=1
        fi
    }
    E_run dump_shipped_a "$KD" shipped_a
    E_run dump_shipped_b "$KD" shipped_b
    E_run dump_pf_xtail  "$XT" pf_xtail
    E_run dump_pf_xhoist "$XH" pf_xhoist
    E_run dump_pf_wa     "$WA" pf_wa
    E_run dump_pf_wb     "$WB" pf_wb
    E_run dump_constx    "$CX" constx
    E_run dump_constw    "$CW" constw
    Ecmp shipped_a shipped_b IDENTICAL
    Ecmp pf_xtail  shipped_a  IDENTICAL
    Ecmp pf_xhoist shipped_a  IDENTICAL
    Ecmp pf_wa     shipped_a  IDENTICAL
    Ecmp pf_wb     shipped_a  IDENTICAL
    Ecmp constx    shipped_a  DIFFER
    Ecmp constw    shipped_a  DIFFER
fi

# ===========================================================================
if [ "$DO_F" = 1 ]; then
    say "== F: geometry proofs (timing ignored), Q8_TRACE runs=2 warmup=1 shipped k=8704 =="
    Flog() { echo "$OUT/h1230_trace_k8704_i$1_p$2_m$3.$REV.log"; }
    F_run() { # F_run <items> <parts> <mask>
        run trace "$KD" 4 shuf 8704 "$1" "$2" "$3" 2 1 GGML_GAUDI_Q8_TRACE=1
    }
    Fcheck() { # Fcheck <want-parts> <log>
        local want=$1 log=$2 lines ns n count ok=1
        lines=$(grep -E 'launch trace: .* built [0-9]+ chunk\(s\)' "$log")
        ns=$(printf '%s\n' "$lines" | sed -n 's/.* built \([0-9]*\) chunk(s).*/\1/p')
        for n in $ns; do [ "$n" = "$want" ] || ok=0; done
        count=$(printf '%s\n' "$ns" | grep -c .)
        if [ "$ok" = 1 ] && [ "$count" -gt 0 ]; then
            say "F built: want=$want lines=$count OK | $(printf '%s\n' "$lines" | tail -1)"
        else
            say "F built: want=$want got=[$(echo $ns)] lines=$count MISMATCH"; FAULTS=$((FAULTS + 1)); GATE_BAD=1
        fi
    }
    F_run 10 10 0xF; Fcheck 10 "$(Flog 10 10 0xF)"
    F_run 24 24 0xF; Fcheck 24 "$(Flog 24 24 0xF)"
    F_run 16 16 0xF; Fcheck 16 "$(Flog 16 16 0xF)"
    F_run 6  6  0x1; Fcheck 6  "$(Flog 6 6 0x1)"
    F_run 12 12 0x3; Fcheck 12 "$(Flog 12 12 0x3)"
    F_run 2  2  0xF; Fcheck 2  "$(Flog 2 2 0xF)"
fi

# ===========================================================================
if [ "$DO_B" = 1 ]; then
    say "== B: production point P (i=p=10, mask 0xF) =="
    for k in 17408 8704; do
        run shipped   "$KD" 4 shuf "$k" 10 10 0xF 20 5
        run const     "$C"  4 shuf "$k" 10 10 0xF 20 5
        run constx    "$CX" 4 shuf "$k" 10 10 0xF 20 5
        run constw    "$CW" 4 shuf "$k" 10 10 0xF 20 5
        run pf_xtail  "$XT" 4 shuf "$k" 10 10 0xF 20 5
        run pf_xhoist "$XH" 4 shuf "$k" 10 10 0xF 20 5
        run pf_wa     "$WA" 4 shuf "$k" 10 10 0xF 20 5
        run pf_wb     "$WB" 4 shuf "$k" 10 10 0xF 20 5
        if [ "$k" = 17408 ]; then
            check_med "$OUT/h1230_shipped_k17408_i10_p10_m0xF.$REV.log" 115.1 140.7 "shipped@P"
            check_med "$OUT/h1230_const_k17408_i10_p10_m0xF.$REV.log"   77.6  94.8 "const@P"
            if [ "$GATE_BAD" = 1 ]; then
                say "APPARATUS OFF -- stopping; do not interpret"
                say "[h1230] STOPPED arms=$N faults=$FAULTS"
                exit 2
            fi
        fi
    done
    say "== B: 24-TPC saturation (i=p=24, mask 0xF, k=17408) =="
    run constx    "$CX" 4 shuf 17408 24 24 0xF 20 5
    run constw    "$CW" 4 shuf 17408 24 24 0xF 20 5
    run pf_xtail  "$XT" 4 shuf 17408 24 24 0xF 20 5
    run pf_xhoist "$XH" 4 shuf 17408 24 24 0xF 20 5
    run pf_wa     "$WA" 4 shuf 17408 24 24 0xF 20 5
    run pf_wb     "$WB" 4 shuf 17408 24 24 0xF 20 5
fi

# ===========================================================================
if [ "$DO_A" = 1 ]; then
    say "== A: same-session reproduction grid (mask 0xF) =="
    for k in 17408 8704; do
        for n in 8 16 24; do
            run stage3  "$KD" 3 ""   "$k" "$n" "$n" 0xF 20 5
            run stage5  "$KD" 5 ""   "$k" "$n" "$n" 0xF 20 5
            run const   "$C"  4 shuf "$k" "$n" "$n" 0xF 20 5
            run shipped "$KD" 4 shuf "$k" "$n" "$n" 0xF 20 5
        done
    done
fi

# ===========================================================================
if [ "$DO_C" = 1 ]; then
    say "== C: low-concurrency curve (mask 0xF) =="
    for k in 17408 8704; do
        for n in 2 4 6; do
            run shipped "$KD" 4 shuf "$k" "$n" "$n" 0xF 20 5
            run stage3  "$KD" 3 ""   "$k" "$n" "$n" 0xF 20 5
            run const   "$C"  4 shuf "$k" "$n" "$n" 0xF 20 5
        done
    done
fi

# ===========================================================================
if [ "$DO_D" = 1 ]; then
    say "== D: dcore placement =="
    for k in 17408 8704; do
        for mask in 0x1 0x2 0x4 0x8; do
            run shipped "$KD" 4 shuf "$k" 6 6 "$mask" 20 5
            run stage3  "$KD" 3 ""   "$k" 6 6 "$mask" 20 5
        done
        for mask in 0x3 0xC; do
            run shipped "$KD" 4 shuf "$k" 12 12 "$mask" 20 5
            run stage3  "$KD" 3 ""   "$k" 12 12 "$mask" 20 5
            run const   "$C"  4 shuf "$k" 12 12 "$mask" 20 5
        done
    done
fi

say "[h1230] DONE arms=$N faults=$FAULTS gate_bad=$GATE_BAD"
[ "$FAULTS" = 0 ] && [ "$GATE_BAD" = 0 ] && exit 0
exit 3
