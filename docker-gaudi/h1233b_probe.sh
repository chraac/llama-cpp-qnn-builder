#!/bin/bash
# h1233b -- retry after the G2 fix: the f32 broadcast shuffle is group-relative
# in 64-BYTE units, so the stuffing now writes element 2 of EVERY 64-byte group
# (offsets 8/72/136/200 of each 256-B vector). Same one question: with the
# per-block scale carried in the dead bytes and read by ONE shuffle, does the
# blk128 decode body at the production point read ~90-95 us (the load WAS the
# mechanism) or ~129 us (it was not)?
#
# This driver is identical to h1233_probe.sh except (a) all log/dump names use
# the h1233b_ prefix (the first run's h1233_* evidence is left untouched), and
# (b) the G2 DIFFER diagnostics recover the true first-differing byte with
# `cmp -l` (the first run printed offset 0 because the sed format did not match)
# and print the lane pattern (which words differ mod 64).
#
# MODEL-FREE stage_probe. Run order: G gates -> P -> N. All arms:
# GAUDI_STAGE_BODY=shuf RUNS=20 WARMUP=5 MIN_ITEMS_PER_PART=1 DCORE_MASK=0xF
# XD_IN_PLANE=1 unless the arm states otherwise.
#
# Usage: ./h1233b_probe.sh [all|g|p|n]   (default all)
set -u

[ -d /mnt/build_gaudi ] || { echo "h1233b: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
MODE="${1:-all}"
case "$MODE" in
    all) DO_G=1; DO_P=1; DO_N=1 ;;
    g)   DO_G=1; DO_P=0; DO_N=0 ;;
    p)   DO_G=0; DO_P=1; DO_N=0 ;;
    n)   DO_G=0; DO_P=0; DO_N=1 ;;
    *) echo "usage: $0 [all|g|p|n]" >&2; exit 1 ;;
esac

PFX=h1233b
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/${PFX}_summary.$REV.log"; : > "$LOG"

KD=/mnt/build_gaudi/kernels
FB=/mnt/build_gaudi/kernels_h1232/formB
CX=/mnt/build_gaudi/kernels_h1230/constx
C=/mnt/build_gaudi/kernels_h1230/const

HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|no usable device|device reset'
FAIL_RE='\[STAGE FAIL\]'
N=0; FAULTS=0; HARDSTOP=0; GATE_BAD=0

say() { echo "$@" | tee -a "$LOG"; }

say "== $PFX -- x_d in the activation plane's dead bytes (blk128 shuf body), mode=$MODE rev=$REV =="

# --- identity: binaries + every object we will run -------------------------
say "== object identity (in-container md5 / bytes) =="
{
    md5sum ./gaudi-bringup ./libggml-gaudi.so "$KD/gemv_q4_0_blk128shuf_gaudi2.o" 2>&1
    for d in "$FB" "$CX" "$C"; do
        md5sum "$d/gemv_q4_0_blk128shuf_gaudi2.o" 2>&1
    done
    for f in "$KD/gemv_q4_0_blk128shuf_gaudi2.o" "$FB"/*.o "$CX"/*.o "$C"/*.o; do
        printf '%-80s %s\n' "$f" "$(stat -c %s "$f" 2>/dev/null || echo MISSING)"
    done
} | sed 's/^/  /' | tee -a "$LOG"

./gaudi-bringup smoke > "$OUT/${PFX}_smoke.$REV.log" 2>&1
if ! grep -aqE 'card: HL2' "$OUT/${PFX}_smoke.$REV.log"; then
    say "  !! smoke: no HL2 card"; exit 2
fi
say "  smoke OK ($(grep -aoE 'card: HL[0-9]+' "$OUT/${PFX}_smoke.$REV.log" | head -1))"

# --- one arm (one process) -------------------------------------------------
# run <tag> <path> <k> <items> <parts> <runs> <warm> <xdip> [EXTRA=VAL ...]
run() {
    local tag=$1 path=$2 k=$3 items=$4 parts=$5 runs=$6 warm=$7 xdip=$8
    shift 8
    local -a extra=("$@")
    local log="$OUT/${PFX}_${tag}_k${k}_i${items}_p${parts}.$REV.log"
    local -a E=(GGML_GAUDI_KERNEL_PATH="$path" GGML_GAUDI_MIN_ITEMS_PER_PART=1
                GAUDI_STAGE=4 GAUDI_STAGE_BODY=shuf
                GAUDI_STAGE_K="$k" GAUDI_STAGE_ITEMS="$items"
                GAUDI_STAGE_PARTS="$parts" GAUDI_STAGE_DCORE_MASK=0xF
                GAUDI_STAGE_RUNS="$runs" GAUDI_STAGE_WARMUP="$warm"
                GAUDI_STAGE_XD_IN_PLANE="$xdip")
    [ "${#extra[@]}" -gt 0 ] && E+=("${extra[@]}")
    env "${E[@]}" ./gaudi-bringup stage_probe > "$log" 2>&1
    local rc=$?
    N=$((N + 1))
    local med min max tot tpc
    read -r med min max tot tpc < <(sed -n 's/^\[STAGE\] median \([0-9.]*\) us\/run (min \([0-9.]*\) max \([0-9.]*\)) | \([0-9.]*\) GB\/s total, \([0-9.]*\) GB\/s\/TPC.*/\1 \2 \3 \4 \5/p' "$log" | head -1)
    local hdr ver
    hdr="$(grep -m1 '^\[STAGE\] body=' "$log")"
    ver="$(grep -m1 '^\[STAGE\] xd-in-plane verify:' "$log")"
    local flag=""
    if grep -Eq "$HARD_RE" "$log"; then
        flag="HARD-FAULT"; FAULTS=$((FAULTS + 1)); HARDSTOP=1
    elif grep -Eq "$FAIL_RE" "$log"; then
        flag="FAIL"; FAULTS=$((FAULTS + 1))
        grep -Eq 'STAGE FAIL\] (open|session attach|DRAM alloc|launcher)' "$log" && HARDSTOP=1
    elif [ -z "${med:-}" ]; then
        flag="NOVAL"; FAULTS=$((FAULTS + 1))
    fi
    printf "%-14s k=%-6s i=%-3s p=%-4s xdip=%s med=%9s min=%8s max=%8s GB/s=%8s GB/s/TPC=%8s %s/%s rc=%s %s\n" \
        "$tag" "$k" "$items" "$parts" "$xdip" "${med:-NOVAL}" "${min:--}" "${max:--}" "${tot:--}" "${tpc:--}" "$runs" "$warm" "$rc" "$flag" | tee -a "$LOG"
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

# --- apparatus gate: shipped@P within 129.1 +/- 13 us ----------------------
check_med() { # check_med <log> <lo> <hi> <label>
    local log=$1 lo=$2 hi=$3 label=$4 med ok
    med=$(sed -n 's/^\[STAGE\] median \([0-9.]*\) us\/run.*/\1/p' "$log" | head -1)
    if [ -z "$med" ]; then say "  APPARATUS $label: NO VALUE"; GATE_BAD=1; return; fi
    ok=$(awk -v m="$med" -v lo="$lo" -v hi="$hi" 'BEGIN{print (m>=lo && m<=hi)?1:0}')
    if [ "$ok" = 1 ]; then
        say "  APPARATUS $label: $med us in [$lo,$hi] OK"
    else
        say "  APPARATUS $label: $med us OUTSIDE [$lo,$hi] -- APPARATUS OFF"; GATE_BAD=1
    fi
}

# ===========================================================================
if [ "$DO_G" = 1 ]; then
    say "== G: gates first (timing ignored), k=8704 i=p=4 mask 0xF, dumps =="
    G_run() { # G_run <name> <path> <xdip>
        run "g_$1" "$2" 8704 4 4 20 5 "$3" "GAUDI_STAGE_DUMPFILE=$OUT/${PFX}_dump_$1.bin"
    }
    Gcmp() { # Gcmp <a> <b> <EXPECTED: IDENTICAL|DIFFER> [fatal]
        local fa="$OUT/${PFX}_dump_$1.bin" fb="$OUT/${PFX}_dump_$2.bin" res sz verdict
        if [ -s "$fa" ] && [ -s "$fb" ]; then sz="$(stat -c %s "$fa")/$(stat -c %s "$fb")"; else sz="MISSING"; fi
        if [ ! -s "$fa" ] || [ ! -s "$fb" ]; then res="MISSING"
        elif cmp -s "$fa" "$fb"; then res="IDENTICAL"
        else res="DIFFER"; fi
        verdict="FAIL"; [ "$res" = "$3" ] && verdict="PASS"
        say "G cmp $1 vs $2: $res (expected $3) bytes=$sz -> $verdict"
        if [ "$res" != "$3" ]; then
            FAULTS=$((FAULTS + 1))
            { [ "$res" = MISSING ] || [ "${4:-}" = fatal ]; } && GATE_BAD=1
            if [ "$3" = IDENTICAL ] && [ "$res" = DIFFER ]; then
                # h1233b: `cmp -l` lists differing bytes as "<1-based offset> <o1> <o2>".
                local off1 w
                off1=$(cmp -l "$fa" "$fb" 2>/dev/null | head -1 | awk '{print $1}')
                if [ -n "$off1" ]; then
                    w=$(( (off1 - 1) / 4 ))
                    say "  !! first differing byte: 1-based=$off1 offset=$((off1 - 1)) f32_word=$w"
                    say "     A(word)=[$(od -An -t f4 -j $((w * 4)) -N4 "$fa" 2>/dev/null | tr -s ' ')] B(word)=[$(od -An -t f4 -j $((w * 4)) -N4 "$fb" 2>/dev/null | tr -s ' ')]"
                    say "     differing lanes (word mod 64): $(cmp -l "$fa" "$fb" 2>/dev/null | awk '{w=int(($1-1)/4); print w%64}' | sort -n | uniq | tr '\n' ' ')"
                else
                    say "  !! cmp -l gave no offset — recover on the host after fetch"
                fi
            fi
        fi
    }
    G_run shipped_off "$KD" 0
    G_run shipped_on  "$KD" 1
    G_run formB_on    "$FB" 1
    G_run formB_off   "$FB" 0
    Gcmp shipped_on shipped_off IDENTICAL        # G1: dead-byte stuffing is inert for the shipped body
    Gcmp shipped_on formB_on    IDENTICAL fatal  # G2: the exactness gate
    Gcmp formB_off  formB_on    DIFFER           # G3: formB really reads the dead bytes
    if [ "$GATE_BAD" = 1 ]; then
        say "GATE FAILED (see G cmp above) -- STOP; do not interpret timing"
        say "[$PFX] STOPPED arms=$N faults=$FAULTS"
        exit 2
    fi

    say "== G4: geometry, formB Q8_TRACE runs=2 warmup=1 k=8704 =="
    G4_run() { run "g_trace$1" "$FB" 8704 "$1" "$1" 2 1 1 "GGML_GAUDI_Q8_TRACE=1"; }
    G4_check() { # G4_check <want>
        local want=$1 log="$OUT/${PFX}_g_trace$1_k8704_i$1_p$1.$REV.log"
        local lines ns n count ok=1
        lines=$(grep -E 'launch trace: .* built [0-9]+ chunk\(s\)' "$log")
        ns=$(printf '%s\n' "$lines" | sed -n 's/.* built \([0-9]*\) chunk(s).*/\1/p')
        for n in $ns; do [ "$n" = "$want" ] || ok=0; done
        count=$(printf '%s\n' "$ns" | grep -c .)
        if [ "$ok" = 1 ] && [ "$count" -gt 0 ]; then
            say "G4 built: want=$want lines=$count OK | $(printf '%s\n' "$lines" | tail -1)"
        else
            say "G4 built: want=$want got=[$(echo $ns)] lines=$count MISMATCH"; FAULTS=$((FAULTS + 1)); GATE_BAD=1
        fi
    }
    G4_run 10; G4_check 10
    G4_run 24; G4_check 24
fi

# ===========================================================================
if [ "$DO_P" = 1 ]; then
    say "== P: production point (i=p=10, mask 0xF, xdip=1) =="
    for k in 17408 8704; do
        run shipped "$KD" "$k" 10 10 20 5 1
        run formB   "$FB" "$k" 10 10 20 5 1
        run constx  "$CX" "$k" 10 10 20 5 1
        run const   "$C"  "$k" 10 10 20 5 1
        if [ "$k" = 17408 ]; then
            check_med "$OUT/${PFX}_shipped_k17408_i10_p10.$REV.log" 116.1 142.1 "shipped@P"
            if [ "$GATE_BAD" = 1 ]; then
                say "APPARATUS OFF -- stopping; do not interpret"
                say "[$PFX] STOPPED arms=$N faults=$FAULTS"
                exit 2
            fi
        fi
    done
fi

# ===========================================================================
if [ "$DO_N" = 1 ]; then
    say "== N: scaling (k=17408, xdip=1) =="
    for n in 16 24; do
        run shipped "$KD" 17408 "$n" "$n" 20 5 1
        run formB   "$FB" 17408 "$n" "$n" 20 5 1
        run constx  "$CX" 17408 "$n" "$n" 20 5 1
        run const   "$C"  17408 "$n" "$n" 20 5 1
    done
fi

say "[$PFX] DONE arms=$N faults=$FAULTS gate_bad=$GATE_BAD"
[ "$FAULTS" = 0 ] && [ "$GATE_BAD" = 0 ] && exit 0
exit 3
