#!/bin/bash
# h1238 -- ONE question: on the IN-PLANE decode body (the tree default), do the
# three GEMV classes that can use more TPCs run faster with wider fan-out, and
# does that projected saving clear the bar for a 27B model load?
#
# The old "more partitions is neutral" result (h1229) was measured on the
# PREVIOUS body, whose per-block scalar-load stall grew with concurrency. The
# in-plane body removed that load, so the per-TPC block time should now fall
# with fan-out instead of flattening.
#
# MODEL-FREE stage_probe rung. Zero build: bodies are substituted under the
# shipped kernel's name via GGML_GAUDI_KERNEL_PATH (the h1225/h1230/h1233b
# zero-build recipe); the header always says gemv_q4_0_blk128shuf, so the object
# md5s printed below are the proof of which body ran.
#
#   in-plane body = kernels_h1232/formB (md5 ef6adaff...) + GAUDI_STAGE_XD_IN_PLANE=1
#                   (the probe must stuff the scale into the plane's dead bytes)
#   old body      = default kernels (md5 d03435f3...) + GAUDI_STAGE_XD_IN_PLANE=0
#
# Every arm: GAUDI_STAGE_BODY=shuf RUNS=20 WARMUP=5 DCORE_MASK=0xF
# GGML_GAUDI_MIN_ITEMS_PER_PART=1. (MIN_ITEMS=1 is required: the stage_probe
# kernel name lacks the ggml_gemv prefix, so the S13 min-items rule would
# otherwise collapse parts.)
#
# Run order: identity -> smoke -> apparatus control (k=17408 i=10 p=16, BOTH
# bodies; h1238's own pre-registered anchors) -> timing arms (k=5120, both
# bodies) -> geometry proof (Q8_TRACE, untimed, in-plane body).
#
# Usage: ./h1238_probe.sh          (one session; no modes)
set -u

[ -d /mnt/build_gaudi ] || { echo "h1238: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1

PFX=h1238
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/${PFX}_summary.$REV.log"; : > "$LOG"

KD=/mnt/build_gaudi/kernels
XP=/mnt/build_gaudi/kernels_h1232/formB

# md5s the grant pins the two bodies to.
EXP_KD=d03435f3d763b9cd99bc0ca7d7fd349e
EXP_XP=ef6adaff3d43bf089879bd816aaf484f

HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|no usable device|device reset'
FAIL_RE='\[STAGE FAIL\]'
N=0; FAULTS=0; HARDSTOP=0; GATE_BAD=0
LAST_LOG=''; MED=''; MIN=''; MAX=''; TOT=''; TPC=''

say() { echo "$@" | tee -a "$LOG"; }

body_path() { case "$1" in old) echo "$KD" ;; onplane) echo "$XP" ;; *) echo "" ;; esac; }

med_of() { sed -n 's/^\[STAGE\] median \([0-9.]*\) us\/run.*/\1/p' "$1" | head -1; }
delta()  { awk -v a="$1" -v b="$2" 'BEGIN{if (a!="" && b!="") printf "%.1f", a-b; else printf "NA"}'; }

say "== $PFX -- wider TPC fan-out on the in-plane decode body vs the old body =="
say "== rev=$REV =="

# --- identity: binaries + every object we will run -------------------------
say "== object identity (in-container md5 / bytes) =="
{
    md5sum ./gaudi-bringup ./libggml-gaudi.so \
        "$KD/gemv_q4_0_blk128shuf_gaudi2.o" \
        "$XP/gemv_q4_0_blk128shuf_gaudi2.o" 2>&1
    for d in "$KD" "$XP"; do
        f="$d/gemv_q4_0_blk128shuf_gaudi2.o"
        printf '%-84s %s\n' "$f" "$(stat -c %s "$f" 2>/dev/null || echo MISSING)"
    done
} | sed 's/^/  /' | tee -a "$LOG"

MKD=$(md5sum "$KD/gemv_q4_0_blk128shuf_gaudi2.o" 2>/dev/null | awk '{print $1}')
MXP=$(md5sum "$XP/gemv_q4_0_blk128shuf_gaudi2.o" 2>/dev/null | awk '{print $1}')
if [ "$MKD" != "$EXP_KD" ] || [ "$MXP" != "$EXP_XP" ]; then
    say "!! object identity mismatch: old=$MKD (want $EXP_KD) in-plane=$MXP (want $EXP_XP) -- STOP"
    say "[$PFX] STOPPED arms=$N faults=$FAULTS"
    exit 2
fi
say "  identity OK: old=$MKD in-plane=$MXP"

./gaudi-bringup smoke > "$OUT/${PFX}_smoke.$REV.log" 2>&1
if ! grep -aqE 'card: HL2' "$OUT/${PFX}_smoke.$REV.log"; then
    say "  !! smoke: no HL2 card"; exit 2
fi
say "  smoke OK ($(grep -aoE 'card: HL[0-9]+' "$OUT/${PFX}_smoke.$REV.log" | head -1))"

# --- one arm (one gaudi-bringup process) -----------------------------------
# run <logbody> <body> <k> <items> <parts> [EXTRA=VAL ...]
run() {
    local lg=$1 body=$2 k=$3 items=$4 parts=$5
    shift 5
    local -a extra=("$@")
    local path knob
    path=$(body_path "$body")
    [ -n "$path" ] || { say "!! unknown body $body"; HARDSTOP=1; return; }
    if [ "$body" = onplane ]; then knob=1; else knob=0; fi
    local log="$OUT/${PFX}_${lg}_k${k}_i${items}_p${parts}.$REV.log"
    local -a E=(GGML_GAUDI_KERNEL_PATH="$path" GGML_GAUDI_MIN_ITEMS_PER_PART=1
                GAUDI_STAGE=4 GAUDI_STAGE_BODY=shuf
                GAUDI_STAGE_K="$k" GAUDI_STAGE_ITEMS="$items"
                GAUDI_STAGE_PARTS="$parts" GAUDI_STAGE_DCORE_MASK=0xF
                GAUDI_STAGE_RUNS=20 GAUDI_STAGE_WARMUP=5
                GAUDI_STAGE_XD_IN_PLANE="$knob")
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
        # in-plane body must actually read the stuffed plane scale
        if ! printf '%s' "$hdr" | grep -q 'xd-in-plane=1' || \
           ! grep -q '^\[STAGE\] xd-in-plane verify:' "$log"; then
            flag="VOID"; FAULTS=$((FAULTS + 1))
        fi
    else
        # old body must read the ORDINARY x_d plane
        printf '%s' "$hdr" | grep -q 'xd-in-plane=0' || { flag="VOID"; FAULTS=$((FAULTS + 1)); }
    fi
    printf "%-16s body=%-8s k=%-6s i=%-3s p=%-3s med=%9s min=%8s max=%8s GB/s=%8s GB/s/TPC=%8s rc=%s %s\n" \
        "$lg" "$body" "$k" "$items" "$parts" "${MED:-NOVAL}" "${MIN:--}" "${MAX:--}" "${TOT:--}" "${TPC:--}" "$rc" "$flag" | tee -a "$LOG"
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

# --- apparatus control: k=17408 i=10 p=16 on BOTH bodies -------------------
check_band() { # <med> <lo> <hi> <label>
    local m="$1" lo="$2" hi="$3" label="$4"
    if [ -z "$m" ]; then say "  APPARATUS $label: NO VALUE"; GATE_BAD=1; return; fi
    if awk -v m="$m" -v lo="$lo" -v hi="$hi" 'BEGIN{exit !(m>=lo && m<=hi)}'; then
        say "  APPARATUS $label: $m us in [$lo,$hi] OK"
    else
        say "  APPARATUS $label: $m us OUTSIDE [$lo,$hi] -- APPARATUS OFF"; GATE_BAD=1
    fi
}

say "== APPARATUS: k=17408 i=10 p=16 (10 chunks x 1) on both bodies =="
run old     old     17408 10 16; A_OLD=$MED
run onplane onplane 17408 10 16; A_XP=$MED
check_band "$A_OLD" 116.6 142.6 "old   k17408 i10 p16 (anchor 129.6 +/-10%)"
check_band "$A_XP"   81.7  99.9 "in-pl k17408 i10 p16 (anchor  90.8 +/-10%)"
if [ "$GATE_BAD" = 1 ]; then
    say "APPARATUS OFF -- stopping; do not interpret"
    say "[$PFX] STOPPED arms=$N faults=$FAULTS"
    exit 2
fi

# --- timing arms: k=5120, both bodies --------------------------------------
say "== TIMING: k=5120 classes, old body then in-plane body =="
for body in old onplane; do
    for spec in "34 16 gateup_today" "34 18 gateup_wide" "34 24 gateup_widest" \
                "20 16 qkv_today"     "20 20 qkv_wide" \
                "24 16 p12288_today"  "24 24 p12288_widest"; do
        set -- $spec
        run "$body" "$body" 5120 "$1" "$2"
        say "ARM $3 body=$body i=$1 p=$2 med=${MED:-NA} min=${MIN:--} max=${MAX:--}"
    done
done

# --- geometry proof (untimed, Q8_TRACE, in-plane body) ---------------------
say "== GEOM: effective chunk count (Q8_TRACE=1, runs=2 warmup=1, untimed, in-plane body) =="
Gtrace() { # <items> <parts> <want>
    run "geom_onplane" onplane 5120 "$1" "$2" GGML_GAUDI_Q8_TRACE=1 GAUDI_STAGE_RUNS=2 GAUDI_STAGE_WARMUP=1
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
Gtrace 34 18 17
Gtrace 34 24 17
Gtrace 20 16 10
Gtrace 20 20 20
Gtrace 24 16 12
Gtrace 24 24 24

say "[$PFX] DONE arms=$N faults=$FAULTS gate_bad=$GATE_BAD"
[ "$FAULTS" = 0 ] && [ "$GATE_BAD" = 0 ] && exit 0
exit 3
