#!/bin/bash
# h1283 -- the reader-only (xr) vs in-plane (xp) blk128 decode body at the real
# WIDE geometries. Model-free stage probe, ZERO build, no dev edit. Runs INSIDE
# the device container, cwd /mnt/build_gaudi.
#
# At the tip (dev >= 616fbdcd3e) the stage probe's GAUDI_STAGE_BODY=shuf launches
# the registered reader-only body `gemv_q4_0_blk128shuf_xr`. The in-plane arm is
# the registered `gemv_q4_0_blk128shuf_xp` object copied in under that NAME in a
# private directory (the loader keys on <path>/<name>_gaudi2.o) with
# GAUDI_STAGE_XD_IN_PLANE=1 (the probe stuffs the scale into the plane's dead
# bytes). The directory is built HERE from the registered object and holds
# exactly one .o, so a stale same-name object cannot be measured.
#
#   S1  smoke + the wide cells, 6 interleaved pairs each (xp,xr on odd
#       repetitions, xr,xp on even): gate/up 17x2, Qcur_full 24x1, qkv 20x1,
#       and the k=17408 24x1 cell that read -3.68 % in h1237.
#   S2  the today cells (the wide/today ratio needs them), 3 pairs each:
#       gate/up 12x3, Qcur_full 12x2, qkv 10x2, the 1-TPC cell, the production
#       point.
#
#   Cell tags are log-file names and are kept as they are: `qkv_*` is a MISNOMER for the 27B's
#   delta in_proj class (K=5120, N=10240; the class map is docker-gaudi/tools/h1251_token_account.py
#   :62-73), and `prod`/`tpc1` are the ffn_out fused geometry (K=17408, N=5120). `gateup_*` and
#   `qcur_*` are correctly named. Comment-only, added after the run of 2026-12-04; nothing changed.
#   G   geometry proof: every cell under Q8_TRACE, `built N chunk(s)`.
#   D   dump identity + the negative control, 4 cells x {xr, xp, xp0}: xp0 is the
#       in-plane object on an UNSTUFFED plane -- it must DIFFER from xr's dump
#       (that is what proves the swapped object really ran); xp on the stuffed
#       plane must EQUAL xr's dump.
#
# Every arm: GAUDI_STAGE_XD_PATTERN=1 (non-periodic x_d), DCORE_MASK=0xF,
# GGML_GAUDI_MIN_ITEMS_PER_PART=1. A fault string, a MOCK line or a missing card
# attestation marks the arm and is printed; the caller decides.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1283: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
export LD_LIBRARY_PATH="/mnt/build_gaudi:${LD_LIBRARY_PATH:-}"
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GGML_GAUDI_REQUIRE_DEVICE=1

KD=/mnt/build_gaudi/kernels
SWAP=/mnt/build_gaudi/kernels_h1283/xp_as_xr
RUNS=${H1283_RUNS:-40}
WARMUP=${H1283_WARMUP:-8}
HARD_RE='tpc_hbw_rresp_err|AXI|CS [0-9]+ not completed|submit_at: ioctl failed|Device or resource busy|STAGE FAIL|stage_probe FAILED|no usable device|alloc failed|MOCK launcher|page fault'
CLEAN=(-u GAUDI_STAGE_XD_IN_PLANE -u GAUDI_STAGE_XD_PATTERN -u GAUDI_STAGE_DUMPFILE
       -u GAUDI_STAGE_RUNS -u GAUDI_STAGE_WARMUP -u GAUDI_STAGE_K -u GAUDI_STAGE_ITEMS
       -u GAUDI_STAGE_PARTS -u GAUDI_STAGE_DCORE_MASK -u GAUDI_STAGE_BODY -u GAUDI_STAGE_DEBUG
       -u GGML_GAUDI_Q8_TRACE -u GGML_GAUDI_MIN_ITEMS_PER_PART)

echo "build_rev.txt = $REV   runs=$RUNS warmup=$WARMUP"
ARM_NAME="${1:-}"

# The smoke rung (rung_smoke, tests/gaudi-bringup.cpp:207) drives hlthunk_session
# directly and NEVER calls create_hlthunk_launcher, so it cannot print
# "hlthunk launcher: card" (gaudi-launch-hlthunk.cpp:735, printed only by the
# launcher constructor). Its own attestation is: a GAUDI2 device count, the real
# card name out of hw_ip, "[RUNG 1 PASS]" and "gaudi-bringup: smoke OK". The ARMS
# (rung_stage_probe -> create_hlthunk_launcher, gaudi-bringup.cpp:9418) DO print
# the launcher line and are held to it in run() and by the verifier.
smoke() {
    local log="$OUT/h1283_smoke.$REV.log" rc
    env "${CLEAN[@]}" ./gaudi-bringup smoke > "$log" 2>&1; rc=$?
    echo "SMOKE rc=$rc dev=$(grep -c '^device count (GAUDI2): 1$' "$log") card=$(grep -c '^card: HL225' "$log") rung1=$(grep -c '\[RUNG 1 PASS\]' "$log") ok=$(grep -c 'gaudi-bringup: smoke OK' "$log") mock=$(grep -c 'MOCK launcher' "$log") fault=$(grep -cE "$HARD_RE" "$log")"
    [ "$rc" -ne 0 ] && { echo "  !! smoke rc=$rc -- NOT RUNNING the arms"; return 1; }
    [ "$(grep -c '^device count (GAUDI2): 1$' "$log")" -lt 1 ] && { echo "  !! no GAUDI2 device -- NOT RUNNING the arms"; return 1; }
    [ "$(grep -c '^card: HL225' "$log")" -lt 1 ] && { echo "  !! no card attestation (no 'card: HL225' line) -- NOT RUNNING the arms"; return 1; }
    [ "$(grep -c '\[RUNG 1 PASS\]' "$log")" -lt 1 ] && { echo "  !! RUNG 1 did not pass -- NOT RUNNING the arms"; return 1; }
    [ "$(grep -c 'gaudi-bringup: smoke OK' "$log")" -lt 1 ] && { echo "  !! no 'smoke OK' line -- NOT RUNNING the arms"; return 1; }
    [ "$(grep -c 'MOCK launcher' "$log")" -gt 0 ] && { echo "  !! MOCK launcher -- NOT RUNNING the arms"; return 1; }
    grep -m3 -i -E 'pass|fail|smoke' "$log" | sed 's/^/  /' | cut -c1-160
    grep -Eq "$HARD_RE" "$log" && { echo "  !! FAULT after smoke -- NOT RUNNING the arms"; return 1; }
    return 0
}

prep_swap() {
    rm -rf "$SWAP" || return 1
    mkdir -p "$SWAP" || return 1
    cp "$KD/gemv_q4_0_blk128shuf_xp_gaudi2.o" "$SWAP/gemv_q4_0_blk128shuf_xr_gaudi2.o" || return 1
    cp "$KD/tpc_func_lut.bin" "$KD/tpc_func_lut32.bin" "$SWAP/" || return 1
    cmp "$KD/gemv_q4_0_blk128shuf_xp_gaudi2.o" "$SWAP/gemv_q4_0_blk128shuf_xr_gaudi2.o" || return 1
    echo "SWAP $SWAP: objects=$(ls "$SWAP"/*.o | wc -l) files=$(ls "$SWAP" | tr '\n' ' ')"
    md5sum "$KD/gemv_q4_0_blk128shuf_xp_gaudi2.o" "$KD/gemv_q4_0_blk128shuf_xr_gaudi2.o" \
           "$SWAP/gemv_q4_0_blk128shuf_xr_gaudi2.o" 2>/dev/null | sed 's/^/  /'
    return 0
}

# run <tag> <body xr|xp|xp0> <k> <items> <parts> [EXTRA=VAL ...]
run() {
    local tag=$1 body=$2 k=$3 items=$4 parts=$5; shift 5
    local log="$OUT/h1283_${tag}.$REV.log" rc t0 t1 med hdr att fault wall
    local -a E=(GGML_GAUDI_MIN_ITEMS_PER_PART=1 GAUDI_STAGE=4 GAUDI_STAGE_BODY=shuf
                GAUDI_STAGE_K="$k" GAUDI_STAGE_ITEMS="$items" GAUDI_STAGE_PARTS="$parts"
                GAUDI_STAGE_DCORE_MASK=0xF GAUDI_STAGE_RUNS="$RUNS" GAUDI_STAGE_WARMUP="$WARMUP"
                GAUDI_STAGE_XD_PATTERN=1)
    case "$body" in
        xr)  E+=(GGML_GAUDI_KERNEL_PATH="$KD") ;;
        xp)  E+=(GGML_GAUDI_KERNEL_PATH="$SWAP" GAUDI_STAGE_XD_IN_PLANE=1) ;;
        xp0) E+=(GGML_GAUDI_KERNEL_PATH="$SWAP" GAUDI_STAGE_XD_IN_PLANE=0) ;;
        *) echo "bad body $body" >&2; return 2 ;;
    esac
    [ $# -gt 0 ] && E+=("$@")
    t0=$(date +%s)
    env "${CLEAN[@]}" "${E[@]}" ./gaudi-bringup stage_probe > "$log" 2>&1; rc=$?
    t1=$(date +%s)
    wall=$((t1 - t0))
    med="$(grep -m1 '^\[STAGE\] median ' "$log" | cut -c1-170)"
    hdr="$(grep -m1 '^\[STAGE\] body=' "$log" | cut -c1-210)"
    # arm attestation: rung_stage_probe builds the real launcher, which prints
    # "[gaudi-device] hlthunk launcher: card" unconditionally (stderr).
    att=ok; grep -q 'hlthunk launcher: card' "$log" || att=NO_ATTEST
    grep -q 'MOCK launcher' "$log" && att=MOCK
    [ "$rc" -ne 0 ] && att="rc$rc/$att"
    fault=no; grep -Eq "$HARD_RE" "$log" && fault=YES
    printf 'ARM %s body=%s k=%s i=%s p=%s rc=%s att=%s fault=%s wall=%ss | %s\n' \
        "$tag" "$body" "$k" "$items" "$parts" "$rc" "$att" "$fault" "$wall" "$med"
    echo "  HDR $hdr"
    if [ "$fault" = YES ]; then echo "  FAULT lines:"; grep -Em3 "$HARD_RE" "$log" | sed 's/^/    /' | cut -c1-200; fi
    return 0
}

# sweep <reps> then "tag k items parts" ...
sweep() {
    local reps=$1; shift
    local -a cells=("$@")
    local r c
    for ((r = 1; r <= reps; r++)); do
        for c in "${cells[@]}"; do
            # shellcheck disable=SC2086
            set -- $c
            if ((r % 2 == 1)); then
                run "${1}_r${r}_xp" xp "$2" "$3" "$4"
                run "${1}_r${r}_xr" xr "$2" "$3" "$4"
            else
                run "${1}_r${r}_xr" xr "$2" "$3" "$4"
                run "${1}_r${r}_xp" xp "$2" "$3" "$4"
            fi
        done
    done
}

geom() { # <tag> <k> <items> <parts> <expected chunks>
    local tag=$1 k=$2 i=$3 p=$4 want=$5
    local log="$OUT/h1283_geom_${tag}.$REV.log"
    env "${CLEAN[@]}" GGML_GAUDI_MIN_ITEMS_PER_PART=1 GAUDI_STAGE=4 GAUDI_STAGE_BODY=shuf \
        GAUDI_STAGE_K="$k" GAUDI_STAGE_ITEMS="$i" GAUDI_STAGE_PARTS="$p" GAUDI_STAGE_DCORE_MASK=0xF \
        GAUDI_STAGE_RUNS=2 GAUDI_STAGE_WARMUP=1 GAUDI_STAGE_XD_PATTERN=1 \
        GGML_GAUDI_KERNEL_PATH="$KD" GGML_GAUDI_Q8_TRACE=1 \
        ./gaudi-bringup stage_probe > "$log" 2>&1
    local built
    built="$(grep -o 'built [0-9]* chunk(s)' "$log" | sort | uniq -c | tr '\n' ' ')"
    echo "GEOM $tag k=$k i=$i p=$p want=$want built=[$built] fault=$(grep -cE "$HARD_RE" "$log") hdr=[$(grep -m1 -o 'parts=[0-9]* mask=0x[0-9a-f]*' "$log")]"
}

dump() { # <tag> <body> <k> <items> <parts>
    local tag=$1 body=$2 k=$3 i=$4 p=$5
    local bin="$OUT/h1283_dump_${tag}_${body}.bin" log="$OUT/h1283_dump_${tag}_${body}.$REV.log"
    run "dump_${tag}_${body}" "$body" "$k" "$i" "$p" "GAUDI_STAGE_DUMPFILE=$bin" GAUDI_STAGE_RUNS=2 GAUDI_STAGE_WARMUP=1 > /dev/null
    if [ -s "$bin" ]; then
        echo "DUMP $tag body=$body bytes=$(stat -c %s "$bin") md5=$(md5sum "$bin" | cut -d' ' -f1) fault=$(grep -cE "$HARD_RE" "$log")"
    else
        echo "DUMP $tag body=$body NO FILE fault=$(grep -cE "$HARD_RE" "$log")"
    fi
}

case "${1:-}" in
    S1) smoke || exit 1; prep_swap || exit 1
        sweep 6 "gateup_wide 5120 34 24" "qcur_wide 5120 24 24" "qkv_wide 5120 20 20" "out24 17408 24 24" ;;
    S2) smoke || exit 1; prep_swap || exit 1
        sweep 3 "gateup_today 5120 34 16" "qcur_today 5120 24 16" "qkv_today 5120 20 16" "tpc1 17408 10 1" "prod 17408 10 10" ;;
    G)  smoke || exit 1
        geom gateup_wide 5120 34 24 17;  geom gateup_today 5120 34 16 12
        geom qcur_wide 5120 24 24 24;    geom qcur_today 5120 24 16 12
        geom qkv_wide 5120 20 20 20;     geom qkv_today 5120 20 16 10
        geom out24 17408 24 24 24;       geom tpc1 17408 10 1 1;      geom prod 17408 10 10 10 ;;
    D)  smoke || exit 1; prep_swap || exit 1
        for c in "gateup_wide 5120 34 24" "qcur_wide 5120 24 24" "out24 17408 24 24" "prod 17408 10 10"; do
            # shellcheck disable=SC2086
            set -- $c
            dump "$1" xr  "$2" "$3" "$4"
            dump "$1" xp  "$2" "$3" "$4"
            dump "$1" xp0 "$2" "$3" "$4"
        done ;;
    *) echo "usage: $0 S1|S2|G|D" >&2; exit 2 ;;
esac
echo "[h1283 $ARM_NAME] done"
