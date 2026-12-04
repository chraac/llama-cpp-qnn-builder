#!/bin/bash
# h1285 -- the ablation ladder at the 27B's geometries (model-free stage probe;
# zero build; 160 probe runs, 0 model loads). Runs INSIDE the device container,
# cwd /mnt/build_gaudi (run_device.sh `-- bash ./h1285_ablation_probe.sh <G|D|S>`).
#
# Campaign (plans/h1285-new-kernel-ablation-ladder-handover.md): ONE instrument
# (the stage probe) measures four bodies at the 27B's real decode geometries:
#   xp      the shipped in-plane body kernels/gemv_q4_0_blk128shuf_xp_gaudi2.o,
#           copied as gemv_q4_0_blk128shuf_xr_gaudi2.o into $SWAP/xp and run with
#           GAUDI_STAGE_XD_IN_PLANE=1;
#   xr      kernels/gemv_q4_0_blk128shuf_xr_gaudi2.o, GGML_GAUDI_KERNEL_PATH=$KD,
#           GAUDI_STAGE_XD_IN_PLANE=0;
#   const   old-body const twin (wrong arithmetic by design; a timing reference,
#           not a candidate) -- kernels_h126/const/gemv_q4_0_blk128shuf_xr_gaudi2.o
#           copied into $SWAP/const, GAUDI_STAGE_XD_IN_PLANE=0;
#   stage3  retired stage3 probe body (artefact reference) -- kernels_h126/stage3/
#           gemv_q4_0_blk128shuf_xr_gaudi2.o copied into $SWAP/stage3, xd=0.
# The swap dirs are built HERE in the container, each with exactly one .o (under
# the shuf selector's filename) plus both LUT blobs; every copy is cmp'd and the
# md5 of all four source objects is printed. The driver REFUSES if any source
# object is missing.
#
# Cells (k, items, parts): tpc1 17408 10 1 | prod 17408 10 10 | out24_p12 17408 24 12 |
#   out24 17408 24 24 | gateup_today 5120 34 16 | gateup_wide 5120 34 24 |
#   qcur_today 5120 24 16 | qcur_wide 5120 24 24 | dinp_today 5120 20 16 |
#   dinp_wide 5120 20 20.
# 4 repetitions per cell; each repetition runs the four bodies back to back in a
# rotated order: r1 xp xr const stage3 | r2 stage3 const xr xp | r3 xr xp stage3 const |
# r4 const stage3 xp xr. Log names h1285_<cell>_r<r>_<body>.<rev>.log.
#
# Every arm: GAUDI_STAGE=4 GAUDI_STAGE_BODY=shuf GAUDI_STAGE_XD_PATTERN=1
# GAUDI_STAGE_DCORE_MASK=0xF GGML_GAUDI_MIN_ITEMS_PER_PART=1 GAUDI_STAGE_RUNS=40
# GAUDI_STAGE_WARMUP=8.
#
# Invocations:
#   G  geometry proof: the 10 cells under GGML_GAUDI_Q8_TRACE=1 (RUNS=2 WARMUP=1),
#      one GEOM line per cell with the launcher's `built N chunk(s)`.
#   D  dumps (GAUDI_STAGE_DUMPFILE) for cells prod, out24, qcur_wide, tpc1 x the
#      four bodies (xp xr const stage3), one DUMP line per dump with bytes and md5.
#   S  smoke + swap prep + the 160-run sweep (10 cells x 4 reps x 4 bodies).
# build_rev.txt is only read for the log names and printed; NO rev argument is
# checked (the MME lane may move it; the run uses whatever gaudi-bringup is here).
#
# A hard-fault string, a MOCK line, a missing card attestation or a non-zero rc
# STOPS the invocation at the first occurrence (no retry, no next arm).
# Test seam (defaults keep the card behaviour): H1285_TREE=/mnt/build_gaudi,
# H1285_OUT=${RUN_LOG_PATH:-/mnt/run_logs}/gaudi. The card run sets neither.
set -u

TREE="${H1285_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1285: tree not found: $TREE" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(tr -d '\r\n' < build_rev.txt 2>/dev/null || true)"
[ -n "$REV" ] || REV=unknown
OUT="${H1285_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi}"
mkdir -p "$OUT" || exit 1
export LD_LIBRARY_PATH="$TREE:${LD_LIBRARY_PATH:-}"
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH="$TREE/kernels"
export GGML_GAUDI_REQUIRE_DEVICE=1

KD="$TREE/kernels"
REF="$TREE/kernels_h126"
SWAP="$TREE/kernels_h1285"
OBJNAME=gemv_q4_0_blk128shuf_xr_gaudi2.o
XP_SRC="$KD/gemv_q4_0_blk128shuf_xp_gaudi2.o"
XR_SRC="$KD/gemv_q4_0_blk128shuf_xr_gaudi2.o"
CONST_SRC="$REF/const/gemv_q4_0_blk128shuf_xr_gaudi2.o"
STAGE3_SRC="$REF/stage3/gemv_q4_0_blk128shuf_xr_gaudi2.o"
RUNS=40
WARMUP=8
HARD_RE='tpc_hbw_rresp_err|AXI|CS [0-9]+ not completed|submit_at: ioctl failed|Device or resource busy|STAGE FAIL|stage_probe FAILED|no usable device|alloc failed|MOCK launcher|page fault'
CLEAN=(-u GAUDI_STAGE_XD_IN_PLANE -u GAUDI_STAGE_XD_PATTERN -u GAUDI_STAGE_DUMPFILE
       -u GAUDI_STAGE_RUNS -u GAUDI_STAGE_WARMUP -u GAUDI_STAGE_K -u GAUDI_STAGE_ITEMS
       -u GAUDI_STAGE_PARTS -u GAUDI_STAGE_DCORE_MASK -u GAUDI_STAGE_BODY -u GAUDI_STAGE_DEBUG
       -u GGML_GAUDI_Q8_TRACE -u GGML_GAUDI_MIN_ITEMS_PER_PART)

INV="${1:-}"
case "$INV" in G|D|S) ;; *) echo "usage: $0 G|D|S" >&2; exit 2 ;; esac

echo "h1285 ablation probe: build_rev.txt=$REV tree=$TREE out=$OUT runs=$RUNS warmup=$WARMUP inv=$INV"
echo "BODIES: xp = shipped in-plane body (xd-in-plane=1) | xr = reader-only body (xd=0) | const = old-body const twin (wrong arithmetic by design; a timing reference, not a candidate) | stage3 = retired stage3 probe body (artefact reference)"

# The smoke rung drives hlthunk_session directly and does NOT print the launcher
# line; its own attestation is the GAUDI2 device count + card name + RUNG 1 + OK.
smoke() {
    local log="$OUT/h1285_smoke.$REV.log" rc
    env "${CLEAN[@]}" ./gaudi-bringup smoke > "$log" 2>&1; rc=$?
    echo "SMOKE rc=$rc dev=$(grep -c '^device count (GAUDI2): 1$' "$log") card=$(grep -c '^card: HL225' "$log") rung1=$(grep -c '\[RUNG 1 PASS\]' "$log") ok=$(grep -c 'gaudi-bringup: smoke OK' "$log") mock=$(grep -c 'MOCK launcher' "$log") fault=$(grep -cE "$HARD_RE" "$log")"
    [ "$rc" -ne 0 ] && { echo "  !! smoke rc=$rc -- NOT RUNNING"; return 1; }
    [ "$(grep -c '^device count (GAUDI2): 1$' "$log")" -lt 1 ] && { echo "  !! no GAUDI2 device -- NOT RUNNING"; return 1; }
    [ "$(grep -c '^card: HL225' "$log")" -lt 1 ] && { echo "  !! no card attestation -- NOT RUNNING"; return 1; }
    [ "$(grep -c '\[RUNG 1 PASS\]' "$log")" -lt 1 ] && { echo "  !! RUNG 1 did not pass -- NOT RUNNING"; return 1; }
    [ "$(grep -c 'gaudi-bringup: smoke OK' "$log")" -lt 1 ] && { echo "  !! no 'smoke OK' -- NOT RUNNING"; return 1; }
    [ "$(grep -c 'MOCK launcher' "$log")" -gt 0 ] && { echo "  !! MOCK launcher -- NOT RUNNING"; return 1; }
    grep -m3 -i -E 'pass|fail|smoke' "$log" | sed 's/^/  /' | cut -c1-160
    grep -Eq "$HARD_RE" "$log" && { echo "  !! FAULT after smoke -- NOT RUNNING"; return 1; }
    return 0
}

# Build the private swap dirs from the source objects; refuse a missing object.
prep_swap() {
    local f d
    for f in "$XP_SRC" "$XR_SRC" "$CONST_SRC" "$STAGE3_SRC"; do
        [ -f "$f" ] || { echo "h1285: REFUSING: missing source object: $f" >&2; return 1; }
    done
    rm -rf "$SWAP" || return 1
    mkdir -p "$SWAP/xp" "$SWAP/const" "$SWAP/stage3" || return 1
    cp "$XP_SRC"     "$SWAP/xp/$OBJNAME"     || return 1
    cp "$CONST_SRC"  "$SWAP/const/$OBJNAME"  || return 1
    cp "$STAGE3_SRC" "$SWAP/stage3/$OBJNAME" || return 1
    for d in xp const stage3; do
        cp "$KD/tpc_func_lut.bin" "$KD/tpc_func_lut32.bin" "$SWAP/$d/" || return 1
    done
    cmp "$XP_SRC"     "$SWAP/xp/$OBJNAME"     || { echo "h1285: REFUSING: cmp failed for $SWAP/xp" >&2; return 1; }
    cmp "$CONST_SRC"  "$SWAP/const/$OBJNAME"  || { echo "h1285: REFUSING: cmp failed for $SWAP/const" >&2; return 1; }
    cmp "$STAGE3_SRC" "$SWAP/stage3/$OBJNAME" || { echo "h1285: REFUSING: cmp failed for $SWAP/stage3" >&2; return 1; }
    for d in xp const stage3; do
        echo "SWAP $d: objects=$(ls "$SWAP/$d"/*.o 2>/dev/null | wc -l) files=[$(ls "$SWAP/$d" | tr '\n' ' ')] md5=$(md5sum "$SWAP/$d/$OBJNAME" | awk '{print $1}')"
    done
    echo "OBJECTS md5 (xp, xr, const, stage3):"
    md5sum "$XP_SRC" "$XR_SRC" "$CONST_SRC" "$STAGE3_SRC" | sed 's/^/  /'
    return 0
}

# run <tag> <cell> <rep> <body> <k> <items> <parts> [EXTRA=VAL ...]
run() {
    local tag=$1 cell=$2 rep=$3 body=$4 k=$5 items=$6 parts=$7; shift 7
    local log="$OUT/h1285_${tag}.$REV.log" rc med min max traffic pparts hdr att fault label
    local -a E=(GGML_GAUDI_MIN_ITEMS_PER_PART=1 GAUDI_STAGE=4 GAUDI_STAGE_BODY=shuf
                GAUDI_STAGE_K="$k" GAUDI_STAGE_ITEMS="$items" GAUDI_STAGE_PARTS="$parts"
                GAUDI_STAGE_DCORE_MASK=0xF GAUDI_STAGE_RUNS="$RUNS" GAUDI_STAGE_WARMUP="$WARMUP"
                GAUDI_STAGE_XD_PATTERN=1)
    case "$body" in
        xp)     E+=(GGML_GAUDI_KERNEL_PATH="$SWAP/xp"     GAUDI_STAGE_XD_IN_PLANE=1) ;;
        xr)     E+=(GGML_GAUDI_KERNEL_PATH="$KD"          GAUDI_STAGE_XD_IN_PLANE=0) ;;
        const)  E+=(GGML_GAUDI_KERNEL_PATH="$SWAP/const"  GAUDI_STAGE_XD_IN_PLANE=0) ;;
        stage3) E+=(GGML_GAUDI_KERNEL_PATH="$SWAP/stage3" GAUDI_STAGE_XD_IN_PLANE=0) ;;
        *) echo "bad body $body" >&2; return 2 ;;
    esac
    [ $# -gt 0 ] && E+=("$@")
    env "${CLEAN[@]}" "${E[@]}" ./gaudi-bringup stage_probe > "$log" 2>&1; rc=$?
    med="$(grep -m1 -o 'median [0-9.]* us/run' "$log" | awk '{print $2}')"
    min="$(grep -m1 -o '(min [0-9.]* max [0-9.]*)' "$log" | sed -E 's/\(min ([0-9.]+) max ([0-9.]+)\)/\1/')"
    max="$(grep -m1 -o '(min [0-9.]* max [0-9.]*)' "$log" | sed -E 's/\(min ([0-9.]+) max ([0-9.]+)\)/\2/')"
    traffic="$(grep -m1 -o 'traffic [0-9.]* MB' "$log" | awk '{print $2}')"
    pparts="$(grep -m1 -o '([0-9]* parts)' "$log" | sed -E 's/\(([0-9]+) parts\)/\1/')"
    hdr="$(grep -m1 -o 'parts=[0-9]* mask=0x[0-9a-f]*' "$log")"
    att=ok; grep -q 'hlthunk launcher: card' "$log" || att=NO_ATTEST
    grep -q 'MOCK launcher' "$log" && att=MOCK
    [ "$rc" -ne 0 ] && att="rc$rc/$att"
    fault=no; grep -Eq "$HARD_RE" "$log" && fault=YES
    label=""
    case "$body" in
        const)  label=" [old-body const twin (wrong arithmetic by design; a timing reference, not a candidate)]" ;;
        stage3) label=" [retired stage3 probe body (artefact reference)]" ;;
    esac
    printf 'ARM cell=%s rep=%s body=%s k=%s i=%s p=%s rc=%s att=%s fault=%s med=%s min=%s max=%s traffic=%sMB parts=%s hdr=[%s] log=%s%s\n' \
        "$cell" "$rep" "$body" "$k" "$items" "$parts" "$rc" "$att" "$fault" \
        "${med:-NA}" "${min:-NA}" "${max:-NA}" "${traffic:-NA}" "${pparts:-NA}" "$hdr" "$(basename "$log")" "$label"
    if [ "$rc" -ne 0 ] || [ "$att" != ok ] || [ "$fault" = YES ]; then
        echo "!! h1285 STOP [$tag]: rc=$rc att=$att fault=$fault -- no retry, no next arm"
        grep -Em3 "$HARD_RE" "$log" | sed 's/^/    /' | cut -c1-200
        tail -n 5 "$log" | sed 's/^/    /' | cut -c1-200
        return 1
    fi
    return 0
}

# sweep: 10 cells x 4 reps x 4 bodies; per repetition the bodies run back to back
# in the rotated order.
sweep() {
    local c r b cell k i p order
    local -a cells=( "tpc1 17408 10 1" "prod 17408 10 10" "out24_p12 17408 24 12" \
                     "out24 17408 24 24" "gateup_today 5120 34 16" "gateup_wide 5120 34 24" \
                     "qcur_today 5120 24 16" "qcur_wide 5120 24 24" \
                     "dinp_today 5120 20 16" "dinp_wide 5120 20 20" )
    for c in "${cells[@]}"; do
        set -- $c; cell=$1; k=$2; i=$3; p=$4
        for r in 1 2 3 4; do
            case "$r" in
                1) order="xp xr const stage3" ;;
                2) order="stage3 const xr xp" ;;
                3) order="xr xp stage3 const" ;;
                4) order="const stage3 xp xr" ;;
            esac
            for b in $order; do
                run "${cell}_r${r}_${b}" "$cell" "$r" "$b" "$k" "$i" "$p" || return 1
            done
        done
    done
    return 0
}

# geom <cell> <k> <items> <parts> <want chunks>
geom() {
    local cell=$1 k=$2 i=$3 p=$4 want=$5
    local log="$OUT/h1285_geom_${cell}.$REV.log" rc counts distinct
    env "${CLEAN[@]}" GGML_GAUDI_MIN_ITEMS_PER_PART=1 GAUDI_STAGE=4 GAUDI_STAGE_BODY=shuf \
        GAUDI_STAGE_K="$k" GAUDI_STAGE_ITEMS="$i" GAUDI_STAGE_PARTS="$p" GAUDI_STAGE_DCORE_MASK=0xF \
        GAUDI_STAGE_RUNS=2 GAUDI_STAGE_WARMUP=1 GAUDI_STAGE_XD_PATTERN=1 \
        GGML_GAUDI_KERNEL_PATH="$KD" GGML_GAUDI_Q8_TRACE=1 \
        ./gaudi-bringup stage_probe > "$log" 2>&1; rc=$?
    counts="$(grep -o 'built [0-9]* chunk(s)' "$log" | sort | uniq -c | tr '\n' ' ')"
    distinct="$(grep -o 'built [0-9]* chunk(s)' "$log" | awk '{print $2}' | sort -nu | tr '\n' ' ')"
    echo "GEOM cell=$cell k=$k i=$i p=$p want=$want built=[$counts] distinct=[$distinct] rc=$rc fault=$(grep -cE "$HARD_RE" "$log") hdr=[$(grep -m1 -o 'parts=[0-9]* mask=0x[0-9a-f]*' "$log")]"
    if [ "$rc" -ne 0 ] || [ "$(grep -cE "$HARD_RE" "$log")" -gt 0 ] || [ "$distinct" != "$want " ]; then
        echo "!! h1285 STOP [geom $cell]: rc=$rc want=$want distinct=[$distinct] -- no retry, no next cell"
        tail -n 5 "$log" | sed 's/^/    /' | cut -c1-200
        return 1
    fi
    return 0
}

# dump <cell> <body> <k> <items> <parts>
dump() {
    local cell=$1 body=$2 k=$3 i=$4 p=$5
    local bin="$OUT/h1285_dump_${cell}_${body}.bin"
    local log="$OUT/h1285_dump_${cell}_${body}.$REV.log"
    local out rc label=""
    out="$(run "dump_${cell}_${body}" "$cell" "-" "$body" "$k" "$i" "$p" \
            "GAUDI_STAGE_DUMPFILE=$bin" GAUDI_STAGE_RUNS=2 GAUDI_STAGE_WARMUP=1)"
    rc=$?
    if [ "$rc" -ne 0 ]; then printf '%s\n' "$out"; return 1; fi
    case "$body" in
        const)  label=" [old-body const twin (wrong arithmetic by design; a timing reference, not a candidate)]" ;;
        stage3) label=" [retired stage3 probe body (artefact reference)]" ;;
    esac
    if [ -s "$bin" ]; then
        echo "DUMP cell=$cell body=$body bytes=$(stat -c %s "$bin") md5=$(md5sum "$bin" | awk '{print $1}') fault=$(grep -cE "$HARD_RE" "$log")$label"
    else
        echo "DUMP cell=$cell body=$body NO FILE fault=$(grep -cE "$HARD_RE" "$log")$label"
        return 1
    fi
    return 0
}

case "$INV" in
    G)
        smoke || exit 1
        geom tpc1        17408 10  1 1  || exit 1
        geom prod        17408 10 10 10 || exit 1
        geom out24_p12   17408 24 12 12 || exit 1
        geom out24       17408 24 24 24 || exit 1
        geom gateup_today 5120 34 16 12 || exit 1
        geom gateup_wide  5120 34 24 17 || exit 1
        geom qcur_today   5120 24 16 12 || exit 1
        geom qcur_wide    5120 24 24 24 || exit 1
        geom dinp_today   5120 20 16 10 || exit 1
        geom dinp_wide    5120 20 20 20 || exit 1
        ;;
    D)
        smoke || exit 1
        prep_swap || exit 1
        for c in "prod 17408 10 10" "out24 17408 24 24" "qcur_wide 5120 24 24" "tpc1 17408 10 1"; do
            set -- $c
            for b in xp xr const stage3; do
                dump "$1" "$b" "$2" "$3" "$4" || exit 1
            done
        done
        ;;
    S)
        smoke || exit 1
        prep_swap || exit 1
        sweep || exit 1
        ;;
esac
echo "[h1285 $INV] done (rev=$REV)"
