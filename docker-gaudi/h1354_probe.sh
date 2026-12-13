#!/bin/bash
# h1354 -- does the fused body's extra cost grow with the number of work items?
# The parts sweep at K 5120 / N 17408 on the h1348 fixture. One arm; every cell
# is ONE gaudi-bringup process (the knobs are read once per process).
#
#   sweep  parts in {4,8,16,24} x body in {chain,fr,xp}; K 5120, 34 items,
#          restage on. The output (GAUDI_STAGE_DUMPFILE) is dumped for all three
#          bodies; the activation plane (GAUDI_STAGE_DUMPFILE_PLANE) for chain
#          and fr only (the probe's plane guard excludes xp). The seven live
#          bytes of each block are 0..11 of every 64-byte group.
#
#   chain = the product's two dispatches (quantizer producer, then the reader)
#   fr    = the fused body (f32 activation in, own scratch plane, read back)
#   xp    = the reader alone (the fixture's reader-only baseline)
#   Delta = fr - xp is the fused body's cost over the reader alone; chain - fr
#   is what fusing saves against the two-dispatch chain.
#
# Transport: copy this script into the gate's tree before the sync and run it as
# ONE in-container command:
#   ./docker-gaudi/run_device.sh --host <h> --build-dir ../build_gaudi_fuse -- ./h1354_probe.sh sweep
set -u

[ -d /mnt/build_gaudi ] || { echo "h1354: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
PFX=h1354
ARM="${1:-}"

HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|no usable device|device reset|no TPC function LUTs'

say() { echo "$@"; }

attest() {
    local log="$OUT/${PFX}_${ARM}_smoke.$REV.log"
    ./gaudi-bringup smoke > "$log" 2>&1
    if ! grep -aqE 'card: HL2' "$log"; then
        say "  !! smoke: no HL2 card ($log)"
        return 1
    fi
    say "  ATTEST $(grep -aoE 'hlthunk launcher: card [^|]*|card: HL[0-9]+ +dram: [0-9]+ MB +tpcs: [0-9]+' "$log" | head -1)"
    return 0
}

# h1348: a tree without the TPC LUT payload faulted the device twice. Refuse to run.
lut_gate() {
    if [ ! -f kernels/tpc_func_lut.bin ] || [ ! -f kernels/tpc_func_lut32.bin ]; then
        say "  !! no TPC LUT payload in ./kernels -- refusing to run (h1348 faulted the device twice)"
        return 1
    fi
    say "  LUT: func $(stat -c %s kernels/tpc_func_lut.bin) B / func32 $(stat -c %s kernels/tpc_func_lut32.bin) B, rev $REV"
    return 0
}

# run_cell <parts> <body>: K 5120, 34 items, restage on, mask 0xF (24 TPCs).
# Output dump for every body; plane dump for chain and fr only.
run_cell() {
    local parts=$1 body=$2
    local k=5120 items=34
    local log="$OUT/${PFX}_p${parts}_${body}.$REV.log"
    local outdump="$OUT/${PFX}_p${parts}_${body}_out.bin"
    local planedump="$OUT/${PFX}_p${parts}_${body}_plane.bin"
    local rc med flag="" dump_env=("GAUDI_STAGE_DUMPFILE=$outdump")
    case "$body" in
        chain|fr) dump_env+=("GAUDI_STAGE_DUMPFILE_PLANE=$planedump") ;;
    esac
    rm -f "$outdump" "$planedump"
    env -u GAUDI_STAGE_XD_PATTERN -u GAUDI_STAGE_XD_IN_PLANE \
        -u GAUDI_STAGE_DUMPFILE -u GAUDI_STAGE_DUMPFILE_PLANE \
        GGML_GAUDI_MIN_ITEMS_PER_PART=1 GAUDI_STAGE=4 GAUDI_STAGE_BODY="$body" \
        GAUDI_STAGE_K="$k" GAUDI_STAGE_ITEMS="$items" GAUDI_STAGE_PARTS="$parts" \
        GAUDI_STAGE_DCORE_MASK=0xF GAUDI_STAGE_RUNS=20 GAUDI_STAGE_WARMUP=5 \
        GAUDI_STAGE_X_EDGE=1 GAUDI_STAGE_X_RESTAGE=1 "${dump_env[@]}" \
        ./gaudi-bringup stage_probe > "$log" 2>&1
    rc=$?
    med=$(sed -n 's/^\[STAGE\] median \([0-9.]*\) us\/run.*/\1/p' "$log" | head -1)
    grep -Eq "$HARD_RE" "$log" && flag="HARD-FAULT"
    [ "$rc" -ne 0 ] && flag="$flag RC=$rc"
    say "== parts=$parts body=$body rc=$rc med=${med:-NOVAL} out=$(stat -c %s "$outdump" 2>/dev/null || echo 0) plane=$(stat -c %s "$planedump" 2>/dev/null || echo 0) $flag"
    grep -aE '^\[STAGE\] body=|^\[STAGE\] median|^\[STAGE (PASS|FAIL)\]|^\[STAGE FAIL\]' "$log" | sed 's/^/   /' | cut -c1-165
    [ -n "$flag" ] && return 3
    return 0
}

case "$ARM" in
sweep)
    attest || exit 2
    lut_gate || exit 2
    for parts in 4 8 16 24; do
        for body in chain fr xp; do
            run_cell "$parts" "$body" || { say "!! stopping at parts=$parts/$body"; exit 3; }
        done
    done
    say "h1354 sweep complete: 12 cells"
    exit 0
    ;;
*)
    echo "usage: $0 sweep" >&2
    exit 1
    ;;
esac
