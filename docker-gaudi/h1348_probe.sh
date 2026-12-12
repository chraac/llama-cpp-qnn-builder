#!/bin/bash
# h1348 -- the shape-C gate's card arms (the fused quantizer + GEMV body, the
# local-memory form). One arm per invocation; every cell is ONE gaudi-bringup
# process (the knobs are read once per process).
#
#   vlm   Item 1: the vector local memory size probe (GAUDI_STAGE_BODY=vlm) at
#         4 / 8 / 16 / 20 / 32 / 64 / 80 KB. 20 KB is the small-buffer form's
#         K = 17408 need (19.6 KB); 80 KB is tpc-clang's architecture limit
#         (MAX_VLM). The full plane needs 160 KB (K = 5120) and 544 KB
#         (K = 17408); those are NOT run: overrunning a documented limit is not
#         something this gate does.
#
# Transport: copy this script into the gate's tree before the sync and run it
# as ONE in-container command:
#   ./docker-gaudi/run_device.sh --host <h> --build-dir ../build_gaudi_fuse -- ./h1348_probe.sh vlm
set -u

[ -d /mnt/build_gaudi ] || { echo "h1348: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
PFX=h1348
ARM="${1:-}"

HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|no usable device|device reset'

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

case "$ARM" in
vlm)
    attest || exit 2
    for kb in 4 8 16 20 32 64 80; do
        log="$OUT/${PFX}_vlm_${kb}KB.$REV.log"
        env -u GAUDI_STAGE_XD_PATTERN -u GAUDI_STAGE_XD_IN_PLANE \
            GGML_GAUDI_MIN_ITEMS_PER_PART=1 GAUDI_STAGE=4 GAUDI_STAGE_BODY=vlm \
            GAUDI_STAGE_VLM_KB="$kb" GAUDI_STAGE_RUNS=1 GAUDI_STAGE_WARMUP=0 \
            GAUDI_STAGE_DUMPFILE="$OUT/${PFX}_vlm_${kb}KB_dump.bin" \
            ./gaudi-bringup stage_probe > "$log" 2>&1
        rc=$?
        flag=""
        grep -Eq "$HARD_RE" "$log" && flag="HARD-FAULT"
        [ "$rc" -ne 0 ] && flag="$flag RC=$rc"
        say "== vlm ${kb} KB rc=$rc $flag"
        grep -aE '^\[STAGE\] (body=|vlm )|^\[STAGE (PASS|FAIL)\]|^\[STAGE FAIL\]' "$log" | sed 's/^/   /'
        if [ -n "$flag" ]; then
            say "!! stopping the ladder at ${kb} KB ($flag)"
            exit 3
        fi
    done
    ;;
fq)
    attest || exit 2
    # The fused body's plane fits the card's vector local memory only up to
    # K = 2048 (69.6 KB with the 4 KiB base; 80 KB is the limit), so the
    # gate's own geometries (K 5120 / 17408) cannot run. These are the
    # shapes where it does fit, at the shipped decode partition count (8).
    for geo in "k64 64 4" "k2048 2048 4" "k1024 1024 34"; do
        # shellcheck disable=SC2086
        set -- $geo
        tag=$1; k=$2; items=$3
        for body in chain fq xp; do
            dump="$OUT/${PFX}_${tag}_${body}.bin"
            log="$OUT/${PFX}_${tag}_${body}.$REV.log"
            extra=()
            [ "$body" = xp ] && extra+=(GAUDI_STAGE_XD_IN_PLANE=1)
            rm -f "$dump"
            env -u GAUDI_STAGE_XD_PATTERN -u GAUDI_STAGE_XD_IN_PLANE \
                GGML_GAUDI_MIN_ITEMS_PER_PART=1 GAUDI_STAGE=4 GAUDI_STAGE_BODY="$body" \
                GAUDI_STAGE_K="$k" GAUDI_STAGE_ITEMS="$items" GAUDI_STAGE_PARTS=8 \
                GAUDI_STAGE_DCORE_MASK=0xF GAUDI_STAGE_RUNS=20 GAUDI_STAGE_WARMUP=5 \
                GAUDI_STAGE_X_EDGE=1 GAUDI_STAGE_DUMPFILE="$dump" \
                ${extra[@]+"${extra[@]}"} \
                ./gaudi-bringup stage_probe > "$log" 2>&1
            rc=$?
            med=$(sed -n 's/^\[STAGE\] median \([0-9.]*\) us\/run.*/\1/p' "$log" | head -1)
            say "== $tag body=$body k=$k items=$items rc=$rc med=${med:-NOVAL} dump=$(md5sum "$dump" 2>/dev/null | cut -c1-8) bytes=$(stat -c %s "$dump" 2>/dev/null || echo 0)"
            grep -aE '^\[STAGE\] body=|^\[STAGE (PASS|FAIL)\]|^\[STAGE FAIL\]' "$log" | sed 's/^/   /' | cut -c1-150
            if grep -Eq "$HARD_RE" "$log"; then
                say "!! HARD FAULT in $tag/$body -- stopping"
                exit 3
            fi
        done
        a="$OUT/${PFX}_${tag}_fq.bin"; b="$OUT/${PFX}_${tag}_chain.bin"
        if [ ! -s "$a" ] || [ ! -s "$b" ]; then
            say "CMP $tag fq vs chain: MISSING dump"
        elif cmp -s "$a" "$b"; then
            say "CMP $tag fq vs chain: SAME ($(stat -c %s "$a") B)"
        else
            say "CMP $tag fq vs chain: DIFFER ($(cmp -l "$a" "$b" | wc -l) bytes of $(stat -c %s "$a"))"
        fi
    done
    ;;
*)
    echo "usage: $0 vlm|fq" >&2
    exit 1
    ;;
esac
