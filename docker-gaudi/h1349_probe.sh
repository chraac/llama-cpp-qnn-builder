#!/bin/bash
# h1349 -- the fused body's exactness gate on the card. One arm per invocation;
# every cell is ONE gaudi-bringup process (the knobs are read once per process).
#
#   plane  Item 1: the activation plane as bytes -- the chain's x_pack (the
#          producer) against the fused write-back variant's plane (body fqd),
#          at K 64 / 2048 / 1024. A difference is named: block, vector, byte,
#          code / scale / replica.
#   out    Item 2: the chain and fused output dumps at the same three shapes.
#
# Transport: copy this script into the gate's tree before the sync and run it
# as ONE in-container command:
#   ./docker-gaudi/run_device.sh --host <h> --build-dir ../build_gaudi_fuse -- ./h1349_probe.sh plane
set -u

[ -d /mnt/build_gaudi ] || { echo "h1349: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
PFX=h1349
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

# h1348: a tree without the TPC LUT payload faulted the device twice on the
# first probe ladder (a kernel that lowers to LOOKUP needs it). Refuse to run.
lut_gate() {
    if [ ! -f kernels/tpc_func_lut.bin ] || [ ! -f kernels/tpc_func_lut32.bin ]; then
        say "  !! no TPC LUT payload in ./kernels -- refusing to run (h1348 faulted the device twice)"
        return 1
    fi
    say "  LUT: func $(stat -c %s kernels/tpc_func_lut.bin) B / func32 $(stat -c %s kernels/tpc_func_lut32.bin) B, rev $REV"
    return 0
}

# run_cell <tag> <k> <items> <body> <kind>
#   kind=plane: dumps the plane (va[0], nb x 1024 B) to ${PFX}_${tag}_${body}_plane.bin
#   kind=out:   dumps the output (va[4], w_pad f32) to ${PFX}_${tag}_${body}_out.bin
# Only the dump the kind names is written.
run_cell() {
    local tag=$1 k=$2 items=$3 body=$4 kind=$5
    local log="$OUT/${PFX}_${tag}_${body}_${kind}.$REV.log"
    local dump="$OUT/${PFX}_${tag}_${body}_${kind}.bin"
    local rc med flag="" dump_var=GAUDI_STAGE_DUMPFILE
    [ "$kind" = plane ] && dump_var=GAUDI_STAGE_DUMPFILE_PLANE
    rm -f "$dump"
    env -u GAUDI_STAGE_XD_PATTERN -u GAUDI_STAGE_XD_IN_PLANE -u GAUDI_STAGE_DUMPFILE -u GAUDI_STAGE_DUMPFILE_PLANE \
        GGML_GAUDI_MIN_ITEMS_PER_PART=1 GAUDI_STAGE=4 GAUDI_STAGE_BODY="$body" \
        GAUDI_STAGE_K="$k" GAUDI_STAGE_ITEMS="$items" GAUDI_STAGE_PARTS=8 \
        GAUDI_STAGE_DCORE_MASK=0xF GAUDI_STAGE_RUNS=20 GAUDI_STAGE_WARMUP=5 \
        GAUDI_STAGE_X_EDGE=1 "$dump_var=$dump" \
        ./gaudi-bringup stage_probe > "$log" 2>&1
    rc=$?
    med=$(sed -n 's/^\[STAGE\] median \([0-9.]*\) us\/run.*/\1/p' "$log" | head -1)
    grep -Eq "$HARD_RE" "$log" && flag="HARD-FAULT"
    [ "$rc" -ne 0 ] && flag="$flag RC=$rc"
    say "== $tag body=$body kind=$kind k=$k items=$items rc=$rc med=${med:-NOVAL} bytes=$(stat -c %s "$dump" 2>/dev/null || echo 0) $flag"
    grep -aE '^\[STAGE\] (body=|dumped)|^\[STAGE (PASS|FAIL)\]|^\[STAGE FAIL\]' "$log" | sed 's/^/   /' | cut -c1-170
    [ -n "$flag" ] && return 3
    return 0
}

# cmp_cell <tag> <kind> <body-a> <body-b>
#   plane: the live bytes are 0..11 of every 64-byte group (8 codes and the f32
#          scale); 12..63 are dead to the reader and the two producers fill them
#          differently (the fused body repeats its own scale there), so they are
#          counted, not gated.
#   out:   every byte is live.
cmp_cell() {
    local tag=$1 kind=$2
    local a="$OUT/${PFX}_${tag}_$3_${kind}.bin"
    local b="$OUT/${PFX}_${tag}_$4_${kind}.bin"
    local sa sb n
    sa=$(stat -c %s "$a" 2>/dev/null || echo 0)
    sb=$(stat -c %s "$b" 2>/dev/null || echo 0)
    if [ "$sa" -eq 0 ] || [ "$sb" -eq 0 ]; then
        say "CMP $tag $kind $3 vs $4: MISSING dump ($sa / $sb B)"
        return 1
    fi
    if [ "$sa" -ne "$sb" ]; then
        say "CMP $tag $kind $3 vs $4: SIZE DIFFER ($sa / $sb B)"
        return 2
    fi
    if cmp -s "$a" "$b"; then
        say "CMP $tag $kind $3 vs $4: SAME ($sa B)"
        return 0
    fi
    if [ "$kind" = plane ]; then
        paste <(od -An -v -tx1 -w64 "$a") <(od -An -v -tx1 -w64 "$b") | awk -v tag="$tag" -v A="$3" -v B="$4" -v sa="$sa" '
            {
                for (j = 1; j <= 64; j++) {
                    x = $j; y = $(j + 64);
                    if (x != y) {
                        g = j - 1; off = (NR - 1) * 64 + g;
                        c = (g < 8) ? "code" : (g < 12) ? "scale" : "dead";
                        n[c]++;
                        if (!(c in first)) { first[c] = off; fv[c] = x "/" y }
                    }
                }
            }
            END {
                if (n["code"] + n["scale"] == 0)
                    printf "CMP %s plane %s vs %s: LIVE SAME (code 0, scale 0 differing of %d B); %d dead byte(s) differ (first at offset %d)\n", tag, A, B, sa, n["dead"], first["dead"];
                else
                    printf "CMP %s plane %s vs %s: LIVE DIFFER code %d scale %d of %d B; first code at offset %d (%s), first scale at offset %d (%s); dead %d\n", tag, A, B, n["code"], n["scale"], sa, first["code"], fv["code"], first["scale"], fv["scale"], n["dead"];
            }'
        return 2
    fi
    n=$(cmp -l "$a" "$b" | wc -l)
    say "CMP $tag $kind $3 vs $4: DIFFER $n of $sa B; first (cmp -l, octal offset/bytes): $(cmp -l "$a" "$b" | head -1)"
    return 2
}

case "$ARM" in
plane)
    attest || exit 2
    lut_gate || exit 2
    for geo in "k64 64 4" "k2048 2048 4" "k1024 1024 34"; do
        # shellcheck disable=SC2086
        set -- $geo
        tag=$1; k=$2; items=$3
        for body in chain fqd; do
            run_cell "$tag" "$k" "$items" "$body" plane || { say "!! stopping at $tag/$body"; exit 3; }
        done
        cmp_cell "$tag" plane chain fqd
    done
    exit 0
    ;;
out)
    attest || exit 2
    lut_gate || exit 2
    for geo in "k64 64 4" "k2048 2048 4" "k1024 1024 34"; do
        # shellcheck disable=SC2086
        set -- $geo
        tag=$1; k=$2; items=$3
        for body in chain fq; do
            run_cell "$tag" "$k" "$items" "$body" out || { say "!! stopping at $tag/$body"; exit 3; }
        done
        cmp_cell "$tag" out chain fq
    done
    exit 0
    ;;
*)
    echo "usage: $0 plane|out" >&2
    exit 1
    ;;
esac
