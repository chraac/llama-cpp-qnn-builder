#!/bin/bash
# h1352 -- the hand-pipelined fused body (gemv_q4_0_blk128shuf_xp_fr) on the card. One arm per
# invocation; every cell is ONE gaudi-bringup process (the knobs are read once
# per process).
#
#   smoke  one cell (k64, fr, out): the script and the body's registration.
#   plane  Item 3: the activation plane as bytes -- the chain's x_pack (the
#          producer) against the fr arm's scratch plane (region 0), at
#          K 64 / 1024 / 2048 and the 27B's two shapes. GAUDI_STAGE_X_RESTAGE=1
#          on every cell (the warmup's plane is then resident in the caches);
#          K 64 also without it. A difference is named: offset, code / scale.
#   out    Item 3: the chain, fs, fr and xp output dumps at the same shapes;
#          the medians of the four arms are the price rows (fs is the h1350
#          attribution baseline, xp the reader alone).
#
# Layout: the h1348/h1349 cells keep parts=8; the 27B shapes run at the
# product's layout for a 27B decode graph (16 partitions, kDecodePartsSmallGraph),
# mask 0xF (24 TPCs).
#
# Transport: copy this script into the gate's tree before the sync and run it
# as ONE in-container command:
#   ./docker-gaudi/run_device.sh --host <h> --build-dir ../build_gaudi_fuse -- ./h1352_probe.sh plane
set -u

[ -d /mnt/build_gaudi ] || { echo "h1352: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
PFX=h1352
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

# shape <tag> -> "k items parts"
shape_of() {
    case "$1" in
        k64)    echo "64 4 8" ;;
        k1024)  echo "1024 34 8" ;;
        k2048)  echo "2048 4 8" ;;
        k5120)  echo "5120 34 16" ;;
        k17408) echo "17408 10 16" ;;
        *)      echo "" ;;
    esac
}

# run_cell <tag> <restage 0|1> <body> <kind>
#   kind=plane: dumps the plane (nb x 1024 B) to ${PFX}_${tag}_${body}_${kind}.bin
#   kind=out:   dumps the output (w_pad f32) to ${PFX}_${tag}_${body}_${kind}.bin
# A restage=1 cell gets the suffix _rs in its file names.
run_cell() {
    local tag=$1 rs=$2 body=$3 kind=$4
    local geo k items parts
    geo=$(shape_of "$tag")
    # shellcheck disable=SC2086
    set -- $geo
    k=$1; items=$2; parts=$3
    local name="$tag"; [ "$rs" = 1 ] && name="${tag}_rs"
    local log="$OUT/${PFX}_${name}_${body}_${kind}.$REV.log"
    local dump="$OUT/${PFX}_${name}_${body}_${kind}.bin"
    local rc med flag="" dump_var=GAUDI_STAGE_DUMPFILE
    [ "$kind" = plane ] && dump_var=GAUDI_STAGE_DUMPFILE_PLANE
    rm -f "$dump"
    env -u GAUDI_STAGE_XD_PATTERN -u GAUDI_STAGE_XD_IN_PLANE -u GAUDI_STAGE_DUMPFILE -u GAUDI_STAGE_DUMPFILE_PLANE \
        GGML_GAUDI_MIN_ITEMS_PER_PART=1 GAUDI_STAGE=4 GAUDI_STAGE_BODY="$body" \
        GAUDI_STAGE_K="$k" GAUDI_STAGE_ITEMS="$items" GAUDI_STAGE_PARTS="$parts" \
        GAUDI_STAGE_DCORE_MASK=0xF GAUDI_STAGE_RUNS=20 GAUDI_STAGE_WARMUP=5 \
        GAUDI_STAGE_X_EDGE=1 GAUDI_STAGE_X_RESTAGE="$rs" "$dump_var=$dump" \
        ./gaudi-bringup stage_probe > "$log" 2>&1
    rc=$?
    med=$(sed -n 's/^\[STAGE\] median \([0-9.]*\) us\/run.*/\1/p' "$log" | head -1)
    grep -Eq "$HARD_RE" "$log" && flag="HARD-FAULT"
    [ "$rc" -ne 0 ] && flag="$flag RC=$rc"
    say "== $name body=$body kind=$kind k=$k items=$items parts=$parts restage=$rs rc=$rc med=${med:-NOVAL} bytes=$(stat -c %s "$dump" 2>/dev/null || echo 0) $flag"
    grep -aE '^\[STAGE\] (body=|dumped|x restaged)|^\[STAGE (PASS|FAIL)\]|^\[STAGE FAIL\]' "$log" | sed 's/^/   /' | cut -c1-150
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
    say "CMP $tag $kind $3 vs $4: DIFFER $n of $sa B; first (cmp -l, decimal offset/bytes): $(cmp -l "$a" "$b" | head -1)"
    return 2
}

case "$ARM" in
smoke)
    attest || exit 2
    lut_gate || exit 2
    run_cell k64 1 fr out || { say "!! smoke cell failed"; exit 3; }
    exit 0
    ;;
plane)
    attest || exit 2
    lut_gate || exit 2
    for tag in k64 k1024 k2048 k5120 k17408; do
        for rs in 1; do
            for body in chain fr; do
                run_cell "$tag" "$rs" "$body" plane || { say "!! stopping at $tag/$body"; exit 3; }
            done
            cmp_cell "${tag}_rs" plane chain fr
        done
    done
    # Item 3: K 64 also without the restage
    for body in chain fr; do
        run_cell k64 0 "$body" plane || { say "!! stopping at k64/$body"; exit 3; }
    done
    cmp_cell k64 plane chain fr
    exit 0
    ;;
out)
    attest || exit 2
    lut_gate || exit 2
    for tag in k64 k1024 k2048 k5120 k17408; do
        for body in chain fs fr xp; do
            run_cell "$tag" 1 "$body" out || { say "!! stopping at $tag/$body"; exit 3; }
        done
        cmp_cell "${tag}_rs" out chain fr
    done
    for body in chain fr; do
        run_cell k64 0 "$body" out || { say "!! stopping at k64/$body"; exit 3; }
    done
    cmp_cell k64 out chain fr
    exit 0
    ;;
*)
    echo "usage: $0 smoke|plane|out" >&2
    exit 1
    ;;
esac
