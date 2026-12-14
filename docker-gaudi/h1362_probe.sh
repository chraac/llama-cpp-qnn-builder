#!/bin/bash
# h1362 -- the blk128 xp body's row-block granularity on the card. One arm per
# invocation; every cell is ONE gaudi-bringup process (the knobs are read once
# per process).
#
#   smoke  first contact: the h1352-identical xp cell (k5120, items 34, parts 16,
#          no in-plane stuffing, no tile tag) against its 80.7 us, then three
#          small cells (k64) whose dumps must be byte-identical: xp / xp256 / xp128.
#   rate   Item 1: the four product shapes at three item sizes (512 / 256 / 128
#          rows per work item) at the product's partitions,
#          ceil(w / ceil(w / 24)) with w the work-item count; every dump is
#          compared with the 512-row body's at the same shape.
#   ablate the equal-load controls (256 @ 17 and 128 @ 17 against 512 @ 17 on
#          gate/up; 256 @ 10 and 128 @ 10 against 512 @ 10 at K 17408) and the
#          TPC sweep at each item size: what a finer item costs when the rows
#          per TPC and the TPC count are held fixed.
#   kab    the per-item fixed work of the 256-row body priced by removing it
#          (xp256noshuf, xp256noact; wrong outputs by design), at the equal-load
#          control and at the best finer-item layout.
#   xr     the xr reader state (shuf = gemv_q4_0_blk128shuf_xr, the reader-only
#          512-row body, scale from x_d) at the product's partitions and at 24.
#          Its dump is compared with the xp body's: the two read the scale from
#          different places, so equality is a cross-check of the in-plane path.
#
# Every cell but the first-contact one runs with GAUDI_STAGE_XD_IN_PLANE=1 (the
# plane carries the real per-block scale), GAUDI_STAGE_XD_PATTERN=1 (a
# non-periodic x_d) and GAUDI_STAGE_W_TILE_TAG=1 (weights differ per 128-row
# tile, so a dump diff can see which tile an item walked). All three are
# value-only; the timing is the body's.
#
# Transport: copy this script into the gate's tree before the sync and run it
# as ONE in-container command:
#   ./docker-gaudi/run_device.sh --host <h> --build-dir ../build_gaudi_fuse -- ./h1362_probe.sh smoke
set -u

[ -d /mnt/build_gaudi ] || { echo "h1362: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
PFX=h1362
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

# shape <tag> -> "k items", items = 512-row groups (= N / 512)
shape_of() {
    case "$1" in
        k64)     echo "64 4" ;;       # N 2048, the small exactness cell
        n17408)  echo "5120 34" ;;    # K 5120, N 17408  (ffn_gate / ffn_up)
        n5120)   echo "17408 10" ;;   # K 17408, N 5120  (ffn_out)
        n5120b)  echo "6144 10" ;;    # K 6144, N 5120   (linear_attn_out / attn_output)
        n6144)   echo "5120 12" ;;    # K 5120, N 6144   (z)
        *)       echo "" ;;
    esac
}

# work-item multiplier of a body (items stay 512-row groups)
wmult() {
    case "$1" in
        xp256|xp256noshuf|xp256noact|xp256noactc0x2|xp256noactbx2|xp256c0x2) echo 2 ;;
        xp128) echo 4 ;;
        *)     echo 1 ;;
    esac
}

# the product's partition rule on w work items: ceil(w / ceil(w / 24)), capped at 24
prod_parts() {
    local w=$1 q p
    q=$(( (w + 23) / 24 ))
    p=$(( (w + q - 1) / q ))
    [ "$p" -gt 24 ] && p=24
    echo "$p"
}

# run_cell <tag> <body> <parts> <xdip 0|1> <tile-tag 0|1> <dump 0|1> [xd-pattern 0|1, default 1]
run_cell() {
    local tag=$1 body=$2 parts=$3 xdip=$4 wtag=$5 dump=$6 xdpat=${7:-1}
    local geo k items
    geo=$(shape_of "$tag")
    # shellcheck disable=SC2086
    set -- $geo
    k=$1; items=$2
    local name="${tag}_${body}_p${parts}"
    local log="$OUT/${PFX}_${name}.$REV.log"
    local dmp="$OUT/${PFX}_${name}_out.bin"
    local rc med flag="" dump_env=()
    [ "$dump" = 1 ] && { rm -f "$dmp"; dump_env=("GAUDI_STAGE_DUMPFILE=$dmp"); }
    env -u GAUDI_STAGE_XD_PATTERN -u GAUDI_STAGE_XD_IN_PLANE -u GAUDI_STAGE_DUMPFILE -u GAUDI_STAGE_DUMPFILE_PLANE \
        -u GAUDI_STAGE_W_TILE_TAG \
        GGML_GAUDI_MIN_ITEMS_PER_PART=1 GAUDI_STAGE=4 GAUDI_STAGE_BODY="$body" \
        GAUDI_STAGE_K="$k" GAUDI_STAGE_ITEMS="$items" GAUDI_STAGE_PARTS="$parts" \
        GAUDI_STAGE_DCORE_MASK=0xF GAUDI_STAGE_RUNS=20 GAUDI_STAGE_WARMUP=5 \
        GAUDI_STAGE_XD_IN_PLANE="$xdip" GAUDI_STAGE_XD_PATTERN="$xdpat" GAUDI_STAGE_W_TILE_TAG="$wtag" \
        ${dump_env[@]+"${dump_env[@]}"} \
        ./gaudi-bringup stage_probe > "$log" 2>&1
    rc=$?
    med=$(sed -n 's/^\[STAGE\] median \([0-9.]*\) us\/run.*/\1/p' "$log" | head -1)
    grep -Eq "$HARD_RE" "$log" && flag="HARD-FAULT"
    [ "$rc" -ne 0 ] && flag="$flag RC=$rc"
    local hdr
    hdr=$(grep -aE '^\[STAGE\] body=' "$log" | head -1 | sed 's/^\[STAGE\] //')
    say "== $tag body=$body parts=$parts k=$k groups=$items rc=$rc med=${med:-NOVAL} bytes=$(stat -c %s "$dmp" 2>/dev/null || echo 0) $flag"
    say "   $hdr"
    grep -aE '^\[STAGE\] (median|dumped)|^\[STAGE (PASS|FAIL)\]|^\[STAGE FAIL\]' "$log" | sed 's/^/   /' | cut -c1-170
    [ -n "$flag" ] && return 3
    [ -z "$med" ] && { say "   !! no median in $log"; return 3; }
    echo "$tag $body $parts ${med:-NOVAL} $(( 512 / $(wmult "$body") )) $(( items * $(wmult "$body") )) $log" >> "$OUT/${PFX}_${ARM}_rows.txt"
    return 0
}

# cmp_out <tag> <body-a> <parts-a> <body-b> <parts-b>
cmp_out() {
    local tag=$1
    local a="$OUT/${PFX}_${tag}_$2_p$3_out.bin"
    local b="$OUT/${PFX}_${tag}_$4_p$5_out.bin"
    local sa sb n
    sa=$(stat -c %s "$a" 2>/dev/null || echo 0)
    sb=$(stat -c %s "$b" 2>/dev/null || echo 0)
    if [ "$sa" -eq 0 ] || [ "$sb" -eq 0 ]; then
        say "CMP $tag $2(p$3) vs $4(p$5): MISSING dump ($sa / $sb B)"
        return 1
    fi
    if [ "$sa" -ne "$sb" ]; then
        say "CMP $tag $2(p$3) vs $4(p$5): SIZE DIFFER ($sa / $sb B)"
        return 2
    fi
    if cmp -s "$a" "$b"; then
        say "CMP $tag $2(p$3) vs $4(p$5): SAME ($sa B)"
        return 0
    fi
    n=$(cmp -l "$a" "$b" | wc -l)
    say "CMP $tag $2(p$3) vs $4(p$5): DIFFER $n of $sa B; first (cmp -l, decimal offset/bytes): $(cmp -l "$a" "$b" | head -1)"
    return 2
}

# the table: one line per cell, with the load on the busiest TPC and the delta
# against the 512-row xp cell of the same shape at the product's partitions
# (the rate arm's rows when this is another arm)
summary() {
    local rows="$OUT/${PFX}_${ARM}_rows.txt"
    local basefile="$OUT/${PFX}_rate_rows.txt"
    [ "$ARM" = rate ] && basefile="$rows"
    [ -s "$rows" ] || { say "  (no rows)"; return 0; }
    say "---- $ARM summary (wall us per launch, median of 20; vs the 512-row xp cell of the same shape) ----"
    awk -v basefile="$basefile" '
        function add(file,   line, f, w, rpi, l2) {
            while ((getline line < file) > 0) {
                n++
                split(line, f, " ")
                t[n] = f[1]; b[n] = f[2]; p[n] = f[3] + 0; v[n] = f[4]
                if (length(f) >= 7) {
                    rpi = f[5] + 0; w = f[6] + 0
                } else {
                    # the rate arm rows predate the two extra columns: read witems from the log
                    rpi = (f[2] == "xp256") ? 256 : ((f[2] == "xp128") ? 128 : 512)
                    w = 0
                    while ((getline l2 < f[5]) > 0) {
                        if (match(l2, /witems=[0-9]+/)) { w = substr(l2, RSTART + 7, RLENGTH - 7) + 0; break }
                    }
                    close(f[5])
                }
                wi[n] = w; r[n] = rpi
                if (f[2] == "xp" && !(f[1] in base)) { base[f[1]] = f[4] }
            }
            close(file)
        }
        BEGIN {
            n = 0
            add(basefile)
            nb = n
            add(ARGV[1])
            for (i = nb + 1; i <= n; i++) {
                k = t[i]; d = "-"
                if ((k in base) && base[k] > 0 && v[i] != "NOVAL") {
                    d = sprintf("%+.1f%%", 100.0 * (v[i] - base[k]) / base[k])
                }
                ipt = (p[i] > 0) ? int((wi[i] + p[i] - 1) / p[i]) : 0
                printf "ROW %-8s %-6s parts=%-2d witems=%-3d items/TPC=%-2d rows/TPC=%-4d med=%-8s vs_xp=%s\n",
                       t[i], b[i], p[i], wi[i], ipt, ipt * r[i], v[i], d
            }
        }' "$rows"
}

rm -f "$OUT/${PFX}_${ARM}_rows.txt"

case "$ARM" in
smoke)
    attest || exit 2
    lut_gate || exit 2
    # first contact: the h1352 cell, knob for knob (its log: 80.7 us at rev 279c6eb639)
    run_cell n17408 xp 16 0 0 0 0 || { say "!! first-contact cell failed"; exit 3; }
    # the three item sizes on a small plane, dumps compared
    for body in xp xp256 xp128; do
        run_cell k64 "$body" 8 1 1 1 || { say "!! stopping at k64/$body"; exit 3; }
    done
    cmp_out k64 xp 8 xp256 8
    cmp_out k64 xp 8 xp128 8
    summary
    exit 0
    ;;
rate)
    attest || exit 2
    lut_gate || exit 2
    for tag in n17408 n5120 n5120b n6144; do
        for body in xp xp256 xp128; do
            w=$(( $(shape_of "$tag" | cut -d' ' -f2) * $(wmult "$body") ))
            run_cell "$tag" "$body" "$(prod_parts "$w")" 1 1 1 || { say "!! stopping at $tag/$body"; exit 3; }
        done
        pp=$(prod_parts "$(shape_of "$tag" | cut -d' ' -f2)")
        cmp_out "$tag" xp "$pp" xp256 "$(prod_parts $(( $(shape_of "$tag" | cut -d' ' -f2) * 2 )))"
        cmp_out "$tag" xp "$pp" xp128 "$(prod_parts $(( $(shape_of "$tag" | cut -d' ' -f2) * 4 )))"
    done
    summary
    exit 0
    ;;
xr)
    attest || exit 2
    lut_gate || exit 2
    for tag in n17408 n5120 n5120b n6144; do
        g=$(shape_of "$tag" | cut -d' ' -f2)
        pp=$(prod_parts "$g")
        run_cell "$tag" shuf "$pp" 1 1 1 || { say "!! stopping at $tag/shuf(p$pp)"; exit 3; }
        cmp_out "$tag" xp "$pp" shuf "$pp"
        run_cell "$tag" shuf 24 1 1 1 || { say "!! stopping at $tag/shuf(p24)"; exit 3; }
    done
    summary
    exit 0
    ;;
ablate)
    attest || exit 2
    lut_gate || exit 2
    # Item 1's equal-load controls and the TPC sweep, gate/up (K 5120, N 17408).
    # 512 @ 17 is the reference (2 items per TPC = 1024 rows); 256 @ 17 and
    # 128 @ 17 carry the SAME 1024 rows per TPC at the same 17 TPCs, so only
    # the item size differs. 512 @ 12 / 24 and 256 / 128 @ 12 / 24 vary the
    # load on the busiest TPC and the TPC count at each item size.
    for spec in "xp 12" "xp 24" "xp256 17" "xp256 12" "xp256 24" "xp128 17" "xp128 24"; do
        # shellcheck disable=SC2086
        set -- $spec
        run_cell n17408 "$1" "$2" 1 1 1 || { say "!! stopping at n17408/$1(p$2)"; exit 3; }
        cmp_out n17408 xp 17 "$1" "$2"
    done
    # K 17408, N 5120: 512 @ 10 is 512 rows per TPC; 256 @ 10 and 128 @ 10
    # carry the same rows per TPC on the same 10 TPCs.
    for spec in "xp256 10" "xp128 10"; do
        # shellcheck disable=SC2086
        set -- $spec
        run_cell n5120 "$1" "$2" 1 1 1 || { say "!! stopping at n5120/$1(p$2)"; exit 3; }
        cmp_out n5120 xp 10 "$1" "$2"
    done
    summary
    exit 0
    ;;
kab)
    attest || exit 2
    lut_gate || exit 2
    # the per-item fixed work of the 256-row body, priced by removing it:
    # xp256noshuf drops the 16 activation shuffles per 32-k block (the operands
    # are the loaded activation vectors themselves), xp256noact also drops the
    # four activation loads and the scale broadcast. The outputs are WRONG BY
    # DESIGN; the dump is only a liveness check that the variant ELF ran, so a
    # DIFFER against xp256 is the expected reading and is not gated.
    # Equal-load controls first (gate/up @ 17, K 17408 @ 10), then the best
    # finer-item layout (gate/up @ 24, K 17408 @ 20).
    for spec in "n17408 17 24" "n5120 10 20"; do
        # shellcheck disable=SC2086
        set -- $spec
        tag=$1
        for parts in $2 $3; do
            for body in xp256 xp256noshuf xp256noact; do
                run_cell "$tag" "$body" "$parts" 1 1 1 || { say "!! stopping at $tag/$body(p$parts)"; exit 3; }
                cmp_out "$tag" xp256 "$2" "$body" "$parts"
            done
        done
    done
    summary
    exit 0
    ;;
kab2)
    attest || exit 2
    lut_gate || exit 2
    # the loop structure of the 256-row body, priced on its activation-free form:
    # xp256noactc0x2 issues all 8 chunks of a 32-k block in one pass (the c0
    # loop unrolled by 2), xp256noactbx2 processes two 32-k blocks per b-loop
    # iteration with their own accumulators. Same liveness rule as kab: the
    # outputs are wrong by design and DIFFER is the expected reading. The dump
    # is compared with the kab arm's xp256noact cell at the control partitions.
    for spec in "n17408 17 24" "n5120 10 20"; do
        # shellcheck disable=SC2086
        set -- $spec
        tag=$1
        for parts in $2 $3; do
            for body in xp256noact xp256noactc0x2 xp256noactbx2; do
                run_cell "$tag" "$body" "$parts" 1 1 1 || { say "!! stopping at $tag/$body(p$parts)"; exit 3; }
                cmp_out "$tag" xp256noact "$2" "$body" "$parts"
            done
        done
    done
    summary
    exit 0
    ;;
kab3)
    attest || exit 2
    lut_gate || exit 2
    # the exact 256-row body with the inner c0 loop unrolled (one pass per
    # 32-k block) and its activation work kept. The 512-row control is not
    # here: its unrolled form needs 41 VRF and spills 15104 B to VLM, so it is
    # off every build list. Unlike kab / kab2 this is a REAL body: the dump
    # must be byte-identical to the 512-row xp dump at the shape's control
    # partitions (the rate arm's), and a DIFFER stops the arm.
    for spec in "n17408 17 24" "n5120 10 20"; do
        # shellcheck disable=SC2086
        set -- $spec
        tag=$1
        for parts in $2 $3; do
            for body in xp256c0x2; do
                run_cell "$tag" "$body" "$parts" 1 1 1 || { say "!! stopping at $tag/$body(p$parts)"; exit 3; }
                if ! cmp_out "$tag" xp "$2" "$body" "$parts"; then
                    say "!! NOT EXACT: $tag/$body(p$parts) differs from the 512-row xp dump"
                    exit 3
                fi
            done
        done
    done
    summary
    exit 0
    ;;
*)
    echo "usage: $0 smoke|rate|xr|ablate|kab|kab2|kab3" >&2
    exit 1
    ;;
esac
