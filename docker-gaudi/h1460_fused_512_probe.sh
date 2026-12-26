#!/bin/bash
# h1460 -- fused Q4_0 blk128 decode: shipped 512-row body (bias) against the
# shipped 256-row body (bias256c0x2) on the N sweep at K 5120, 6144 and 17408.
# Runs INSIDE the device container, one gaudi-bringup process per cell (the
# knobs are read once per process).
#
#   ./h1460_fused_512_probe.sh sweep
#
# Model: run at the product partition rule prod_parts(w) = ceil(w / ceil(w/24))
# capped at 24, with w the body's work-item count (N/512 for bias, N/256 for
# bias256c0x2); GAUDI_STAGE_ITEMS stays the 512-row group count N/512 for both
# (stage_probe doubles it for the 256-row body). 30 timed launches after 10
# warm-up launches per cell. Output dumped per cell; the two bodies' outputs
# must be byte-identical at every point.
#
# Note: the new 512-row c0x2 candidate (gemv_q4_0_blk128bias_xr_r512_c0x2)
# spilled VLM 15616 B / 41 VRF in the card-free build and is not registered;
# this driver therefore sweeps the two shipped fused bodies. If a non-spilling
# 512-row candidate is added later, add it as a third body here (and its
# GAUDI_STAGE_BODY selector in gaudi-bringup.cpp).
set -u

TREE="${H1460_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1460: build tree missing ($TREE; in the device container it is /mnt/build_gaudi)" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(cat build_rev.txt 2>/dev/null || cat h1460_rev.txt 2>/dev/null || echo unknown)"
OUT="${H1460_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1460}"
mkdir -p "$OUT" || exit 1
ARM="${1:-sweep}"

HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|no usable device|device reset|no TPC function LUTs|kernel ELF not found|Segmentation fault|SIGSEGV'

say() { echo "$@"; }

attest() {
    local log="$OUT/h1460_${ARM}_smoke.$REV.log"
    ./gaudi-bringup smoke > "$log" 2>&1 || { say "  !! smoke rc=$? ($log)"; return 1; }
    if ! grep -aqE 'card: HL2|hlthunk launcher: card' "$log"; then
        say "  !! smoke: no HL2 card ($log)"; return 1
    fi
    say "  ATTEST $(grep -aoE 'hlthunk launcher: card [^|]*|card: HL[0-9]+ +dram: [0-9]+ MB +tpcs: [0-9]+' "$log" | head -1)"
    return 0
}

lut_gate() {
    if [ ! -f kernels/tpc_func_lut.bin ] || [ ! -f kernels/tpc_func_lut32.bin ]; then
        say "  !! no TPC LUT payload in ./kernels -- refusing to run"; return 1
    fi
    say "  LUT: func $(stat -c %s kernels/tpc_func_lut.bin) B / func32 $(stat -c %s kernels/tpc_func_lut32.bin) B, rev $REV"
    return 0
}

# work-item count for body: bias = N/512, bias256c0x2 = N/256
witems() {
    local n=$1 body=$2
    if [ "$body" = bias256c0x2 ]; then echo $(( (n / 512) * 2 )); else echo $(( n / 512 )); fi
}

prod_parts() {
    local w=$1 q p
    q=$(( (w + 23) / 24 ))
    p=$(( (w + q - 1) / q ))
    [ "$p" -gt 24 ] && p=24
    echo "$p"
}

declare -A MED RC CMPD
K_KS="5120 6144 17408"
N_NS="2048 4096 5120 6144 8192 10240 12288 14336 16384 17408"

run_cell() { # <K> <N> <body>
    local k=$1 n=$2 body=$3
    local items=$(( n / 512 )) w parts tag name log dmp rc med flag
    w=$(witems "$n" "$body")
    parts=$(prod_parts "$w")
    tag="k${k}_n${n}"
    name="${tag}_${body}"
    log="$OUT/h1460_${name}.$REV.log"
    dmp="$OUT/h1460_${name}_out.bin"
    rm -f "$dmp"
    env -u GAUDI_STAGE_XD_PATTERN -u GAUDI_STAGE_XD_IN_PLANE -u GAUDI_STAGE_DUMPFILE -u GAUDI_STAGE_W_TILE_TAG \
        GGML_GAUDI_MIN_ITEMS_PER_PART=1 GAUDI_STAGE=4 GAUDI_STAGE_BODY="$body" \
        GAUDI_STAGE_K="$k" GAUDI_STAGE_ITEMS="$items" GAUDI_STAGE_PARTS="$parts" \
        GAUDI_STAGE_DCORE_MASK=0xF GAUDI_STAGE_RUNS=30 GAUDI_STAGE_WARMUP=10 \
        GAUDI_STAGE_XD_IN_PLANE=1 GAUDI_STAGE_XD_PATTERN=1 GAUDI_STAGE_W_TILE_TAG=1 \
        GAUDI_STAGE_DUMPFILE="$dmp" \
        ./gaudi-bringup stage_probe > "$log" 2>&1
    rc=$?
    med=$(sed -n 's/^\[STAGE\] median \([0-9.]*\) us\/run.*/\1/p' "$log" | head -1)
    flag=""
    grep -Eq "$HARD_RE" "$log" && flag="HARD-FAULT"
    [ "$rc" -ne 0 ] && flag="$flag RC=$rc"
    grep -aq '\[STAGE PASS\]' "$log" || flag="$flag NO-PASS"
    [ -z "$med" ] && flag="$flag NO-MEDIAN"
    local ipt rows
    ipt=$(( (w + parts - 1) / parts ))
    if [ "$body" = bias256c0x2 ]; then rows=$(( ipt * 256 )); else rows=$(( ipt * 512 )); fi
    say "== k=$k n=$n body=$body items=$items witems=$w parts=$parts ipt=$ipt rows=$rows rc=$rc med=${med:-NOVAL} dump=$(stat -c %s "$dmp" 2>/dev/null || echo 0) $flag"
    grep -aE '^\[STAGE\] (median|dumped|body=)|^\[STAGE (PASS|FAIL)\]' "$log" | sed 's/^/   /' | cut -c1-170
    MED["$tag.$body"]="${med:-NOVAL}"
    RC["$tag.$body"]="$rc"
    [ -z "$flag" ] || { say "  !! cell flagged: $flag"; return 3; }
    return 0
}

cmp_cell() { # <K> <N>
    local k=$1 n=$2 tag="k${k}_n${n}"
    local a="$OUT/h1460_${tag}_bias_out.bin" b="$OUT/h1460_${tag}_bias256c0x2_out.bin"
    local sa sb
    sa=$(stat -c %s "$a" 2>/dev/null || echo 0)
    sb=$(stat -c %s "$b" 2>/dev/null || echo 0)
    if [ "$sa" -eq 0 ] || [ "$sb" -eq 0 ]; then
        say "CMP $tag MISSING dump ($sa / $sb B)"; CMPD["$tag"]=MISSING; return 1
    fi
    if [ "$sa" -ne "$sb" ]; then
        say "CMP $tag SIZE DIFFER ($sa / $sb B)"; CMPD["$tag"]=SIZE; return 1
    fi
    if cmp -s "$a" "$b"; then
        say "CMP $tag SAME ($sa B)"; CMPD["$tag"]=SAME; return 0
    fi
    say "CMP $tag DIFFER ($(cmp -l "$a" "$b" | wc -l) of $sa B)"; CMPD["$tag"]=DIFFER; return 1
}

summary() {
    say "---- h1460 sweep summary (wall us/launch, median of 30 after 10 warm-ups; product partition rule) ----"
    say "ROW k     n      body         items witems parts ipt rows/TPC med_us winner"
    local k n tag m5 m2 win body w p ipt rows med
    for k in $K_KS; do
        for n in $N_NS; do
            tag="k${k}_n${n}"
            m5="${MED[$tag.bias]:-NOVAL}"
            m2="${MED[$tag.bias256c0x2]:-NOVAL}"
            win="-"
            if [ "$m5" != NOVAL ] && [ "$m2" != NOVAL ]; then
                if awk -v a="$m5" -v b="$m2" 'BEGIN{exit !(a<b)}'; then win="512"; else win="256"; fi
            fi
            for body in bias bias256c0x2; do
                w=$(witems "$n" "$body")
                p=$(prod_parts "$w")
                ipt=$(( (w + p - 1) / p ))
                if [ "$body" = bias256c0x2 ]; then rows=$(( ipt * 256 )); med="$m2"; else rows=$(( ipt * 512 )); med="$m5"; fi
                say "ROW $k $n $body $(( n / 512 )) $w $p $ipt $rows $med $win"
            done
        done
    done
}

case "$ARM" in
sweep)
    attest || exit 2
    lut_gate || exit 2
    ok=1
    for k in $K_KS; do
        for n in $N_NS; do
            for body in bias bias256c0x2; do
                run_cell "$k" "$n" "$body" || ok=0
            done
            cmp_cell "$k" "$n" || ok=0
        done
    done
    summary
    if [ "$ok" = 1 ]; then say "  gate: PASS"; exit 0; else say "  gate: FAIL"; exit 1; fi
    ;;
list)
    # card-free dry listing: the cells and the exact env each one will set.
    echo "CELL k n body items witems parts ipt rows/tpc dump"
    for k in $K_KS; do
        for n in $N_NS; do
            for body in bias bias256c0x2; do
                w=$(witems "$n" "$body")
                p=$(prod_parts "$w")
                ipt=$(( (w + p - 1) / p ))
                if [ "$body" = bias256c0x2 ]; then rows=$(( ipt * 256 )); else rows=$(( ipt * 512 )); fi
                echo "CELL $k $n $body $(( n / 512 )) $w $p $ipt $rows $OUT/h1460_k${k}_n${n}_${body}_out.bin"
            done
        done
    done
    echo "ENV_TEMPLATE -u GAUDI_STAGE_XD_PATTERN -u GAUDI_STAGE_XD_IN_PLANE -u GAUDI_STAGE_DUMPFILE -u GAUDI_STAGE_W_TILE_TAG GGML_GAUDI_MIN_ITEMS_PER_PART=1 GAUDI_STAGE=4 GAUDI_STAGE_BODY=<body> GAUDI_STAGE_K=<k> GAUDI_STAGE_ITEMS=<N/512> GAUDI_STAGE_PARTS=<parts> GAUDI_STAGE_DCORE_MASK=0xF GAUDI_STAGE_RUNS=30 GAUDI_STAGE_WARMUP=10 GAUDI_STAGE_XD_IN_PLANE=1 GAUDI_STAGE_XD_PATTERN=1 GAUDI_STAGE_W_TILE_TAG=1 GAUDI_STAGE_DUMPFILE=<dump> ./gaudi-bringup stage_probe"
    exit 0
    ;;
*)
    echo "usage: $0 sweep|list" >&2; exit 1 ;;
esac
