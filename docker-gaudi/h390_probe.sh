#!/bin/bash
# h390 -- the VLM correctness gate: per-row verdicts at the production shape.
#
#   probe  the known-bad control: h385's blk128 probe (1024 B spilled VLM,
#          41 VRF) through the h328 per-row rung. MUST reproduce h385's table
#          (m=512 block 1 bad, blocks 0/2/3 exact; m=1024 blocks 1 and 5 bad,
#          block 4 exact). If it does not, the rung is wrong -- no sweep.
#   r2/r4  allowance-0 controls (the rung must be exact)
#   r8/r16 the two bodies with a non-zero allowance (25 / 4)
#   all    dry self-check -> probe -> control gate -> r2 -> r4 -> r8 -> r16
#
# The f32 arms stage the PRODUCTION descriptor of the block GEMV
# (gaudi-ops.cpp:3889-3902): x {K,1} | w {K,N} | out {N,1} f32, one work item
# per R output rows, n_tok = 1, grid ceil(N/R) x 1. The shape is the 27B's
# decode ffn gate/up geometry (embd 5120, ffn 17408) -- a real model cell, not
# a synthetic one. One TPC part so the per-row values are order-free.
#
# Exit codes from gaudi-bringup gemv_perrow: 0 exact, 2 bad rows (a verdict,
# not an infra failure -- the sweep continues), anything else = stop.
#
# Transport: run_device.sh does NOT ship docker-gaudi/ scripts -- stage a copy:
#   cp docker-gaudi/h390_probe.sh build_gaudi/
#   ./docker-gaudi/run_device.sh --host chraac@192.168.1.115 -- ./h390_probe.sh all
set -u
cd /mnt/build_gaudi || exit 1

ARM=${1:-all}
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
LOG=/mnt/run_logs/gaudi/h390_${ARM}.$REV.log
mkdir -p /mnt/run_logs/gaudi
exec > >(tee "$LOG") 2>&1

export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GGML_GAUDI_Q8_TRACE=1

echo "[h390] rev=$REV arm=$ARM host=$(hostname)"

allow_rows() {
    # The allowance is re-checked from the BUILT artifact at this rev, not from
    # the source list: st_l_v + ld_l_v counted in the .tpcasm the loader ships.
    # Source allowances: r2 = 0, r4 = 0, r8 = 25, r16 = 4.
    for k in gemv_f32_r2 gemv_f32_r4 gemv_f32_r8 gemv_f32_r16; do
        local f="kernels/${k}_gaudi2.tpcasm"
        [[ -f $f ]] || { echo "[h390 allow] $k: no .tpcasm"; continue; }
        local st ld
        st=$(grep -c "st_l_v" "$f")
        ld=$(grep -c "ld_l_v" "$f")
        echo "[h390 allow] $k: st_l_v=$st ld_l_v=$ld total=$((st + ld)) md5=$(md5sum "kernels/${k}_gaudi2.o" | cut -d' ' -f1)"
    done
}

probe_arm() {
    echo "=== h390 probe: h385's blk128 control (1024 B spilled VLM) ==="
    GAUDI_PERROW_KERNEL=gemv_q4_0_lanes_tok_blk128probe \
    GAUDI_PERROW_ROWS=512,1024 \
    GAUDI_PERROW_NTOK=4 \
        ./gaudi-bringup q4t_perrow
    local rc=$?
    echo "[h390] probe rc=$rc"
    return $rc
}

# The control gate: the probe must reproduce h385's per-block table before any
# sweep is spent. Parses the [H328 blocks] lines this run just printed (the
# log, not the console).
probe_gate() {
    local f=$LOG
    local m512 m1024
    m512=$(grep '^\[H328 blocks\] m=512 ' "$f" | tail -1)
    m1024=$(grep '^\[H328 blocks\] m=1024 ' "$f" | tail -1)
    echo "[h390 gate] m=512  -> $m512"
    echo "[h390 gate] m=1024 -> $m1024"
    if [[ -z $m512 || -z $m1024 ]]; then
        echo "[h390 gate] FAIL: no block table (the control did not measure)"
        return 1
    fi
    local ok
    ok=$(awk '
        function blk(s, i,   a, v, want) {
            # s is the block list "0:n 1:n ..."; return block i count or -1
            n = split(s, a, " ")
            for (j = 1; j <= n; j++) {
                split(a[j], kv, ":")
                if (kv[1] + 0 == i) return kv[2] + 0
            }
            return -1
        }
        BEGIN { bad = 0 }
        {
            line = $0
            sub(/^\[H328 blocks\] /, "", line)
            split(line, p, " bad per 128-row block:")
            tag = p[1]; list = p[2]
            if (tag == "m=512") {
                if (blk(list, 1) < 100) bad++
                if (blk(list, 0) != 0 || blk(list, 2) != 0 || blk(list, 3) != 0) bad++
            } else if (tag == "m=1024") {
                if (blk(list, 1) < 100 || blk(list, 5) < 100) bad++
                if (blk(list, 0) != 0 || blk(list, 2) != 0 || blk(list, 3) != 0 ||
                    blk(list, 4) != 0 || blk(list, 6) != 0 || blk(list, 7) != 0) bad++
            }
        }
        END { print bad }
    ' <<< "$m512
$m1024")
    if [[ $ok != 0 ]]; then
        echo "[h390 gate] FAIL: the rung does not reproduce h385 (violations=$ok) -- no sweep"
        return 1
    fi
    echo "[h390 gate] PASS: h385 reproduced (block 1 bad; 0/2/3 exact; m=1024 1 and 5 bad, 4 exact)"
    return 0
}

f32_arm() {
    local k=$1
    echo "=== h390 f32 arm: $k (production descriptor, 27B ffn gate/up) ==="
    GAUDI_PERROW_KERNEL=$k ./gaudi-bringup gemv_perrow
    local rc=$?
    echo "[h390] $k rc=$rc"
    case $rc in
        0) echo "[h390 verdict] $k EXACT at the production shape" ;;
        2) echo "[h390 verdict] $k BAD ROWS at the production shape (row map above)" ;;
        *) echo "[h390] $k infra failure rc=$rc -- stopping"; return $rc ;;
    esac
    return 0
}

case "$ARM" in
    probe)
        probe_arm || exit $?
        ;;
    r2|r4|r8|r16)
        allow_rows
        f32_arm "gemv_f32_$ARM" || exit $?
        ;;
    all)
        echo "=== h390 pre-card: comparator self-check (CPU only) ==="
        GAUDI_PERROW_KERNEL=gemv_f32_r8 GAUDI_PERROW_DRY=1 ./gaudi-bringup gemv_perrow
        rc=$?
        echo "[h390] dry rc=$rc"
        [[ $rc -eq 0 ]] || { echo "[h390] comparator self-check failed -- stopping"; exit 1; }

        allow_rows

        probe_arm || { echo "[h390] control arm failed -- no sweep"; exit 1; }
        probe_gate || exit 1

        for k in r2 r4 r8 r16; do
            f32_arm "gemv_f32_$k" || exit $?
        done
        echo "[h390] sweep complete"
        ;;
    *)
        echo "usage: $0 probe|r2|r4|r8|r16|all"
        exit 2
        ;;
esac
