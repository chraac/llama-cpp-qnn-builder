#!/bin/bash
# h1457 Phase A -- Q4_0 MoE-slice proxy cell (runs INSIDE the device container,
# invoked by run_device.sh -- bash ./h1457_q4_slice_cell_card.sh; cwd is
# /mnt/build_gaudi).
#
# Compares the shipped blk128-plane decode body against the natural-plane
# ggml_gemv_q4_0_zp body on one 2-D Q4_0 MUL_MAT at the Qwen4 expert slice
# shapes (K=2048,N=512 gate/up proxy; K=512,N=2048 down proxy), n_tok = 1:
#   arm blk128 : GGML_GAUDI_Q4_KERNEL unset -> blk128 plane + ggml_gemv_q4_0_blk128shuf_xp
#   arm zp     : GGML_GAUDI_Q4_KERNEL=ggml_gemv_q4_0_zp -> natural plane + ggml_gemv_q4_0_zp
# One arm is one process (the knob predicates are process-lifetime). Each arm
# runs a short TRACE process (Q8_TRACE + BATCH_TRACE: body line, kernel-load
# proof, per-launch parts) and two TIME processes (all traces unset, 10
# warmup + 30 timed graph_compute+synchronize launches, D6 off so every
# repetition runs quantize + GEMV like one expert chunk minus gather/scatter).
#
# Order (one process at a time): blk128 trace, zp trace, blk128 time r1,
# zp time r1, zp time r2, blk128 time r2.
#
# Outputs under ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1457/:
#   h1457_cell_<arm>_<mode>[_rN].<rev>.log
# Prints [H1457 Q4 ROW] lines (one per arm x shape) and a final gate line.
set -u

TREE="${H1457_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1457"
mkdir -p "$OUT" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="$(head -n 1 h1457_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="h1457_unknown"

for f in test-gaudi-q4-slice-cell test-backend-ops libggml-gaudi.so libscal.so libhl_logger.so build_rev.txt \
         kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin \
         kernels/gemv_q4_0_zp_gaudi2.o kernels/gemv_q4_0_blk128shuf_xp_gaudi2.o \
         kernels/quantize_q8_1_gaudi2.o kernels/quantize_q8_1_pack_xp_gaudi2.o; do
    if [ ! -f "$f" ]; then
        echo "h1457: missing $f in $TREE -- refusing to run" >&2
        exit 1
    fi
done
if [ ! -x ./test-gaudi-q4-slice-cell ]; then
    echo "h1457: ./test-gaudi-q4-slice-cell is not executable" >&2
    exit 1
fi

ATTR_RE='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort'

# Start from a clean GGML_GAUDI_* / GAUDI_* environment: compose forwards the
# host values, and the cell sets exactly what each arm needs.
UNSET_ARGS=()
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\|GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    UNSET_ARGS+=(-u "$_k")
done

BASE_ENV=(
    "LD_LIBRARY_PATH=${TREE}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "GGML_GAUDI_LAUNCH=hlthunk"
    "GGML_GAUDI_KERNEL_PATH=${TREE}/kernels"
    "GGML_GAUDI_REQUIRE_DEVICE=1"
    "GGML_GAUDI_REQUIRE_LUTS=1"
    "GGML_GAUDI_PASS_CACHE=1"
    "GGML_GAUDI_SET_ROWS_STRIDED=1"
    "GGML_GAUDI_WEIGHT_ON_DEVICE=1"
    "GGML_GAUDI_D6=0"
)

OVERALL_OK=1
FAILED=0
declare -A RC ATTR FAULT TRACE_BODY TRACE_PARTS TRACE_QPARTS TRACE_ITEMS TRACE_GATE
declare -A TIME_MED TIME_MIN TIME_MAX TIME_FNV TIME_GATE TIME_MISM TIME_NMSE TIME_REL TIME_SRC

header() { # <log> <label> <cmdstr>
    local log=$1 label=$2 cmdstr=$3
    {
        echo "=== h1457 Q4 SLICE CELL $label @ rev=$REV $(date -u +%FT%TZ) tree=$TREE ==="
        echo "binary_md5: $(md5sum ./test-gaudi-q4-slice-cell ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
        echo "kernels_md5: $(md5sum kernels/gemv_q4_0_zp_gaudi2.o kernels/gemv_q4_0_blk128shuf_xp_gaudi2.o kernels/quantize_q8_1_gaudi2.o kernels/quantize_q8_1_pack_xp_gaudi2.o 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
        echo "luts_md5: $(md5sum kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
        echo "cmd: $cmdstr"
        echo "--- BEGIN $label ---"
    } >"$log" 2>&1
}

run_one() { # <log-tag> <arm: blk128|zp> <mode: trace|time> <runs> <warmup> <log>
    local tag=$1 arm=$2 mode=$3 runs=$4 warm=$5 log=$6
    local label="arm=${arm} mode=${mode}"
    local -a extra_envs=()
    if [ "$arm" = "zp" ]; then
        extra_envs+=("GGML_GAUDI_Q4_KERNEL=ggml_gemv_q4_0_zp")
    fi
    if [ "$mode" = "trace" ]; then
        extra_envs+=("GGML_GAUDI_Q8_TRACE=1" "GGML_GAUDI_BATCH_TRACE=1")
    fi
    local cmd="env [clean GGML_GAUDI_*/GAUDI_*] LD_LIBRARY_PATH=\$TREE GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_KERNEL_PATH=\$TREE/kernels GGML_GAUDI_REQUIRE_DEVICE=1 GGML_GAUDI_REQUIRE_LUTS=1 GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_SET_ROWS_STRIDED=1 GGML_GAUDI_WEIGHT_ON_DEVICE=1 GGML_GAUDI_D6=0 ${extra_envs[*]} Q4SLICE_ARM=${arm} Q4SLICE_MODE=${mode} Q4SLICE_RUNS=${runs} Q4SLICE_WARMUP=${warm} ./test-gaudi-q4-slice-cell"
    header "$log" "$label" "$cmd"
    local rc=0
    # shellcheck disable=SC2086
    timeout 180 env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${BASE_ENV[@]}" ${extra_envs[@]+"${extra_envs[@]}"} \
        Q4SLICE_ARM="$arm" Q4SLICE_MODE="$mode" Q4SLICE_RUNS="$runs" Q4SLICE_WARMUP="$warm" \
        ./test-gaudi-q4-slice-cell >>"$log" 2>&1
    rc=$?
    local att fault
    att=$(grep -ac "$ATTR_RE" "$log" 2>/dev/null || true); att=${att:-0}
    fault=$(grep -acE "$FAULT_RE" "$log" 2>/dev/null || true); fault=${fault:-0}
    RC[$tag]=$rc; ATTR[$tag]=$att; FAULT[$tag]=$fault
    {
        echo "--- END $label rc=$rc ---"
        echo "  attest: count=$att"
        echo "  faults: count=$fault"
    } >>"$log"
    echo "[h1457] $tag rc=$rc attest=$att faults=$fault"
    if [ "$rc" != 0 ] || [ "$att" -le 0 ] || [ "$fault" -ne 0 ]; then
        FAILED=1
    fi
}

T_START=$(date +%s)
run_one blk128_trace     blk128 trace 2  3  "$OUT/h1457_cell_blk128_trace.$REV.log"
run_one zp_trace         zp     trace 2  3  "$OUT/h1457_cell_zp_trace.$REV.log"
run_one blk128_time_r1   blk128 time  30 10 "$OUT/h1457_cell_blk128_time_r1.$REV.log"
run_one zp_time_r1       zp     time  30 10 "$OUT/h1457_cell_zp_time_r1.$REV.log"
run_one zp_time_r2       zp     time  30 10 "$OUT/h1457_cell_zp_time_r2.$REV.log"
run_one blk128_time_r2   blk128 time  30 10 "$OUT/h1457_cell_blk128_time_r2.$REV.log"
T_END=$(date +%s)

field() { # <row> <key>
    printf '%s\n' "$1" | grep -oE "(^| )$2=[^ ]*" | head -1 | cut -d= -f2
}

# Extract trace facts (shape K2048xN512 / K512xN2048).
trace_get() { # <log> <shape> <field-name>
    local row
    row=$(grep -aE "^\[H1457 Q4 CELL\].*shape=$2( |$)" "$1" 2>/dev/null | head -1)
    field "$row" "$3"
}
time_rows() { # <log> <shape>
    grep -aE "^\[H1457 Q4 CELL\].*shape=$2( |$)" "$1" 2>/dev/null | head -1
}

for arm in blk128 zp; do
    for shape in K2048xN512 K512xN2048; do
        body=$(trace_get "$OUT/h1457_cell_${arm}_trace.$REV.log" "$shape" body)
        items=$(trace_get "$OUT/h1457_cell_${arm}_trace.$REV.log" "$shape" items)
        parts=$(trace_get "$OUT/h1457_cell_${arm}_trace.$REV.log" "$shape" parts)
        qparts=$(trace_get "$OUT/h1457_cell_${arm}_trace.$REV.log" "$shape" quant_parts)
        tgate=$(trace_get "$OUT/h1457_cell_${arm}_trace.$REV.log" "$shape" gate)
        if [ "$arm" = "blk128" ]; then
            l1="$OUT/h1457_cell_blk128_time_r1.$REV.log"; l2="$OUT/h1457_cell_blk128_time_r2.$REV.log"
        else
            l1="$OUT/h1457_cell_zp_time_r1.$REV.log"; l2="$OUT/h1457_cell_zp_time_r2.$REV.log"
        fi
        r1=$(time_rows "$l1" "$shape"); r2=$(time_rows "$l2" "$shape")
        m1=$(field "$r1" median_us); m2=$(field "$r2" median_us)
        min1=$(field "$r1" min_us); max1=$(field "$r1" max_us)
        min2=$(field "$r2" min_us); max2=$(field "$r2" max_us)
        g1=$(field "$r1" gate); g2=$(field "$r2" gate)
        mism=$(field "$r1" mismatches)
        nmse=$(field "$r1" nmse); mrel=$(field "$r1" max_rel)
        fnv1=$(field "$r1" out_fnv); fnv2=$(field "$r2" out_fnv)
        echo "[H1457 Q4 ROW] arm=$arm shape=$shape body=${body:-MISSING} items=${items:-?} parts=${parts:-?} quant_parts=${qparts:-?} trace_gate=${tgate:-?} median_r1_us=${m1:-?} median_r2_us=${m2:-?} min_r1_us=${min1:-?} max_r1_us=${max1:-?} min_r2_us=${min2:-?} max_r2_us=${max2:-?} mismatches=${mism:-?} nmse=${nmse:-?} max_rel=${mrel:-?} out_fnv_r1=${fnv1:-?} out_fnv_r2=${fnv2:-?} gate=$([ "${g1:-FAIL}" = PASS ] && [ "${g2:-FAIL}" = PASS ] && [ "${tgate:-FAIL}" = PASS ] && echo PASS || echo FAIL)"
        if [ "${g1:-FAIL}" != PASS ] || [ "${g2:-FAIL}" != PASS ] || [ "${tgate:-FAIL}" != PASS ]; then
            FAILED=1
        fi
    done
done

# Gate summary + speed ratios (mean of the two round medians).
ratio() { # <num> <den>
    awk -v a="$1" -v b="$2" 'BEGIN { if (a > 0 && b > 0) printf "%.3f", b / a; else printf "nan" }'
}
for shape in K2048xN512 K512xN2048; do
    r_b1=$(time_rows "$OUT/h1457_cell_blk128_time_r1.$REV.log" "$shape")
    r_b2=$(time_rows "$OUT/h1457_cell_blk128_time_r2.$REV.log" "$shape")
    r_z1=$(time_rows "$OUT/h1457_cell_zp_time_r1.$REV.log" "$shape")
    r_z2=$(time_rows "$OUT/h1457_cell_zp_time_r2.$REV.log" "$shape")
    mb=$(awk -v a="$(field "$r_b1" median_us)" -v b="$(field "$r_b2" median_us)" 'BEGIN { printf "%.2f", (a + b) / 2 }')
    mz=$(awk -v a="$(field "$r_z1" median_us)" -v b="$(field "$r_z2" median_us)" 'BEGIN { printf "%.2f", (a + b) / 2 }')
    echo "[H1457 Q4 CMP] shape=$shape blk128_mean_us=$mb zp_mean_us=$mz zp_over_blk128=$(ratio "$mb" "$mz") blk128_over_zp=$(ratio "$mz" "$mb")"
done

for t in blk128_trace zp_trace blk128_time_r1 zp_time_r1 zp_time_r2 blk128_time_r2; do
    echo "  cell $t: rc=${RC[$t]:-?} attest=${ATTR[$t]:-?} faults=${FAULT[$t]:-?}"
done
echo "  elapsed_s=$((T_END - T_START))"
if [ "$FAILED" = 0 ]; then
    echo "  gate: PASS"
    exit 0
fi
echo "  gate: FAIL"
exit 1
