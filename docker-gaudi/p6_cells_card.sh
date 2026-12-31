#!/bin/bash
# Phase 6 model-free Tier-1 cells (container side). Runs inside ONE device container.
# Compares candidate (NEW, real kernel name) vs clean baseline (OLD, staged alias kernel name)
# in each cell process via interleaved AB/BA launch+synchronize. 3 rounds x 3 cells.
set -u
TAG="${1:-p6cells}"
TREE=/mnt/build_gaudi
cd "$TREE" || exit 2
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/${TAG}"
ASSET=/mnt/run_logs/_p6_assets
mkdir -p "$OUT" || exit 2
SUM="$OUT/summary.txt"
: > "$SUM"
echo "rev=$REV start=$(date -u +%FT%TZ)" >> "$SUM"

UNSET_ARGS=(-u GGML_SCHED_DEBUG)
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\|GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    UNSET_ARGS+=(-u "$_k"); unset "$_k"
done
BASE_ENV=(
    "LD_LIBRARY_PATH=${TREE}"
    "GGML_GAUDI_LAUNCH=hlthunk"
    "GGML_GAUDI_REQUIRE_DEVICE=1"
    "GGML_GAUDI_REQUIRE_LUTS=1"
    "GGML_GAUDI_PASS_CACHE=1"
    "GGML_GAUDI_BATCH=1"
)

# Provenance pins: candidate CMake .o md5s and clean baseline .o md5s (verified by orchestrator).
GDN_CAND_MD5=b00312ca2b07b478113912be1cae6027
L4_CAND_MD5=999d73ebf9a4d93568dc4fbfd99199ef
L5_CAND_MD5=e5c371b46834940afefee8d5d7a42b0f
GDN_BASE_MD5=43c8426f6f85bf3831ae71000b7b6e35
L4_BASE_MD5=bddf4941a3e54121e3797effc84690b4
L5_BASE_MD5=93c2f2344374cbf599a56fe34d7743eb

md5of() { md5sum "$1" 2>/dev/null | awk '{print $1}'; }
setup_ok=1
[ "$(md5of $ASSET/cand/gated_delta_net_f32_gaudi2.o)" = "$GDN_CAND_MD5" ] || { echo "FAIL cand gdn md5" >> "$SUM"; setup_ok=0; }
[ "$(md5of $ASSET/cand/quantize_q8_1_pack_xp_gaudi2.o)" = "$L4_CAND_MD5" ] || { echo "FAIL cand l4 md5" >> "$SUM"; setup_ok=0; }
[ "$(md5of $ASSET/cand/copy_packed_f32_sqz0probe_gaudi2.o)" = "$L5_CAND_MD5" ] || { echo "FAIL cand l5 md5" >> "$SUM"; setup_ok=0; }
[ "$(md5of $TREE/kernels/gated_delta_net_f32_gaudi2.o)" = "$GDN_BASE_MD5" ] || { echo "FAIL base gdn md5" >> "$SUM"; setup_ok=0; }
[ "$(md5of $TREE/kernels/quantize_q8_1_pack_xp_gaudi2.o)" = "$L4_BASE_MD5" ] || { echo "FAIL base l4 md5" >> "$SUM"; setup_ok=0; }
[ "$(md5of $TREE/kernels/copy_packed_f32_sqz0probe_gaudi2.o)" = "$L5_BASE_MD5" ] || { echo "FAIL base l5 md5" >> "$SUM"; setup_ok=0; }
if [ "$setup_ok" != 1 ]; then echo "  gate: SETUP_FAIL" >> "$SUM"; cat "$SUM"; exit 3; fi

for kv in l2 l4 l5; do
    d="$ASSET/kdir_$kv"
    rm -rf "$d"
    mkdir -p "$d"
    cp -a "$TREE/kernels/." "$d/"
done
cp "$ASSET/cand/gated_delta_net_f32_gaudi2.o"      "$ASSET/kdir_l2/gated_delta_net_f32_gaudi2.o"
cp "$TREE/kernels/gated_delta_net_f32_gaudi2.o"    "$ASSET/kdir_l2/gdn_oldbody_gaudi2.o"
cp "$ASSET/cand/quantize_q8_1_pack_xp_gaudi2.o"    "$ASSET/kdir_l4/quantize_q8_1_pack_xp_gaudi2.o"
cp "$TREE/kernels/quantize_q8_1_pack_xp_gaudi2.o"  "$ASSET/kdir_l4/pack_xp_base_gaudi2.o"
cp "$ASSET/cand/copy_packed_f32_sqz0probe_gaudi2.o" "$ASSET/kdir_l5/copy_packed_f32_sqz0probe_gaudi2.o"
cp "$TREE/kernels/copy_packed_f32_sqz0probe_gaudi2.o" "$ASSET/kdir_l5/sqz0_base_gaudi2.o"
echo "staged kdirs ok" >> "$SUM"

FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|exceeds SRAM'
ERR_RE='GGML_ASSERT|Segmentation fault|prepared pass submission failed'
overall_fail=0

for r in 1 2 3; do
    for cell in l2 l4 l5; do
        case "$cell" in
            l2) bin=./test-gaudi-gdn-vplane-card; kdir="$ASSET/kdir_l2" ;;
            l4) bin=./test-gaudi-q8-pack-xp-card; kdir="$ASSET/kdir_l4" ;;
            l5) bin=./test-gaudi-copy-packed-card; kdir="$ASSET/kdir_l5" ;;
        esac
        lg="$OUT/${cell}_r${r}.log"
        env "${UNSET_ARGS[@]}" "${BASE_ENV[@]}" "GGML_GAUDI_KERNEL_PATH=$kdir" \
            timeout 900 "$bin" > "$lg" 2>&1
        prc=$?
        fault=$(grep -acE "$FAULT_RE" "$lg" || true)
        errs=$(grep -acE "$ERR_RE" "$lg" || true)
        skips=$(grep -ac 'SKIP' "$lg" || true)
        mock=$(grep -ac 'MOCK launcher' "$lg" || true)
        ok=1
        [ "$fault" = 0 ] || ok=0
        [ "$errs" = 0 ] || ok=0
        [ "$skips" = 0 ] || ok=0
        [ "$mock" = 0 ] || ok=0
        if [ "$cell" = l2 ]; then
            bad=$(grep -a 'shape=' "$lg" | grep -avE 'attn_mismatches=0 state_mismatches=0 unwritten=0' | wc -l)
            nline=$(grep -ac 'shape=.*new_med_us=' "$lg" || true)
            ldpass=$(grep -a 'kernels new=' "$lg" | grep -ac 'loaded=1 size=[1-9][0-9]* pool=.*old=.*loaded=1 size=[1-9][0-9]*' || true)
            [ "$bad" = 0 ] && [ "$nline" -ge 1 ] && [ "$ldpass" -ge 1 ] || ok=0
        elif [ "$cell" = l4 ]; then
            [ "$(grep -a 'CELL_RESULT' "$lg" | grep -c 'exact_finite=1' || true)" -ge 1 ] || ok=0
            [ "$(grep -a 'CELL_RESULT' "$lg" | grep -c 'new_loaded=1 old_loaded=1' || true)" -ge 1 ] || ok=0
            [ "$(grep -a '\[P6 PACKXP CELL\] timed ' "$lg" | wc -l)" -ge 2 ] || ok=0
        else
            [ "$(grep -a 'CELL_RESULT' "$lg" | grep -c 'exact_all=1' || true)" -ge 1 ] || ok=0
            [ "$(grep -a 'CELL_RESULT' "$lg" | grep -c 'new_loaded=1 old_loaded=1' || true)" -ge 1 ] || ok=0
            [ "$(grep -a '\[P6 SQZ CELL\]' "$lg" | grep -c 'new_med_us=' || true)" -ge 1 ] || ok=0
        fi
        [ "$ok" = 1 ] || overall_fail=1
        echo "RUN cell=$cell r=$r proc_rc=$prc harness_ok=$ok fault=$fault errs=$errs mock=$mock kdir=$kdir" >> "$SUM"
        grep -aE 'new_med_us=|CELL_RESULT' "$lg" >> "$SUM" || true
    done
done

echo "gate: $([ "$overall_fail" = 0 ] && echo PASS || echo FAIL)" >> "$SUM"
echo "end=$(date -u +%FT%TZ)" >> "$SUM"
cat "$SUM"
[ "$overall_fail" = 0 ]
