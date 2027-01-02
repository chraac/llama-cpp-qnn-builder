#!/bin/bash
# Phase 7 Q4 xp GEMV comment-out ablation ladder (container side).
# Runs the direct-launcher cell 3 fresh processes on pre-staged kernels/q4xp_ab_*_gaudi2.o.
set -u
TAG="${1:-p7q4abl}"
# variant list arrives as argv[2]: run_device.sh forwards into the container only
# the variables listed in docker-compose-run.yml, so an ad-hoc env name is dropped
VARIANTS="${2:-${P7_VARIANTS:-full,nocvt,noshuf,nomac,nowld,noact,noepi,floor}}"
IFS=',' read -r -a VARLIST <<< "$VARIANTS"
NV=${#VARLIST[@]}
# timed shape list travels as argv[3] for the same reason
SHAPES="${3:-gate_up_5120x17408,in_proj_5120x10240,qcur_5120x6144,down_17408x5120}"
IFS=',' read -r -a SHLIST <<< "$SHAPES"
NS=${#SHLIST[@]}
PAIR="${4:-0}"
STREAMS="${5:-0}"
TREE=/mnt/build_gaudi
cd "$TREE" || exit 2
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"; [ -n "$REV" ] || REV=unknown
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/${TAG}"
mkdir -p "$OUT" || exit 2
SUM="$OUT/summary.txt"
: > "$SUM"
echo "rev=$REV start=$(date -u +%FT%TZ)" >> "$SUM"
echo "variants=${VARIANTS}" >> "$SUM"
echo "shapes=${SHAPES}" >> "$SUM"
echo "pair=${PAIR}" >> "$SUM"
echo "streams=${STREAMS}" >> "$SUM"

UNSET_ARGS=(-u GGML_SCHED_DEBUG)
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\|GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    UNSET_ARGS+=(-u "$_k"); unset "$_k"
done
BASE_ENV=(
    "LD_LIBRARY_PATH=${TREE}"
    "GGML_GAUDI_LAUNCH=hlthunk"
    "GGML_GAUDI_KERNEL_PATH=${TREE}/kernels"
    "GGML_GAUDI_REQUIRE_DEVICE=1"
    "GGML_GAUDI_REQUIRE_LUTS=1"
    "GGML_GAUDI_PASS_CACHE=1"
    "GGML_GAUDI_SET_ROWS_STRIDED=1"
    "GGML_GAUDI_BATCH=1"
    "Q4ABL_RUNS=100"
    "Q4ABL_WARM=20"
    "Q4ABL_GRAPH_NODES=15"
    "Q4ABL_VARIANTS=${VARIANTS}"
    "Q4ABL_SHAPES=${SHAPES}"
    "Q4ABL_PAIR=${PAIR}"
    "Q4ABL_STREAMS=${STREAMS}"
)

FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|exceeds SRAM'
ERR_RE='GGML_ASSERT|prepared pass submission failed'

for v in "${VARLIST[@]}"; do
    f="$TREE/kernels/q4xp_ab_${v}_gaudi2.o"
    [ -f "$f" ] || { echo "MISSING $f" >> "$SUM"; echo "gate: FAIL" >> "$SUM"; cat "$SUM"; exit 3; }
    echo "variant_obj md5=$(md5sum "$f" | awk '{print $1}') file=q4xp_ab_${v}_gaudi2.o" >> "$SUM"
done

fail=0
for r in 1 2 3; do
    lg="$OUT/run_r${r}.log"
    env "${UNSET_ARGS[@]}" "${BASE_ENV[@]}" timeout 900 ./test-gaudi-q4xp-abl-card > "$lg" 2>&1
    prc=$?
    fault=$(grep -acE "$FAULT_RE" "$lg" || true)
    errs=$(grep -acE "$ERR_RE" "$lg" || true)
    mock=$(grep -ac 'MOCK launcher' "$lg" || true)
    att=$(grep -ac 'hlthunk launcher: card "HL225"' "$lg" || true)
    nres=$(grep -ac '^\[P7 Q4ABL\] res ' "$lg" || true)
    skips=$(grep -ac '\[P7 Q4ABL\] SKIP' "$lg" || true)
    npair=$(grep -ac '^\[P7 Q4ABL\] pair ' "$lg" || true)
    cr=$(grep -a 'CELL_RESULT' "$lg" | tail -1)
    echo "RUN r=$r proc_rc=$prc fault=$fault errs=$errs mock=$mock attest=$att nres=$nres skips=$skips pair_rows=${npair:-0} | $cr" >> "$SUM"
    grep -a '^\[P7 Q4ABL\] res ' "$lg" >> "$SUM" || true
    [ "$prc" = 0 ] || fail=1
    [ "$fault" = 0 ] && [ "$errs" = 0 ] && [ "$mock" = 0 ] || fail=1
    [ "$att" -gt 0 ] || fail=1
    [ "$nres" -ge $((NS * NV)) ] || fail=1
    [ "$skips" = 0 ] || fail=1
    if [ "$PAIR" != 0 ]; then
        [ "$npair" -ge $((NS * NV)) ] || fail=1
        [ "$(grep -ac 'med_us=NA' "$lg" || true)" = 0 ] || fail=1
    fi
    echo "$cr" | grep -aq 'ok=1' || fail=1
done
echo "gate: $([ "$fail" = 0 ] && echo HARNESS_OK || echo HARNESS_FAIL)" >> "$SUM"
echo "end=$(date -u +%FT%TZ)" >> "$SUM"
tail -n 6 "$SUM"
[ "$fail" = 0 ]
