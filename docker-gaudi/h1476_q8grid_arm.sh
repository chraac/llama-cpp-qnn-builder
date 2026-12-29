#!/bin/bash
# h1476 q8grid arm -- one cell of the Q8_0 strip chain / MME f16 / Q4 KxN grid.
# Runs INSIDE the device container from /mnt/build_gaudi (the card host's
# build slot; h1477r2 round: tree build_gaudi_h1477_r2, rev 4fc8a88b67, Q8
# dequant object md5 095440575458ea232ac6e99d281cc49c). ONE invocation = ONE
# test-backend-ops process = ONE cell.
#
# usage: h1476_q8grid_arm.sh <rows> <k> <n> <arm> [tag_prefix]
#   arms:
#     tpc        Q8_0 weight, GGML_GAUDI_Q8_KXN=0           (TPC Q8 GEMM)
#     strip      Q8_0 weight, GGML_GAUDI_Q8_KXN=1           (tree kernels)
#     strip_r4   Q8_0 weight, GGML_GAUDI_Q8_KXN=1           (kernels_r4)
#     mme_f16    f16 weight,  GGML_GAUDI_Q8_KXN=0           (MME f16 claim)
#     q4_tpc     Q4_0 weight, Q4_KXN=0 COPY=0 TPC=1         (Q4 TPC GEMM)
#     q4_strip   Q4_0 weight, Q4_KXN=1 COPY=0 TPC=1         (Q4 KxN strip)
# Every arm: GGML_GAUDI_BATCH=1 and GGML_GAUDI_CLAIM_TRACE=1 explicit; every
# inherited GGML_GAUDI_*/GAUDI_* knob cleared first.
# Canonical raw log: ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1476_q8grid_r2/<tag>.<rev>.log
# Stdout: the GRID_* summary block only (full raw log stays in the canonical file).
set -u
ROWS="${1:?rows}"
K="${2:?k}"
N="${3:?n}"
ARM="${4:?arm}"
PREFIX="${5:-}"

TREE="${H1476_Q8GRID_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
REV="$(head -n 1 h1472b_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="$(head -n 1 h1477r2_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="unknown"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1476_q8grid_r2"
mkdir -p "$OUT" || exit 1
TAG="${PREFIX}${ROWS}x${K}_n${N}_${ARM}"
LOG="$OUT/${TAG}.${REV}.log"

R4_KP="/mnt/run_logs/gaudi/h1476_kxn/kernels_r4"
case "$ARM" in
    tpc)      KP="$TREE/kernels"; EXTRA=("GGML_GAUDI_Q8_KXN=0") ;;
    strip)    KP="$TREE/kernels"; EXTRA=("GGML_GAUDI_Q8_KXN=1") ;;
    strip_r4) KP="$R4_KP";        EXTRA=("GGML_GAUDI_Q8_KXN=1") ;;
    mme_f16)  KP="$TREE/kernels"; EXTRA=("GGML_GAUDI_Q8_KXN=0") ;;
    q4_tpc)   KP="$TREE/kernels"; EXTRA=("GGML_GAUDI_Q4_KXN=0" "GGML_GAUDI_Q4_F16_COPY=0" "GGML_GAUDI_Q4_F16_TPC=1") ;;
    q4_strip) KP="$TREE/kernels"; EXTRA=("GGML_GAUDI_Q4_KXN=1" "GGML_GAUDI_Q4_F16_COPY=0" "GGML_GAUDI_Q4_F16_TPC=1") ;;
    *) echo "h1476_q8grid_arm: unknown arm '$ARM'" >&2; exit 2 ;;
esac

# Case line field order from tests/test-backend-ops.cpp make_test_cases_from_file:
#   op=28(MUL_MAT) out_type=0(f32) out_ne=[rows,n,1,1] n_op_params=16 <16 zeros>
#   num_src=2  src0: type ne=[k,rows,1,1] nb=[b0,b1,b2,b2]  src1: type=0 ne=[k,n,1,1]
#   nb=[4,a1,a2,a2]  name="-".
# Q8_0 (type 8): 34-byte blocks; f16 (type 1): 2-byte elements; Q4_0 (type 2): 18-byte blocks.
case "$ARM" in
    tpc|strip|strip_r4) WT=8;  B0=34; B1=$(( (K / 32) * 34 )) ;;
    mme_f16)            WT=1;  B0=2;  B1=$(( 2 * K )) ;;
    q4_tpc|q4_strip)    WT=2;  B0=18; B1=$(( (K / 32) * 18 )) ;;
esac
B2=$(( ROWS * B1 ))
A1=$(( 4 * K ))
A2=$(( 4 * K * N ))
LINE="28 0 $ROWS $N 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 $WT $K $ROWS 1 1 $B0 $B1 $B2 $B2 0 $K $N 1 1 4 $A1 $A2 $A2 -"

for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\|GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    unset "$_k"
done
unset GGML_SCHED_DEBUG

BASE=(
    "LD_LIBRARY_PATH=$TREE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "GGML_GAUDI_LAUNCH=hlthunk"
    "GGML_GAUDI_KERNEL_PATH=$KP"
    "GGML_GAUDI_REQUIRE_DEVICE=1"
    "GGML_GAUDI_REQUIRE_LUTS=1"
    "GGML_GAUDI_BATCH=1"
    "GGML_GAUDI_CLAIM_TRACE=1"
)
ALLENV=("${BASE[@]}" "${EXTRA[@]}")

CF="$(mktemp "${TMPDIR:-/tmp}/h1476q8g.XXXXXX")" || exit 1
trap 'rm -f "$CF"' EXIT
printf '%s\n' "$LINE" > "$CF"
KOBJ="$KP/dequant_q8_0_f16_gaudi2.o"
obj8="$(md5sum "$KOBJ" 2>/dev/null | awk '{print $1}')"
obj4="$(md5sum "$KP/dequant_q4_0_f16_blk128_gaudi2.o" 2>/dev/null | awk '{print $1}')"

{
    echo "=== h1476 q8grid $TAG @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
    echo "cell: rows=$ROWS k=$K n=$N arm=$ARM kernel_path=$KP"
    echo "kernel_obj_md5_q8: $obj8  $KOBJ"
    echo "kernel_obj_md5_q4: $obj4  $KP/dequant_q4_0_f16_blk128_gaudi2.o"
    echo "binary_md5: $(md5sum ./test-backend-ops ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
    echo "luts_md5: $(md5sum "$KP/tpc_func_lut.bin" "$KP/tpc_func_lut32.bin" 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
    echo "case: $LINE"
    echo "cmd: ./test-backend-ops perf -b GAUDI0 --test-file $CF"
    for _e in "${ALLENV[@]}"; do echo "  env $_e"; done
    echo "--- BEGIN $TAG ---"
} > "$LOG" 2>&1

timeout 600 env "${ALLENV[@]}" ./test-backend-ops perf -b GAUDI0 --test-file "$CF" </dev/null >> "$LOG" 2>&1
rc=$?

# ------------------------------------------------------------ parse
BODY="$(awk '/^Failing tests:/{exit} {print}' "$LOG" | sed 's/\x1b\[[0-9;]*m//g')"
PERF="$(printf '%s\n' "$BODY" | grep -aE 'runs - .* us/run' | head -1 | tr -d '\r')"
US=""
if [ -n "$PERF" ]; then
    US="$(printf '%s\n' "$PERF" | sed -E 's/.* - +([0-9.]+) us\/run.*/\1/')"
fi

q8_total=$(grep -ac 'mme-mulmat seam: Q8 strip' "$LOG")
q8_eng=$(grep -ac 'mme-mulmat seam: Q8 strip ENGAGED' "$LOG")
q8_ref=$(grep -ac 'mme-mulmat seam: Q8 strip claim refused' "$LOG")
q8_rsn="$(grep -a 'mme-mulmat seam: Q8 strip claim refused' "$LOG" 2>/dev/null \
    | sed -E 's/.*refused [^ ]+ \(([^)]*)\).*/\1/' | sort | uniq -c \
    | sed 's/^ *//' | tr '\n' ';' | sed 's/;$//' | tr '\t\r' '  ')"

q4_claim=$(grep -acE 'mme-mulmat seam: strip claim .* strips [0-9]+ (strip_n|strip_width)' "$LOG")
q4_eng=$(grep -ac 'mme-mulmat seam: strip ENGAGED' "$LOG")
q4_ref=$(grep -ac 'mme-mulmat seam: strip claim refused' "$LOG")
q4_rsn="$(grep -a 'mme-mulmat seam: strip claim refused' "$LOG" 2>/dev/null \
    | sed -E 's/.*refused [^ ]+ \(([^)]*)\).*/\1/' | sort | uniq -c \
    | sed 's/^ *//' | tr '\n' ';' | sed 's/;$//' | tr '\t\r' '  ')"

mme_eng=$(grep -ac 'mme-mulmat seam ENGAGED ' "$LOG")
mme_queued=$(grep -ac 'mme-mulmat seam QUEUED-IN-PASS' "$LOG")
copy_claim=$(grep -ac 'f16-copy claim' "$LOG")
copies=$(grep -ac 'f16 copy .* built for' "$LOG")

dq8_line="$(grep -a 'kernel dequant_q8_0_f16: pool=' "$LOG" | head -1 | tr -d '\r' | tr '\t' ' ')"
dq8_size="$(printf '%s' "$dq8_line" | sed -nE 's/.*size=([0-9]+).*/\1/p')"
dq4_line="$(grep -a 'kernel dequant_q4_0_f16_blk128: pool=' "$LOG" | head -1 | tr -d '\r' | tr '\t' ' ')"
dq4_size="$(printf '%s' "$dq4_line" | sed -nE 's/.*size=([0-9]+).*/\1/p')"
kernels="$(grep -a 'kernel [A-Za-z0-9_]*: pool=' "$LOG" | sed -E 's/.*kernel ([A-Za-z0-9_]+): pool=.*/\1/' | sort -u | tr '\n' ',' | sed 's/,$//')"

FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|Going to reset|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed|DEVICE FAULT'
fault=0; grep -aqE "$FAULT_RE" "$LOG" && fault=1
fault_sample="$(grep -aE "$FAULT_RE" "$LOG" | head -1 | tr -d '\r' | tr '\t' ' ' | cut -c1-240)"
mock=0; grep -aq 'MOCK launcher' "$LOG" && mock=1
notsup=0; printf '%s\n' "$BODY" | grep -aq 'not supported' && notsup=1
bad=0; printf '%s\n' "$BODY" | grep -aqE 'compare failed|FAILED|Failing|Backend GAUDI:.*FAIL' && bad=1
attest="$(grep -am1 'hlthunk launcher: card' "$LOG" | tr -d '\r' | tr '\t' ' ')"

emit() { printf '%s\n' "$*" >> "$LOG"; printf '%s\n' "$*"; }
emit "--- END $TAG rc=$rc ---"
emit "GRID_TAG=$TAG"
emit "GRID_RC=$rc"
emit "GRID_ATTEST=$attest"
emit "GRID_PERF=$PERF"
emit "GRID_US=$US"
emit "GRID_Q8_TOTAL=$q8_total"
emit "GRID_Q8_ENGAGED=$q8_eng"
emit "GRID_Q8_REFUSED=$q8_ref"
emit "GRID_Q8_REASONS=$q8_rsn"
emit "GRID_Q4_CLAIM=$q4_claim"
emit "GRID_Q4_ENGAGED=$q4_eng"
emit "GRID_Q4_REFUSED=$q4_ref"
emit "GRID_Q4_REASONS=$q4_rsn"
emit "GRID_MME_ENGAGED=$mme_eng"
emit "GRID_MME_QUEUED=$mme_queued"
emit "GRID_COPY_CLAIM=$copy_claim"
emit "GRID_COPIES=$copies"
emit "GRID_OBJ_MD5_Q8=$obj8"
emit "GRID_OBJ_MD5_Q4=$obj4"
emit "GRID_DQ8_LINE=$dq8_line"
emit "GRID_DQ8_SIZE=$dq8_size"
emit "GRID_DQ4_LINE=$dq4_line"
emit "GRID_DQ4_SIZE=$dq4_size"
emit "GRID_KERNELS=$kernels"
emit "GRID_FAULT=$fault"
emit "GRID_FAULT_SAMPLE=$fault_sample"
emit "GRID_MOCK=$mock"
emit "GRID_NOTSUP=$notsup"
emit "GRID_BAD=$bad"
emit "GRID_LOG=$LOG"
exit "$rc"
