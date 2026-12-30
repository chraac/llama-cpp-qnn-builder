#!/bin/bash
# h1479 L2 probe driver -- TPC kernel text in on-chip SRAM (model-free).
#
# Runs INSIDE the device container from the build tree (gaudi-bringup rung
# h1479_code_sram; the tree must carry libscal.so, libhl_logger.so,
# kernels/tpc_func_lut.bin (the reduce LUT arena gemv_bf16a_r6 needs) and the
# arm's kernels/<elf>_gaudi2.o):
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --sync-check --build-dir ../build_gaudi_h1479_l2 -- \
#       bash ./h1479_l2_sram_code_probe.sh <arm>
# (or use docker-gaudi/h1479_l2_sram_code_probe_launch.sh, which takes the card
# lock and runs the plans; copy this driver into the tree first -- run_device.sh
# ships the build tree, not docker-gaudi/.)
#
# ARMS (one arm per invocation, one fresh gaudi-bringup process each)
#   hbm         gating ELF (default gemv_bf16a_r6, the shipped decode GEMV with
#               the largest .text = 13,568 B), GGML_GAUDI_TPC_CODE_SRAM=0:
#               text in today's hbm_shared pool (HI 0x1001xxxx)
#   sram        same gating ELF, GGML_GAUDI_TPC_CODE_SRAM=1: text in the
#               on-chip SRAM code pool (top 2 MiB below scal's nop slot,
#               HI 0x1000ffff)
#   sig50k_hbm  informational 50 KiB arm: sigmoid_exact_f32 (50,144 B text),
#               GGML_GAUDI_TPC_CODE_SRAM=0
#   sig50k_sram the same 50 KiB ELF staged in the SRAM code pool
#
# The rung launches the ELF back to back as [12-box][12-box], [12-box][24-box]
# and [2-box][12-box] pairs of TPC partitions (scal pass route) and prints the
# device-side per-launch time from in-CB 50 MHz QMAN timestamps (raw ticks and
# us) plus the pair's host wall. Fixed bar (decided by the launcher from the
# hbm/sram logs): the 12-box pair's second launch at least 0.5 us faster with
# SRAM text (10 ticks at the assumed 50 MHz; the plan's old 2.0 us was set
# before the decode GEMV text sizes were known). The sig50k_* pair is
# informational only. The rung's clock gate fails an arm if a pair's device
# span (ticks / 50) exceeds that pair's host wall.
#
# Outputs under ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1479_l2/ (fetched by
# run_device.sh to run_logs/gaudi/device/h1479_l2/):
#   arm_<arm>.<rev>.log
#
# Gate per arm: rc 0, no fault line, no MOCK, no [H1479 FAIL], no SKIP,
# [H1479 PASS], the arm's pool proof (hbm: pool=hbm_shared hi=0x1001xxxx
# text_sram=0; sram: pool=sram hi=0x1000ffff text_sram=1, 0x2000-aligned),
# three shapes' [H1479 RESULT] lines, three [H1479 CLOCK] lines with
# violations=0, [H1479 OUT] mismatches=0 on every shape.
set -u

ARM="${1:-}"
case "$ARM" in
    hbm|sram|sig50k_hbm|sig50k_sram) ;;
    *) echo "usage: $0 <hbm|sram|sig50k_hbm|sig50k_sram> [reps] [warmup] [elf]" >&2; exit 2 ;;
esac
PLACE="hbm"
ELF_DEF="gemv_bf16a_r6"
case "$ARM" in
    sram) PLACE="sram" ;;
    sig50k_hbm) ELF_DEF="sigmoid_exact_f32" ;;
    sig50k_sram) PLACE="sram"; ELF_DEF="sigmoid_exact_f32" ;;
esac

TREE="${H1479_L2_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1479_l2: tree missing: $TREE (not in the device container?)" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(head -n 1 h1479_l2_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV=unknown
REV="$(printf '%s' "$REV" | sed 's/[^A-Za-z0-9._-]/_/g')"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1479_l2"
mkdir -p "$OUT" || exit 1

ELF="${4:-${H1479_L2_ELF:-$ELF_DEF}}"
REPS="${2:-${H1479_L2_REPS:-30}}"
WARM="${3:-${H1479_L2_WARMUP:-5}}"
TMO="${H1479_L2_TIMEOUT:-600}"
case "$REPS" in ''|*[!0-9]*|0) echo "h1479_l2: bad H1479_L2_REPS '$REPS'" >&2; exit 2 ;; esac
case "$WARM" in ''|*[!0-9]*) echo "h1479_l2: bad H1479_L2_WARMUP '$WARM'" >&2; exit 2 ;; esac

BIN=./gaudi-bringup
for f in "$BIN" kernels/${ELF}_gaudi2.o kernels/tpc_func_lut.bin libscal.so libhl_logger.so build_rev.txt; do
    [ -e "$f" ] || { echo "h1479_l2: missing $f in $TREE -- refusing to run" >&2; exit 1; }
done

ATTR_RE='hlthunk launcher: card|\[H1479 L2\] kernel='
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|Segmentation fault|SIGSEGV|ggml_abort|DEVICE FAULT|completion STALLED'
STOP_RE='MOCK launcher|no usable device|ctx_init failed|REQUIRE_DEVICE: .*refus|\[H1479 SKIP\]'
ERR_RE='\[H1479 FAIL\]|Compute error|op not supported|GGML_ASSERT'

UNSET_ARGS=(-u GGML_SCHED_DEBUG)
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\|GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    UNSET_ARGS+=(-u "$_k")
done
UNSET_ARGS+=(-u GAUDI_H1479_REPS -u GAUDI_H1479_WARMUP -u GAUDI_H1479_ELF -u GAUDI_H1479_TIMEOUT_US)

BASE_ENV=(
    "LD_LIBRARY_PATH=${TREE}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "GGML_GAUDI_KERNEL_PATH=${TREE}/kernels"
    "GGML_GAUDI_REQUIRE_DEVICE=1"
    "GGML_GAUDI_SCAL_OPERANDS=1"
    "GGML_GAUDI_SCAL_COPY=1"
    "GGML_GAUDI_REQUIRE_LUTS=1"
    "GAUDI_SUBMIT=legacy"
    "GAUDI_H1479_ELF=${ELF}"
    "GAUDI_H1479_REPS=${REPS}"
    "GAUDI_H1479_WARMUP=${WARM}"
    "GAUDI_H1479_TIMEOUT_US=${H1479_L2_WAIT_US:-5000000}"
)
GENV=("${BASE_ENV[@]}")
if [ "$PLACE" = "sram" ]; then
    GENV+=("GGML_GAUDI_TPC_CODE_SRAM=1")
else
    GENV+=("GGML_GAUDI_TPC_CODE_SRAM=0")
fi

LOG="$OUT/arm_${ARM}.${REV}.log"

{
    echo "=== h1479_l2 $ARM @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
    echo "build_rev.txt: $REV (read from tree; not gated)"
    echo "binary_md5: $(md5sum "$BIN" libggml-gaudi.so libscal.so libhl_logger.so kernels/${ELF}_gaudi2.o 2>/dev/null | tr '\n' ' ')"
    echo "elf: $ELF ($(stat -c %s kernels/${ELF}_gaudi2.o 2>/dev/null || echo '?') B object)"
    echo "cmd: ./gaudi-bringup h1479_code_sram"
    for f in "${GENV[@]}"; do echo "  env $f"; done
    echo "policy: one arm per invocation; fresh process; inherited GGML_GAUDI_*/GAUDI_* knobs cleared; device-side QMAN timestamps (50 MHz); model-free"
    echo "--- BEGIN $ARM ---"
} >"$LOG" 2>&1

out=$(timeout "$TMO" env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${GENV[@]}" "$BIN" h1479_code_sram </dev/null 2>&1)
rc=$?
printf '%s\n' "$out" >>"$LOG"
unset out

ATT=$(grep -acE "$ATTR_RE" "$LOG" 2>/dev/null || true); ATT=${ATT:-0}
MOCK=$(grep -ac 'MOCK launcher' "$LOG" 2>/dev/null || true); MOCK=${MOCK:-0}
FAULT=$(grep -acE "$FAULT_RE" "$LOG" 2>/dev/null || true); FAULT=${FAULT:-0}
STOP=$(grep -acE "$STOP_RE" "$LOG" 2>/dev/null || true); STOP=${STOP:-0}
ERRH=$(grep -acE "$ERR_RE" "$LOG" 2>/dev/null || true); ERRH=${ERRH:-0}
PASSL=$(grep -ac '\[H1479 PASS\]' "$LOG" 2>/dev/null || true); PASSL=${PASSL:-0}
RES=$(grep -ac '^\[H1479 RESULT\]' "$LOG" 2>/dev/null || true); RES=${RES:-0}
OUT12=$(grep -ac '^\[H1479 OUT\].*mismatches=0' "$LOG" 2>/dev/null || true); OUT12=${OUT12:-0}
CLOCKS=$(grep -ac '^\[H1479 CLOCK\].*violations=0' "$LOG" 2>/dev/null || true); CLOCKS=${CLOCKS:-0}
LOADER_LINE=$(grep -am1 '^\[H1479 L2\] kernel=' "$LOG" 2>/dev/null || true)
POOL_OK=0
if [ "$PLACE" = "sram" ]; then
    printf '%s' "$LOADER_LINE" | grep -aqE 'pool=sram .* hi=0x1000ffff text_sram=1' && POOL_OK=1
    # the loader's own pool line must show the SRAM pool and 0x2000 alignment
    grep -aqE "kernel ${ELF}: pool=sram .*\(0x2000-aligned\)" "$LOG" || POOL_OK=0
else
    printf '%s' "$LOADER_LINE" | grep -aqE 'pool=hbm_shared .* hi=0x1001[0-9a-f]{4} text_sram=0' && POOL_OK=1
fi

fa_ln=$(grep -am1E "$FAULT_RE" "$LOG" 2>/dev/null | cut -c1-200)
st_ln=$(grep -am1E "$STOP_RE" "$LOG" 2>/dev/null | cut -c1-200)
er_ln=$(grep -am1E "$ERR_RE" "$LOG" 2>/dev/null | cut -c1-200)
res_ln=$(grep -a '^\[H1479 RESULT\]' "$LOG" 2>/dev/null | tail -3)

pass=1
[ "$rc" = 0 ] || pass=0
[ "$FAULT" = 0 ] || pass=0
[ "$STOP" = 0 ] || pass=0
[ "$MOCK" = 0 ] || pass=0
[ "$ERRH" = 0 ] || pass=0
[ "$ATT" -gt 0 ] || pass=0
[ "$PASSL" -gt 0 ] || pass=0
[ "$RES" -ge 3 ] || pass=0
[ "$OUT12" -ge 3 ] || pass=0
[ "$CLOCKS" -ge 3 ] || pass=0
[ "$POOL_OK" = 1 ] || pass=0

{
    echo "--- END $ARM rc=$rc ---"
    [ "$rc" = 124 ] && echo "  !! TIMED OUT"
    echo "  loader: ${LOADER_LINE:-(missing)}"
    echo "  pool_proof: $([ "$POOL_OK" = 1 ] && echo ok || echo MISSING)"
    echo "  attest: count=$ATT"
    echo "  mock: count=$MOCK"
    echo "  faults: count=$FAULT first=${fa_ln:-(none)}"
    echo "  stop: count=$STOP first=${st_ln:-(none)}"
    echo "  errors: count=$ERRH first=${er_ln:-(none)}"
    echo "  results: $RES (out-clean: $OUT12, clock-clean: $CLOCKS)"
    printf '%s\n' "${res_ln:-(none)}" | sed 's/^/    /'
    echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
    echo "  log: $LOG"
} | tee -a "$LOG"
[ "$pass" = 1 ]
exit $?
