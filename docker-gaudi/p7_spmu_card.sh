#!/bin/bash
# Window 10 SPMU study (container side). Legacy-CS path of spmu_probe (the fixture sets BATCH=0, GAUDI_SUBMIT=legacy).
# argv: TAG
set -u
TAG="${1:-p7spmu}"
DIR=/mnt/build_gaudi
cd "$DIR" || exit 2
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"; [ -n "$REV" ] || REV=unknown
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/${TAG}"
mkdir -p "$OUT" || exit 2
SUM="$OUT/summary.txt"
: > "$SUM"
echo "rev=$REV start=$(date -u +%FT%TZ)" >> "$SUM"

UNSET_ARGS=(-u GGML_SCHED_DEBUG)
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\|GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    UNSET_ARGS+=(-u "$_k"); unset "$_k"
done
BASE_ENV=(
    "LD_LIBRARY_PATH=${DIR}"
    "GGML_GAUDI_LAUNCH=hlthunk"
    "GGML_GAUDI_REQUIRE_DEVICE=1"
    "GGML_GAUDI_REQUIRE_LUTS=1"
    "GGML_GAUDI_SET_ROWS_STRIDED=1"
    "GGML_GAUDI_BATCH=1"
)
FAULT_RE='spills to VLM|tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|\[SPMU FAIL\]|kernel ELF not found|Going to reset|reset device|Segmentation fault'

# smoke first (card operational check, like h1284)
env "${UNSET_ARGS[@]}" "${BASE_ENV[@]}" ./gaudi-bringup smoke > "$OUT/smoke.log" 2>&1
smoke_rc=$?
echo "smoke rc=$smoke_rc $(grep -aoE 'card: HL[0-9]+' "$OUT/smoke.log" | head -1)" >> "$SUM"
[ "$smoke_rc" = 0 ] || { echo "gate: HARNESS_FAIL" >> "$SUM"; exit 2; }

# shape specs: name K N parts expected_busy_chunks
SHAPES="gate_up_5120x17408:5120:17408:24:17 in_proj_5120x10240:5120:10240:20:20 qcur_5120x6144:5120:6144:12:12 down_17408x5120:17408:5120:10:10"
BODIES="xp nomem nomem_nocvt noepi"
KNAME=ggml_gemv_q4_0_blk128shuf_xp

fail=0
for spec in $SHAPES; do
    IFS=':' read -r shname k n parts expb <<< "$spec"
    for body in $BODIES; do
        kdir="$DIR/spmu_kdirs/$body"
        obj="$kdir/gemv_q4_0_blk128shuf_xp_gaudi2.o"
        if [ ! -f "$obj" ]; then echo "MISSING $obj" >> "$SUM"; fail=1; continue; fi
        omd5=$(md5sum "$obj" | awk '{print $1}')
        lg="$OUT/spmu_${shname}_${body}.log"
        # Trace on for all launches so each arm's busy-chunk count is proven from the launcher's own trace.
        env "${UNSET_ARGS[@]}" "${BASE_ENV[@]}" \
            "GGML_GAUDI_Q8_TRACE=1" \
            "GGML_GAUDI_KERNEL_PATH=${kdir}" \
            "GAUDI_Q4X_NOSCHECK=1" \
            "GAUDI_SPMU_STIM=q4x" "GAUDI_SPMU_Q4X_KERNEL=${KNAME}" \
            "GAUDI_Q4X_K=${k}" "GAUDI_Q4X_N=${n}" "GAUDI_Q4X_PARTS=${parts}" "GAUDI_Q4X_MASK=0xF" "GAUDI_Q4X_XDIP=1" \
            "GAUDI_SPMU_RUNS=100" "GAUDI_SPMU_SWEEP=24" "GAUDI_SPMU_WARMUP=3" \
            timeout 300 ./gaudi-bringup spmu_probe > "$lg" 2>&1
        rc=$?
        fl=$(grep -acE "$FAULT_RE" "$lg" || true)
        nsw=$(grep -acE '^\[SPMU\] sweep +[0-9]+ +\|' "$lg" || true)
        done=$(grep -ac 'sweep done' "$lg" || true)
        distinct_built=$(grep -aoE 'built [0-9]+ chunk\(s\)' "$lg" | awk '{print $2}' | sort -nu | tr '\n' ',' | sed 's/,$//')
        verify=$(grep -aoE 'spot-check (PASS|FAIL) \([0-9]+ bad of [0-9]+\) parts=[0-9]+ mask=0x[0-9a-f]+ xdip=[01]' "$lg" | head -1)
        ok=1
        [ "$rc" = 0 ] || ok=0
        [ "$fl" = 0 ] || ok=0
        [ "$nsw" = 24 ] || ok=0
        [ "$done" = 1 ] || ok=0
        [ "$distinct_built" = "$expb" ] || ok=0
        case "$verify" in
            *"parts=${parts} mask=0xf xdip=1") : ;;
            *) ok=0 ;;
        esac
        # xp (production control body) must pass the fixture spot-check; ablation bodies are wrong by design
        if [ "$body" = xp ]; then
            case "$verify" in spot-check\ PASS*) : ;; *) ok=0 ;; esac
        fi
        [ "$ok" = 0 ] && fail=1
        echo "ARM sh=$shname body=$body ok=$ok rc=$rc faults=$fl nsweep=$nsw done=$done built=$distinct_built(exp $expb) omd5=$omd5 verify='$verify'" >> "$SUM"
    done
done
echo "gate: $([ "$fail" = 0 ] && echo HARNESS_OK || echo HARNESS_FAIL)" >> "$SUM"
echo "end=$(date -u +%FT%TZ)" >> "$SUM"
cat "$SUM" | tail -20
[ "$fail" = 0 ]
