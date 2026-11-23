#!/bin/bash
# h845 -- the prefill price. ONE binary, two arms, the h133 f16 prefill cases.
#
# The question: on the f16 prefill-shaped MUL_MATs (m=2048/512/8192/128256,
# k=2048/8192, n_tok=32/512), is the MME claim faster per op than the shipped
# TPC path on the SAME binary?
#
# Routing (the Item-0 card-free finding, confirmed in source):
#   * For an f16 weight with n_tok>1 (prefill) supports_op admits the node ONLY
#     via `f16_gemm` -- ggml-gaudi.cpp:1404, gated by GGML_GAUDI_F16_GEMM=1
#     (ggml-gaudi.cpp:1362). There is NO f16-MME placement clause (only the bf16
#     `bf16_mme_prefill`), so BOTH arms must set GGML_GAUDI_F16_GEMM=1 or the
#     node is a CPU fallback and the claim never sees it.
#   * Inside compute (gaudi-ops.cpp:3338) the claim is tried FIRST; if it
#     returns false the TPC path below runs. So:
#       OFF arm = GGML_GAUDI_F16_GEMM=1 alone        -> TPC ggml_gemm_f16_wide_tok
#       ON  arm = GGML_GAUDI_F16_GEMM=1 + claim env  -> the MME claim owns the op
#   * The claim's admission (gaudi-ops.cpp:2451-2474) takes an f16 weight with
#     the fp16 seam (no GGML_GAUDI_MME_DT), real device, contiguous f32 dst/x.
#
# Order: OFF first, ON last. Neither test-backend-ops arm close-crashed
# historically (h133 log: 0 reset lines; bbcb55670: 0 reset lines), but the ON
# arm dispatches the MME over the scal/copy transport and is the one that could
# leave CS un-retired -- so it goes LAST, after the safe baseline, per h840's
# starvation-ordering lesson. A close crash then cannot starve the OFF arm.
#
# Env: the faithful fp16-seam claim env, VERBATIM (h829/h838/h840), + the h840
# scoped drain (GGML_GAUDI_CLAIM_SCOPED_DRAIN=1, dev a1ff0a49d) + GGML_GAUDI_
# F16_GEMM=1 for routing. NO GGML_GAUDI_MME_DT (that is h844's bf16 seam).
# GGML_GAUDI_BATCH_TIMEOUT_US=5s bounds a failed word wait (default 60s); the
# h839 residual C-widen OUTRUN is a 5s host read, so this is the right bound.
#
# Usage: h845_probe.sh [off|on|all]   (default all = off then on)
set -u
[ -d /mnt/build_gaudi ] || { echo "h845: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1

BIN=./test-backend-ops; [ -f "$BIN" ] || BIN=./bin/test-backend-ops
[ -f "$BIN" ] || { echo "h845: test-backend-ops not found" >&2; exit 1; }
chmod +x "$BIN" 2>/dev/null || true
CASES=h133_f16_mulmat.cases
[ -f "$CASES" ] || { echo "h845: $CASES not found next to the binary" >&2; exit 1; }

ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|Device or resource busy'

# OFF = the TPC path. Only the routing flag; no claim knobs (byte-identical
# shipped TPC f16 GEMM otherwise).
ENV_OFF=( GGML_GAUDI_F16_GEMM=1 )
# ON = the faithful fp16-seam claim env + scoped drain + routing flag.
ENV_ON=(  GGML_GAUDI_F16_GEMM=1
          GGML_GAUDI_MME_MUL_MAT=1
          GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1 GGML_GAUDI_STAGING_CG=1
          GGML_GAUDI_BATCH_WAIT=words GGML_GAUDI_CCB_AREA=host_shared
          GGML_GAUDI_MME_STATIC_OPCODE=sfg GGML_GAUDI_CS_TIMEOUT_S=900
          GGML_GAUDI_CLAIM_SCOPED_DRAIN=1 GGML_GAUDI_CS_TRACE=1
          GGML_GAUDI_BATCH_TIMEOUT_US=5000000 )

linebuf=""
command -v stdbuf >/dev/null 2>&1 && linebuf="stdbuf -oL"

declare -A ARM_RC ARM_WALL ARM_ENGAGED ARM_FAULT ARM_SUPP

# _run <tag> <budget_s> <env-array-name>
_run() {
    local tag=$1 bud=$2 envname=$3
    local -n _env=$envname
    local log="$OUT/h845_prefill_${tag}.${REV}.log"
    {
        echo "=== h845 $tag @ rev=$REV $(date -u +%FT%TZ) budget=${bud}s ==="
        echo "env: ${_env[*]}"
        echo "cmd: $BIN perf -o MUL_MAT -b GAUDI0 --test-file $CASES"
    } >"$log" 2>&1
    # shellcheck disable=SC2086
    $linebuf env "${_env[@]}" "$BIN" perf -o MUL_MAT -b GAUDI0 --test-file "$CASES" </dev/null >>"$log" 2>&1 &
    local pid=$!
    ( sleep "$bud"; kill -9 "$pid" 2>/dev/null ) & local wd=$!
    local t0=$(date +%s)
    while kill -0 "$pid" 2>/dev/null; do
        sleep 3
    done
    wait "$pid"; local rc=$?
    kill "$wd" 2>/dev/null
    local wall=$(( $(date +%s) - t0 ))

    ARM_RC[$tag]=$rc; ARM_WALL[$tag]=$wall
    ARM_ENGAGED[$tag]=$(grep -ac 'mme-mulmat seam ENGAGED' "$log")
    ARM_SUPP[$tag]=$(grep -ac 'runs -' "$log")
    local mid; mid=$(head -n -25 "$log" 2>/dev/null | grep -aEc "$FAULT_RE" || true)
    ARM_FAULT[$tag]=${mid:-0}

    {
        echo "---- h845 $tag summary rev=$REV rc=$rc wall=${wall}s ----"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(NONE -> mock/fd -1)')"
        echo "  perf-rows=$(grep -ac 'runs -' "$log")" \
             "ENGAGED=$(grep -ac 'mme-mulmat seam ENGAGED' "$log")" \
             "RETIRED=$(grep -ac 'mme-mulmat seam RETIRED' "$log")" \
             "not-supported=$(grep -ac 'not supported' "$log")" \
             "drain-fail=$(grep -ac 'activation cast did not drain' "$log")" \
             "wordSTUCK=$(grep -ac 'word STUCK' "$log")" \
             "EBUSY=$(grep -ac 'Device or resource busy' "$log")" \
             "alloc-fail=$(grep -ac 'alloc_buffer.*failed\|alloc failed' "$log")" \
             "midrun-fault=$mid"
        echo "  --- perf rows (the price) ---"
        grep -aE 'runs -' "$log" | sed 's/^/    /'
        echo "  --- ENGAGED lines (per-shape claim wall) ---"
        grep -aE 'mme-mulmat seam ENGAGED' "$log" | sed 's/^/    /'
        if grep -aqE "$FAULT_RE" "$log"; then
            echo "  FAULT/EBUSY lines ($(grep -acE "$FAULT_RE" "$log")):"
            grep -aE "$FAULT_RE" "$log" | sed -E 's/part [0-9]+ //;s/va 0x[0-9a-f]+//' | sort | uniq -c | head -8 | sed 's/^/    /'
        fi
        echo "  last 5 lines:"
        tail -5 "$log" | sed 's/^/    /'
    } | tee -a "$log"
    echo "  log=$log"
}

MODE="${1:-all}"
case "$MODE" in
    off) _run off 900 ENV_OFF ;;
    on)  _run on  900 ENV_ON  ;;
    all|'')
        # OFF (safe baseline) first; abort if it did not even attest (dead device).
        _run off 900 ENV_OFF
        if ! grep -aq 'hlthunk launcher: card' "$OUT/h845_prefill_off.${REV}.log"; then
            echo "=== OFF did not attest (mock/fd -1) -> device unhealthy; NOT running ON"
            exit 2
        fi
        if [ "${ARM_FAULT[off]:-1}" -ne 0 ]; then
            echo "=== OFF hit a mid-run fault -> not running ON on a suspect device"
            exit 3
        fi
        _run on 900 ENV_ON
        ;;
    *) echo "usage: h845_probe.sh off|on|all"; exit 1 ;;
esac
exit 0
