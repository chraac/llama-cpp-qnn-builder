#!/bin/bash
# h769 -- the FIRST same-build (13afbd9f9) A/B of the shipped default against
#         the device-weight path for the BF16 27B, and whether pp is device-claimed.
#
# ONE LOAD PER INVOCATION (a 27B load is the budget unit; the card host has 14 GB
# RAM). ~2 loads total. Knobs: WEIGHT_ON_DEVICE=1 (BF16 only), -lm none MANDATORY
# for the device arm (the mmap path never calls set_tensor); -nkvo is NUMERIC in
# llama-bench. llama-bench -v DOES emit INFO/DEBUG (only the non-verbose path
# nulls the log, llama-bench.cpp:2285), so one invocation yields the pp/tg table
# AND the load/placement/gemv trace.
#
# ARMS (one container each, selected by $1):
#   device   : device weights, ONE llama-bench load at -ub 512 -> pp512 (+tg4 if
#              the prefill survives; llama-bench exits(1) on a failed pp test
#              BEFORE the tg test, so tg rides on pp success).
#   shipped  : the shipped default (weights host-resident, -lm mmap) at -ub 512;
#              h705 predicts `host map failed` at the first MUL_MAT.
#   decode   : fallback / h759 recipe (llama-cli -b 2 -ub 1) -> tg guaranteed
#              (every prompt token is a ne[1]==1 device GEMV, so the prefill
#              completes and the decode runs).
#
# Usage: h769_probe.sh device|shipped|decode
set -u
[ -d /mnt/build_gaudi ] || { echo "h769: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
M27="${M27:-models/Qwen3.8-27B-auto.gguf}"
[ -f "$M27" ] || { echo "h769: model missing: $M27" >&2; exit 1; }
CEIL="${GGML_GAUDI_DEVICE_MAX_ALLOC_MB:-12288}"
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|Going to reset|reset device|AXI HBW|RAZWI|ARC_AXI|qm_sw_err|PCIE_ADDR_DEC_ERR'

ct_hlsmi() {
    if command -v hl-smi >/dev/null 2>&1; then
        hl-smi -Q index,memory.used,memory.total --format csv,noheader 2>&1 | head -2
    else
        echo "hl-smi not in container (host tool)"
    fi
}

# poll VmHWM of a pid until it exits; echo the peak KiB
peak_rss() {
    local pid=$1 vhwm=0 cur
    while kill -0 "$pid" 2>/dev/null; do
        cur=$(awk '/VmHWM:/{print $2}' "/proc/$pid/status" 2>/dev/null)
        [ -n "${cur:-}" ] && [ "$cur" -gt "$vhwm" ] 2>/dev/null && vhwm="$cur"
        sleep 0.4
    done
    echo "$vhwm"
}

# shared post-run report: $1=log $2=out $3=rc $4=rss_kib
report() {
    local log=$1 out=$2 rc=$3 rss=$4
    echo "RESULT rc=$rc rss_peak_kib=$rss rev=$REV"
    echo "LOGS $log ; $out"
    grep -m1 "$ATTR" "$log" | sed 's/^/  attest: /' || echo "  !! no attestation line"
    grep -q 'MOCK' "$log" && echo "  !! MOCK -- nothing ran" >&2
    grep -m1 'load time =' "$log" | sed 's/^/  /' || echo "  !! no 'load time' (load did NOT complete)"
    grep -m1 'load_tensors: .*GAUDI0 model buffer size' "$log" | sed 's/^/  /' || true
    grep -m1 'CPU model buffer size' "$log" | sed 's/^/  /' || true
    local allocs; allocs=$(sed -n 's/.*device buffer alloc: \([0-9.]*\) MiB.*/\1/p' "$log")
    printf '%s\n' "$allocs" | awk 'NF{s+=$1; if($1>m)m=$1; n++} END{printf "  device buffers: n=%d sum=%.2f MiB max_single=%.2f MiB\n", n, s, m}'
    echo "  placement(host-fallback): $(grep -c 'cannot be used with preferred buffer type' "$log") tensor(s)"
    echo "  device MUL_MAT launches: $(grep -c 'graph_compute: node .* (MUL_MAT)' "$log") ; gemv_bf16a: $(grep -c 'launch trace: ggml_gemv_bf16a entry' "$log")"
    # llama-bench results table rows (the numbers live here)
    echo "  --- llama-bench table rows ---"
    grep -E '^\|.*(pp[0-9]+|tg[0-9]+)' "$log" | sed 's/^/     /' || echo "     (no pp/tg rows)"
    # llama-cli perf block (decode arm)
    grep -m1 'llama_perf_context_print:  *prompt eval time' "$log" | sed 's/^/  /' || true
    grep -m1 'llama_perf_context_print: *eval time' "$log" | sed 's/^/  /' || true
    # generated text tail (decode arm): correctness
    echo "  --- stdout tail ---"
    tail -n 5 "$out" 2>/dev/null | sed 's/^/     /'
    # the failure sites
    grep -m3 'host map failed\|failed to run prompt\|failed to run gen\|error loading model\|failed to load model\|unable to allocate\|ggml_backend_alloc\|Compute error\|failed to compute' "$log" | sed 's/^/  !! /' || true
    if grep -Eq "$FAULT_RE" "$log"; then echo "  !! DEVICE FAULT -- stop" >&2; fi
}

case "${1:-}" in
    device)
        # arm 3 + arm 2 in one load: -ub 512 prefill (pp512) then tg4 if it survives.
        log="$OUT/h769_pp.${REV}.log"; out="$OUT/h769_pp.${REV}.out"
        {
            echo "=== h769 DEVICE-weights arm @ rev=$REV ceil_mb=$CEIL model=$M27 $(date -u +%FT%TZ) ==="
            echo "knobs: GGML_GAUDI_WEIGHT_ON_DEVICE=1 GGML_GAUDI_DEVICE_MAX_ALLOC_MB=$CEIL GGML_GAUDI_Q8_TRACE=1"
            echo "argv: llama-bench -p 512 -n 4 -b 512 -ub 512 -ngl 99 -nkvo 1 -lm none -r 1 -v"
            echo "--- pre: in-container device state ---"; ct_hlsmi
        } >"$log" 2>&1
        env GGML_GAUDI_WEIGHT_ON_DEVICE=1 \
            GGML_GAUDI_DEVICE_MAX_ALLOC_MB="$CEIL" \
            GGML_GAUDI_Q8_TRACE=1 \
            ./llama-bench -m "$M27" -p 512 -n 4 -b 512 -ub 512 \
                -ngl 99 -nkvo 1 -lm none -r 1 -v >"$out" 2>>"$log" &
        pid=$!; rss=$(peak_rss "$pid"); wait "$pid"; rc=$?
        { echo "--- post: in-container device state ---"; ct_hlsmi; } >>"$log" 2>&1
        report "$log" "$out" "$rc" "$rss"
        exit $rc
        ;;
    shipped)
        # arm 1: shipped default, weights host-resident.
        log="$OUT/h769_shipped.${REV}.log"; out="$OUT/h769_shipped.${REV}.out"
        {
            echo "=== h769 SHIPPED-default arm @ rev=$REV model=$M27 $(date -u +%FT%TZ) ==="
            echo "knobs: (none -- weights host-resident)"
            echo "argv: llama-bench -p 32 -n 8 -b 512 -ub 512 -ngl 99 -nkvo 1 -lm mmap -r 1 -v"
            echo "--- pre: in-container device state ---"; ct_hlsmi
        } >"$log" 2>&1
        ./llama-bench -m "$M27" -p 32 -n 8 -b 512 -ub 512 \
            -ngl 99 -nkvo 1 -lm mmap -r 1 -v >"$out" 2>>"$log" &
        pid=$!; rss=$(peak_rss "$pid"); wait "$pid"; rc=$?
        { echo "--- post: in-container device state ---"; ct_hlsmi; } >>"$log" 2>&1
        report "$log" "$out" "$rc" "$rss"
        exit $rc
        ;;
    decode)
        # fallback / h759 recipe: tg guaranteed (all-device GEMV prefill then decode).
        log="$OUT/h769_decode.${REV}.log"; out="$OUT/h769_decode.${REV}.out"
        {
            echo "=== h769 DEVICE-weights DECODE arm (h759 recipe) @ rev=$REV ceil_mb=$CEIL model=$M27 $(date -u +%FT%TZ) ==="
            echo "knobs: GGML_GAUDI_WEIGHT_ON_DEVICE=1 GGML_GAUDI_DEVICE_MAX_ALLOC_MB=$CEIL GGML_GAUDI_Q8_TRACE=1"
            echo "argv: llama-cli -c 512 -b 2 -ub 1 -n 4 -p Hello --temp 0 -v"
            echo "--- pre: in-container device state ---"; ct_hlsmi
        } >"$log" 2>&1
        env GGML_GAUDI_WEIGHT_ON_DEVICE=1 \
            GGML_GAUDI_DEVICE_MAX_ALLOC_MB="$CEIL" \
            GGML_GAUDI_Q8_TRACE=1 \
            ./llama-cli -m "$M27" -ngl 99 -nkvo -lm none -c 512 -b 2 -ub 1 \
                -n 4 -p "Hello" --temp 0 -v >"$out" 2>>"$log" &
        pid=$!; rss=$(peak_rss "$pid"); wait "$pid"; rc=$?
        { echo "--- post: in-container device state ---"; ct_hlsmi; } >>"$log" 2>&1
        report "$log" "$out" "$rc" "$rss"
        exit $rc
        ;;
    *)
        echo "usage: $0 device|shipped|decode" >&2; exit 1
        ;;
esac
