#!/bin/bash
# h759 -- the 27B through the CHUNKED device buffer (h758), the CARRIER test.
#
# h747 got the device buft selected for BF16 weights but the loader asked for ONE
# 51,246,632,960-B (48,872.60 MiB) hlthunk alloc and was refused. h758 made the
# DEVICE buft's get_max_size finite (GGML_GAUDI_DEVICE_MAX_ALLOC_MB, default
# 12288), so ggml's buffer planner (ggml-backend.cpp:57-89) splits the weight
# context into several <=ceiling sub-buffers wrapped in a multi_buffer.
#
# Pre-registered read (h759): does ONE 27B load COMPLETE and does the first
# MUL_MAT run against a DEVICE VA (no `host map failed`, coherent output)?
#   CARRIER iff the load completes AND the op runs on a device VA (correct).
#   CLOSE   iff the load or the op fails -- name the site (alloc/copy/placement/op).
#
# ONE LOAD PER PROCESS/CONTAINER (a 27B load is the budget unit; the card host
# has 14 GB RAM). Knobs: WEIGHT_ON_DEVICE=1 (BF16 only), -lm none is MANDATORY
# (the mmap path never calls set_tensor -> weight stays host-resident). -nkvo is
# BOOLEAN. Q8_TRACE logs every device buffer alloc (size + VA) so the split is
# visible; -v logs the placement ("cannot be used with preferred buffer type").
#
# Usage: h759_probe.sh [run]        (one arm; rerun in a fresh container)
set -u
[ -d /mnt/build_gaudi ] || { echo "h759: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
M27="${M27:-models/Qwen3.8-27B-auto.gguf}"
[ -f "$M27" ] || { echo "h759: model missing: $M27" >&2; exit 1; }
CEIL="${GGML_GAUDI_DEVICE_MAX_ALLOC_MB:-12288}"
FAULT_RE='tpc_hbw_rresp_err|Going to reset|reset device|AXI HBW|RAZWI|ARC_AXI|qm_sw_err|PCIE_ADDR_DEC_ERR'

# in-container hl-smi is usually absent (it is a host tool); best effort only --
# the authoritative device free is sampled from the card host around this run.
ct_hlsmi() {
    if command -v hl-smi >/dev/null 2>&1; then
        hl-smi -Q index,memory.used,memory.total --format csv,noheader 2>&1 | head -2
    else
        echo "hl-smi not in container (host tool)"
    fi
}

case "${1:-run}" in
    run)
        log="$OUT/h759_bf16_27b.${REV}.log"      # stderr: diagnostics
        out="$OUT/h759_bf16_27b.${REV}.out"      # stdout: generated text
        {
            echo "=== h759 @ rev=$REV ceil_mb=$CEIL model=$M27 $(date -u +%FT%TZ) ==="
            echo "knobs: GGML_GAUDI_WEIGHT_ON_DEVICE=1 GGML_GAUDI_DEVICE_MAX_ALLOC_MB=$CEIL GGML_GAUDI_Q8_TRACE=1"
            echo "argv: -ngl 99 -nkvo -lm none -c 512 -b 2 -ub 1 -n 4 -p Hello --temp 0 -v"
            echo "--- pre: in-container device state ---"
            ct_hlsmi
        } >"$log" 2>&1

        env GGML_GAUDI_WEIGHT_ON_DEVICE=1 \
            GGML_GAUDI_DEVICE_MAX_ALLOC_MB="$CEIL" \
            GGML_GAUDI_Q8_TRACE=1 \
            ./llama-cli -m "$M27" -ngl 99 -nkvo -lm none -c 512 -b 2 -ub 1 \
                -n 4 -p "Hello" --temp 0 -v >"$out" 2>>"$log" &
        pid=$!
        vhwm=0
        while kill -0 "$pid" 2>/dev/null; do
            cur=$(awk '/VmHWM:/{print $2}' "/proc/$pid/status" 2>/dev/null)
            [ -n "${cur:-}" ] && [ "$cur" -gt "$vhwm" ] 2>/dev/null && vhwm="$cur"
            sleep 0.5
        done
        wait "$pid"; rc=$?
        {
            echo "--- post: in-container device state ---"
            ct_hlsmi
        } >>"$log" 2>&1

        echo "RESULT rc=$rc rss_peak_kib=$vhwm ceil_mb=$CEIL rev=$REV"
        echo "LOGS $log ; $out"

        # attestation (must be a real card, not MOCK)
        grep -m1 'hlthunk launcher: card' "$log" | sed 's/^/  attest: /' || echo "  !! no attestation line"
        if grep -q 'MOCK' "$log"; then echo "  !! MOCK -- nothing ran" >&2; fi

        # the refusal that doomed h747 must be GONE (the informational
        # "GAUDI0 model buffer size = 48872.60 MiB" total is NOT a failure)
        if grep -Eq 'allocating 48872\.60 MiB on device|failed to allocate GAUDI0 buffer|hlthunk_device_memory_alloc failed' "$log"; then
            echo "  !! ALLOC STILL REFUSED:"; grep -Em2 'allocating 48872\.60 MiB on device|failed to allocate GAUDI0 buffer|hlthunk_device_memory_alloc failed' "$log" | sed 's/^/     /'
        else
            echo "  alloc: no 48.8 GiB request, no hlthunk alloc failure"
        fi

        # device buffer split: count + sizes (Q8_TRACE line)
        allocs=$(sed -n 's/.*device buffer alloc: \([0-9.]*\) MiB.*/\1/p' "$log")
        printf '%s\n' "$allocs" | awk 'NF{s+=$1; if($1>m)m=$1; n++} END{printf "  device buffers: n=%d sum=%.2f MiB max_single=%.2f MiB\n", n, s, m}'
        echo "  large device buffers (>=4096 MiB):"
        sed -n 's/.*device buffer alloc: \([0-9.]*\) MiB at .*/     \1 MiB/p' "$log" | awk '$1>=4096' || echo "     none"

        # placement: how many tensors went to host ("cannot be used with preferred buffer type")
        echo "  placement(host-fallback): $(grep -c 'cannot be used with preferred buffer type' "$log") tensor(s)"

        # load time + eval timing
        grep -m1 'load_tensors: .*GAUDI0 model buffer size' "$log" | sed 's/^/  /' || true
        grep -m1 'CPU model buffer size' "$log" | sed 's/^/  /' || true
        grep -m1 'load time =' "$log" | sed 's/^/  /' || echo "  !! no 'load time' (load did NOT complete)"
        grep -m1 'llama_perf_context_print:        eval time' "$log" | sed 's/^/  /' || true
        grep -m1 'llama_perf_context_print:       total time' "$log" | sed 's/^/  /' || true
        # first MUL_MAT on the device (the launch trace names the kernel + VA)
        echo "  device MUL_MAT launches: $(grep -c 'graph_compute: node .* (MUL_MAT)' "$log") ; gemv_bf16a: $(grep -c 'launch trace: ggml_gemv_bf16a entry' "$log")"

        # load / harness errors (an embedded-server get_sub_batch abort is HOST-side)
        grep -m2 'error loading model\|failed to load model\|unable to allocate\|llama-cli: error\|failed to compute' "$log" | sed 's/^/  !! /' || true
        grep -m1 'get_sub_batch: failed\|GGML_ABORT' "$log" | sed 's/^/  !! HOST-ABORT: /' || true

        # the CARRIER read: host map failed?
        if grep -q 'host map failed' "$log"; then
            echo "  VERDICT: CLOSE (host map failed -- weight still host-resident / chunk VA dropped)"
            grep -m1 'host map failed' "$log" | sed 's/^/     /'
        else
            echo "  host map failed: ABSENT"
        fi

        if grep -Eq "$FAULT_RE" "$log"; then echo "  !! DEVICE FAULT -- stop" >&2; fi

        # generated text (correctness: coherent greedy output => device MUL_MAT correct)
        echo "  --- generated text (stdout tail) ---"
        tail -n 6 "$out" 2>/dev/null | sed 's/^/     /'
        exit $rc
        ;;
    *)
        echo "usage: $0 [run]" >&2; exit 1
        ;;
esac
