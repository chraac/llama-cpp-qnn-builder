#!/bin/bash
# h747 -- the float-27B device-resident weight arm (design (a) from h739).
#
# ONE LOAD PER PROCESS/CONTAINER (a 27B load is the budget unit; the card host
# has 14 GB RAM). The knob is GGML_GAUDI_WEIGHT_ON_DEVICE=1 (BF16 only) and the
# loader MUST run with `-lm none`: the mmap path never calls set_tensor
# (llama-model-loader.cpp:1713-1749), so the backend h2d (ggml-gaudi.cpp:343)
# never runs and the weight stays host-resident -- which is exactly what the
# card must NOT do. With the knob on, a BF16 MUL_MAT weight is placed in the
# Gaudi device buft at load and h2d-copied once; the loader streams one tensor
# at a time and frees its staging buffer on return (host peak ~ one tensor).
#
# Pre-registered read (h747 Item 3): does the first MUL_MAT advance PAST h705's
# `host map failed` (weight now a device VA) -- CARRIER -- or repeat it (CLOSE)?
# Record: load ms, RSS peak (VmHWM), and whether `host map failed` appears.
#
# Usage: h747_bf16_27b.sh [run]        (one arm; rerun in a fresh container)
set -u
[ -d /mnt/build_gaudi ] || { echo "h747: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
M27="${M27:-models/Qwen3.8-27B-auto.gguf}"
[ -f "$M27" ] || { echo "h747: model missing: $M27" >&2; exit 1; }
FAULT_RE='tpc_hbw_rresp_err|Going to reset|reset device|AXI HBW|RAZWI|ARC_AXI|qm_sw_err|PCIE_ADDR_DEC_ERR'

case "${1:-run}" in
    run)
        log="$OUT/h747_bf16_27b.${REV}.log"
        # -nkvo is BOOLEAN on llama-cli (bare flag; `-nkvo 1` orphan-tokenises a
        # "1" into the prompt). -c explicit; one-word prompt; -n 1 decode only;
        # -b/-ub 1 keep the first MUL_MAT a single-token (decode) shape.
        env GGML_GAUDI_WEIGHT_ON_DEVICE=1 \
            ./llama-cli -m "$M27" -ngl 99 -nkvo -lm none -c 512 -b 1 -ub 1 \
                -n 1 -p "Hello" -v >"$log" 2>&1 &
        pid=$!
        # sample the peak resident set while it runs (VmHWM is the high-water mark)
        vhwm=0
        while kill -0 "$pid" 2>/dev/null; do
            cur=$(awk '/VmHWM:/{print $2}' "/proc/$pid/status" 2>/dev/null)
            [ -n "${cur:-}" ] && [ "$cur" -gt "$vhwm" ] 2>/dev/null && vhwm="$cur"
            sleep 0.5
        done
        wait "$pid"; rc=$?
        echo "  rc=$rc log=$log rss_peak_kib=$vhwm"
        grep -m1 'load time =' "$log" | sed 's/^/    /' || true
        grep -m1 'llama_model_load: error\|failed to compute\|op not supported\|llama-cli: error' "$log" | sed 's/^/  !! /' || true
        if grep -q 'MOCK' "$log"; then echo "  !! MOCK -- nothing ran" >&2; exit 2; fi
        if grep -Eq "$FAULT_RE" "$log"; then echo "  !! FAULT -- stop" >&2; exit 2; fi
        # the pre-registered read, printed so the log carries the verdict site
        if grep -q 'host map failed' "$log"; then
            echo "  VERDICT: CLOSE (host map failed repeated -- the weight is still host-resident)"
            grep -m1 'host map failed' "$log" | sed 's/^/    /'
        else
            echo "  VERDICT: no 'host map failed' -- check the log for the device MUL_MAT path (CARRIER candidate)"
        fi
        exit $rc
        ;;
    *)
        echo "usage: $0 [run]" >&2; exit 1
        ;;
esac
