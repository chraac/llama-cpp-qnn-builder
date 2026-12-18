#!/bin/bash
# h1364 -- repacked (blk128 q/d) Q4_0 -> f16 strip dequant bring-up rung.
# Plan: agent-plans/llama.cpp/gaudi/plans/h1364-on-the-fly-strip-dequant-handover.md
#
# The body (kernels/tests/dequant_q4_0_f16_blk128_gaudi2.c) reads the DECODE
# body's own blk128shuf planes (w_q bytes + w_d {n_pad, nb} f16) and writes the
# f16 strip in the MME {rows, K} N-fastest (ab) layout. The rung compares every
# element of 4 shapes bit-for-bit against dequantize_row_q4_0 + fp32_to_f16 and
# prints median us + GB/s. The rung sets parts_hint = 24 so the body fills all
# 24 TPCs (a bare cols<=1 launch defaults to min(24, decode_parts=8) = 8 TPCs).
#
# Run INSIDE the device container, ONE arm per invocation (copy this file into
# the build tree first; run_device.sh does not ship scripts out of docker-gaudi/):
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi_dqblk -- ./h1364_probe.sh dequant [runs] [warmup]
#
# ARMS
#   dequant [runs] [warmup]   gaudi-bringup dequant_q4_0_f16_blk128 (default 10/3)
#
# NEVER set GGML_GAUDI_MME_STREAM_SUBMIT, GGML_GAUDI_TPC_LAUNCH_FORM, or any
# GGML_GAUDI_TPC_CMD*.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1364: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1364"; mkdir -p "$OUT" || exit 1
BIN=./gaudi-bringup
[ -x "$BIN" ] || { echo "h1364: gaudi-bringup not found in /mnt/build_gaudi" >&2; exit 1; }
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault'

ARM="${1:-}"; shift || true
case "$ARM" in
    dequant)
        runs="${1:-10}"; warm="${2:-3}"
        log="$OUT/h1364_dequant.${REV}.log"
        {
            echo "=== h1364 dequant @ rev=$REV $(date -u +%FT%TZ) ==="
            echo "binary: $(md5sum ./gaudi-bringup ./kernels/dequant_q4_0_f16_blk128_gaudi2.o 2>/dev/null | tr '\n' ' ')"
            echo "--- BEGIN dequant ---"
        } >"$log" 2>&1
        timeout 180 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
            GAUDI_DQ4B_RUNS="$runs" GAUDI_DQ4B_WARMUP="$warm" \
            "$BIN" dequant_q4_0_f16_blk128 </dev/null >>"$log" 2>&1
        rc=$?
        {
            echo "--- END dequant rc=$rc ---"
            [ "$rc" = 124 ] && echo "  !! TIMED OUT after 180s"
            echo "  attest: $(grep -am1 'hlthunk launcher: card' "$log" || echo '(none)')"
            grep -aq 'MOCK launcher' "$log" && echo "  !! MOCK launcher -- nothing ran on the card"
            grep -aE '^\[DQ4B' "$log" | sed 's/\x1b\[[0-9;]*m//g'
            if grep -aqE "$FAULT_RE" "$log"; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
            echo "  log: $log"
        } | tee -a "$log"
        grep -aqE "$FAULT_RE" "$log" && exit 1
        grep -aq '^\[DQ4B PASS\]' "$log" || exit 1
        ;;
    *)
        echo "usage: h1364_probe.sh dequant [runs] [warmup]" >&2
        exit 2
        ;;
esac
