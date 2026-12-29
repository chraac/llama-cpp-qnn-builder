#!/bin/bash
# h1472 -- Q8_0 -> f16 dequant strip body (DQ8B rung) on the card.
# Plan: agent-plans/llama.cpp/gaudi/plans/ (h1472 Q8 dequant strip handover)
#
# ARMS (inside the device container, one arm per invocation = one process):
#   dequant [runs] [warmup] [tag]
#       gaudi-bringup dequant_q8_0_f16 with GAUDI_DQ8B_RUNS (default 30),
#       GAUDI_DQ8B_WARMUP (default 5). The driver loads the kernel ELF
#       dequant_q8_0_f16 from GGML_GAUDI_KERNEL_PATH and runs the 4 shapes:
#       17408x5120 row0=0 rows=17408 full plane,
#       17408x5120 row0=4096 rows=4096 strip,
#       17408x5120 row0=16384 rows=1024 tail strip,
#       1024x256 row0=512 rows=512 small plane.
#       [tag] suffixes the log name.
#       PASS: every shape line is `[DQ8B PASS] shape ...`, the run ends with
#       `[DQ8B PASS]`, no `[DQ8B FAIL]` line, kernel echo matches, rc 0.
#       Any `[DQ8B FAIL]` fails the gate.
#
# Run:
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi_h1472 -- ./h1472_probe.sh dequant
set -u
TREE="${H1472_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1472: build tree missing ($TREE; in the device container it is /mnt/build_gaudi)" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(cat h1472_rev.txt 2>/dev/null || cat build_rev.txt 2>/dev/null || echo unknown)"
REV="$(printf '%s' "$REV" | tr -d '\r\n')"
OUT="${H1472_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1472_q8}"; mkdir -p "$OUT" || exit 1
BIN=./gaudi-bringup
[ -x "$BIN" ] || { echo "h1472: gaudi-bringup not found in $TREE" >&2; exit 1; }
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault'
KNAME=dequant_q8_0_f16
MD5_FILES="./gaudi-bringup ./libggml-gaudi.so ./kernels/${KNAME}_gaudi2.o"

ARM="${1:-}"; shift || true
case "$ARM" in
    dequant)
        runs="${1:-30}"; warm="${2:-5}"; rep="${3:-}"
        case "$runs" in
            ''|*[!0-9]*|0) echo "h1472: bad runs arg '$runs' (want positive integer)" >&2; exit 2 ;;
        esac
        case "$warm" in
            ''|*[!0-9]*) echo "h1472: bad warmup arg '$warm' (want non-negative integer)" >&2; exit 2 ;;
        esac
        tag="r${runs}_w${warm}${rep:+_$rep}"
        log="$OUT/h1472_dq8b_${tag}.${REV}.log"
        {
            echo "=== h1472 dequant $tag ($KNAME) @ rev=$REV $(date -u +%FT%TZ) ==="
            echo "binary: $(md5sum $MD5_FILES 2>/dev/null | tr '\n' ' ')"
            echo "env: GGML_GAUDI_KERNEL_PATH=$TREE/kernels GAUDI_DQ8B_RUNS=$runs GAUDI_DQ8B_WARMUP=$warm"
            echo "--- BEGIN dequant $tag ---"
        } >"$log" 2>&1
        timeout 180 env GGML_GAUDI_KERNEL_PATH="$TREE/kernels" \
            GAUDI_DQ8B_RUNS="$runs" GAUDI_DQ8B_WARMUP="$warm" \
            "$BIN" dequant_q8_0_f16 </dev/null >>"$log" 2>&1
        rc=$?
        fault=0; grep -aqE "$FAULT_RE" "$log" && fault=1
        mock=0; grep -aq 'MOCK launcher' "$log" && mock=1
        keng=0; grep -aq "\[DQ8B KERNEL\] $KNAME" "$log" && keng=1
        fail=0; grep -aq '^\[DQ8B FAIL\]' "$log" && fail=1
        ntot=$(grep -acE '^\[DQ8B (PASS|FAIL)\] shape ' "$log" || true)
        npass=$(grep -acE '^\[DQ8B PASS\] shape ' "$log" || true)
        last=$(grep -aE '^\[DQ8B' "$log" | tail -1 | tr -d '\r')
        pass=0
        if [ "$rc" = 0 ] && [ "$fault" = 0 ] && [ "$mock" = 0 ] && [ "$keng" = 1 ] && [ "$fail" = 0 ] \
           && [ "$ntot" -gt 0 ] && [ "$npass" = "$ntot" ] && [ "$last" = "[DQ8B PASS]" ]; then
            pass=1
        fi
        {
            echo "--- END dequant $tag rc=$rc ---"
            [ "$rc" = 124 ] && echo "  !! TIMED OUT after 180s"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
            grep -aE '^\[DQ8B' "$log" | sed 's/\x1b\[[0-9;]*m//g'
            echo "  kernel echo: $(grep -am1 '\[DQ8B KERNEL\]' "$log" || echo '(none)')"
            if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
            echo "  shapes: $npass/$ntot PASS; final line: ${last:-'(none)'}"
            echo "  expected: [DQ8B PASS] on every shape line and as the final line, rc 0, no [DQ8B FAIL]"
            echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
            echo "  log: $log"
        } | tee -a "$log"
        [ "$pass" = 1 ] || exit 1
        ;;
    *)
        echo "usage: h1472_probe.sh dequant [runs] [warmup] [tag]" >&2
        exit 2
        ;;
esac
