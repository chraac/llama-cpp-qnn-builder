#!/bin/bash
# h1398 -- A/B the shipped blk128 Q4_0 dequant body vs the hoisted-delta probe
# body (kernels/tests/dequant_q4_0_f16_blk128_dhoist_gaudi2.c).
# Plan: agent-plans/llama.cpp/gaudi/plans/h1398-kxn-dequant-body-opt-handover.md
#
# ARMS (inside the device container, one arm per invocation):
#   dequant <ship|dhoist> [runs] [warmup]
#       gaudi-bringup dequant_q4_0_f16_blk128 with GAUDI_DQ4B_KERNEL =
#       dequant_q4_0_f16_blk128 | dequant_q4_0_f16_blk128_dhoist (default 10 3).
#       Value-exact 4 shapes + [DQ4B PERF] median us / GB/s.
#   kxn <ship|dhoist> [strip_rows] [mode] [runs] [warmup] [ntok] [N] [K]
#       gaudi-bringup kxn_strip with GAUDI_KXN_DQ_KERNEL = the same names
#       (defaults 17408 all 5 2 16,64,512 17408 5120).
#
# Run:
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi_h1391 -- ./h1398_probe.sh dequant ship
# NEVER set GGML_GAUDI_MME_STREAM_SUBMIT, GGML_GAUDI_TPC_LAUNCH_FORM, or any
# GGML_GAUDI_TPC_CMD*.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1398: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1398"; mkdir -p "$OUT" || exit 1
BIN=./gaudi-bringup
[ -x "$BIN" ] || { echo "h1398: gaudi-bringup not found in /mnt/build_gaudi" >&2; exit 1; }
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault'
MD5_FILES="./gaudi-bringup ./libggml-gaudi.so ./kernels/dequant_q4_0_f16_blk128_gaudi2.o ./kernels/dequant_q4_0_f16_blk128_dhoist_gaudi2.o"

canon_k() {
    case "$1" in
        ship|old|base)   echo "dequant_q4_0_f16_blk128" ;;
        dhoist|new|hoist) echo "dequant_q4_0_f16_blk128_dhoist" ;;
        *) return 1 ;;
    esac
}
tag_k() {
    case "$1" in
        dequant_q4_0_f16_blk128) echo ship ;;
        dequant_q4_0_f16_blk128_dhoist) echo dhoist ;;
        *) echo "$1" ;;
    esac
}

ARM="${1:-}"; shift || true
case "$ARM" in
    dequant)
        which="${1:-}"; [ -n "$which" ] || { echo "h1398: dequant needs ship|dhoist" >&2; exit 2; }
        shift || true
        kname=$(canon_k "$which") || { echo "h1398: bad kernel '$which'" >&2; exit 2; }
        runs="${1:-10}"; warm="${2:-3}"; rep="${3:-}"
        tag=$(tag_k "$kname")${rep:+_$rep}
        log="$OUT/h1398_dequant_${tag}.${REV}.log"
        {
            echo "=== h1398 dequant $tag ($kname) @ rev=$REV $(date -u +%FT%TZ) ==="
            echo "binary: $(md5sum $MD5_FILES 2>/dev/null | tr '\n' ' ')"
            echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GAUDI_DQ4B_RUNS=$runs GAUDI_DQ4B_WARMUP=$warm GAUDI_DQ4B_KERNEL=$kname"
            echo "--- BEGIN dequant $tag ---"
        } >"$log" 2>&1
        timeout 180 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
            GAUDI_DQ4B_RUNS="$runs" GAUDI_DQ4B_WARMUP="$warm" GAUDI_DQ4B_KERNEL="$kname" \
            "$BIN" dequant_q4_0_f16_blk128 </dev/null >>"$log" 2>&1
        rc=$?
        fault=0; grep -aqE "$FAULT_RE" "$log" && fault=1
        mock=0; grep -aq 'MOCK launcher' "$log" && mock=1
        keng=0; grep -aq "\[DQ4B KERNEL\] $kname" "$log" && keng=1
        pass=0; [ "$rc" = 0 ] && [ "$fault" = 0 ] && [ "$mock" = 0 ] && [ "$keng" = 1 ] && grep -aq '^\[DQ4B PASS\]' "$log" && pass=1
        {
            echo "--- END dequant $tag rc=$rc ---"
            [ "$rc" = 124 ] && echo "  !! TIMED OUT after 180s"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
            grep -aE '^\[DQ4B' "$log" | sed 's/\x1b\[[0-9;]*m//g'
            echo "  kernel echo: $(grep -am1 '\[DQ4B KERNEL\]' "$log" || echo '(none)')"
            if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
            echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
            echo "  log: $log"
        } | tee -a "$log"
        [ "$pass" = 1 ] || exit 1
        ;;
    kxn)
        which="${1:-}"; [ -n "$which" ] || { echo "h1398: kxn needs ship|dhoist" >&2; exit 2; }
        shift || true
        kname=$(canon_k "$which") || { echo "h1398: bad kernel '$which'" >&2; exit 2; }
        sr="${1:-17408}"; mode="${2:-all}"; runs="${3:-5}"; warm="${4:-2}"; ntok="${5:-16,64,512}"
        kN="${6:-17408}"; kK="${7:-5120}"; rep="${8:-}"
        dbenv=""; [ "$mode" = db ] && dbenv="GAUDI_KXN_DB=cumulative"
        tag=$(tag_k "$kname")${rep:+_$rep}
        log="$OUT/h1398_kxn_${tag}_rows${sr}_${mode}_N${kN}K${kK}.${REV}.log"
        {
            echo "=== h1398 kxn $tag rows=$sr mode=$mode N=$kN K=$kK @ rev=$REV $(date -u +%FT%TZ) ==="
            echo "binary: $(md5sum $MD5_FILES 2>/dev/null | tr '\n' ' ')"
            echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GAUDI_KXN_DQ_KERNEL=$kname GAUDI_KXN_STRIP_ROWS=$sr GAUDI_KXN_N=$kN GAUDI_KXN_K=$kK GAUDI_KXN_RUNS=$runs GAUDI_KXN_WARMUP=$warm GAUDI_KXN_MODE=$mode $dbenv GAUDI_KXN_NTOK=$ntok"
            echo "--- BEGIN kxn $tag ---"
        } >"$log" 2>&1
        timeout 600 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
            GAUDI_KXN_DQ_KERNEL="$kname" GAUDI_KXN_STRIP_ROWS="$sr" GAUDI_KXN_N="$kN" GAUDI_KXN_K="$kK" \
            GAUDI_KXN_RUNS="$runs" GAUDI_KXN_WARMUP="$warm" \
            GAUDI_KXN_MODE="$mode" $dbenv GAUDI_KXN_NTOK="$ntok" \
            "$BIN" kxn_strip </dev/null >>"$log" 2>&1
        rc=$?
        fault=0; grep -aqE "$FAULT_RE" "$log" && fault=1
        mock=0; grep -aq 'MOCK launcher' "$log" && mock=1
        keng=0; grep -aq "\[KXN KERNEL\] dequant=$kname" "$log" && keng=1
        pass=0; [ "$rc" = 0 ] && [ "$fault" = 0 ] && [ "$mock" = 0 ] && [ "$keng" = 1 ] && grep -aqx '\[KXN PASS\]' "$log" && pass=1
        {
            echo "--- END kxn $tag rc=$rc ---"
            [ "$rc" = 124 ] && echo "  !! TIMED OUT after 600s"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
            grep -aE '^\[KXN' "$log" | sed 's/\x1b\[[0-9;]*m//g'
            echo "  refusals/timeouts (raw): $(grep -acE 'submit refused|STALLED|timed out|timeout' "$log")"
            if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
            echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
            echo "  log: $log"
        } | tee -a "$log"
        [ "$pass" = 1 ] || exit 1
        ;;
    *)
        echo "usage: h1398_probe.sh dequant <ship|dhoist> [runs] [warmup] [tag] | kxn <ship|dhoist> [strip_rows] [mode] [runs] [warmup] [ntok] [N] [K] [tag]" >&2
        exit 2
        ;;
esac
