#!/bin/bash
# h1391 -- KxN strip route, part 1: Item 1 card proof + Item 2 strip store.
# Plan: agent-plans/llama.cpp/gaudi/plans/h1391-kxn-strip-program-handover.md
#
# ARMS
#   mme2 [runs] [warmup]        gaudi-bringup mme2 (default 10/3)
#       Two MME dispatches in ONE merged pass over 512x256x256 fp16, on the
#       h1391 per-record objects: record 0 = SOB 0x400/0x401 + monitors
#       1300/1301/1302, record 1 = SOB 0x402/0x403 + monitors 1303/1304/1305.
#       Per strip: cast f32->f16 (ggml_cast_f32_to_f16, cast signal to the
#       record's cast SOB) -> mme_prepare + queue -> widen
#       (ggml_cast_f16_to_f32) -> C and dst compared bit-exact to the CPU
#       reference. The rung also prints the canonical distinct-base program
#       refusal (264 B > one 256-B scheduler chunk) from the pure builder,
#       then the shared-recipe-base program plans (240 B / 252 B), then the
#       K=2 vs strip-per-pass fallback (two K=1 passes closed with
#       gaudi_launcher_strip_per_pass_flush) medians and the boundary delta.
#       PASS requires a correct fallback pair AND k2 either PASS (both strips
#       bit-exact) or REFUSED by name.
#   strip_store [runs] [warmup] gaudi-bringup strip_store (default 10/3)
#       h1391 Item 2: strip C -> full-N f32 dst through ggml_cast_f16_to_f32
#       with explicit strides, five strips over N=17408 at n_tok=2 and 512.
#   kxn [runs] [warmup] [mode] [ntok]  gaudi-bringup kxn_strip
#       (defaults 10 3 all 16,512)
#       h1391 Item 3: the strip pipeline over the real 17408x5120 Q4_0 blk128
#       planes (five strips 4x4096 + 1024). Per strip: dequant_q4_0_f16_blk128
#       on 24 TPCs -> MME ab (24-part cast_sod; record 0 SOB 0x400/0x401,
#       record 1 0x402/0x403) -> ggml_cast_f16_to_f32 strided store into the
#       full-N f32 dst. Sequential arm = five K=1 passes; db arm = two K=2
#       passes + one K=1 tail. A is cast once to f16 {K,n_tok}; the CPU
#       reference checks all tokens for n_tok<=16 and 4 sampled tokens at 512
#       plus dst sentinels/guards. Prints [KXN PLAN], [KXN PASS]/[KXN FAIL]
#       per arm, [KXN PERF] medians + boundary delta, final [KXN PASS]/FAIL.
#       Env (passed from args 3/4): GAUDI_KXN_MODE (all|serial|db, default all),
#       GAUDI_KXN_NTOK (default 16,512).
#
# Run INSIDE the device container, ONE arm per invocation (copy this file into
# the build tree first; run_device.sh does not ship scripts out of docker-gaudi/):
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi_dqblk -- ./h1391_probe.sh mme2
#
# NEVER set GGML_GAUDI_MME_STREAM_SUBMIT, GGML_GAUDI_TPC_LAUNCH_FORM, or any
# GGML_GAUDI_TPC_CMD*. To confirm the real pass's program bytes in the log,
# add GGML_GAUDI_SCAL_PASS_TRACE=1 to the env line below (one INFO line/pass).
set -u
[ -d /mnt/build_gaudi ] || { echo "h1391: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1391"; mkdir -p "$OUT" || exit 1
BIN=./gaudi-bringup
[ -x "$BIN" ] || { echo "h1391: gaudi-bringup not found in /mnt/build_gaudi" >&2; exit 1; }
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault'
MD5_FILES="./gaudi-bringup ./kernels/cast_f32_to_f16_gaudi2.o ./kernels/cast_f16_to_f32_gaudi2.o ./kernels/signal_gaudi2.o ./kernels/wait_idx_gaudi2.o ./kernels/closer_fused_gaudi2.o"

ARM="${1:-}"; shift || true
case "$ARM" in
    mme2)
        runs="${1:-10}"; warm="${2:-3}"
        log="$OUT/h1391_mme2.${REV}.log"
        {
            echo "=== h1391 mme2 @ rev=$REV $(date -u +%FT%TZ) ==="
            echo "binary: $(md5sum $MD5_FILES 2>/dev/null | tr '\n' ' ')"
            echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GAUDI_MME2_RUNS=$runs GAUDI_MME2_WARMUP=$warm"
            echo "--- BEGIN mme2 ---"
        } >"$log" 2>&1
        timeout 300 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
            GAUDI_MME2_RUNS="$runs" GAUDI_MME2_WARMUP="$warm" \
            "$BIN" mme2 </dev/null >>"$log" 2>&1
        rc=$?
        {
            echo "--- END mme2 rc=$rc ---"
            [ "$rc" = 124 ] && echo "  !! TIMED OUT after 300s"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            grep -aq 'MOCK launcher' "$log" && echo "  !! MOCK launcher -- nothing ran on the card"
            grep -aE '^\[MME2' "$log" | sed 's/\x1b\[[0-9;]*m//g'
            echo "  refusals/timeouts (raw): $(grep -acE 'submit refused|STALLED|timed out|timeout' "$log")"
            grep -aE 'submit refused|STALLED|timed out' "$log" | head -4 | sed 's/\x1b\[[0-9;]*m//g'
            if grep -aqE "$FAULT_RE" "$log"; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
            echo "  log: $log"
        } | tee -a "$log"
        grep -aqE "$FAULT_RE" "$log" && exit 1
        grep -aqx '\[MME2 PASS\]' "$log" || exit 1
        ;;
    strip_store)
        runs="${1:-10}"; warm="${2:-3}"
        log="$OUT/h1391_strip_store.${REV}.log"
        {
            echo "=== h1391 strip_store @ rev=$REV $(date -u +%FT%TZ) ==="
            echo "binary: $(md5sum ./gaudi-bringup ./kernels/cast_f16_to_f32_gaudi2.o 2>/dev/null | tr '\n' ' ')"
            echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GAUDI_STRIP_RUNS=$runs GAUDI_STRIP_WARMUP=$warm"
            echo "--- BEGIN strip_store ---"
        } >"$log" 2>&1
        timeout 300 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
            GAUDI_STRIP_RUNS="$runs" GAUDI_STRIP_WARMUP="$warm" \
            "$BIN" strip_store </dev/null >>"$log" 2>&1
        rc=$?
        {
            echo "--- END strip_store rc=$rc ---"
            [ "$rc" = 124 ] && echo "  !! TIMED OUT after 300s"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            grep -aq 'MOCK launcher' "$log" && echo "  !! MOCK launcher -- nothing ran on the card"
            grep -aE '^\[STRIP' "$log" | sed 's/\x1b\[[0-9;]*m//g'
            if grep -aqE "$FAULT_RE" "$log"; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
            echo "  log: $log"
        } | tee -a "$log"
        grep -aqE "$FAULT_RE" "$log" && exit 1
        grep -aqx '\[STRIP PASS\]' "$log" || exit 1
        ;;
    kxn)
        runs="${1:-10}"; warm="${2:-3}"; mode="${3:-all}"; ntok="${4:-16,512}"
        log="$OUT/h1391_kxn.${REV}.log"
        {
            echo "=== h1391 kxn @ rev=$REV $(date -u +%FT%TZ) ==="
            echo "binary: $(md5sum ./gaudi-bringup ./kernels/dequant_q4_0_f16_blk128_gaudi2.o ./kernels/cast_f32_to_f16_gaudi2.o ./kernels/cast_f16_to_f32_gaudi2.o ./kernels/signal_gaudi2.o ./kernels/wait_idx_gaudi2.o ./kernels/closer_fused_gaudi2.o 2>/dev/null | tr '\n' ' ')"
            echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GAUDI_KXN_RUNS=$runs GAUDI_KXN_WARMUP=$warm GAUDI_KXN_MODE=$mode GAUDI_KXN_NTOK=$ntok"
            echo "--- BEGIN kxn ---"
        } >"$log" 2>&1
        timeout 300 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
            GAUDI_KXN_RUNS="$runs" GAUDI_KXN_WARMUP="$warm" \
            GAUDI_KXN_MODE="$mode" GAUDI_KXN_NTOK="$ntok" \
            "$BIN" kxn_strip </dev/null >>"$log" 2>&1
        rc=$?
        {
            echo "--- END kxn rc=$rc ---"
            [ "$rc" = 124 ] && echo "  !! TIMED OUT after 300s"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            grep -aq 'MOCK launcher' "$log" && echo "  !! MOCK launcher -- nothing ran on the card"
            grep -aE '^\[KXN' "$log" | sed 's/\x1b\[[0-9;]*m//g'
            echo "  refusals/timeouts (raw): $(grep -acE 'submit refused|STALLED|timed out|timeout' "$log")"
            grep -aE 'submit refused|STALLED|timed out' "$log" | head -4 | sed 's/\x1b\[[0-9;]*m//g'
            if grep -aqE "$FAULT_RE" "$log"; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
            echo "  log: $log"
        } | tee -a "$log"
        grep -aqE "$FAULT_RE" "$log" && exit 1
        grep -aqx '\[KXN PASS\]' "$log" || exit 1
        ;;
    *)
        echo "usage: h1391_probe.sh mme2 [runs] [warmup] | strip_store [runs] [warmup] | kxn [runs] [warmup] [mode] [ntok]" >&2
        exit 2
        ;;
esac
