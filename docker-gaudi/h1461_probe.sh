#!/bin/bash
# h1461 -- Q4_0 blk128 f16-dequant ablation ladder on the card.
# Plan: agent-plans/llama.cpp/gaudi/plans/h1461-gaudi2-q4-f16-dequant-ablation-handover.md
#
# Rungs (own ELF each, loaded by name through GAUDI_DQ4B_KERNEL):
#   r0  dequant_q4_0_f16_blk128                shipped, bit-exact baseline
#   r1  dequant_q4_0_f16_blk128_h1461_r1       SCALE16 one v_f32_mul_x2_b, bit-exact
#   r2  dequant_q4_0_f16_blk128_h1461_r2       timing-only (no multiply)
#   r3  dequant_q4_0_f16_blk128_h1461_r3       timing-only (no sign block)
#   r4  dequant_q4_0_f16_blk128_h1461_r4       timing-only (no f32 round trip)
#   r5  dequant_q4_0_f16_blk128_h1461_r5       timing-only (stores -> XOR sink)
#   r6  dequant_q4_0_f16_blk128_h1461_r6       timing-only (loads + raw stores)
#   r7  dequant_q4_0_f16_blk128_h1461_r7       timing-only (loads only)
#   r8  dequant_q4_0_f16_blk128_h1461_r8       cc loop unroll(disable), bit-exact
#   r9  dequant_q4_0_f16_blk128_h1461_r9       timing-only (f32 round trip twice, no multiply)
#   r10 dequant_q4_0_f16_blk128_h1461_r10      bit-exact (extra identity round trip after multiply)
#   r11 dequant_q4_0_f16_blk128_h1461_r11      bit-exact (direct i8->f32 scale step, no f16 intermediate)
#   r12 dequant_q4_0_f16_blk128_h1461_r12      bit-exact (both next chunks preloaded before the decode)
#   r13 dequant_q4_0_f16_blk128_h1461_r13      bit-exact (one next chunk preloaded)
#   r14 dequant_q4_0_f16_blk128_h1461_r14      timing-only (launch floor: sync_publish_behalf only)
#   r15 dequant_q4_0_f16_blk128_h1461_r15      timing-only (bf16 scale path, raw bf16 bits stored)
#   r16 dequant_q4_0_f16_blk128_h1461_r16      timing-only (bf16 scale path, bf16->f16 convert before store)
#   r17 dequant_q4_0_f16_blk128_h1461_r17      bit-exact (R11 direct i8->f32 scale step + R12 both next chunks preloaded)
#
# ARMS (inside the device container, one arm per invocation = one process):
#   dequant <r0|r1..r17> [runs] [warmup] [parts] [tag] [split]
#       gaudi-bringup dequant_q4_0_f16_blk128 with GAUDI_DQ4B_KERNEL = the rung
#       ELF, GAUDI_DQ4B_RUNS (default 30), GAUDI_DQ4B_WARMUP (default 5),
#       GAUDI_DQ4B_PARTS (default 24). R2-R7, R9, R14, R15 and R16 add GAUDI_DQ4B_NOREF=1 (skip the
#       reference readback/compare/slack; timing-only). [tag] suffixes the log
#       name (e.g. first/last for the R0 A/A). [split] adds
#       GGML_GAUDI_LAUNCH_SPLIT=1 to the probe process (the launcher's host-side
#       non-batch launch split; its #h1461 launch split block prints at exit).
#       PASS: r0/r1/r8/r10/r11/r12/r13/r17 need [DQ4B PASS] rc 0; r2-r7/r9/r14/r15/r16 need [DQ4B TIMING-ONLY] rc 0.
#       The 4 shapes are the rung's: 17408x5120 row0=0 full plane,
#       17408x5120 row0=4096 rows=4096 strip, 17408x5120 row0=16384 rows=1024
#       tail, 1024x256 row0=512 rows=512 small plane.
#
# Run:
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi_h1461 -- ./h1461_probe.sh dequant r0
# NEVER set GGML_GAUDI_MME_STREAM_SUBMIT, GGML_GAUDI_TPC_LAUNCH_FORM, or any
# GGML_GAUDI_TPC_CMD*.
set -u
TREE="${H1461_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1461: build tree missing ($TREE; in the device container it is /mnt/build_gaudi)" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(cat h1461_rev.txt 2>/dev/null || cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${H1461_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1461}"; mkdir -p "$OUT" || exit 1
BIN=./gaudi-bringup
[ -x "$BIN" ] || { echo "h1461: gaudi-bringup not found in $TREE" >&2; exit 1; }
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault'
MD5_FILES="./gaudi-bringup ./libggml-gaudi.so ./kernels/dequant_q4_0_f16_blk128_gaudi2.o ./kernels/dequant_q4_0_f16_blk128_h1461_r1_gaudi2.o ./kernels/dequant_q4_0_f16_blk128_h1461_r2_gaudi2.o ./kernels/dequant_q4_0_f16_blk128_h1461_r3_gaudi2.o ./kernels/dequant_q4_0_f16_blk128_h1461_r4_gaudi2.o ./kernels/dequant_q4_0_f16_blk128_h1461_r5_gaudi2.o ./kernels/dequant_q4_0_f16_blk128_h1461_r6_gaudi2.o ./kernels/dequant_q4_0_f16_blk128_h1461_r7_gaudi2.o ./kernels/dequant_q4_0_f16_blk128_h1461_r8_gaudi2.o ./kernels/dequant_q4_0_f16_blk128_h1461_r9_gaudi2.o ./kernels/dequant_q4_0_f16_blk128_h1461_r10_gaudi2.o ./kernels/dequant_q4_0_f16_blk128_h1461_r11_gaudi2.o ./kernels/dequant_q4_0_f16_blk128_h1461_r12_gaudi2.o ./kernels/dequant_q4_0_f16_blk128_h1461_r13_gaudi2.o ./kernels/dequant_q4_0_f16_blk128_h1461_r14_gaudi2.o ./kernels/dequant_q4_0_f16_blk128_h1461_r15_gaudi2.o ./kernels/dequant_q4_0_f16_blk128_h1461_r16_gaudi2.o ./kernels/dequant_q4_0_f16_blk128_h1461_r17_gaudi2.o"

ARM="${1:-}"; shift || true
case "$ARM" in
    dequant)
        which="${1:-r0}"; [ -n "$which" ] || { echo "h1461: dequant needs r0|r1..r17" >&2; exit 2; }
        shift || true
        case "$which" in
            r0|R0|ship|shipped) idx=0; kname=dequant_q4_0_f16_blk128 ;;
            [rR]10|[rR]1[1-7]|[rR][1-9]) idx=${which#?}; kname=dequant_q4_0_f16_blk128_h1461_r${idx} ;;
            *) echo "h1461: bad rung '$which' (want r0|r1..r17)" >&2; exit 2 ;;
        esac
        runs="${1:-30}"; warm="${2:-5}"; parts="${3:-24}"; rep="${4:-}"; split="${5:-}"
        case "$split" in
            ""|split) ;;
            *) echo "h1461: bad split arg '$split' (want 'split' or omit)" >&2; exit 2 ;;
        esac
        nenv=""
        case "$idx" in
            2|3|4|5|6|7|9|14|15|16) nenv="GAUDI_DQ4B_NOREF=1" ;;
        esac
        senv=""
        [ "$split" = split ] && senv="GGML_GAUDI_LAUNCH_SPLIT=1"
        penv="$nenv"
        [ -n "$senv" ] && penv="${penv:+$penv }$senv"
        expect="[DQ4B PASS]"
        [ -n "$nenv" ] && expect="[DQ4B TIMING-ONLY] rc 0"
        tag="r${idx}$( [ "$parts" != 24 ] && echo "_p${parts}" )${rep:+_$rep}"
        log="$OUT/h1461_dq4b_${tag}.${REV}.log"
        {
            echo "=== h1461 dequant $tag ($kname) @ rev=$REV $(date -u +%FT%TZ) ==="
            echo "binary: $(md5sum $MD5_FILES 2>/dev/null | tr '\n' ' ')"
            echo "env: GGML_GAUDI_KERNEL_PATH=$TREE/kernels GAUDI_DQ4B_RUNS=$runs GAUDI_DQ4B_WARMUP=$warm GAUDI_DQ4B_PARTS=$parts GAUDI_DQ4B_KERNEL=$kname ${penv}"
            echo "--- BEGIN dequant $tag ---"
        } >"$log" 2>&1
        timeout 180 env GGML_GAUDI_KERNEL_PATH="$TREE/kernels" \
            GAUDI_DQ4B_RUNS="$runs" GAUDI_DQ4B_WARMUP="$warm" \
            GAUDI_DQ4B_PARTS="$parts" GAUDI_DQ4B_KERNEL="$kname" \
            ${nenv} ${senv} "$BIN" dequant_q4_0_f16_blk128 </dev/null >>"$log" 2>&1
        rc=$?
        fault=0; grep -aqE "$FAULT_RE" "$log" && fault=1
        mock=0; grep -aq 'MOCK launcher' "$log" && mock=1
        keng=0; grep -aq "\[DQ4B KERNEL\] $kname" "$log" && keng=1
        fail=0; grep -aq '^\[DQ4B FAIL\]' "$log" && fail=1
        pass=0
        if [ "$rc" = 0 ] && [ "$fault" = 0 ] && [ "$mock" = 0 ] && [ "$keng" = 1 ] && [ "$fail" = 0 ]; then
            if [ -n "$nenv" ]; then
                grep -aqx '\[DQ4B TIMING-ONLY\]' "$log" && pass=1
            else
                grep -aqx '\[DQ4B PASS\]' "$log" && pass=1
            fi
        fi
        {
            echo "--- END dequant $tag rc=$rc ---"
            [ "$rc" = 124 ] && echo "  !! TIMED OUT after 180s"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
            grep -aE '^\[DQ4B' "$log" | sed 's/\x1b\[[0-9;]*m//g'
            echo "  kernel echo: $(grep -am1 '\[DQ4B KERNEL\]' "$log" || echo '(none)')"
            if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
            echo "  expected: $expect"
            echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
            echo "  log: $log"
        } | tee -a "$log"
        [ "$pass" = 1 ] || exit 1
        ;;
    *)
        echo "usage: h1461_probe.sh dequant <r0|r1..r17> [runs] [warmup] [parts] [tag] [split]" >&2
        exit 2
        ;;
esac
