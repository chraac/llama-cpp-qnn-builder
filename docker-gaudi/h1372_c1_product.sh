#!/bin/bash
# h1372 candidate C1 -- 27B/1B product gate for the fused pass closer
# (GGML_GAUDI_BATCH_CLOSER_FUSED, opt-in OFF). One arm per invocation, inside
# the device container at /mnt/build_gaudi. Same recipe as h1369_probe.sh.
#
#   ./h1372_c1_product.sh <arm> [run-label]
#     bench27_off|on   llama-bench 27B -p 512 -n 16,64,256 -r 3 (all four cells)
#     text27_off|on    llama-cli 27B -c 512 -p France -n 64 greedy (-v, raw .out)
#     suite_off|on     test-backend-ops -b GAUDI0 (full suite)
#     b1_q8_off|on     llama-bench 1B Q8_0 -p 32 -n 16 -r 2 -nkvo 1
#     b1_q4_off|on     llama-bench 1B Q4_K_M -p 32 -n 16 -r 2 -nkvo 1
set -u
[ -d /mnt/build_gaudi ] || { echo "h1372_c1_product: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/phase4n_c1"; mkdir -p "$OUT" || exit 1
M27=models/Qwen3.8-27B-q4.gguf
M1BQ8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1BQ4=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
ARM="${1:-}"
RUN="${2:-p1}"
TAG=h1372c1p
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault'

case "$ARM" in
    *_off) FUSED="" ;;
    *_on)  FUSED="1" ;;
    *) echo "usage: $0 <bench27_off|bench27_on|pp512_off|pp512_on|text27_off|text27_on|suite_off|suite_on|b1_q8_off|b1_q8_on|b1_q4_off|b1_q4_on> [label]" >&2; exit 2 ;;
esac

log="$OUT/${TAG}_${ARM}_${RUN}.${REV}.log"
out="$OUT/${TAG}_${ARM}_${RUN}.${REV}.out"
: >"$log"; : >"$out"
{
    echo "=== $TAG $ARM/$RUN @ rev=$REV $(date -u +%FT%TZ) ==="
    echo "binary: $(md5sum ./llama-bench ./llama-cli ./test-backend-ops ./libggml-gaudi.so 2>/dev/null | tr '\n' ' ')"
    echo "env: GGML_GAUDI_BATCH_CLOSER_FUSED='${FUSED}'"
} >>"$log" 2>&1

rc=0
case "$ARM" in
    bench27_off|bench27_on)
        GGML_GAUDI_BATCH_CLOSER_FUSED="$FUSED" ./llama-bench -m "$M27" -p 512 -n 16,64,256 -r 3 -ngl 99 -lm dio >"$out" 2>>"$log" || rc=$? ;;
    pp512_off|pp512_on)
        GGML_GAUDI_BATCH_CLOSER_FUSED="$FUSED" ./llama-bench -m "$M27" -p 512 -n 16 -r 3 -ngl 99 -lm dio >"$out" 2>>"$log" || rc=$? ;;
    text27_off|text27_on)
        GGML_GAUDI_BATCH_CLOSER_FUSED="$FUSED" ./llama-cli -m "$M27" -c 512 -p France -n 64 --ignore-eos -ngl 99 --temp 0 -st -lm dio -v >"$out" 2>>"$log" || rc=$? ;;
    suite_off|suite_on)
        GGML_GAUDI_BATCH_CLOSER_FUSED="$FUSED" ./test-backend-ops -b GAUDI0 >"$out" 2>>"$log" || rc=$? ;;
    b1_q8_off|b1_q8_on)
        GGML_GAUDI_BATCH_CLOSER_FUSED="$FUSED" ./llama-bench -m "$M1BQ8" -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 -lm dio >"$out" 2>>"$log" || rc=$? ;;
    b1_q4_off|b1_q4_on)
        GGML_GAUDI_BATCH_CLOSER_FUSED="$FUSED" ./llama-bench -m "$M1BQ4" -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 -lm dio >"$out" 2>>"$log" || rc=$? ;;
esac

{
    echo "--- END $ARM/$RUN rc=$rc ---"
    grep -m1 "$ATTR" "$log" | sed 's/^/  attest: /' || echo "  !! no attestation"
    grep -o 'GGML_GAUDI_BATCH_CLOSER_FUSED=[^ ]*' "$log" | tail -1 | sed 's/^/  knob: /' || true
    grep -am1 'closer uses the fused wait+publish kernel\|CLOSER_FUSED ignored' "$log" | sed 's/^/  closer: /' || true
    grep -E 'L10 pass cache FINAL' "$log" | tail -1 | sed 's/^/  L10: /' || true
    echo "  --- stdout rows/stats ---"
    sed -E 's/\x1b\[[0-9;]*m//g' "$out" | grep -E '^\|.*(pp[0-9]+|tg[0-9]+)' | sed 's/^/     /' || true
    sed -E 's/\x1b\[[0-9;]*m//g' "$out" | grep -E 'tests passed|backends passed|FAIL' | tail -6 | sed 's/^/     /' || true
    case "$ARM" in
        text27_*)
            echo "  --- text $( [ "$FUSED" = 1 ] && echo on || echo off) ---"
            echo "     raw_stdout_bytes=$(wc -c < "$out")"
            ;;
    esac
    if grep -Eq "$FAULT_RE" "$log"; then echo "  !! DEVICE FAULT"; else echo "  faults: none in log"; fi
    if grep -aq 'host map failed' "$log"; then echo "  note: transient host map failure line present"; fi
    echo "build: $REV arm=$ARM/$RUN rc=$rc"
} | tee -a "$log"
exit $rc
