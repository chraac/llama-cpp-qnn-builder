#!/bin/bash
# h1373 task 1 -- 27B/1B product proof for C1 flipped to DEFAULT ON
# (GGML_GAUDI_BATCH_CLOSER_FUSED unset/empty = ON, literal "0" = OFF).
# One arm per invocation, inside the device container at /mnt/build_gaudi.
# Same recipe as h1372_c1_product.sh; the flagless arm sets NO value (the
# compose default is an empty string, env_not_zero reads it as ON) and the
# control arm sets the literal 0.
#
#   ./h1373_c1default_product.sh <arm> [run-label]
#     bench27_flagless|bench27_off   llama-bench 27B -p 512 -n 16,64,256 -r 3
#     pp512_flagless|pp512_off       llama-bench 27B -p 512 -n 16 -r 3
#     text27_flagless|text27_off     llama-cli 27B -c 512 -p France -n 64 greedy (-v)
#     suite_flagless|suite_off       test-backend-ops -b GAUDI0
#     b1_q8_flagless|b1_q8_off       llama-bench 1B Q8_0 -p 32 -n 16 -r 2 -nkvo 1
#     b1_q4_flagless|b1_q4_off       llama-bench 1B Q4_K_M -p 32 -n 16 -r 2 -nkvo 1
set -u
[ -d /mnt/build_gaudi ] || { echo "h1373_c1default_product: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/phase4n_c1default"; mkdir -p "$OUT" || exit 1
M27=models/Qwen3.8-27B-q4.gguf
M1BQ8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1BQ4=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
ARM="${1:-}"
RUN="${2:-p1}"
TAG=h1373c1d
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault'

MODE=""
case "$ARM" in
    *_flagless) MODE="flagless" ;;
    *_off)      MODE="off" ;;
    *) echo "usage: $0 <bench27|pp512|text27|suite|b1_q8|b1_q4>_{flagless|off} [label]" >&2; exit 2 ;;
esac

# The flagless arm must carry no value at all: compose forwards unset host
# knobs as an empty string, and the task's proof is the unset/empty default.
# Refuse to run if the caller leaked a non-empty value into the container.
if [ "$MODE" = "flagless" ]; then
    if [ -n "${GGML_GAUDI_BATCH_CLOSER_FUSED:-}" ]; then
        echo "h1373_c1default_product: flagless arm but GGML_GAUDI_BATCH_CLOSER_FUSED='${GGML_GAUDI_BATCH_CLOSER_FUSED}' is set" >&2
        exit 2
    fi
fi
if [ -n "${GGML_GAUDI_BATCH_CLOSER_SKIP_1Q:-}" ]; then
    echo "h1373_c1default_product: task 1 proof must run with SKIP_1Q off, but it is set" >&2
    exit 2
fi

log="$OUT/${TAG}_${ARM}_${RUN}.${REV}.log"
out="$OUT/${TAG}_${ARM}_${RUN}.${REV}.out"
: >"$log"; : >"$out"
{
    echo "=== $TAG $ARM/$RUN @ rev=$REV $(date -u +%FT%TZ) ==="
    echo "binary: $(md5sum ./llama-bench ./llama-cli ./test-backend-ops ./libggml-gaudi.so 2>/dev/null | tr '\n' ' ')"
    echo "env: GGML_GAUDI_BATCH_CLOSER_FUSED='${GGML_GAUDI_BATCH_CLOSER_FUSED-<unset>}' (mode=$MODE) GGML_GAUDI_BATCH_CLOSER_SKIP_1Q='${GGML_GAUDI_BATCH_CLOSER_SKIP_1Q-<unset>}'"
} >>"$log" 2>&1

run_cmd() {
    if [ "$MODE" = "off" ]; then
        env GGML_GAUDI_BATCH_CLOSER_FUSED=0 "$@"
    else
        "$@"
    fi
}

rc=0
case "$ARM" in
    bench27_flagless|bench27_off)
        run_cmd ./llama-bench -m "$M27" -p 512 -n 16,64,256 -r 3 -ngl 99 -lm dio >"$out" 2>>"$log" || rc=$? ;;
    pp512_flagless|pp512_off)
        run_cmd ./llama-bench -m "$M27" -p 512 -n 16 -r 3 -ngl 99 -lm dio >"$out" 2>>"$log" || rc=$? ;;
    text27_flagless|text27_off)
        run_cmd ./llama-cli -m "$M27" -c 512 -p France -n 64 --ignore-eos -ngl 99 --temp 0 -st -lm dio -v >"$out" 2>>"$log" || rc=$? ;;
    suite_flagless|suite_off)
        run_cmd ./test-backend-ops -b GAUDI0 >"$out" 2>>"$log" || rc=$? ;;
    b1_q8_flagless|b1_q8_off)
        run_cmd ./llama-bench -m "$M1BQ8" -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 -lm dio >"$out" 2>>"$log" || rc=$? ;;
    b1_q4_flagless|b1_q4_off)
        run_cmd ./llama-bench -m "$M1BQ4" -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 -lm dio >"$out" 2>>"$log" || rc=$? ;;
esac

{
    echo "--- END $ARM/$RUN rc=$rc ---"
    grep -m1 "$ATTR" "$log" | sed 's/^/  attest: /' || echo "  !! no attestation"
    grep -o 'GGML_GAUDI_BATCH_CLOSER_FUSED=[^ ]*' "$log" | tail -1 | sed 's/^/  fused knob: /' || true
    grep -o 'GGML_GAUDI_BATCH_CLOSER_SKIP_1Q=[^ ]*' "$log" | tail -1 | sed 's/^/  skip1q knob: /' || true
    grep -a 'L10 census' "$log" | tail -1 | sed 's/^/  L10 census: /' || true
    grep -E 'L10 pass cache FINAL' "$log" | tail -1 | sed 's/^/  L10: /' || true
    echo "  --- stdout rows/stats ---"
    sed -E 's/\x1b\[[0-9;]*m//g' "$out" | grep -E '^\|.*(pp[0-9]+|tg[0-9]+)' | sed 's/^/     /' || true
    sed -E 's/\x1b\[[0-9;]*m//g' "$out" | grep -E 'tests passed|backends passed|FAIL' | tail -6 | sed 's/^/     /' || true
    case "$ARM" in
        text27_*)
            echo "  --- text $MODE ---"
            echo "     raw_stdout_bytes=$(wc -c < "$out")"
            ;;
    esac
    if grep -Eq "$FAULT_RE" "$log"; then echo "  !! DEVICE FAULT"; else echo "  faults: none in log"; fi
    if grep -aq 'host map failed' "$log"; then echo "  note: transient host map failure line present"; fi
    echo "build: $REV arm=$ARM/$RUN rc=$rc"
} | tee -a "$log"
exit $rc
