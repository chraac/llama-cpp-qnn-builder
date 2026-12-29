#!/bin/bash
# h1472 Q8 strip chain A/B arms (run inside the device container from
# /mnt/build_gaudi; tree build_gaudi_h1472b, rev 6a96d952ca).
# Base env as h1472_q8pp (BATCH=1 + LAUNCH_TIMING=1); every inherited
# GGML_GAUDI_*/GAUDI_* knob is cleared first. GGML_GAUDI_Q8_KXN is not
# forwarded by compose, so it is set inline here on the env line for the
# off arms and left unset for auto/trace. trace adds GGML_GAUDI_CLAIM_TRACE=1;
# the mixed fixture adds GGML_GAUDI_WEIGHT_ON_DEVICE=1.
#
# usage:
#   h1472_q8kxn_arm.sh bench_off|text_off|bench_auto|text_auto|bench_trace
#   h1472_q8kxn_arm.sh q1b_bench_off|q1b_bench_auto|q1b_text_off|q1b_text_auto
#   h1472_q8kxn_arm.sh q27_tg64_off|q27_tg64_auto
#   h1472_q8kxn_arm.sh q27_pp1024_off|q27_pp1024_auto
#   h1472_q8kxn_arm.sh q8mixed_pp_off|q8mixed_pp_auto
set -u
STAGE="${1:-}"
case "$STAGE" in
    bench_off|text_off|bench_auto|text_auto|bench_trace|\
    q1b_bench_off|q1b_bench_auto|q1b_text_off|q1b_text_auto|\
    q27_tg64_off|q27_tg64_auto|q27_pp1024_off|q27_pp1024_auto|\
    q8mixed_pp_off|q8mixed_pp_auto|mme_prof_prod|mme_prof_twin|\
    hostbuft_bench_default|hostbuft_bench_0|hostbuft_text_default|hostbuft_text_0) ;;
    *) echo "usage: $0 <stage>" >&2; exit 2 ;;
esac
TREE="${H1472_Q8KXN_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
REV="$(head -n 1 h1472b_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="h1472_unknown"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1472_q8kxn"
mkdir -p "$OUT" || exit 1
PROF_DIR="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1472_mme_prof"
mkdir -p "$PROF_DIR" || exit 1

for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\|GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    unset "$_k"
done
unset GGML_SCHED_DEBUG

BASE=(
    "LD_LIBRARY_PATH=$TREE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "GGML_GAUDI_LAUNCH=hlthunk"
    "GGML_GAUDI_KERNEL_PATH=$TREE/kernels"
    "GGML_GAUDI_REQUIRE_DEVICE=1"
    "GGML_GAUDI_REQUIRE_LUTS=1"
    "GGML_GAUDI_LAUNCH_TIMING=1"
    "GGML_GAUDI_BATCH=1"
)
EXTRA_ENV=()
case "$STAGE" in
    bench_off|text_off|q1b_bench_off|q1b_text_off|q27_tg64_off|q27_pp1024_off|q8mixed_pp_off)
        EXTRA_ENV+=("GGML_GAUDI_Q8_KXN=0") ;;
    bench_auto|text_auto|q1b_bench_auto|q1b_text_auto|q27_tg64_auto|q27_pp1024_auto|q8mixed_pp_auto)
        ;;
    bench_trace) EXTRA_ENV+=("GGML_GAUDI_CLAIM_TRACE=1") ;;
    mme_prof_prod)
        EXTRA_ENV+=("GGML_GAUDI_PROFILE=$PROF_DIR/prof_prod.csv" "GGML_GAUDI_PERF_LOGGER=1" \
                    "GGML_GAUDI_PERF_LOGGER_FREQUENCY=1" "GGML_GAUDI_LPRE_SPLIT=$PROF_DIR/lpre_prod.csv" \
                    "GGML_GAUDI_OP_TRACE=1") ;;
    mme_prof_twin)
        EXTRA_ENV+=("GGML_GAUDI_PROFILE=$PROF_DIR/prof_twin.csv" "GGML_GAUDI_PERF_LOGGER=1" \
                    "GGML_GAUDI_PERF_LOGGER_FREQUENCY=1" "GGML_GAUDI_LPRE_SPLIT=$PROF_DIR/lpre_twin.csv" \
                    "GGML_GAUDI_OP_TRACE=1" "GGML_GAUDI_PASS_CACHE=0") ;;
    hostbuft_bench_0|hostbuft_text_0)
        EXTRA_ENV+=("GGML_GAUDI_HOST_BUFT=0") ;;
    hostbuft_bench_default|hostbuft_text_default)
        ;;
esac

PROMPT="The industrial revolution began in Great Britain during the eighteenth century with several important textile inventions"

case "$STAGE" in
    bench_off|text_off|bench_auto|text_auto|bench_trace|q27_tg64_off|q27_tg64_auto|q27_pp1024_off|q27_pp1024_auto|mme_prof_prod|mme_prof_twin|hostbuft_bench_default|hostbuft_bench_0|hostbuft_text_default|hostbuft_text_0)
        MODEL="$TREE/models/Qwen3.8-27B-q8.gguf" ;;
    q1b_bench_off|q1b_bench_auto|q1b_text_off|q1b_text_auto)
        MODEL="$TREE/models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf" ;;
    q8mixed_pp_off|q8mixed_pp_auto)
        MODEL="$TREE/../fixtures_h1405/h1405_qwen4_lossless_l0_23_f8_l24_39_q8.gguf"
        [ -f "$MODEL" ] || MODEL="/mnt/fixtures_h1405/h1405_qwen4_lossless_l0_23_f8_l24_39_q8.gguf"
        EXTRA_ENV+=("GGML_GAUDI_WEIGHT_ON_DEVICE=1") ;;
esac
[ -f "$MODEL" ] || { echo "model missing: $MODEL" >&2; exit 1; }
allenv=("${BASE[@]}" ${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"})

echo "=== h1472 q8kxn $STAGE @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
echo "binary_md5: $(md5sum ./llama-bench ./llama-cli ./test-backend-ops ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
echo "luts_md5: $(md5sum kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
echo "model: $MODEL"

case "$STAGE" in
    text_off|text_auto|q1b_text_off|q1b_text_auto|hostbuft_text_default|hostbuft_text_0)
        case "$STAGE" in
            text_off)               TFAM=text_off ;;
            text_auto)              TFAM=text_auto ;;
            q1b_text_off)           TFAM=text_1b_off ;;
            q1b_text_auto)          TFAM=text_1b_auto ;;
            hostbuft_text_default)  TFAM=text_hb_default ;;
            hostbuft_text_0)        TFAM=text_hb_0 ;;
        esac
        OUTF="$OUT/${TFAM}.stdout.txt"
        ERRF="$OUT/${TFAM}.stderr.txt"
        TEXTF="$OUT/${TFAM}.txt"
        echo "cmd: ./llama-cli -m $MODEL -c 512 -p \"$PROMPT\" -n 64 --temp 0 -ngl 99 -lm dio -st"
        for _e in "${allenv[@]}"; do echo "  env $_e"; done
        echo "--- BEGIN $STAGE ---"
        rm -f "$OUTF" "$ERRF" "$TEXTF"
        env "${allenv[@]}" ./llama-cli -m "$MODEL" -c 512 -p "$PROMPT" -n 64 --temp 0 \
            -ngl 99 -lm dio -st </dev/null >"$OUTF" 2>"$ERRF"
        rc=$?
        cat "$ERRF"
        echo "CLI_RUN tag=$STAGE rc=$rc"
        python3 -I - "$OUTF" "$TEXTF" <<'PY'
import sys
try:
    o = open(sys.argv[1], encoding="utf-8", errors="replace").read()
except OSError:
    o = ""
i = o.find("\n> ")
j = o.find("\n\n[ Prompt:")
resp = o[i + 3:j] if (i >= 0 and j > i) else o
open(sys.argv[2], "w", encoding="utf-8").write(resp)
PY
        if [ -f "$TEXTF" ]; then
            tbytes=$(wc -c < "$TEXTF" | tr -d ' ')
            tsha=$(sha256sum "$TEXTF" | awk '{print $1}')
        else
            tbytes=0
            tsha=missing
        fi
        if [ "$tbytes" -eq 0 ]; then
            tempty=yes
        else
            tempty=no
        fi
        echo "TEXT_FILE tag=$STAGE path=$TEXTF sha256=$tsha bytes=$tbytes empty=$tempty"
        echo "TEXT_FILES tag=$STAGE stdout=$OUTF stderr=$ERRF"
        echo "--- END $STAGE rc=$rc ---"
        exit $rc
        ;;
    *)
        case "$STAGE" in
            bench_off|bench_auto)         ARGS=(-p 512 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v) ;;
            bench_trace)                  ARGS=(-p 512 -n 0 -r 1 -ngl 99 -nkvo 0 -lm dio -v) ;;
            q1b_bench_off|q1b_bench_auto) ARGS=(-p 512 -n 0 -r 5 -ngl 99 -lm dio -v) ;;
            q27_tg64_off|q27_tg64_auto)   ARGS=(-p 512 -n 64 -r 3 -ngl 99 -nkvo 0 -lm dio -v) ;;
            q27_pp1024_off|q27_pp1024_auto) ARGS=(-p 1024 -n 0 -r 3 -ngl 99 -nkvo 0 -lm dio -v) ;;
            q8mixed_pp_off|q8mixed_pp_auto) ARGS=(-p 512 -n 0 -r 3 -ngl 99 -nkvo 0 -lm mmap -v) ;;
            mme_prof_prod|mme_prof_twin)  ARGS=(-p 512 -n 0 -r 1 -ngl 99 -nkvo 0 -lm dio -v) ;;
            hostbuft_bench_default|hostbuft_bench_0) ARGS=(-p 512 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v) ;;
        esac
        echo "cmd: ./llama-bench -m $MODEL ${ARGS[*]}"
        for _e in "${allenv[@]}"; do echo "  env $_e"; done
        echo "--- BEGIN $STAGE ---"
        env "${allenv[@]}" ./llama-bench -m "$MODEL" "${ARGS[@]}" </dev/null
        rc=$?
        echo "--- END $STAGE rc=$rc ---"
        exit $rc
        ;;
esac
