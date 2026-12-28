#!/bin/bash
# h1470 port-branch device gate arms (run inside the device container from
# /mnt/build_gaudi; tree build_gaudi_h1470, rev in h1470_rev.txt).
# Base env as the h1470 clean model test; NO feature knob is set (the stage
# cache default is ON unless GGML_GAUDI_RESTAGE_SKIP=0).
#
# usage:
#   h1470_port_arm.sh bench1b <tag>
#   h1470_port_arm.sh text1b  <tag>
#   h1470_port_arm.sh rate    <tag>
set -u
MODE="${1:-}"
TAG="${2:-1}"
TREE="${H1470_PORT_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
REV="$(head -n 1 h1470_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="h1470_unknown"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1470_port"
mkdir -p "$OUT" || exit 1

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
)

PROMPT="The industrial revolution began in Great Britain during the eighteenth century with several important textile inventions"
CUR_MODEL=""

hdr() { # <label> <cmdstr> <env...>
    local label=$1 cmdstr=$2
    shift 2
    echo "=== h1470 port $label @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
    echo "binary_md5: $(md5sum ./llama-bench ./llama-cli ./test-backend-ops ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
    echo "luts_md5: $(md5sum kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
    echo "model: $CUR_MODEL"
    echo "cmd: $cmdstr"
    local e
    for e in "$@"; do echo "  env $e"; done
    echo "--- BEGIN $label ---"
}

run_bench() { # <label> <model> <cmdstr> <args...>
    local label=$1 model=$2 cmdstr=$3
    shift 3
    [ -f "$model" ] || { echo "model missing: $model" >&2; exit 1; }
    CUR_MODEL="$model"
    hdr "$label" "$cmdstr" "${BASE[@]}"
    env "${BASE[@]}" ./llama-bench -m "$model" "$@" </dev/null
    local rc=$?
    echo "--- END $label rc=$rc ---"
    exit $rc
}

case "$MODE" in
    bench1b)
        MODEL="$TREE/models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf"
        [ -f "$MODEL" ] || MODEL="$TREE/../models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf"
        run_bench "bench1b_${TAG}" "$MODEL" \
            "./llama-bench -m $MODEL -p 512 -n 256 -r 3 -ngl 99 -lm dio -v  (tag=$TAG)" \
            -p 512 -n 256 -r 3 -ngl 99 -lm dio -v
        ;;
    rate)
        MODEL="$TREE/models/Qwen3.8-27B-q4.gguf"
        [ -f "$MODEL" ] || MODEL="$TREE/../models/Qwen3.8-27B-q4.gguf"
        run_bench "rate_${TAG}" "$MODEL" \
            "./llama-bench -m $MODEL -p 512 -n 256 -r 3 -ngl 99 -nkvo 0 -lm dio -v  (tag=$TAG)" \
            -p 512 -n 256 -r 3 -ngl 99 -nkvo 0 -lm dio -v
        ;;
    text1b)
        MODEL="$TREE/models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf"
        [ -f "$MODEL" ] || MODEL="$TREE/../models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf"
        [ -f "$MODEL" ] || { echo "model missing: $MODEL" >&2; exit 1; }
        CUR_MODEL="$MODEL"
        label="text1b_${TAG}"
        OUTF="$OUT/text_1b_${TAG}.stdout.txt"
        ERRF="$OUT/text_1b_${TAG}.stderr.txt"
        TEXTF="$OUT/text_1b_${TAG}.txt"
        cmdstr="./llama-cli -m $MODEL -c 512 -p \"$PROMPT\" -n 64 --temp 0 -ngl 99 -lm dio -st  (tag=$TAG)"
        hdr "$label" "$cmdstr" "${BASE[@]}"
        rm -f "$OUTF" "$ERRF" "$TEXTF"
        env "${BASE[@]}" ./llama-cli -m "$MODEL" -c 512 -p "$PROMPT" -n 64 --temp 0 \
            -ngl 99 -lm dio -st </dev/null >"$OUTF" 2>"$ERRF"
        rc=$?
        cat "$ERRF"
        echo "CLI_RUN tag=$label rc=$rc"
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
        echo "TEXT_FILE tag=$label path=$TEXTF sha256=$tsha bytes=$tbytes empty=$tempty"
        echo "TEXT_FILES tag=$label stdout=$OUTF stderr=$ERRF"
        echo "--- END $label rc=$rc ---"
        exit $rc
        ;;
    *)
        echo "usage: $0 bench1b <tag> | text1b <tag> | rate <tag>" >&2
        exit 2
        ;;
esac
