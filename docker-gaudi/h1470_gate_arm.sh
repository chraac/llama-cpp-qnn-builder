#!/bin/bash
# h1470 stage-cache gate arms (run inside the device container from
# /mnt/build_gaudi, lane tree build_gaudi_h1461m; rev in h1461_rev.txt).
# Base env as in the h1470 clean model test; each configuration adds its own
# GGML_GAUDI_* knobs:
#   A: GGML_GAUDI_BATCH=0                                  (per-op, cache off)
#   B: GGML_GAUDI_BATCH=0 GGML_GAUDI_RESTAGE_SKIP=1        (per-op, stage cache on)
#   C: GGML_GAUDI_BATCH=0 GGML_GAUDI_RESTAGE_SKIP=1 GGML_GAUDI_BUILD_SKIP=1
#   D: (no extra env)                                      (default batch, cache off)
#   E: GGML_GAUDI_RESTAGE_SKIP=1                           (default batch, stage cache on)
#
# usage:
#   h1470_gate_arm.sh bench <A|B|C|D|E>
#   h1470_gate_arm.sh text  <A|B|C|D|E>
set -u
MODE="${1:-}"
CFG="${2:-}"
TREE="${H1470_GATE_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
REV="$(head -n 1 h1461_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="h1470_unknown"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1470_gate"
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
CFG_ENV=()
case "$CFG" in
    A) CFG_ENV=("GGML_GAUDI_BATCH=0") ;;
    B) CFG_ENV=("GGML_GAUDI_BATCH=0" "GGML_GAUDI_RESTAGE_SKIP=1") ;;
    C) CFG_ENV=("GGML_GAUDI_BATCH=0" "GGML_GAUDI_RESTAGE_SKIP=1" "GGML_GAUDI_BUILD_SKIP=1") ;;
    D) CFG_ENV=() ;;
    E) CFG_ENV=("GGML_GAUDI_RESTAGE_SKIP=1") ;;
    *) echo "usage: $0 bench|text <A|B|C|D|E>" >&2; exit 2 ;;
esac

MODEL="$TREE/models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf"
PROMPT="The industrial revolution began in Great Britain during the eighteenth century with several important textile inventions"
CUR_MODEL="$MODEL"

hdr() { # <label> <cmdstr> <env...>
    local label=$1 cmdstr=$2
    shift 2
    echo "=== h1470 gate $CFG $label @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
    echo "binary_md5: $(md5sum ./llama-bench ./llama-cli ./test-backend-ops ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
    echo "luts_md5: $(md5sum kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
    echo "model: $CUR_MODEL"
    echo "cmd: $cmdstr"
    local e
    for e in "$@"; do echo "  env $e"; done
    echo "--- BEGIN $label ---"
}

[ -f "$MODEL" ] || { echo "model missing: $MODEL" >&2; exit 1; }
allenv=("${BASE[@]}" ${CFG_ENV[@]+"${CFG_ENV[@]}"})

case "$MODE" in
    bench)
        label="bench_${CFG}"
        cmdstr="./llama-bench -m $MODEL -p 512 -n 256 -r 3 -ngl 99 -lm dio -v  (cfg=$CFG)"
        hdr "$label" "$cmdstr" "${allenv[@]}"
        env "${allenv[@]}" ./llama-bench -m "$MODEL" -p 512 -n 256 -r 3 -ngl 99 -lm dio -v </dev/null
        rc=$?
        echo "--- END $label rc=$rc ---"
        exit $rc
        ;;
    text)
        label="text_${CFG}"
        OUTF="$OUT/text_${CFG}.stdout.txt"
        ERRF="$OUT/text_${CFG}.stderr.txt"
        TEXTF="$OUT/text_${CFG}.txt"
        cmdstr="./llama-cli -m $MODEL -c 512 -p \"$PROMPT\" -n 64 --temp 0 -ngl 99 -lm dio -st  (cfg=$CFG)"
        hdr "$label" "$cmdstr" "${allenv[@]}"
        rm -f "$OUTF" "$ERRF" "$TEXTF"
        env "${allenv[@]}" ./llama-cli -m "$MODEL" -c 512 -p "$PROMPT" -n 64 --temp 0 \
            -ngl 99 -lm dio -st </dev/null >"$OUTF" 2>"$ERRF"
        rc=$?
        cat "$ERRF"
        echo "CLI_RUN tag=$label cfg=$CFG rc=$rc"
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
        echo "TEXT_FILE cfg=$CFG path=$TEXTF sha256=$tsha bytes=$tbytes empty=$tempty"
        echo "TEXT_FILES cfg=$CFG stdout=$OUTF stderr=$ERRF"
        echo "--- END $label rc=$rc ---"
        exit $rc
        ;;
    *)
        echo "usage: $0 bench|text <A|B|C|D|E>" >&2
        exit 2
        ;;
esac
