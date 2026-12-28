#!/bin/bash
# h1471 prefill host-cost arms (run inside the device container from
# /mnt/build_gaudi; tree build_gaudi_h1471, rev in h1471_rev.txt).
# Base env as the h1470 model test plus GGML_GAUDI_LAUNCH_TIMING=1; every
# inherited GGML_GAUDI_*/GAUDI_* knob is cleared first.  No other feature knob
# is set.  mixed adds GGML_GAUDI_WEIGHT_ON_DEVICE=1 as the model-test arm does.
#
# usage:
#   h1471_pp_arm.sh q27   <1|5>
#   h1471_pp_arm.sh mixed <1|5>
#   h1471_pp_arm.sh q1b   <1|5>
set -u
FIXTURE="${1:-}"
REP="${2:-}"
case "$FIXTURE" in q27|mixed|q1b) ;; *) echo "usage: $0 q27|mixed|q1b <1|5>" >&2; exit 2 ;; esac
case "$REP" in 1|5) ;; *) echo "usage: $0 q27|mixed|q1b <1|5>" >&2; exit 2 ;; esac
TREE="${H1471_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
REV="$(head -n 1 h1471_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="h1471_unknown"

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
)
EXTRA_ENV=()
ARGS=(-p 512 -n 0 -r "$REP" -ngl 99)

case "$FIXTURE" in
    q27)
        MODEL="$TREE/models/Qwen3.8-27B-q4.gguf"
        [ -f "$MODEL" ] || MODEL="$TREE/../models/Qwen3.8-27B-q4.gguf"
        ARGS+=(-nkvo 0 -lm dio -v)
        ;;
    mixed)
        MODEL="$TREE/../fixtures_h1405/h1405_qwen4_lossless_l0_23_f8_l24_39_q8.gguf"
        [ -f "$MODEL" ] || MODEL="/mnt/fixtures_h1405/h1405_qwen4_lossless_l0_23_f8_l24_39_q8.gguf"
        EXTRA_ENV=("GGML_GAUDI_WEIGHT_ON_DEVICE=1")
        ARGS+=(-nkvo 0 -lm mmap -v)
        ;;
    q1b)
        MODEL="$TREE/models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf"
        [ -f "$MODEL" ] || MODEL="$TREE/../models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf"
        ARGS+=(-lm dio -v)
        ;;
esac
[ -f "$MODEL" ] || { echo "model missing: $MODEL" >&2; exit 1; }

label="${FIXTURE}_r${REP}"
cmdstr="./llama-bench -m $MODEL ${ARGS[*]}  (fixture=$FIXTURE r=$REP)"
allenv=("${BASE[@]}" ${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"})

echo "=== h1471 hostcost $label @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
echo "binary_md5: $(md5sum ./llama-bench ./llama-cli ./test-backend-ops ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
echo "luts_md5: $(md5sum kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
echo "model: $MODEL"
echo "cmd: $cmdstr"
for _e in "${allenv[@]}"; do echo "  env $_e"; done
echo "--- BEGIN $label ---"
env "${allenv[@]}" ./llama-bench -m "$MODEL" "${ARGS[@]}" </dev/null
rc=$?
echo "--- END $label rc=$rc ---"
exit $rc
