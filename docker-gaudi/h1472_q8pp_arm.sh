#!/bin/bash
# h1472 27B Q8 prefill host-cost arms (run inside the device container from
# /mnt/build_gaudi; rev 4e3d780f5e). Base env: LD_LIBRARY_PATH, LAUNCH=hlthunk,
# KERNEL_PATH, REQUIRE_DEVICE=1, REQUIRE_LUTS=1, LAUNCH_TIMING=1, BATCH=1;
# every inherited GGML_GAUDI_*/GAUDI_* knob is cleared first. No other knob.
#
# usage:
#   h1472_q8pp_arm.sh <1|5>
set -u
REP="${1:-}"
case "$REP" in 1|5) ;; *) echo "usage: $0 <1|5>" >&2; exit 2 ;; esac
TREE="${H1472_Q8PP_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
REV="$(head -n 1 h1473_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="$(head -n 1 h1471_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="h1472_unknown"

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

MODEL="$TREE/models/Qwen3.8-27B-q8.gguf"
[ -f "$MODEL" ] || { echo "model missing: $MODEL" >&2; exit 1; }

label="q8_r${REP}"
ARGS=(-p 512 -n 0 -r "$REP" -ngl 99 -nkvo 0 -lm dio -v)
cmdstr="./llama-bench -m $MODEL ${ARGS[*]}  (r=$REP)"

echo "=== h1472 q8pp $label @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
echo "binary_md5: $(md5sum ./llama-bench ./llama-cli ./test-backend-ops ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
echo "luts_md5: $(md5sum kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
echo "model: $MODEL"
echo "cmd: $cmdstr"
for _e in "${BASE[@]}"; do echo "  env $_e"; done
echo "--- BEGIN $label ---"
env "${BASE[@]}" ./llama-bench -m "$MODEL" "${ARGS[@]}" </dev/null
rc=$?
echo "--- END $label rc=$rc ---"
exit $rc
