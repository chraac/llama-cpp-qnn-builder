#!/bin/bash
# Model-level blanket strip at n=4..6 diagnostic on 27B Q8:
# Q8_KXN=0 (off) vs Q8_KXN=1 (forced strip for all n_tok>1) at -p 4,5,6, 2 passes (off,strip,strip,off x2).
set -u
cd /mnt/build_gaudi || exit 1
OUT=/mnt/run_logs/gaudi/h1492pp456
mkdir -p "$OUT" || exit 1
SUM="$OUT/summary.tsv"; : > "$SUM"
echo "LIB_MD5 $(md5sum ./libggml-gaudi.so)" >> "$SUM"
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\|GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do unset "$_k"; done
BASE=(LD_LIBRARY_PATH=/mnt/build_gaudi:/usr/local/lib GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_REQUIRE_DEVICE=1 GGML_GAUDI_REQUIRE_LUTS=1 GGML_GAUDI_BATCH=1 GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_CLAIM_TRACE=1)
BAD=0
run1() { # pass role
    local P=$1 R=$2 knob=0
    [ "$R" = strip ] && knob=1
    local tag="p${P}_$R"
    local LOG="$OUT/$tag.log"
    timeout 900 env "${BASE[@]}" GGML_GAUDI_Q8_KXN=$knob ./llama-bench -m models/Qwen3.8-27B-q8.gguf -p 4,5,6 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v </dev/null > "$LOG" 2>&1
    local rc=$?
    local rows
    rows=$(grep -aE '\|[[:space:]]*pp[456][[:space:]]*\|' "$LOG" | tail -3 || true)
    local q8_eng
    q8_eng=$(grep -ac 'mme-mulmat seam: Q8 strip ENGAGED' "$LOG" || true)
    printf 'PPROW\t%s\t%s\t%s\tq8_eng=%s\t%s\n' "$P" "$R" "$rc" "$q8_eng" "$(printf '%s' "$rows" | tr '\t\n' '  ')" >> "$SUM"
    echo "PP_RUN_DONE tag=$tag rc=$rc rows=$(printf '%s\n' "$rows" | grep -c . || true)" >> "$SUM"
    if [ "$rc" != 0 ] || [ "$(printf '%s\n' "$rows" | grep -c . || true)" != 3 ]; then BAD=$((BAD+1)); fi
}
run1 1 off; run1 1 strip; run1 1 strip; run1 1 off
run1 2 off; run1 2 strip; run1 2 strip; run1 2 off
echo "PP_DONE bad=$BAD" >> "$SUM"
[ "$BAD" = 0 ] && exit 0 || exit 1
