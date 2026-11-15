#!/bin/bash
# h323: the blk128-weights prefill tile, SAME-BINARY A/B.
#
#   arm A: GGML_GAUDI_Q4_TOK_KERNEL= (empty) -> the shipped natural-plane
#          csplit tile (gemv_q4_0_lanes_tok_zw4_csplit).
#   arm B: GGML_GAUDI_Q4_TOK_KERNEL=gemv_q4_0_lanes_tok_blk128probe -> the
#          blk128 weight plane + acc16 x2 + the `_bc` 4-byte activation view.
#
# Both arms run pp32 and pp512 in one llama-bench (2 model loads total) and one
# MUL_MAT correctness pass. H323_TEXT=1 adds the p1_race text gate (1B only:
# the 27B's two-load budget is the A/B itself).
set -u
cd /mnt/build_gaudi

M=${H323_MODEL:?set H323_MODEL to a gguf basename under models/}
PROBE=gemv_q4_0_lanes_tok_blk128probe

cp ./test-backend-ops /tmp/test-backend-ops && chmod +x /tmp/test-backend-ops

echo "=== h323 [$M] arm A: shipped natural-plane tile (pp32/pp512) ==="
env GGML_GAUDI_Q4_TOK_KERNEL= ./llama-bench -m "models/$M" -p 32 -p 512 -n 0 -ngl 99 -nkvo 1 -r 2 -lm dio
echo "[h323] armA bench rc=$?"

echo "=== h323 [$M] MUL_MAT, shipped ==="
env GGML_GAUDI_Q4_TOK_KERNEL= /tmp/test-backend-ops test -b GAUDI0 -o MUL_MAT 2>&1 | tail -4
echo "[h323] armA mulmat rc=${PIPESTATUS[0]}"

echo "=== h323 [$M] arm B: blk128 prefill probe (pp32/pp512) ==="
env GGML_GAUDI_Q4_TOK_KERNEL=$PROBE ./llama-bench -m "models/$M" -p 32 -p 512 -n 0 -ngl 99 -nkvo 1 -r 2 -lm dio
echo "[h323] armB bench rc=$?"

echo "=== h323 [$M] MUL_MAT, probe ==="
env GGML_GAUDI_Q4_TOK_KERNEL=$PROBE /tmp/test-backend-ops test -b GAUDI0 -o MUL_MAT 2>&1 | tail -4
echo "[h323] armB mulmat rc=${PIPESTATUS[0]}"

if [ "${H323_TEXT:-0}" -eq 1 ]; then
    echo "=== h323 [$M] text, shipped ==="
    env GGML_GAUDI_Q4_TOK_KERNEL= P1_MODEL="models/$M" P1_RUNS=4 P1_TOK=32 ./p1_race.sh -c 512 2>&1 | tail -4
    echo "=== h323 [$M] text, probe ==="
    env GGML_GAUDI_Q4_TOK_KERNEL=$PROBE P1_MODEL="models/$M" P1_RUNS=4 P1_TOK=32 ./p1_race.sh -c 512 2>&1 | tail -4
fi

echo "=== h323 [$M] done ==="
