#!/bin/bash
# h329: the packed conv-state copy in the real path. Run inside the device
# container (cd /mnt/build_gaudi).
#
#   op    Item 1: copy_ab at the 27B shape (C=10240, S=1), the counter-0 probe
#         ELF against the shipped packed body, same binary, one invocation
#         (copy_ab builds and times both arms itself).
#   e2e   Item 2: qwen3.5-2b, -nkvo 0, packed ON (probe ELF by name) vs OFF,
#         pp32/pp512 and tg16, with the launch-timing engagement line.
#   det   Item 2 gate: p1_race.sh 8 runs on the same model, non-empty hash.
#
# Two premises were corrected before this driver was written (plans commit
# a12d022): the 1B benchmark model is Llama-3.2, which has no SSM and no delta
# net, so the packed copy can never engage there; and llama-bench's -nkvo is
# numeric, where every claim arm in this project is -nkvo 0. The ON arm must
# select the counter-0 ELF by name -- the shipped ggml_copy_packed_f32 is the
# dead-store body h325 proved wrong, and would look faster for doing nothing.
#
# smoke is the canary: stop if it is not rc=0. A wedge is fatal.
set -u
cd /mnt/build_gaudi

ARM=${1:-}
case "$ARM" in
    op|e2e|det) ;;
    *)
        echo "usage: h329_probe.sh <op|e2e|det>"
        exit 2
        ;;
esac

PK_KERNEL=ggml_copy_packed_f32_sqz0probe
M2B=models/qwen3.5-2b-bf16-q4.gguf
M27=models/Qwen3.8-27B-q4.gguf

echo "=== h329: smoke (canary) ==="
./gaudi-bringup smoke
rc=$?
echo "[h329] smoke rc=$rc"
if [ "$rc" -ne 0 ]; then
    echo "[h329] smoke failed - not spending the arm"
    exit "$rc"
fi

case "$ARM" in
op)
    echo "=== h329 op: copy_ab C=10240 S=1, probe ELF + shipped control ==="
    env GGML_GAUDI_CPY_PACKED=1 \
        GGML_GAUDI_CPY_PACKED_KERNEL="$PK_KERNEL" \
        GAUDI_CPY_C=10240 GAUDI_CPY_S=1 GAUDI_CPY_ITERS=50 \
        ./gaudi-bringup copy_ab
    echo "[h329] op rc=$?"
    ;;
e2e)
    echo "=== h329 e2e: qwen3.5-2b -nkvo 0, packed ON (probe ELF) ==="
    env GGML_GAUDI_CPY_PACKED=1 \
        GGML_GAUDI_CPY_PACKED_KERNEL="$PK_KERNEL" \
        GGML_GAUDI_LAUNCH_TIMING=1 \
        ./llama-bench -m "$M2B" -p 32,512 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio
    echo "[h329] e2e(on) rc=$?"
    echo "=== h329 e2e: packed OFF (shipped current-stride copy) ==="
    env GGML_GAUDI_LAUNCH_TIMING=1 \
        ./llama-bench -m "$M2B" -p 32,512 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio
    echo "[h329] e2e(off) rc=$?"
    echo "[h329] engagement: the ON arm's GGML_GAUDI_LAUNCH_TIMING output must name $PK_KERNEL; the OFF arm must not"
    ;;
det)
    echo "=== h329 det: p1_race 8 runs, qwen3.5-2b, packed ON (probe ELF) ==="
    env GGML_GAUDI_CPY_PACKED=1 \
        GGML_GAUDI_CPY_PACKED_KERNEL="$PK_KERNEL" \
        P1_MODEL="$M2B" P1_RUNS=8 P1_TOK=32 ./p1_race.sh
    echo "[h329] det rc=$?"
    ;;
esac
