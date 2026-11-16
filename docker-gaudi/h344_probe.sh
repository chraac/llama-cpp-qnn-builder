#!/bin/bash
# h344 Item 1: the SQZ packed copy END TO END on the 27B under -nkvo 0.
# Run inside the device container (cd /mnt/build_gaudi); the build rev is
# whatever build_rev.txt carries (must be the h344 candidate commit).
#
#   ab  (default) smoke -> engagement -> arm A -> arm B, ONE container.
#
#     smoke       gaudi-bringup smoke, the canary. rc != 0 aborts the round.
#     engagement  gaudi-bringup copy_ab with arm B's env at the production shape
#                 (C=10240/S=1, 122 880 B = 30720 f32, items 640). NO model.
#                 It prints the descriptor the packed arm launches:
#                   [COPY DESC] seam=ON arm=packed kernel=...space={640,1,1}
#                 and is the only code path that emits that line: the backend's
#                 production copy has no per-dispatch print, and llama-bench
#                 suppresses GGML_LOG_INFO (llama_null_log_callback), so a
#                 bench log alone cannot carry the engagement proof.
#     arm A       the control: GGML_GAUDI_CPY_PACKED= (EMPTY assignment --
#                 env_on treats empty as OFF; "=0" would be ON).
#     arm B       the candidate: GGML_GAUDI_CPY_PACKED=1 +
#                 GGML_GAUDI_CPY_PACKED_KERNEL=ggml_copy_packed_f32_sqz0probe.
#
# Both arms: ./llama-bench -m models/Qwen3.8-27B-q4.gguf -p 32 -n 16 -ngl 99
#            -nkvo 0 -r 2 -lm dio
# Budget: ONE container, TWO 27B loads, no third arm, no text run. smoke +
# the engagement diagnostic use no model. Stop at the first fault; never
# retry a wedged device.
set -u
cd /mnt/build_gaudi

ARM=${1:-ab}
case "$ARM" in
    ab|A|B|engage) ;;
    *)
        echo "usage: h344_probe.sh <ab|A|B|engage>"
        exit 2
        ;;
esac

REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
PK=ggml_copy_packed_f32_sqz0probe
MODEL=models/Qwen3.8-27B-q4.gguf
BENCH_OPTS="-m $MODEL -p 32 -n 16 -ngl 99 -nkvo 0 -r 2 -lm dio"
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
mkdir -p /mnt/run_logs/gaudi/device
exec > >(tee "/mnt/run_logs/gaudi/device/h344_${ARM}.log") 2>&1

echo "=== h344 rev=$REV arm=$ARM: the packed-copy candidate e2e A/B (-nkvo 0) ==="
echo "--- spent artifact (informational; engagement is proven by [COPY DESC]) ---"
ls -l kernels/copy_packed_f32_sqz0probe_gaudi2.o
md5sum kernels/copy_packed_f32_sqz0probe_gaudi2.o
cat kernels/copy_packed_f32_sqz0probe_gaudi2.spill.txt
echo "--- container-level copy knobs (the compose whitelist delivered them; the arms override per-process) ---"
env | grep -E '^GGML_GAUDI_CPY_' || echo "(none in the container env)"

echo "=== h344 smoke (canary) ==="
./gaudi-bringup smoke
rc=$?
echo "[h344] smoke rc=$rc"
if [ "$rc" -ne 0 ]; then
    echo "[h344] smoke failed - not spending the arms"
    exit "$rc"
fi

run_engage() {
    echo "=== h344 engagement: copy_ab diagnostic, arm B env, C=10240 S=1 (no model) ==="
    env GGML_GAUDI_CPY_PACKED=1 \
        GGML_GAUDI_CPY_PACKED_KERNEL="$PK" \
        GAUDI_CPY_C=10240 GAUDI_CPY_S=1 GAUDI_CPY_ITERS=50 \
        ./gaudi-bringup copy_ab
    echo "[h344] engage rc=$?"
}

run_A() {
    echo "=== h344 arm A (control, current-stride): GGML_GAUDI_CPY_PACKED= (empty) ==="
    date -u
    env GGML_GAUDI_CPY_PACKED= ./llama-bench $BENCH_OPTS
    echo "[h344] A rc=$?"
    date -u
}

run_B() {
    echo "=== h344 arm B (candidate, packed): GGML_GAUDI_CPY_PACKED=1 kernel=$PK ==="
    date -u
    env GGML_GAUDI_CPY_PACKED=1 \
        GGML_GAUDI_CPY_PACKED_KERNEL="$PK" \
        ./llama-bench $BENCH_OPTS
    echo "[h344] B rc=$?"
    date -u
}

case "$ARM" in
ab)     run_engage; run_A; run_B ;;
engage) run_engage ;;
A)      run_A ;;
B)      run_B ;;
esac
