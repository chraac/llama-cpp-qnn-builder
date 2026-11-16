#!/bin/bash
# h347 Item 1/2: the SQZ packed conv copy as the DEFAULT, priced in the SHIPPED
# regime (-nkvo 1) plus a GDN determinism gate.
#
# Run inside the device container (cd /mnt/build_gaudi); build_rev.txt must be
# the h347 flip commit (the knob + the default kernel name are one commit).
#
# TRANSPORT (h347 paid for this): run_device.sh syncs only
# docker-compose-run.yml + run_in_container.sh + p1_race.sh out of docker-gaudi/,
# so this driver is NOT shipped by it. Copy it into build_gaudi/ first:
#   cp docker-gaudi/h347_probe.sh build_gaudi/h347_probe.sh
# (build_gaudi/ is what the sync ships; the copy is gitignored). Skipping this
# makes the submit exit 127 before any model load.
#
#   ab (default)  smoke -> engage -> det -> A -> B   ONE container.
#   smoke | engage | det | A | B
#
#     smoke   gaudi-bringup smoke, the canary. rc != 0 aborts the round.
#     engage  gaudi-bringup copy_ab with the packed env at the production shape
#             (C=10240 S=1, 640 items). NO model, NO timing claim: it prints
#             [COPY DESC] seam=ON arm=packed kernel=ggml_copy_packed_f32_sqz0probe
#             and is the engagement proof (a bench log cannot carry one, h344).
#             It launches the body the backend now dispatches BY DEFAULT; the
#             rung has its own kernel-name default, so it is set explicitly.
#     det     the determinism gate with the flip ON (the default) on a GDN Q4
#             model: 8/8 identical AND non-empty. If it is red, ONE opt-out
#             control run (GGML_GAUDI_CPY_PACKED=0) attributes the failure.
#     A       the opt-out arm: GGML_GAUDI_CPY_PACKED=0 (the literal "0"; the
#             default-on lambda reads it as OFF, env_on would read it as ON).
#     B       the default arm: GGML_GAUDI_CPY_PACKED unset (absent = ON).
#
# Ordering: det runs BEFORE the two 27B loads because it is the cheap gate that
# can kill the round (8 x 64 tokens on the 2B) — a red determinism result must
# not cost two 27B loads.
#
# Budget: ONE container, TWO 27B loads (arms A/B, -r 3), <= 8 cheap 2B runs,
# <= 2 extra submits (the engagement diagnostic). No third 27B arm. Stop at the
# first fault; never retry a wedged device.
set -u
cd /mnt/build_gaudi

ARM=${1:-ab}
case "$ARM" in
    ab|smoke|engage|det|A|B) ;;
    *)
        echo "usage: h347_probe.sh <ab|smoke|engage|det|A|B>"
        exit 2
        ;;
esac

REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
PK=ggml_copy_packed_f32_sqz0probe
MODEL=models/Qwen3.8-27B-q4.gguf
GDN=models/qwen3.5-2b-bf16-q4.gguf
BENCH_OPTS="-m $MODEL -p 32 -n 16 -ngl 99 -nkvo 1 -r 3"
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
mkdir -p /mnt/run_logs/gaudi/device
exec > >(tee "/mnt/run_logs/gaudi/device/h347_${ARM}.log") 2>&1

echo "=== h347 rev=$REV arm=$ARM: the packed copy as the default, shipped regime -nkvo 1 ==="
echo "--- spent artifact (the body the default name now selects) ---"
# the loader strips the ggml_ prefix: the ELF is copy_packed_f32_sqz0probe_gaudi2.o
ls -l "kernels/copy_packed_f32_sqz0probe_gaudi2.o" 2>&1
md5sum "kernels/copy_packed_f32_sqz0probe_gaudi2.o" 2>&1
cat "kernels/copy_packed_f32_sqz0probe_gaudi2.spill.txt" 2>&1
echo "--- models ---"
ls -l "$MODEL" "$GDN" 2>&1
echo "--- container-level copy knobs (compose whitelist; arms override per-process) ---"
env | grep -E '^GGML_GAUDI_CPY_' || echo "(none in the container env)"

run_smoke() {
    echo "=== h347 smoke (canary) ==="
    ./gaudi-bringup smoke
    local rc=$?
    echo "[h347] smoke rc=$rc"
    if [ "$rc" -ne 0 ]; then
        echo "[h347] smoke failed - not spending the arms"
        exit "$rc"
    fi
}

run_engage() {
    echo "=== h347 engagement: copy_ab, packed env, C=10240 S=1 (no model) ==="
    env GGML_GAUDI_CPY_PACKED=1 \
        GGML_GAUDI_CPY_PACKED_KERNEL="$PK" \
        GAUDI_CPY_C=10240 GAUDI_CPY_S=1 GAUDI_CPY_ITERS=50 \
        ./gaudi-bringup copy_ab
    echo "[h347] engage rc=$?"
}

run_det() {
    echo "=== h347 determinism (flip ON, the default): P1_MODEL=$GDN ==="
    P1_MODEL="$GDN" ./p1_race.sh
    local rc=$?
    echo "[h347] det rc=$rc"
    if [ "$rc" -ne 0 ]; then
        echo "=== h347 determinism CONTROL (opt-out): GGML_GAUDI_CPY_PACKED=0 ==="
        env GGML_GAUDI_CPY_PACKED=0 P1_MODEL="$GDN" ./p1_race.sh
        echo "[h347] detctl rc=$?"
    fi
}

run_A() {
    echo "=== h347 arm A (opt-out, current-stride): GGML_GAUDI_CPY_PACKED=0 ==="
    date -u
    env GGML_GAUDI_CPY_PACKED=0 ./llama-bench $BENCH_OPTS
    echo "[h347] A rc=$?"
    date -u
}

run_B() {
    echo "=== h347 arm B (default, packed): GGML_GAUDI_CPY_PACKED unset ==="
    date -u
    env -u GGML_GAUDI_CPY_PACKED ./llama-bench $BENCH_OPTS
    echo "[h347] B rc=$?"
    date -u
}

case "$ARM" in
    ab)     run_smoke; run_engage; run_det; run_A; run_B ;;
    smoke)  run_smoke ;;
    engage) run_engage ;;
    det)    run_det ;;
    A)      run_A ;;
    B)      run_B ;;
esac
