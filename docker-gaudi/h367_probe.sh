#!/bin/bash
# h367 Item 1: the -nkvo 1 SQZ packed-copy repeat. An exact copy of h347's `ab`
# arm minus the 2B determinism gate (no code changed since h347, so the gate is
# optional per the h367 plan) -- the smoke canary, the engagement diagnostic,
# then arms A and B back-to-back in ONE container.
#
# Question: the h347 shipped-regime pair was A 71.74 +- 1.34 / 8.93 +- 0.04 vs
# B 70.81 +- 1.69 / 8.79 +- 0.18 (tg16 -1.57 % with overlapping intervals).
# This is the repeat that pair could not afford. Pre-registered bar: negative,
# positive, or overlap-again (undecidable after two pairs -- no third pair).
#
# TRANSPORT (h347 paid for this): run_device.sh syncs only
# docker-compose-run.yml + run_in_container.sh + p1_race.sh out of docker-gaudi/,
# so this driver is NOT shipped by it. Copy it into build_gaudi/ first:
#   cp docker-gaudi/h367_probe.sh build_gaudi/h367_probe.sh
# Skipping this makes the submit exit 127 before any model load.
#
#   ab (default)  smoke -> engage -> A -> B   ONE container.
#   smoke | engage | A | B
#
#     smoke   gaudi-bringup smoke, the canary. rc != 0 aborts the round.
#     engage  gaudi-bringup copy_ab with the packed env at the production shape
#             (C=10240 S=1). NO model, NO timing claim: it must print
#             [COPY DESC] seam=ON arm=packed kernel=ggml_copy_packed_f32_sqz0probe
#             or the A/B is void (the arms would not differ in what they dispatch).
#     A       the opt-out arm: GGML_GAUDI_CPY_PACKED=0 (the literal "0"; the
#             default-on lambda reads it as OFF -- env_on would read it as ON).
#     B       the default arm: GGML_GAUDI_CPY_PACKED unset (absent = ON).
#
# Budget: ONE container, TWO 27B arms (two GGUF reads, four backend context
# initialisations: pp32 + tg16 per arm), -r 3, ONE engagement diagnostic, 0
# faults. No pp512, no tg128, no 2B arm, no third 27B arm. A followed by B is
# the h347 order. Stop at the first fault; never retry a wedged device.
set -u
cd /mnt/build_gaudi

ARM=${1:-ab}
case "$ARM" in
    ab|smoke|engage|A|B) ;;
    *)
        echo "usage: h367_probe.sh <ab|smoke|engage|A|B>"
        exit 2
        ;;
esac

REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
PK=ggml_copy_packed_f32_sqz0probe
MODEL=models/Qwen3.8-27B-q4.gguf
BENCH_OPTS="-m $MODEL -p 32 -n 16 -ngl 99 -nkvo 1 -r 3"
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
mkdir -p /mnt/run_logs/gaudi/device
LOG="/mnt/run_logs/gaudi/device/h367_${ARM}.${REV}.log"
exec > >(tee "$LOG") 2>&1

echo "=== h367 rev=$REV arm=$ARM: the packed copy default in the shipped regime -nkvo 1 (h347 repeat) ==="
echo "--- spent artifact (the body the default name selects) ---"
# the loader strips the ggml_ prefix: the ELF is copy_packed_f32_sqz0probe_gaudi2.o
ls -l "kernels/copy_packed_f32_sqz0probe_gaudi2.o" 2>&1
md5sum "kernels/copy_packed_f32_sqz0probe_gaudi2.o" 2>&1
cat "kernels/copy_packed_f32_sqz0probe_gaudi2.spill.txt" 2>&1
echo "--- model ---"
ls -l "$MODEL" 2>&1
echo "--- container-level copy knobs (compose whitelist; arms override per-process) ---"
env | grep -E '^GGML_GAUDI_CPY_' || echo "(none in the container env)"

run_smoke() {
    echo "=== h367 smoke (canary) ==="
    ./gaudi-bringup smoke
    local rc=$?
    echo "[h367] smoke rc=$rc"
    if [ "$rc" -ne 0 ]; then
        echo "[h367] smoke failed - not spending the arms"
        exit "$rc"
    fi
}

run_engage() {
    echo "=== h367 engagement: copy_ab, packed env, C=10240 S=1 (no model) ==="
    local eng=/tmp/h367_engage.txt
    env GGML_GAUDI_CPY_PACKED=1 \
        GGML_GAUDI_CPY_PACKED_KERNEL="$PK" \
        GAUDI_CPY_C=10240 GAUDI_CPY_S=1 GAUDI_CPY_ITERS=50 \
        ./gaudi-bringup copy_ab 2>&1 | tee "$eng"
    local rc=${PIPESTATUS[0]}
    echo "[h367] engage rc=$rc"
    if ! grep -qF "[COPY DESC] seam=ON arm=packed kernel=ggml_copy_packed_f32_sqz0probe" "$eng"; then
        echo "[h367] ENGAGEMENT LINE MISSING - the arms may not differ; A/B void, aborting before any 27B load"
        exit 3
    fi
    echo "[h367] ENGAGEMENT OK"
}

run_A() {
    echo "=== h367 arm A (opt-out, current-stride): GGML_GAUDI_CPY_PACKED=0 ==="
    date -u
    env GGML_GAUDI_CPY_PACKED=0 ./llama-bench $BENCH_OPTS
    echo "[h367] A rc=$?"
    date -u
}

run_B() {
    echo "=== h367 arm B (default, packed): GGML_GAUDI_CPY_PACKED unset ==="
    date -u
    env -u GGML_GAUDI_CPY_PACKED ./llama-bench $BENCH_OPTS
    echo "[h367] B rc=$?"
    date -u
}

case "$ARM" in
    ab)     run_smoke; run_engage; run_A; run_B ;;
    smoke)  run_smoke ;;
    engage) run_engage ;;
    A)      run_A ;;
    B)      run_B ;;
esac
