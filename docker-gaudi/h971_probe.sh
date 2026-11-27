#!/bin/bash
# h971 — fuse SOFTPLUS(MUL_MAT(ssm_alpha)+dt_bias) * (-exp(A_log)) into the
# GEMV epilogue, so the 48 solo SOFTPLUS CPU islands lose their boundary and
# the trailing MUL loses its launch.
#
#   ab      : 27B -nkvo 1 tg128, A/B/A in one container (GEMV_SP empty / 1 / empty)
#             + the 64-token greedy text ON vs OFF (a coarse numeric oracle)
#   battery : the full op suite with the fusion armed
#
# Engagement proof: with the fusion on the per-token op count falls by 48 (the
# MUL launch) and the split count by 48 (the SOFTPLUS island); if either does
# not move, the hold did not fire and the arm is an OFF arm with extra steps.
set -u
[ -d /mnt/build_gaudi ] || { echo "h971: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h971.$REV.log"; : > "$LOG"
M=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM'

realdev() { grep -aq '\[gaudi-device\] hlthunk launcher: card' "$1" && ! grep -aq 'MOCK launcher' "$1"; }
gate() {
    realdev "$1" || { echo "  !! no card attestation ($1)" >&2; return 1; }
    if grep -Eq "$FAULT_RE" "$1"; then echo "  !! FAULT ($1)" >&2; grep -Em2 "$FAULT_RE" "$1" >&2; return 1; fi
    return 0
}

case "${1:-ab}" in
ab)
    echo "== h971 ab: 27B -nkvo 1 tg128 A/B/A, GEMV_SP empty / 1 / empty ==" | tee -a "$LOG"
    ./gaudi-bringup smoke > "$OUT/h971_smoke.$REV.log" 2>&1
    grep -aqE 'card: HL2' "$OUT/h971_smoke.$REV.log" || { echo "  !! smoke" | tee -a "$LOG"; exit 2; }
    bench() { # tag, GEMV_SP value
        local tag="$1" val="$2"
        local log="$OUT/h971_${tag}.$REV.log" err="$OUT/h971_${tag}.$REV.err"
        env GGML_GAUDI_GEMV_SP="$val" GGML_SCHED_DEBUG=2 GGML_GAUDI_LAUNCH_TIMING=1 \
            ./llama-bench -m "$M" -p 0 -n 128 -ngl 99 -nkvo 1 -r 1 > "$log" 2> "$err"
        echo "  [$tag] rc=$?" | tee -a "$LOG"
        gate "$err" || return 1
        grep -a "tg128" "$log" | tail -1 | sed "s/^/   $tag  /" | tee -a "$LOG"
        grep -a "sched_reserve: graph" "$err" | tail -1 | sed 's/^sched_reserve: /   /' | tee -a "$LOG"
        grep -a "L10 pass cache v2" "$err" | tail -1 | sed 's/^/   /' | tee -a "$LOG"
    }
    bench a1_off "" || exit 1
    bench b1_on  1  || exit 1
    bench c1_off "" || exit 1

    cli() { # tag, GEMV_SP value
        local tag="$1" val="$2"
        local log="$OUT/h971_${tag}.$REV.log" err="$OUT/h971_${tag}.$REV.err"
        env GGML_GAUDI_GEMV_SP="$val" ./llama-cli -m "$M" -c 512 \
            -p "Once upon a time there was a machine that could" -n 64 --ignore-eos \
            -ngl 99 -nkvo --temp 0 -st > "$log" 2> "$err" < /dev/null
        gate "$err" || return 1
        local sha
        sha=$(tr -d '\r' < "$log" | sed -E 's/\x1b\[[0-9;]*m//g' \
            | sed -n "/^> Once upon a time/,\$p" | grep -v '^\[ Prompt' | sha256sum | cut -c1-16)
        echo "  [cli $tag] sha $sha bytes $(tr -d '\r' < "$log" | sed -E 's/\x1b\[[0-9;]*m//g' \
            | sed -n "/^> Once upon a time/,\$p" | grep -v '^\[ Prompt' | wc -c)" | tee -a "$LOG"
    }
    cli t_off "" || exit 1
    cli t_on  1  || exit 1
    ;;
det)
    # is the fused path deterministic? two ON runs and two OFF runs, same prompt.
    echo "== h971 det: 64-token greedy text, OFF OFF ON ON ==" | tee -a "$LOG"
    cliq() { # tag, GEMV_SP value
        local tag="$1" val="$2"
        local log="$OUT/h971_${tag}.$REV.log" err="$OUT/h971_${tag}.$REV.err"
        env GGML_GAUDI_GEMV_SP="$val" ./llama-cli -m "$M" -c 512             -p "Once upon a time there was a machine that could" -n 64 --ignore-eos             -ngl 99 -nkvo --temp 0 -st > "$log" 2> "$err" < /dev/null
        gate "$err" || return 1
        local sha
        sha=$(tr -d '
' < "$log" | sed -E 's/\[[0-9;]*m//g'             | sed -n "/^> Once upon a time/,\$p" | grep -v '^\[ Prompt' | sha256sum | cut -c1-16)
        echo "  [det $tag] sha $sha" | tee -a "$LOG"
    }
    cliq d1_off "" || exit 1
    cliq d2_off "" || exit 1
    cliq d3_on  1  || exit 1
    cliq d4_on  1  || exit 1
    ;;
numeric)
    # the tolerance rung: record the chain with GEMV_SP off, verify with it on.
    echo "== h971 numeric: bias-softplus-scale, record OFF / verify ON ==" | tee -a "$LOG"
    BIN=./test-gaudi-exact-device
    [ -x "$BIN" ] || { echo "  !! $BIN missing" | tee -a "$LOG"; exit 1; }
    env GAUDI_EXACT_DUMP="$OUT/h971_dump.bin" GAUDI_EXACT_PHASE=record GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_GEMV_SP=         "$BIN" --gtest_filter=GaudiExactDevice.BiasSoftplusScale         > "$OUT/h971_num_rec.$REV.log" 2> "$OUT/h971_num_rec.$REV.err"
    gate "$OUT/h971_num_rec.$REV.err" || exit 1
    grep -aE '\[exact\]|^\[  PASSED|^\[  FAILED' "$OUT/h971_num_rec.$REV.log" | sed 's/^/   rec  /' | tee -a "$LOG"
    grep -a "L10 pass cache v2" "$OUT/h971_num_rec.$REV.err" | tail -1 | sed 's/^/   rec  /' | tee -a "$LOG"
    env GAUDI_EXACT_DUMP="$OUT/h971_dump.bin" GAUDI_EXACT_PHASE=verify GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_GEMV_SP=1         "$BIN" --gtest_filter=GaudiExactDevice.BiasSoftplusScale         > "$OUT/h971_num_ver.$REV.log" 2> "$OUT/h971_num_ver.$REV.err"
    gate "$OUT/h971_num_ver.$REV.err" || exit 1
    grep -aE '\[exact\]|^\[  PASSED|^\[  FAILED' "$OUT/h971_num_ver.$REV.log" | sed 's/^/   ver  /' | tee -a "$LOG"
    grep -a "L10 pass cache v2" "$OUT/h971_num_ver.$REV.err" | tail -1 | sed 's/^/   ver  /' | tee -a "$LOG"
    ;;
battery)
    echo "== h971 battery: full op suite, GEMV_SP=1 ==" | tee -a "$LOG"
    env GGML_GAUDI_GEMV_SP=1 ./test-backend-ops test -b GAUDI0 \
        > "$OUT/h971_battery.$REV.log" 2>&1
    gate "$OUT/h971_battery.$REV.log" || exit 1
    grep -aE "[0-9]+/[0-9]+ tests passed" "$OUT/h971_battery.$REV.log" | tail -1 | sed 's/^/   /' | tee -a "$LOG"
    ;;
*) echo "h971: arm must be ab | battery" >&2; exit 2 ;;
esac

echo "[h971] done" | tee -a "$LOG"
