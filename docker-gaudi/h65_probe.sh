#!/bin/bash
# h65 · card probe for the S26 fence carrier, item 1 (deferred-split-index CS
# split). One arm per invocation; the attempt tag is part of every log name
# because same-rev names overwrite.
#
#   ./run_device.sh --host <h> -- ./h65_probe.sh <arm> <attempt-tag>
#
# Arms:
#   text1b  1B Q8_0, both claim envs, device KV: default vs ORDER_FENCE=1.
#           Both compact and h54 extractions must be non-empty and identical.
#           (round baseline: compact 39661e80 len 42)
#   poll    ORDER_FENCE=1 + POLL=50 on a 4-token run: the [s26-poll] rows must
#           show the producer's SOB at its last partition AND the fence moving.
#   f24     ORDER_FENCE=1, 24 tokens: exit 0 and no "CS ... not completed".
#
# ORDER_FENCE_ARM=spec is inert since item 0 (the spec form is the only
# packing) but is passed anyway so the invocation matches the plan text.
# ORDER_FENCE is NEVER set to 0: env_on() treats "0" as ON; the default arm
# leaves it unset.

cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
mkdir -p /mnt/run_logs/gaudi

M8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf

ARM=${1:-}
ATT=${2:-a1}
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)

echo "=== h65 arm=$ARM attempt=$ATT rev=$REV ==="
echo "  launch: GGML_GAUDI_LAUNCH=${GGML_GAUDI_LAUNCH:-<unset>}"
echo "  fence : GGML_GAUDI_ORDER_FENCE=${GGML_GAUDI_ORDER_FENCE:-<unset>} poll=${GGML_GAUDI_ORDER_FENCE_POLL:-<unset>}"

if [ ! -x ./p1_race.sh ]; then
    echo "FAIL: ./p1_race.sh is missing in $(pwd)"
    exit 2
fi

# text extraction, same two conventions as h61 (never hash an empty side)
_arm() { # _arm <tag> ; env is the caller's
    local tag=$1
    shift
    local raw out
    raw=/mnt/run_logs/gaudi/h65_raw_${tag}_${ATT}.log
    out=/mnt/run_logs/gaudi/h65_${tag}_${ATT}.log
    echo "=== ARM ${tag}: model=$M8 args=-c 512 $*"
    P1_MODEL=$M8 P1_RAW=$raw P1_RUNS=1 P1_TOK=8 ./p1_race.sh -c 512 "$@" 2>&1 | tee "$out"
    local rc=${PIPESTATUS[0]}

    local txt sha len
    txt=$(sed -n '/^> France$/,/^Exiting/p' "$raw" |
        grep -v -E 't/s|llama_perf|^[[:space:]]*$|^Exiting|^> France')
    if [ -z "$txt" ]; then
        echo "=== ARM ${tag} rc=${rc} FAIL: empty extraction -- refusing to hash (e3b0c442 trap)"
        ARM_SHA=""
        return 1
    fi
    sha=$(printf '%s' "$txt" | sha256sum | cut -d' ' -f1)
    len=${#txt}

    local tmp54 sha54 len54
    tmp54=/tmp/h65_${tag}_${ATT}_h54.txt
    sed -n '/^> France$/,/^\[ Prompt:/p' "$raw" | sed '1d;$d' | sed '1{/^$/d}' > "$tmp54"
    sha54=$(sha256sum "$tmp54" | cut -d' ' -f1)
    len54=$(wc -c < "$tmp54")
    if [ "$len54" -eq 0 ]; then
        echo "=== ARM ${tag} rc=${rc} FAIL: empty h54 extraction -- refusing to hash"
        ARM_SHA=""
        return 1
    fi
    printf '=== ARM %s rc=%d\n' "$tag" "$rc"
    printf '    compact_sha256=%s compact_len=%d\n' "$sha" "$len"
    printf '    h54_sha256=%s h54_len=%d\n' "$sha54" "$len54"
    ARM_SHA=$sha
    ARM_SHA54=$sha54
    if [ "$rc" -ne 0 ]; then
        echo "    FAIL: p1_race rc=$rc"
        return 1
    fi
}

case "$ARM" in
    text1b)
        # the round's baseline env: both claims, device-resident KV (no -nkvo)
        export GGML_GAUDI_CLAIM_EXTRA=1
        export GGML_GAUDI_CLAIM_DELTA=1
        unset GGML_GAUDI_ORDER_FENCE
        _arm 1b_q8_default || exit 1
        dsha=$ARM_SHA
        dsha54=$ARM_SHA54
        export GGML_GAUDI_ORDER_FENCE=1
        export GGML_GAUDI_ORDER_FENCE_ARM=spec
        export GGML_GAUDI_LAUNCH_TIMING=1
        unset GGML_GAUDI_ORDER_FENCE_POLL
        _arm 1b_q8_fence || exit 1
        fsha=$ARM_SHA
        fsha54=$ARM_SHA54
        echo "=== PAIR text1b default=$dsha/$dsha54 fence=$fsha/$fsha54"
        if [ -z "$dsha" ] || [ -z "$fsha" ] || [ -z "$dsha54" ] || [ -z "$fsha54" ]; then
            echo "=== PAIR FAIL: an empty side cannot be compared"
            exit 1
        fi
        if [ "$dsha" != "$fsha" ] || [ "$dsha54" != "$fsha54" ]; then
            echo "=== PAIR FAIL: default and fence texts differ"
            exit 1
        fi
        echo "=== PAIR OK: default and fence texts are identical"
        ;;
    fence_tr)
        # DIAGNOSTIC of the failing text1b fence sub-arm: same env, plus the
        # chunk-level CS trace (print-only; no behaviour change). Identifies
        # which range holds which queues when the pass wedges.
        export GGML_GAUDI_CLAIM_EXTRA=1
        export GGML_GAUDI_CLAIM_DELTA=1
        export GGML_GAUDI_ORDER_FENCE=1
        export GGML_GAUDI_ORDER_FENCE_ARM=spec
        export GGML_GAUDI_LAUNCH_TIMING=1
        export GGML_GAUDI_CS_TRACE=1
        export GGML_GAUDI_BATCH_TRACE=1
        unset GGML_GAUDI_ORDER_FENCE_POLL
        raw=/mnt/run_logs/gaudi/h65_fence_tr_raw_${ATT}.log
        out=/mnt/run_logs/gaudi/h65_fence_tr_${ATT}.log
        echo "=== FENCE_TR: -c 512, cs-trace on"
        ./llama-cli -m "$M8" -p France -n 8 -ngl 99 --temp 0 -st 2>&1 | tee "$raw" | tail -200 | tee "$out"
        rc=${PIPESTATUS[0]}
        echo "=== FENCE_TR rc=$rc"
        grep -c '^\[cs-trace\] submit_group' "$raw"
        grep -E 'batch: CS|not completed|cs-trace|batch pass:' "$raw" | head -60
        [ "$rc" -eq 0 ] || echo "=== FENCE_TR FAIL: rc=$rc"
        ;;
    poll)
        export GGML_GAUDI_CLAIM_EXTRA=1
        export GGML_GAUDI_CLAIM_DELTA=1
        export GGML_GAUDI_ORDER_FENCE=1
        export GGML_GAUDI_ORDER_FENCE_ARM=spec
        export GGML_GAUDI_ORDER_FENCE_POLL=50
        export GGML_GAUDI_LAUNCH_TIMING=1
        raw=/mnt/run_logs/gaudi/h65_poll_${ATT}.log
        echo "=== POLL: --temp 0 -n 4, poll every 50 ms"
        ./llama-cli -m "$M8" -p France -n 4 -ngl 99 --temp 0 -st 2>&1 | tee "$raw"
        rc=${PIPESTATUS[0]}
        echo "=== POLL rc=$rc cfg=$(grep -c '^\[s26-cfg\]' "$raw") poll_rows=$(grep -c '^\[s26-poll' "$raw")"
        grep -E '^\[s26-cfg\]|^\[s26-poll|^\[gaudi-timing\] --- S26' "$raw" | head -80
        grep -q '\[gaudi-device\] hlthunk launcher: card' "$raw" || { echo "=== POLL FAIL: no device attestation"; exit 1; }
        [ "$rc" -eq 0 ] || { echo "=== POLL FAIL: rc=$rc"; exit 1; }
        ;;
    f24)
        export GGML_GAUDI_CLAIM_EXTRA=1
        export GGML_GAUDI_CLAIM_DELTA=1
        export GGML_GAUDI_ORDER_FENCE=1
        export GGML_GAUDI_ORDER_FENCE_ARM=spec
        unset GGML_GAUDI_ORDER_FENCE_POLL
        export GGML_GAUDI_LAUNCH_TIMING=1
        raw=/mnt/run_logs/gaudi/h65_raw_f24_${ATT}.log
        out=/mnt/run_logs/gaudi/h65_f24_${ATT}.log
        echo "=== F24: P1_RUNS=1 P1_TOK=24"
        P1_MODEL=$M8 P1_RAW=$raw P1_RUNS=1 P1_TOK=24 ./p1_race.sh -c 512 2>&1 | tee "$out"
        rc=${PIPESTATUS[0]}
        echo "=== F24 rc=$rc timeouts=$(grep -c 'not completed' "$out")"
        grep -E '^\[s26-cfg\]|not completed|determinism:|^run 1:' "$out" | head -20
        grep -E '^\[gaudi-timing\] --- S26' "$raw" | tail -2
        [ "$rc" -eq 0 ] || { echo "=== F24 FAIL: rc=$rc"; exit 1; }
        if grep -q 'not completed' "$out"; then
            echo "=== F24 FAIL: a CS did not complete"
            exit 1
        fi
        ;;
    '')
        echo "usage: ./h65_probe.sh {text1b|poll|f24} [attempt-tag]"
        exit 2
        ;;
    *)
        echo "FAIL: unknown arm '$ARM' (expected text1b|poll|f24)"
        exit 2
        ;;
esac

echo "=== h65 arm=$ARM attempt=$ATT DONE rev=$REV ==="
