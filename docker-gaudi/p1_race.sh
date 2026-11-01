#!/bin/bash
# P1 race probe: run the same greedy generation N times and hash the text.
# Every run must print the same hash; a difference is a nondeterminism bug.
# Config comes from the environment (GGML_GAUDI_ATTN / GGML_GAUDI_BATCH / ...).
#
# An EMPTY generation is a failure, not a hash: a model-load or launch error
# produces no text, sha256("") is the constant e3b0c442..., and every run then
# agrees -- the gate reports "8/8 deterministic" having computed nothing. This
# script refuses to hash an empty run for that reason (seen 2026-10-30, when the
# card stopped accepting large allocations and every run came back e3b0c442).
#
# Canonical copy: docker-gaudi/p1_race.sh (tracked). run_device.sh syncs it to
# /mnt/build_gaudi/p1_race.sh on the card host, which is what the handover's
# invocation path refers to; running it locally from build_gaudi/ works too.
cd /mnt/build_gaudi 2>/dev/null || cd "$(dirname "$0")" || exit 1
M=${P1_MODEL:-models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf}
N=${P1_RUNS:-8}
TOK=${P1_TOK:-64}

# The determinism gate must also prove the *hardware*: the mock launcher
# CPU-computes to the same text, so 8/8 identical says nothing about the Gaudi2.
# Unless the caller is deliberately on the stub (GGML_GAUDI_FAKE), a missing
# device aborts the run (GGML_GAUDI_REQUIRE_DEVICE) and the attestation below
# fails the gate.
if [ -z "${GGML_GAUDI_FAKE:-}" ]; then
    export GGML_GAUDI_REQUIRE_DEVICE=1
fi
P1_RAW=${P1_RAW:-/tmp/p1_race_raw.$$.log}

# generation text only: drop the perf summary, timings and blank lines
gen() {
    ./llama-cli -m "$M" -p France -n "$TOK" -ngl 99 --temp 0 -st "$@" 2>&1 |
        tee "$P1_RAW" |
        sed -n '/^> France$/,/^Exiting/p' |
        grep -v -E 't/s|llama_perf|^[[:space:]]*$|^Exiting|^> France'
}

attest() { # raw llama-cli log -> the Gaudi2 really ran it
    local rc=0
    if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$1"; then
        echo "  !! NO DEVICE ATTESTATION (no hlthunk launcher line)" >&2; rc=1
    fi
    if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
        echo "  !! RAN ON THE CPU MOCK -- not a Gaudi2 run" >&2; rc=1
    fi
    return $rc
}

echo "=== config: ATTN=${GGML_GAUDI_ATTN:-0} BATCH=${GGML_GAUDI_BATCH:-default} SPLITK=${GGML_GAUDI_SPLITK:-default} args=$* ==="
first=''
distinct=0
for i in $(seq 1 "$N"); do
    txt=$(gen "$@")
    if [ -z "$txt" ]; then
        echo "run $i: EMPTY GENERATION -- refusing to hash it" >&2
        echo "determinism: FAIL (no text; see the load/launch errors above)" >&2
        exit 1
    fi
    attest "$P1_RAW" || { echo "determinism: FAIL (not on the Gaudi2)" >&2; exit 1; }
    h=$(printf '%s' "$txt" | sha256sum | cut -c1-16)
    echo "run $i: $h"
    if [ -z "$first" ]; then
        first=$h
        distinct=1
        echo "--- run 1 text ---"
        printf '%s\n' "$txt"
        echo "--- end ---"
    elif [ "$h" != "$first" ]; then
        distinct=$((distinct + 1))
    fi
done
if [ "$distinct" = 1 ]; then
    echo "determinism: OK ($N/$N = $first)"
else
    echo "determinism: FAIL ($distinct distinct hashes across $N runs)" >&2
    exit 1
fi
