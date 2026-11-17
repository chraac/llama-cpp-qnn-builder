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
SELF="$(pwd)/$(basename "$0")"
M=${P1_MODEL:-models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf}
N=${P1_RUNS:-8}
TOK=${P1_TOK:-64}

# The recipe's flags (h463 item 0). h448's determinism gate could not run on
# its own candidate because this driver never set them: the candidate recipe is
# `-nkvo 0` + claims ON, the shipped control `-nkvo 1` + claims OFF. The knob is
# a llama-cli bool (`-kvo` positive, `-nkvo` negated), so P1_NKVO=0 forwards
# `-kvo` and P1_NKVO=1 forwards `-nkvo`; the config line reports the numeric
# value the recipes state. Defaults keep the old invocation (no kv flag was
# passed, claims inherited from the caller).
P1_NKVO=${P1_NKVO:-0}
case "$P1_NKVO" in
    0) P1_KV_FLAG=-kvo ;;
    1) P1_KV_FLAG=-nkvo ;;
    *) echo "p1_race: P1_NKVO must be 0 (KV offload on) or 1 (off), got '$P1_NKVO'" >&2; exit 2 ;;
esac
if [ -n "${P1_CLAIM_EXTRA:-}" ]; then export GGML_GAUDI_CLAIM_EXTRA="$P1_CLAIM_EXTRA"; fi
if [ -n "${P1_CLAIM_DELTA:-}" ]; then export GGML_GAUDI_CLAIM_DELTA="$P1_CLAIM_DELTA"; fi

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
p1_cmd() { # the ONE place the llama-cli argv is built (the self-test captures it)
    "${P1_LLAMA_CLI:-./llama-cli}" -m "$M" -p France -n "$TOK" -ngl 99 --temp 0 "$P1_KV_FLAG" -st "$@"
}
gen() {
    p1_cmd "$@" 2>&1 |
        tee "$P1_RAW" |
        sed -n '/^> France$/,/^Exiting/p' |
        grep -v -E 't/s|llama_perf|^[[:space:]]*$|^Exiting|^> France'
}

config_line() {
    echo "=== config: ATTN=${GGML_GAUDI_ATTN:-0} BATCH=${GGML_GAUDI_BATCH:-default} SPLITK=${GGML_GAUDI_SPLITK:-default} NKVO=${P1_NKVO} CLAIM_EXTRA=${GGML_GAUDI_CLAIM_EXTRA:-off} CLAIM_DELTA=${GGML_GAUDI_CLAIM_DELTA:-off} args=$* ==="
}

# --selftest (card-free, no model load): a fake llama-cli on PATH records the
# argv and the claims env, prints a parseable generation + attestation line.
# Asserts the recipe flags reach the command and the config line, then plants
# the defect -- a copy with the kv forwarding token removed MUST lose the flag.
# If it does not, the check cannot see a dropped flag and the gate must fail.
selftest() {
    local tmp ok=0
    tmp=$(mktemp -d 2>/dev/null) || { echo "  FAIL    selftest: mktemp failed" >&2; return 2; }
    mkdir -p "$tmp/bin"
    cat > "$tmp/bin/llama-cli" <<'SH'
#!/bin/bash
printf '%s\n' "$@" >> "${P1_ARGV_CAPTURE:?}"
printf '%s|%s\n' "${GGML_GAUDI_CLAIM_EXTRA-}" "${GGML_GAUDI_CLAIM_DELTA-}" >> "${P1_ENV_CAPTURE:?}"
echo '[gaudi-device] hlthunk launcher: card'
printf '> France\nselftest text\nExiting\n'
SH
    chmod +x "$tmp/bin/llama-cli"

    run_arm() { # tag script nkvo claims
        : > "$tmp/args.$1"; : > "$tmp/env.$1"
        P1_ARGV_CAPTURE="$tmp/args.$1" P1_ENV_CAPTURE="$tmp/env.$1" \
        P1_MODEL=selftest.gguf P1_RUNS=2 P1_TOK=4 P1_RAW="$tmp/raw.$1" \
        P1_NKVO="$3" P1_CLAIM_EXTRA="${4:-}" P1_CLAIM_DELTA="${4:-}" \
        P1_LLAMA_CLI="$tmp/bin/llama-cli" \
        bash "$2" > "$tmp/log.$1" 2>&1
        return $?
    }

    run_arm kv0 "$SELF" 0 "" && grep -qx -- '-kvo' "$tmp/args.kv0" \
        && ! grep -qx -- '-nkvo' "$tmp/args.kv0" \
        && grep -q 'NKVO=0' "$tmp/log.kv0" \
        && echo "  OK      P1_NKVO=0 forwards -kvo and prints NKVO=0" \
        || { echo "  FAIL    P1_NKVO=0 did not forward -kvo / print NKVO=0"; ok=1; }

    run_arm kv1 "$SELF" 1 "" && grep -qx -- '-nkvo' "$tmp/args.kv1" \
        && grep -q 'NKVO=1' "$tmp/log.kv1" \
        && echo "  OK      P1_NKVO=1 forwards -nkvo and prints NKVO=1" \
        || { echo "  FAIL    P1_NKVO=1 did not forward -nkvo / print NKVO=1"; ok=1; }

    run_arm claim "$SELF" 0 1 && grep -qx '1|1' "$tmp/env.claim" \
        && grep -q 'CLAIM_EXTRA=1 CLAIM_DELTA=1' "$tmp/log.claim" \
        && echo "  OK      P1_CLAIM_EXTRA/DELTA=1 reach the process and the config line" \
        || { echo "  FAIL    the claims knobs did not reach the process"; ok=1; }

    # planted defect: drop the forwarded kv token from p1_cmd in a throwaway copy
    sed 's/ "\$P1_KV_FLAG"//' "$SELF" > "$tmp/p1_planted.sh"
    if run_arm drop "$tmp/p1_planted.sh" 1 "" && ! grep -qx -- '-nkvo' "$tmp/args.drop"; then
        echo "  OK      removing the kv forwarding drops -nkvo (planted defect bites)"
    else
        echo "  FAIL    the planted removal still forwarded -nkvo -- the check is vacuous"
        ok=1
    fi

    rm -rf "$tmp"
    if [ "$ok" -ne 0 ]; then
        echo "SELFTEST FAIL: the determinism driver does not prove its flags"
        return 1
    fi
    echo "SELFTEST OK: the recipe flags are forwarded and a dropped one is caught"
    return 0
}

if [ "${1:-}" = --selftest ]; then
    selftest
    exit $?
fi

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

config_line "$@"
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
