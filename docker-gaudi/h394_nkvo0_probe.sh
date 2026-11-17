#!/bin/bash
# h394 (orchestrator follow-up) -- the missing regime.
#
# h387's Q4_K_M tg16 cell (104.11) was measured with `-nkvo 0` and the claims
# on. The h394 bisect ran `-nkvo 1`, so its comparator (101.07) is a different
# regime and cannot attribute the +2.89 % move. This driver re-runs the same
# one-knob arms in h387's regime, so the exclusion is measured where the
# finding lives.
#
#   shipped | cpyoff | d4q4off     (one arm per invocation; or `all`)
#
# `-nkvo 0` makes the recurrent cache device-resident, so the claims must be on
# (h387_probe.sh's CLAIM_ENV). One 1B load per arm.
set -u
cd /mnt/build_gaudi || exit 1

REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
M_Q4KM=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
CLAIM_ENV="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1"
ARM=${1:-all}

attest() {
    if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$1"; then
        echo "  !! NO DEVICE ATTESTATION" >&2
        return 1
    fi
    if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
        echo "  !! RAN ON THE CPU MOCK" >&2
        return 1
    fi
    if grep -q '^alloc failed' "$1"; then
        echo "  !! DEVICE ALLOC FAILED" >&2
        return 1
    fi
    return 0
}

bench() { # $1 label, rest = extra env assignments
    label=$1; shift
    log="$OUT/h394nk0_${label}.${REV}.log"
    echo "=== cell $label (rev $REV, -nkvo 0, claims on) ==="
    # shellcheck disable=SC2086
    env $CLAIM_ENV "$@" ./llama-bench -m "$M_Q4KM" -p 32 -n 16 -ngl 99 \
        -nkvo 0 -lm dio -r 3 2>&1 | tee "$log"
    st=${PIPESTATUS[0]}
    attest "$log" || { echo "=== cell $label exit $st, NOT ATTESTED ==="; return 1; }
    echo "=== cell $label exit $st, attested ==="
    grep -E '^\|' "$log" || { echo "  !! NO TABLE ROWS" >&2; return 1; }
}

run_one() {
    case "$1" in
        shipped)  bench shipped ;;
        cpyoff)   bench cpyoff   GGML_GAUDI_CPY_PACKED=0 ;;
        d4q4off)  bench d4q4off  GGML_GAUDI_D4_Q4=0 ;;
        *) echo "usage: $0 shipped|cpyoff|d4q4off|all" >&2; return 2 ;;
    esac
}

if [ "$ARM" = "all" ]; then
    rc=0
    for a in shipped cpyoff d4q4off; do
        run_one "$a" || rc=1
    done
    exit $rc
fi
run_one "$ARM"
