#!/bin/bash
# h49 probe -- item 1: the same-container FlashAttention prefill A/B with the
# CPU tower (claim off) as the comparator, plus the 1B `-nkvo 0` FA anchor,
# the MUL_MAT op gate, the 1B determinism gate and the 1B e2e regression row.
#
# ITEM 0 IS CLOSED: the 27B cannot run `-nkvo 0` (unclaimed CONCAT/SSM_CONV,
# opt-in SCALE/CPY), so D8-at-256 stays off. NO 27B arm runs here.
#
#   attest     the hlthunk launcher line + rev, forbid the mock (1B, no A/B)
#   prefill1b  1B Q8_0 pp32/128/512 -n 16, ATTN_PREFILL empty (CPU tower) vs =1
#   prefill3b  3B Q4_0  pp32/128/512 -n 16, same A/B
#   anchor1b   1B Q8_0 -nkvo 0 tg16/tg32, FA default vs GGML_GAUDI_ATTN=0 (off)
#   gate       test-backend-ops MUL_MAT correctness (target 532/532, 2/2)
#   det1b      1B Q8_0 determinism, 8 runs x 64 tok, hash must be stable
#   e2e1b      1B Q8_0 pp32/tg16 regression row
#
# Knob semantics, source-verified in ggml-gaudi.cpp:
#   GGML_GAUDI_ATTN_PREFILL uses env_on(): "0" is ON, so the OFF arm is an
#     EMPTY assignment (never =0).
#   GGML_GAUDI_ATTN is NOT env_on(): ggml-gaudi.cpp:1209 opts out only on the
#     literal "0", so EMPTY means DEFAULT (FA on). The OFF arm here is =0.
#
# run_device.sh splits the -- command on ';', '|' and '&&': multi-step logic
# lives here, never in a one-liner. Logs are prefixed h49_ (same-name overwrite).
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GGML_GAUDI_REQUIRE_DEVICE=1

M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M3=models/meta-llama_Meta-Llama-3.2-3B-Instruct-Q4_0.gguf
LM="-lm dio"
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT=/mnt/run_logs/gaudi
FAIL=0

echo "=== h49 $(date -u +%Y-%m-%dT%H:%M:%SZ) rev $REV arm ${1:-} ==="

attest() { # logfile [bench|test] -> 0 when the Gaudi2 really ran this process
    local log="$1" mode="${2:-bench}" rc=0
    if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$log"; then
        echo "  !! NO DEVICE ATTESTATION — the launcher was not the hlthunk one"; rc=1
    fi
    if grep -q '\[gaudi-device\] MOCK launcher' "$log"; then
        echo "  !! RAN ON THE CPU MOCK — this result is not a Gaudi2 result"; rc=1
    fi
    if [ "$mode" = bench ] && ! grep -qE '\| +GAUDI +\|' "$log"; then
        echo "  !! llama-bench backend column is not GAUDI"; rc=1
    fi
    return $rc
}

bench() { # tag [ENV=VAL ...] -- llama-bench args
    local tag="$1"; shift
    local -a envs=()
    while [ "$1" != "--" ]; do envs+=("$1"); shift; done
    shift
    echo "=== $tag ==="
    if ! env "${envs[@]}" ./llama-bench "$@" >"/tmp/h49_$tag.log" 2>&1; then
        echo "!! $tag failed — tail:"; tail -12 "/tmp/h49_$tag.log" | sed 's/^/  /'
        FAIL=1; return 1
    fi
    grep -E '\| +(pp[0-9]+|tg[0-9]+) +\| +[0-9]' "/tmp/h49_$tag.log" | sed 's/^/  /'
    grep -E '\[gaudi-device\] hlthunk launcher: card' "/tmp/h49_$tag.log" | head -1 | sed 's/^/  /'
    if ! attest "/tmp/h49_$tag.log" bench; then echo "!! $tag NOT ATTESTED"; FAIL=1; fi
    cp "/tmp/h49_$tag.log" "$OUT/h49_$tag.$REV.log" 2>/dev/null || true
}

# Item 1 A/B on one binary: the CPU tower (claim off) vs the fused prefill
# kernel. The prefill kernel only exists under GGML_GAUDI_ATTN_PREFILL=1; the
# off arm is an empty assignment (env_on("0") is ON).
prefill_ab() { # model tagprefix
    local m="$1" p="$2"
    bench "${p}_off" GGML_GAUDI_ATTN_PREFILL= -- \
        -m "$m" -p 32,128,512 -n 16 -ngl 99 -nkvo 0 -r 2 $LM
    bench "${p}_on"  GGML_GAUDI_ATTN_PREFILL=1 -- \
        -m "$m" -p 32,128,512 -n 16 -ngl 99 -nkvo 0 -r 2 $LM
}

arm_attest() {
    echo "=== device attestation (require Gaudi2, forbid the mock) ==="
    if ! ./llama-bench -m $M1 -p 8 -n 4 -ngl 99 -nkvo 0 -r 1 $LM >/tmp/h49_attest.log 2>&1; then
        echo "!! attestation run failed (REQUIRE_DEVICE aborts off-card):"
        tail -15 /tmp/h49_attest.log | sed 's/^/  ! /'; FAIL=1
    fi
    grep -E '\[gaudi-device\]' /tmp/h49_attest.log | sed 's/^/  /'
    if attest /tmp/h49_attest.log bench; then
        echo "=== device attestation: PASS (rev $REV) ==="
    else
        echo "=== device attestation: FAIL ==="; FAIL=1
    fi
}

arm_prefill1b() { prefill_ab "$M1" p1b; }
arm_prefill3b() { prefill_ab "$M3" p3b; }

# Decode anchor for the "+20 % decode" figure: FA default vs FA off, same
# container, device KV (-nkvo 0). Not a decision arm.
arm_anchor1b() {
    bench a1b_off16 GGML_GAUDI_ATTN=0 -- -m $M1 -p 0 -n 16 -ngl 99 -nkvo 0 -r 2 $LM
    bench a1b_on16  -- -m $M1 -p 0 -n 16 -ngl 99 -nkvo 0 -r 2 $LM
    bench a1b_off32 GGML_GAUDI_ATTN=0 -- -m $M1 -p 0 -n 32 -ngl 99 -nkvo 0 -r 2 $LM
    bench a1b_on32  -- -m $M1 -p 0 -n 32 -ngl 99 -nkvo 0 -r 2 $LM
}

arm_gate() {
    echo "=== MUL_MAT correctness (target 532/532, 2/2 backends) ==="
    ./test-backend-ops test -o MUL_MAT -b GAUDI0 >/tmp/h49_gate.log 2>&1
    local rc=$?
    grep -E "tests passed|backends passed|FAIL|alloc failed" /tmp/h49_gate.log | tail -8 | sed 's/^/  /'
    attest /tmp/h49_gate.log test || { echo "!! gate NOT ATTESTED"; FAIL=1; }
    [ $rc -ne 0 ] && { echo "!! gate rc=$rc"; FAIL=1; }
    cp /tmp/h49_gate.log "$OUT/h49_gate.$REV.log" 2>/dev/null || true
}

arm_det1b() {
    echo "=== determinism: 1B Q8_0, 8 runs x 64 tok ==="
    if env P1_MODEL=$M1 P1_RUNS=8 P1_TOK=64 ./p1_race.sh -c 512 >/tmp/h49_det.log 2>&1; then
        grep -E "^run |^=== config|determinism:" /tmp/h49_det.log | sed 's/^/  /'
    else
        echo "!! determinism gate FAILED — tail:"; tail -20 /tmp/h49_det.log | sed 's/^/  /'
        FAIL=1
    fi
    cp /tmp/h49_det.log "$OUT/h49_det1b.$REV.log" 2>/dev/null || true
}

arm_e2e1b() {
    bench e2e1b -- -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
}

case "${1:-}" in
    attest)    arm_attest ;;
    prefill1b) arm_prefill1b ;;
    prefill3b) arm_prefill3b ;;
    anchor1b)  arm_anchor1b ;;
    gate)      arm_gate ;;
    det1b)     arm_det1b ;;
    e2e1b)     arm_e2e1b ;;
    *)
        echo "usage: $0 {attest|prefill1b|prefill3b|anchor1b|gate|det1b|e2e1b}" >&2
        exit 2
        ;;
esac

echo "=== h49 arm ${1:-} done rev $REV FAIL=$FAIL ==="
exit $FAIL
