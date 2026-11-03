#!/bin/bash
# h44 probe -- K44 split-K column tile on the card (op level, no model load).
#
#   ./h44_probe.sh <arm>
#
#   ladder  shipped n=1/8/512 -> tok1 n=1/8/512 -> tok2 n=1/8/512 ->
#           shipped again n=1/8/512 (drift anchor). One shape per
#           test-backend-ops invocation: ';'/'|' break the run_device.sh -- path
#           and same-name perf logs overwrite.
#   gate    MUL_MAT correctness, default + tok1 + tok2 (target 532/532, 2/2
#           backends)
#   all     ladder + gate in one container
#   e2e     the ship gate: 1B Q8_0 llama-bench pp32 (r=3) and pp512 (r=2),
#           shipped -> tok2 -> shipped again (drift anchor). No 27B.
#   det     determinism, 8 runs x 64 tok, shipped and tok2 (p1_race hash)
#   ship    e2e + det in one container (the final round)
#
# Notes:
#   * GGML_GAUDI_SPLITK=<kernel name> selects the prefill split-K body by
#     name (gaudi-ops.cpp) and is forwarded by docker-compose-run.yml:308.
#   * split-K is prefill-only: at n=1 the dispatch cannot reach it (n_tok > 1
#     is required for a named seam), so all three arms must measure the plain
#     split-1 Q8_0 kernel and be identical. If n=1 moves, the seam leaked into
#     the decode path -- report it, do not explain it away.
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GGML_GAUDI_REQUIRE_DEVICE=1

OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
mkdir -p "$OUT"
TOK1=GGML_GAUDI_SPLITK=ggml_gemv_q8_0_lanes_splitk4_tok1
TOK2=GGML_GAUDI_SPLITK=ggml_gemv_q8_0_lanes_splitk4_tok2
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
LM="-lm dio"

attest() { # logfile
    if grep -q 'MOCK launcher' "$1"; then echo "  !! MOCK LAUNCHER"; return 1; fi
    if ! grep -q 'hlthunk launcher: card' "$1"; then
        echo "  !! NOT ON THE CARD - last 12 lines:"; tail -12 "$1" | sed 's/^/  ! /'; return 1
    fi
    grep -m1 'hlthunk launcher: card' "$1" | sed 's/^/  /'
}

perf() { # tag [ENV=VAL ...] -- n
    local tag="$1"; shift
    local -a envs=()
    while [ "$1" != "--" ]; do envs+=("$1"); shift; done
    shift
    local shape="type_a=q8_0,type_b=f32,m=4096,n=$1,k=14336"
    local log="$OUT/h44_$tag.$REV.log"
    echo "=== h44 $tag  n=$1  (${envs[*]:-default}) ==="
    env "${envs[@]}" ./test-backend-ops perf -o MUL_MAT -p "$shape" > "$log" 2>&1
    local rc=$?
    grep -E "us/run|alloc failed" "$log" | sed 's/^/  /'
    [ $rc -ne 0 ] && echo "  !! exit $rc"
    attest "$log"
    return $rc
}

gate() { # tag [ENV=VAL ...]
    local tag="$1"; shift
    local log="$OUT/h44_gate_$tag.$REV.log"
    echo "=== h44 gate $tag  (${*:-default}) ==="
    timeout 1800 env "$@" ./test-backend-ops test -o MUL_MAT -b GAUDI0 > "$log" 2>&1
    local rc=$?
    grep -E "tests passed|tests failed|backends passed|backends failed" "$log" | tail -3 | sed 's/^/  /'
    grep -c ": OK$" "$log" | sed 's/^/  OK cases: /'
    [ $rc -ne 0 ] && echo "  !! exit $rc"
    attest "$log"
    return $rc
}

bench() { # tag [ENV=VAL ...] -- llama-bench args
    local tag="$1"; shift
    local -a envs=()
    while [ "$1" != "--" ]; do envs+=("$1"); shift; done
    shift
    local log="$OUT/h44_$tag.$REV.log"
    echo "=== h44 $tag  (${envs[*]:-default}) ==="
    if ! env "${envs[@]}" ./llama-bench "$@" > "$log" 2>&1; then
        echo "  !! $tag failed - last 10 lines:"; tail -10 "$log" | sed 's/^/  ! /'; return 1
    fi
    grep -E '\| +(pp[0-9]+|tg[0-9]+) +\| +[0-9]' "$log" | sed 's/^/  /'
    attest "$log"
}

det() { # tag [ENV=VAL ...]
    local tag="$1"; shift
    local log="$OUT/h44_$tag.$REV.log"
    echo "=== h44 $tag  (${*:-default}) ==="
    timeout 1800 env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL="$M1" P1_RUNS=8 P1_TOK=64 \
        "$@" ./p1_race.sh -c 512 > "$log" 2>&1
    local rc=$?
    grep -E "^run |determinism:" "$log" | tail -10 | sed 's/^/  /'
    [ $rc -ne 0 ] && echo "  !! exit $rc"
    attest "$log"
    return $rc
}

arm_e2e() {
    bench e2e_shipped_pp32   -- -m $M1 -p 32  -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    bench e2e_tok2_pp32  "$TOK2" -- -m $M1 -p 32  -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    bench e2e_shipped_pp512  -- -m $M1 -p 512 -n 16 -ngl 99 -nkvo 0 -r 2 $LM
    bench e2e_tok2_pp512 "$TOK2" -- -m $M1 -p 512 -n 16 -ngl 99 -nkvo 0 -r 2 $LM
    bench e2e_shipped_b_pp32  -- -m $M1 -p 32  -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    bench e2e_shipped_b_pp512 -- -m $M1 -p 512 -n 16 -ngl 99 -nkvo 0 -r 2 $LM
}

arm_det() {
    det det_shipped
    det det_tok2 "$TOK2"
}

arm_ladder() {
    perf h44_shipped_n1        -- 1
    perf h44_shipped_n8        -- 8
    perf h44_shipped_n512      -- 512
    perf h44_tok1_n1     "$TOK1" -- 1
    perf h44_tok1_n8     "$TOK1" -- 8
    perf h44_tok1_n512   "$TOK1" -- 512
    perf h44_tok2_n1     "$TOK2" -- 1
    perf h44_tok2_n8     "$TOK2" -- 8
    perf h44_tok2_n512   "$TOK2" -- 512
    perf h44_shipped_b_n1      -- 1
    perf h44_shipped_b_n8      -- 8
    perf h44_shipped_b_n512    -- 512
}

arm_gate() {
    gate default
    gate tok1 "$TOK1"
    gate tok2 "$TOK2"
}

case "$1" in
    ladder) arm_ladder ;;
    gate)   arm_gate ;;
    all)    arm_ladder; arm_gate ;;
    e2e)    arm_e2e ;;
    det)    arm_det ;;
    ship)   arm_e2e; arm_det ;;
    *) echo "usage: $0 ladder|gate|all|e2e|det|ship"; exit 2 ;;
esac

echo "### h44 probe '$1' done (rev $REV, logs in $OUT)"
