#!/bin/bash
# h33 probe — D4 for Q4_0 (the 27B's ffn gate+up in one launch) and the
# carry-over gates.
#
# One arm per invocation (a wedged CS costs one container). Usage, from the
# card container:
#   ./h33_probe.sh <arm>
#
#   smoke     canary before/after + a 1B bench (first contact)
#   device    attestation: the run really executed on the Gaudi2, not the mock
#   ab27      the same-binary A/B: GGML_GAUDI_D4_Q4=1 (default) vs =0, 27B Q4_0
#   text27    the fused path's correctness net: 27B text on the card vs the
#             --stub (mock) reference, 16 tokens. Only a real 27B load can
#             exercise the Q4_0 gu kernel; the op suite cannot (test-backend-ops
#             tensors are not named ffn_*).
#   gates1    1B Q8_0 + Q4_K_M controls, card MUL_MAT op gate, determinism
#   det27     27B greedy text stability across 8 runs (p1_race, own invocation)
#   all       the arms above except det27 and text27 (one model load each)
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GGML_GAUDI_REQUIRE_DEVICE=1

M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
MQ4K=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
M27=models/Qwen3.8-27B-q4.gguf
LM="-lm dio"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"

mem() { free -m | awk -v t="$1" '/^Mem:/ {printf "--- mem %s: used %d MB, avail %d MB ---\n", t, $3, $7}'; }
attest() {
    if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$1"; then
        echo "  !! NOT ON THE CARD — last 12 lines:"; tail -12 "$1" | sed 's/^/  ! /'; return 1
    fi
    if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
        echo "  !! MOCK LAUNCHER"; return 1
    fi
    grep -m1 '\[gaudi-device\] hlthunk launcher: card' "$1" | sed 's/^/  /'
}
canary() {
    echo "--- canary ($1) ---"
    if ./test-backend-ops test -o ADD -b GAUDI0 >/tmp/h33_canary.log 2>&1; then
        grep -E "ADD.*OK|tests passed" /tmp/h33_canary.log | tail -2
    else
        echo "!! CANARY FAILED — last 20 lines:"; tail -20 /tmp/h33_canary.log; return 1
    fi
    ./test-backend-ops test -o ADD -b GAUDI0 >/tmp/h33_canary2.log 2>&1
    attest /tmp/h33_canary2.log || return 1
}
bench() { # tag [ENV=VAL ...] -- llama-bench args
    local tag="$1"; shift
    local -a envs=()
    while [ "$1" != "--" ]; do envs+=("$1"); shift; done
    shift
    echo "=== $tag ==="
    local log="/tmp/h33_$tag.log"
    if ! env "${envs[@]}" ./llama-bench "$@" >"$log" 2>&1; then
        echo "!! $tag exited nonzero — last 20 lines:"; tail -20 "$log"; return 1
    fi
    grep -E '\| +(pp[0-9]+|tg[0-9]+) +\| +[0-9]' "$log" | sed 's/^/  /'
    grep -E "\[gaudi-d4\] fused|\[gaudi-timing\] --- (chunks|publish-on-behalf)" "$log" | sed 's/^/  /' | tail -4
    attest "$log" || echo "  !! $tag did NOT run on the Gaudi2"
    mem "after $tag"
}
gen() { # outfile [ENV=VAL ...] -- llama-cli args (text gate)
    local _out="$1"; shift
    local -a _e=()
    while [ "$1" != "--" ]; do _e+=("$1"); shift; done
    shift
    env "${_e[@]}" timeout 400 ./llama-cli "$@" -p France -n 16 --temp 0 -st \
        </dev/null > "$_out.log" 2>&1
    sed -n '/^> France$/,/^Exiting/p' "$_out.log" \
        | grep -v -E 't/s|llama_perf|^[[:space:]]*$|^Exiting|^> France' > "$_out"
    if [ ! -s "$_out" ]; then
        echo "!! EMPTY GENERATION ($_out) — last 12 lines:"; tail -12 "$_out.log" | sed 's/^/  ! /'
        return 1
    fi
}
check() {
    if diff -q "$2" "$3" >/dev/null 2>&1; then echo "  $1: MATCH (byte-identical)"
    else echo "  $1: DIFF"; diff "$2" "$3" | head -12 | sed 's/^/  /'; fi
}

stage="${1:-smoke}"
echo "### h33 probe stage: $stage ($(date -u +%Y-%m-%dT%H:%M:%SZ))  rev $REV"
mkdir -p "$OUT"

case "$stage" in
smoke)
    canary "before"
    bench smoke -- -m $M1 -p 1 -n 1 -ngl 99 -nkvo 0 -r 1 $LM
    canary "after"
    ;;
device)
    echo "=== hardware attestation ==="
    echo "  /dev/accel: $(ls /dev/accel 2>/dev/null | tr '\n' ' ')"
    echo "  kmd: $(lsmod | awk '/^habanalabs /{print $1, $2, $3}')"
    canary "attest"
    ;;
ab27)
    # The A/B the session exists for. Paired entries (same names, same value
    # length) so -nkvo 1's regime lottery cannot split the pair; the 27B was
    # immune to it in h32, but the control costs nothing.
    mem "before ab27"
    bench d4q4_1 GGML_GAUDI_D4_Q4=1 GGML_GAUDI_D4=1 -- -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    bench d4q4_0 GGML_GAUDI_D4_Q4=0 GGML_GAUDI_D4=1 -- -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    mem "after ab27"
    ;;
text27)
    # Card text vs the mock (unfused CPU tower) reference. Both loads are the
    # 27B: -c 512 keeps the host KV small (68 KiB/token x 17 layers x 512).
    STUB="GGML_GAUDI_FAKE=/mnt/build_gaudi/libggml-gaudi-stub.so GGML_GAUDI_STUB_COMPUTE=1 GGML_GAUDI_LAUNCH=auto"
    mem "before text27"
    gen /tmp/h33_t27_dev -- -m $M27 -c 512 -ngl 99 -nkvo $LM
    mem "after device gen"
    gen /tmp/h33_t27_stub $STUB -- -m $M27 -c 512 -ngl 99 -nkvo $LM
    mem "after stub gen"
    check 27b_device_vs_stub /tmp/h33_t27_dev /tmp/h33_t27_stub
    echo "  --- stub log: failures / launcher / last lines ---"
    grep -E "not supported|ggml-gaudi|gaudi-mock|error|Error|GGML_ASSERT|abort" /tmp/h33_t27_stub.log \
        | tail -12 | sed 's/^/  /'
    tail -8 /tmp/h33_t27_stub.log | sed 's/^/  ! /'
    ;;
dump27)
    # Numeric A/B of the pair itself: the first ffn layer's inputs are
    # identical between the arms, so its DUMP_GEMV lines must match exactly if
    # the gu kernel is the same arithmetic.
    echo "=== 1B control (does the dump fire at all?) ==="
    GGML_GAUDI_DUMP_GEMV=1 ./llama-bench -m $M1 -p 1 -n 1 -ngl 99 -nkvo 0 -r 1 $LM \
        >/tmp/h33_dump1b.log 2>&1
    echo "  1B dumps=$(grep -cF 'DUMP_GEMV' /tmp/h33_dump1b.log)"
    for v in 1 0; do
        echo "=== D4_Q4=$v ==="
        GGML_GAUDI_D4_Q4=$v GGML_GAUDI_DUMP_GEMV=1 GGML_GAUDI_DUMP_GEMV_HEX=1 GGML_GAUDI_DUMP_GEMV_HASH=1 ./llama-cli -m $M27 -c 512 -p France -n 1 \
            -ngl 99 -nkvo $LM -st --temp 0 -v </dev/null >/tmp/h33_dump27_$v.log 2>&1
        echo "  rc=$? lines=$(wc -l </tmp/h33_dump27_$v.log) dumps=$(grep -cF 'DUMP_GEMV' /tmp/h33_dump27_$v.log)"
        grep -F 'DUMP_GEMV_HASH' /tmp/h33_dump27_$v.log | head -6 | sed 's/^/  /'
        head -20 /tmp/h33_dump27_$v.log | sed 's/^/  ! /'
        grep -F 'DUMP_GEMV_HASH' /tmp/h33_dump27_$v.log | grep -v 'ffn_' | sed 's/.*DUMP_GEMV_HASH/DUMP_GEMV_HASH/' > /tmp/h33_seq_$v
        grep -F 'DUMP_GEMV_HASH' /tmp/h33_dump27_$v.log | sed 's/.*DUMP_GEMV_HASH/DUMP_GEMV_HASH/' | sort > /tmp/h33_dump27_$v.sorted
    done
    echo "=== FIRST divergence in execution order (non-ffn ops) ==="
    diff /tmp/h33_seq_1 /tmp/h33_seq_0 | head -6 | sed 's/^/  /'
    echo "=== sorted ffn/other dump diff (fused vs two-launch) ==="
    if diff -q /tmp/h33_dump27_1.sorted /tmp/h33_dump27_0.sorted >/dev/null 2>&1; then
        echo "  ALL DUMP LINES MATCH (all %s GEMV outputs agree to 6 dp)" \
            "$(wc -l </tmp/h33_dump27_1.sorted)"
    else
        echo "  DIFF ($(diff /tmp/h33_dump27_1.sorted /tmp/h33_dump27_0.sorted | grep -c '^[<>]') lines):"
        diff /tmp/h33_dump27_1.sorted /tmp/h33_dump27_0.sorted | head -12 | sed 's/^/  /'
    fi
    ;;
stab27)
    # Is the 27B text reproducible across *loads* at all? A near-tie re-roll
    # makes the fused-vs-two-launch text diff meaningless, so measure the
    # within-config spread first: two runs per arm, same binary.
    mem "before stab27"
    for i in 1 2; do
        gen /tmp/h33_stab27_f$i GGML_GAUDI_D4_Q4=1 -- -m $M27 -c 512 -ngl 99 -nkvo $LM
        gen /tmp/h33_stab27_s$i GGML_GAUDI_D4_Q4=0 -- -m $M27 -c 512 -ngl 99 -nkvo $LM
    done
    check fused_1_vs_2   /tmp/h33_stab27_f1 /tmp/h33_stab27_f2
    check split_1_vs_2   /tmp/h33_stab27_s1 /tmp/h33_stab27_s2
    check fused_vs_split /tmp/h33_stab27_f1 /tmp/h33_stab27_s1
    mem "after stab27"
    ;;
carrier27)
    # Which batch-carrier feature makes the fused pair diverge? Each config is
    # a same-binary A/B; a MATCH exonerates that feature.
    for cfg in D6=0 BATCH_WAR=1 BATCH_PIPE=0; do
        echo "=== config $cfg ==="
        gen /tmp/h33_c27_f $cfg GGML_GAUDI_D4_Q4=1 -- -m $M27 -c 512 -ngl 99 -nkvo $LM
        gen /tmp/h33_c27_s $cfg GGML_GAUDI_D4_Q4=0 -- -m $M27 -c 512 -ngl 99 -nkvo $LM
        check "$cfg" /tmp/h33_c27_f /tmp/h33_c27_s
    done
    ;;
abtext27deps)
    # If the texts match with GGML_GAUDI_BATCH_ALLDEPS=1 (every op ordered
    # against all earlier ops in the pass), the fused pair exposes a MISSED
    # dependency edge in the range tracker.
    mem "before abtext27deps"
    gen /tmp/h33_abt27d_fused GGML_GAUDI_BATCH_ALLDEPS=1 GGML_GAUDI_D4_Q4=1 -- -m $M27 -c 512 -ngl 99 -nkvo $LM
    gen /tmp/h33_abt27d_split GGML_GAUDI_BATCH_ALLDEPS=1 GGML_GAUDI_D4_Q4=0 -- -m $M27 -c 512 -ngl 99 -nkvo $LM
    check 27b_fused_vs_two_launch_alldeps /tmp/h33_abt27d_fused /tmp/h33_abt27d_split
    mem "after abtext27deps"
    ;;
abtext27parts)
    # Partition-independence of the gu kernel: with the carrier off (where the
    # pair is byte-identical at the default part count), vary the part cap.
    for cfg in DECODE_PARTS=6 DECODE_PARTS=24; do
        echo "=== BATCH=0 $cfg ==="
        gen /tmp/h33_p27_f GGML_GAUDI_BATCH=0 $cfg GGML_GAUDI_D4_Q4=1 -- -m $M27 -c 512 -ngl 99 -nkvo $LM
        gen /tmp/h33_p27_s GGML_GAUDI_BATCH=0 $cfg GGML_GAUDI_D4_Q4=0 -- -m $M27 -c 512 -ngl 99 -nkvo $LM
        check "$cfg" /tmp/h33_p27_f /tmp/h33_p27_s
    done
    ;;
abtext27b0)
    # Same A/B with the batch carrier off: if the texts match here and not in
    # abtext27, the fused pair is numerically right and the divergence is an
    # ordering/dependency defect on the batch carrier (the second output of
    # the fused launch is the prime suspect).
    mem "before abtext27b0"
    gen /tmp/h33_abt27b0_fused GGML_GAUDI_BATCH=0 GGML_GAUDI_D4_Q4=1 -- -m $M27 -c 512 -ngl 99 -nkvo $LM
    gen /tmp/h33_abt27b0_split GGML_GAUDI_BATCH=0 GGML_GAUDI_D4_Q4=0 -- -m $M27 -c 512 -ngl 99 -nkvo $LM
    check 27b_fused_vs_two_launch_b0 /tmp/h33_abt27b0_fused /tmp/h33_abt27b0_split
    mem "after abtext27b0"
    ;;
abtext27)
    # The 27B cannot run on the CI stub at all (the fake device's pool cannot
    # hold a 14.63 GiB model: scratch alloc fails, "op not supported
    # ffn_out-0"), so the correctness net is the same-binary A/B on the card:
    # the fused Q4_0 gu kernel's text must equal the two-launch path's, which
    # is the already-gated shipped path.
    mem "before abtext27"
    gen /tmp/h33_abt27_fused GGML_GAUDI_D4_Q4=1 -- -m $M27 -c 512 -ngl 99 -nkvo $LM
    gen /tmp/h33_abt27_split GGML_GAUDI_D4_Q4=0 -- -m $M27 -c 512 -ngl 99 -nkvo $LM
    check 27b_fused_vs_two_launch /tmp/h33_abt27_fused /tmp/h33_abt27_split
    mem "after abtext27"
    ;;
trace27)
    # Did the fused Q4_0 pair actually fire? OP_TRACE prints one [gaudi-d4]
    # line per held/fused launch; a one-token 27B run has 49 delta layers.
    mem "before trace27"
    GGML_GAUDI_OP_TRACE=1 ./llama-bench -m $M27 -p 1 -n 1 -ngl 99 -nkvo 1 -r 1 $LM \
        >/tmp/h33_trace27.log 2>&1
    echo "  fused up+gate launches: $(grep -F -c '[gaudi-d4] fused' /tmp/h33_trace27.log)"
    echo "  ffn pair candidates   : $(grep -F -c '[gaudi-d4] cand' /tmp/h33_trace27.log)"
    grep -E '\| +(pp1|tg1) +\|' /tmp/h33_trace27.log | sed 's/^/  /'
    attest /tmp/h33_trace27.log || true
    mem "after trace27"
    ;;
trace1)
    # One prompt token + one generated token, so the counts are exactly one
    # graph each. Prints the op sequence around the first fused pair and the
    # first miss to explain why a pair did not take.
    mem "before trace1"
    GGML_GAUDI_OP_TRACE=1 ./llama-cli -m $M27 -c 512 -p France -n 1 -ngl 99 -nkvo \
        $LM -st --temp 0 </dev/null >/tmp/h33_trace1.log 2>&1
    echo "  fused: $(grep -F -c '[gaudi-d4] fused' /tmp/h33_trace1.log)  cand: $(grep -F -c '[gaudi-d4] cand' /tmp/h33_trace1.log)"
    echo "  first successful pair:"
    grep -F -n '[gaudi-d4] fused' /tmp/h33_trace1.log | head -1
    echo "  sequence around the first fuse:"
    sed -n "$(grep -F -n '[gaudi-d4] fused' /tmp/h33_trace1.log | head -1 | cut -d: -f1),+0p" /tmp/h33_trace1.log
    echo "  first cand that did not pair (held 1, pairs 0):"
    grep -F -n '[gaudi-d4] cand' /tmp/h33_trace1.log | head -6
    attest /tmp/h33_trace1.log || true
    mem "after trace1"
    ;;
gates1)
    echo "=== 1B Q8_0 (shipped default) ==="
    bench g1b -- -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    echo "=== 1B Q4_K_M (shipped default) ==="
    bench g1bk -- -m $MQ4K -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    echo "=== card MUL_MAT op gate ==="
    ./test-backend-ops -b GAUDI0 -o MUL_MAT >/tmp/h33_gate.log 2>&1
    grep -E "tests passed|backends passed" /tmp/h33_gate.log | head -3
    attest /tmp/h33_gate.log || true
    echo "=== determinism (default) ==="
    env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL=$M1 P1_RUNS=8 P1_TOK=64 \
        ./p1_race.sh | grep -E "^run |determinism:"
    ;;
det27)
    mem "before det27"
    # p1_race builds `-m "$P1_MODEL"` itself and passes extra args through to
    # llama-cli: the 27B needs -c 512 (the 262144 default KV is 17 GiB of host
    # RAM under -nkvo 1) and its boolean -nkvo spelling.
    env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL=$M27 P1_RUNS=8 P1_TOK=16 \
        ./p1_race.sh -c 512 -nkvo | grep -E "^run |determinism:"
    mem "after det27"
    ;;
all)
    for a in smoke device ab27 gates1; do "$0" "$a"; done
    ;;
*) echo "unknown arm '$stage' (smoke|device|ab27|abtext27|abtext27b0|abtext27deps|carrier27|abtext27parts|stab27|dump27|text27|trace27|gates1|det27|all)"; exit 1 ;;
esac

echo "### h33 probe stage '$stage' done"
