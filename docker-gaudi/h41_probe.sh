#!/bin/bash
# h41 probe - item 0: the GATED_DELTA_NET kernel against a double-precision
# CPU recurrence (the gdn_probe bring-up rung), then the end-to-end text gate
# and the delta tower's price. Every output diff is guarded against an empty
# generation (h40: two empty files compare equal and report MATCH).
#
#   ./h41_probe.sh <arm>
#
#   device    attestation: the run really executed on the Gaudi2
#   sweep     gdn_probe across the shape grid (nt=1/2/64, GQA heads, padded
#             rows, a chained state plane) -- the oracle for item 0
#   text      27B 16-token greedy: device GDN (CLAIM_DELTA=1) vs the shipped
#             CPU delta tower, then the block path
#   pricing   item 1: 27B block off (shipped) vs block on at pp16/tg8
#   gates     1B Q8_0 + Q4_K_M controls, card MUL_MAT, determinism
#   closeout  pricing + gates in one container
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
        echo "  !! NOT ON THE CARD - last 12 lines:"; tail -12 "$1" | sed 's/^/  ! /'; return 1
    fi
    if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
        echo "  !! MOCK LAUNCHER"; return 1
    fi
    grep -m1 '\[gaudi-device\] hlthunk launcher: card' "$1" | sed 's/^/  /'
}
canary() {
    echo "--- canary ($1) ---"
    if ./test-backend-ops test -o ADD -b GAUDI0 >/tmp/h41_canary.log 2>&1; then
        grep -E "ADD.*OK|tests passed" /tmp/h41_canary.log | tail -2
    else
        echo "!! CANARY FAILED - last 20 lines:"; tail -20 /tmp/h41_canary.log; return 1
    fi
    ./test-backend-ops test -o ADD -b GAUDI0 >/tmp/h41_canary2.log 2>&1
    attest /tmp/h41_canary2.log || return 1
}
bench() { # tag [ENV=VAL ...] -- llama-bench args
    local tag="$1"; shift
    local -a envs=()
    while [ "$1" != "--" ]; do envs+=("$1"); shift; done
    shift
    echo "=== $tag ==="
    local log="/tmp/h41_$tag.log"
    if ! env "${envs[@]}" ./llama-bench "$@" >"$log" 2>&1; then
        echo "!! $tag exited nonzero - last 20 lines:"; tail -20 "$log"; return 1
    fi
    grep -E '\| +(pp[0-9]+|tg[0-9]+) +\| +[0-9]' "$log" | sed 's/^/  /'
    attest "$log" || echo "  !! $tag did NOT run on the Gaudi2"
    cp "$log" "$OUT/h41_$tag.$REV.log" 2>/dev/null || true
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
        echo "!! EMPTY GENERATION ($_out) - last 12 lines:"; tail -12 "$_out.log" | sed 's/^/  ! /'
        return 1
    fi
}
check() {
    if diff -q "$2" "$3" >/dev/null 2>&1; then echo "  $1: MATCH (byte-identical)"
    else echo "  $1: DIFF"; diff "$2" "$3" | head -12 | sed 's/^/  /'; fi
}

# item 0: the kernel's own oracle. One gaudi-bringup invocation per shape; the
# rung opens, launches, reads back, compares against the double recurrence and
# closes, so a shape cannot contaminate the next.
gdn_one() { # tag ENV=VAL ...
    local tag="$1"; shift
    local log="/tmp/h41_gdn_$tag.log"
    env "$@" ./gaudi-bringup gdn_probe >"$log" 2>&1
    local rc=$?
    grep -E '^\[GDN' "$log" | sed 's/^/  /'
    [ $rc -ne 0 ] && echo "  !! $tag exited $rc"
    cp "$log" "$OUT/h41_gdn_$tag.$REV.log" 2>/dev/null || true
    return $rc
}
do_sweep() {
    local bad=0
    gdn_one nt1 GAUDI_GDN_NT=1 || bad=$((bad+1))
    gdn_one nt2 GAUDI_GDN_NT=2 || bad=$((bad+1))
    gdn_one nt64 GAUDI_GDN_NT=64 || bad=$((bad+1))
    gdn_one gqa GAUDI_GDN_HV=48 GAUDI_GDN_HQ=16 GAUDI_GDN_HK=16 GAUDI_GDN_NT=1 || bad=$((bad+1))
    gdn_one gqant8 GAUDI_GDN_HV=48 GAUDI_GDN_HQ=16 GAUDI_GDN_HK=16 GAUDI_GDN_NT=8 || bad=$((bad+1))
    gdn_one chain GAUDI_GDN_NT=1 GAUDI_GDN_STEPS=4 || bad=$((bad+1))
    gdn_one pad GAUDI_GDN_NT=1 GAUDI_GDN_PAD=16 || bad=$((bad+1))
    gdn_one sv64 GAUDI_GDN_SV=64 GAUDI_GDN_HV=16 GAUDI_GDN_NT=1 || bad=$((bad+1))
    echo "### sweep: $((8-bad))/8 shapes PASS"
}

# the nt axis on its own: nt=64 passes while nt=2/8 failed, which is not a
# layout story (the same strides serve both). Repeat nt=2 to see whether the
# miss is deterministic, then walk the axis.
do_ntsweep() {
    local bad=0
    for i in 1 2 3; do
        gdn_one "nt2_r$i" GAUDI_GDN_NT=2 || bad=$((bad+1))
    done
    for n in 3 4 8 16 32 64 128; do
        gdn_one "nt$n" GAUDI_GDN_NT=$n || bad=$((bad+1))
    done
    gdn_one nt2_sv64 GAUDI_GDN_SV=64 GAUDI_GDN_HV=16 GAUDI_GDN_NT=2 || bad=$((bad+1))
    gdn_one nt8_hv32 GAUDI_GDN_NT=8 || bad=$((bad+1))
}

# item 0 end-to-end: the claimed GATED_DELTA_NET against the shipped CPU tower.
# Two 27B loads per container: the host wedges past ~2 (14 GB RAM vs 14.6 GiB).
do_text() {
    mem "before text"
    if ! gen /tmp/h41_t_cpu.txt -- -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM; then
        echo "  text: skipped (no CPU-tower text)"; return 1
    fi
    if gen /tmp/h41_t_gdn.txt GGML_GAUDI_CLAIM_DELTA=1 -- -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM; then
        check "device GDN vs CPU tower text" /tmp/h41_t_cpu.txt /tmp/h41_t_gdn.txt
    else
        echo "  device GDN vs CPU tower text: NO OUTPUT"
    fi
    echo "  --- CPU tower ---"; head -4 /tmp/h41_t_cpu.txt | sed 's/^/  /'
    echo "  --- device GDN ---"; head -4 /tmp/h41_t_gdn.txt | sed 's/^/  /'
    cp /tmp/h41_t_cpu.txt "$OUT/h41_t_cpu.$REV.txt" 2>/dev/null || true
    cp /tmp/h41_t_gdn.txt "$OUT/h41_t_gdn.$REV.txt" 2>/dev/null || true
    mem "after text"
}

# the block path after the h41 framework revert: gdn_blk_fire must refuse (the
# GDN no longer carries q_pre/k_pre as src[6..7]) and the unfused chain must
# produce the shipped text.
do_blocktext() {
    mem "before blocktext"
    if ! gen /tmp/h41_bt_cpu.txt -- -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM; then
        echo "  blocktext: skipped (no CPU-tower text)"; return 1
    fi
    if gen /tmp/h41_bt_blk.txt GGML_GAUDI_GDN_BLOCK=1 -- -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM; then
        check "block on vs CPU tower text" /tmp/h41_bt_cpu.txt /tmp/h41_bt_blk.txt
    else
        echo "  block on vs CPU tower text: NO OUTPUT"
    fi
    cp /tmp/h41_bt_blk.txt "$OUT/h41_bt_blk.$REV.txt" 2>/dev/null || true
    mem "after blocktext"
}

do_pricing_full() {
    bench p_full GGML_GAUDI_CLAIM_DELTA=1 -- -m $M27 -p 16 -n 8 -ngl 99 -nkvo 1 -r 2 $LM
}

# item 1: the shipped CPU delta tower against the now-correct device GDN. The
# block arm is gone: its framework liveness hook was reverted, so
# GGML_GAUDI_GDN_BLOCK refuses and would price the unfused chain twice.
do_pricing() {
    bench p_off -- -m $M27 -p 16 -n 8 -ngl 99 -nkvo 1 -r 2 $LM
    bench p_gdn GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_CLAIM_OFF=CPY -- -m $M27 -p 16 -n 8 -ngl 99 -nkvo 1 -r 2 $LM
}

do_gates() {
    echo "=== 1B Q8_0 (shipped default) ==="
    bench g1b -- -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    echo "=== 1B Q4_K_M (shipped default) ==="
    bench g1bk -- -m $MQ4K -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    echo "=== card MUL_MAT op gate ==="
    ./test-backend-ops -b GAUDI0 -o MUL_MAT >/tmp/h41_gate.log 2>&1
    grep -E "tests passed|backends passed" /tmp/h41_gate.log | head -3
    attest /tmp/h41_gate.log || true
    cp /tmp/h41_gate.log "$OUT/h41_gate.$REV.log" 2>/dev/null || true
    echo "=== d4chk (pair, default on, 27B) ==="
    env GGML_GAUDI_D4_Q4_CHECK=1 GGML_GAUDI_D4_Q4=1 timeout 900 ./llama-cli \
        -m $M27 -c 512 -p France -n 1 -ngl 99 -nkvo $LM -st --temp 0 \
        </dev/null >/tmp/h41_d4.log 2>&1
    echo "  self-checks: $(grep -c 'gaudi-d4chk' /tmp/h41_d4.log)  fused!=single: $(grep 'gaudi-d4chk' /tmp/h41_d4.log | grep -cE 'up bad [1-9]|gate bad [1-9]')"
    cp /tmp/h41_d4.log "$OUT/h41_d4chk.$REV.log" 2>/dev/null || true
    echo "=== determinism (1B Q8_0) ==="
    env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL=$M1 P1_RUNS=8 P1_TOK=64 \
        ./p1_race.sh -c 512 | grep -E "^run |determinism:"
    echo "=== determinism (27B Q4_0) ==="
    env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL=$M27 P1_RUNS=8 P1_TOK=32 \
        ./p1_race.sh -nkvo -c 512 | grep -E "^run |determinism:"
}

# is the claimed path deterministic now? h40's lead was that two identical
# claim runs produced different text (a race); a f32 rounding difference
# reproduces exactly.
do_detclaim() {
    mem "before detclaim"
    gen /tmp/h41_dc1.txt GGML_GAUDI_CLAIM_DELTA=1 -- -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM
    gen /tmp/h41_dc2.txt GGML_GAUDI_CLAIM_DELTA=1 -- -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM
    check "device GDN run1 vs run2" /tmp/h41_dc1.txt /tmp/h41_dc2.txt
    echo "  --- run1 ---"; head -8 /tmp/h41_dc1.txt | sed 's/^/  /'
    cp /tmp/h41_dc1.txt "$OUT/h41_dc1.$REV.txt" 2>/dev/null || true
    cp /tmp/h41_dc2.txt "$OUT/h41_dc2.$REV.txt" 2>/dev/null || true
    mem "after detclaim"
}

# the state write-back on the CPU: the only device delta op left is the GDN
do_textcpy() {
    mem "before textcpy"
    if ! gen /tmp/h41_tc_cpu.txt -- -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM; then
        echo "  textcpy: skipped (no CPU-tower text)"; return 1
    fi
    if gen /tmp/h41_tc_dev.txt GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_CLAIM_OFF=CPY -- \
        -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM; then
        check "device GDN (CPY on CPU) vs CPU tower text" /tmp/h41_tc_cpu.txt /tmp/h41_tc_dev.txt
    else
        echo "  device GDN (CPY on CPU) vs CPU tower text: NO OUTPUT"
    fi
    cp /tmp/h41_tc_dev.txt "$OUT/h41_tc_dev.$REV.txt" 2>/dev/null || true
    mem "after textcpy"
}

# the same determinism check with the state write-back left on the CPU: if the
# two runs now agree, the race is in the claimed CPY, not the GDN.
do_detcpy() {
    mem "before detcpy"
    gen /tmp/h41_dp1.txt GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_CLAIM_OFF=CPY -- \
        -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM
    gen /tmp/h41_dp2.txt GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_CLAIM_OFF=CPY -- \
        -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM
    check "device GDN+CPY-on-CPU run1 vs run2" /tmp/h41_dp1.txt /tmp/h41_dp2.txt
    echo "  --- run1 ---"; head -8 /tmp/h41_dp1.txt | sed 's/^/  /'
    cp /tmp/h41_dp1.txt "$OUT/h41_dp1.$REV.txt" 2>/dev/null || true
    cp /tmp/h41_dp2.txt "$OUT/h41_dp2.$REV.txt" 2>/dev/null || true
    mem "after detcpy"
}

stage="${1:-device}"
echo "### h41 probe stage: $stage ($(date -u +%Y-%m-%dT%H:%M:%SZ))  rev $REV"
mkdir -p "$OUT"

case "$stage" in
device)
    echo "=== hardware attestation ==="
    echo "  /dev/accel: $(ls /dev/accel 2>/dev/null | tr '\n' ' ')"
    canary "attest"
    ;;
sweep)      do_sweep ;;
ntsweep)    do_ntsweep ;;
text)       do_text ;;
textcpy)    do_textcpy ;;
detclaim)   do_detclaim ;;
detcpy)     do_detcpy ;;
blocktext)  do_blocktext ;;
pricing)    do_pricing ;;
pfull)      do_pricing_full ;;
gates)      do_gates ;;
closeout)   do_pricing; do_gates ;;
*) echo "unknown arm '$stage'"; exit 1 ;;
esac

echo "### h41 probe stage '$stage' done"
