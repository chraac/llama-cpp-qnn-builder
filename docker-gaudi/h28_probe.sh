#!/bin/bash
# h28 probe 1 — split the ordering carrier's price into dispatch and
# serialization.
#
#   shipped          every publish/wait chunk, real dependency
#   ORDER_NOSPIN     every chunk, same order, the wait chunk runs an empty
#                    kernel (wait_nop) — dispatch cost WITHOUT the dependency
#   BATCH_NOORDER    no ordering chunks at all (the h27 ceiling)
#
#   shipped - NOSPIN   = what the dependency serialization costs
#   NOSPIN  - NOORDER  = what the chunks themselves (CB fetch, TPC launch,
#                        engine barrier) cost
#
# NOSPIN ~= NOORDER  => the token is the dependency graph -> fusion (D4/D12).
# NOSPIN ~= shipped  => the token is the chunk dispatch    -> carrier redesign.
#
# h27's GGML_GAUDI_ORDER_NOSPIN seam (target word only) was reverted after it
# wedged the device; h28 re-implemented it as a dedicated empty kernel, so the
# index list, the target word and the CB shape stay exactly as shipped.
#
# Usage (from /mnt/build_gaudi, i.e. through run_device.sh -- ./h28_probe.sh <stage>):
#   smoke     1B, -p 1 -n 1: shipped vs NOSPIN, canary between (risk-minimal first contact)
#   core      1B + 27B, pp32/tg16: shipped vs NOSPIN vs NOORDER (the decisive table)
#   arenaoff  Probe B (BATCH_PUB=kernel) and Probe C (NOSPIN) with IMG_ARENA=0
#   pp32      item 4: the 1B's pp32 image hash (is the arena still quiet after token 1?)
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels

M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M27=models/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf
A1="-m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3"
A27="-m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2"
A1_1="-m $M1 -p 1 -n 1 -ngl 99 -nkvo 0 -r 1"
A27_1="-m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 1"

# greps its own output, so it must FAIL LOUDLY: h27 lost three card runs to a
# script whose grep swallowed the error line
bench() { # tag [VAR=VAL ...] -- llama-bench args
    local tag="$1"; shift
    local -a envs=()
    while [ "$1" != "--" ]; do envs+=("$1"); shift; done
    shift
    echo "=== $tag ==="
    local log="/tmp/h28_$tag.log"
    if ! env "${envs[@]}" ./llama-bench "$@" >"$log" 2>&1; then
        echo "!! $tag exited nonzero — last 20 lines:"
        tail -20 "$log"
        return 1
    fi
    if ! grep -E '\| (pp32|tg16) ' "$log"; then
        echo "!! $tag printed no pp32/tg16 row — last 25 lines:"
        tail -25 "$log"
        return 1
    fi
}

# a live-device check between arms: a dead device fails the alloc inside the
# first launch, and the h27 wedge presented exactly that way
canary() {
    echo "--- canary ($1) ---"
    if ./test-backend-ops test -o ADD -b GAUDI0 >/tmp/h28_canary.log 2>&1; then
        grep -E "ADD.*OK|tests passed|passed" /tmp/h28_canary.log | tail -2
    else
        echo "!! CANARY FAILED — last 20 lines:"
        tail -20 /tmp/h28_canary.log
        return 1
    fi
}

stage="${1:-core}"
echo "### h28 probe stage: $stage ($(date -u +%Y-%m-%dT%H:%M:%SZ))"

case "$stage" in
smoke)
    canary "before"
    bench smoke_shipped -- $A1_1
    canary "after shipped"
    bench smoke_nospin GGML_GAUDI_ORDER_NOSPIN=1 -- $A1_1
    canary "after NOSPIN"
    ;;
core)
    bench 1B_shipped -- $A1
    canary "after 1B shipped"
    bench 1B_nospin GGML_GAUDI_ORDER_NOSPIN=1 -- $A1
    canary "after 1B NOSPIN"
    bench 1B_noorder GGML_GAUDI_BATCH_NOORDER=1 -- $A1
    canary "after 1B NOORDER"
    bench 27B_shipped -- $A27
    canary "after 27B shipped"
    bench 27B_nospin GGML_GAUDI_ORDER_NOSPIN=1 -- $A27
    canary "after 27B NOSPIN"
    bench 27B_noorder GGML_GAUDI_BATCH_NOORDER=1 -- $A27
    canary "after 27B NOORDER"
    ;;
arenaoff)
    # Probe C: h27's contradiction (in-kernel wait -6 % WITH the arena, +15 %
    # WITHOUT it) has to be explained before anything is built on it.
    bench 1B_arena0_shipped GGML_GAUDI_IMG_ARENA=0 -- $A1
    canary "after 1B arena0 shipped"
    bench 1B_arena0_nospin GGML_GAUDI_IMG_ARENA=0 GGML_GAUDI_ORDER_NOSPIN=1 -- $A1
    canary "after 1B arena0 NOSPIN"
    bench 1B_arena0_pubkernel GGML_GAUDI_IMG_ARENA=0 GGML_GAUDI_BATCH_PUB=kernel -- $A1
    canary "after 1B arena0 PUB=kernel"
    bench 27B_arena0_shipped GGML_GAUDI_IMG_ARENA=0 -- $A27_1
    canary "after 27B arena0 shipped"
    bench 27B_arena0_nospin GGML_GAUDI_IMG_ARENA=0 GGML_GAUDI_ORDER_NOSPIN=1 -- $A27_1
    canary "after 27B arena0 NOSPIN"
    bench 27B_arena0_noorder GGML_GAUDI_IMG_ARENA=0 GGML_GAUDI_BATCH_NOORDER=1 -- $A27_1
    canary "after 27B arena0 NOORDER"
    bench 27B_arena0_pubkernel GGML_GAUDI_IMG_ARENA=0 GGML_GAUDI_BATCH_PUB=kernel -- $A27_1
    canary "after 27B arena0 PUB=kernel"
    ;;
pp32)
    # item 4: 1B pp32 was 642.6 at h26 and 629.2 at h27 on the same model/protocol.
    # The arena's steady state is "0 bytes staged per pass"; if prefill's cold
    # passes never go quiet, every prefill token still re-stages.
    echo "=== 1B pp32 image hash ==="
    if GGML_GAUDI_IMG_HASH=/tmp/h28_img_1b_pp32.csv ./llama-bench -m "$M1" -p 32 -n 1 \
            -ngl 99 -nkvo 0 -r 1 >/tmp/h28_pp32.log 2>&1; then
        grep -E '\| (pp32|tg16) ' /tmp/h28_pp32.log || tail -10 /tmp/h28_pp32.log
    else
        echo "!! pp32 run failed — last 20 lines:"; tail -20 /tmp/h28_pp32.log
    fi
    if [ -s /tmp/h28_img_1b_pp32.csv ]; then
        awk -F, '{ n++; b+=$2; if ($2==0) z++ } END {
            printf "passes %d   staged %d bytes   zero-byte passes %d   mean %.1f B\n", n, b, z, b/n }' \
            /tmp/h28_img_1b_pp32.csv
        echo "--- first 40 rows (pass,bytes,hash) ---"
        head -40 /tmp/h28_img_1b_pp32.csv
    else
        echo "!! no image-hash rows (GGML_GAUDI_IMG_HASH did not take)"
    fi
    ;;
*)
    echo "unknown stage '$stage' (smoke|core|arenaoff|pp32)"
    exit 1
    ;;
esac

echo "### h28 probe stage '$stage' done"
