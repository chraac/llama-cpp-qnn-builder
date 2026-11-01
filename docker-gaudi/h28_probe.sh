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
#   census    item 2 input: publish / wait / op chunk counts (1B) + per-arm timing buckets
#   text      token-generation correctness, 1B Q8_0 + 1B Q4_K_M vs the CPU backend
#   all       census + text + pp32 (1B only) in one container
#   loadmode  load-mode A/B on the 1B (auto / mmap / dio): host memory vs t/s
#   gate      the session gates: card MUL_MAT + 1B Q8_0 / 1B Q4_K_M baselines + determinism
#
# MEMORY: the card host has 14 GB and the 27B Q4_K_P is 16.68 GiB. FOUR
# back-to-back loads of it wedged the host twice in h28 (it keeps answering
# ping while sshd cannot finish a banner exchange; only a reboot clears it).
# DECISION (h28, end of session): the 27B is measured with the **Q4_0** GGUF
# (Qwen3.8-27B-q4.gguf); the 16.68 GiB Q4_K_P file is retired here. `core` and `arenaoff` still contain the
# h28 probe arms for the record; they load the 16.68 GiB model, so re-running
# one needs a freshly booted host and nothing else in flight. `mem` prints
# MemAvailable before/after every arm — watch it shrink.
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels

M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M27=models/Qwen3.8-27B-q4.gguf
# LOAD MODE. `-lm auto` (the default) resolves to NONE because the Gaudi
# backend reports mmap_support=false, so the loader streams the whole GGUF
# through host memory and leaves it in page cache -- 15-17 GiB on a 14 GB host.
# `-lm mmap` is NOT usable here: the backend has no buffer_from_host_ptr, so the
# device host-map of the mapped file fails ("host map failed" -> ROPE
# unsupported). `-lm dio` (O_DIRECT) is the memory-friendly mode that works,
# and on the 1B it measures the same as auto (636.83/80.93 vs 628.60/80.07).
LM="-lm dio"
A1="-m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM"
A27="-m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM"
A1_1="-m $M1 -p 1 -n 1 -ngl 99 -nkvo 0 -r 1 $LM"
A27_1="-m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 1 $LM"
MQ4K=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
# token-generation correctness arms.
# The CPU reference is `-ngl 0` WITH a hard virtual-memory cap. h28 wedged the
# host with a bare `-ngl 0` run (it materialises the model in host memory, and
# failed arms had left llama-cli processes behind); the cap makes an
# over-budget run die on its own instead of touching the host's free memory.
# `GGML_GAUDI_CLAIM_OFF` (the first attempt) crashed in common_fit_params with
# every op unclaimed, and `-dev CPU` is rejected: only GAUDI0 is registered.
# NB llama-cli's `-nkvo` is a BOOLEAN flag: `-nkvo 0` makes "0" a positional
# argument and the run then prints no generation at all (h28 lost a stage to
# this; p1_race uses the bare form for exactly this reason).
CPU_OFF="MUL_MAT,RMS_NORM,SWIGLU,MUL,ROPE,FLASH_ATTN_EXT,ADD,SET_ROWS,GET_ROWS,SCALE,CPY,SILU,SIGMOID,SOFTPLUS,GATED_DELTA_NET,CONCAT,SSM_CONV"
A1_T="-m $M1 -ngl 99 $LM"
AK_T="-m $MQ4K -ngl 99 $LM"
A1_CPU="-m $M1 -ngl 0"
AK_CPU="-m $MQ4K -ngl 0"
A27_T="-m $M27 -ngl 99 -nkvo -c 512 -b 64 -ub 64 $LM"

# host memory, before and after every arm. The 14 GB card host serves a
# 16.68 GiB 27B mmap out of page cache, so a handful of back-to-back 27B loads
# wedges it (h26/h27 recorded it; h28 reproduced it — the host keeps answering
# ping while sshd cannot complete a banner exchange, and only a reboot clears
# it). Loud on purpose: a shrinking MemAvailable is the warning shot.
mem() { # tag
    free -m | awk -v t="$1" '/^Mem:/  {printf "--- mem %s: used %d MB, avail %d MB, cached %d MB ---\n", t, $3, $7, $6}
                             /^Swap:/ {printf "--- swap %s: used %d MB ---\n", t, $3}'
}

# greedy 16-token generation for the correctness stages. Written once, before
# the case: the first version had a copy per stage and they drifted.
#   gen <outfile> [ENV=VAL ...] -- llama-cli args
gen() {
    local _out="$1"; shift
    local -a _e=()
    while [ "$1" != "--" ]; do _e+=("$1"); shift; done
    shift
    env "${_e[@]}" timeout 300 ./llama-cli "$@" -p France -n 16 --temp 0 -st \
        </dev/null > "$_out.log" 2>&1
    sed -n '/^> France$/,/^Exiting/p' "$_out.log" \
        | grep -v -E 't/s|llama_perf|^[[:space:]]*$|^Exiting|^> France' > "$_out"
    # a "-ngl 0" arm that still shows the batch launcher initialising did NOT
    # run on the CPU, and its text proves nothing about the device
    if grep -q "ggml-gaudi: batch mode" "$_out.log" 2>/dev/null; then
        echo "  note: $_out engaged the GAUDI backend"
    fi
    if [ ! -s "$_out" ]; then
        echo "!! EMPTY GENERATION ($_out) — last 12 lines of its log:"
        tail -12 "$_out.log" | sed 's/^/  ! /'
        return 1
    fi
}
check() { # tag ref_out cand_out
    if diff -q "$2" "$3" >/dev/null 2>&1; then
        echo "  $1: MATCH (byte-identical)"
    else
        echo "  $1: DIFF"
        diff "$2" "$3" | head -12 | sed 's/^/  /'
    fi
}

# CPU-reference wrapper: 6 GB of virtual address space, so a runaway
# materialisation fails in the process instead of on the host.
gen_cpu() {
    ( ulimit -v 6291456 2>/dev/null || true; gen "$@" )
}

# greps its own output, so it must FAIL LOUDLY: h27 lost three card runs to a
# script whose grep swallowed the error line
bench() { # tag [VAR=VAL ...] -- llama-bench args
    local tag="$1"; shift
    local -a envs=()
    while [ "$1" != "--" ]; do envs+=("$1"); shift; done
    shift
    echo "=== $tag ==="
    mem "before $tag"
    local log="/tmp/h28_$tag.log"
    if ! env "${envs[@]}" ./llama-bench "$@" >"$log" 2>&1; then
        echo "!! $tag exited nonzero — last 20 lines:"
        tail -20 "$log"
        return 1
    fi
    # NB the row is `| <model> | ... |      pp32 |  641.71 ± ... |` — a pattern
    # anchored on "| pp32 " matches nothing and silently turns every arm into
    # a "no rows" failure (h28 core run: the data was fine, the grep was not).
    if ! grep -E '\| +(pp[0-9]+|tg[0-9]+) +\| +[0-9]' "$log"; then
        echo "!! $tag printed no pp/tg row — last 25 lines:"
        tail -25 "$log"
        mem "after $tag (FAILED)"
        return 1
    fi
    mem "after $tag"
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
        grep -E '\| +(pp[0-9]+|tg[0-9]+) +\| +[0-9]' /tmp/h28_pp32.log || tail -10 /tmp/h28_pp32.log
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
gate)
    # session gates, 1B half (the probe knobs are default-off, so these must
    # not move). The 27B half is gate27: its stage is eight 16.68 GiB loads and
    # that is the whole per-invocation budget.
    echo "=== card MUL_MAT op gate ==="
    ./test-backend-ops -b GAUDI0 -o MUL_MAT 2>&1 \
        | grep -E "Backend |tests passed|backends passed|Skipping" | head -8
    bench gate_1B_q8_0 -- $A1
    bench gate_1B_q4_k_m -- -m $MQ4K -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    echo "=== 1B Q8_0 determinism, 8 runs ==="
    P1_MODEL=$M1 P1_RUNS=8 P1_TOK=64 ./p1_race.sh
    ;;
census)
    # h28 item 2 input: how many chunks a pass is made of, and how many of them
    # are the ordering carrier. A carrier redesign (fewer publish/wait chunks)
    # is only worth what this ratio says.
    # 1B only: the 27B arms live in `census27` because each one is a 16.68 GiB
    # load on a 14 GB host, and a stage that stacks four of them wedges it.
    for tag_args in "1B_pp|-m $M1 -p 32 -n 0 -ngl 99 -nkvo 0 -r 1" \
                    "1B_tg|-m $M1 -p 1 -n 16 -ngl 99 -nkvo 0 -r 1"; do
        tag="${tag_args%%|*}"
        args="${tag_args#*|}"
        echo "=== census $tag ==="
        if GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench $args >"/tmp/h28_census_$tag.log" 2>&1; then
            grep -E "chunks:|graphs deferred" "/tmp/h28_census_$tag.log" || {
                echo "!! no census line — last 15 lines:"; tail -15 "/tmp/h28_census_$tag.log"; }
        else
            echo "!! census $tag failed — last 20 lines:"; tail -20 "/tmp/h28_census_$tag.log"
        fi
    done
    # and the same counters per carrier arm on one shape, so the decomposition
    # can be read against WHERE the time went (wait bucket = device + queueing)
    for arm in shipped nospin noorder; do
        case "$arm" in
            shipped) extra=() ;;
            nospin)  extra=(GGML_GAUDI_ORDER_NOSPIN=1) ;;
            noorder) extra=(GGML_GAUDI_BATCH_NOORDER=1) ;;
        esac
        echo "=== timing 1B tg16 $arm ==="
        if env "${extra[@]}" GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M1" -p 1 -n 16 \
                -ngl 99 -nkvo 0 -r 1 >"/tmp/h28_t_$arm.log" 2>&1; then
            grep -E "\[gaudi-timing\]" "/tmp/h28_t_$arm.log" \
                || { echo "!! no timing line — tail:"; tail -12 "/tmp/h28_t_$arm.log"; }
        else
            echo "!! timing $arm failed — last 15 lines:"; tail -15 "/tmp/h28_t_$arm.log"
        fi
    done
    ;;
text)
    # Token-generation correctness, per model. Greedy, temp 0, same prompt.
    #   1B: device (default) vs -ngl 0 (whole model on the host CPU) — the
    #       strongest check available, and the models are 1.22 GiB so the CPU
    #       arm fits on the 14 GB card host.
    #   27B: cannot run on the CPU (16.68 GiB of weights), so the reference is
    #       the same device run with attention on the CPU tower
    #       (GGML_GAUDI_ATTN=0), i.e. everything but the fused FA kernel is
    #       unchanged; plus the text is printed to be read.
    echo "=== 1B Q8_0: device vs CPU backend (all claims off) ==="
    gen /tmp/t_1b_dev.txt -- $A1_T
    gen_cpu /tmp/t_1b_cpu.txt -- $A1_CPU
    check "1B Q8_0 device vs CPU" /tmp/t_1b_cpu.txt /tmp/t_1b_dev.txt
    echo "  --- device text ---"; sed 's/^/  | /' /tmp/t_1b_dev.txt

    echo "=== 1B Q4_K_M: device vs CPU backend (all claims off) ==="
    gen /tmp/t_1bk_dev.txt -- $AK_T
    gen_cpu /tmp/t_1bk_cpu.txt -- $AK_CPU
    check "1B Q4_K_M device vs CPU" /tmp/t_1bk_cpu.txt /tmp/t_1bk_dev.txt
    echo "  --- device text ---"; sed 's/^/  | /' /tmp/t_1bk_dev.txt

    ;;
all)
    "$0" census || true
    "$0" text   || true
    "$0" pp32   || true
    ;;
loadmode)
    # How much does the load mode cost, and what does it buy on a 14 GB host?
    # 1B only on purpose (1.22 GiB): this is a loader question, not a model one.
    for m in auto mmap dio; do
        echo "=== loadmode $m ==="
        mem "before $m"
        if ./llama-bench -m "$M1" -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 -lm "$m"                 >"/tmp/h28_lm_$m.log" 2>&1; then
            grep -E '\| +(pp[0-9]+|tg[0-9]+) +\| +[0-9]' "/tmp/h28_lm_$m.log"                 || tail -10 "/tmp/h28_lm_$m.log"
            grep -E "load_mode =" "/tmp/h28_lm_$m.log" | head -1
        else
            echo "!! loadmode $m failed — last 15 lines:"; tail -15 "/tmp/h28_lm_$m.log"
        fi
        mem "after $m"
    done
    ;;
census27)
    # the 27B Q4_0's census, alone in its own stage: keep the per-invocation
    # 27B load count low (stacking them wedged the host in h28)
    for tag_args in "27B_pp|-m $M27 -p 32 -n 0 -ngl 99 -nkvo 1 -r 1" \
                    "27B_tg|-m $M27 -p 1 -n 16 -ngl 99 -nkvo 1 -r 1"; do
        tag="${tag_args%%|*}"
        args="${tag_args#*|}"
        echo "=== census $tag ==="
        mem "before $tag"
        if GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench $args >"/tmp/h28_census_$tag.log" 2>&1; then
            grep -E "chunks:|graphs deferred" "/tmp/h28_census_$tag.log" || {
                echo "!! no census line — last 15 lines:"; tail -15 "/tmp/h28_census_$tag.log"; }
        else
            echo "!! census $tag failed — last 20 lines:"; tail -20 "/tmp/h28_census_$tag.log"
        fi
        mem "after $tag"
    done
    ;;

text27)
    # the 27B Q4_0's token-generation check, its own stage (its two llama-cli
    # runs are two more full-model loads; see census27)
    mem "before 27B text"
    echo "=== 27B Q4_0: device FA vs CPU-tower attention (same weights) ==="
    gen /tmp/t_27b_dev.txt -- $A27_T
    gen /tmp/t_27b_noattn.txt GGML_GAUDI_ATTN=0 -- $A27_T
    check "27B FA vs CPU-attention" /tmp/t_27b_noattn.txt /tmp/t_27b_dev.txt
    echo "  --- device text ---"; sed 's/^/  | /' /tmp/t_27b_dev.txt
    mem "after 27B text"
    ;;

gate27)
    bench gate_27B -- $A27
    echo "=== 27B Q4_0 determinism, 8 runs ==="
    P1_MODEL=$M27 P1_RUNS=8 P1_TOK=16 ./p1_race.sh -nkvo -c 512 -b 64 -ub 64
    ;;

all27)
    "$0" census27 || true
    "$0" text27   || true
    ;;
*)
    echo "unknown stage '$stage' (smoke|core|arenaoff|pp32|census|census27|text|text27|all|all27|loadmode|gate|gate27)"
    exit 1
    ;;
esac

echo "### h28 probe stage '$stage' done"
