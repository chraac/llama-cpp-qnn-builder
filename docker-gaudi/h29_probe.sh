#!/bin/bash
# h29 probe — publish-on-behalf, item 1 of plans/h29-carrier-handover.md.
#
#   behalf     (shipped) the next chunk on a queue publishes the previous
#              chunk's word in its prologue; one signal chunk per queue tail
#   signal     GGML_GAUDI_BATCH_PUB=signal — the h28 carrier: one signal chunk
#              per producer partition. The same-binary A/B.
#   waitonly   GGML_GAUDI_PUB_OP=0 — only wait chunks carry a publish (op
#              chunks fall back to the queue-tail signal chunk). Prices the
#              two halves of the carrier.
#
# Usage (from /mnt/build_gaudi, through run_device.sh -- ./h29_probe.sh <stage>):
#   smoke   1B -p 1 -n 1: behalf vs signal, canary between (first contact)
#   ab      1B Q8_0 pp32/tg16: behalf / signal / waitonly + the chunk census
#   abq4    1B Q4_K_M pp32/tg16: behalf / signal (the second model shape)
#   det     1B determinism 8 runs (behalf) + the card MUL_MAT op gate
#   text    1B Q8_0 + Q4_K_M device vs a CPU (-ngl 0) reference, 16 tokens
#   b27     27B Q4_0 pp32/tg16 behalf vs signal (ONE model per invocation —
#           the 14 GB host rule)
#   gates   det + text in one container
#
# Memory: the card host is 14 GB and the 27B is 15.7 GiB, so `b27` is its own
# invocation and nothing else may run with it (h26-h28 wedged the host twice).
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels

M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
MQ4K=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
M27=models/Qwen3.8-27B-q4.gguf
LM="-lm dio"
A1="-m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM"
A27="-m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM"

mem() { # tag
    free -m | awk -v t="$1" '/^Mem:/  {printf "--- mem %s: used %d MB, avail %d MB, cached %d MB ---\n", t, $3, $7, $6}
                             /^Swap:/ {printf "--- swap %s: used %d MB ---\n", t, $3}'
}
canary() {
    echo "--- canary ($1) ---"
    if ./test-backend-ops test -o ADD -b GAUDI0 >/tmp/h29_canary.log 2>&1; then
        grep -E "ADD.*OK|tests passed" /tmp/h29_canary.log | tail -2
    else
        echo "!! CANARY FAILED — last 20 lines:"; tail -20 /tmp/h29_canary.log; return 1
    fi
}
bench() { # tag [VAR=VAL ...] -- llama-bench args
    local tag="$1"; shift
    local -a envs=()
    while [ "$1" != "--" ]; do envs+=("$1"); shift; done
    shift
    echo "=== $tag ==="
    mem "before $tag"
    local log="/tmp/h29_$tag.log"
    if ! env "${envs[@]}" ./llama-bench "$@" >"$log" 2>&1; then
        echo "!! $tag exited nonzero — last 20 lines:"; tail -20 "$log"; return 1
    fi
    if ! grep -E '\| +(pp[0-9]+|tg[0-9]+) +\| +[0-9]' "$log"; then
        echo "!! $tag printed no pp/tg row — last 25 lines:"; tail -25 "$log"; return 1
    fi
    # the census line, when the arm ran with LAUNCH_TIMING
    grep -E "\[gaudi-timing\] --- (chunks|publish-on-behalf)" "$log" | sed 's/^/  /'
    mem "after $tag"
}
gen() { # outfile [ENV=VAL ...] -- llama-cli args
    local _out="$1"; shift
    local -a _e=()
    while [ "$1" != "--" ]; do _e+=("$1"); shift; done
    shift
    env "${_e[@]}" timeout 300 ./llama-cli "$@" -p France -n 16 --temp 0 -st \
        </dev/null > "$_out.log" 2>&1
    sed -n '/^> France$/,/^Exiting/p' "$_out.log" \
        | grep -v -E 't/s|llama_perf|^[[:space:]]*$|^Exiting|^> France' > "$_out"
    if grep -q "ggml-gaudi: batch mode" "$_out.log" 2>/dev/null; then
        echo "  note: $_out engaged the GAUDI backend"
    fi
    if [ ! -s "$_out" ]; then
        echo "!! EMPTY GENERATION ($_out) — last 12 lines:"; tail -12 "$_out.log" | sed 's/^/  ! /'
        return 1
    fi
}
check() { # tag ref cand
    if diff -q "$2" "$3" >/dev/null 2>&1; then echo "  $1: MATCH (byte-identical)"
    else echo "  $1: DIFF"; diff "$2" "$3" | head -12 | sed 's/^/  /'; fi
}
gen_cpu() { ( ulimit -v 6291456 2>/dev/null || true; gen "$@" ); }

stage="${1:-ab}"
echo "### h29 probe stage: $stage ($(date -u +%Y-%m-%dT%H:%M:%SZ))  rev $(cat build_rev.txt)"

case "$stage" in
smoke)
    canary "before"
    bench smoke_behalf -- -m $M1 -p 1 -n 1 -ngl 99 -nkvo 0 -r 1 $LM
    canary "after behalf"
    bench smoke_signal GGML_GAUDI_BATCH_PUB=signal -- -m $M1 -p 1 -n 1 -ngl 99 -nkvo 0 -r 1 $LM
    canary "after signal"
    ;;
ab)
    # item 1's falsifier: 1B tg16 >= 88.7 (the NOSPIN bound), prefill flat.
    #
    # GGML_GAUDI_PUB_OP=0 (only wait chunks carry) is NOT an arm: a publish
    # deferred past an op chunk until the pass's tail signal can form a wait
    # cycle across queues and wedge the device (measured, h29). The op-kernel
    # half is required for the carrier to be deadlock-free.
    bench ab_1b_behalf   GGML_GAUDI_LAUNCH_TIMING=1 -- $A1
    canary "after behalf"
    bench ab_1b_signal   GGML_GAUDI_BATCH_PUB=signal GGML_GAUDI_LAUNCH_TIMING=1 -- $A1
    canary "after signal"
    ;;
abq4)
    bench ab_1bk_behalf -- -m $MQ4K -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    canary "after Q4_K behalf"
    bench ab_1bk_signal GGML_GAUDI_BATCH_PUB=signal -- -m $MQ4K -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    canary "after Q4_K signal"
    ;;
det)
    echo "=== card MUL_MAT op gate ==="
    ./test-backend-ops -b GAUDI0 -o MUL_MAT 2>&1 \
        | grep -E "Backend |tests passed|backends passed|Skipping" | head -8
    echo "=== 1B Q8_0 determinism, 8 runs (behalf) ==="
    P1_MODEL=$M1 P1_RUNS=8 P1_TOK=64 ./p1_race.sh
    ;;
text)
    # The reference CPU run CANNOT be `-ngl 0` on this build: even with every
    # layer off the device, the graph allocator asks for an 8 600 MiB "GAUDI
    # Host" compute buffer for a 1.22 GiB model ("allocating 8600.02 MiB:
    # malloc failed", h28/h29) — that is h30 item 3's bug. The reference that
    # works is the CI stub: the same ggml graph, reference CPU math, no device
    # kernels. `h29_probe.sh` runs it in-container; `run_device.sh --stub`
    # reaches the same thing from outside.
    # NB the launcher must go back to AUTO: this script exports
    # GGML_GAUDI_LAUNCH=hlthunk for the device arms, and a stub lib behind the
    # hlthunk launcher produces "GGGG…" (measured). `run_device.sh --stub`
    # gets this for free because it only injects hlthunk on the device path.
    STUB="GGML_GAUDI_FAKE=/mnt/build_gaudi/libggml-gaudi-stub.so GGML_GAUDI_STUB_COMPUTE=1 GGML_GAUDI_LAUNCH=auto"
    for pair in "1b|$M1|Q8_0" "1bk|$MQ4K|Q4_K_M"; do
        k="${pair%%|*}"; rest="${pair#*|}"; mod="${rest%%|*}"; name="${rest#*|}"
        echo "=== 1B $name: device (behalf) vs stub reference ==="
        gen "/tmp/t_h29_${k}_dev.txt" -- -m "$mod" -ngl 99 $LM
        gen "/tmp/t_h29_${k}_stub.txt" $STUB -- -m "$mod" -ngl 99 $LM
        check "1B $name device vs stub" "/tmp/t_h29_${k}_stub.txt" "/tmp/t_h29_${k}_dev.txt"
        echo "  --- device text ---"; sed 's/^/  | /' "/tmp/t_h29_${k}_dev.txt" 2>/dev/null
    done
    ;;
b27)
    # one 27B load per invocation (15.7 GiB on a 14 GB host)
    bench b27_behalf   GGML_GAUDI_LAUNCH_TIMING=1 -- $A27
    canary "after 27B behalf"
    bench b27_signal   GGML_GAUDI_BATCH_PUB=signal GGML_GAUDI_LAUNCH_TIMING=1 -- $A27
    ;;
gates)
    "$0" det  || true
    "$0" text || true
    ;;
deps)
    # item 2: the dependency graph's shape, and whether its cost scales with
    # the cross-queue fan-out. If prefill's (shipped - NOSPIN) gap SHRINKS with
    # fewer partitions, the dependency cost lives in the cross-queue edges, not
    # in the producers.
    for mask in 0x1 0x3 0xf; do
        bench deps_1B_pp32_m$mask GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_TPC_DCORE_MASK=$mask \
            -- -m $M1 -p 32 -n 0 -ngl 99 -nkvo 0 -r 1 $LM
        bench deps_1B_pp32_m$mask_nospin GGML_GAUDI_LAUNCH_TIMING=1 \
            GGML_GAUDI_TPC_DCORE_MASK=$mask GGML_GAUDI_ORDER_NOSPIN=1 \
            -- -m $M1 -p 32 -n 0 -ngl 99 -nkvo 0 -r 1 $LM
    done
    ;;
census)
    # item 2 input + item 1 attribution, per phase, on both models (1B only:
    # the 27B arm is `deps27`, one load per invocation)
    for tag_args in "1B_pp|-m $M1 -p 32 -n 0 -ngl 99 -nkvo 0 -r 1" \
                    "1B_tg|-m $M1 -p 1 -n 16 -ngl 99 -nkvo 0 -r 1"; do
        tag="${tag_args%%|*}"; args="${tag_args#*|}"
        echo "=== census $tag ==="
        if GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench $args >"/tmp/h29_census_$tag.log" 2>&1; then
            grep -E "chunks:|publish-on-behalf|deps:" "/tmp/h29_census_$tag.log" | sed 's/^/  /'
        else
            echo "!! census $tag failed — last 15 lines:"; tail -15 "/tmp/h29_census_$tag.log"
        fi
    done
    ;;
census27)
    # the 27B's dependency census, alone (one 15.7 GiB load)
    for tag_args in "27B_pp|-m $M27 -p 32 -n 0 -ngl 99 -nkvo 1 -r 1" \
                    "27B_tg|-m $M27 -p 1 -n 16 -ngl 99 -nkvo 1 -r 1"; do
        tag="${tag_args%%|*}"; args="${tag_args#*|}"
        echo "=== census $tag ==="
        mem "before $tag"
        if GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench $args >"/tmp/h29_census_$tag.log" 2>&1; then
            grep -E "chunks:|publish-on-behalf|deps:" "/tmp/h29_census_$tag.log" | sed 's/^/  /'
        else
            echo "!! census $tag failed — last 15 lines:"; tail -15 "/tmp/h29_census_$tag.log"
        fi
        mem "after $tag"
    done
    ;;
leak)
    # item 3: a 64-token decode with the host RSS sampled every 250 ms and the
    # arena hash on. Falsifier: RSS slope < 1 MB/token after warmup, arena
    # staged bytes 0 after token 1 (the content-addressed steady state).
    echo "=== leak: 1B Q8_0 -p 1 -n 256 (decode only) ==="
    mem "before leak"
    # decode-only: -p 1 keeps the cold prefill small, -n 256 gives ~3 s of
    # decode at the 1B's ~80 t/s, i.e. enough samples to see a slope
    GGML_GAUDI_IMG_HASH=/tmp/h29_leak_img.csv ./llama-cli -m $M1 -p 1 -n 256 \
        -ngl 99 -nkvo $LM --temp 0 -st </dev/null >/tmp/h29_leak.log 2>&1 &
    _pid=$!
    _rss=/tmp/h29_leak_rss.txt; : > "$_rss"
    while kill -0 $_pid 2>/dev/null; do
        awk '/^VmRSS:/{print $2}' /proc/$_pid/status 2>/dev/null >> "$_rss"
        sleep 0.25
    done
    wait $_pid; _rc=$?
    mem "after leak"
    echo "  llama-cli exit $_rc, $(wc -l < "$_rss") RSS samples (kB)"
    # the plan's falsifier: < 1 MB/token over a decode, so report the LAST
    # quarter of the samples (load + warmup excluded) as a range and a slope
    awk 'NR>10 { if ($1<mn||mn==0) mn=$1; if ($1>mx) mx=$1; s+=$1; n++ }
         END { if (n) printf "  RSS after warmup: min %.1f MB, max %.1f MB, mean %.1f MB over %d samples\n",
                        mn/1024, mx/1024, s/n/1024, n }' "$_rss"
    awk '{ a[NR]=$1 } END {
            q = int(NR*3/4); if (q < 2) q = 1;
            for (i=q+1; i<=NR; i++) { if (mn==0||a[i]<mn) mn=a[i]; if (a[i]>mx) mx=a[i]; s+=a[i]; n++ }
            if (n) printf "  RSS last quarter: min %.1f MB, max %.1f MB, mean %.1f MB over %d samples (range %.2f MB)\n",
                       mn/1024, mx/1024, s/n/1024, n, (mx-mn)/1024 }' "$_rss"
    # the series itself (MB), so the shape — load ramp, plateau, teardown — is
    # readable instead of guessed: a per-token leak is a rising plateau
    awk '{ printf "%.0f ", $1/1024 } END { printf "\n" }' "$_rss" | fold -w 120 | sed 's/^/  RSS MB: /'
    if [ -s /tmp/h29_leak_img.csv ]; then
        awk -F, '{ n++; b+=$2; if ($2==0) z++; if (n>20) { n2++; b2+=$2; if ($2==0) z2++ } } END {
            printf "  arena: %d passes, %d B staged, %d zero-byte passes (%.0f%%), mean %.1f B/pass\n",
                   n, b, z, 100*z/n, b/n;
            if (n2) printf "  arena after pass 20: %d passes, %d B staged, %d zero-byte passes (%.0f%%), mean %.1f B/pass\n",
                   n2, b2, z2, 100*z2/n2, b2/n2 }' /tmp/h29_leak_img.csv
        echo "  first 6 rows (pass,bytes,hash):"; head -6 /tmp/h29_leak_img.csv | sed 's/^/    /'
    else
        echo "  !! no arena rows (GGML_GAUDI_IMG_HASH did not take)"
    fi
    ;;
*)
    echo "unknown stage '$stage' (smoke|ab|abq4|det|text|b27|gates|deps|census|census27|leak)"; exit 1 ;;
esac

echo "### h29 probe stage '$stage' done"
