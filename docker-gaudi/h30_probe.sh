#!/bin/bash
# h30 probe — the quantize diet (D6), priced by a fresh profile.
#
# Usage (from /mnt/build_gaudi, through run_device.sh -- ./h30_probe.sh <stage>):
#   smoke    1B -p 1 -n 1 canary before/after (first contact)
#   prof1b   1B Q8_0 profile (GGML_GAUDI_PROFILE csv) — needs the
#            -DGGML_GAUDI_PROFILING=on build
#   prof27   27B Q4_0 profile, its own invocation (14 GB host rule)
#   census   1B quantize launches per phase + chunk census
#   ab       1B Q8_0 pp32/tg16 D6 on/off (the same-binary A/B)
#   abq4     1B Q4_K_M D6 on/off
#   b27      27B Q4_0 D6 on/off (own invocation)
#   det      1B determinism 8 runs + card MUL_MAT op gate
#   text     1B device text vs the stub reference (16 tokens)
#   gates    det + text
#   device   attestation: the run really executed on the Gaudi2, not the mock
#
# Every device arm runs with GGML_GAUDI_REQUIRE_DEVICE=1, so a missing device
# aborts instead of measuring the CPU: the mock's CPU path produces *identical*
# text, and the h30 determinism/text gates pass on it. `text` overrides this
# per arm (its reference runs are the stub on purpose).
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GGML_GAUDI_REQUIRE_DEVICE=1

M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
MQ4K=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
M27=models/Qwen3.8-27B-q4.gguf
LM="-lm dio"
A1="-m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM"
A27="-m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM"
OUT=/mnt/run_logs/gaudi

mem() { # tag
    free -m | awk -v t="$1" '/^Mem:/  {printf "--- mem %s: used %d MB, avail %d MB, cached %d MB ---\n", t, $3, $7, $6}
                             /^Swap:/ {printf "--- swap %s: used %d MB ---\n", t, $3}'
}
canary() {
    echo "--- canary ($1) ---"
    if ./test-backend-ops test -o ADD -b GAUDI0 >/tmp/h30_canary.log 2>&1; then
        grep -E "ADD.*OK|tests passed" /tmp/h30_canary.log | tail -2
    else
        echo "!! CANARY FAILED — last 20 lines:"; tail -20 /tmp/h30_canary.log; return 1
    fi
}
attest() { # logfile [bench|cli] -> 0 when the Gaudi2 really ran this process
    local log="$1" mode="${2:-bench}" rc=0
    if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$log"; then
        echo "  !! NO DEVICE ATTESTATION — the launcher was not the hlthunk one"; rc=1
    fi
    if grep -q '\[gaudi-device\] MOCK launcher' "$log"; then
        echo "  !! RAN ON THE CPU MOCK — this result is not a Gaudi2 result"; rc=1
    fi
    # the launch census (LAUNCH_TIMING only): a passing text/determinism gate
    # proves nothing about the hardware, the mock CPU-computes to the same bits
    if grep -q '\[gaudi-timing\] --- quantize:' "$log" &&
       ! grep -qE '\[gaudi-timing\] --- quantize: [1-9]' "$log"; then
        echo "  !! NO LAUNCH CENSUS — nothing was dispatched to the device"; rc=1
    fi
    if [ "$mode" = bench ] && ! grep -qE '\| +GAUDI +\|' "$log"; then
        echo "  !! llama-bench backend column is not GAUDI"; rc=1
    fi
    return $rc
}
bench() { # tag [VAR=VAL ...] -- llama-bench args
    local tag="$1"; shift
    local -a envs=()
    while [ "$1" != "--" ]; do envs+=("$1"); shift; done
    shift
    echo "=== $tag ==="
    mem "before $tag"
    local log="/tmp/h30_$tag.log"
    if ! env "${envs[@]}" ./llama-bench "$@" >"$log" 2>&1; then
        echo "!! $tag exited nonzero — last 20 lines:"; tail -20 "$log"; return 1
    fi
    if ! grep -E '\| +(pp[0-9]+|tg[0-9]+) +\| +[0-9]' "$log"; then
        echo "!! $tag printed no pp/tg row — last 25 lines:"; tail -25 "$log"; return 1
    fi
    grep -E "\[gaudi-timing\] --- (chunks|publish-on-behalf|quantize|host maps)" "$log" | sed 's/^/  /'
    attest "$log" || echo "  !! $tag did NOT run on the Gaudi2"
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
    if [ ! -s "$_out" ]; then
        echo "!! EMPTY GENERATION ($_out) — last 12 lines:"; tail -12 "$_out.log" | sed 's/^/  ! /'
        return 1
    fi
}
check() { # tag ref cand
    if diff -q "$2" "$3" >/dev/null 2>&1; then echo "  $1: MATCH (byte-identical)"
    else echo "  $1: DIFF"; diff "$2" "$3" | head -12 | sed 's/^/  /'; fi
}

stage="${1:-smoke}"
echo "### h30 probe stage: $stage ($(date -u +%Y-%m-%dT%H:%M:%SZ))  rev $(cat build_rev.txt)"

case "$stage" in
smoke)
    canary "before"
    bench smoke -- -m $M1 -p 1 -n 1 -ngl 99 -nkvo 0 -r 1 $LM
    canary "after"
    ;;
prof1b)
    # item 0: the fresh profile. --last-graphs on the host side picks the
    # steady state out of it.
    echo "=== 1B Q8_0 profile (pp32 + tg16) ==="
    GGML_GAUDI_PROFILE=$OUT/prof_h30_1b.csv \
        ./llama-bench -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 1 $LM 2>&1 \
        | grep -E '\| +pp32 +\| +|\| +tg16 +\| +'
    echo "profile rows: $(wc -l < $OUT/prof_h30_1b.csv)"
    ;;
prof27)
    # one 27B load per invocation (15.7 GiB on a 14 GB host)
    mem "before 27B profile"
    echo "=== 27B Q4_0 profile (pp32 + tg16) ==="
    GGML_GAUDI_PROFILE=$OUT/prof_h30_27b.csv \
        ./llama-bench -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 1 $LM 2>&1 \
        | grep -E '\| +pp32 +\| +|\| +tg16 +\| +'
    echo "profile rows: $(wc -l < $OUT/prof_h30_27b.csv)"
    mem "after 27B profile"
    ;;
census)
    for tag_args in "1B_pp|-p 32 -n 0 -nkvo 0" "1B_tg|-p 1 -n 16 -nkvo 0"; do
        tag="${tag_args%%|*}"; args="${tag_args#*|}"
        echo "=== census $tag ==="
        if GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m $M1 $args -ngl 99 -r 1 $LM >"/tmp/h30_census_$tag.log" 2>&1; then
            grep -E "chunks:|publish-on-behalf|quantize" "/tmp/h30_census_$tag.log" | sed 's/^/  /'
        else
            echo "!! census $tag failed — last 15 lines:"; tail -15 "/tmp/h30_census_$tag.log"
        fi
    done
    ;;
ab)
    bench ab_1b_d6     GGML_GAUDI_D6=1 GGML_GAUDI_LAUNCH_TIMING=1 -- $A1
    canary "after D6 on"
    bench ab_1b_nod6   GGML_GAUDI_D6=0 GGML_GAUDI_LAUNCH_TIMING=1 -- $A1
    canary "after D6 off"
    ;;
abq4)
    bench ab_1bk_d6   GGML_GAUDI_D6=1 -- -m $MQ4K -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    canary "after Q4_K_M D6 on"
    bench ab_1bk_nod6 GGML_GAUDI_D6=0 -- -m $MQ4K -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    ;;
b27)
    bench b27_d6   GGML_GAUDI_D6=1 GGML_GAUDI_LAUNCH_TIMING=1 -- $A27
    canary "after 27B D6 on"
    bench b27_nod6 GGML_GAUDI_D6=0 GGML_GAUDI_LAUNCH_TIMING=1 -- $A27
    ;;
d6kvo1)
    # the h30 trap, as a regression arm: a *dedicated* device allocation for
    # the cached planes hung the card under -nkvo 1 (both models, first decode
    # graph), while the size-keyed scratch buffers do not. The shipped form must
    # stay green here; a red arm means someone reintroduced the extra buffer.
    bench d6_1b_kvo1_on  GGML_GAUDI_D6=1 -- -m $M1 -p 1 -n 16 -ngl 99 -nkvo 1 -r 1 $LM
    canary "after 1B -nkvo 1 d6 on"
    bench d6_1b_kvo1_off GGML_GAUDI_D6=0 -- -m $M1 -p 1 -n 16 -ngl 99 -nkvo 1 -r 1 $LM
    ;;
device)
    # The correctness verifier for the *hardware*, not the numbers: the mock's
    # CPU compute is bit-identical to the device, so nothing in the text or the
    # determinism hash can tell them apart. This stage proves the launcher.
    echo "=== device attestation (hnsw: require Gaudi2, forbid the mock) ==="
    if ! GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m $M1 -p 8 -n 4 -ngl 99 -nkvo 0 -r 1 $LM             >/tmp/h30_device.log 2>&1; then
        echo "!! the attestation arm failed (a missing device aborts under REQUIRE_DEVICE):"
        tail -20 /tmp/h30_device.log | sed 's/^/  ! /'
        exit 1
    fi
    grep -E '\[gaudi-device\]' /tmp/h30_device.log | sed 's/^/  /'
    grep -E '\[gaudi-timing\] --- (quantize|chunks|host maps)' /tmp/h30_device.log | sed 's/^/  /'
    if attest /tmp/h30_device.log; then
        echo "=== device attestation: PASS (hlthunk launcher on the card) ==="
    else
        echo "=== device attestation: FAIL ==="; exit 1
    fi
    ;;
det)
    echo "=== card MUL_MAT op gate ==="
    ./test-backend-ops -b GAUDI0 -o MUL_MAT 2>&1 \
        | grep -E "Backend |tests passed|backends passed|Skipping" | head -8
    echo "=== 1B Q8_0 determinism, 8 runs ==="
    P1_MODEL=$M1 P1_RUNS=8 P1_TOK=64 ./p1_race.sh
    ;;
text)
    STUB="GGML_GAUDI_FAKE=/mnt/build_gaudi/libggml-gaudi-stub.so GGML_GAUDI_STUB_COMPUTE=1 GGML_GAUDI_LAUNCH=auto"
    for pair in "1b|$M1|Q8_0" "1bk|$MQ4K|Q4_K_M"; do
        k="${pair%%|*}"; rest="${pair#*|}"; mod="${rest%%|*}"; name="${rest#*|}"
        echo "=== 1B $name: device vs stub reference ==="
        gen "/tmp/t_h30_${k}_dev.txt" -- -m "$mod" -ngl 99 $LM
        attest "/tmp/t_h30_${k}_dev.txt.log" cli || echo "  !! 1B $name reference run was NOT on the device"
        gen "/tmp/t_h30_${k}_stub.txt" $STUB -- -m "$mod" -ngl 99 $LM
        grep -q '\[gaudi-device\] MOCK launcher' "/tmp/t_h30_${k}_stub.txt.log"             || echo "  note: the stub reference did NOT take the mock path (check GGML_GAUDI_FAKE)"
        check "1B $name device vs stub" "/tmp/t_h30_${k}_stub.txt" "/tmp/t_h30_${k}_dev.txt"
    done
    ;;
gates)
    "$0" det  || true
    "$0" text || true
    ;;
*)
    echo "unknown stage '$stage' (smoke|prof1b|prof27|census|ab|abq4|b27|d6kvo1|device|det|text|gates)"; exit 1 ;;
esac

echo "### h30 probe stage '$stage' done"
