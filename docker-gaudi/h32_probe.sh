#!/bin/bash
# h32 probe — item 0 (trustworthy measurement) and item 1 (the delta tower).
#
# One arm per invocation (the plan's rule: a wedged CS costs one container, so
# never let one arm's hang poison the next). Usage, from the card container:
#   ./h32_probe.sh <arm>
#
#   smoke     canary before/after + a 1B bench (first contact)
#   device    attestation: the run really executed on the Gaudi2, not the mock
#
#   Item 0 — the environment regime.
#   envblock  the child's environment block (entries/bytes) for every arm here,
#             plus paired `GGML_GAUDI_D4=0/1` A/Bs: same entry set, same value
#             length, so the pair is comparable under `-nkvo 1` (h31's rule).
#   kvregime  the 1B `-nkvo 1` tg16 rate in BOTH regimes, labelled (fast = the
#             container's own entry set; slow = one added variable).
#   seams     1B Q8_0 pp32/tg16 with the kernel-name seams cached (h32 item 0).
#             Compare with the h31 baseline 671.37 / 89.23.
#
#   Gates.
#   gates1    1B Q8_0 + Q4_K_M pp32/tg16, card MUL_MAT op gate, determinism.
#   gates27   27B Q4_0 pp32/tg16, own invocation (14 GB host rule).
#   text      device text vs the --stub reference for both 1B models, 16 tokens.
#
#   Item 1 — size the delta tower.
#   sched     GGML_SCHED_DEBUG=2 on 27B decode; the raw dump is copied to
#             $RUN_LOG_PATH/gaudi/ so sched_splits.py --makers can read it.
#   census    the split/op/pass/chunk census for 27B decode (LAUNCH_TIMING).
#   prof27    27B Q4_0 decode profile (needs -DGGML_GAUDI_PROFILING=on); the
#             CSV is copied to $RUN_LOG_PATH/gaudi/ for ggml_prof.py.
#   prof1b    the same for the 1B, as a control.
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
envsz() { # VAR=VAL... -> the child environment's size (same set for all arms)
    env "$@" sh -c 'printf "  envblock: entries %s bytes %s\n" "$(env | wc -l)" "$(env | LC_ALL=C wc -c)"'
}
attest() { # log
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
    if ./test-backend-ops test -o ADD -b GAUDI0 >/tmp/h32_canary.log 2>&1; then
        grep -E "ADD.*OK|tests passed" /tmp/h32_canary.log | tail -2
    else
        echo "!! CANARY FAILED — last 20 lines:"; tail -20 /tmp/h32_canary.log; return 1
    fi
    # and the device attestation, so a silent CPU fallback cannot pass
    ./test-backend-ops test -o ADD -b GAUDI0 >/tmp/h32_canary2.log 2>&1
    attest /tmp/h32_canary2.log || return 1
}
bench() { # tag [ENV=VAL ...] -- llama-bench args
    local tag="$1"; shift
    local -a envs=()
    while [ "$1" != "--" ]; do envs+=("$1"); shift; done
    shift
    echo "=== $tag ==="
    envsz "${envs[@]}"
    local log="/tmp/h32_$tag.log"
    if ! env "${envs[@]}" ./llama-bench "$@" >"$log" 2>&1; then
        echo "!! $tag exited nonzero — last 20 lines:"; tail -20 "$log"; return 1
    fi
    grep -E '\| +(pp[0-9]+|tg[0-9]+) +\| +[0-9]' "$log" | sed 's/^/  /'
    grep -E "\[gaudi-timing\] --- (chunks|publish-on-behalf|quantize|host maps)" "$log" | sed 's/^/  /'
    attest "$log" || echo "  !! $tag did NOT run on the Gaudi2"
    mem "after $tag"
}
pair() { # tag kv VAR -> the same knob at =0 and =1 (identical entry shape)
    local tag="$1" kv="$2" var="$3"
    bench "${tag}_0" "$var=0" -- -m $M1 -p 32 -n 16 -ngl 99 -nkvo "$kv" -r 3 $LM
    bench "${tag}_1" "$var=1" -- -m $M1 -p 32 -n 16 -ngl 99 -nkvo "$kv" -r 3 $LM
}
gen() { # outfile [ENV=VAL ...] -- llama-cli args (text gate)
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
echo "### h32 probe stage: $stage ($(date -u +%Y-%m-%dT%H:%M:%SZ))  rev $REV"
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
envblock)
    # h31's rule: adding ANY environment entry flips 1B -nkvo 1 decode
    # 77-80 -> 55-56; replacing a forwarded knob's value does not. Both arms
    # here take the same knob name and a 1-character value, so they share an
    # entry set and are comparable under -nkvo 1.
    echo "=== the control's own block ==="
    envsz
    echo "=== paired D4 under -nkvo 1 (same entry set) ==="
    pair envpair_kv1 1 GGML_GAUDI_D4
    echo "=== paired D4 under -nkvo 0 (regime-free) ==="
    pair envpair_kv0 0 GGML_GAUDI_D4
    ;;
kvregime)
    # Re-baseline the -nkvo 1 arm: both regimes are legitimate, label them.
    echo "=== fast regime (the container's own entry set, no added var) ==="
    bench kv_fast GGML_GAUDI_D4=1 -- -m $M1 -p 1 -n 16 -ngl 99 -nkvo 1 -r 3 $LM
    echo "=== slow regime (one added variable: A=x) ==="
    bench kv_slow A=x GGML_GAUDI_D4=1 -- -m $M1 -p 1 -n 16 -ngl 99 -nkvo 1 -r 3 $LM
    ;;
seams)
    # h32 item 0: SPLITK + the seven kernel-name seams are now read once.
    # h31 baseline on the same tree: 671.37 / 89.23.
    bench seams_1b -- -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    ;;
gates1)
    echo "=== 1B Q8_0 (shipped default) ==="
    bench g1b -- -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    echo "=== 1B Q4_K_M (shipped default) ==="
    bench g1bk -- -m $MQ4K -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    echo "=== card MUL_MAT op gate ==="
    ./test-backend-ops -b GAUDI0 -o MUL_MAT >/tmp/h32_gate.log 2>&1
    grep -E "tests passed|backends passed" /tmp/h32_gate.log | head -3
    attest /tmp/h32_gate.log || true
    echo "=== determinism (default) ==="
    env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL=$M1 P1_RUNS=8 P1_TOK=64 \
        ./p1_race.sh | grep -E "^run |determinism:"
    ;;
gates27)
    mem "before 27B gate"
    echo "=== 27B Q4_0 (shipped default) ==="
    bench g27 -- -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    mem "after 27B gate"
    ;;
det)
    # h32's host-only env-cache change moved the 64-token canary hash (h17's
    # near-tie at ulp level). Prove both D4 paths agree on the same text.
    for v in 0 1; do
        echo "=== det D4=$v ==="
        env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL=$M1 P1_RUNS=8 P1_TOK=64 \
            GGML_GAUDI_D4=$v ./p1_race.sh | grep -E "^run |determinism:"
    done
    ;;
text)
    STUB="GGML_GAUDI_FAKE=/mnt/build_gaudi/libggml-gaudi-stub.so GGML_GAUDI_STUB_COMPUTE=1 GGML_GAUDI_LAUNCH=auto"
    gen /tmp/h32_t_q8_dev   -- -m $M1 -ngl 99 -nkvo -lm dio
    gen /tmp/h32_t_q8_stub  $STUB -- -m $M1 -ngl 99 -nkvo -lm dio
    gen /tmp/h32_t_q4k_dev  -- -m $MQ4K -ngl 99 -nkvo -lm dio
    gen /tmp/h32_t_q4k_stub $STUB -- -m $MQ4K -ngl 99 -nkvo -lm dio
    check q8_device_vs_stub  /tmp/h32_t_q8_dev  /tmp/h32_t_q8_stub
    check q4k_device_vs_stub /tmp/h32_t_q4k_dev /tmp/h32_t_q4k_stub
    ;;
sched)
    # Item 1: the split structure. The raw dump goes to the fetched log dir so
    # sched_splits.py --makers can attribute every split to its maker.
    echo "=== 27B Q4_0 decode sched dump (GGML_SCHED_DEBUG=2) ==="
    mem "before sched"
    GGML_SCHED_DEBUG=2 ./llama-bench -m $M27 -p 1 -n 8 -ngl 99 -nkvo 1 -r 1 -v $LM \
        >/tmp/h32_sched.log 2>&1
    rc=$?
    echo "  exit $rc; split markers: $(grep -c '## SPLIT' /tmp/h32_sched.log), node lines: $(grep -c 'node #' /tmp/h32_sched.log)"
    cp /tmp/h32_sched.log "$OUT/h32_sched.$REV.log"
    echo "  raw dump -> $OUT/h32_sched.$REV.log"
    mem "after sched"
    ;;
census)
    echo "=== 27B Q4_0 decode census ==="
    mem "before census"
    bench census27 GGML_GAUDI_LAUNCH_TIMING=1 -- -m $M27 -p 1 -n 16 -ngl 99 -nkvo 1 -r 1 $LM
    mem "after census"
    ;;
claim)
    # h21 measured the delta claim set NEGATIVE at 6.1 t/s, on the pre-arena
    # launch path. The carrier has changed a lot since (S13-B/S21 arena, h29
    # publish-on-behalf); re-price it before designing a fused kernel.
    mem "before claims"
    bench claim_off   -- -m $M27 -p 16 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    bench claim_extra GGML_GAUDI_CLAIM_EXTRA=1 -- -m $M27 -p 16 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    bench claim_delta GGML_GAUDI_CLAIM_DELTA=1 -- -m $M27 -p 16 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    bench claim_both  GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_CLAIM_EXTRA=1 -- -m $M27 -p 16 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    mem "after claims"
    ;;
prof27)
    echo "=== 27B Q4_0 profile (needs GGML_GAUDI_PROFILING=on) ==="
    mem "before profile"
    GGML_GAUDI_PROFILE="$OUT/h32_prof27.$REV.csv" \
        ./llama-bench -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 1 $LM 2>&1 \
        | grep -E '\| +(pp32|tg16) +\| +'
    echo "  profile -> $OUT/h32_prof27.$REV.csv ($(wc -l < "$OUT/h32_prof27.$REV.csv" 2>/dev/null) rows)"
    mem "after profile"
    ;;
prof1b)
    echo "=== 1B Q8_0 profile (needs GGML_GAUDI_PROFILING=on) ==="
    GGML_GAUDI_PROFILE="$OUT/h32_prof1b.$REV.csv" \
        ./llama-bench -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 1 $LM 2>&1 \
        | grep -E '\| +(pp32|tg16) +\| +'
    echo "  profile -> $OUT/h32_prof1b.$REV.csv ($(wc -l < "$OUT/h32_prof1b.$REV.csv" 2>/dev/null) rows)"
    ;;
all)
    for a in smoke device envblock kvregime seams gates1 gates27 text sched claim; do "$0" "$a"; done
    ;;
*) echo "unknown arm '$stage' (smoke|device|envblock|kvregime|seams|gates1|gates27|det|text|sched|census|claim|prof27|prof1b|all)"; exit 1 ;;
esac

echo "### h32 probe stage '$stage' done"
