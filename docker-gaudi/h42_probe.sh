#!/bin/bash
# h42 probe - item 0 (is the 1B determinism hash move real, or a build
# artefact?), item 1 (ship the delta claim: the TEXT gate at two prompts and
# pp32/tg16 at the standard shapes), item 2 (the claimed CPY: dependency or
# coherence?), and the regression row that must not move.
#
#   ./h42_probe.sh <arm>
#
#   device    attestation only: /dev/accel + an ADD canary (first contact)
#   det1b     determinism on the 1B Q8_0 (8 runs x 64 tok)
#   det27     determinism on the 27B with the delta claim on (8 runs x 32 tok)
#   text1     item 1.1a: 27B 16-token greedy at `France`, default vs
#             CLAIM_DELTA=1; MATCH/DIFF (2 27B loads)
#   text2     item 1.1b: the same at `The sky is` (2 27B loads)
#   bench     item 1.2: 27B pp32/tg16, claim off vs on
#   controls  the regression row: 1B Q8_0/Q4_K_M, card MUL_MAT, 27B d4chk
#   detcpy    item 2 (DIAGNOSTIC ONLY, must not block the ship): the claimed
#             CPY on the per-op carrier, two runs compared
#   all       det1b + bench + controls only (text1/text2 need their own
#             containers; det27/detcpy add 27B loads too)
#
# BUDGET: the host has 14 GB RAM for a 14.6 GiB 27B -> ~2 27B loads per
# container. Any arm that loads the 27B more than twice is a separate
# invocation (text1/text2 are 2 each; detcpy is 2; det27 is 1).
#
# Carried traps:
#   * the 27B always needs -c (without it llama.cpp allocates the model's full
#     262144-token KV in host RAM: 17 GiB) and -nkvo;
#   * -nkvo is a BOOLEAN FLAG for llama-cli (no value): `-nkvo 1` is only
#     llama-bench syntax, llama-cli would read the `1` as a stray argument;
#   * models live outside build_gaudi/ (the build dir is a mount, not storage);
#   * the card host has 14 GB RAM against a 14.6 GiB 27B -> ~2 27B loads per
#     container. A llama-cli invocation is one load, so the text gate is split
#     into text1/text2 (one prompt each, 2 loads) and `all` is det1b + bench +
#     controls only. det27 and detcpy are likewise standalone; do not chain
#     them, run each arm in its own container;
#   * `run_device.sh --` breaks `;` and `|` in its argument: never pass a
#     compound command after it, pass one arm name.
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
    if ./test-backend-ops test -o ADD -b GAUDI0 >/tmp/h42_canary.log 2>&1; then
        grep -E "ADD.*OK|tests passed" /tmp/h42_canary.log | tail -2
    else
        echo "!! CANARY FAILED - last 20 lines:"; tail -20 /tmp/h42_canary.log; return 1
    fi
    ./test-backend-ops test -o ADD -b GAUDI0 >/tmp/h42_canary2.log 2>&1
    attest /tmp/h42_canary2.log || return 1
}
bench() { # tag [ENV=VAL ...] -- llama-bench args
    local tag="$1"; shift
    local -a envs=()
    while [ "$1" != "--" ]; do envs+=("$1"); shift; done
    shift
    echo "=== $tag ==="
    local log="/tmp/h42_$tag.log"
    if ! env "${envs[@]}" ./llama-bench "$@" >"$log" 2>&1; then
        echo "!! $tag exited nonzero - last 20 lines:"; tail -20 "$log"; return 1
    fi
    grep -E '\| +(pp[0-9]+|tg[0-9]+) +\| +[0-9]' "$log" | sed 's/^/  /'
    attest "$log" || echo "  !! $tag did NOT run on the Gaudi2"
    cp "$log" "$OUT/h42_$tag.$REV.log" 2>/dev/null || true
    mem "after $tag"
}
gen() { # outfile [ENV=VAL ...] -- llama-cli args (text gate, prompt France)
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
genp() { # outfile prompt [ENV=VAL ...] -- llama-cli args (text gate, any prompt)
    local _out="$1" _p="$2"; shift 2
    local -a _e=()
    while [ "$1" != "--" ]; do _e+=("$1"); shift; done
    shift
    env "${_e[@]}" timeout 400 ./llama-cli "$@" -p "$_p" -n 16 --temp 0 -st \
        </dev/null > "$_out.log" 2>&1
    # the prompt is a plain single-line string with no sed metacharacters
    sed -n "/^> $_p\$/,/^Exiting/p" "$_out.log" \
        | grep -v -E 't/s|llama_perf|^[[:space:]]*$|^Exiting|^> ' > "$_out"
    if [ ! -s "$_out" ]; then
        echo "!! EMPTY GENERATION ($_out) - last 12 lines:"; tail -12 "$_out.log" | sed 's/^/  ! /'
        return 1
    fi
}
check() {
    if diff -q "$2" "$3" >/dev/null 2>&1; then echo "  $1: MATCH (byte-identical)"
    else echo "  $1: DIFF"; diff "$2" "$3" | head -12 | sed 's/^/  /'; fi
}

# the self-check: one 27B run, all fused pairs compared in-run (copied from
# h38_probe.sh; the "fused!=single" count is the gate, expected 0).
d4chk_arm() { # tag CHECK_VALUE [ENV=VAL ...]
    local tag="$1" cv="$2"; shift 2
    mem "before $tag"
    env GGML_GAUDI_D4_Q4_CHECK=$cv GGML_GAUDI_D4_Q4=1 "$@" \
        timeout 600 ./llama-cli -m $M27 -c 512 -p France -n 1 -ngl 99 -nkvo $LM -st --temp 0 \
        </dev/null >/tmp/h42_$tag.log 2>&1
    local _n _bad _ctl _frun _p0u _p0g _p1u _swap _dup _dupr _s8
    _n=$(grep -c 'gaudi-d4chk' /tmp/h42_$tag.log)
    _bad=$(grep 'gaudi-d4chk' /tmp/h42_$tag.log | grep -cE 'up bad [1-9]|gate bad [1-9]')
    _ctl=$(grep 'gaudi-d4chk' /tmp/h42_$tag.log | grep -cE 'ctl bad [1-9]')
    _frun=$(grep 'gaudi-d4chk' /tmp/h42_$tag.log | grep -cE 'frun bad [1-9]')
    _swap=$(grep 'gaudi-d4chk' /tmp/h42_$tag.log | grep -cE 'swap [1-9]')
    _p0u=$(grep 'gaudi-d4chk' /tmp/h42_$tag.log | grep -cE 'p0u [1-9]')
    _p0g=$(grep 'gaudi-d4chk' /tmp/h42_$tag.log | grep -cE 'p0g [1-9]')
    _p1u=$(grep 'gaudi-d4chk' /tmp/h42_$tag.log | grep -cE 'p1u [1-9]')
    _dup=$(grep 'gaudi-d4chk' /tmp/h42_$tag.log | grep -cE 'dup bad [1-9]')
    _dupr=$(grep 'gaudi-d4chk' /tmp/h42_$tag.log | grep -cE 'dup bad [0-9]+ ref [1-9]')
    _s8=$(grep 'gaudi-d4chk' /tmp/h42_$tag.log | grep -cE 's8 bad [1-9]')
    echo "  [$tag] self-checks: $_n   fused!=single: $_bad   ctl fail: $_ctl   frun fail: $_frun"
    echo "  [$tag] swap: $_swap   p0u fail: $_p0u   p0g fail: $_p0g   p1u fail: $_p1u"
    echo "  [$tag] dup-halves-differ: $_dup   dup-vs-single-ref: $_dupr   s8-record fails: $_s8"
    echo "  --- first 4 ---"
    grep 'gaudi-d4chk' /tmp/h42_$tag.log | head -4 | sed 's/^.*\[gaudi-d4chk\]/  /'
    echo "  --- first 4 that differ (fused != single) ---"
    grep 'gaudi-d4chk' /tmp/h42_$tag.log | grep -E 'up bad [1-9]|gate bad [1-9]' | head -4 | sed 's/^.*\[gaudi-d4chk\]/  /'
    echo "  --- first 4 with an s8 failure ---"
    grep 'gaudi-d4chk' /tmp/h42_$tag.log | grep -E 's8 bad [1-9]' | head -4 | sed 's/^.*\[gaudi-d4chk\]/  /'
    cp /tmp/h42_$tag.log "$OUT/h42_$tag.$REV.log" 2>/dev/null || true
    mem "after $tag"
}

# item 0 / the gate's first row: the 1B hash, one container.
do_det1b() {
    echo "=== determinism (1B Q8_0) ==="
    env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL=$M1 P1_RUNS=8 P1_TOK=64 \
        ./p1_race.sh -c 512 | grep -E "^run |determinism:"
}

# item 1's determinism half: the claim path on the 27B. -c is mandatory, and
# -nkvo is bare for llama-cli (p1_race passes its args straight through).
do_det27() {
    echo "=== determinism (27B Q4_0, CLAIM_DELTA=1) ==="
    env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL=$M27 P1_RUNS=8 P1_TOK=32 \
        GGML_GAUDI_CLAIM_DELTA=1 ./p1_race.sh -nkvo -c 512 | grep -E "^run |determinism:"
}

# item 1.1: the two-prompt TEXT gate, split one prompt per container (2 27B
# loads each). text1 is h41's `France` (the prompt the record already has).
# text2 is `The sky is`: a short single-line completion stem that is not a
# country name (so the gate is not two spellings of the same continuation)
# and carries no sed metacharacters.
do_text_one() { # prompt tag
    local _p="$1" _tag="$2"
    mem "before text (2 x 27B loads: $_tag)"
    if ! genp "/tmp/h42_t_cpu_$_tag.txt" "$_p" -- \
        -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM; then
        echo "  [$_p] skipped (no default text)"; return 1
    fi
    if genp "/tmp/h42_t_claim_$_tag.txt" "$_p" GGML_GAUDI_CLAIM_DELTA=1 -- \
        -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM; then
        check "[$_p] default vs CLAIM_DELTA=1" \
            "/tmp/h42_t_cpu_$_tag.txt" "/tmp/h42_t_claim_$_tag.txt"
    else
        echo "  [$_p] default vs CLAIM_DELTA=1: NO CLAIM OUTPUT"
    fi
    echo "  --- [$_p] default ---"; head -4 "/tmp/h42_t_cpu_$_tag.txt" | sed 's/^/  /'
    echo "  --- [$_p] claim   ---"; head -4 "/tmp/h42_t_claim_$_tag.txt" 2>/dev/null | sed 's/^/  /'
    cp "/tmp/h42_t_cpu_$_tag.txt"   "$OUT/h42_t_cpu_$_tag.$REV.txt"   2>/dev/null || true
    cp "/tmp/h42_t_claim_$_tag.txt" "$OUT/h42_t_claim_$_tag.$REV.txt" 2>/dev/null || true
    mem "after text ($_tag)"
}
do_text1() { do_text_one "France" France; }
do_text2() { do_text_one "The sky is" The_sky_is; }

# item 1.2: the claim at the standard shapes, not just h41's pp16/tg8. The
# launch saving has to survive the batch carrier; a flat/negative tg16 makes
# the claim a prefill-only win and the default must be split.
do_bench() {
    bench claim_off -- -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    bench claim_on GGML_GAUDI_CLAIM_DELTA=1 -- -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
}

# the regression row. The 1B numbers must be unmoved (item 1.3), the card
# MUL_MAT gate must stay 532/532, and the 27B pair self-check 0 fused!=single.
do_controls() {
    echo "=== 1B Q8_0 (shipped default) ==="
    bench g1b -- -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    echo "=== 1B Q4_K_M (shipped default) ==="
    bench g1bk -- -m $MQ4K -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    echo "=== card MUL_MAT op gate (expect 532/532) ==="
    ./test-backend-ops -b GAUDI0 -o MUL_MAT >/tmp/h42_gate.log 2>&1
    grep -E "tests passed|backends passed" /tmp/h42_gate.log | head -3
    attest /tmp/h42_gate.log || true
    cp /tmp/h42_gate.log "$OUT/h42_gate.$REV.log" 2>/dev/null || true
    echo "=== d4chk (27B pair, default on; expect 0 fused-vs-single) ==="
    d4chk_arm d4chk 1
}

# item 2 DISCRIMINATOR - DIAGNOSTIC ONLY. The claimed CPY is off by default
# (it is nondeterministic and slower), so this arm must never block the ship.
# Two identical runs on the PER-OP carrier (GGML_GAUDI_BATCH=0): if they
# agree, h41's race is the batch dependency tracker; if not, it is the
# write-back/coherence itself. Two 27B loads, so it is not part of `all`.
do_detcpy() {
    mem "before detcpy (2 x 27B loads)"
    gen /tmp/h42_dp1.txt GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_CLAIM_DELTA_CPY=1 GGML_GAUDI_BATCH=0 -- \
        -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM
    gen /tmp/h42_dp2.txt GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_CLAIM_DELTA_CPY=1 GGML_GAUDI_BATCH=0 -- \
        -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM
    check "claimed CPY per-op run1 vs run2" /tmp/h42_dp1.txt /tmp/h42_dp2.txt
    echo "  --- run1 ---"; head -8 /tmp/h42_dp1.txt | sed 's/^/  /'
    cp /tmp/h42_dp1.txt "$OUT/h42_dp1.$REV.txt" 2>/dev/null || true
    cp /tmp/h42_dp2.txt "$OUT/h42_dp2.$REV.txt" 2>/dev/null || true
    mem "after detcpy"
}

stage="${1:-device}"
echo "### h42 probe stage: $stage ($(date -u +%Y-%m-%dT%H:%M:%SZ))  rev $REV"
mkdir -p "$OUT"

case "$stage" in
device)
    echo "=== hardware attestation ==="
    echo "  /dev/accel: $(ls /dev/accel 2>/dev/null | tr '\n' ' ')"
    canary "attest"
    ;;
det1b)      do_det1b ;;
det27)      do_det27 ;;
text1)      do_text1 ;;
text2)      do_text2 ;;
bench)      do_bench ;;
controls)   do_controls ;;
detcpy)     do_detcpy ;;
# feasible in one container: 1B det + the 2-load bench A/B + the 1-load d4chk.
# text1/text2 must each run in their own container (2 x 27B loads apiece).
all)        do_det1b; do_bench; do_controls ;;
*) echo "unknown arm '$stage'"; exit 1 ;;
esac

echo "### h42 probe stage '$stage' done"
