#!/bin/bash
# h37 probe - item 0: the single kernel under an 8-record descriptor (one
# experiment, then the pair is decided); item 1: the delta block with the raw
# projections kept live as extra srcs of the GDN.
#
#   ./h37_probe.sh <arm>
#
#   smoke       canary before/after + a 1B bench (first contact)
#   device      attestation: the run really executed on the Gaudi2, not the mock
#   d4chk       27B fused-vs-single self-check (CHECK=1), the h36 columns
#   d4chk8      the h37 experiment: the SAME check with CHECK=3, which also
#               launches the single kernel under an 8-record descriptor; run
#               with BATCH=0 (see the check block's comment). `s8 bad 0` says
#               the launch form's record count is not the pair's defect.
#   d4chk1b     the shipped Q8_0 D4 default (must stay 49/49)
#   gdnchk      item 1: the block vs the unfused chain, in-run, CHECK=1
#   gdnchk2     the same with the carrier drained before the block (CHECK=2)
#   gdnfall     the fallback falsifier: one claim off (UNARY) with the block on
#   gdntext     16-token greedy, block on vs off (text gate; NOT a bit gate)
#   gdnbench    the 27B block on/off A/B
#   gates1      1B Q8_0 + Q4_K_M controls, card MUL_MAT op gate, determinism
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
    if ./test-backend-ops test -o ADD -b GAUDI0 >/tmp/h37_canary.log 2>&1; then
        grep -E "ADD.*OK|tests passed" /tmp/h37_canary.log | tail -2
    else
        echo "!! CANARY FAILED — last 20 lines:"; tail -20 /tmp/h37_canary.log; return 1
    fi
    ./test-backend-ops test -o ADD -b GAUDI0 >/tmp/h37_canary2.log 2>&1
    attest /tmp/h37_canary2.log || return 1
}
bench() { # tag [ENV=VAL ...] -- llama-bench args
    local tag="$1"; shift
    local -a envs=()
    while [ "$1" != "--" ]; do envs+=("$1"); shift; done
    shift
    echo "=== $tag ==="
    local log="/tmp/h37_$tag.log"
    if ! env "${envs[@]}" ./llama-bench "$@" >"$log" 2>&1; then
        echo "!! $tag exited nonzero — last 20 lines:"; tail -20 "$log"; return 1
    fi
    grep -E '\| +(pp[0-9]+|tg[0-9]+) +\| +[0-9]' "$log" | sed 's/^/  /'
    grep -E "\[gaudi-gdnblk\]|fused delta-net block" "$log" | head -4 | sed 's/^/  /'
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

# the self-check: one 27B run, all fused pairs compared in-run. CHECK=3 adds
# the 8-record single-kernel experiment; CHECK=1 (the h36 default) does not
# issue it, so a batch-mode run can never wait on an unpublished word.
d4chk_arm() { # tag CHECK_VALUE [ENV=VAL ...]
    local tag="$1" cv="$2"; shift 2
    mem "before $tag"
    env GGML_GAUDI_D4_Q4_CHECK=$cv GGML_GAUDI_D4_Q4=1 "$@" \
        timeout 600 ./llama-cli -m $M27 -c 512 -p France -n 1 -ngl 99 -nkvo $LM -st --temp 0 \
        </dev/null >/tmp/h37_$tag.log 2>&1
    local _n _bad _ctl _frun _p0u _p0g _p1u _swap _dup _dupr _s8
    _n=$(grep -c 'gaudi-d4chk' /tmp/h37_$tag.log)
    _bad=$(grep 'gaudi-d4chk' /tmp/h37_$tag.log | grep -cE 'up bad [1-9]|gate bad [1-9]')
    _ctl=$(grep 'gaudi-d4chk' /tmp/h37_$tag.log | grep -cE 'ctl bad [1-9]')
    _frun=$(grep 'gaudi-d4chk' /tmp/h37_$tag.log | grep -cE 'frun bad [1-9]')
    _swap=$(grep 'gaudi-d4chk' /tmp/h37_$tag.log | grep -cE 'swap [1-9]')
    _p0u=$(grep 'gaudi-d4chk' /tmp/h37_$tag.log | grep -cE 'p0u [1-9]')
    _p0g=$(grep 'gaudi-d4chk' /tmp/h37_$tag.log | grep -cE 'p0g [1-9]')
    _p1u=$(grep 'gaudi-d4chk' /tmp/h37_$tag.log | grep -cE 'p1u [1-9]')
    _dup=$(grep 'gaudi-d4chk' /tmp/h37_$tag.log | grep -cE 'dup bad [1-9]')
    _dupr=$(grep 'gaudi-d4chk' /tmp/h37_$tag.log | grep -cE 'dup bad [0-9]+ ref [1-9]')
    _s8=$(grep 'gaudi-d4chk' /tmp/h37_$tag.log | grep -cE 's8 bad [1-9]')
    echo "  [$tag] self-checks: $_n   fused!=single: $_bad   ctl fail: $_ctl   frun fail: $_frun"
    echo "  [$tag] swap: $_swap   p0u fail: $_p0u   p0g fail: $_p0g   p1u fail: $_p1u"
    echo "  [$tag] dup-halves-differ: $_dup   dup-vs-single-ref: $_dupr   s8-record fails: $_s8"
    echo "  --- first 4 ---"
    grep 'gaudi-d4chk' /tmp/h37_$tag.log | head -4 | sed 's/^.*\[gaudi-d4chk\]/  /'
    echo "  --- first 4 that differ (fused != single) ---"
    grep 'gaudi-d4chk' /tmp/h37_$tag.log | grep -E 'up bad [1-9]|gate bad [1-9]' | head -4 | sed 's/^.*\[gaudi-d4chk\]/  /'
    echo "  --- first 4 with an s8 failure ---"
    grep 'gaudi-d4chk' /tmp/h37_$tag.log | grep -E 's8 bad [1-9]' | head -4 | sed 's/^.*\[gaudi-d4chk\]/  /'
    cp /tmp/h37_$tag.log "$OUT/h37_$tag.$REV.log" 2>/dev/null || true
    mem "after $tag"
}

gdnchk_arm() { # tag CHECK_VALUE [ENV=VAL ...]
    local tag="$1" cv="$2"; shift 2
    mem "before $tag"
    env GGML_GAUDI_GDN_BLOCK=1 GGML_GAUDI_GDN_BLOCK_CHECK=$cv "$@" timeout 900 ./llama-cli \
        -m $M27 -c 512 -p France -n 1 -ngl 99 -nkvo $LM -st --temp 0 \
        </dev/null >/tmp/h37_$tag.log 2>&1
    local _n _bad _first
    _n=$(grep -c 'gaudi-gdnblk.*attn bad' /tmp/h37_$tag.log)
    _bad=$(grep 'gaudi-gdnblk.*attn bad' /tmp/h37_$tag.log | grep -cE 'attn bad [1-9]|state bad [1-9]')
    _first=$(grep -c 'gaudi-gdnblk.*first attn mismatch' /tmp/h37_$tag.log)
    echo "  [$tag] blocks compared: $_n   with a mismatch: $_bad   first-mismatch lines: $_first"
    grep 'gaudi-gdnblk' /tmp/h37_$tag.log | head -12 | sed 's/^.*\[gaudi-gdnblk\]/  /'
    grep 'gaudi-gdnblk.*attn bad' /tmp/h37_$tag.log | grep -E 'attn bad [1-9]|state bad [1-9]' | head -4 | sed 's/^.*\[gaudi-gdnblk\]/  !! /'
    cp /tmp/h37_$tag.log "$OUT/h37_$tag.$REV.log" 2>/dev/null || true
    mem "after $tag"
}

stage="${1:-smoke}"
echo "### h37 probe stage: $stage ($(date -u +%Y-%m-%dT%H:%M:%SZ))  rev $REV"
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
d4chk)      d4chk_arm d4chk 1 ;;
d4chkb0)
    # the h36 control, re-run on this build: CHECK=1 with no batch carrier.
    # Compare with d4chk8 (same mode, one extra scratch slice for s8).
    d4chk_arm d4chkb0 1 GGML_GAUDI_BATCH=0
    ;;
d4chk8)
    # item 0, the one experiment: the single kernel under an 8-record
    # descriptor. Per-op mode is mandatory (the trailing mail records are
    # empty by construction, so the single kernel cannot publish; under the
    # batch carrier that op's word would never arrive).
    d4chk_arm d4chk8 3 GGML_GAUDI_BATCH=0
    ;;
d4chk1b)
    GGML_GAUDI_D4_Q4_CHECK=1 GGML_GAUDI_D4=1 ./llama-cli -m $M1 -c 512 -p France -n 2 \
        -ngl 99 $LM -st --temp 0 </dev/null >/tmp/h37_d4chk1b.log 2>&1
    _n=$(grep -c 'gaudi-d4chk' /tmp/h37_d4chk1b.log)
    _bad=$(grep 'gaudi-d4chk' /tmp/h37_d4chk1b.log | grep -cE 'up bad [1-9]|gate bad [1-9]')
    _ctl=$(grep 'gaudi-d4chk' /tmp/h37_d4chk1b.log | grep -cE 'ctl bad [1-9]')
    echo "  1B Q8_0 self-checks: $_n   fused!=single: $_bad   ctl fail: $_ctl"
    grep 'gaudi-d4chk' /tmp/h37_d4chk1b.log | head -2 | sed 's/^.*\[gaudi-d4chk\]/  /'
    cp /tmp/h37_d4chk1b.log "$OUT/h37_d4chk1b.$REV.log" 2>/dev/null || true
    ;;
gdnchk)     gdnchk_arm gdnchk 1 ;;
gdnchkb0)
    # the block with the batch carrier OFF (per-op launches, every one
    # synchronized). The D4 pair turned out to be correct in this mode, so
    # this separates "kernel/descriptor" from "batch carrier".
    gdnchk_arm gdnchkb0 1 GGML_GAUDI_BATCH=0
    ;;
gdnchk2)    gdnchk_arm gdnchk2 2 ;;
gdnfall)
    # Falsifier 2: disable ONE claim (UNARY) with the block armed. The tower
    # must complete the unfused chain and the 27B must still produce the
    # shipped answer; the block must either fire without the held sigmoid
    # (refused -> replay) or not fire at all.
    gdnchk_arm gdnfall 1 GGML_GAUDI_CLAIM_OFF=UNARY
    ;;
gdntext)
    mem "before gdntext"
    gen /tmp/h37_text_off.txt -- -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM
    gen /tmp/h37_text_on.txt GGML_GAUDI_GDN_BLOCK=1 -- -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM
    check "block on/off text" /tmp/h37_text_off.txt /tmp/h37_text_on.txt
    mem "after gdntext"
    ;;
gdnbench)
    bench gdn_on GGML_GAUDI_GDN_BLOCK=1 -- -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    bench gdn_off -- -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    ;;
gates1)
    echo "=== 1B Q8_0 (shipped default) ==="
    bench g1b -- -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    echo "=== 1B Q4_K_M (shipped default) ==="
    bench g1bk -- -m $MQ4K -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    echo "=== card MUL_MAT op gate ==="
    ./test-backend-ops -b GAUDI0 -o MUL_MAT >/tmp/h37_gate.log 2>&1
    grep -E "tests passed|backends passed" /tmp/h37_gate.log | head -3
    attest /tmp/h37_gate.log || true
    cp /tmp/h37_gate.log "$OUT/h37_gate.$REV.log" 2>/dev/null || true
    echo "=== determinism (default) ==="
    env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL=$M1 P1_RUNS=8 P1_TOK=64 \
        ./p1_race.sh | grep -E "^run |determinism:"
    ;;
*) echo "unknown arm '$stage'"; exit 1 ;;
esac

echo "### h37 probe stage '$stage' done"
