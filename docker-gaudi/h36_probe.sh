#!/bin/bash
# h36 probe - item 0: close the D4-Q4_0 pair (the duplicate-operand control,
# then the two-loop ELF); item 1: the tower fusion.
#
#   ./h36_probe.sh <arm>
#
#   smoke       canary before/after + a 1B bench (first contact)
#   device      attestation: the run really executed on the Gaudi2, not the mock
#   d4chk       27B fused-vs-single self-check (CHECK=1), with ctl/frun/dup columns
#   d4chk2      d4chk with the TWO-LOOP pair ELF (gemv_q4_0_lanes_gu2)
#   d4chksync   same, but the carrier is drained BEFORE the fused launch (CHECK=2):
#               fused and references read the same bytes by construction
#   d4chkfl     CHECK=1 + one op per pass (FLUSH_EACH)
#   d4chkb0     CHECK=1 + no batch carrier
#   d4chkarena  CHECK=1 + IMG_ARENA=0
#   d4chkpar    CHECK=1 + TPC_PARTS=1
#   d4chkall    CHECK=1 + BATCH_ALLDEPS=1 (order against every earlier op in the
#               pass: if this matches, the defect is a missed dependency edge)
#   d4chk1b     the shipped Q8_0 D4 default (must stay 49/49)
#   gu2gate     card MUL_MAT gate on the two-loop kernel, N=512 (27B shape)
#   gu1gate     card MUL_MAT gate on the one-projection kernel
#               (GGML_GAUDI_Q4_KERNEL=ggml_gemv_q4_0_gu1)
#   gu1bench    1B Q4_0 decode with the gu1 kernel vs the shipped zp kernel
#   gates1      1B Q8_0 + Q4_K_M controls, card MUL_MAT op gate, determinism
#   ab27        the perf A/B (27B Q4_0, D4_Q4=1 vs 0)
#   ab27gu2     the perf A/B with the two-loop kernel on the D4_Q4=1 arm
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GGML_GAUDI_REQUIRE_DEVICE=1

M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1Q4=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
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
    if ./test-backend-ops test -o ADD -b GAUDI0 >/tmp/h36_canary.log 2>&1; then
        grep -E "ADD.*OK|tests passed" /tmp/h36_canary.log | tail -2
    else
        echo "!! CANARY FAILED — last 20 lines:"; tail -20 /tmp/h36_canary.log; return 1
    fi
    ./test-backend-ops test -o ADD -b GAUDI0 >/tmp/h36_canary2.log 2>&1
    attest /tmp/h36_canary2.log || return 1
}
bench() { # tag [ENV=VAL ...] -- llama-bench args
    local tag="$1"; shift
    local -a envs=()
    while [ "$1" != "--" ]; do envs+=("$1"); shift; done
    shift
    echo "=== $tag ==="
    local log="/tmp/h36_$tag.log"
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

# the self-check: one 27B run, all 129 fused pairs compared in-run. Extra env
# entries are appended to the arm's own.
d4chk_arm() { # tag CHECK_VALUE [ENV=VAL ...]
    local tag="$1" cv="$2"; shift 2
    mem "before $tag"
    env GGML_GAUDI_D4_Q4_CHECK=$cv GGML_GAUDI_D4_Q4=1 "$@" \
        timeout 600 ./llama-cli -m $M27 -c 512 -p France -n 1 -ngl 99 -nkvo $LM -st --temp 0 \
        </dev/null >/tmp/h36_$tag.log 2>&1
    local _n _bad _ctl _frun _p0u _p0g _p1u _swap _dup _dupr
    _n=$(grep -c 'gaudi-d4chk' /tmp/h36_$tag.log)
    _bad=$(grep 'gaudi-d4chk' /tmp/h36_$tag.log | grep -cE 'up bad [1-9]|gate bad [1-9]')
    _ctl=$(grep 'gaudi-d4chk' /tmp/h36_$tag.log | grep -cE 'ctl bad [1-9]')
    _frun=$(grep 'gaudi-d4chk' /tmp/h36_$tag.log | grep -cE 'frun bad [1-9]')
    _swap=$(grep 'gaudi-d4chk' /tmp/h36_$tag.log | grep -cE 'swap [1-9]')
    _p0u=$(grep 'gaudi-d4chk' /tmp/h36_$tag.log | grep -cE 'p0u [1-9]')
    _p0g=$(grep 'gaudi-d4chk' /tmp/h36_$tag.log | grep -cE 'p0g [1-9]')
    _p1u=$(grep 'gaudi-d4chk' /tmp/h36_$tag.log | grep -cE 'p1u [1-9]')
    _dup=$(grep 'gaudi-d4chk' /tmp/h36_$tag.log | grep -cE 'dup bad [1-9]')
    _dupr=$(grep 'gaudi-d4chk' /tmp/h36_$tag.log | grep -cE 'dup bad [0-9]+ ref [1-9]')
    echo "  [$tag] self-checks: $_n   fused!=single: $_bad   ctl fail: $_ctl   frun fail: $_frun"
    echo "  [$tag] swap: $_swap   p0u fail: $_p0u   p0g fail: $_p0g   p1u fail: $_p1u"
    echo "  [$tag] dup-halves-differ: $_dup   dup-vs-single-ref: $_dupr"
    echo "  --- first 4 ---"
    grep 'gaudi-d4chk' /tmp/h36_$tag.log | head -4 | sed 's/^.*\[gaudi-d4chk\]/  /'
    echo "  --- first 4 that differ (fused != single) ---"
    grep 'gaudi-d4chk' /tmp/h36_$tag.log | grep -E 'up bad [1-9]|gate bad [1-9]' | head -4 | sed 's/^.*\[gaudi-d4chk\]/  /'
    echo "  --- first 4 with a control failure ---"
    grep 'gaudi-d4chk' /tmp/h36_$tag.log | grep -E 'ctl bad [1-9]|frun bad [1-9]' | head -4 | sed 's/^.*\[gaudi-d4chk\]/  /'
    cp /tmp/h36_$tag.log "$OUT/h36_$tag.$REV.log" 2>/dev/null || true
    mem "after $tag"
}

stage="${1:-smoke}"
echo "### h36 probe stage: $stage ($(date -u +%Y-%m-%dT%H:%M:%SZ))  rev $REV"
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
d4chk2)
    # the TWO-LOOP pair: projection 0 has no (rb - nrb) subtraction at all.
    # 129/129 here names the subtraction as the defect and makes this the
    # shipped form.
    d4chk_arm d4chk2 1 GGML_GAUDI_D4_Q4_KERNEL=ggml_gemv_q4_0_lanes_gu2 ;;
d4chk1p)
    # the PAIR SIGNATURE with ONE body: the fused launch form, single compiled
    # body. Read `up bad`/`p0u` (the gate column is stale by construction).
    d4chk_arm d4chk1p 1 GGML_GAUDI_D4_Q4_KERNEL=ggml_gemv_q4_0_lanes_gu1p ;;
d4chksync)  d4chk_arm d4chksync 2 ;;
d4chkfl)    d4chk_arm d4chkfl 1 GGML_GAUDI_BATCH_FLUSH_EACH=1 ;;
d4chkb0)    d4chk_arm d4chkb0 1 GGML_GAUDI_BATCH=0 ;;
d4chkarena) d4chk_arm d4chkarena 1 GGML_GAUDI_IMG_ARENA=0 ;;
d4chkpar)   d4chk_arm d4chkpar 1 GGML_GAUDI_TPC_PARTS=1 ;;
d4chkall)   d4chk_arm d4chkall 1 GGML_GAUDI_BATCH_ALLDEPS=1 ;;
d4chkw)
    # the walk variant: one index, stepped by NP (no 16 precomputed offsets)
    d4chk_arm d4chkw 1 GGML_GAUDI_D4_Q4_KERNEL=ggml_gemv_q4_0_lanes_guw ;;
d4chk4)
    # the pair with Q8_0's rolled 4-way j body
    d4chk_arm d4chk4 1 GGML_GAUDI_D4_Q4_KERNEL=ggml_gemv_q4_0_lanes_gu4 ;;
d4chkdec)
    # Every layer at n_tok = 1: -p 1 -n 8 makes the prefill one column and
    # each decode step its own 65-layer graph. The France prompt only ever
    # runs layers 0..62 at nt=2 and layer 63 at nt=1, so this is the arm
    # that asks whether the pair is wrong for DECODE too.
    mem "before d4chkdec"
    env GGML_GAUDI_D4_Q4_CHECK=1 GGML_GAUDI_D4_Q4=1 GGML_GAUDI_D4_Q4_KERNEL=ggml_gemv_q4_0_lanes_gu4 timeout 600 ./llama-cli -m $M27 -c 512 -p 1 -n 8 -ngl 99 -nkvo $LM -st --temp 0 </dev/null >/tmp/h36_d4chkdec.log 2>&1
    _n=$(grep -c 'gaudi-d4chk' /tmp/h36_d4chkdec.log)
    _nt1=$(grep -c 'nt 1:' /tmp/h36_d4chkdec.log)
    _bad=$(grep 'gaudi-d4chk' /tmp/h36_d4chkdec.log | grep -cE 'up bad [1-9]|gate bad [1-9]')
    _ctl=$(grep 'gaudi-d4chk' /tmp/h36_d4chkdec.log | grep -cE 'ctl bad [1-9]')
    echo "  [d4chkdec] checks: $_n  (nt=1: $_nt1)  fused!=single: $_bad  ctl fail: $_ctl"
    grep 'gaudi-d4chk' /tmp/h36_d4chkdec.log | grep -E 'bad [1-9]' | head -4 | sed 's/^.*\[gaudi-d4chk\]/  /'
    cp /tmp/h36_d4chkdec.log "$OUT/h36_d4chkdec.$REV.log" 2>/dev/null || true
    mem "after d4chkdec"
    ;;
d4chk1b)
    # The shipped D4 default is the Q8_0 gu kernel (h31). Same self-check.
    GGML_GAUDI_D4_Q4_CHECK=1 GGML_GAUDI_D4=1 ./llama-cli -m $M1 -c 512 -p France -n 2 \
        -ngl 99 $LM -st --temp 0 </dev/null >/tmp/h36_d4chk1b.log 2>&1
    _n=$(grep -c 'gaudi-d4chk' /tmp/h36_d4chk1b.log)
    _bad=$(grep 'gaudi-d4chk' /tmp/h36_d4chk1b.log | grep -cE 'up bad [1-9]|gate bad [1-9]')
    _ctl=$(grep 'gaudi-d4chk' /tmp/h36_d4chk1b.log | grep -cE 'ctl bad [1-9]')
    _frun=$(grep 'gaudi-d4chk' /tmp/h36_d4chk1b.log | grep -cE 'frun bad [1-9]')
    echo "  1B Q8_0 self-checks: $_n   fused!=single: $_bad   ctl fail: $_ctl   frun fail: $_frun"
    grep 'gaudi-d4chk' /tmp/h36_d4chk1b.log | head -2 | sed 's/^.*\[gaudi-d4chk\]/  /'
    cp /tmp/h36_d4chk1b.log "$OUT/h36_d4chk1b.$REV.log" 2>/dev/null || true
    ;;
gu2gate)
    # The two-loop pair through the real decode dispatch: every Q4_0 MUL_MAT
    # shape the card gate covers, against the CPU reference.
    mem "before gu2gate"
    GGML_GAUDI_Q4_KERNEL=ggml_gemv_q4_0_lanes_gu2 \
        ./test-backend-ops test -b GAUDI0 -o MUL_MAT >/tmp/h36_gu2gate.log 2>&1
    grep -E "tests passed|backends passed|FAIL" /tmp/h36_gu2gate.log | head -6 | sed 's/^/  /'
    echo "  Q4_0 cases exercised: $(grep -c 'MUL_MAT.*q4_0' /tmp/h36_gu2gate.log)"
    echo "  failures: $(grep -c 'FAIL' /tmp/h36_gu2gate.log)"
    attest /tmp/h36_gu2gate.log || true
    cp /tmp/h36_gu2gate.log "$OUT/h36_gu2gate.$REV.log" 2>/dev/null || true
    mem "after gu2gate"
    ;;
gu1gate)
    # The one-projection bisector through the real decode dispatch: every Q4_0
    # MUL_MAT shape the card gate covers, against the CPU reference.
    mem "before gu1gate"
    GGML_GAUDI_Q4_KERNEL=ggml_gemv_q4_0_gu1 \
        ./test-backend-ops test -b GAUDI0 -o MUL_MAT >/tmp/h36_gu1gate.log 2>&1
    grep -E "tests passed|backends passed|FAIL" /tmp/h36_gu1gate.log | head -6 | sed 's/^/  /'
    echo "  Q4_0 cases exercised: $(grep -c 'MUL_MAT.*q4_0' /tmp/h36_gu1gate.log)"
    echo "  failures: $(grep -c 'FAIL' /tmp/h36_gu1gate.log)"
    attest /tmp/h36_gu1gate.log || true
    cp /tmp/h36_gu1gate.log "$OUT/h36_gu1gate.$REV.log" 2>/dev/null || true
    mem "after gu1gate"
    ;;
gu1bench)
    # A kernel that only ever launches is not validated; this also proves the
    # gu1 ELF loads and runs inside the model's decode graph.
    bench gu1_1bq4 GGML_GAUDI_Q4_KERNEL=ggml_gemv_q4_0_gu1 -- -m $M1Q4 -p 1 -n 16 -ngl 99 -nkvo 0 -r 2 $LM
    bench zp_1bq4 -- -m $M1Q4 -p 1 -n 16 -ngl 99 -nkvo 0 -r 2 $LM
    ;;
gates1)
    echo "=== 1B Q8_0 (shipped default) ==="
    bench g1b -- -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    echo "=== 1B Q4_K_M (shipped default) ==="
    bench g1bk -- -m $MQ4K -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    echo "=== card MUL_MAT op gate ==="
    ./test-backend-ops -b GAUDI0 -o MUL_MAT >/tmp/h36_gate.log 2>&1
    grep -E "tests passed|backends passed" /tmp/h36_gate.log | head -3
    attest /tmp/h36_gate.log || true
    echo "=== determinism (default) ==="
    env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL=$M1 P1_RUNS=8 P1_TOK=64 \
        ./p1_race.sh | grep -E "^run |determinism:"
    ;;
ab27)
    mem "before ab27"
    bench d4q4_1 GGML_GAUDI_D4_Q4=1 GGML_GAUDI_D4=1 -- -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    bench d4q4_0 GGML_GAUDI_D4_Q4=0 GGML_GAUDI_D4=1 -- -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    mem "after ab27"
    ;;
ab27gu2)
    # The two-loop kernel on the fused arm: the +3.3 % prize if it is correct.
    mem "before ab27gu2"
    bench d4q4_gu2 GGML_GAUDI_D4_Q4=1 GGML_GAUDI_D4=1 \
        GGML_GAUDI_D4_Q4_KERNEL=ggml_gemv_q4_0_lanes_gu2 -- -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    bench d4q4_gu1 GGML_GAUDI_D4_Q4=1 GGML_GAUDI_D4=1 \
        GGML_GAUDI_D4_Q4_KERNEL=ggml_gemv_q4_0_lanes_gu -- -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    bench d4q4_0 -- -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    mem "after ab27gu2"
    ;;
gdnchk)
    # item 1: the delta block, in-run comparison against the unfused chain
    # (CHECK=1). Every firing prints one [gaudi-gdnblk] line: attn/state bad.
    mem "before gdnchk"
    env GGML_GAUDI_GDN_BLOCK=1 GGML_GAUDI_GDN_BLOCK_CHECK=1 GGML_GAUDI_GDN_TRACE=1 timeout 900 ./llama-cli \
        -m $M27 -c 512 -p France -n 1 -ngl 99 -nkvo $LM -st --temp 0 \
        </dev/null >/tmp/h36_gdnchk.log 2>&1
    _n=$(grep -c 'gaudi-gdnblk' /tmp/h36_gdnchk.log)
    _bad=$(grep 'gaudi-gdnblk' /tmp/h36_gdnchk.log | grep -cE 'attn bad [1-9]|state bad [1-9]')
    echo "  [gdnchk] blocks compared: $_n   with a mismatch: $_bad"
    grep 'gaudi-gdnblk' /tmp/h36_gdnchk.log | head -30 | sed 's/^.*\[gaudi-gdnblk\]/  /'
    grep 'gaudi-gdnblk' /tmp/h36_gdnchk.log | grep -E 'attn bad [1-9]|state bad [1-9]' | head -4 | sed 's/^.*\[gaudi-gdnblk\]/  !! /'
    cp /tmp/h36_gdnchk.log "$OUT/h36_gdnchk.$REV.log" 2>/dev/null || true
    mem "after gdnchk"
    ;;
gdnchk2)
    # same, but the carrier is drained before the fused launch (staleness control)
    mem "before gdnchk2"
    env GGML_GAUDI_GDN_BLOCK=1 GGML_GAUDI_GDN_BLOCK_CHECK=2 timeout 900 ./llama-cli \
        -m $M27 -c 512 -p France -n 1 -ngl 99 -nkvo $LM -st --temp 0 \
        </dev/null >/tmp/h36_gdnchk2.log 2>&1
    _n=$(grep -c 'gaudi-gdnblk' /tmp/h36_gdnchk2.log)
    _bad=$(grep 'gaudi-gdnblk' /tmp/h36_gdnchk2.log | grep -cE 'attn bad [1-9]|state bad [1-9]')
    echo "  [gdnchk2] blocks compared: $_n   with a mismatch: $_bad"
    grep 'gaudi-gdnblk' /tmp/h36_gdnchk2.log | head -6 | sed 's/^.*\[gaudi-gdnblk\]/  /'
    cp /tmp/h36_gdnchk2.log "$OUT/h36_gdnchk2.$REV.log" 2>/dev/null || true
    mem "after gdnchk2"
    ;;
gdnbench)
    # the block on/off A/B on the 27B (fused arm = no check)
    bench gdn_on GGML_GAUDI_GDN_BLOCK=1 -- -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    bench gdn_off -- -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    ;;
gdngraph)
    # one decode graph with the per-op trace: what the Gaudi segments contain
    # around a delta layer (segment boundaries are graph_compute calls).
    env GGML_GAUDI_OP_TRACE=1 GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_GDN_BLOCK=1 timeout 900 ./llama-cli         -m $M27 -c 512 -p 1 -n 1 -ngl 99 -nkvo $LM -st --temp 0 </dev/null >/tmp/h36_gdngraph.log 2>&1
    echo "graph_compute calls: $(grep -c 'graph_compute:' /tmp/h36_gdngraph.log)"
    grep -nE "graph_compute: [0-9]+ node|\[gaudi-op\] (UNARY|ADD|MUL|RMS_NORM|SCALE|GATED_DELTA_NET|CPY|GET_ROWS|MUL_MAT)" /tmp/h36_gdngraph.log | head -120 | sed 's/^/  /'
    cp /tmp/h36_gdngraph.log "$OUT/h36_gdngraph.$REV.log" 2>/dev/null || true
    ;;
*) echo "unknown arm '$stage'"; exit 1 ;;
esac

echo "### h36 probe stage '$stage' done"
