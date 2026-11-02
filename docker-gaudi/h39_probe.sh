#!/bin/bash
# h39 probe - item 0 (the delta block's LUT-cache overflow: the gates are now
# their own launches), item 1 (the D4-Q4_0 pair shipped on by default).
#
#   ./h39_probe.sh <arm>
#
#   smoke       canary before/after + a 1B bench (first contact)
#   device      attestation: the run really executed on the Gaudi2, not the mock
#   lut         the block kernel's compile log and disassembly (the LUT gate)
#   ceilings    1B Q8_0: shipped, NOORDER, NOSPIN, shipped again (drift anchor)
#   claim      27B Q4_0: shipped vs CLAIM_DELTA(+EXTRA)
#   d4chk      27B fused-vs-single self-check (CHECK=1)
#   d4chk1b    the shipped Q8_0 D4 default (must stay 49/49)
#   d4text     16-token greedy, pair on vs off (text gate)
#   gdnchk     item 0: the block vs the unfused chain, in-run, CHECK=1
#   gdnchkb0   the same with BATCH=0
#   gdnchk2    the same with the carrier drained before the block (CHECK=2)
#   gdnfall    the fallback falsifier: one claim off (UNARY) with the block on
#   gdntext    16-token greedy, block on vs off (text gate; NOT a bit gate)
#   gdnbench   the 27B block on/off A/B
#   gdnset     gdnchkb0 + gdnchk + gdnchk2 + gdnfall in one container
#   gates1     1B Q8_0 + Q4_K_M controls, card MUL_MAT op gate, determinism
#   final      the close-out: block A/B, pair default vs off, 1B controls,
#              MUL_MAT, d4chk, determinism (1B + 27B)
#   det        determinism only, with -c on every llama-cli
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
    if ./test-backend-ops test -o ADD -b GAUDI0 >/tmp/h38_canary.log 2>&1; then
        grep -E "ADD.*OK|tests passed" /tmp/h38_canary.log | tail -2
    else
        echo "!! CANARY FAILED — last 20 lines:"; tail -20 /tmp/h38_canary.log; return 1
    fi
    ./test-backend-ops test -o ADD -b GAUDI0 >/tmp/h38_canary2.log 2>&1
    attest /tmp/h38_canary2.log || return 1
}
bench() { # tag [ENV=VAL ...] -- llama-bench args
    local tag="$1"; shift
    local -a envs=()
    while [ "$1" != "--" ]; do envs+=("$1"); shift; done
    shift
    echo "=== $tag ==="
    local log="/tmp/h38_$tag.log"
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

# the self-check: one 27B run, all fused pairs compared in-run.
d4chk_arm() { # tag CHECK_VALUE [ENV=VAL ...]
    local tag="$1" cv="$2"; shift 2
    mem "before $tag"
    env GGML_GAUDI_D4_Q4_CHECK=$cv GGML_GAUDI_D4_Q4=1 "$@" \
        timeout 600 ./llama-cli -m $M27 -c 512 -p France -n 1 -ngl 99 -nkvo $LM -st --temp 0 \
        </dev/null >/tmp/h38_$tag.log 2>&1
    local _n _bad _ctl _frun _p0u _p0g _p1u _swap _dup _dupr _s8
    _n=$(grep -c 'gaudi-d4chk' /tmp/h38_$tag.log)
    _bad=$(grep 'gaudi-d4chk' /tmp/h38_$tag.log | grep -cE 'up bad [1-9]|gate bad [1-9]')
    _ctl=$(grep 'gaudi-d4chk' /tmp/h38_$tag.log | grep -cE 'ctl bad [1-9]')
    _frun=$(grep 'gaudi-d4chk' /tmp/h38_$tag.log | grep -cE 'frun bad [1-9]')
    _swap=$(grep 'gaudi-d4chk' /tmp/h38_$tag.log | grep -cE 'swap [1-9]')
    _p0u=$(grep 'gaudi-d4chk' /tmp/h38_$tag.log | grep -cE 'p0u [1-9]')
    _p0g=$(grep 'gaudi-d4chk' /tmp/h38_$tag.log | grep -cE 'p0g [1-9]')
    _p1u=$(grep 'gaudi-d4chk' /tmp/h38_$tag.log | grep -cE 'p1u [1-9]')
    _dup=$(grep 'gaudi-d4chk' /tmp/h38_$tag.log | grep -cE 'dup bad [1-9]')
    _dupr=$(grep 'gaudi-d4chk' /tmp/h38_$tag.log | grep -cE 'dup bad [0-9]+ ref [1-9]')
    _s8=$(grep 'gaudi-d4chk' /tmp/h38_$tag.log | grep -cE 's8 bad [1-9]')
    echo "  [$tag] self-checks: $_n   fused!=single: $_bad   ctl fail: $_ctl   frun fail: $_frun"
    echo "  [$tag] swap: $_swap   p0u fail: $_p0u   p0g fail: $_p0g   p1u fail: $_p1u"
    echo "  [$tag] dup-halves-differ: $_dup   dup-vs-single-ref: $_dupr   s8-record fails: $_s8"
    echo "  --- first 4 ---"
    grep 'gaudi-d4chk' /tmp/h38_$tag.log | head -4 | sed 's/^.*\[gaudi-d4chk\]/  /'
    echo "  --- first 4 that differ (fused != single) ---"
    grep 'gaudi-d4chk' /tmp/h38_$tag.log | grep -E 'up bad [1-9]|gate bad [1-9]' | head -4 | sed 's/^.*\[gaudi-d4chk\]/  /'
    echo "  --- first 4 with an s8 failure ---"
    grep 'gaudi-d4chk' /tmp/h38_$tag.log | grep -E 's8 bad [1-9]' | head -4 | sed 's/^.*\[gaudi-d4chk\]/  /'
    cp /tmp/h38_$tag.log "$OUT/h38_$tag.$REV.log" 2>/dev/null || true
    mem "after $tag"
}

gdnchk_arm() { # tag CHECK_VALUE [ENV=VAL ...]
    local tag="$1" cv="$2"; shift 2
    mem "before $tag"
    env GGML_GAUDI_GDN_BLOCK=1 GGML_GAUDI_GDN_BLOCK_CHECK=$cv "$@" timeout 900 ./llama-cli \
        -m $M27 -c 512 -p France -n 1 -ngl 99 -nkvo $LM -st --temp 0 \
        </dev/null >/tmp/h38_$tag.log 2>&1
    local _n _bad _first
    _n=$(grep -c 'gaudi-gdnblk.*attn bad' /tmp/h38_$tag.log)
    _bad=$(grep 'gaudi-gdnblk.*attn bad' /tmp/h38_$tag.log | grep -cE 'attn bad [1-9]|state bad [1-9]')
    _first=$(grep -c 'gaudi-gdnblk.*first attn mismatch' /tmp/h38_$tag.log)
    echo "  [$tag] blocks compared: $_n   with a mismatch: $_bad   first-mismatch lines: $_first"
    grep 'gaudi-gdnblk' /tmp/h38_$tag.log | head -12 | sed 's/^.*\[gaudi-gdnblk\]/  /'
    grep 'gaudi-gdnblk.*attn bad' /tmp/h38_$tag.log | grep -E 'attn bad [1-9]|state bad [1-9]' | head -4 | sed 's/^.*\[gaudi-gdnblk\]/  !! /'
    cp /tmp/h38_$tag.log "$OUT/h38_$tag.$REV.log" 2>/dev/null || true
    mem "after $tag"
}

do_ceilings() {
    canary "before" || return 1
    mem "before ceilings"
    bench ceil_ship   -- -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    bench ceil_noord  GGML_GAUDI_BATCH_NOORDER=1 -- -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    bench ceil_nospin GGML_GAUDI_ORDER_NOSPIN=1  -- -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    bench ceil_ship2  -- -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
}
do_claim() {
    mem "before claim"
    bench claim_off -- -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    bench claim_on GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_CLAIM_EXTRA=1 -- -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
}
# item 0: one 27B self-check per carrier with every built partition CB written
# out, filtered to the pair kernel. The dumps are classified against the
# .txt sidecars (mail / SO / publish / everything else).
do_cbdump() {
    rm -rf "$OUT/cbdump/perop" "$OUT/cbdump/batch"
    mkdir -p "$OUT/cbdump/perop" "$OUT/cbdump/batch"
    d4chk_arm d4cbdump_b0 1 GGML_GAUDI_BATCH=0 \
        GGML_GAUDI_CB_DUMP=$OUT/cbdump/perop GGML_GAUDI_CB_DUMP_KERNEL=gemv_q4_0_lanes_gu
    d4chk_arm d4cbdump_b1 1 \
        GGML_GAUDI_CB_DUMP=$OUT/cbdump/batch GGML_GAUDI_CB_DUMP_KERNEL=gemv_q4_0_lanes_gu
    echo "  per-op CBs: $(ls "$OUT/cbdump/perop"/*.bin 2>/dev/null | wc -l)" \
         " batch CBs: $(ls "$OUT/cbdump/batch"/*.bin 2>/dev/null | wc -l)"
}

# item 0/2: the batch-feature matrix in ONE container (one 27B load per arm,
# sequentially). Ordered by what the plan calls the prime suspects.
do_d4matrix() {
    d4chk_arm d4chk    1
    d4chk_arm d4chk2   2
    d4chk_arm d4chkfe  1 GGML_GAUDI_BATCH_FLUSH_EACH=1
    d4chk_arm d4chkarena0 1 GGML_GAUDI_IMG_ARENA=0
    d4chk_arm d4chkpub 1 GGML_GAUDI_BATCH_PUB=signal
}
# h38 item 2, round 2: IMG_ARENA=0 was exact, so bisect INSIDE the arena.
do_d4arena() {
    d4chk_arm d4chkverify  1 GGML_GAUDI_ARENA_VERIFY=1
    d4chk_arm d4chkseed    1 GGML_GAUDI_ARENA_SEED=0x51ed270b
    d4chk_arm d4chkscratch 1 GGML_GAUDI_BATCH_SCRATCH_EPOCH=1
    d4chk_arm d4chktrace   1 GGML_GAUDI_BATCH_TRACE=1
}
# h38 item 2 FIX validation: the arena hash collision + byte-verified hits.
do_d4fix() {
    d4chk_arm d4fix_arena 1
    d4chk_arm d4fix_image 1 GGML_GAUDI_IMG_ARENA=0
    GGML_GAUDI_D4_Q4_CHECK=1 GGML_GAUDI_D4=1 ./llama-cli -m $M1 -c 512 -p France -n 2         -ngl 99 $LM -st --temp 0 </dev/null >/tmp/h38_d4fix1b.log 2>&1
    _n=$(grep -c 'gaudi-d4chk' /tmp/h38_d4fix1b.log)
    _bad=$(grep 'gaudi-d4chk' /tmp/h38_d4fix1b.log | grep -cE 'up bad [1-9]|gate bad [1-9]')
    echo "  1B Q8_0 self-checks: $_n   fused!=single: $_bad"
    cp /tmp/h38_d4fix1b.log "$OUT/h38_d4fix1b.$REV.log" 2>/dev/null || true
}
# arena round 3 (after verify/seed/scratch): overlap, graph boundary, tiny passes.
do_d4arena3() {
    d4chk_arm d4chkpipe0 1 GGML_GAUDI_BATCH_PIPE=0
    d4chk_arm d4chkcg0   1 GGML_GAUDI_CROSS_GRAPH=0
    d4chk_arm d4chktiny  1 GGML_GAUDI_BATCH_CHUNKS=16
    d4chk_arm d4chkarena2 2 GGML_GAUDI_IMG_ARENA=0
}

# item 1: the spill-free block's card gate, in the plan's order.
do_gdnset() {
    gdnchk_arm gdnchkb0 1 GGML_GAUDI_BATCH=0
    gdnchk_arm gdnchk 1
    gdnchk_arm gdnchk2 2
    gdnchk_arm gdnfall 1 GGML_GAUDI_CLAIM_OFF=UNARY
}

# h39 close-out: the block A/B and text gate, the D4-Q4_0 pair now shipping by
# DEFAULT (so the A/B is default vs GGML_GAUDI_D4_Q4=0), the 1B controls, the
# op gate and both determinism arms in one container.
do_final() {
    mem "before final"
    bench f_gdn_off -- -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    bench f_gdn_on  GGML_GAUDI_GDN_BLOCK=1 -- -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    bench f_d4_default -- -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    bench f_d4_off  GGML_GAUDI_D4_Q4=0 -- -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    echo "=== 1B Q8_0 (shipped default) ==="
    bench f_1b -- -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    echo "=== 1B Q4_K_M (shipped default) ==="
    bench f_1bk -- -m $MQ4K -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    echo "=== card MUL_MAT op gate ==="
    ./test-backend-ops -b GAUDI0 -o MUL_MAT >/tmp/h39_f_gate.log 2>&1
    grep -E "tests passed|backends passed" /tmp/h39_f_gate.log | head -3
    attest /tmp/h39_f_gate.log || true
    cp /tmp/h39_f_gate.log "$OUT/h39_f_gate.$REV.log" 2>/dev/null || true
    echo "=== d4chk (pair, default on) ==="
    d4chk_arm d4chk 1
    echo "=== d4chk1b (1B Q8_0 pair) ==="
    d4chk1b_arm
    echo "=== determinism (default) ==="
    env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL=$M1 P1_RUNS=8 P1_TOK=64         ./p1_race.sh -c 512 | grep -E "^run |determinism:"
    echo "=== determinism (27B, default = pair on) ==="
    env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL=$M27 P1_RUNS=8 P1_TOK=32         ./p1_race.sh -nkvo -c 512 | grep -E "^run |determinism:"
}

d4chk1b_arm() { # tag [ENV=VAL ...]
    local tag="${1:-d4chk1b}"; shift
    env "$@" GGML_GAUDI_D4_Q4_CHECK=1 GGML_GAUDI_D4=1 ./llama-cli -m $M1 -c 512 -p France -n 2 \
        -ngl 99 $LM -st --temp 0 </dev/null >/tmp/h39_$tag.log 2>&1
    local _n _bad _ctl
    _n=$(grep -c 'gaudi-d4chk' /tmp/h39_$tag.log)
    _bad=$(grep 'gaudi-d4chk' /tmp/h39_$tag.log | grep -cE 'up bad [1-9]|gate bad [1-9]')
    _ctl=$(grep 'gaudi-d4chk' /tmp/h39_$tag.log | grep -cE 'ctl bad [1-9]')
    echo "  [$tag] 1B Q8_0 self-checks: $_n   fused!=single: $_bad   ctl fail: $_ctl"
    grep 'gaudi-d4chk' /tmp/h39_$tag.log | head -2 | sed 's/^.*\[gaudi-d4chk\]/  /'
    cp /tmp/h39_$tag.log "$OUT/h39_$tag.$REV.log" 2>/dev/null || true
}

# item 2: the arena's build bucket, same binary, before/after the pre-build key.
# `build` is reported per launch (one per op chunk); hits must not move.
do_arenakey() {
    for cfg in desc cb; do
        local e=()
        [ "$cfg" = cb ] && e=(GGML_GAUDI_ARENA_KEY=cb)
        echo "=== arena key: $cfg ==="
        env "${e[@]}" GGML_GAUDI_LAUNCH_TIMING=1 timeout 600 ./llama-bench \
            -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 1 $LM >/tmp/h39_key_$cfg.log 2>&1
        grep -E '\| +(pp[0-9]+|tg[0-9]+) +\|' /tmp/h39_key_$cfg.log | sed 's/^/  /'
        grep -E "gaudi-timing\] (build|stage|compute|submit|wait) " /tmp/h39_key_$cfg.log | sed 's/^/  /'
        grep -E "CB arena:.*hits" /tmp/h39_key_$cfg.log | sed 's/^/  /'
        cp /tmp/h39_key_$cfg.log "$OUT/h39_key_$cfg.$REV.log" 2>/dev/null || true
        mem "after key_$cfg"
    done
}

# the block kernel's local signals, read from the build artifacts that were
# synced with the binaries: the LUT-cache warning (it was the h38 defect) and
# the VLM spill count.
do_lut() {
    local d=/mnt/build_gaudi/kernels
    echo "=== compile log ==="
    if [ -f "$d/gdn_block_f32_gaudi2.compile.txt" ]; then
        cat "$d/gdn_block_f32_gaudi2.compile.txt" | sed 's/^/  /'
        if grep -q "exceeds LUT cache capacity" "$d/gdn_block_f32_gaudi2.compile.txt"; then
            echo "  !! LUT-CACHE OVERFLOW PRESENT"
        else
            echo "  LUT warning: absent (good)"
        fi
    else
        echo "  !! no compile log at $d/gdn_block_f32_gaudi2.compile.txt"
    fi
    echo "=== disassembly signals ==="
    if [ -f "$d/gdn_block_f32_gaudi2.tpcasm" ]; then
        echo "  st_l_v (VLM spills): $(grep -c st_l_v "$d/gdn_block_f32_gaudi2.tpcasm")"
        echo "  LUT table refs:"
        grep -oE "0x1(0|1|1f|00)" "$d/gdn_block_f32_gaudi2.tpcasm" | sort | uniq -c | sed 's/^/    /'
        echo "  GDN kernel for comparison:"
        grep -oE "0x1(0|1|1f|00)" "$d/gated_delta_net_f32_gaudi2.tpcasm" | sort | uniq -c | sed 's/^/    /'
    fi
}

# the D4-Q4_0 pair's end-to-end gate: 16-token greedy, fused vs two-launch,
# same binary. d4chk is bitwise in-run; this is the text the model produces.
do_d4text() {
    mem "before d4text"
    gen /tmp/h38_d4t_off.txt -- -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM
    gen /tmp/h38_d4t_on.txt GGML_GAUDI_D4_Q4=1 -- -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM
    check "pair on/off text" /tmp/h38_d4t_off.txt /tmp/h38_d4t_on.txt
    mem "after d4text"
}

# determinism only, with -c on every llama-cli (-c is mandatory for the 27B:
# without it llama.cpp allocates the model's full 262144-token KV in host RAM).
do_det() {
    echo "=== determinism 1B Q8_0 (default) ==="
    env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL=$M1 P1_RUNS=8 P1_TOK=64         ./p1_race.sh -c 512 | grep -E "^run |determinism:"
    echo "=== determinism 27B Q4_0 (D4_Q4=1) ==="
    env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL=$M27 P1_RUNS=8 P1_TOK=32         GGML_GAUDI_D4_Q4=1 ./p1_race.sh -nkvo -c 512 | grep -E "^run |determinism:"
}

stage="${1:-smoke}"
echo "### h39 probe stage: $stage ($(date -u +%Y-%m-%dT%H:%M:%SZ))  rev $REV"
mkdir -p "$OUT"

case "$stage" in
smoke)
    canary "before"
    bench smoke -- -m $M1 -p 1 -n 1 -ngl 99 -nkvo 0 -r 1 $LM
    canary "after"
    ;;
device)
    echo "=== hardware attestation ==="
    echo "  /dev/accel: $(ls /dev/accel 2>/dev/null | tr '
' ' ')"
    canary "attest"
    ;;
lut)        do_lut ;;
ceilings)   do_ceilings ;;
claim)      canary "claim" >/dev/null || { canary "claim"; exit 1; }; do_claim ;;
d4chk)      d4chk_arm d4chk 1 ;;
d4chk1b)    d4chk1b_arm d4chk1b ;;
d4trunc)    d4chk1b_arm d4trunc GGML_GAUDI_ARENA_KEY_BITS=8 ;;
arenakey)   do_arenakey ;;
d4text)     do_d4text ;;
gdnchk)     gdnchk_arm gdnchk 1 ;;
gdnchkb0)   gdnchk_arm gdnchkb0 1 GGML_GAUDI_BATCH=0 ;;
gdnchk2)    gdnchk_arm gdnchk2 2 ;;
gdnfall)    gdnchk_arm gdnfall 1 GGML_GAUDI_CLAIM_OFF=UNARY ;;
gdnset)     do_gdnset ;;
gdntext)
    mem "before gdntext"
    gen /tmp/h39_text_off.txt -- -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM
    gen /tmp/h39_text_on.txt GGML_GAUDI_GDN_BLOCK=1 -- -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM
    check "block on/off text" /tmp/h39_text_off.txt /tmp/h39_text_on.txt
    mem "after gdntext"
    ;;
gdnbench)
    bench gdn_off -- -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    bench gdn_on GGML_GAUDI_GDN_BLOCK=1 -- -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    bench gdn_off2 -- -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    ;;
gates1)
    echo "=== 1B Q8_0 (shipped default) ==="
    bench g1b -- -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    echo "=== 1B Q4_K_M (shipped default) ==="
    bench g1bk -- -m $MQ4K -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    echo "=== card MUL_MAT op gate ==="
    ./test-backend-ops -b GAUDI0 -o MUL_MAT >/tmp/h39_gate.log 2>&1
    grep -E "tests passed|backends passed" /tmp/h39_gate.log | head -3
    attest /tmp/h39_gate.log || true
    cp /tmp/h39_gate.log "$OUT/h39_gate.$REV.log" 2>/dev/null || true
    echo "=== determinism (default) ==="
    env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL=$M1 P1_RUNS=8 P1_TOK=64         ./p1_race.sh -c 512 | grep -E "^run |determinism:"
    ;;
final)      do_final ;;
det)        do_det ;;
*) echo "unknown arm '$stage'"; exit 1 ;;
esac

echo "### h39 probe stage '$stage' done"
