#!/bin/bash
# h40 probe - item 0 (the delta block's odd 16-row damage: the row split and,
# if that fails, the state ping-pong), item 1 (the second falsifier: does the
# block actually fire on every layer, and what does it cost), item 2 (the
# arena's build bucket).
#
#   ./h40_probe.sh <arm>
#
#   device      attestation: the run really executed on the Gaudi2
#   lut         the block kernel's compile log / spills / LUT refs
#   trace       item 1: 27B bench with the block on and GDN_TRACE -- FIRE vs
#               REPLAY per layer (a silent fallback runs both paths)
#   gdnb0       item 0: the block vs the unfused chain, in-run, BATCH=0 (mask)
#   diag        gdnb0 + the trace arm in one container (the h40 diagnostic pair)
#   gdnb1       the same on the default (batch) carrier
#   gdnset      gdnb0 + gdnb1 + check2 + fall in one container
#   arenakey    item 2: same-binary build-bucket A/B (desc vs cb key)
#   d4trunc     the arena key truncated to 8 bits must stay bit-exact
#   gdntext     16-token greedy, block on vs off (text gate; NOT a bit gate)
#   gdnbench    27B block on/off A/B + the drift anchor
#   gates1      1B Q8_0 + Q4_K_M controls, card MUL_MAT gate, determinism
#   final       the close-out: block A/B, 1B controls, MUL_MAT, d4chk, det
#   det         determinism only, with -c on every llama-cli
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
    if ./test-backend-ops test -o ADD -b GAUDI0 >/tmp/h40_canary.log 2>&1; then
        grep -E "ADD.*OK|tests passed" /tmp/h40_canary.log | tail -2
    else
        echo "!! CANARY FAILED - last 20 lines:"; tail -20 /tmp/h40_canary.log; return 1
    fi
    ./test-backend-ops test -o ADD -b GAUDI0 >/tmp/h40_canary2.log 2>&1
    attest /tmp/h40_canary2.log || return 1
}
bench() { # tag [ENV=VAL ...] -- llama-bench args
    local tag="$1"; shift
    local -a envs=()
    while [ "$1" != "--" ]; do envs+=("$1"); shift; done
    shift
    echo "=== $tag ==="
    local log="/tmp/h40_$tag.log"
    if ! env "${envs[@]}" ./llama-bench "$@" >"$log" 2>&1; then
        echo "!! $tag exited nonzero - last 20 lines:"; tail -20 "$log"; return 1
    fi
    grep -E '\| +(pp[0-9]+|tg[0-9]+) +\| +[0-9]' "$log" | sed 's/^/  /'
    attest "$log" || echo "  !! $tag did NOT run on the Gaudi2"
    cp "$log" "$OUT/h40_$tag.$REV.log" 2>/dev/null || true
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

# the reference's own gate: GATED_DELTA_NET against ggml's CPU implementation.
# The block's in-run check only says the block disagrees with the GDN -- it
# cannot say WHICH is wrong, and "exact at nt=42" would be equally consistent
# with both kernels reading the same stale rows. This is the CPU oracle at
# controlled shapes (32 heads, d=128, nt=1/64/256/512/1024).
do_gdncpu() {
    echo "=== GATED_DELTA_NET vs the CPU reference ==="
    env GGML_GAUDI_CLAIM_DELTA=1 timeout 600 ./test-backend-ops test -b GAUDI0 -o GATED_DELTA_NET \
        >/tmp/h40_gdncpu.log 2>&1
    grep -E "^\s*(GATED_DELTA_NET|\[)" /tmp/h40_gdncpu.log | grep -E "OK|FAIL" | head -20 | sed 's/^/  /'
    grep -E "tests passed|backends passed" /tmp/h40_gdncpu.log | head -3 | sed 's/^/  /'
    echo "  case FAIL lines: $(grep -c 'FAILED\|not supported' /tmp/h40_gdncpu.log)"
    cp /tmp/h40_gdncpu.log "$OUT/h40_gdncpu.$REV.log" 2>/dev/null || true
}

# item 0: one 27B self-check; the mask lines are the signal.
gdnchk_arm() { # tag CHECK_VALUE [ENV=VAL ...]
    local tag="$1" cv="$2"; shift 2
    mem "before $tag"
    env GGML_GAUDI_GDN_BLOCK=1 GGML_GAUDI_GDN_BLOCK_CHECK=$cv "$@" timeout 900 ./llama-cli \
        -m $M27 -c 512 -p France -n 1 -ngl 99 -nkvo $LM -st --temp 0 \
        </dev/null >/tmp/h40_$tag.log 2>&1
    local _n _bad _first
    _n=$(grep -c 'gaudi-gdnblk.*attn bad' /tmp/h40_$tag.log)
    _bad=$(grep 'gaudi-gdnblk.*attn bad' /tmp/h40_$tag.log | grep -cE 'attn bad [1-9]|state bad [1-9]')
    _first=$(grep -c 'gaudi-gdnblk.*first attn mismatch' /tmp/h40_$tag.log)
    echo "  [$tag] blocks compared: $_n   with a mismatch: $_bad   first-mismatch lines: $_first"
    echo "  --- every mask line (the signal) ---"
    grep -E 'gaudi-gdnblk.*(attn bad|damage nt|state row mask|head mask|mismatched state)' \
        /tmp/h40_$tag.log | sed 's/^.*\[gaudi-gdnblk\]/  /'
    cp /tmp/h40_$tag.log "$OUT/h40_$tag.$REV.log" 2>/dev/null || true
    mem "after $tag"
}

d4chk_arm() { # tag CHECK_VALUE [ENV=VAL ...]
    local tag="$1" cv="$2"; shift 2
    mem "before $tag"
    env GGML_GAUDI_D4_Q4_CHECK=$cv GGML_GAUDI_D4_Q4=1 "$@" \
        timeout 600 ./llama-cli -m $M27 -c 512 -p France -n 1 -ngl 99 -nkvo $LM -st --temp 0 \
        </dev/null >/tmp/h40_$tag.log 2>&1
    local _n _bad _ctl
    _n=$(grep -c 'gaudi-d4chk' /tmp/h40_$tag.log)
    _bad=$(grep 'gaudi-d4chk' /tmp/h40_$tag.log | grep -cE 'up bad [1-9]|gate bad [1-9]')
    _ctl=$(grep 'gaudi-d4chk' /tmp/h40_$tag.log | grep -cE 'ctl bad [1-9]')
    echo "  [$tag] self-checks: $_n   fused!=single: $_bad   ctl fail: $_ctl"
    cp /tmp/h40_$tag.log "$OUT/h40_$tag.$REV.log" 2>/dev/null || true
    mem "after $tag"
}
d4chk1b_arm() { # tag [ENV=VAL ...]
    local tag="${1:-d4chk1b}"; shift
    env "$@" GGML_GAUDI_D4_Q4_CHECK=1 GGML_GAUDI_D4=1 ./llama-cli -m $M1 -c 512 -p France -n 2 \
        -ngl 99 $LM -st --temp 0 </dev/null >/tmp/h40_$tag.log 2>&1
    local _n _bad _ctl
    _n=$(grep -c 'gaudi-d4chk' /tmp/h40_$tag.log)
    _bad=$(grep 'gaudi-d4chk' /tmp/h40_$tag.log | grep -cE 'up bad [1-9]|gate bad [1-9]')
    _ctl=$(grep 'gaudi-d4chk' /tmp/h40_$tag.log | grep -cE 'ctl bad [1-9]')
    echo "  [$tag] 1B Q8_0 self-checks: $_n   fused!=single: $_bad   ctl fail: $_ctl"
    cp /tmp/h40_$tag.log "$OUT/h40_$tag.$REV.log" 2>/dev/null || true
}

# the block kernel's build-time signals (LUT cache, VLM spills) from the
# artifacts synced with the binaries.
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

# THE decisive gate once gdntextcpu showed the device GDN disagrees with the
# CPU tower: is the BLOCK right? The block replaces the GDN launch entirely, so
# block-on text vs the CPU tower's text says whether the in-run comparator's
# reference (the GDN kernel) is the broken side.
do_blockcpu() {
    mem "before blockcpu"
    if ! gen /tmp/h40_bcpu.txt -- -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM; then
        echo "  blockcpu: skipped (no CPU-tower text)"; return 1
    fi
    if gen /tmp/h40_bblk.txt GGML_GAUDI_GDN_BLOCK=1 -- -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM; then
        check "block vs CPU tower text" /tmp/h40_bcpu.txt /tmp/h40_bblk.txt
    else
        echo "  block vs CPU tower text: NO OUTPUT (the block path generated nothing)"
    fi
    echo "  --- block text ---"; head -4 /tmp/h40_bblk.txt | sed 's/^/  /'
    cp /tmp/h40_bcpu.txt "$OUT/h40_bcpu.$REV.txt" 2>/dev/null || true
    cp /tmp/h40_bblk.txt "$OUT/h40_bblk.$REV.txt" 2>/dev/null || true
    mem "after blockcpu"
}

# the h40 close-out in one container: item 2 (the arena's build bucket, same
# binary, desc vs cb key, plus the 8-bit-key collision probe) and the
# regression set the plan asks for.
do_closeout() {
    do_arenakey
    echo "=== arena key truncated to 8 bits (must stay bit-exact) ==="
    d4chk1b_arm d4trunc GGML_GAUDI_ARENA_KEY_BITS=8
    echo "=== 1B Q8_0 (shipped default) ==="
    bench c_1b -- -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    echo "=== 1B Q4_K_M (shipped default) ==="
    bench c_1bk -- -m $MQ4K -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    echo "=== card MUL_MAT op gate ==="
    ./test-backend-ops -b GAUDI0 -o MUL_MAT >/tmp/h40_c_gate.log 2>&1
    grep -E "tests passed|backends passed" /tmp/h40_c_gate.log | head -3
    attest /tmp/h40_c_gate.log || true
    cp /tmp/h40_c_gate.log "$OUT/h40_c_gate.$REV.log" 2>/dev/null || true
    echo "=== d4chk (pair, default on) ==="
    d4chk_arm c_d4chk 1
    echo "=== determinism (1B) ==="
    env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL=$M1 P1_RUNS=8 P1_TOK=64 \
        ./p1_race.sh -c 512 | grep -E "^run |determinism:"
}

# the reference's own end-to-end gate WITHOUT the block: the CPU delta tower
# (shipped, CLAIM_DELTA off) against the same model with only GATED_DELTA_NET
# claimed on the device. The in-run check cannot say which of the two is wrong;
# this can -- a 16-token greedy divergence here means the GDN kernel itself is
# the broken side and the block has been chasing its reference.
do_gdntextcpu() {
    mem "before gdntextcpu"
    if ! gen /tmp/h40_dtcpu.txt -- -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM; then
        echo "  gdntextcpu: skipped (no CPU-tower text)"; return 1
    fi
    if gen /tmp/h40_dtdev.txt GGML_GAUDI_CLAIM_DELTA=1 -- -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM; then
        check "device GDN vs CPU tower text" /tmp/h40_dtcpu.txt /tmp/h40_dtdev.txt
    else
        echo "  device GDN vs CPU tower text: NO OUTPUT (the claim path generated nothing)"
    fi
    # CLAIM_DELTA also claims CPY (the state write-back). Keep the copy on the
    # CPU so the only device delta op left is the GDN kernel itself.
    if gen /tmp/h40_dtdev2.txt GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_CLAIM_OFF=CPY -- \
        -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM; then
        check "device GDN (CPY on CPU) vs CPU tower text" /tmp/h40_dtcpu.txt /tmp/h40_dtdev2.txt
    else
        echo "  device GDN (CPY on CPU) vs CPU tower text: NO OUTPUT"
    fi
    cp /tmp/h40_dtcpu.txt "$OUT/h40_dtcpu.$REV.txt" 2>/dev/null || true
    cp /tmp/h40_dtdev.txt "$OUT/h40_dtdev.$REV.txt" 2>/dev/null || true
    mem "after gdntextcpu"
}

# item 0 at DECODE shape: a short prompt and several generated tokens, so the
# graph list contains nt=1 blocks (the 'gdnb0' arm's -n 1 produced none). At
# nt=1 there is no intra-kernel read-back at all: if those blocks are exact the
# defect is the token chain's store->load, which is what probe 3 tests.
gdnchk_nt() { # tag check_value prompt n_tokens [ENV=VAL ...]
    local tag="$1" cv="$2" P="$3" N="$4"; shift 4
    mem "before $tag"
    env GGML_GAUDI_GDN_BLOCK=1 GGML_GAUDI_GDN_BLOCK_CHECK=$cv "$@" timeout 900 ./llama-cli \
        -m $M27 -c 512 -p "$P" -n "$N" -ngl 99 -nkvo $LM -st --temp 0 \
        </dev/null >/tmp/h40_$tag.log 2>&1
    echo "  [$tag] blocks by nt (compared / exact):"
    grep -oE "nt [0-9]+: attn bad [0-9]+/[0-9]+ max [0-9.e+-]+ \| state bad [0-9]+/[0-9]+ max [0-9.e+-]+" \
        /tmp/h40_$tag.log | sed -E 's/^nt ([0-9]+): attn bad.*state bad ([0-9]+)\/.*/\1 \2/' \
        | awk '{t[$1]++; if ($2 == 0) e[$1]++} END {for (n in t) printf "    nt %s: %d blocks, %d exact\n", n, t[n], e[n]+0}'
    echo "  --- first mask lines ---"
    grep -E 'gaudi-gdnblk.*(damage nt|state row mask|mismatched state|bit-identical)' \
        /tmp/h40_$tag.log | head -8 | sed 's/^.*\[gaudi-gdnblk\]/  /'
    cp /tmp/h40_$tag.log "$OUT/h40_$tag.$REV.log" 2>/dev/null || true
    mem "after $tag"
}

# item 1 (second falsifier): does the block fire on every layer, and does the
# shipped path replay too (a silent fallback runs both)? One short bench run.
do_trace() {
    mem "before trace"
    env GGML_GAUDI_GDN_BLOCK=1 GGML_GAUDI_GDN_TRACE=1 timeout 900 ./llama-bench \
        -m $M27 -p 16 -n 8 -ngl 99 -nkvo 1 -r 1 $LM >/tmp/h40_trace.log 2>&1
    grep -E '\| +(pp[0-9]+|tg[0-9]+) +\|' /tmp/h40_trace.log | sed 's/^/  /'
    local _arm _fire _rep _hold
    _arm=$(grep -c 'gaudi-gdnblk\] ARM' /tmp/h40_trace.log)
    _fire=$(grep -c 'gaudi-gdnblk\] FIRED' /tmp/h40_trace.log)
    _rep=$(grep -c 'gaudi-gdnblk\] REPLAY' /tmp/h40_trace.log)
    _hold=$(grep -c 'gaudi-gdnblk\] HOLD' /tmp/h40_trace.log)
    echo "  trace: ARM $_arm  HOLD $_hold  FIRED $_fire  REPLAY $_rep"
    echo "  (one graph = one ARM per delta layer; FIRED must equal the layer count"
    echo "   per step and REPLAY must be 0 for a pure block path)"
    echo "  --- first 6 FIRE attempts (why a refusal happens) ---"
    grep 'gaudi-gdnblk\] FIRE attempt' /tmp/h40_trace.log | head -6 | sed 's/^/  /'
    echo "  --- first 4 REPLAY lines ---"
    grep 'gaudi-gdnblk\] REPLAY' /tmp/h40_trace.log | head -4 | sed 's/^/  /'
    cp /tmp/h40_trace.log "$OUT/h40_trace.$REV.log" 2>/dev/null || true
    mem "after trace"
}

# item 2: the arena's build bucket, same binary, desc-key vs cb-key.
do_arenakey() {
    for cfg in desc cb; do
        local e=()
        [ "$cfg" = cb ] && e=(GGML_GAUDI_ARENA_KEY=cb)
        echo "=== arena key: $cfg ==="
        env "${e[@]}" GGML_GAUDI_LAUNCH_TIMING=1 timeout 600 ./llama-bench \
            -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 1 $LM >/tmp/h40_key_$cfg.log 2>&1
        grep -E '\| +(pp[0-9]+|tg[0-9]+) +\|' /tmp/h40_key_$cfg.log | sed 's/^/  /'
        grep -E "gaudi-timing\] (build|stage|compute|submit|wait) " /tmp/h40_key_$cfg.log | sed 's/^/  /'
        grep -E "CB arena:.*hits" /tmp/h40_key_$cfg.log | sed 's/^/  /'
        cp /tmp/h40_key_$cfg.log "$OUT/h40_key_$cfg.$REV.log" 2>/dev/null || true
        mem "after key_$cfg"
    done
}

do_gdnset() {
    gdnchk_arm gdnb0 1 GGML_GAUDI_BATCH=0
    gdnchk_arm gdnb1 1
    gdnchk_arm gdnb2 2
    gdnchk_arm gdnfall 1 GGML_GAUDI_CLAIM_OFF=UNARY
}

do_final() {
    mem "before final"
    bench f_gdn_off -- -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    bench f_gdn_on GGML_GAUDI_GDN_BLOCK=1 -- -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    echo "=== 1B Q8_0 (shipped default) ==="
    bench f_1b -- -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    echo "=== 1B Q4_K_M (shipped default) ==="
    bench f_1bk -- -m $MQ4K -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    echo "=== card MUL_MAT op gate ==="
    ./test-backend-ops -b GAUDI0 -o MUL_MAT >/tmp/h40_f_gate.log 2>&1
    grep -E "tests passed|backends passed" /tmp/h40_f_gate.log | head -3
    attest /tmp/h40_f_gate.log || true
    cp /tmp/h40_f_gate.log "$OUT/h40_f_gate.$REV.log" 2>/dev/null || true
    echo "=== d4chk (pair, default on) ==="
    d4chk_arm d4chk 1
    echo "=== d4chk1b (1B Q8_0 pair) ==="
    d4chk1b_arm
    echo "=== determinism (default 1B) ==="
    env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL=$M1 P1_RUNS=8 P1_TOK=64 \
        ./p1_race.sh -c 512 | grep -E "^run |determinism:"
    echo "=== determinism (27B, default = pair on) ==="
    env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL=$M27 P1_RUNS=8 P1_TOK=32 \
        ./p1_race.sh -nkvo -c 512 | grep -E "^run |determinism:"
}

do_det() {
    echo "=== determinism 1B Q8_0 (default) ==="
    env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL=$M1 P1_RUNS=8 P1_TOK=64 \
        ./p1_race.sh -c 512 | grep -E "^run |determinism:"
    echo "=== determinism 27B Q4_0 (default) ==="
    env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL=$M27 P1_RUNS=8 P1_TOK=32 \
        ./p1_race.sh -nkvo -c 512 | grep -E "^run |determinism:"
}

# the carrier test: with -nkvo 0 the recurrent cache is device-resident, so a
# coherent GDN here and a garbage GDN under -nkvo 1 names the host-mapped state
# plane (not the kernel code) as the defect.
do_nkvo0() {
    mem "before nkvo0"
    # a failed/empty generation must NOT be diffed: two empty files compare
    # equal and would report a false MATCH (seen in h40's first carrier run)
    if ! gen /tmp/h40_k0cpu.txt -- -m $M27 -c 512 -n 16 -ngl 99 $LM; then
        echo "  nkvo0: skipped (no CPU-tower text; the 27B needs -nkvo or is too slow on the host)"
        return 1
    fi
    if ! gen /tmp/h40_k0dev.txt GGML_GAUDI_CLAIM_DELTA=1 -- -m $M27 -c 512 -n 16 -ngl 99 $LM; then
        echo "  nkvo0: device arm produced no text (-nkvo 0 aborts, as h38 recorded)"
        return 1
    fi
    check "device GDN (-nkvo 0) vs CPU tower text" /tmp/h40_k0cpu.txt /tmp/h40_k0dev.txt
    cp /tmp/h40_k0cpu.txt "$OUT/h40_k0cpu.$REV.txt" 2>/dev/null || true
    cp /tmp/h40_k0dev.txt "$OUT/h40_k0dev.$REV.txt" 2>/dev/null || true
    mem "after nkvo0"
}

# is the device delta path's garbage deterministic? Two identical runs of the
# same binary. Identical output => a fixed arithmetic/addressing defect;
# different output => a race (carrier/coherence).
do_detclaim() {
    mem "before detclaim"
    gen /tmp/h40_dc1.txt GGML_GAUDI_CLAIM_DELTA=1 -- -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM
    gen /tmp/h40_dc2.txt GGML_GAUDI_CLAIM_DELTA=1 -- -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM
    check "device GDN run1 vs run2" /tmp/h40_dc1.txt /tmp/h40_dc2.txt
    echo "  --- run1 ---"; head -3 /tmp/h40_dc1.txt | sed 's/^/  /'
    mem "after detclaim"
}

stage="${1:-device}"
echo "### h40 probe stage: $stage ($(date -u +%Y-%m-%dT%H:%M:%SZ))  rev $REV"
mkdir -p "$OUT"

case "$stage" in
device)
    echo "=== hardware attestation ==="
    echo "  /dev/accel: $(ls /dev/accel 2>/dev/null | tr '\n' ' ')"
    canary "attest"
    ;;
lut)        do_lut ;;
trace)      do_trace ;;
gdnb0)      gdnchk_arm gdnb0 1 GGML_GAUDI_BATCH=0 ;;
diag)       gdnchk_arm gdnb0 1 GGML_GAUDI_BATCH=0; do_trace ;;
diag2)      do_gdncpu; gdnchk_arm gdnb0 1 GGML_GAUDI_BATCH=0 ;;
diag3)      do_gdntextcpu; gdnchk_nt gdnnt1 1 Hi 8 GGML_GAUDI_BATCH=0; do_trace ;;
gdncpu)     do_gdncpu ;;
gdntextcpu) do_gdntextcpu ;;
blockcpu)   do_blockcpu ;;
diag4)      do_gdntextcpu; do_blockcpu; gdnchk_arm gdnb0 1 GGML_GAUDI_BATCH=0 ;;
closeout)   do_closeout ;;
gdnfix)     do_gdntextcpu; gdnchk_arm gdnb0 1 GGML_GAUDI_BATCH=0 ;;
nkvo0)      do_nkvo0 ;;
detclaim)   do_detclaim ;;
carrier)    do_nkvo0; do_detclaim ;;
gdnnt1)     gdnchk_nt gdnnt1 1 Hi 8 GGML_GAUDI_BATCH=0 ;;
gdnnt1b)    gdnchk_nt gdnnt1b 1 "The capital of France is" 6 ;;
gdnb1)      gdnchk_arm gdnb1 1 ;;
gdnb2)      gdnchk_arm gdnb2 2 ;;
gdnset)     do_gdnset ;;
arenakey)   do_arenakey ;;
d4trunc)    d4chk1b_arm d4trunc GGML_GAUDI_ARENA_KEY_BITS=8 ;;
gdnbench)
    bench gdn_off -- -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    bench gdn_on GGML_GAUDI_GDN_BLOCK=1 -- -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    bench gdn_off2 -- -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM
    ;;
gdntext)
    mem "before gdntext"
    gen /tmp/h40_text_off.txt -- -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM
    gen /tmp/h40_text_on.txt GGML_GAUDI_GDN_BLOCK=1 -- -m $M27 -c 512 -n 16 -ngl 99 -nkvo $LM
    check "block on/off text" /tmp/h40_text_off.txt /tmp/h40_text_on.txt
    mem "after gdntext"
    ;;
gates1)
    echo "=== 1B Q8_0 (shipped default) ==="
    bench g1b -- -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    echo "=== 1B Q4_K_M (shipped default) ==="
    bench g1bk -- -m $MQ4K -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    echo "=== card MUL_MAT op gate ==="
    ./test-backend-ops -b GAUDI0 -o MUL_MAT >/tmp/h40_gate.log 2>&1
    grep -E "tests passed|backends passed" /tmp/h40_gate.log | head -3
    attest /tmp/h40_gate.log || true
    cp /tmp/h40_gate.log "$OUT/h40_gate.$REV.log" 2>/dev/null || true
    echo "=== determinism (default) ==="
    env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL=$M1 P1_RUNS=8 P1_TOK=64 \
        ./p1_race.sh -c 512 | grep -E "^run |determinism:"
    ;;
final)      do_final ;;
det)        do_det ;;
*) echo "unknown arm '$stage'"; exit 1 ;;
esac

echo "### h40 probe stage '$stage' done"
