#!/bin/bash
# h34 probe — the D4-Q4_0 carrier divergence (item 0) and the tower fusion
# (item 1). One arm per invocation (a wedged CS costs one container).
#
#   ./h34_probe.sh <arm>
#
#   smoke       canary before/after + a 1B bench (first contact)
#   device      attestation: the run really executed on the Gaudi2, not the mock
#   ctl         item 0 control: the default carrier A/B (expect DIFF)
#   flush       item 0: GGML_GAUDI_BATCH_FLUSH_EACH=1 (one op per pass)
#   syncc       item 0: GGML_GAUDI_BATCH_SYNC=chunk explicit (sanity: same ctl)
#   armeach     item 0: the carrier A/B under FLUSH_EACH with D4_Q4 on/off
#   parts       item 0: same-pair parts sensitivity with the carrier off
#   gates1      1B Q8_0 + Q4_K_M controls, card MUL_MAT op gate, determinism
#   ab27        the perf A/B (27B Q4_0, D4_Q4=1 vs 0)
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
    if ./test-backend-ops test -o ADD -b GAUDI0 >/tmp/h34_canary.log 2>&1; then
        grep -E "ADD.*OK|tests passed" /tmp/h34_canary.log | tail -2
    else
        echo "!! CANARY FAILED — last 20 lines:"; tail -20 /tmp/h34_canary.log; return 1
    fi
    ./test-backend-ops test -o ADD -b GAUDI0 >/tmp/h34_canary2.log 2>&1
    attest /tmp/h34_canary2.log || return 1
}
bench() { # tag [ENV=VAL ...] -- llama-bench args
    local tag="$1"; shift
    local -a envs=()
    while [ "$1" != "--" ]; do envs+=("$1"); shift; done
    shift
    echo "=== $tag ==="
    local log="/tmp/h34_$tag.log"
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
# the paired A/B: both arms take the same extra env entries
ab() { # tag ENV=VAL ... (applied to BOTH arms)
    local tag="$1"; shift
    echo "=== $tag ==="
    gen /tmp/h34_${tag}_f "$@" GGML_GAUDI_D4_Q4=1 -- -m $M27 -c 512 -ngl 99 -nkvo $LM
    gen /tmp/h34_${tag}_s "$@" GGML_GAUDI_D4_Q4=0 -- -m $M27 -c 512 -ngl 99 -nkvo $LM
    check "$tag fused_vs_two_launch" /tmp/h34_${tag}_f /tmp/h34_${tag}_s
    mem "after $tag"
}

stage="${1:-smoke}"
echo "### h34 probe stage: $stage ($(date -u +%Y-%m-%dT%H:%M:%SZ))  rev $REV"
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
ctl)
    # reproduce the h33 finding: with the chunk carrier the pair diverges.
    mem "before ctl"
    ab ctl
    ;;
flush)
    # one op per pass: if the divergence disappears, it is in-pass ordering.
    mem "before flush"
    ab flush GGML_GAUDI_BATCH_FLUSH_EACH=1
    ;;
syncc)
    # explicit default carrier (sanity: must reproduce ctl's DIFF)
    ab syncc GGML_GAUDI_BATCH_SYNC=chunk
    ;;
drain)
    # keep the per-MUL_MAT quantize -> GEMV drain under the batch carrier.
    # If this matches, the lost edge is the quantizer's output, not the pass
    # ordering (FLUSH_EACH already ruled the in-pass graph out).
    ab drain GGML_GAUDI_BATCH_DRAIN=1
    ;;
flusdrain)
    ab flusdrain GGML_GAUDI_BATCH_FLUSH_EACH=1 GGML_GAUDI_BATCH_DRAIN=1
    ;;
stack)
    # Everything the carrier can be made to look like the per-op path with:
    # one op per pass, drained, no behalf prologue (signal chunks), no arena,
    # no pipelining, drain at the graph boundary. If this still diverges the
    # batch/non-batch difference is not any of those.
    mem "before stack"
    ab stack GGML_GAUDI_BATCH_FLUSH_EACH=1 GGML_GAUDI_BATCH_DRAIN=1 \
             GGML_GAUDI_BATCH_PUB=signal GGML_GAUDI_IMG_ARENA=0 \
             GGML_GAUDI_BATCH_PIPE=0 GGML_GAUDI_CROSS_GRAPH=0
    echo "  --- knob attestation (fused run) ---"
    grep -m2 -E "batch: flush_each|publish-on-behalf|arena" /tmp/h34_stack_f.log | sed 's/^/  /'
    ;;
stack2)
    ab stack2 GGML_GAUDI_BATCH_PUB=signal GGML_GAUDI_IMG_ARENA=0
    ;;
arenaverify)
    # Every arena hit's bytes are memcmp'ed against the appended block; a
    # mismatch means the content key collided and another launch's CB ran.
    for v in 1 0; do
        gen /tmp/h34_av_$v GGML_GAUDI_D4_Q4=$v GGML_GAUDI_ARENA_VERIFY=1 --             -m $M27 -c 512 -ngl 99 -nkvo $LM
    done
    check arenaverify_fused_vs_two_launch /tmp/h34_av_1 /tmp/h34_av_0
    # the hit census is an INFO line: needs -v, so run it on its own
    GGML_GAUDI_D4_Q4=1 GGML_GAUDI_ARENA_VERIFY=1 ./llama-cli -m $M27 -c 512 -p France -n 1         -ngl 99 -nkvo $LM -st --temp 0 -v </dev/null >/tmp/h34_av_v.log 2>&1
    echo "  --- arena census (fused, verify on) ---"
    grep -E 'CB arena verify|CB arena: ' /tmp/h34_av_v.log | tail -2 | sed 's/^.*ggml-gaudi: /  /'
    ;;
seed)
    # A different seed cannot reproduce a specific 64-bit key: if the fused
    # text moves (or matches the two-launch text) the defect is a collision.
    gen /tmp/h34_seed1 GGML_GAUDI_D4_Q4=1 GGML_GAUDI_ARENA_SEED=0x9e3779b9 --         -m $M27 -c 512 -ngl 99 -nkvo $LM
    gen /tmp/h34_seed0 GGML_GAUDI_D4_Q4=1 -- -m $M27 -c 512 -ngl 99 -nkvo $LM
    check fused_seed_vs_default /tmp/h34_seed1 /tmp/h34_seed0
    ;;
arenaref)
    # Does the arena perturb the *shipped* (two-launch) path too? Same binary,
    # same model, only IMG_ARENA flips.
    mem "before arenaref"
    gen /tmp/h34_aref_1 GGML_GAUDI_IMG_ARENA=1 -- -m $M27 -c 512 -ngl 99 -nkvo $LM
    gen /tmp/h34_aref_0 GGML_GAUDI_IMG_ARENA=0 -- -m $M27 -c 512 -ngl 99 -nkvo $LM
    check 27b_two_launch_arena_vs_noarena /tmp/h34_aref_1 /tmp/h34_aref_0
    mem "after arenaref"
    ;;
sigonly)
    ab sigonly GGML_GAUDI_BATCH_PUB=signal
    ;;
arenaonly)
    ab arenaonly GGML_GAUDI_IMG_ARENA=0
    ;;
arena_sig_nopipe)
    ab arena_sig_nopipe GGML_GAUDI_BATCH_PUB=signal GGML_GAUDI_IMG_ARENA=0 GGML_GAUDI_BATCH_PIPE=0
    ;;
stack3)
    ab stack3 GGML_GAUDI_BATCH_PIPE=0 GGML_GAUDI_CROSS_GRAPH=0
    ;;
stack4)
    ab stack4 GGML_GAUDI_BATCH_FLUSH_EACH=1 GGML_GAUDI_BATCH_PIPE=0 GGML_GAUDI_CROSS_GRAPH=0
    ;;
stack5)
    ab stack5 GGML_GAUDI_BATCH_PUB=signal GGML_GAUDI_IMG_ARENA=0 GGML_GAUDI_BATCH_PIPE=0
    ;;
p1)
    # one partition for every launch: if the arms agree, the fused kernel's
    # multi-partition index-space mapping is the defect (the fused op has
    # 2*nrb items where each single op has nrb).
    mem "before p1"
    ab p1 GGML_GAUDI_TPC_PARTS=1
    ;;
t3b)
    # Fast reproducer: Llama-3.2-3B Q4_0 (all ffn pairs Q4_0, 1.9 GiB).
    # Is the D4-Q4 divergence a *carrier* effect (batch only) or a kernel/data
    # effect that also shows with the carrier off?
    M3B=models/meta-llama_Meta-Llama-3.2-3B-Instruct-Q4_0.gguf
    for b in 1 0; do
        echo "=== 3B Q4_0: BATCH=$b, 16 tokens ==="
        gen /tmp/h34_3b_${b}_f GGML_GAUDI_BATCH=$b GGML_GAUDI_D4_Q4=1 -- -m $M3B -c 512 -ngl 99 $LM
        gen /tmp/h34_3b_${b}_s GGML_GAUDI_BATCH=$b GGML_GAUDI_D4_Q4=0 -- -m $M3B -c 512 -ngl 99 $LM
        check "3b_b$b" /tmp/h34_3b_${b}_f /tmp/h34_3b_${b}_s
        echo "=== 3B Q4_0: BATCH=$b, 64 tokens ==="
        gen /tmp/h34_3b_${b}_f64 GGML_GAUDI_BATCH=$b GGML_GAUDI_D4_Q4=1 -- -m $M3B -c 512 -ngl 99 -n 64 $LM
        gen /tmp/h34_3b_${b}_s64 GGML_GAUDI_BATCH=$b GGML_GAUDI_D4_Q4=0 -- -m $M3B -c 512 -ngl 99 -n 64 $LM
        check "3b_b${b}_64" /tmp/h34_3b_${b}_f64 /tmp/h34_3b_${b}_s64
        cp /tmp/h34_3b_${b}_f64 "$OUT/h34_3b_f64_b$b.$REV.txt" 2>/dev/null || true
        cp /tmp/h34_3b_${b}_s64 "$OUT/h34_3b_s64_b$b.$REV.txt" 2>/dev/null || true
    done
    ;;
desc23)
    # The built descriptors for layers 22/23 in both arms, fetched for local
    # analysis: is the fused op's operand set what the two single ops carry?
    mem "before desc23"
    for v in 1 0; do
        echo "=== D4_Q4=$v ==="
        GGML_GAUDI_D4_Q4=$v GGML_GAUDI_DUMP_DESC=1 GGML_GAUDI_OP_TRACE=1 \
            ./llama-cli -m $M27 -c 512 -p France -n 1 -ngl 99 -nkvo $LM -st --temp 0 -v \
            </dev/null >/tmp/h34_desc_$v.log 2>&1
        cp /tmp/h34_desc_$v.log "$OUT/h34_desc_$v.$REV.log" 2>/dev/null || true
        echo "  desc lines: $(grep -c 'gaudi-desc' /tmp/h34_desc_$v.log)"
    done
    mem "after desc23"
    ;;
trace23)
    # The operands of layers 22/23 in both arms: the fused kernel reads the
    # same x bytes (the hex dump says so) but produces different values at
    # layer 23 only, so compare every address the dispatch hands the kernels.
    mem "before trace23"
    for v in 1 0; do
        echo "=== D4_Q4=$v ==="
        GGML_GAUDI_D4_Q4=$v GGML_GAUDI_OP_TRACE=1 GGML_GAUDI_Q8_TRACE=1 \
            ./llama-cli -m $M27 -c 512 -p France -n 1 -ngl 99 -nkvo $LM -st --temp 0 -v \
            </dev/null >/tmp/h34_t23_$v.log 2>&1
        grep -A3 -E '\[gaudi-op\] MUL_MAT ffn_(up|gate)-(22|23) ' /tmp/h34_t23_$v.log \
            | sed 's/^/  /' | head -40
        echo "  fused launches: $(grep -F -c '[gaudi-d4] fused' /tmp/h34_t23_$v.log)"
    done
    mem "after trace23"
    ;;
d4chk1p)
    # one partition: does the fused kernel fail on single-TPC too?
    GGML_GAUDI_D4_Q4_CHECK=1 GGML_GAUDI_D4_Q4=1 GGML_GAUDI_TPC_PARTS=1 ./llama-cli -m $M27         -c 512 -p France -n 1 -ngl 99 -nkvo $LM -st --temp 0 </dev/null >/tmp/h34_d4chk1p.log 2>&1
    _n=$(grep -c 'gaudi-d4chk' /tmp/h34_d4chk1p.log)
    _bad=$(grep 'gaudi-d4chk' /tmp/h34_d4chk1p.log | grep -cE 'up bad [1-9]|gate bad [1-9]')
    echo "  27B single-partition self-checks: $_n   any bit difference: $_bad"
    grep 'gaudi-d4chk' /tmp/h34_d4chk1p.log | grep -E 'up bad [1-9]|gate bad [1-9]' | head -4 | sed 's/^/  /'
    ;;
d4chk1b)
    # The shipped D4 default is the Q8_0 gu kernel (h31). Same self-check.
    GGML_GAUDI_D4_Q4_CHECK=1 GGML_GAUDI_D4=1 ./llama-cli -m $M1 -c 512 -p France -n 2         -ngl 99 $LM -st --temp 0 </dev/null >/tmp/h34_d4chk1b.log 2>&1
    _n=$(grep -c 'gaudi-d4chk' /tmp/h34_d4chk1b.log)
    _bad=$(grep 'gaudi-d4chk' /tmp/h34_d4chk1b.log | grep -cE 'up bad [1-9]|gate bad [1-9]')
    echo "  1B Q8_0 self-checks: $_n   with any bit difference: $_bad"
    grep 'gaudi-d4chk' /tmp/h34_d4chk1b.log | grep -E 'up bad [1-9]|gate bad [1-9]' | head -6 | sed 's/^/  /'
    grep 'gaudi-d4chk' /tmp/h34_d4chk1b.log | head -2 | sed 's/^/  /'
    ;;
d4chk)
    # Alignment-free: the backend runs the fused kernel AND the two single
    # kernels on the same operands in one dispatch and compares bitwise.
    mem "before d4chk"
    GGML_GAUDI_D4_Q4_CHECK=1 GGML_GAUDI_D4_Q4=1 ./llama-cli -m $M27 -c 512 -p France -n 1         -ngl 99 -nkvo $LM -st --temp 0 </dev/null >/tmp/h34_d4chk.log 2>&1
    _n=$(grep -c 'gaudi-d4chk' /tmp/h34_d4chk.log)
    _bad=$(grep 'gaudi-d4chk' /tmp/h34_d4chk.log | grep -cE 'up bad [1-9]|gate bad [1-9]')
    echo "  self-checks: $_n   with any bit difference: $_bad"
    echo "  --- first 6 ---"
    grep 'gaudi-d4chk' /tmp/h34_d4chk.log | head -6 | sed 's/^/  /'
    echo "  --- first 6 that differ ---"
    grep 'gaudi-d4chk' /tmp/h34_d4chk.log | grep -E 'up bad [1-9]|gate bad [1-9]' | head -6 | sed 's/^/  /'
    cp /tmp/h34_d4chk.log "$OUT/h34_d4chk.$REV.log" 2>/dev/null || true
    mem "after d4chk"
    ;;
hexcmp0)
    # The same per-op bit compare with the pre-S13-B image: is IMG_ARENA=0
    # *bit*-exact (the 16-token text gate is weak)?
    mem "before hexcmp0"
    for v in 1 0; do
        GGML_GAUDI_IMG_ARENA=0 GGML_GAUDI_D4_Q4=$v GGML_GAUDI_DUMP_GEMV=1 GGML_GAUDI_DUMP_GEMV_HEX=1             ./llama-cli -m $M27 -c 512 -p France -n 1 -ngl 99 -nkvo $LM -st --temp 0 -v             </dev/null >/tmp/h34_hex0_$v.log 2>&1
        grep -oE 'DUMP_GEMV_HEX [^ ]+ x .*' /tmp/h34_hex0_$v.log             | awk '{n=$2; ++c[n]; print n "#" c[n] " " substr($0, length($1)+length($2)+3)}'             | sort >/tmp/h34_hex0_$v.sorted
        echo "  D4_Q4=$v: $(wc -l </tmp/h34_hex0_$v.sorted) dumps"
    done
    _d=$(diff /tmp/h34_hex0_1.sorted /tmp/h34_hex0_0.sorted)
    echo "  differing entries: $(printf '%s
' "$_d" | grep -c '^[<>]')"
    echo "  first differing  : $(printf '%s
' "$_d" | grep '^[<>]' | head -1 | awk '{print $2}')"
    printf '%s
' "$_d" | head -12 | sed 's/^/  /'
    cp /tmp/h34_hex0_1.sorted "$OUT/h34_hexcmp0_fused.$REV.txt" 2>/dev/null || true
    cp /tmp/h34_hex0_0.sorted "$OUT/h34_hexcmp0_split.$REV.txt" 2>/dev/null || true
    ;;
hexcmp)
    # Where is the first bit difference? The dump oracle synchronises after
    # every GEMV, which changes the carrier, but the divergence is invariant to
    # the carrier knobs (parts, drain, flush-each), so a per-op compare still
    # localises it. Align by (name, occurrence) in execution order — the fused
    # arm emits the pair as (up, gate), the two-launch arm as (gate, up).
    mem "before hexcmp"
    for v in 1 0; do
        GGML_GAUDI_D4_Q4=$v GGML_GAUDI_DUMP_GEMV=1 GGML_GAUDI_DUMP_GEMV_HEX=1 \
            ./llama-cli -m $M27 -c 512 -p France -n 10 -ngl 99 -nkvo $LM -st --temp 0 -v \
            </dev/null >/tmp/h34_hex_$v.log 2>&1
        # strip the log timestamp, then tag each name with its occurrence index
        grep -oE 'DUMP_GEMV_HEX [^ ]+ x .*' /tmp/h34_hex_$v.log \
            | awk '{n=$2; k[++c[n]]; print n "#" c[n] " " substr($0, length($1)+length($2)+3)}' \
            >/tmp/h34_hex_$v.seq
        sort /tmp/h34_hex_$v.seq >/tmp/h34_hex_$v.sorted
        echo "  D4_Q4=$v: $(wc -l </tmp/h34_hex_$v.seq) dumps"
    done
    _d=$(diff /tmp/h34_hex_1.sorted /tmp/h34_hex_0.sorted)
    echo "  --- first differing (name#occurrence) ---"
    printf '%s
' "$_d" | head -24 | sed 's/^/  /'
    echo "  differing entries: $(printf '%s
' "$_d" | grep -c '^[<>]')"
    echo "  ffn pair differs : $(printf '%s
' "$_d" | grep -c '^[<>] ffn_\(up\|gate\)-')"
    echo "  first differing name: $(printf '%s
' "$_d" | grep '^[<>]' | head -1 | awk '{print $2}')"
    cp /tmp/h34_hex_1.sorted "$OUT/h34_hexcmp_fused.$REV.txt" 2>/dev/null || true
    cp /tmp/h34_hex_0.sorted "$OUT/h34_hexcmp_split.$REV.txt" 2>/dev/null || true
    mem "after hexcmp"
    ;;
d41b)
    # the shipped D4 (Q8_0, bit-exact in h31) under the same carrier: if this
    # also diverges, the defect is in D4/hold, not in the Q4_0 kernel.
    echo "=== 1B D4=1 vs D4=0 text (default carrier) ==="
    gen /tmp/h34_d41b_1 GGML_GAUDI_D4=1 -- -m $M1 -c 512 -ngl 99 $LM
    gen /tmp/h34_d41b_0 GGML_GAUDI_D4=0 -- -m $M1 -c 512 -ngl 99 $LM
    check 1b_d4 /tmp/h34_d41b_1 /tmp/h34_d41b_0
    echo "=== 1B D4=1 vs D4=0 text (carrier off) ==="
    gen /tmp/h34_d41b_1b0 GGML_GAUDI_BATCH=0 GGML_GAUDI_D4=1 -- -m $M1 -c 512 -ngl 99 $LM
    gen /tmp/h34_d41b_0b0 GGML_GAUDI_BATCH=0 GGML_GAUDI_D4=0 -- -m $M1 -c 512 -ngl 99 $LM
    check 1b_d4_b0 /tmp/h34_d41b_1b0 /tmp/h34_d41b_0b0
    ;;
verify)
    # Did FLUSH_EACH actually take effect? BATCH_TRACE from the fused arm.
    mem "before verify"
    GGML_GAUDI_BATCH_FLUSH_EACH=1 GGML_GAUDI_BATCH_TRACE=1 GGML_GAUDI_D4_Q4=1 \
        ./llama-cli -m $M27 -c 512 -p France -n 1 -ngl 99 -nkvo $LM -st --temp 0 -v \
        </dev/null >/tmp/h34_verify.log 2>&1
    echo "  flush_each knob line: $(grep -m1 'batch: flush_each' /tmp/h34_verify.log)"
    echo "  passes: $(grep -c 'batch pass:' /tmp/h34_verify.log)   one-op passes: $(grep -c 'batch pass: 1 ops' /tmp/h34_verify.log)"
    echo "  distinct pass sizes: $(grep -o 'batch pass: [0-9]* ops' /tmp/h34_verify.log | sort -u | tr '\n' ' ')"
    mem "after verify"
    ;;
b0trace)
    # did the pair actually fuse with the carrier off? (h33's bit-exact arm)
    mem "before b0trace"
    GGML_GAUDI_BATCH=0 GGML_GAUDI_D4_Q4=1 GGML_GAUDI_OP_TRACE=1 ./llama-cli -m $M27 -c 512 -p France -n 1 \
        -ngl 99 -nkvo $LM -st --temp 0 </dev/null >/tmp/h34_b0trace.log 2>&1
    echo "  BATCH=0 fused launches: $(grep -F -c '[gaudi-d4] fused' /tmp/h34_b0trace.log)"
    echo "  BATCH=0 pair candidates: $(grep -F -c '[gaudi-d4] cand' /tmp/h34_b0trace.log)"
    attest /tmp/h34_b0trace.log || true
    mem "after b0trace"
    ;;
nodeps)
    # the ceiling: no ordering at all (salad expected; proves the ranges move)
    ab nodeps GGML_GAUDI_BATCH_NOORDER=1
    ;;
gates1)
    echo "=== 1B Q8_0 (shipped default) ==="
    bench g1b -- -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    echo "=== 1B Q4_K_M (shipped default) ==="
    bench g1bk -- -m $MQ4K -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
    echo "=== card MUL_MAT op gate ==="
    ./test-backend-ops -b GAUDI0 -o MUL_MAT >/tmp/h34_gate.log 2>&1
    grep -E "tests passed|backends passed" /tmp/h34_gate.log | head -3
    attest /tmp/h34_gate.log || true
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
*) echo "unknown arm '$stage' (smoke|device|ctl|flush|syncc|drain|flusdrain|stack|verify|p1|d41b|b0trace|nodeps|gates1|ab27)"; exit 1 ;;
esac

echo "### h34 probe stage '$stage' done"
