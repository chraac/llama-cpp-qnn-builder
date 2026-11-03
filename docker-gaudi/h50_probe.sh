#!/bin/bash
# h50 lane A probe -- item 0 of h50-s13b-bytes-handover.md: re-price the launch
# path on c2ddc2b66. Two questions, one binary, no source change:
#   bytes   does the 27B still stage a pass image every token (S13-B alive)?
#   carrier does removing every ordering chunk still buy >= 20 % (item 1)?
#
#   attest    gaudi-bringup smoke: card canary, real hlthunk, rev printed.
#             No model load.
#   img27     27B Q4_0 (-nkvo), arena ON, GGML_GAUDI_IMG_HASH: appended
#             bytes per pass = the S13-B metric.
#   img27off  the same + GGML_GAUDI_IMG_ARENA=0: the metric's positive
#             control (the whole per-pass image; h9's ~132 KB/pass).
#   img1      1B Q8_0, arena ON, DEVICE KV (llama-cli's -nkvo is a boolean,
#             so omitting it is the device cache): harness control
#             (h26: 0.27 MB/token, 225/255 passes stage 0 B).
#   order     BATCH_NOORDER ceiling, shipped vs =1, 1B -nkvo 0 and 27B -nkvo 1,
#             llama-bench -p 32 -n 16 -r 2. Incoherent by design: timing only.
#
# h50 item 1 (dev f80dd5312): GGML_GAUDI_WAIT_FOLD folds a consumer-side wait
# program and that queue's next op program into ONE CB (engine-barrier
# ordering). Arms:
#   wfcanary  1B only, -p 1 -n 1 shipped vs fold. The merged CB is a new size
#             class: any CB-fetch/capacity fault or reset here stops the phase
#             BEFORE a 27B load. Also asserts the census reports folded > 0.
#   wfall     wfcanary then wf in one container; aborts before any 27B load if
#             the canary fails.
#   wf        A/B: 1B Q8_0 -nkvo 0 and 27B Q4_0 -nkvo 1, llama-bench
#             -p 32 -n 16 -r 2, shipped vs WAIT_FOLD=1 (2 x 27B loads).
#   wftext    greedy 16 tokens, shipped vs fold, byte-identical: 1B Q8_0,
#             1B Q4_K_M (device KV) and 27B Q4_0 (2 x 27B loads).
#   wfclose   MUL_MAT correctness (shipped + fold) then the 27B d4chk pair
#             with the fold on (1 x 27B load).
#   wfdet1b   determinism 8 x 64 tok, 1B Q8_0, fold on.
#   wfdet27a  27B determinism 4 x 64 tok, fold on (half A of the 4+4 rule).
#   wfdet27b  the same, half B; the two hashes must agree across invocations.
#
# Knob semantics (gaudi-launch-hlthunk.cpp):
#   GGML_GAUDI_IMG_ARENA parses strcmp(v,"0"), so only the literal 0 is off.
#   GGML_GAUDI_BATCH_NOORDER uses env_on(): empty is OFF, "0" is ON. The
#   shipped arm is therefore an EMPTY assignment, the ceiling arm is =1.
#   Both knobs are set INLINE here, never through --env: a name the compose
#   allowlist drops silently reads as shipped.
#
# GGML_GAUDI_IMG_HASH writes one row per flush: "pass,bytes,hash". In arena
# mode `bytes` is what THIS pass newly appended (0 on a repeated graph); with
# IMG_ARENA=0 it is the whole per-pass image (gaudi-launch-hlthunk.cpp:2494-
# 2498). The CSV MUST land under /mnt/run_logs/gaudi: /tmp is not fetched back.
#
# One model load per invocation by construction; `order` is the exception
# (two ledger loads per model, the card host's per-invocation budget).
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GGML_GAUDI_REQUIRE_DEVICE=1

M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1K=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
M27=models/Qwen3.8-27B-q4.gguf
LM="-lm dio"
A1="-m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 2 $LM"
A27="-m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM"
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT=/mnt/run_logs/gaudi
FAIL=0

echo "=== h50 lane A $(date -u +%Y-%m-%dT%H:%M:%SZ) rev $REV arm ${1:-} ==="

attest() { # logfile [bench|test|cli] -> 0 when the Gaudi2 really ran this process
    local log="$1" mode="${2:-cli}" rc=0
    if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$log"; then
        echo "  !! NO DEVICE ATTESTATION — the launcher was not the hlthunk one"; rc=1
    fi
    if grep -q '\[gaudi-device\] MOCK launcher' "$log"; then
        echo "  !! RAN ON THE CPU MOCK — this is not a Gaudi2 result"; rc=1
    fi
    if [ "$mode" = bench ] && ! grep -qE '\| +GAUDI +\|' "$log"; then
        echo "  !! llama-bench backend column is not GAUDI"; rc=1
    fi
    return $rc
}

mem() { # tag — the 14 GB card host, loud on purpose
    free -m | awk -v t="$1" '/^Mem:/  {printf "--- mem %s: used %d MB, avail %d MB, cached %d MB ---\n", t, $3, $7, $6}
                             /^Swap:/ {printf "--- swap %s: used %d MB ---\n", t, $3}'
}

# The byte datum. `n` is the decode token count; per the plan's reading rule
# the pass count is constant per step, so passes/step = rows / (n + 1) (the
# prompt step is one token: -p 32 is the literal string "32").
summarize_csv() { # csv nsteps tag
    local csv="$1" n="$2" tag="$3" rows per
    if [ ! -s "$csv" ]; then
        echo "  !! $tag: no CSV rows at $csv (GGML_GAUDI_IMG_HASH did not take)"; FAIL=1; return 1
    fi
    rows=$(wc -l < "$csv")
    per=$(( rows / (n + 1) ))
    echo "  $tag: rows=$rows steps=$(( n + 1 )) passes/step=$per remainder=$(( rows % (n + 1) ))"
    awk -F, -v per="$per" '
        { n++; tot += $2
          if ($2 == 0) z++; else nz++
          g = int((n-1)/per); tok[g] += $2 }
        END {
          if (per < 1) { print "  (passes/step=0: cannot group)"; exit }
          nt = int((n-1)/per) + 1
          printf("  total staged %d B over %d passes: zero-byte %d (%.1f%%), non-zero %d, mean %.1f B/pass\n",
                 tot, n, z, 100*z/n, nz, tot/n)
          line = ""
          for (i = 0; i < nt; i++) line = line sprintf("%.2f ", tok[i]/1048576)
          printf("  per-step MB: %s\n", line)
          first = -1
          for (i = 0; i < nt; i++) if (tok[i] == 0) { first = i; break }
          printf("  first all-zero step: %d\n", first)
          lo = (nt > 16) ? nt - 16 : 0
          s = 0; for (i = lo; i < nt; i++) s += tok[i]
          printf("  LAST %d steps (window %d..%d): %.3f MB/step, %.1f KB/pass\n",
                 nt - lo, lo, nt - 1, s/(nt-lo)/1048576, s/(nt-lo)/per/1024)
        }' "$csv" | sed 's/^/  /'
    echo "  last step, zero-byte passes: $(tail -n "$per" "$csv" | awk -F, '$2==0{z++} END{print z+0}') / $per"
    echo "  last step, non-zero passes (offset:bytes): $(tail -n "$per" "$csv" \
        | awk -F, '$2>0{printf "%d:%d ", NR-1, $2} END{if (NR==0) printf "none"}')"
    echo "  non-zero pass byte values over the run (count x bytes, low 12):"
    awk -F, '$2>0{print $2}' "$csv" | sort -n | uniq -c | head -12 | sed 's/^/    /'
}

# arena counters at teardown: an `arena reset`, `arena full` or resets > 0
# invalidates a byte reading (h26/h38).
arena_counters() { # log
    # The debug_dump counters (hits/misses/resets) are emitted from the
    # launcher destructor, and GGML_LOG_INFO there is silent at this rev
    # (h29 trap) — their absence is expected and NOT evidence. A pass after
    # an arena reset re-appends its bytes, so a reset inside the steady-state
    # window shows up in the CSV as a non-zero row; that is the validity check.
    grep -E 'CB arena: |arena reset|arena full|SRAM too small' "$1" | sed 's/^/  /'
    if ! grep -qE 'CB arena: |arena reset' "$1"; then
        echo "  (no destructor counters: silent at this rev — validity from the CSV)"
    fi
}

bench() { # tag [ENV=VAL ...] -- llama-bench args
    local tag="$1"; shift
    local -a envs=()
    while [ "$1" != "--" ]; do envs+=("$1"); shift; done
    shift
    echo "=== $tag ==="
    if ! env "${envs[@]}" ./llama-bench "$@" >"/tmp/h50_$tag.log" 2>&1; then
        echo "!! $tag failed — tail:"; tail -12 "/tmp/h50_$tag.log" | sed 's/^/  /'
        FAIL=1; return 1
    fi
    grep -E '\| +(pp[0-9]+|tg[0-9]+) +\| +[0-9]' "/tmp/h50_$tag.log" | sed 's/^/  /'
    grep -E '\[gaudi-device\] hlthunk launcher: card' "/tmp/h50_$tag.log" | head -1 | sed 's/^/  /'
    if ! attest "/tmp/h50_$tag.log" bench; then echo "!! $tag NOT ATTESTED"; FAIL=1; fi
    cp "/tmp/h50_$tag.log" "$OUT/h50_$tag.$REV.log" 2>/dev/null || true
}

# --- phase 2 (WAIT_FOLD) helpers -------------------------------------------

# 16 greedy tokens. Extraction is h29's (`> France` .. `Exiting`, minus the
# perf/rate lines); an empty file is a failure, never a match.
gen16() { # out [ENV=VAL ...] -- llama-cli args
    local _out="$1"; shift
    local -a _e=()
    while [ "$1" != "--" ]; do _e+=("$1"); shift; done
    shift
    if ! env "${_e[@]}" timeout 400 ./llama-cli "$@" -p France -n 16 --temp 0 -st $LM \
            </dev/null > "$_out.log" 2>&1; then
        echo "!! $_out generation exited nonzero — tail:"; tail -12 "$_out.log" | sed 's/^/  ! /'
        FAIL=1; return 1
    fi
    sed -n '/^> France$/,/^Exiting/p' "$_out.log" \
        | grep -v -E 't/s|llama_perf|^[[:space:]]*$|^Exiting|^> France|\[gaudi-|ggml-gaudi:' > "$_out"
    attest "$_out.log" cli || { echo "!! $_out NOT ATTESTED"; FAIL=1; return 1; }
    if [ ! -s "$_out" ]; then
        echo "!! EMPTY GENERATION ($_out) — tail:"; tail -12 "$_out.log" | sed 's/^/  ! /'
        FAIL=1; return 1
    fi
}

checktext() { # tag ref cand -- byte identity, printing both hashes
    local _h1 _h2
    _h1=$(sha256sum "$2" | cut -c1-16); _h2=$(sha256sum "$3" | cut -c1-16)
    if [ ! -s "$2" ] || [ ! -s "$3" ]; then
        echo "  $1: FAIL — empty text (ref $2, cand $3)"; FAIL=1; return 1
    fi
    if cmp -s "$2" "$3"; then
        echo "  $1: MATCH (byte-identical, sha $_h1)"
    else
        echo "  $1: DIFF — ref sha $_h1, fold sha $_h2"
        diff "$2" "$3" | head -12 | sed 's/^/  /'
        FAIL=1
    fi
}

benchtps() { # log phase -> the t/s column of that row
    awk -v p="$2" '$0 ~ "\\| +" p " +\\|" {print $(NF-3); exit}' "$1" 2>/dev/null
}

deltas() { # tagShip tagFold — pp32/tg16 percent change, fold vs shipped
    local a="$OUT/h50_$1.$REV.log" b="$OUT/h50_$2.$REV.log" p av bv
    for p in pp32 tg16; do
        av=$(benchtps "$a" "$p"); bv=$(benchtps "$b" "$p")
        awk -v p="$p" -v a="$av" -v b="$bv" 'BEGIN {
            if (a == "" || a + 0 == 0 || b == "") {
                printf "  %s: MISSING row (shipped=%s fold=%s)\n", p, a, b; exit
            }
            printf "  %s: shipped %.2f -> fold %.2f  (%+.1f %%)\n", p, a, b, 100*(b-a)/a
        }'
    done
}

verdict_tg() { # label tagShip tagFold min_pct
    local a b
    a=$(benchtps "$OUT/h50_$2.$REV.log" tg16); b=$(benchtps "$OUT/h50_$3.$REV.log" tg16)
    awk -v l="$1" -v a="$a" -v b="$b" -v m="$4" 'BEGIN {
        if (a == "" || a + 0 == 0 || b == "") { printf "  %s: UNDECIDED (missing tg16)\n", l; exit }
        printf "  %s: tg16 %+.1f %% — %s (+%s %% required)\n", l, 100*(b-a)/a,
               (b >= a*(100+m)/100 ? "PASS" : "BELOW THRESHOLD"), m
    }'
}

# --- phase 2 (item 1, WAIT_FOLD) arms --------------------------------------

wfcanary_arm() {
    echo "=== wfcanary: 1B Q8_0 -p 1 -n 1, shipped vs WAIT_FOLD=1 ==="
    echo "    the merged CB is a NEW SIZE CLASS: any fault/capacity error/reset"
    echo "    here stops the phase before a 27B load"
    mem before
    local arm rc
    for arm in ship fold; do
        local -a e=()
        [ "$arm" = fold ] && e=(GGML_GAUDI_WAIT_FOLD=1 GGML_GAUDI_LAUNCH_TIMING=1)
        env "${e[@]}" timeout 300 ./llama-cli -m $M1 -p 1 -n 1 -ngl 99 \
            --temp 0 -st $LM </dev/null >"/tmp/h50_wfcanary_$arm.log" 2>&1
        rc=$?
        echo "  [$arm] exit $rc"
        grep -E '\[gaudi-device\] hlthunk launcher: card' "/tmp/h50_wfcanary_$arm.log" \
            | head -1 | sed "s/^/  [$arm] /"
        attest "/tmp/h50_wfcanary_$arm.log" cli || { echo "!! wfcanary $arm NOT ATTESTED"; FAIL=1; }
        if grep -qE 'ggml-gaudi: (arena full|batch: pass image full|batch: SRAM too small|no SRAM)' \
                "/tmp/h50_wfcanary_$arm.log"; then
            echo "!! wfcanary $arm CAPACITY/FETCH ERROR"
            grep -E 'ggml-gaudi: (arena full|batch: pass image full|batch: SRAM too small|no SRAM)' \
                "/tmp/h50_wfcanary_$arm.log" | sed "s/^/  [$arm] ! /"
            FAIL=1
        fi
        [ "$rc" = 124 ] && { echo "!! wfcanary $arm TIMED OUT (possible device wedge)"; FAIL=1; }
        if [ "$arm" = fold ]; then
            grep -E '\[gaudi-timing\] --- chunks:' "/tmp/h50_wfcanary_$arm.log" | sed 's/^/  /'
            if ! grep -qE '\[gaudi-timing\] --- chunks: .*\([1-9][0-9]* folded into op chunks' \
                    "/tmp/h50_wfcanary_$arm.log"; then
                echo "  !! the census reports ZERO folded waits — WAIT_FOLD is not engaging"
                FAIL=1
            fi
        fi
        cp "/tmp/h50_wfcanary_$arm.log" "$OUT/h50_wfcanary_$arm.$REV.log" 2>/dev/null || true
    done
    sed -n '/^> 1$/,/^Exiting/p' /tmp/h50_wfcanary_ship.log \
        | grep -v -E 't/s|llama_perf|^[[:space:]]*$|^Exiting|^> 1|\[gaudi-|ggml-gaudi:' > /tmp/h50_wfcanary_ship.txt
    sed -n '/^> 1$/,/^Exiting/p' /tmp/h50_wfcanary_fold.log \
        | grep -v -E 't/s|llama_perf|^[[:space:]]*$|^Exiting|^> 1|\[gaudi-|ggml-gaudi:' > /tmp/h50_wfcanary_fold.txt
    checktext wfcanary /tmp/h50_wfcanary_ship.txt /tmp/h50_wfcanary_fold.txt
    mem after
    return $FAIL
}

wf_arm() {
    echo "=== wf: WAIT_FOLD A/B, llama-bench -p 32 -n 16 -r 2 ==="
    bench wf1b_ship -- $A1
    bench wf1b_fold GGML_GAUDI_WAIT_FOLD=1 -- $A1
    deltas wf1b_ship wf1b_fold
    verdict_tg 1B_Q8_0 wf1b_ship wf1b_fold 3
    mem before27
    bench wf27_ship -- $A27
    bench wf27_fold GGML_GAUDI_WAIT_FOLD=1 -- $A27
    deltas wf27_ship wf27_fold
    verdict_tg 27B_Q4_0 wf27_ship wf27_fold 3
    mem after27
}

wfba_arm() {
    # Order confound control: the A/B above runs shipped before fold on both
    # models. Reverse it on the 1B (no 27B load) so a monotonic drift cannot
    # manufacture the regression.
    echo "=== wfba: 1B order-reversed confirmation (fold FIRST, then shipped) ==="
    bench wf1b_fold_b GGML_GAUDI_WAIT_FOLD=1 -- $A1
    bench wf1b_ship_b -- $A1
    deltas wf1b_ship_b wf1b_fold_b
    verdict_tg 1B_Q8_0_BA wf1b_ship_b wf1b_fold_b 3
}

wfimg_arm() {
    # Mechanism check, 1B only (no 27B load): is the folded CB a cache MISS?
    # The merged key mixes the op key with the wait program's content hash; if
    # the wait bytes vary per pass, the merged block re-stages every pass and
    # the regression is a key defect, not an intrinsic cost of folding.
    echo "=== wfimg: 1B Q8_0 decode, WAIT_FOLD=1, IMG_HASH (merged-CB staging) ==="
    mem before
    GGML_GAUDI_WAIT_FOLD=1 GGML_GAUDI_IMG_HASH="$OUT/h50_wfimg.csv" \
        timeout 600 ./llama-cli -m $M1 -ngl 99 -c 512 -p 32 -n 16 \
            --temp 0 -st -v $LM </dev/null >/tmp/h50_wfimg.log 2>&1
    echo "  llama-cli exit $?"
    attest /tmp/h50_wfimg.log cli || { echo "!! wfimg NOT ATTESTED"; FAIL=1; }
    arena_counters /tmp/h50_wfimg.log
    summarize_csv "$OUT/h50_wfimg.csv" 16 wfimg
    mem after
    cp /tmp/h50_wfimg.log "$OUT/h50_wfimg.$REV.log" 2>/dev/null || true
}

wftext_arm() {
    # llama-cli's -nkvo is a BOOLEAN flag: device KV is "omit it", never
    # "-nkvo 0" (the 0 would become a positional arg). 27B needs -c 512.
    echo "=== wftext: greedy 16 tokens, shipped vs WAIT_FOLD=1 (byte-identical) ==="
    gen16 /tmp/h50_t_1b_q8_ship -- -m $M1 -ngl 99
    gen16 /tmp/h50_t_1b_q8_fold GGML_GAUDI_WAIT_FOLD=1 -- -m $M1 -ngl 99
    checktext "1B Q8_0 (-nkvo 0)" /tmp/h50_t_1b_q8_ship /tmp/h50_t_1b_q8_fold
    gen16 /tmp/h50_t_1b_q4k_ship -- -m $M1K -ngl 99
    gen16 /tmp/h50_t_1b_q4k_fold GGML_GAUDI_WAIT_FOLD=1 -- -m $M1K -ngl 99
    checktext "1B Q4_K_M (-nkvo 0)" /tmp/h50_t_1b_q4k_ship /tmp/h50_t_1b_q4k_fold
    mem before27
    gen16 /tmp/h50_t_27_ship -- -m $M27 -c 512 -ngl 99 -nkvo
    gen16 /tmp/h50_t_27_fold GGML_GAUDI_WAIT_FOLD=1 -- -m $M27 -c 512 -ngl 99 -nkvo
    checktext "27B Q4_0 (-nkvo)" /tmp/h50_t_27_ship /tmp/h50_t_27_fold
    mem after27
}

wfclose_arm() {
    echo "=== gate: MUL_MAT (target 532/532, 2/2 backends), shipped + WAIT_FOLD=1 ==="
    local arm rc n
    for arm in ship fold; do
        local -a e=()
        [ "$arm" = fold ] && e=(GGML_GAUDI_WAIT_FOLD=1)
        env "${e[@]}" ./test-backend-ops test -o MUL_MAT -b GAUDI0 \
            >"/tmp/h50_gate_$arm.log" 2>&1
        rc=$?
        echo "  [$arm] rc=$rc"
        grep -E "tests passed|backends passed|FAIL|alloc failed" "/tmp/h50_gate_$arm.log" \
            | tail -4 | sed "s/^/  [$arm] /"
        attest "/tmp/h50_gate_$arm.log" test || { echo "!! gate $arm NOT ATTESTED"; FAIL=1; }
        [ $rc -ne 0 ] && { echo "!! gate $arm rc=$rc"; FAIL=1; }
        cp "/tmp/h50_gate_$arm.log" "$OUT/h50_gate_$arm.$REV.log" 2>/dev/null || true
    done
    echo "=== d4chk: 27B Q4_0 pair, WAIT_FOLD=1 (target 0/129) ==="
    mem before
    env GGML_GAUDI_WAIT_FOLD=1 GGML_GAUDI_D4_Q4_CHECK=1 GGML_GAUDI_D4_Q4=1 \
        timeout 600 ./llama-cli -m $M27 -c 512 -p France -n 1 -ngl 99 -nkvo $LM -st --temp 0 \
        </dev/null >/tmp/h50_d4chk.log 2>&1
    echo "  llama-cli exit $?"
    attest /tmp/h50_d4chk.log cli || { echo "!! d4chk NOT ATTESTED"; FAIL=1; }
    n=$(grep -c 'gaudi-d4chk' /tmp/h50_d4chk.log)
    local bad ctl
    bad=$(grep 'gaudi-d4chk' /tmp/h50_d4chk.log | grep -cE 'up bad [1-9]|gate bad [1-9]')
    ctl=$(grep 'gaudi-d4chk' /tmp/h50_d4chk.log | grep -cE 'ctl bad [1-9]')
    echo "  d4chk: self-checks $n   fused!=single $bad   ctl fail $ctl"
    [ "$bad" -ne 0 ] && { echo "!! d4chk fused!=single is non-zero"; FAIL=1; }
    [ "$n" -lt 100 ] && { echo "!! d4chk ran too few self-checks ($n, expected 129)"; FAIL=1; }
    cp /tmp/h50_d4chk.log "$OUT/h50_d4chk.$REV.log" 2>/dev/null || true
    mem after
}

wfdet_arm() { # label model runs [extra llama-cli args...]
    local label="$1" model="$2" runs="$3"; shift 3
    echo "=== determinism: $label, $runs runs x 64 tok, WAIT_FOLD=1 ==="
    if env P1_MODEL="$model" P1_RUNS="$runs" P1_TOK=64 GGML_GAUDI_WAIT_FOLD=1 \
            ./p1_race.sh -c 512 "$@" >"/tmp/h50_det_$label.log" 2>&1; then
        grep -E "^run |^=== config|^determinism:" "/tmp/h50_det_$label.log" | sed 's/^/  /'
    else
        echo "!! determinism $label FAILED — tail:"
        tail -20 "/tmp/h50_det_$label.log" | sed 's/^/  /'
        FAIL=1
    fi
    cp "/tmp/h50_det_$label.log" "$OUT/h50_det_$label.$REV.log" 2>/dev/null || true
}

mkdir -p "$OUT"

case "${1:-}" in
attest)
    echo "=== gaudi-bringup smoke (card canary, no model) ==="
    if ./gaudi-bringup smoke >/tmp/h50_smoke.log 2>&1; then
        sed 's/^/  /' /tmp/h50_smoke.log
    else
        echo "!! smoke FAILED — output:"; sed 's/^/  ! /' /tmp/h50_smoke.log; FAIL=1
    fi
    grep -q 'RUNG 1 PASS' /tmp/h50_smoke.log || { echo "!! no RUNG 1 PASS"; FAIL=1; }
    grep -q '^card: ' /tmp/h50_smoke.log || { echo "!! no card line"; FAIL=1; }
    while IFS= read -r line; do echo "  $line"; done < <(grep -E '^card: |hlthunk version|RUNG 1' /tmp/h50_smoke.log)
    cp /tmp/h50_smoke.log "$OUT/h50_attest.$REV.log" 2>/dev/null || true
    ;;
img27)
    echo "=== 27B Q4_0 decode (-p 32 -n 48), arena ON, IMG_HASH ==="
    mem before
    GGML_GAUDI_IMG_HASH="$OUT/h50_img27.csv" \
        timeout 1200 ./llama-cli -m $M27 -ngl 99 -nkvo -c 512 -p 32 -n 48 \
            --temp 0 -st -v $LM </dev/null >/tmp/h50_img27.log 2>&1
    echo "  llama-cli exit $?"
    grep -E '\[gaudi-device\] hlthunk launcher: card' /tmp/h50_img27.log | head -1 | sed 's/^/  /'
    attest /tmp/h50_img27.log cli || { echo "!! img27 NOT ATTESTED"; FAIL=1; }
    grep -E 'llama_perf|eval time' /tmp/h50_img27.log | tail -3 | sed 's/^/  /'
    arena_counters /tmp/h50_img27.log
    summarize_csv "$OUT/h50_img27.csv" 48 img27
    mem after
    cp /tmp/h50_img27.log "$OUT/h50_img27.$REV.log" 2>/dev/null || true
    ;;
img27off)
    echo "=== 27B Q4_0 decode, IMG_ARENA=0 (the metric's positive control) ==="
    mem before
    GGML_GAUDI_IMG_HASH="$OUT/h50_img27off.csv" GGML_GAUDI_IMG_ARENA=0 \
        timeout 1200 ./llama-cli -m $M27 -ngl 99 -nkvo -c 512 -p 32 -n 48 \
            --temp 0 -st -v $LM </dev/null >/tmp/h50_img27off.log 2>&1
    echo "  llama-cli exit $?"
    grep -E '\[gaudi-device\] hlthunk launcher: card' /tmp/h50_img27off.log | head -1 | sed 's/^/  /'
    attest /tmp/h50_img27off.log cli || { echo "!! img27off NOT ATTESTED"; FAIL=1; }
    grep -E 'llama_perf|eval time' /tmp/h50_img27off.log | tail -3 | sed 's/^/  /'
    arena_counters /tmp/h50_img27off.log
    summarize_csv "$OUT/h50_img27off.csv" 48 img27off
    mem after
    cp /tmp/h50_img27off.log "$OUT/h50_img27off.$REV.log" 2>/dev/null || true
    ;;
img1)
    echo "=== 1B Q8_0 decode (-p 32 -n 16), arena ON, DEVICE KV, IMG_HASH ==="
    mem before
    GGML_GAUDI_IMG_HASH="$OUT/h50_img1.csv" \
        timeout 600 ./llama-cli -m $M1 -ngl 99 -c 512 -p 32 -n 16 \
            --temp 0 -st -v $LM </dev/null >/tmp/h50_img1.log 2>&1
    echo "  llama-cli exit $?"
    grep -E '\[gaudi-device\] hlthunk launcher: card' /tmp/h50_img1.log | head -1 | sed 's/^/  /'
    attest /tmp/h50_img1.log cli || { echo "!! img1 NOT ATTESTED"; FAIL=1; }
    arena_counters /tmp/h50_img1.log
    summarize_csv "$OUT/h50_img1.csv" 16 img1
    mem after
    cp /tmp/h50_img1.log "$OUT/h50_img1.$REV.log" 2>/dev/null || true
    ;;
order)
    # The carrier ceiling. NOORDER=1 in the env array: env_on(), so the
    # shipped arm is the empty assignment. Same container, same binary.
    bench o1b_ship -- $A1
    bench o1b_noord GGML_GAUDI_BATCH_NOORDER=1 -- $A1
    mem before27
    bench o27_ship -- $A27
    bench o27_noord GGML_GAUDI_BATCH_NOORDER=1 -- $A27
    mem after27
    ;;
wfcanary)  wfcanary_arm ;;
wfall)     wfcanary_arm || exit 1; wf_arm ;;
wf)        wf_arm ;;
wfba)      wfba_arm ;;
wfimg)     wfimg_arm ;;
wftext)    wftext_arm ;;
wfclose)   wfclose_arm ;;
wfdet1b)   wfdet_arm 1b_q8 "$M1"  8 ;;
wfdet27a)  wfdet_arm 27a   "$M27" 4 -nkvo ;;
wfdet27b)  wfdet_arm 27b   "$M27" 4 -nkvo ;;
*)
    echo "usage: $0 {attest|img27|img27off|img1|order|wfcanary|wfall|wf|wfba|wfimg|wftext|wfclose|wfdet1b|wfdet27a|wfdet27b}" >&2
    exit 2
    ;;
esac

echo "=== h50 arm ${1:-} done rev $REV FAIL=$FAIL ==="
exit $FAIL
