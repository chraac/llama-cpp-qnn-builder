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
*)
    echo "usage: $0 {attest|img27|img27off|img1|order}" >&2
    exit 2
    ;;
esac

echo "=== h50 arm ${1:-} done rev $REV FAIL=$FAIL ==="
exit $FAIL
