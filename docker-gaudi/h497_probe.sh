#!/bin/bash
# h497 -- THE pp1024 FIFTH POINT, the five-point refit, and the prefill top.
#
# WHAT THIS SETTLES
#   One measured pp1024 cell on the h488 packet (one context, -r 2, one 27B
#   load) against the PRE-REGISTERED band 98.3-103.5 t/s, then a five-point
#   refit of W(n) (ms per prefill) in both forms -- linear a+b*n and
#   quadratic a+b*n+c*n^2 -- with residuals and |c|/se, and the top decision:
#   keep the quadratic only if the fifth point moves |c|/se decisively and the
#   sign is stable; otherwise publish the linear law and say the curvature is
#   unmeasured past 512.  The four-point control is h447_sweep2 (pinned by
#   tools/prefill_curve.py --check); the fifth point is this lane's only run.
#
# THE COMMAND (h488 packet + the two additions named below)
#   ./llama-bench -m models/Qwen3.8-27B-q4.gguf -p 1024 -n 0 -ngl 99 -nkvo 1
#                 -r 2 -lm dio -v
#   Differences from the packet's line, both deliberate:
#     -v                       h455: llama-bench installs a null log callback
#                              that forwards only ERROR, so the INFO evidence
#                              below is invisible without it. The project's
#                              canonical bench line carries it too.
#     GGML_GAUDI_BATCH_TRACE=1 the ONLY way the scratch size is printed
#                              (gaudi-launch-hlthunk.cpp:1725-1727). Overhead is
#                              pass/op-build level, not per-token: h455's
#                              trace-on pp1024 cell landed 0.06 % from law+tower.
#                              Without it the "same allocation path" check has
#                              no log line to read.
#
# ARMS
#   run <slot>    the measured cell. REFUSES without a slot name (exit 3):
#                 one 27B load per container, and a second 27B lane must not
#                 share it. Writes OUT/h497_pp1024.<rev>.log.
#   run2048 <slot>  h507's cell: the same packet at -p 2048 (four 512-token
#                 ubatches). Card-free preflight says it FITS: the scratch set
#                 is ubatch-keyed (h455 trace512 == trace1024, 10 sizes), the
#                 495 MiB compute buffer is n_ctx-flat at n_ubatch 512, the KV
#                 is CPU-resident at -nkvo 1 -> one context ~50 of 126 pages
#                 (agent-plans/llama.cpp/gaudi/h507-pp2048.md). Same refusal
#                 rule; writes OUT/h507_pp2048.<rev>.log.
#   run4096rev <slot>  h539's reversed pp4096 arm -- the one h530 could not
#                 separate. A singleton cell has no -p list-order lever, so the
#                 "reversed" arm is the second independent container pass (the
#                 h447/h523 forward-vs-reversed condition: pp512 102.04 vs
#                 104.03 t/s). SAME command and flags as run4096; writes
#                 OUT/h539_pp4096_rev.<rev>.log (never overwrites h530's log).
#   run8192 <slot>  h539's second extrapolation. -p 8192 -> n_ctx 8192, n_batch
#                 clamped 2048, n_ubatch 512 -> SIXTEEN 512-token ubatches. The
#                 scratch set is ubatch-keyed (the same 10 sizes incl. 2,228,224
#                 B); the compute buffer is n_ubatch-keyed (495 MiB, flat in
#                 n_ctx at n_ubatch 512); the KV is CPU-resident at -nkvo 1
#                 (512.00 MiB at n_ctx 8192). Writes OUT/h539_pp8192.<rev>.log.
#   run4096 <slot>  h530's cell: the same packet at -p 4096 (n_ctx 4096,
#                 n_batch clamped to 2048, n_ubatch 512 -> EIGHT 512-token
#                 ubatches). Card-free preflight says it FITS: the scratch set
#                 is ubatch-keyed (2,228,224 B present, 8,912,896 B absent),
#                 the 495 MiB compute buffer is n_ubatch-keyed, the KV (256 MiB)
#                 is CPU-resident at -nkvo 1 -> ~50 of 126 pages, identical to
#                 pp2048. Same refusal rule; writes OUT/h530_pp4096.<rev>.log.
#   refit [log]   card-free. Reads the pp1024 row from <log> (default
#                 OUT/h497_pp1024.<rev>.log) + the four pinned control points,
#                 fits both forms over four and five points, prints residuals
#                 and |c|/se. Missing fifth point -> four-point control only.
#   publish       refit + the band test + the decision rule, one page.
#
# Usage: ./h497_probe.sh run 27B | run2048 27B | run4096 27B | run4096rev 27B | run8192 27B | refit [log] | publish
# ENV:   H497_DEV (dev tree), H497_LOG (fifth-point log), H497_TIP (rev used in
#        the default log name), RUN_LOG_PATH (container log root).
set -u

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEV="${H497_DEV:-$REPO_ROOT/../llama.cpp}"
M27=models/Qwen3.8-27B-q4.gguf

# The container mounts the builder tree at /mnt/build_gaudi and the logs at
# /mnt/run_logs; the dev box reads the fetched copy under run_logs/gaudi/device.
if [ -d /mnt/build_gaudi ]; then
    IN_CONTAINER=1
    OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
    LOGDIR="$OUT"
else
    IN_CONTAINER=0
    OUT="$REPO_ROOT/run_logs/gaudi/device"
    LOGDIR="$OUT"
fi
REV="${H497_TIP:-$(cat "$REPO_ROOT/build_gaudi/build_rev.txt" 2>/dev/null || echo unknown)}"
LOG5="${H497_LOG:-$LOGDIR/h497_pp1024.$REV.log}"

# The four control points: h447_sweep2.b4baab5fc.log, pinned by
# tools/prefill_curve.py --check (bands 0.27/0.44/0.78/1.23 t/s).
PTS4="32:433.19 128:1411.87 256:2555.40 512:4921.66"
BAND_LO=98.3
BAND_HI=103.5

attest() { # $1 = log
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || {
        echo "  !! NO DEVICE ATTESTATION -- not a Gaudi2 run" >&2; return 1; }
    if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
        echo "  !! MOCK LAUNCHER -- nothing was computed" >&2; return 1
    fi
    return 0
}

run_arm() {
    local slot="${1:-}" rc
    if [ -z "$slot" ]; then
        echo "refuse: no 27B slot named -- usage: $0 run <slot>" >&2
        echo "        (one 27B load per container; a second lane must not share it)" >&2
        exit 3
    fi
    [ -f /mnt/build_gaudi/build_rev.txt ] || { echo "not in the device container" >&2; exit 1; }
    cd /mnt/build_gaudi || exit 1
    REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
    OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT"
    LOG5="$OUT/h497_pp1024.$REV.log"
    [ -f "$M27" ] || { echo "  !! model missing: $M27" >&2; exit 1; }

    echo "=== h497 item 0 -- pp1024, one context, -r 2 (slot: $slot, rev $REV) ==="
    echo "  log: $LOG5"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    GGML_GAUDI_BATCH_TRACE=1 ./llama-bench -m "$M27" -p 1024 -n 0 -ngl 99 -nkvo 1 \
        -r 2 -lm dio -v > "$LOG5" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"

    attest "$LOG5" || exit 1
    echo "  launcher attestations: $(grep -c 'hlthunk launcher: card' "$LOG5")"
    echo "  context params:"
    grep -E 'llama_context: n_(batch|ubatch|ctx)' "$LOG5" | sed 's/^/    /'
    echo "  scratch allocations (bytes -> key; distinct size = same keyed path):"
    sed -nE 's/^.*ggml-gaudi: scratch ([0-9]+) B -> key (0x[0-9a-f]+).*/    \1 B -> \2/p' "$LOG5" \
        | sort | uniq -c
    echo "  scratch alloc/map failures: $(grep -cE 'scratch: [0-9]+ B alloc/map failed' "$LOG5")"
    echo "  launcher count: $(grep -c 'hlthunk launcher ready' "$LOG5") ready / $(grep -c 'hlthunk launcher: card' "$LOG5") card attestation(s)"
    echo "  the packet's scratch size (2 x 544 x 512 x 4 = 2,228,224 B):"
    grep -E 'ggml-gaudi: scratch 2228224 B -> key' "$LOG5" | sed 's/^/    /' || true
    echo "  refusal / failure lines:"
    grep -nE 'scratch: [0-9]+ B alloc/map failed|op not supported|failed to compute graph|failed to decode prompt|llama_bench: error|MOCK' "$LOG5" \
        | sed 's/^/  !! /' || true
    echo "  llama-bench rows:"
    grep -E '^\| (qwen|Qwen)' "$LOG5" | sed 's/^/    /'
    echo "  build: $(grep -m1 '^build:' "$LOG5" || echo 'build: ?')"
    return $rc
}

# h507 item 1 -- the pp2048 cell. Same packet, -p 2048 -> n_batch = n_ctx =
# 2048, n_ubatch = 512 -> FOUR 512-token ubatches (llama-context.cpp clamps
# n_batch to n_ctx and n_ubatch to min(n_batch, 512); llama-bench defaults
# -ub 512). Everything the h497 arm reads is read here, plus the two
# allocation-path lines that pin this packet's identity: the scratch size
# (2 x 544 x 512 x 4 = 2,228,224 B -- n_tok 512, NOT 2048) and the 495 MiB
# compute buffer. 8,912,896 B would be the single-2048-column-ubatch size
# (2 x 544 x 2048 x 4): it must NOT appear.
run2048_arm() {
    local slot="${1:-}" rc
    if [ -z "$slot" ]; then
        echo "refuse: no 27B slot named -- usage: $0 run2048 <slot>" >&2
        echo "        (one 27B load per container; a second lane must not share it)" >&2
        exit 3
    fi
    [ -f /mnt/build_gaudi/build_rev.txt ] || { echo "not in the device container" >&2; exit 1; }
    cd /mnt/build_gaudi || exit 1
    REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
    OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT"
    local LOGX="$OUT/h507_pp2048.$REV.log"
    [ -f "$M27" ] || { echo "  !! model missing: $M27" >&2; exit 1; }

    echo "=== h507 -- pp2048, one context, -r 2 (slot: $slot, rev $REV) ==="
    echo "  log: $LOGX"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    GGML_GAUDI_BATCH_TRACE=1 ./llama-bench -m "$M27" -p 2048 -n 0 -ngl 99 -nkvo 1 \
        -r 2 -lm dio -v > "$LOGX" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"

    attest "$LOGX" || exit 1
    echo "  launcher attestations: $(grep -c 'hlthunk launcher: card' "$LOGX")"
    echo "  context params (n_ctx / n_ubatch = the ubatch count; expect 2048/512 = 4):"
    grep -E 'llama_context: n_(batch|ubatch|ctx) ' "$LOGX" | sed 's/^/    /'
    echo "  scratch allocations (bytes -> key; the set must equal h497's 10):"
    sed -nE 's/^.*ggml-gaudi: scratch ([0-9]+) B -> key (0x[0-9a-f]+).*/    \1 B -> \2/p' "$LOGX" \
        | sort | uniq -c
    echo "  scratch alloc/map failures: $(grep -cE 'scratch: [0-9]+ B alloc/map failed' "$LOGX")"
    echo "  launcher count: $(grep -c 'hlthunk launcher ready' "$LOGX") ready / $(grep -c 'hlthunk launcher: card' "$LOGX") card attestation(s)"
    echo "  the packet's scratch identity (2 x 544 x 512 x 4 = 2,228,224 B; n_tok = 512):"
    grep -E 'ggml-gaudi: scratch 2228224 B -> key' "$LOGX" | sed 's/^/    /' || true
    echo "  the single-2048-column-ubatch signature (2 x 544 x 2048 x 4) -- must be ABSENT:"
    if grep -E 'ggml-gaudi: scratch 8912896 B -> key' "$LOGX"; then
        echo "  !! 8,912,896 B present -- the run did NOT use 512-token ubatches" >&2
    else
        echo "    absent (OK)"
    fi
    echo "  allocation-path lines (compute buffer flat in n_ctx; KV on CPU at -nkvo 1):"
    grep -E 'sched_reserve: +GAUDI0 compute buffer size|CPU KV buffer size|GAUDI Host compute buffer size' \
        "$LOGX" | sed 's/^/    /'
    echo "  refusal / failure lines:"
    grep -nE 'scratch: [0-9]+ B alloc/map failed|op not supported|failed to compute graph|failed to decode prompt|llama_bench: error|MOCK' "$LOGX" \
        | sed 's/^/  !! /' || true
    echo "  llama-bench rows:"
    grep -E '^\| (qwen|Qwen)' "$LOGX" | sed 's/^/    /'
    echo "  build: $(grep -m1 '^build:' "$LOGX" || echo 'build: ?')"
    echo "  discriminating predictions (PREDICTED, not measured):"
    echo "    linear    W(2048) = 19,927.2 ms = 102.77 t/s"
    echo "    quadratic W(2048) = 21,357.2 ms =  95.89 t/s   (gap 7.18 %, band ~2.3 %)"
    return $rc
}

# h530 item 1 -- the pp4096 cell. The first point OUTSIDE the six-point fit
# window (32-2048). Same packet, -p 4096. llama-bench builds n_ctx = 4096,
# n_batch = min(n_ctx, 2048) = 2048 (default -b 2048; two n_batch chunks),
# n_ubatch = 512 -> EIGHT 512-token ubatches (llama-bench.cpp defaults
# n_batch 2048 / n_ubatch 512; llama-context.cpp:342/344 clamps). The scratch
# set is ubatch-keyed, so it must equal pp2048's 10 sizes including
# 2 x 544 x 512 x 4 = 2,228,224 B (n_tok = 512, NOT 4096). The compute buffer
# is n_ubatch-keyed (495 MiB at n_ctx 512/1024/2048), so it stays 495.00 MiB;
# the KV is CPU-resident at -nkvo 1 and grows to 256.00 MiB on the host.
# Device pages: ~50 of 126, identical to pp2048 (no page growth with n_ctx).
# NB the 17,825,792 B scratch (2 x 4352 x 512 x 4, a wider op at n_tok 512) is
# NOT a 4096-column signature and appears at pp2048 too -- do not gate on it.
run4096_arm() {
    local slot="${1:-}" rc
    if [ -z "$slot" ]; then
        echo "refuse: no 27B slot named -- usage: $0 run4096 <slot>" >&2
        echo "        (one 27B load per container; a second lane must not share it)" >&2
        exit 3
    fi
    [ -f /mnt/build_gaudi/build_rev.txt ] || { echo "not in the device container" >&2; exit 1; }
    cd /mnt/build_gaudi || exit 1
    REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
    OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT"
    local LOGX="$OUT/h530_pp4096.$REV.log"
    [ -f "$M27" ] || { echo "  !! model missing: $M27" >&2; exit 1; }

    echo "=== h530 -- pp4096, one context, -r 2 (slot: $slot, rev $REV) ==="
    echo "  log: $LOGX"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    GGML_GAUDI_BATCH_TRACE=1 ./llama-bench -m "$M27" -p 4096 -n 0 -ngl 99 -nkvo 1 \
        -r 2 -lm dio -v > "$LOGX" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"

    attest "$LOGX" || exit 1
    echo "  launcher attestations: $(grep -c 'hlthunk launcher: card' "$LOGX")"
    echo "  context params (n_ctx 4096 / n_batch 2048 clamped / n_ubatch 512 = 8 ubatches):"
    grep -E 'llama_context: n_(batch|ubatch|ctx) ' "$LOGX" | sed 's/^/    /'
    echo "  scratch allocations (bytes -> key; the set must equal pp2048's 10):"
    sed -nE 's/^.*ggml-gaudi: scratch ([0-9]+) B -> key (0x[0-9a-f]+).*/    \1 B -> \2/p' "$LOGX" \
        | sort | uniq -c
    echo "  scratch alloc/map failures: $(grep -cE 'scratch: [0-9]+ B alloc/map failed' "$LOGX")"
    echo "  launcher count: $(grep -c 'hlthunk launcher ready' "$LOGX") ready / $(grep -c 'hlthunk launcher: card' "$LOGX") card attestation(s)"
    echo "  the ubatch-keyed scratch identity (2 x 544 x 512 x 4 = 2,228,224 B; n_tok = 512):"
    grep -E 'ggml-gaudi: scratch 2228224 B -> key' "$LOGX" | sed 's/^/    /' || true
    echo "  the single-2048-column-ubatch signature (2 x 544 x 2048 x 4) -- must be ABSENT:"
    if grep -E 'ggml-gaudi: scratch 8912896 B -> key' "$LOGX"; then
        echo "  !! 8,912,896 B present -- the run did NOT use 512-token ubatches" >&2
    else
        echo "    absent (OK)"
    fi
    echo "  allocation-path lines (compute buffer flat in n_ctx; KV on CPU at -nkvo 1):"
    grep -E 'sched_reserve: +GAUDI0 compute buffer size|CPU KV buffer size|GAUDI Host compute buffer size' \
        "$LOGX" | sed 's/^/    /'
    echo "  refusal / failure lines:"
    grep -nE 'scratch: [0-9]+ B alloc/map failed|op not supported|failed to compute graph|failed to decode prompt|llama_bench: error|MOCK' "$LOGX" \
        | sed 's/^/  !! /' || true
    echo "  llama-bench rows:"
    grep -E '^\| (qwen|Qwen)' "$LOGX" | sed 's/^/    /'
    echo "  build: $(grep -m1 '^build:' "$LOGX" || echo 'build: ?')"
    echo "  predicted (PREDICTED, not measured; six-point quadratic, RMS 37.85, c 9.41 sigma):"
    echo "    W(4096) = 46,515 ms = 88.06 t/s  (the lane packet rounds to 46,530 / 88.03)"
    echo "    band +/-2.3 %: 45,456-47,587 ms = 86.03-90.06 t/s; >5 % out: <44,192 or >48,857 ms"
    echo "    contrast, old five-point linear: 39,814 ms = 102.88 t/s (16.9 % away)"
    return $rc
}

# ------------------------------------------------- h539 boundary arms ---
# h539 -- the pp4096 reversed arm and the pp8192 cell. One 27B load each, one
# container each (slot 2). A generic body prints the four packet confirms from
# the run's OWN log: n_ctx, n_ubatch, the scratch set, and the device pool page
# line (96768 MiB free = 126 x 768 MiB pages; the pool prints no per-run
# accounting line, so the pages-used figure stays the h530/h507 derivation).
pp_arm() { # $1 = p, $2 = log stem, $3 = label, $4 = slot
    local P="$1" STEM="$2" LABEL="$3" slot="${4:-}" rc
    if [ -z "$slot" ]; then
        echo "refuse: no 27B slot named -- usage: $0 $LABEL <slot>" >&2
        echo "        (one 27B load per container; a second lane must not share it)" >&2
        exit 3
    fi
    [ -f /mnt/build_gaudi/build_rev.txt ] || { echo "not in the device container" >&2; exit 1; }
    cd /mnt/build_gaudi || exit 1
    REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
    OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT"
    local LOGX="$OUT/$STEM.$REV.log"
    [ -f "$M27" ] || { echo "  !! model missing: $M27" >&2; exit 1; }

    echo "=== $LABEL -- pp$P, one context, -r 2 (slot: $slot, rev $REV) ==="
    echo "  log: $LOGX"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    GGML_GAUDI_BATCH_TRACE=1 ./llama-bench -m "$M27" -p "$P" -n 0 -ngl 99 -nkvo 1 \
        -r 2 -lm dio -v > "$LOGX" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"

    attest "$LOGX" || exit 1
    echo "  launcher attestations: $(grep -c 'hlthunk launcher: card' "$LOGX")"
    echo "  context params (n_ctx $P / n_batch clamped 2048 / n_ubatch 512 = $(( P / 512 )) ubatches):"
    grep -E 'llama_context: n_(batch|ubatch|ctx) ' "$LOGX" | sed 's/^/    /'
    echo "  scratch allocations (bytes -> key; the ubatch-keyed set must equal h530's 10):"
    sed -nE 's/^.*ggml-gaudi: scratch ([0-9]+) B -> key (0x[0-9a-f]+).*/    \1 B -> \2/p' "$LOGX" \
        | sort | uniq -c
    echo "  scratch alloc/map failures: $(grep -cE 'scratch: [0-9]+ B alloc/map failed' "$LOGX")"
    echo "  device pool page line (96768 MiB free = 126 x 768 MiB pages):"
    grep -m1 -E 'MiB free' "$LOGX" | sed 's/^/    /' || echo "    (no pool line)"
    echo "  the ubatch-keyed scratch identity (2 x 544 x 512 x 4 = 2,228,224 B; n_tok = 512):"
    grep -E 'ggml-gaudi: scratch 2228224 B -> key' "$LOGX" | sed 's/^/    /' || true
    echo "  the single-2048-column-ubatch signature (2 x 544 x 2048 x 4) -- must be ABSENT:"
    if grep -E 'ggml-gaudi: scratch 8912896 B -> key' "$LOGX"; then
        echo "  !! 8,912,896 B present -- the run did NOT use 512-token ubatches" >&2
    else
        echo "    absent (OK)"
    fi
    echo "  allocation-path lines (compute buffer flat in n_ctx; KV on CPU at -nkvo 1):"
    grep -E 'sched_reserve: +GAUDI0 compute buffer size|CPU KV buffer size|GAUDI Host compute buffer size' \
        "$LOGX" | sed 's/^/    /'
    echo "  refusal / failure lines:"
    grep -nE 'scratch: [0-9]+ B alloc/map failed|op not supported|failed to compute graph|failed to decode prompt|llama_bench: error|MOCK' "$LOGX" \
        | sed 's/^/  !! /' || true
    echo "  llama-bench rows:"
    grep -E '^\| (qwen|Qwen)' "$LOGX" | sed 's/^/    /'
    echo "  build: $(grep -m1 '^build:' "$LOGX" || echo 'build: ?')"
    return $rc
}

# h539 item 1 -- the reversed pp4096 arm. Same flags as h530's run4096; the
# pass/container order is the leverage a singleton cell has (h447 forward
# 102.04 vs reversed 104.03 t/s at pp512 is a between-pass spread, not a
# within-run rep spread -- h530's two reps agreed to +/-0.14 t/s).
run4096rev_arm() {
    pp_arm 4096 h539_pp4096_rev "h539 reversed pp4096 (second-container pass)" "${1:-}" || return $?
    echo "  predictions (PREDICTED, never measured):"
    echo "    six-point   W(4096) = 46,515 ms = 88.06 t/s   (band +/-2.3 %: 45,445-47,585 ms / 86.08-90.13 t/s)"
    echo "    seven-point W(4096) = 45,372 ms = 90.28 t/s   (NOT adopted; includes this point)"
    echo "    h530 forward arm was 45,359.9 ms = 90.30 t/s on the same binary 879df48fc"
}

# h539 item 2 -- the pp8192 cell. The second extrapolation. Predictions are
# recomputed from the published laws; the lane packet's 181,176 ms / 45.22 t/s
# is arithmetically inconsistent with its own formula (see the log header) and
# is NOT used.
run8192_arm() {
    pp_arm 8192 h539_pp8192 "h539 pp8192 (sixteen 512-token ubatches)" "${1:-}" || return $?
    echo "  predictions (PREDICTED, never measured; recomputed from the published laws):"
    echo "    six-point   W(8192) = 111,084 ms = 73.75 t/s   (band +/-2.3 %: 108,529-113,639 ms / 72.09-75.48 t/s)"
    echo "    seven-point W(8192) = 104,640 ms = 78.29 t/s   (NOT adopted; gap 6.16 % in time)"
    echo "    packet's 181,176 / 168,975 ms are wrong: W=180.713+9.08611n+0.000543446n^2 gives the above"
}

# ---------------------------------------------------------------- refit ---
refit_arm() {
    local log="${1:-$LOG5}"
    exec "${PYTHON:-python}" -I - "$log" "$PTS4" "$BAND_LO" "$BAND_HI" <<'PY'
import math, os, re, sys

log, pts4, blo, bhi = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
P4 = [(int(a), float(b)) for a, b in (p.split(':') for p in pts4.split())]

def lstsq(xs, ys, deg):
    """Same convention as tools/prefill_curve.py: se from sigma2 * (X'X)^-1."""
    n, k = len(xs), deg + 1
    xtx = [[sum(x ** (i + j) for x in xs) for j in range(k)] for i in range(k)]
    xty = [sum(y * x ** i for x, y in zip(xs, ys)) for i in range(k)]
    m = [xtx[i][:] + [xty[i]] + [1.0 if i == j else 0.0 for j in range(k)] for i in range(k)]
    for i in range(k):
        p = max(range(i, k), key=lambda r: abs(m[r][i])); m[i], m[p] = m[p], m[i]
        d = m[i][i]; m[i] = [x / d for x in m[i]]
        for r in range(k):
            if r != i:
                f = m[r][i]; m[r] = [a - f * b for a, b in zip(m[r], m[i])]
    coef = [m[i][k] for i in range(k)]
    inv = [[m[i][k + 1 + j] for j in range(k)] for i in range(k)]
    pred = [sum(coef[j] * x ** j for j in range(k)) for x in xs]
    resid = [y - p for y, p in zip(ys, pred)]
    rss = sum(r * r for r in resid)
    dof = n - k
    s2 = rss / dof if dof > 0 else float('nan')
    se = [(s2 * inv[i][i]) ** 0.5 if s2 == s2 else float('nan') for i in range(k)]
    return coef, pred, resid, se, s2

def fit_report(xs, ys, deg, label):
    coef, pred, resid, se, s2 = lstsq(xs, ys, deg)
    print(f'\n  {label}: ' + ' + '.join(f'{coef[k]:.6g}*n^{k}' for k in range(deg + 1))
          + f'   (n={len(xs)}, dof={len(xs) - deg - 1})')
    print(f'  {"n":>5} {"obs ms":>10} {"pred ms":>10} {"resid ms":>10} {"resid %":>9}')
    for i, x in enumerate(xs):
        print(f'  {x:5d} {ys[i]:10.2f} {pred[i]:10.2f} {resid[i]:+10.2f} '
              f'{100 * resid[i] / ys[i]:+8.3f}%')
    rms = math.sqrt(sum(r * r for r in resid) / len(resid))
    print(f'  RMS residual {rms:.2f} ms')
    return coef, resid, se, pred

def read_pp(log):
    rx = re.compile(r'\|\s*pp(\d+)\s*\|\s*([\d.]+)\s*±\s*([\d.]+)\s*\|')
    rows = {}
    if not os.path.exists(log):
        return rows, None
    with open(log, encoding='utf-8', errors='replace') as f:
        for line in f:
            m = rx.search(line)
            if m:
                rows.setdefault(int(m.group(1)), []).append(
                    (float(m.group(2)), float(m.group(3))))
    return rows, log

rows, src = read_pp(log)
print(f'## h497 - the five-point refit (fifth-point log: {log})')
if src is None:
    print('  !! fifth-point log missing -- four-point control only')
elif not rows:
    print('  !! no pp row in the log -- four-point control only')

pts5, fifth = list(P4), None
if 1024 in rows:
    if len(rows[1024]) != 1:
        print(f'  !! {len(rows[1024])} pp1024 rows -- ambiguous, not a point'); sys.exit(2)
    t, sig = rows[1024][0]
    fifth = (1024, 1000.0 * 1024 / t)
    pts5.append(fifth)
    print(f'  measured pp1024: {t:.2f} +/- {sig:.2f} t/s = {fifth[1]:.2f} ms')
    inside = blo <= t <= bhi
    print(f'  band {blo}-{bhi} t/s: {"INSIDE" if inside else "OUTSIDE (crossing recorded)"}')
    lo_ms, hi_ms = 1000.0 * 1024 / bhi, 1000.0 * 1024 / blo
    print(f'  band in ms: {lo_ms:.1f} - {hi_ms:.1f} ms; measured {fifth[1]:.1f} ms')
else:
    print(f'  fifth point: ABSENT (no pp1024 row in {log})')
    inside = None

fits = [( [n for n, _ in P4], [w for _, w in P4], 'FOUR POINTS (h447 control)')]
if fifth:
    fits.append(([n for n, w in pts5], [w for _, w in pts5], 'FIVE POINTS'))
for xs, ys, name in fits:
    if len(xs) < 4:
        continue
    print(f'\n### {name}')
    lin, _, se_lin, _ = fit_report(xs, ys, 1, 'linear   W(n)')
    quad, _, se_q, pred_q = fit_report(xs, ys, 2, 'quadratic W(n)')
    c, sc = quad[2], se_q[2]
    print(f'  curvature c = {c:+.6g} +/- {sc:.3g} ms/col^2   |c|/se = '
          f'{abs(c) / sc:.2f}' if sc == sc else '  curvature se undefined (dof 0)')
    print(f'  at 1024: linear {sum(lin[k] * 1024 ** k for k in range(2)):.1f} ms '
          f'({1000.0 * 1024 / sum(lin[k] * 1024 ** k for k in range(2)):.2f} t/s), '
          f'quadratic {pred_q[-1] if xs[-1] == 1024 else sum(quad[k] * 1024 ** k for k in range(3)):.1f} ms '
          f'({1000.0 * 1024 / (pred_q[-1] if xs[-1] == 1024 else sum(quad[k] * 1024 ** k for k in range(3))):.2f} t/s)')

print('\n## the decision rule (pre-registered)')
if inside is None:
    print('  no fifth point -> the linear law stands, curvature unmeasured past 512')
elif not inside:
    print('  OUTSIDE the band -> the crossing is recorded; the law is re-anchored on the')
    print('  four control points; the band is NOT widened after seeing the number')
else:
    print('  INSIDE the band -> refit; keep the quadratic ONLY if the fifth point moves')
    print('  |c|/se decisively and the sign is stable; otherwise publish the linear law')
    print('  and state that the curvature is unmeasured past 512')
PY
}

publish_arm() {
    echo "## h497 -- publish"
    refit_arm "${1:-$LOG5}"
    echo
    echo "  doc: ../agent-plans/llama.cpp/gaudi/h497-prefill-law.md"
    echo "  rule: a predicted t/s is never quoted as measured; the law is an"
    echo "        interpolation over the measured window (32-1024) with the printed band."
}

case "${1:-}" in
    run)      shift; run_arm "$@" ;;
    run2048)  shift; run2048_arm "$@" ;;
    run4096)  shift; run4096_arm "$@" ;;
    run4096rev) shift; run4096rev_arm "$@" ;;
    run8192)  shift; run8192_arm "$@" ;;
    refit)    shift; refit_arm "$@" ;;
    publish)  shift; publish_arm "$@" ;;
    *) echo "usage: $0 run <slot> | run2048 <slot> | run4096 <slot> | run4096rev <slot> | run8192 <slot> | refit [log] | publish [log]" >&2; exit 2 ;;
esac
