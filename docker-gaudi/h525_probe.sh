#!/bin/bash
# h525 -- is the 1B Q4_K_M repack fault caused by the profiling BUILD, or by
# the shipped tree / the card state?
#
# ONE falsifiable question. The faulting arms so far (h499 validation/preflight,
# h517 off) all ran build_gaudi_h499: rev 2d88d855c, -DGGML_GAUDI_PROFILING=on.
# h517 proved the fault survives the profiler being switched OFF at runtime
# (GGML_GAUDI_PROFILE empty), but every faulting tree also lacked the runtime
# LUT arena (kernels/tpc_func_lut*.bin) that every PASSING tree carries.
# That makes the LUT staging an uncontrolled variable; this lane controls it.
#
# PRE-REGISTERED ARMS (one 1B Q4_K_M cell each: -p 32 -n 64 -ngl 99 -nkvo 1 -r 1)
#   a       build_gaudi_h525     rev 2d88d855c  PROFILING=off  LUT staged
#   a_nolut build_gaudi_h525     same binary                   LUT absent
#           (the exact staged state of the faulting trees; distinguishes the
#            profiling hook from the missing LUT arena)
#   b       build_gaudi          rev 879df48fc  shipped, plain  LUT staged
#   c       build_gaudi_h525_prof rev 2d88d855c PROFILING=on   LUT staged
#           (~= build_gaudi_h499 + LUT; brackets the profiling build with the
#            same staged artifacts as arm a)
#
# DECISION TREE (written before any run; a device fault stops the lane):
#   1. arm a. FAULT  -> the profiling flag is NOT the trigger; stop (tree/card
#                       unresolved within the 1-fault budget).
#   2. arm a PASSES -> arm a_nolut.
#        a_nolut FAULTS -> the missing LUT arena, not the profiling hook, is
#                          the trigger; stop.
#        a_nolut PASSES -> arm c (profiling build, same staged state).
#          c FAULTS -> the profiling build/tree is the trigger.
#          c PASSES -> the fault does not reproduce; the prior fault was
#                      card/session state.
#
# Usage (inside the device container): ./h525_probe.sh a|a_nolut|b|c
# ENV: RUN_LOG_PATH (default /mnt/run_logs), H525_MODEL.
set -u

MODEL="${H525_MODEL:-models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf}"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
FAULT_RE='repack: reading the weight back failed|tpc_hbw_rresp_err|not completed'
ARM="${1:-}"

[ -d /mnt/build_gaudi ] || { echo "h525_probe: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
mkdir -p "$OUT" || exit 1

case "$ARM" in
    a|a_nolut|b|c) ;;
    *) echo "usage: ./h525_probe.sh a|a_nolut|b|c" >&2; exit 2 ;;
esac

attest() { # $1 = log
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || {
        echo "  !! NO DEVICE ATTESTATION -- not a Gaudi2 run" >&2; return 1; }
    if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
        echo "  !! MOCK LAUNCHER -- nothing was computed" >&2; return 1
    fi
    grep -m1 '\[gaudi-device\] hlthunk launcher: card' "$1" | sed 's/^/  /'
    return 0
}

LOG="$OUT/h525_${ARM}.${REV}.log"
LUTS="$(ls kernels/tpc_func_lut*.bin 2>/dev/null | tr '\n' ' ')"
echo "=== h525 arm $ARM -- rev $REV, profiling=$( [ "$ARM" = c ] && echo on || echo off ) ==="
echo "  tree : $(pwd)"
echo "  LUT  : ${LUTS:-<ABSENT>}"
echo "  model: $MODEL"
echo "  cell : -p 32 -n 64 -ngl 99 -nkvo 1 -r 1"
echo "  log  : $LOG"
[ -f "$MODEL" ] || { echo "  !! model missing: $MODEL" >&2; exit 1; }

echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
# Profiler OFF for every arm (an empty value = off in both build kinds), so
# arm c is the h517 runtime state and arm a is a plain build.
GGML_GAUDI_PROFILE= timeout 1800 ./llama-bench -m "$MODEL" -p 32 -n 64 \
    -ngl 99 -nkvo 1 -r 1 > "$LOG" 2>&1
RC=$?
echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $RC"
attest "$LOG" || exit 1

if grep -Eq "$FAULT_RE" "$LOG"; then
    echo "  RESULT: FAULT (device-level). Verbatim:"
    grep -nE 'not completed|no pass snapshot|LIN_DMA|repack|failed|error' "$LOG" | sed 's/^/    /' || true
    exit 3
fi
if [ "$RC" -ne 0 ]; then
    echo "  RESULT: FAIL (exit $RC, not the known fault). Tail:"
    tail -20 "$LOG" | sed 's/^/    /' >&2
    exit "$RC"
fi
if ! grep -Eq '^\| (meta|Llama|llama|qwen).*\| +(pp[0-9]+|tg[0-9]+) +\|' "$LOG"; then
    echo "  RESULT: UNKNOWN -- exit 0 but no llama-bench row (empty run?)" >&2
    tail -20 "$LOG" | sed 's/^/    /' >&2
    exit 4
fi
echo "  RESULT: PASS"
grep -E '^\| (meta|Llama|llama)' "$LOG" | sed 's/^/    /'
exit 0
