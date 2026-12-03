#!/bin/bash
# h1222 S1 -- where inside scal_init does a user command submission stop
# completing?  (mme-code-research.md §11.179 B)
#
# scal's own init submits eight workloads after resetQMANs and waits each to
# COMPLETED; the last is runCores() inside configEngines(). Only
# configureStreams() (priorities) and activateEngines() (the canary that starts
# the firmware's post-init) follow. The h696 `mme` cell is the host rung (it
# calls scal_init on the card and then retires its MME control). An LD_PRELOAD
# shim over hlthunk_engines_command -- the call runCores() makes just before its
# fence workload -- submits one NOP-only command buffer of its own right after
# each successful call, and waits for it with a bounded budget:
#
#   both probes COMPLETED   a user CS still completes as late as configEngines,
#                           so the kill is at activateEngines or after init
#   a probe BUSY            the kill is earlier than the source pass concluded;
#                           the device resets at fd close (no CS abort exists)
#
# Usage: ./h1222_s1.sh
#   H1222_S1_QID         queue index of the probe (default 4 = PDMA_1_0)
#   H1222_S1_TIMEOUT_US  wait budget per probe (default 1000000)
#   H1222_IMAGE          carrier image (default h383_base.bin)
set -u

[ -d /mnt/build_gaudi ] || { echo "h1222-s1: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
LOG="$OUT/h1222_s1.${REV}.log"
echo "h1222-s1 rev=$REV out=$OUT qid=${H1222_S1_QID:-4}"

command -v gcc >/dev/null 2>&1 || { echo "h1222-s1: no gcc in this container -- cannot build the shim" >&2; exit 2; }
gcc -O2 -Wall -shared -fPIC -o libh1222s1.so h1222_s1_preload.c || { echo "h1222-s1: shim build failed" >&2; exit 2; }
ls -l libh1222s1.so

echo "--- gaudi-bringup h696_mixed cell=mme with the S1 shim preloaded ---"
env GAUDI_H696_CELL=mme \
    GAUDI_MCARR_IMAGE="${H1222_IMAGE:-h383_base.bin}" \
    GAUDI_MCARR_SETTLE_MS="${GAUDI_MCARR_SETTLE_MS:-1000}" \
    H1222_S1_QID="${H1222_S1_QID:-4}" \
    H1222_S1_TIMEOUT_US="${H1222_S1_TIMEOUT_US:-1000000}" \
    LD_PRELOAD="$PWD/libh1222s1.so" \
    ./gaudi-bringup h696_mixed >"$LOG" 2>&1
RC=$?
echo "  rc=$RC log=$LOG"
grep -E '^\[h1222-s1\]' "$LOG" | sed 's/^/  /'
echo "  --- host rung ---"
grep -E '^\[H696\]' "$LOG" | sed 's/^/  /'

if grep -q 'MOCK launcher' "$LOG"; then echo "h1222-s1: MOCK launcher -- nothing ran" >&2; exit 2; fi
if ! grep -q 'PROBE' "$LOG"; then echo "h1222-s1: NO PROBE RAN (the hook was not interposed or runCores was not reached)" >&2; exit 2; fi
if grep -q 'PROBE .* -> COMPLETED' "$LOG"; then
    if grep -q 'PROBE .* -> BUSY' "$LOG"; then
        echo "h1222-s1 MIXED: some probe completed and some stayed BUSY -- read the log"
        exit 1
    fi
    echo "h1222-s1: every probe COMPLETED inside scal_init -- the kill is at activateEngines or after init"
    exit 0
fi
echo "h1222-s1: a probe stayed BUSY inside scal_init -- the kill is earlier than the source pass concluded"
exit 1
