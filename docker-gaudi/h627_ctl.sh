#!/bin/bash
# h627 control -- the KNOWN-GOOD MME launch, re-run on today's card.
#
# This is h495 form A with the h340/h383 carrier image: the exact programme the
# record says retired six times on 2026-11-18 (mme-code-research 11.104.1, the
# E1 row: ARM=B REPS=1 TILES=2 ENG2=1 SSC=1 -> wait rc=0, target 4, CG 3->4,
# C bit-exact, 0.027 ms). Nothing here is new code: it is the fixture arm whose
# image survived at /tmp/h383probe/h383_base.bin (anchor md5
# 9862cc2edcbb812808b0602d0ecc5dd9) and is staged next to this script.
#
# It answers one question and only one: can this card execute an MME launch at
# all right now, after ten resets today? If it faults, nothing our rung did can
# be concluded until it can; if it retires, our arm differs in a way not yet
# diffed.
#
# Usage: ./h627_ctl.sh
set -u

[ -d /mnt/build_gaudi ] || { echo "h627: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
LOG="$OUT/h627_ctl_h495.$REV.log"
echo "h627 control rev=$REV out=$OUT"

echo "--- image (must be anchor 9862cc2edcbb812808b0602d0ecc5dd9) ---"
md5sum /mnt/build_gaudi/h383_base.bin

echo "--- build (host gcc; standalone fixture probe, NOT a backend rebuild) ---"
# h627: the device image has no /usr/lib/habanalabs; its scal/hl-thunk live in
# /usr/local/lib, and libscal.so is in the BUILD TREE itself (/mnt/build_gaudi),
# which is what LD_LIBRARY_PATH points at and how dlopen resolves it.
gcc -O2 -I. -I/usr/include/drm -o h495_sob_probe h495_sob_probe.c \
    -L/mnt/build_gaudi -L/usr/local/lib -lscal -lhl-thunk 2>&1 | tail -20
gcc_rc=${PIPESTATUS[0]}
if [ "$gcc_rc" -ne 0 ]; then
    # h627: a failed gcc used to be invisible (the pipe hides its rc) and a
    # stale binary from an earlier sync silently ran instead -- name it.
    echo "BUILD FAILED (gcc rc=$gcc_rc) -- no new submit made"
    exit 2
fi
if [ ! -x ./h495_sob_probe ]; then
    echo "BUILD FAILED -- no submit made"
    exit 2
fi
md5sum h495_sob_probe.c
ls -l --time-style=+%Y-%m-%dT%H:%M:%S h495_sob_probe h495_sob_probe.c

echo "--- the E1 arm: ARM=B REPS=${GAUDI_CTL_REPS:-1} TILES=2 ENG2=1 SSC=1 ---"
GAUDI_RPY_DUMP=1 GAUDI_RPY_ARM=B GAUDI_RPY_REPS=${GAUDI_CTL_REPS:-1} GAUDI_RPY_TILES=2 GAUDI_RPY_ENG2=1 GAUDI_RPY_SSC=1 \
    timeout 180 ./h495_sob_probe 0000:01:00.0 /mnt/build_gaudi/h383_base.bin >"$LOG" 2>&1
rc=$?
echo "  rc=$rc log=$LOG"

echo "--- what the record says a good run looks like ---"
echo "  wait rc=0, CG 3->4, MME_CMD 0->0x83ff, C exact 131072/131072 per slice, ~0.027 ms"
echo "--- what this run printed ---"
grep -E "^\[rpy\]" "$LOG" | tail -30
grep -m1 "C_VERDICT" "$LOG" || true
grep -m1 "launch wait" "$LOG" || true
grep -m1 "MME_CMD" "$LOG" || true

echo "h627 control DONE (rev $REV, rc=$rc)"
