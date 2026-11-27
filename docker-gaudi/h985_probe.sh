#!/bin/bash
# h985 -- re-confirm the copy-CS witness at the sprint's closing rev.
#
# The vendor package's central claim: with NO QMAN restore in the run, the copy
# CS read BUSY (raw=1) while the published words advance, and every user CS is
# still LIVE at synchronize. This re-runs the h842 fixture at the built rev.
#
#   run : gaudi-bringup smoke, then h842_repro.sh --expect-fixed with
#         GGML_GAUDI_QMAN_RESTORE unset (the shipped default) and CS_TRACE on.
#
# Readout: the [gaudi-h848-copycs] BUSY lines, the [cs-live] synchronize lines,
# and the count of restore lines (must be 0).
set -u
[ -d /mnt/build_gaudi ] || { echo "h985: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h985.$REV.log"; : > "$LOG"

echo "== h985 copy-CS witness at $REV ==" | tee -a "$LOG"
./gaudi-bringup smoke > "$OUT/h985_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h985_smoke.$REV.log" || { echo "  !! smoke" | tee -a "$LOG"; exit 2; }

FIX=./h842_repro.sh; [ -f "$FIX" ] || { echo "h985: h842_repro.sh not in build_gaudi" >&2; exit 1; }
chmod +x "$FIX" 2>/dev/null || true

unset GGML_GAUDI_QMAN_RESTORE
env GGML_GAUDI_CS_TRACE=1 GGML_GAUDI_QMAN_RESTORE= \
    "$FIX" --expect-fixed 900 > "$OUT/h985_repro.$REV.log" 2>&1
echo "  repro rc=$?" | tee -a "$LOG"

R="$OUT/h985_repro.$REV.log"
echo "  [cs-live] lines: $(grep -ac '\[cs-live\]' "$R" || true)" | tee -a "$LOG"
grep -a '\[cs-live\].*synchronize' "$R" | tail -2 | sed 's/^/   /' | tee -a "$LOG"
echo "  [gaudi-h848-copycs] lines: $(grep -ac 'gaudi-h848-copycs' "$R" || true)" | tee -a "$LOG"
echo "  copycs BUSY raw=1: $(grep -ac 'copycs.*status=BUSY raw=1' "$R" || true)" | tee -a "$LOG"
grep -a 'gaudi-h848-copycs' "$R" | head -10 | sed 's/^/   /' | tee -a "$LOG"
echo "  restore lines: $(grep -aciE 'qman.?restore|restore qid' "$R" || true)" | tee -a "$LOG"
echo "  PASS(0/0): $(grep -ac 'PASS(0/0)' "$R" || true)" | tee -a "$LOG"
grep -aE 'PASS\(0/0\)|FAILED|still in use|Going to reset' "$R" | tail -6 | sed 's/^/   /' | tee -a "$LOG"
echo "== h985 done ==" | tee -a "$LOG"
