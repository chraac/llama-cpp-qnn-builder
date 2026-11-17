#!/bin/bash
# h383 -- CAMPAIGN B RUN: a host-generated MME descriptor on a real MUL_MAT tile.
#
#   bash h383_probe.sh desc    # host build + PRE-CARD GATE ONLY; ZERO submits
#   bash h383_probe.sh a       # ONE submit: T1 = 256 x 32 x 256, fp16 in/fp32 out
#   bash h383_probe.sh b       # ONE submit: T2 = 256 x 32 x 128 (different k)
#
# The generator must degenerate to the proven h289 descriptor byte-for-byte and
# the CB must hash to 6e550409f220be04582c20502a57a6ba BEFORE any submit; the
# binary enforces that itself (the gate runs before the device is opened).
#
# Stop rules: a gate FAIL or a submit/build fault ends the run; T2 is NOT run
# if T1 fails the numeric bar (the delta is recorded, nothing is retuned).
#
# Transport: the set lives in /tmp/h383probe on the card host; headers, scal.h
# and the anchored h284 image are seeded from /tmp/h340probe.
#   ssh chraac@192.168.1.115 'bash /tmp/h383probe/h383_probe.sh desc'
set -u
cd /tmp/h383probe || exit 2
MODE=${1:-desc}
case "$MODE" in
  desc|a|b) ;;
  *) echo "usage: $0 desc|a|b"; exit 2 ;;
esac

IMG=/tmp/h383probe/h383_base.bin
SRC=/tmp/h340probe
ANCHOR=9862cc2edcbb812808b0602d0ecc5dd9
CB_MD5=6e550409f220be04582c20502a57a6ba

# seed headers + scal.h + the anchored image from the h340 probe dir
for f in gaudi2_arc_sched_packets.h gaudi2_arc_eng_packets.h \
         gaudi2_arc_common_packets.h gaudi-arc-cmds.h gaudi-qids.h \
         h289_desc.h scal.h; do
    [ -f "$f" ] || cp "$SRC/$f" . 2>/dev/null
done
[ -f "$IMG" ] || cp "$SRC/h340_base.bin" "$IMG" 2>/dev/null

build_replay() {
    echo "--- BUILD (host gcc; standalone generator, NOT a backend rebuild) ---"
    gcc -O2 -I. -I/usr/include/drm -o h383_descgen h383_descgen.c \
        -L/usr/lib/habanalabs -lscal -lhl-thunk 2>&1
    echo "build_exit=$?"
}

# ---------------------------------------------------------------------------
if [ "$MODE" = "desc" ]; then
(
  echo "=== H383 PRE-CARD GATE (GATE_ONLY: zero submits) @ $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  echo "host=$(hostname) kernel=$(uname -r)"
  echo "--- image (h336/h340 anchor $ANCHOR) ---"
  md5sum "$IMG" "$SRC/h340_base.bin" 2>/dev/null
  echo "--- pre: hl-smi (volatile uncorrectable counter is the last column) ---"
  hl-smi | grep -E 'HL-225|Uncor' || true
  echo "--- sources ---"
  md5sum h383_descgen.c h383_probe.sh 2>/dev/null
  build_replay
  if [ ! -x h383_descgen ]; then
      echo "STOP: the generator did not build -- no submit will be made."
      echo "GATE_VERDICT=CLOSE"
      exit 0
  fi
  echo "--- gate: generator at (256,512,256,dt 8/8) vs h289; no device opened ---"
  GAUDI_RPY_GATE_ONLY=1 timeout 60 ./h383_descgen 0000:01:00.0 "$IMG" > gate.log 2>&1
  GRC=$?
  cat gate.log
  echo "gate_exit=$GRC"
  OK=1
  [ "$GRC" -eq 0 ] || OK=0
  grep -qF 'GATE desc(256,512,256,dt 8/8) 728 B vs h289 build_mul_desc: MATCH, diff_bytes=0' gate.log || OK=0
  grep -qF "GATE cb len=768 md5=$CB_MD5" gate.log || OK=0
  grep -qF 'GATE_VERDICT=PASS' gate.log || OK=0
  grep -qF 'no device opened, no submit' gate.log || OK=0
  echo "precard_gate_verdict=$([ $OK -eq 1 ] && echo PASS || echo FAIL)"
  if [ $OK -eq 1 ]; then
      echo "=== H383 GATE END $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
      echo "GATE_VERDICT=PROCEED"
  else
      echo "=== H383 GATE END $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
      echo "GATE_VERDICT=CLOSE"
  fi
) > h383_desc.log 2>&1
cat h383_desc.log
LOG=h383_desc.log

# ---------------------------------------------------------------------------
else
(
  echo "=== H383 ARM $MODE (ONE submit) @ $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  echo "host=$(hostname) kernel=$(uname -r)"
  echo "--- pre: hl-smi (counter must be 61 at entry) ---"
  hl-smi | grep -E 'HL-225|Uncor' || true
  echo "--- sources ---"
  md5sum h383_descgen.c h383_probe.sh "$IMG" 2>/dev/null
  if [ ! -x h383_descgen ]; then
      echo "STOP: h383_descgen is missing -- run 'h383_probe.sh desc' first (no submit made)."
      exit 2
  fi
  echo "--- RUN arm $MODE (GAUDI_RPY_SHAPE=$MODE; ONE dispatch) ---"
  GAUDI_RPY_SHAPE=$MODE timeout 120 ./h383_descgen 0000:01:00.0 "$IMG" > arm_$MODE.log 2>&1
  RC=$?
  cat arm_$MODE.log
  echo "arm_exit=$RC"
  echo "--- post: hl-smi (counter must stay 61 unless this arm faulted) ---"
  hl-smi | grep -E 'HL-225|Uncor' || true
  echo "--- DATUM (read from the fetched log, not the console) ---"
  grep -hE '\[rpy\] h383 shape=|desc shape dwords|launch submit|launch wait rc|NOTE: wait|\[rpy\] C\[|\[rpy\] G2 |C first8|C last8|C_VERDICT=|TIMING|RESULT=' arm_$MODE.log || true
  grep -hE '\[wit\] t=5s  (MME_CTRL|MME_CMD)|moved MME' arm_$MODE.log || true
  echo "--- fault scan ---"
  grep -inE 'fault|axi error|ppmmu|timeout|failed' arm_$MODE.log || echo "no fault text"
  echo "--- gate line carried into this run ---"
  grep -hE '\[h383\] GATE' arm_$MODE.log || true
  echo "=== H383 ARM $MODE END $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
) > h383_$MODE.log 2>&1
cat h383_$MODE.log
LOG=h383_$MODE.log
fi

# mirror the log where the harness fetches it, if such a path is writable
for d in /mnt/run_logs/gaudi "$HOME/gaudi-device/run_logs/gaudi"; do
    if [ -d "$d" ] && [ -w "$d" ]; then
        cp -f "$LOG" "$d"/ 2>/dev/null
        if [ "$MODE" != "desc" ]; then cp -f "arm_$MODE.log" "$d"/ 2>/dev/null; fi
        echo "mirrored $LOG to $d"
    fi
done
grep -q 'GATE_VERDICT=PROCEED\|RESULT=' "$LOG"
