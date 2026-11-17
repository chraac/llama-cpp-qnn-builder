#!/bin/bash
# h391 -- CAMPAIGN B CLOSE-OUT: ONE one-field delta (dimW 32 -> 512, the proven
# port-aligned tile) through h383's carrier, checked against an f64 reference.
#
#   bash h391_probe.sh gate    # host build + PRE-CARD GATE ONLY; ZERO submits
#   bash h391_probe.sh t1      # ONE submit: 256 x 512 x 256, fp16 in/fp32 out
#
# The gate arm is the control: the generator at (256,512,256,dt 8/8) must
# reproduce the h289 descriptor BYTE-EXACTLY (diff_bytes = 0) and the CB must
# hash to 6e550409f220be04582c20502a57a6ba. The t1 arm is FAIL-CLOSED: the
# binary runs the gate before it opens the device, and this script re-checks
# the gate lines in t1's log; if diff_bytes != 0 (or the gate line is absent)
# it reports FAIL_CLOSED and exits 3 -- no submit is possible.
#
# Pre-registered falsifier (S): the sourced C-store rule is scale-invariant, so
# t1 must ALSO store 3/4 (98304 of 131072; per 1024 = [0..383]+[512..895]).
# If t1 stores all 131072 exactly, the 3/4 defect was dimW=32-specific.
#
# Transport: the set lives in /tmp/h391probe on the card host; headers, scal.h
# and the anchored h284 image are seeded from /tmp/h340probe.
#   ssh chraac@192.168.1.115 'bash /tmp/h391probe/h391_probe.sh gate'
set -u
cd /tmp/h391probe || exit 2
MODE=${1:-gate}
case "$MODE" in
  gate|t1) ;;
  *) echo "usage: $0 gate|t1"; exit 2 ;;
esac

IMG=/tmp/h391probe/h391_base.bin
SRC=/tmp/h340probe
ANCHOR=9862cc2edcbb812808b0602d0ecc5dd9
CB_MD5=6e550409f220be04582c20502a57a6ba
GATE_LINE='GATE desc(256,512,256,dt 8/8) 728 B vs h289 build_mul_desc: MATCH, diff_bytes=0'

# seed headers + scal.h + the anchored image from the h340 probe dir
for f in gaudi2_arc_sched_packets.h gaudi2_arc_eng_packets.h \
         gaudi2_arc_common_packets.h gaudi-arc-cmds.h gaudi-qids.h \
         h289_desc.h scal.h; do
    [ -f "$f" ] || cp "$SRC/$f" . 2>/dev/null
done
[ -f "$IMG" ] || cp "$SRC/h340_base.bin" "$IMG" 2>/dev/null

# where the CB and the result land: /mnt/run_logs/gaudi when the card slot has
# it, else the probe dir
OUTDIR=/mnt/run_logs/gaudi
if ! { [ -d "$OUTDIR" ] && [ -w "$OUTDIR" ]; }; then OUTDIR=/tmp/h391probe; fi
CB_OUT="$OUTDIR/h391_$MODE.cb"

build_probe() {
    echo "--- BUILD (host gcc; standalone generator, NOT a backend rebuild) ---"
    rm -f h391_descgen                     # a stale binary must not survive a failed build
    gcc -O2 -I. -I/usr/include/drm -o h391_descgen h391_descgen.c \
        -L/usr/lib/habanalabs -lscal -lhl-thunk 2>&1
    echo "build_exit=$?"
}

# ---------------------------------------------------------------------------
if [ "$MODE" = "gate" ]; then
(
  echo "=== H391 GATE (GATE_ONLY: zero submits) @ $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  echo "host=$(hostname) kernel=$(uname -r)"
  echo "--- image (h336/h340 anchor $ANCHOR) ---"
  md5sum "$IMG" "$SRC/h340_base.bin" 2>/dev/null
  echo "--- pre: hl-smi (volatile uncorrectable counter is the last column) ---"
  hl-smi | grep -E 'HL-225|Uncor' || true
  echo "--- sources ---"
  md5sum h391_descgen.c h391_probe.sh 2>/dev/null
  build_probe
  if [ ! -x h391_descgen ]; then
      echo "STOP: the generator did not build -- no submit will be made."
      echo "GATE_VERDICT=CLOSE"
      exit 0
  fi
  echo "--- gate: generator at (256,512,256,dt 8/8) vs h289; no device opened ---"
  GAUDI_RPY_SHAPE=gate GAUDI_RPY_GATE_ONLY=1 timeout 60 ./h391_descgen 0000:01:00.0 "$IMG" > gate.log 2>&1
  GRC=$?
  cat gate.log
  echo "gate_exit=$GRC"
  OK=1
  [ "$GRC" -eq 0 ] || OK=0
  grep -qF "$GATE_LINE" gate.log || OK=0
  grep -qF "GATE cb len=768 md5=$CB_MD5" gate.log || OK=0
  grep -qF 'GATE_VERDICT=PASS' gate.log || OK=0
  grep -qF 'no device opened, no submit' gate.log || OK=0
  echo "precard_gate_verdict=$([ $OK -eq 1 ] && echo PASS || echo FAIL)"
  if [ $OK -eq 1 ]; then
      echo "=== H391 GATE END $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
      echo "GATE_VERDICT=PROCEED"
  else
      echo "=== H391 GATE END $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
      echo "GATE_VERDICT=CLOSE"
  fi
) > h391_gate.log 2>&1
cat h391_gate.log
LOG=h391_gate.log

# ---------------------------------------------------------------------------
else
(
  echo "=== H391 ARM t1 (ONE submit) @ $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  echo "host=$(hostname) kernel=$(uname -r)"
  echo "--- pre: hl-smi (counter must be 61 at entry) ---"
  hl-smi | grep -E 'HL-225|Uncor' || true
  echo "--- sources ---"
  md5sum h391_descgen.c h391_probe.sh "$IMG" 2>/dev/null
  if [ ! -f h391_descgen.c ]; then
      echo "FAIL_CLOSED: h391_descgen.c is missing -- no submit made."
      echo "ARM_VERDICT=FAIL_CLOSED"
      exit 3
  fi
  build_probe
  if [ ! -x h391_descgen ]; then
      echo "FAIL_CLOSED: the generator did not build -- no submit made."
      echo "ARM_VERDICT=FAIL_CLOSED"
      exit 3
  fi
  echo "--- RUN arm t1 (GAUDI_RPY_SHAPE=t1; gate runs before the device opens; ONE dispatch) ---"
  GAUDI_RPY_SHAPE=t1 GAUDI_RPY_GATE_ONLY=0 GAUDI_RPY_DUMP_CB="$CB_OUT" \
      timeout 180 ./h391_descgen 0000:01:00.0 "$IMG" > arm_$MODE.log 2>&1
  RC=$?
  cat arm_$MODE.log
  echo "arm_exit=$RC"
  # FAIL-CLOSED: no submit is reported unless the byte-exact control ran first
  G_OK=1
  grep -qF "$GATE_LINE" arm_$MODE.log || G_OK=0
  grep -qF 'GATE_VERDICT=PASS' arm_$MODE.log || G_OK=0
  if [ $G_OK -ne 1 ]; then
      echo "FAIL_CLOSED: the (256,512,256) control did not report diff_bytes=0 -- this run carries no submit."
      echo "ARM_VERDICT=FAIL_CLOSED"
      exit 3
  fi
  grep -qF 'launch submit 0' arm_$MODE.log || echo "NOTE: no successful submit line (treat as no submit)."
  echo "--- post: hl-smi (counter must stay 61 unless this arm faulted) ---"
  hl-smi | grep -E 'HL-225|Uncor' || true
  echo "--- CB ---"
  ls -l "$CB_OUT" 2>/dev/null || echo "no CB dump"
  echo "--- DATUM (read from the fetched log, not the console) ---"
  grep -hE '\[rpy\] h391 arm=|desc shape dwords|launch submit|launch wait rc|NOTE: wait|\[rpy\] C\[|\[rpy\] G2 |C first8|C last8|STORE_MAP|C_VERDICT=|TIMING|RESULT=' arm_$MODE.log || true
  grep -hE '\[wit\] t=5s  (MME_CTRL|MME_CMD)|moved MME' arm_$MODE.log || true
  echo "--- fault scan ---"
  grep -inE 'fault|axi error|ppmmu|timeout|failed' arm_$MODE.log || echo "no fault text"
  echo "--- gate line carried into this run ---"
  grep -hE '\[h391\] GATE' arm_$MODE.log || true
  echo "--- store-rule falsifier (S) ---"
  if grep -qF 'STORE_MAP written=131072 of 131072' arm_$MODE.log; then
      echo "FALSIFIER_S=REFUTED (all outputs stored; the 3/4 defect was dimW=32-specific)"
  elif grep -qF 'STORE_MAP written=98304 of 131072' arm_$MODE.log; then
      echo "FALSIFIER_S=CONFIRMED (3/4 stored at dimW=512; the sourced rule is scale-invariant)"
  else
      echo "FALSIFIER_S=NOT_EVALUATED (no exact 131072/98304 STORE_MAP line)"
  fi
  echo "=== H391 ARM t1 END $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
) > h391_$MODE.log 2>&1
cat h391_$MODE.log
LOG=h391_$MODE.log
fi

# mirror the log where the harness fetches it, if such a path is writable
for d in /mnt/run_logs/gaudi "$HOME/gaudi-device/run_logs/gaudi"; do
    if [ -d "$d" ] && [ -w "$d" ]; then
        cp -f "$LOG" "$d"/ 2>/dev/null
        if [ "$MODE" != "gate" ]; then cp -f "arm_$MODE.log" "$d"/ 2>/dev/null; fi
        echo "mirrored $LOG to $d"
    fi
done

# exit status: gate PROCEED = 0; gate CLOSE = 1; t1 FAIL_CLOSED = 3; t1 run = 0
if [ "$MODE" = "t1" ] && grep -qF 'ARM_VERDICT=FAIL_CLOSED' "$LOG"; then
    echo "h391: FAIL_CLOSED -- no submit was carried"
    exit 3
fi
grep -q 'GATE_VERDICT=PROCEED\|RESULT=' "$LOG"
