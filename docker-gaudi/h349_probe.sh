#!/bin/bash
# h349 Item 0 -- FORM A byte gate. PRE-CARD ONLY: this driver builds the
# standalone replay with the host gcc and runs GAUDI_RPY_GATE_ONLY=1, which
# opens the device, builds the form-A scheduler program and asserts the three
# gate invariants, then exits BEFORE the first PDMA/launch submit. It makes
# ZERO submits and does NOT build the backend or touch the dev tree.
#
# Transport (same as h340, which is the proven path for this replay): the file
# set lives in /tmp/h349probe on the card host and is run over ssh there. The
# probe seeds the headers and the anchored image from /tmp/h340probe (the
# h340/h336 artifacts), so no backend artifact is needed.
#
#   ssh chraac@192.168.1.115 'bash /tmp/h349probe/h349_probe.sh'
#
# PASS = all three gate items green:
#   GATE1  the builder 256-B ECB pair md5 == the h336 control
#          (dyn 6bc6ce121be9f26a82aad20f1ca1279f, sta 5bcb4b319ec936eed199f37bddffd757)
#   GATE2  rep 0 alloc dword0 == 0x11000a06 and reps 1..15 carry no
#          alloc-barrier opcode (6) and none of the bytes 06 0a 80 11
#   GATE3  rep0_len - rep1_len == 12 bytes
# A red gate stops here: no submit, the emitted bytes stay in the log.
set -u
cd /tmp/h349probe || exit 2
T0E=$(date +%s)
T0=$(date -u +%Y-%m-%dT%H:%M:%SZ)
LOG=h349_gate.log
IMG=/tmp/h349probe/h349_base.bin
SRC=/tmp/h340probe
ANCHOR=9862cc2edcbb812808b0602d0ecc5dd9

# seed the headers + the anchored image from the h340 probe dir (byte-identical)
for f in gaudi2_arc_sched_packets.h gaudi2_arc_eng_packets.h \
         gaudi2_arc_common_packets.h gaudi-arc-cmds.h gaudi-ecb-list.h \
         gaudi-qids.h h289_desc.h scal.h; do
    [ -f "$f" ] || cp "$SRC/$f" . 2>/dev/null
done
[ -f "$IMG" ] || cp "$SRC/h340_base.bin" "$IMG" 2>/dev/null

{
  echo "=== H349 ITEM 0 (form A byte gate) @ $T0 (epoch $T0E) ==="
  echo "host=$(hostname) kernel=$(uname -r)"
  echo "--- image (h340 anchor $ANCHOR) ---"
  md5sum "$IMG" "$SRC/h340_base.bin" 2>/dev/null
  echo "--- pre: hl-smi (volatile uncorrectable counter is the last column) ---"
  hl-smi
  echo "--- sources ---"
  md5sum h349_replay.c h349_probe.sh 2>/dev/null
  echo "--- BUILD (host gcc; standalone replay, NOT a backend rebuild) ---"
  gcc -O2 -I. -I/usr/include/drm -o h349_replay h349_replay.c \
      -L/usr/lib/habanalabs -lscal -lhl-thunk 2>&1
  BRC=$?
  echo "build_exit=$BRC"

  GATE_OK=0
  if [ $BRC -ne 0 ]; then
    echo "STOP: the replay did not build -- no submit made."
  else
    echo "--- PRE-CARD GATE (GAUDI_RPY_GATE_ONLY=1; device opened, ZERO submits) ---"
    GAUDI_RPY_GATE_ONLY=1 timeout 60 ./h349_replay 0000:01:00.0 "$IMG" > gate.log 2>&1
    GRC=$?
    cat gate.log
    echo "gate_exit=$GRC"

    # no-submit canary: the gate-only run must not have submitted anything.
    # The PDMA arms print "[rpy] <tag> #<n>"; the launch prints "launch submit".
    if grep -qE '\[rpy\] (img-chunk|operands) +#[0-9]|\[rpy\] launch submit' gate.log; then
      echo "STOP: gate-only run made a submit -- contract violated."
    else
      echo "no_submit=CONFIRMED"
      if [ "$GRC" -eq 0 ] \
         && grep -q 'GATE builder dyn md5=6bc6ce121be9f26a82aad20f1ca1279f' gate.log \
         && grep -q 'GATE builder sta md5=5bcb4b319ec936eed199f37bddffd757' gate.log \
         && grep -q 'GATE1 builder pair md5==control: dyn=PASS sta=PASS; bytes==GOLDEN: dyn=PASS sta=PASS -> PASS' gate.log \
         && grep -q 'GATE2 rep0 alloc dword0=0x11000a06' gate.log \
         && grep -q 'GATE2 reps1..15 no alloc opcode6=0 no 06 0a 80 11=0' gate.log \
         && grep -q 'GATE3 per-rep length delta rep0-rep1=12 bytes -> PASS' gate.log \
         && grep -q 'GATE all invariants PASS -- gate-only, no submit' gate.log; then
        GATE_OK=1
      fi
    fi
  fi
  echo "precard_gate_verdict=$([ $GATE_OK -eq 1 ] && echo PASS || echo FAIL)"

  if [ $GATE_OK -eq 1 ]; then
    echo "--- gate item summary ---"
    grep -E 'GATE1 |GATE2 |GATE3 |GATE program_start|GATE program_bytes|GATE release-only' gate.log
    echo "ITEM 0 GREEN: form A's bytes are proven pre-card; no submit was made."
  else
    echo "--- gate item summary (RED) ---"
    grep -E 'GATE1 |GATE2 |GATE3 |GATE program_start|GATE program_bytes|GATE release-only|WARN' gate.log
    echo "ITEM 0 RED: do not submit; the emitted bytes above are the record."
  fi

  echo "--- post: hl-smi (no submit expected; counter must not move) ---"
  hl-smi | grep -E 'HL-225|Uncor|AIP  Name|=====' || true
  echo "--- kernel log since @$T0E (filtered) ---"
  journalctl -k --since "@$T0E" 2>/dev/null | grep -Ei 'habanalabs|OPCODE|PMMU|reset|QMAN|MME' || echo "(no matching kernel lines)"
  echo "--- files ---"
  md5sum h349_replay.c h349_replay gate.log 2>/dev/null
  echo "=== H349 ITEM 0 END $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
} > "$LOG" 2>&1
cat "$LOG"
[ "$(grep -c 'precard_gate_verdict=PASS' "$LOG")" -gt 0 ]
