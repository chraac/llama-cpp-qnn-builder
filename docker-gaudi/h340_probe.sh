#!/bin/bash
# h340 -- publish a BUILDER-EMITTED 256-B pair (the shell h336 proved), then
# price the MME GEMM for the first time. Runs on the card host from
# /tmp/h340probe. Host gcc; 0 model loads.
#
# Budget: ONE session, ONE builder-arm run (+ its GAUDI_RPY_REPS re-submits):
#   gate-only (ZERO submits) is the canary for the C transcription;
#   then the builder arm: Item 1 (one submit, C bit-exact, MME_CTRL moves) and
#   Item 2 (GAUDI_RPY_REPS re-dispatches of the same GEMM, timed).
# Stop at the first fault; no retry, no variant sweep.
set -u
cd /tmp/h340probe || exit 2
T0E=$(date +%s)
T0=$(date -u +%Y-%m-%dT%H:%M:%SZ)
LOG=h340_run.log
IMG=/tmp/h340probe/h340_base.bin
ANCHOR=9862cc2edcbb812808b0602d0ecc5dd9
REPS=${GAUDI_RPY_REPS:-20}

# seed the headers + anchored image from the h336 probe dir (byte-identical)
for f in gaudi2_arc_sched_packets.h gaudi2_arc_eng_packets.h \
         gaudi2_arc_common_packets.h gaudi-arc-cmds.h gaudi-qids.h h289_desc.h; do
    [ -f "$f" ] || cp "/tmp/h336probe/$f" . 2>/dev/null
done
[ -f "$IMG" ] || cp /tmp/h336probe/h336_base.bin "$IMG" 2>/dev/null

{
  echo "=== H340 @ $T0 (epoch $T0E) ==="
  echo "host=$(hostname) kernel=$(uname -r)"
  echo "--- image (anchor h336_base.bin = $ANCHOR) ---"
  md5sum "$IMG" /tmp/h336probe/h336_base.bin 2>/dev/null
  echo "--- pre: hl-smi (volatile uncorrectable counter is the last column) ---"
  hl-smi
  echo "--- BUILD (host gcc; the replay is a host program) ---"
  md5sum h340_replay.c
  gcc -O2 -I. -I/usr/include/drm -o h340_replay h340_replay.c \
      -L/usr/lib/habanalabs -lscal -lhl-thunk 2>&1
  BRC=$?
  echo "build_exit=$BRC"

  if [ $BRC -ne 0 ]; then
    echo "STOP: the replay did not build -- no submit made."
  else
    echo "--- PRE-CARD GATE (GAUDI_RPY_GATE_ONLY=1; device opened, ZERO submits) ---"
    GAUDI_RPY_GATE_ONLY=1 timeout 60 ./h340_replay 0000:01:00.0 "$IMG" > gate.log 2>&1
    GRC=$?
    cat gate.log
    echo "gate_exit=$GRC"

    GATE_OK=0
    if [ "$GRC" -eq 0 ] \
       && grep -q 'builder 256-B pair == GOLDEN (h336 control) bytes: MATCH' gate.log \
       && grep -q 'GATE builder md5==control: dyn=PASS sta=PASS; bytes==GOLDEN: dyn=PASS sta=PASS PASS' gate.log \
       && grep -q 'GATE anchored image patched pair == GOLDEN == builder: PASS' gate.log \
       && grep -q 'GATE builder dyn md5=6bc6ce121be9f26a82aad20f1ca1279f' gate.log \
       && grep -q 'GATE builder sta md5=5bcb4b319ec936eed199f37bddffd757' gate.log \
       && grep -q 'GATE all invariants PASS' gate.log; then
      GATE_OK=1
    fi
    echo "precard_gate_verdict=$([ $GATE_OK -eq 1 ] && echo PASS || echo FAIL)"

    if [ $GATE_OK -ne 1 ]; then
      echo "STOP: the pre-card gate failed -- no submit made."
    else
      echo "--- ARM builder (Item 1 one submit + Item 2 REPS=$REPS timing) ---"
      GAUDI_RPY_LISTS=builder GAUDI_RPY_REPS="$REPS" timeout 240 \
          ./h340_replay 0000:01:00.0 "$IMG" > arm_builder.log 2>&1
      BRC2=$?
      cat arm_builder.log
      echo "builder_exit=$BRC2"
      echo "--- post-builder: hl-smi ---"
      hl-smi | grep -E 'HL-225|Uncor'

      VOK=0
      if [ "$BRC2" -eq 0 ] \
         && grep -q 'RESULT=LAUNCH_RETIRED' arm_builder.log \
         && grep -q 'launch wait rc=0' arm_builder.log \
         && grep -q 'published lists = BUILDER' arm_builder.log \
         && grep -q 'C\[262144 f16\] 1536.0=131072 sentinel=131072 other=0 max_abs_diff=0 mismatches=0' arm_builder.log \
         && grep -q 'moved MME_CTRL  before=0xc27ffe00' arm_builder.log; then
        VOK=1
      fi
      echo "builder_verdict=$([ $VOK -eq 1 ] && echo PASS || echo FAIL)"
      echo "--- Item 2 timing line ---"
      grep -E 'MME timing|MME shape' arm_builder.log || echo "(no timing line)"
    fi
  fi

  echo "--- kernel log since @$T0E (filtered) ---"
  journalctl -k --since "@$T0E" | grep -Ei 'habanalabs|OPCODE|PMMU|reset|QMAN|MME' || echo "(no matching kernel lines)"
  echo "--- kernel log since @$T0E (all lines count) ---"
  journalctl -k --since "@$T0E" | wc -l
  echo "--- files ---"
  md5sum h340_replay.c h340_replay gate.log arm_builder.log 2>/dev/null
  echo "=== H340 END $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
} > "$LOG" 2>&1
cat "$LOG"
