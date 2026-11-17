#!/bin/bash
# h381 -- CAMPAIGN A RUN: THE COMPLETION LADDER (card slot 1).
#
#   bash h381_probe.sh gate    # host build + gate-only all four arms; ZERO submits
#   bash h381_probe.sh a1      # ONE submit: the h380 vendor packet order
#   bash h381_probe.sh a2      # ONE submit: a1 + the alloc unit after the list
#   bash h381_probe.sh a3      # ONE submit: a2 + rep0's dispatch barrier LAST
#   bash h381_probe.sh a4      # ONE submit: a1's layout + a 4-entry list (LIST LENGTH)
#
# The ladder is defined in h381_replay.c's header and emitted by ONE function
# (emit_arm_program) that both the gate and the submit path call, so the bytes
# the gate asserts are the bytes the card gets. Plan<->source correction: h380's
# A1 already emits the alloc unit after the DispatchComputeEcbList packet, so
# "the alloc unit after the dispatch list" is read at the WHOLE-list level (the
# single unit moves past all N dispatches) -- a real, single-variable move.
#
# STOP RULES (pre-registered; not edited after a run):
#   * any fault ends the ladder (recorded, not swept)
#   * two consecutive arms with identical rows (retired 2, CG/PI/C identical)
#     mean the order family is exhausted
#   * retired > 2 on any arm = the campaign's answer; later arms are moot
#
# Comparator (do NOT re-measure): retired 2 of 16, CG 3/5/5, CQ_PI 3/5/5,
# C 98304/32768, MME_CTRL identical (h361 sec.11.89 / h361_arm.log).
#
# Transport: the set lives in /tmp/h381probe on the card host; headers, the
# anchored image and the h361 C-checker reference are seeded from /tmp/h380probe.
#   ssh chraac@192.168.1.115 'bash /tmp/h381probe/h381_probe.sh gate'
set -u
cd /tmp/h381probe || exit 2
MODE=${1:-gate}
case "$MODE" in
  gate|a1|a2|a3|a4) ;;
  *) echo "usage: $0 gate|a1|a2|a3|a4"; exit 2 ;;
esac

IMG=/tmp/h381probe/h381_base.bin
SRC=/tmp/h380probe
ANCHOR=9862cc2edcbb812808b0602d0ecc5dd9
UD=0x11000a06
UB="06 0a 00 11 00 00 00 00 01 00 00 00"

# seed headers + image + the h361 reference from the h380 probe dir
for f in gaudi2_arc_sched_packets.h gaudi2_arc_eng_packets.h \
         gaudi2_arc_common_packets.h gaudi-arc-cmds.h gaudi-ecb-list.h \
         gaudi-qids.h h289_desc.h scal.h h361_replay.c; do
    [ -f "$f" ] || cp "$SRC/$f" . 2>/dev/null
done
[ -f "$IMG" ] || cp "$SRC/h380_base.bin" "$IMG" 2>/dev/null

# the C-checker block (from the readback comment to free(c);)
c_checker_block() {
    awk '/---- read C back and compare against the CPU product/{f=1}
         f{print}
         f&&/free\(c\);/{exit}' "$1" | tr -d '\r'
}

build_replay() {
    echo "--- BUILD (host gcc; standalone replay, NOT a backend rebuild) ---"
    gcc -O2 -I. -I/usr/include/drm -o h381_replay h381_replay.c \
        -L/usr/lib/habanalabs -lscal -lhl-thunk 2>&1
    echo "build_exit=$?"
}

gate_one() {   # $1 = arm (a1..a4); appends a PASS/FAIL line to the log
    local A=$1
    GAUDI_RPY_A=$A GAUDI_RPY_ARM=B GAUDI_RPY_GATE_ONLY=1 timeout 60 \
        ./h381_replay 0000:01:00.0 "$IMG" > gate_$A.log 2>&1
    local GRC=$?
    cat gate_$A.log
    echo "gate_arm_${A}_exit=$GRC"
    local OK=1
    [ $GRC -eq 0 ] || OK=0
    grep -q "\[rpy\] ARM_A $A:" gate_$A.log || OK=0
    grep -q "\[lst\] GATE builder dyn md5=192dea95005be1fe3093bc014fa630a3" gate_$A.log || OK=0
    grep -q "\[lst\] GATE builder sta md5=5bcb4b319ec936eed199f37bddffd757" gate_$A.log || OK=0
    grep -q "GATE2 arm=$A rep0 opcode6 units=[0-9]* .*program opcode6 units=1 .* -> PASS" gate_$A.log || OK=0
    grep -q "\[lst\] GATE2 reps1\..* -> PASS" gate_$A.log || OK=0
    grep -q "\[lst\] GATE4 update_recipe words: .* -> PASS" gate_$A.log || OK=0
    grep -q "\[lst\] GATE5 arm=$A dispatches=[0-9]* barrier_packets=[0-9]* .* -> PASS" gate_$A.log || OK=0
    grep -q "\[lst\] GATE5 unit bytes: $(echo "$UB" | sed 's/ / /g') (want dword0=$UD) -> PASS" gate_$A.log || OK=0
    grep -q "\[lst\] GATE5 order: .* -> PASS (span_delta" gate_$A.log || OK=0
    grep -q "\[lst\] GATE release-only barrier at .* dword0=0x10800a06 .* -> PASS" gate_$A.log || OK=0
    grep -q "\[lst\] GATE all invariants PASS -- gate-only, no submit" gate_$A.log || OK=0
    grep -q "\[rpy\] CG counter probe\|\[rpy\] ARM_A .* submitted" gate_$A.log && OK=0   # no submit line
    echo "gate_arm_${A}_verdict=$([ $OK -eq 1 ] && echo PASS || echo FAIL)"
    [ $OK -eq 1 ]
}

# ---------------------------------------------------------------------------
if [ "$MODE" = "gate" ]; then
(
  echo "=== H381 GATE (campaign A run: the ladder apparatus; GATE-ONLY) @ $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  echo "host=$(hostname) kernel=$(uname -r)"
  echo "--- image (h340 anchor $ANCHOR) ---"
  md5sum "$IMG" "$SRC/h380_base.bin" 2>/dev/null
  echo "--- pre: hl-smi ---"
  hl-smi | grep -E 'HL-225|Uncor' || true
  echo "--- sources ---"
  md5sum h381_replay.c h381_probe.sh 2>/dev/null
  build_replay
  if [ ! -x h381_replay ]; then
      echo "STOP: the replay did not build -- no submit will be made."
      echo "GATE_VERDICT=CLOSE"
      exit 0
  fi
  echo "--- C checker: h381 must carry h361's readback block byte-identical ---"
  if [ -f h361_replay.c ]; then
      c_checker_block h381_replay.c > c_h381.txt
      c_checker_block h361_replay.c > c_h361.txt
      if [ -s c_h381.txt ] && cmp -s c_h381.txt c_h361.txt; then
          CCHK=MATCH
      else
          CCHK=MISMATCH
      fi
      echo "c_checker_bytes=$(wc -c < c_h381.txt) c_checker=$CCHK"
      md5sum c_h381.txt c_h361.txt 2>/dev/null
  else
      CCHK=NO_REFERENCE
      echo "c_checker=$CCHK"
  fi
  echo "--- gate-only, one arm at a time (ZERO submits) ---"
  NG=0
  for A in a1 a2 a3 a4; do
      if gate_one "$A"; then NG=$((NG + 1)); fi
  done
  echo "gate_arms_pass=$NG/4"
  if [ "$CCHK" = "MATCH" ] && [ $NG -eq 4 ]; then
      echo "=== H381 GATE END $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
      echo "GATE_VERDICT=PROCEED"
  else
      echo "=== H381 GATE END $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
      echo "GATE_VERDICT=CLOSE"
  fi
) > h381_gate.log 2>&1
cat h381_gate.log
LOG=h381_gate.log

# ---------------------------------------------------------------------------
else
(
  echo "=== H381 ARM $MODE (ONE submit) @ $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  echo "host=$(hostname) kernel=$(uname -r)"
  echo "--- pre: hl-smi (volatile uncorrectable counter is the last column) ---"
  hl-smi | grep -E 'HL-225|Uncor' || true
  echo "--- sources ---"
  md5sum h381_replay.c h381_probe.sh 2>/dev/null
  if [ ! -x h381_replay ]; then
      echo "STOP: h381_replay is missing -- run 'h381_probe.sh gate' first (no submit made)."
      exit 2
  fi
  echo "--- RUN arm $MODE: GAUDI_RPY_A=$MODE GAUDI_RPY_ARM=B (ONE submit) ---"
  GAUDI_RPY_A=$MODE GAUDI_RPY_ARM=B timeout 120 ./h381_replay 0000:01:00.0 "$IMG" > arm_$MODE.log 2>&1
  RC=$?
  cat arm_$MODE.log
  echo "arm_exit=$RC"
  echo "--- post: hl-smi (counter must stay 61 unless this arm faulted) ---"
  hl-smi | grep -E 'HL-225|Uncor' || true
  echo "--- DATUM (read from the fetched log, not the console) ---"
  grep -hE '\[rpy\] ARM_A |submitted dword0|program .* bytes|launch submit|launch wait rc|CG counter probe|\[cgw\] summary|\[rpy\] C\[|C first8|RESULT=' arm_$MODE.log || true
  grep -hE '\[wit\] t=5s  (MME_CTRL|MME_CMD)|moved MME' arm_$MODE.log || true
  echo "--- fault scan ---"
  grep -inE 'fault|axi error|ppmmu|timeout|failed' arm_$MODE.log || echo "no fault text"
  echo "=== H381 ARM $MODE END $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
) > h381_$MODE.log 2>&1
cat h381_$MODE.log
LOG=h381_$MODE.log
fi

# mirror the log where the harness fetches it, if such a path is writable
for d in /mnt/run_logs/gaudi "$HOME/gaudi-device/run_logs/gaudi"; do
    if [ -d "$d" ] && [ -w "$d" ]; then
        cp -f "$LOG" "$d"/ 2>/dev/null
        if [ "$MODE" != "gate" ]; then cp -f "arm_$MODE.log" "$d"/ 2>/dev/null; fi
        echo "mirrored $LOG to $d"
    fi
done
grep -q 'GATE_VERDICT=PROCEED\|RESULT=' "$LOG"
