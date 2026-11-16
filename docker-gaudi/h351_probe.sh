#!/bin/bash
# h351 -- FORM A, CORRECTED GATE + the TWO-ARM lifecycle ladder (11.86.5).
#
#   bash h351_probe.sh            # Item 0 only: both gates, ZERO submits
#   bash h351_probe.sh arm        # Item 1: gate A, gate B, then arm A, arm B
#
# Item 0 builds the standalone replay with the host gcc and runs
# GAUDI_RPY_GATE_ONLY=1, which opens the device, builds the form-A program and
# asserts the gate invariants, then exits BEFORE the first PDMA/launch submit.
# Zero submits, and it does NOT build the backend.
#
# h351's changes from h349, all named in the plan:
#   1. gate item 3 is a CONTENT check on the alloc unit's own 12 bytes, not a
#      0-based span delta. h349 asserted rep0_len - rep1_len == 12 and measured
#      16, because at ring offset 216 the dispatch crosses the 256-B
#      command-packet boundary and ring_pad_to appends a 4-B `05 00 00 00` NOP.
#   2. a dword0 DECODE asserted against the arm's row of 11.86.5's lifecycle
#      table (opcode / cg / target / rel / alloc / b2b / ngrp).
#   3. an ARM SELECTOR, GAUDI_RPY_ARM=A|B|C:
#      A = (alloc 0, rel 0) -- the vendor TEST harness's shape (allocSoSet=false
#          everywhere). NEVER run in our replay before h351.
#      B = (alloc 1, rel 0) -- h349 form A: allocated, never freed.
#      C = (alloc 1, rel 1) -- the vendor PRODUCTION shape: recipe_launcher.cpp
#          does one addAllocBarrierForLaunch(true,true) then N dispatches.
#      All keep b2b_exec_with_no_fence = 0 (bit 25) this round.
#
# Transport (same as h340, the proven path for this replay): the file set lives
# in /tmp/h351probe on the card host and is run over ssh there. The probe seeds
# the headers and the anchored image from /tmp/h340probe (the h340/h336
# artifacts), so no backend artifact is needed.
#
#   ssh chraac@192.168.1.115 'bash /tmp/h351probe/h351_probe.sh [arm]'
#
# PASS (gate) = for EACH arm every item green:
#   GATE1  the builder 256-B ECB pair md5 == the h336 control
#   GATE2  exactly one opcode-6 unit in rep 0, dword0 == the arm's word, the
#          decode == the arm's row; reps 1..15 carry no opcode 6 and no
#          06 0a 80 11
#   GATE3  the 12 bytes at the unit's own offset == dword0 | 00 00 00 00 |
#          01 00 00 00, and what follows is nothing or the 4-B ring-pad NOP
#   release-only 0x10800a06 @ +1008
# A red gate stops here: no submit, the emitted bytes stay in the log.
#
# PRE-REGISTERED ARM OUTCOMES (written before the run; do not edit after):
#   A retires N=16 while B reproduces the rep-6 cutoff -> the per-rep 1/1
#      release path AND its allocation were the blocker; adopt (0,0).
#   both arms retire N=16 -> the lifecycle is not the blocker; the repeat
#      itself works once the host round-trip is removed; classify wall/16.
#   (h351's source recon, after the plan was written, showed the vendor
#   PRODUCTION shape is (1,1), not (0,0) -- (0,0) is only the test harness.
#   Arm C was added BEFORE any submit, so all three are pre-registered.)
#   both arms hit the same rep-6 cutoff -> the failure is in the
#      dispatch/completion path, not the SO-set lifecycle; record what was NOT
#      isolated; CLOSE the lifecycle item, no sweep; b2b=1 is the successor.
#   wall/16 ~= 21.8 us -> per-dispatch host-bound; form B is the successor.
#   wall/16 ~= 0.155-0.62 us -> the 432.5-TFLOPS geometry bound stands.
#   C or MME_CTRL unmoved -> the dispatch did not compute; REJECT that arm.
# A wall/16 BELOW 0.000155 ms is a stale-SOB underestimate (arm B never frees
# its set) -- a switch signal to form B, not a record. Run A first, then B.
set -u
cd /tmp/h351probe || exit 2
MODE=${1:-gate}
# H351_ARMS selects the arm set. Default ABC. h351 re-armed BC only after arm
# A faulted the device: A is RETIRED as a fault and must never be re-run.
ARMS=${H351_ARMS:-ABC}
T0E=$(date +%s)
T0=$(date -u +%Y-%m-%dT%H:%M:%SZ)
IMG=/tmp/h351probe/h351_base.bin
SRC=/tmp/h340probe
ANCHOR=9862cc2edcbb812808b0602d0ecc5dd9

case "$MODE" in
  gate) LOG=h351_gate.log ;;
  arm)  LOG=h351_arm.log  ;;
  *) echo "usage: $0 [gate|arm]"; exit 2 ;;
esac

# the preregistered per-arm unit bytes and dword0
unit_bytes() { case "$1" in A) echo "06 0a 00 10 00 00 00 00 01 00 00 00";;
                            B) echo "06 0a 00 11 00 00 00 00 01 00 00 00";;
                            C) echo "06 0a 80 11 00 00 00 00 01 00 00 00";; esac; }
unit_dw0()   { case "$1" in A) echo "0x10000a06";; B) echo "0x11000a06";; C) echo "0x11800a06";; esac; }
arm_alloc()  { case "$1" in A) echo 0;; B) echo 1;; C) echo 1;; esac; }
arm_rel()    { case "$1" in A) echo 0;; B) echo 0;; C) echo 1;; esac; }

# seed the headers + the anchored image from the h340 probe dir (byte-identical)
for f in gaudi2_arc_sched_packets.h gaudi2_arc_eng_packets.h \
         gaudi2_arc_common_packets.h gaudi-arc-cmds.h gaudi-ecb-list.h \
         gaudi-qids.h h289_desc.h scal.h; do
    [ -f "$f" ] || cp "$SRC/$f" . 2>/dev/null
done
[ -f "$IMG" ] || cp "$SRC/h340_base.bin" "$IMG" 2>/dev/null

gate_check() {   # $1 = arm (A|B), $2 = the gate log to judge; sets GATE_OK
  local A=$1 L=$2 UB UD UA UR
  UB=$(unit_bytes "$A"); UD=$(unit_dw0 "$A"); UA=$(arm_alloc "$A"); UR=$(arm_rel "$A")
  GATE_OK=0
  if grep -qE '\[rpy\] (img-chunk|operands) +#[0-9]|\[rpy\] launch submit' "$L"; then
    echo "STOP: gate-only arm $A made a submit -- contract violated."
    return
  fi
  echo "no_submit_arm_$A=CONFIRMED"
  if [ "$GRC" -eq 0 ] \
     && grep -q 'GATE builder dyn md5=6bc6ce121be9f26a82aad20f1ca1279f' "$L" \
     && grep -q 'GATE builder sta md5=5bcb4b319ec936eed199f37bddffd757' "$L" \
     && grep -q 'GATE1 builder pair md5==control: dyn=PASS sta=PASS; bytes==GOLDEN: dyn=PASS sta=PASS -> PASS' "$L" \
     && grep -q "GATE2 DWORD0 arm=$A decode: opcode=6 cg=0 target=5 rel=$UR alloc=$UA b2b=0 ngrp=1 (want opcode=6 cg=0 target=5 rel=$UR alloc=$UA b2b=0 ngrp=1) -> PASS" "$L" \
     && grep -q "GATE2 rep0 alloc dword0=$UD" "$L" \
     && grep -q 'GATE2 reps1..15 no alloc opcode6=0 no 06 0a 80 11=0' "$L" \
     && grep -qE "GATE3 unit @[0-9]+ len=12 bytes: $UB -> PASS" "$L" \
     && grep -qE 'GATE3 pad_after_unit=(0|4) dword_after=0x[0-9a-f]{8} class=(none|ring pad NOP 0x00000005) -> PASS' "$L" \
     && grep -q 'GATE release-only barrier at +[0-9]* dword0=0x10800a06' "$L" \
     && grep -q 'GATE all invariants PASS -- gate-only, no submit' "$L"; then
    GATE_OK=1
  fi
}

(
  echo "=== H351 ${MODE^^} (form A, corrected gate, two-arm ladder) @ $T0 (epoch $T0E) ==="
  echo "host=$(hostname) kernel=$(uname -r)"
  echo "--- image (h340 anchor $ANCHOR) ---"
  md5sum "$IMG" "$SRC/h340_base.bin" 2>/dev/null
  echo "--- pre: hl-smi (volatile uncorrectable counter is the last column) ---"
  hl-smi
  echo "--- sources ---"
  md5sum h351_replay.c h351_probe.sh 2>/dev/null
  echo "--- BUILD (host gcc; standalone replay, NOT a backend rebuild) ---"
  gcc -O2 -I. -I/usr/include/drm -o h351_replay h351_replay.c \
      -L/usr/lib/habanalabs -lscal -lhl-thunk 2>&1
  BRC=$?
  echo "build_exit=$BRC"

  if [ $BRC -ne 0 ]; then
    echo "STOP: the replay did not build -- no submit made."
    echo "precard_gate_verdict=FAIL"
    exit 0
  fi

  BOTH=1
  for A in $(echo "$ARMS" | fold -w1); do
    echo "--- PRE-CARD GATE arm $A (GAUDI_RPY_GATE_ONLY=1; device opened, ZERO submits) ---"
    GAUDI_RPY_ARM=$A GAUDI_RPY_GATE_ONLY=1 timeout 60 ./h351_replay 0000:01:00.0 "$IMG" \
        > "gate_$A.log" 2>&1
    GRC=$?
    cat "gate_$A.log"
    echo "gate_arm_${A}_exit=$GRC"
    gate_check "$A" "gate_$A.log"
    echo "precard_gate_arm_${A}=$([ $GATE_OK -eq 1 ] && echo PASS || echo FAIL)"
    [ $GATE_OK -eq 1 ] || BOTH=0
  done
  echo "precard_gate_verdict=$([ $BOTH -eq 1 ] && echo PASS || echo FAIL)"

  if [ $BOTH -eq 1 ]; then
    echo "--- gate item summary (all arms green) ---"
    grep -hE 'GATE1 |GATE2 DWORD0|GATE2 rep0|GATE2 reps|GATE3 unit|GATE3 pad|GATE release-only|GATE program_bytes' \
        gate_A.log gate_B.log gate_C.log
    echo "ITEM 0 GREEN: all arms' bytes are proven pre-card."
  else
    echo "--- gate item summary (RED) ---"
    grep -hE 'GATE1 |GATE2 |GATE3 |WARN' gate_A.log gate_B.log gate_C.log
    echo "ITEM 0 RED: do not submit; the emitted bytes above are the record."
    exit 0
  fi

  if [ "$MODE" != "arm" ]; then
    echo "--- post: hl-smi (no submit made; counter must not move) ---"
    hl-smi | grep -E 'HL-225|Uncor|AIP  Name|=====' || true
    echo "--- files ---"
    md5sum h351_replay.c h351_replay gate_A.log gate_B.log gate_C.log 2>/dev/null
    echo "=== H351 GATE END $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
    exit 0
  fi

  # ---- Item 1: arm A (vendor-faithful control) FIRST, then arm B (h349 form A).
  # Each is a fresh process: one submit, one wait for target+16, witnesses.
  for A in $(echo "$ARMS" | fold -w1); do
    echo "--- ITEM 1 ARM $A: ONE submit, ONE wait for target+16 (pre-registered) ---"
    echo "arm_${A}_entry_epoch=$(date +%s)"
    GAUDI_RPY_ARM=$A timeout 180 ./h351_replay 0000:01:00.0 "$IMG" > "arm_$A.log" 2>&1
    ARC=$?
    cat "arm_$A.log"
    echo "arm_${A}_exit=$ARC"
    grep -E '\[rpy\] launch submit|\[rpy\] ARM .*submitted|\[rpy\] MME form A|\[rpy\] C\[|\[rpy\] witness|\[rpy\] moved|\[rpy\] RESULT|WARN' "arm_$A.log" || true
    if grep -q 'RESULT=LAUNCH_RETIRED' "arm_$A.log" \
       && grep -qE '\[rpy\] C\[[0-9]+ f16\] 1536\.0=[0-9]+ sentinel=[0-9]+ other=[0-9]+ .*mismatches=0' "arm_$A.log"; then
      echo "arm_${A}_verdict=RETIRED (classify wall/16 above)"
    elif grep -q 'RESULT=LAUNCH_WAIT_TIMEOUT' "arm_$A.log"; then
      echo "arm_${A}_verdict=WAIT_TIMEOUT (the CG did not reach target+16)"
    else
      echo "arm_${A}_verdict=REJECT (submit failed, or C/MME_CTRL unmoved)"
    fi
    echo "--- post-arm-$A hl-smi ---"
    hl-smi | grep -E 'HL-225|Uncor|AIP  Name|=====' || true
  done

  echo "--- kernel log since @$T0E (filtered) ---"
  journalctl -k --since "@$T0E" 2>/dev/null | grep -Ei 'habanalabs|OPCODE|PMMU|reset|QMAN|MME' || echo "(no matching kernel lines)"
  echo "--- files ---"
  md5sum h351_replay.c h351_replay gate_A.log gate_B.log gate_C.log arm_A.log arm_B.log arm_C.log 2>/dev/null
  echo "=== H351 ARM END $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
) > "$LOG" 2>&1
cat "$LOG"
[ "$(grep -c 'precard_gate_verdict=PASS' "$LOG")" -gt 0 ]
