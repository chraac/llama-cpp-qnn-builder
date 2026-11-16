#!/bin/bash
# h355 -- ARM D: h351 arm B (rel 0, alloc 1) + dword0 bit 25
# (b2b_exec_with_no_fence). ONE variable vs the h351 arm-B comparator.
#
#   bash h355_probe.sh         # Item 0 only: gate, ZERO submits
#   bash h355_probe.sh arm     # Item 0 gate, then ONE arm-B+b2b=1 submit
#
# The replay is a standalone host gcc program (NOT a backend rebuild). It is
# byte-identical to h351_replay.c except: GAUDI_RPY_B2B=1 sets dword0 bit 25 on
# the rep-0 alloc barrier and in the decode's expected row. rel/alloc stay
# (0,1); the release-only barrier keeps bit 25 = 0 (still 0x10800a06).
#
# Transport (same as h351): the file set lives in /tmp/h355probe on the card
# host and is run over ssh there. The probe seeds the headers and the anchored
# image from /tmp/h340probe, so no backend artifact is needed.
#
#   ssh chraac@192.168.1.115 'bash /tmp/h355probe/h355_probe.sh arm'
#
# PRE-REGISTERED GATE (must be GREEN before any submit):
#   the decode prints  opcode=6 cg=<idx> target=5 rel=0 alloc=1 b2b=1 ngrp=1
#   the unit's 12 bytes at the live ring offset == dword0 | 00 00 00 00 | 01 00 00 00
#     (arm B + bit 25 => dword0 0x13000a06 => 06 0a 00 13 00 00 00 00 01 00 00 00)
#   reps 1..15 carry no opcode-6 and no 06 0a 80 11
#   the release-only barrier is still 0x10800a06
# A b2b=0 decode or a byte mismatch STOPs pre-card: no submit, emit the bytes.
#
# PRE-REGISTERED ARM OUTCOMES (written before the run; do not edit after):
#   retired > 2 and C fully 1536.0        -> the SM fence was the blocker
#   retired == 2 and C three-quarters     -> the fence is not the blocker
#   fault                                 -> b2b=1 is unavailable in this replay;
#                                            record what was NOT isolated; close
#                                            the bit, do not sweep
#   submit rc != 0 or MME_CTRL unmoved    -> the arm did not run; reject, no count
# The comparator is h351 arm B: retired 2 of 16, C 98304/32768 (three quarters),
# MME_CTRL 0xc27ffe00 -> 0x807fe60c, wait -2 (read from the log, do not quote).
set -u
cd /tmp/h355probe || exit 2
MODE=${1:-gate}
T0E=$(date +%s)
T0=$(date -u +%Y-%m-%dT%H:%M:%SZ)
IMG=/tmp/h355probe/h355_base.bin
SRC=/tmp/h340probe
ANCHOR=9862cc2edcbb812808b0602d0ecc5dd9

case "$MODE" in
  gate) LOG=h355_gate.log ;;
  arm)  LOG=h355_arm.log  ;;
  *) echo "usage: $0 [gate|arm]"; exit 2 ;;
esac

# the preregistered arm-D unit bytes and dword0 (arm B (rel0 alloc1) + bit 25)
UB="06 0a 00 13 00 00 00 00 01 00 00 00"
UD=0x13000a06

# seed the headers + the anchored image from the h340 probe dir (byte-identical)
for f in gaudi2_arc_sched_packets.h gaudi2_arc_eng_packets.h \
         gaudi2_arc_common_packets.h gaudi-arc-cmds.h gaudi-ecb-list.h \
         gaudi-qids.h h289_desc.h scal.h; do
    [ -f "$f" ] || cp "$SRC/$f" . 2>/dev/null
done
[ -f "$IMG" ] || cp "$SRC/h340_base.bin" "$IMG" 2>/dev/null

gate_check() {   # $1 = the gate log to judge; sets GATE_OK
  local L=$1
  GATE_OK=0
  if grep -qE '\[rpy\] (img-chunk|operands) +#[0-9]|\[rpy\] launch submit' "$L"; then
    echo "STOP: gate-only made a submit -- contract violated."
    return
  fi
  echo "no_submit_arm_D=CONFIRMED"
  if [ "$GRC" -eq 0 ] \
     && grep -q 'GATE builder dyn md5=6bc6ce121be9f26a82aad20f1ca1279f' "$L" \
     && grep -q 'GATE builder sta md5=5bcb4b319ec936eed199f37bddffd757' "$L" \
     && grep -q 'GATE1 builder pair md5==control: dyn=PASS sta=PASS; bytes==GOLDEN: dyn=PASS sta=PASS -> PASS' "$L" \
     && grep -qE 'GATE2 DWORD0 arm=B decode: opcode=6 cg=[0-9]+ target=5 rel=0 alloc=1 b2b=1 ngrp=1 \(want opcode=6 cg=[0-9]+ target=5 rel=0 alloc=1 b2b=1 ngrp=1\) -> PASS' "$L" \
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
  echo "=== H355 ${MODE^^} (arm D = arm B + dword0 bit 25) @ $T0 (epoch $T0E) ==="
  echo "host=$(hostname) kernel=$(uname -r)"
  echo "--- image (h340 anchor $ANCHOR) ---"
  md5sum "$IMG" "$SRC/h340_base.bin" 2>/dev/null
  echo "--- pre: hl-smi (volatile uncorrectable counter is the last column) ---"
  hl-smi
  echo "--- sources ---"
  md5sum h355_replay.c h355_probe.sh 2>/dev/null
  echo "--- BUILD (host gcc; standalone replay, NOT a backend rebuild) ---"
  gcc -O2 -I. -I/usr/include/drm -o h355_replay h355_replay.c \
      -L/usr/lib/habanalabs -lscal -lhl-thunk 2>&1
  BRC=$?
  echo "build_exit=$BRC"

  if [ $BRC -ne 0 ]; then
    echo "STOP: the replay did not build -- no submit made."
    echo "precard_gate_verdict=FAIL"
    exit 0
  fi

  echo "--- PRE-CARD GATE arm D (GAUDI_RPY_ARM=B GAUDI_RPY_B2B=1 GAUDI_RPY_GATE_ONLY=1; ZERO submits) ---"
  GAUDI_RPY_ARM=B GAUDI_RPY_B2B=1 GAUDI_RPY_GATE_ONLY=1 timeout 60 ./h355_replay 0000:01:00.0 "$IMG" \
      > gate_D.log 2>&1
  GRC=$?
  cat gate_D.log
  echo "gate_arm_D_exit=$GRC"
  gate_check gate_D.log
  echo "precard_gate_arm_D=$([ $GATE_OK -eq 1 ] && echo PASS || echo FAIL)"
  echo "precard_gate_verdict=$([ $GATE_OK -eq 1 ] && echo PASS || echo FAIL)"

  if [ $GATE_OK -ne 1 ]; then
    echo "--- gate item summary (RED) ---"
    grep -hE 'GATE1 |GATE2 |GATE3 |WARN|STOP' gate_D.log
    echo "ITEM 0 RED: do not submit; the emitted bytes above are the record."
    exit 0
  fi
  echo "ITEM 0 GREEN: arm D's bytes are proven pre-card (b2b=1, 0x13000a06)."

  if [ "$MODE" != "arm" ]; then
    echo "--- post: hl-smi (no submit made; counter must not move) ---"
    hl-smi | grep -E 'HL-225|Uncor|AIP  Name|=====' || true
    echo "--- files ---"
    md5sum h355_replay.c h355_replay gate_D.log 2>/dev/null
    echo "=== H355 GATE END $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
    exit 0
  fi

  # ---- Item 1: arm D -- ONE submit, ONE wait for target+16, the CG-counter
  # probe, then the witnesses and C. Pre-registered; do not edit after the run.
  echo "--- ITEM 1 ARM D: ONE submit, ONE wait for target+16 (pre-registered) ---"
  echo "arm_D_entry_epoch=$(date +%s)"
  GAUDI_RPY_ARM=B GAUDI_RPY_B2B=1 timeout 180 ./h355_replay 0000:01:00.0 "$IMG" > arm_D.log 2>&1
  ARC=$?
  cat arm_D.log
  echo "arm_D_exit=$ARC"
  grep -E '\[rpy\] ARM .*submitted dword0|\[rpy\] launch submit|\[rpy\] MME form A|\[rpy\] C\[|\[rpy\] witness|\[rpy\] moved MME_CTRL|\[rpy\] CG counter probe|\[rpy\] RESULT|WARN' arm_D.log || true
  if grep -q 'RESULT=LAUNCH_RETIRED' arm_D.log \
     && grep -qE '\[rpy\] C\[[0-9]+ f16\] 1536\.0=[0-9]+ sentinel=[0-9]+ other=[0-9]+ .*mismatches=0' arm_D.log; then
    echo "arm_D_verdict=RETIRED"
  elif grep -q 'RESULT=LAUNCH_WAIT_TIMEOUT' arm_D.log; then
    echo "arm_D_verdict=WAIT_TIMEOUT (see the CG counter probe count)"
  else
    echo "arm_D_verdict=REJECT (submit failed, or C/MME_CTRL unmoved)"
  fi
  echo "--- post-arm hl-smi (the counter is the last column) ---"
  hl-smi | grep -E 'HL-225|Uncor|AIP  Name|=====' || true

  # ---- device liveness after the arm: reopen and scal_init with ZERO submits.
  # hl-smi lists the card before hlthunk accepts opens, so loop on the gate-only
  # reopen (the h351 trap), not on hl-smi. No submit is made here.
  POSTOP=NOT_OPERATIONAL
  for i in $(seq 1 12); do
    GAUDI_RPY_ARM=B GAUDI_RPY_B2B=1 GAUDI_RPY_GATE_ONLY=1 timeout 60 ./h355_replay 0000:01:00.0 "$IMG" \
        > post_gate.log 2>&1
    if [ $? -eq 0 ] && grep -q 'GATE all invariants PASS' post_gate.log; then
      POSTOP=OPERATIONAL; break
    fi
    sleep 5
  done
  echo "post_arm_device_reopen=$POSTOP (attempts=$i)"
  grep -E '\[rpy\] fd=|\[rpy\] scal_init' post_gate.log || true

  echo "--- kernel log since @$T0E (filtered) ---"
  journalctl -k --since "@$T0E" 2>/dev/null | grep -Ei 'habanalabs|OPCODE|PMMU|reset|QMAN|MME' || echo "(no matching kernel lines)"
  echo "--- files ---"
  md5sum h355_replay.c h355_replay gate_D.log arm_D.log post_gate.log 2>/dev/null
  echo "=== H355 ARM END $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
) > "$LOG" 2>&1
cat "$LOG"

# mirror the logs where the harness fetches them, if such a path is writable
for d in /mnt/run_logs/gaudi "$HOME/gaudi-device/run_logs/gaudi"; do
    if [ -d "$d" ] && [ -w "$d" ]; then
        cp -f "$LOG" gate_D.log arm_D.log "$d"/ 2>/dev/null
        echo "mirrored logs to $d"
    fi
done
[ "$(grep -c 'precard_gate_verdict=PASS' "$LOG")" -gt 0 ]
