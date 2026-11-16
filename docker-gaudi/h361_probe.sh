#!/bin/bash
# h361 -- THE DYNAMIC CHUNK'S WORKDIST (mme-code-research.md 11.91). This is
# h358_probe.sh with ONE structural change: the dynamic ECB chunk gains the
# production WorkDist (SCHED_DMA{addr_index=2,size=36} + WD_FENCE_AND_EXEC
# {dma_completion=1}), and append_recipe_nop registers a SECOND recipe base
# (num_recipe_addrs=2, index1=2) -- the addressing prerequisite h327 lacked.
# The submission side is otherwise h358 arm B: (rel 0, alloc 1), b2b unset, the
# same 16 dispatches, the same target+16 wait, the same CG/CQ_PI probes.
#
#   bash h361_probe.sh         # Item 0 gate + the pre-submit read; ZERO submits (DEFAULT)
#   bash h361_probe.sh arm     # the gate, then ONE arm-B submit (DO NOT RUN without a granted slot)
#
# The replay is a standalone host gcc program (NOT a backend rebuild).
#
# Transport (same as h358): the file set lives in /tmp/h361probe on the card
# host and is run over ssh there. The probe seeds the headers and the anchored
# image from /tmp/h340probe, so no backend artifact is needed.
#
#   ssh chraac@192.168.1.115 'bash /tmp/h361probe/h361_probe.sh gate'
#
# PRE-REGISTERED GATE (must be GREEN before any submit):
#   GATE0  the emitted 256-B dynamic chunk == the captured production WorkDist
#          list (h267 g0_0_dynamic.bin, md5 192dea95005be1fe3093bc014fa630a3):
#          words 0x00010020 0x00000101 0x00002453 0x00000000 0x00000032 0x00007401,
#          sched_dma addr_index=2 size=36 gc_ctxt_offset=0 yield=1,
#          wd_fence dma_completion=1 yield=1
#   GATE1  static chunk md5 == 5bcb4b319ec936eed199f37bddffd757 (h336 control)
#   GATE4  UPDATE_RECIPE_BASE_V2 hdr=0x00200149 indices=0x0020 (num_recipe_addrs=2,
#          index0=0, index1=2; the 2-byte indices union packs into the high half
#          of dword0), both bases == region+0x8000
#   GATE2  the decode prints  opcode=6 cg=<idx> target=5 rel=0 alloc=1 b2b=0 ngrp=1
#   GATE3  the unit's 12 bytes == dword0 | 00 00 00 00 | 01 00 00 00; the lead
#          pad is 8 B of 0x25/0x0 (or none) and the next opcode is 7 (dispatch)
#   the release-only barrier is still 0x10800a06
#   the completion-side window reads rc=0 at CFG_BASE + sm_base_addr + 0x1E000
#     + 0x350 (pre-submit, zero submits)
# A mismatch any of these, a b2b=1 decode, or a read fault STOPs pre-card.
#
# PRE-REGISTERED ARM OUTCOMES (written before the run; do not edit after):
#   retired > 2 of 16 (CG counter and CQ_PI both advance further, C beyond three
#       quarters) -> the WorkDist field matters; record the count and C shape
#   retired 2 of 16, everything else identical to h358 -> the field is closed;
#       move to the next ranked candidate in the record, not in this session
#   a fault (PMMU va 0 / MME AXI error) -> the structural change is unsafe;
#       close the lane, do not sweep offsets (this is the h327 signature)
#   the gate goes RED -> the edit did not land where intended; fix the gate,
#       still zero submits
# The comparator is h358 arm B: retired 2 of 16, C 98304/32768, MME_CTRL
# 0xc27ffe00 -> 0x807fe60c, wait -2 (read from run_logs/gaudi/device/h358_arm.log,
# do not quote from memory).
set -u
cd /tmp/h361probe || exit 2
MODE=${1:-gate}
T0E=$(date +%s)
T0=$(date -u +%Y-%m-%dT%H:%M:%SZ)
IMG=/tmp/h361probe/h361_base.bin
SRC=/tmp/h340probe
ANCHOR=9862cc2edcbb812808b0602d0ecc5dd9

case "$MODE" in
  gate) LOG=h361_gate.log ;;
  arm)  LOG=h361_arm.log  ;;
  *) echo "usage: $0 [gate|arm]"; exit 2 ;;
esac

# the preregistered arm-B unit bytes and dword0 (rel0 alloc1, b2b 0)
UB="06 0a 00 11 00 00 00 00 01 00 00 00"
UD=0x11000a06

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
  echo "no_submit_arm_B=CONFIRMED"
  if [ "$GRC" -eq 0 ] \
     && grep -q 'GATE builder dyn md5=192dea95005be1fe3093bc014fa630a3' "$L" \
     && grep -q 'GATE builder sta md5=5bcb4b319ec936eed199f37bddffd757' "$L" \
     && grep -q 'GATE0 dynamic WorkDist words: 0x00010020 0x00000101 0x00002453 0x00000000 0x00000032 0x00007401 (sched_dma addr_index=2 size=36 gc_ctxt_offset=0 yield=1; wd_fence dma_completion=1 yield=1) -> PASS' "$L" \
     && grep -q 'GATE1 builder pair md5==golden: dyn=PASS sta=PASS; bytes==GOLDEN: dyn=PASS sta=PASS -> PASS' "$L" \
     && grep -q 'GATE anchored image: dynamic==h336 shell=PASS static==h336 control=PASS -> PASS' "$L" \
     && grep -qE 'GATE2 DWORD0 arm=B decode: opcode=6 cg=[0-9]+ target=5 rel=0 alloc=1 b2b=0 ngrp=1 \(want opcode=6 cg=[0-9]+ target=5 rel=0 alloc=1 b2b=0 ngrp=1\) -> PASS' "$L" \
     && grep -q "GATE2 rep0 alloc dword0=$UD" "$L" \
     && grep -q 'GATE2 reps1..15 no alloc opcode6=0 no 06 0a 80 11=0' "$L" \
     && grep -qE 'GATE4 update_recipe words: hdr=0x00200149 indices=0x0020 base0=0x[0-9a-f]+ base1=0x[0-9a-f]+ \(num_recipe_addrs=2 index0=0 index1=2, want 2/0/2 and both bases==0x[0-9a-f]+\) -> PASS' "$L" \
     && grep -qE "GATE3 unit @[0-9]+ len=12 bytes: $UB -> PASS" "$L" \
     && grep -qE 'GATE3 lead_pad=(0|8) lead_words=0x[0-9a-f]{8} 0x[0-9a-f]{8} class=(none|ring pad NOP 0x25 \+ 0); next_opcode=7 \(want 7\) -> PASS' "$L" \
     && grep -q 'GATE release-only barrier at +[0-9]* dword0=0x10800a06' "$L" \
     && grep -q '\[cqpi\] pre-submit probe rc=0' "$L" \
     && grep -q 'GATE all invariants PASS -- gate-only, no submit' "$L"; then
    GATE_OK=1
  fi
}

(
  echo "=== H361 ${MODE^^} (arm B = h358 baseline + the dynamic WorkDist; GATE-ONLY default) @ $T0 (epoch $T0E) ==="
  echo "host=$(hostname) kernel=$(uname -r)"
  echo "--- image (h340 anchor $ANCHOR) ---"
  md5sum "$IMG" "$SRC/h340_base.bin" 2>/dev/null
  echo "--- pre: hl-smi (volatile uncorrectable counter is the last column) ---"
  hl-smi
  echo "--- sources ---"
  md5sum h361_replay.c h361_probe.sh 2>/dev/null
  echo "--- BUILD (host gcc; standalone replay, NOT a backend rebuild) ---"
  gcc -O2 -I. -I/usr/include/drm -o h361_replay h361_replay.c \
      -L/usr/lib/habanalabs -lscal -lhl-thunk 2>&1
  BRC=$?
  echo "build_exit=$BRC"

  if [ $BRC -ne 0 ]; then
    echo "STOP: the replay did not build -- no submit made."
    echo "precard_gate_verdict=FAIL"
    exit 0
  fi

  echo "--- PRE-CARD GATE arm B (GAUDI_RPY_ARM=B GAUDI_RPY_GATE_ONLY=1; ZERO submits) ---"
  GAUDI_RPY_ARM=B GAUDI_RPY_GATE_ONLY=1 timeout 60 ./h361_replay 0000:01:00.0 "$IMG" \
      > gate_B.log 2>&1
  GRC=$?
  cat gate_B.log
  echo "gate_arm_B_exit=$GRC"
  gate_check gate_B.log
  echo "precard_gate_arm_B=$([ $GATE_OK -eq 1 ] && echo PASS || echo FAIL)"
  echo "precard_gate_verdict=$([ $GATE_OK -eq 1 ] && echo PASS || echo FAIL)"
  echo "--- the emitted WorkDist bytes and the update_recipe words (the record) ---"
  grep -hE 'GATE0 dynamic WorkDist words|GATE4 update_recipe words|GATE builder dyn md5' gate_B.log
  echo "--- the emitted 256-B dynamic pair (full) ---"
  grep -hE 'builder dynamic|published dynamic' gate_B.log

  if [ $GATE_OK -ne 1 ]; then
    echo "--- gate item summary (RED) ---"
    grep -hE 'GATE0 |GATE1 |GATE2 |GATE3 |GATE4 |anchored image|cqpi|WARN|STOP' gate_B.log
    echo "ITEM 0 RED: do not submit; the emitted bytes above are the record."
    exit 0
  fi
  echo "ITEM 0 GREEN: the WorkDist chunk, the two-base UPDATE and the unit bytes are proven pre-card."

  if [ "$MODE" != "arm" ]; then
    echo "--- post: hl-smi (no submit made; counter must not move) ---"
    hl-smi | grep -E 'HL-225|Uncor|AIP  Name|=====' || true
    echo "--- files ---"
    md5sum h361_replay.c h361_replay gate_B.log 2>/dev/null
    echo "=== H361 GATE END $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
    exit 0
  fi

  # ---- Item 1: arm B -- ONE submit, ONE wait for target+16, the CG-counter
  # probe, the witnesses and C. Pre-registered; do not edit after the run.
  echo "--- ITEM 1 ARM B: ONE submit, ONE wait for target+16 (pre-registered) ---"
  echo "arm_B_entry_epoch=$(date +%s)"
  GAUDI_RPY_ARM=B timeout 180 ./h361_replay 0000:01:00.0 "$IMG" > arm_B.log 2>&1
  ARC=$?
  cat arm_B.log
  echo "arm_B_exit=$ARC"
  grep -E '\[rpy\] ARM .*submitted dword0|\[rpy\] launch submit|\[rpy\] MME form A|\[rpy\] C\[|\[rpy\] witness|\[rpy\] moved MME_CTRL|\[rpy\] CG counter probe|\[rpy\] RESULT|\[cgw\]|\[cqpi\] (before|t=1s|t=5s)|WARN' arm_B.log || true
  if grep -q 'RESULT=LAUNCH_RETIRED' arm_B.log \
     && grep -qE '\[rpy\] C\[[0-9]+ f16\] 1536\.0=[0-9]+ sentinel=[0-9]+ other=[0-9]+ .*mismatches=0' arm_B.log; then
    echo "arm_B_verdict=RETIRED"
  elif grep -q 'RESULT=LAUNCH_WAIT_TIMEOUT' arm_B.log; then
    echo "arm_B_verdict=WAIT_TIMEOUT (see the CG counter probe count)"
  else
    echo "arm_B_verdict=REJECT (submit failed, or C/MME_CTRL unmoved)"
  fi
  echo "--- post-arm hl-smi (the counter is the last column) ---"
  hl-smi | grep -E 'HL-225|Uncor|AIP  Name|=====' || true

  # ---- device liveness after the arm: reopen and scal_init with ZERO submits.
  # hl-smi lists the card before hlthunk accepts opens, so loop on the gate-only
  # reopen (the h351 trap), not on hl-smi. No submit is made here.
  POSTOP=NOT_OPERATIONAL
  for i in $(seq 1 12); do
    GAUDI_RPY_ARM=B GAUDI_RPY_GATE_ONLY=1 timeout 60 ./h361_replay 0000:01:00.0 "$IMG" \
        > post_gate.log 2>&1
    if [ $? -eq 0 ] && grep -q 'GATE all invariants PASS' post_gate.log; then
      POSTOP=OPERATIONAL; break
    fi
    sleep 5
  done
  echo "post_arm_device_reopen=$POSTOP (attempts=$i)"
  grep -E '\[rpy\] fd=|\[rpy\] scal_init|\[cqpi\] pre-submit probe' post_gate.log || true

  echo "--- kernel log since @$T0E (filtered) ---"
  journalctl -k --since "@$T0E" 2>/dev/null | grep -Ei 'habanalabs|OPCODE|PMMU|reset|QMAN|MME' || echo "(no matching kernel lines)"
  echo "--- files ---"
  md5sum h361_replay.c h361_replay gate_B.log arm_B.log post_gate.log 2>/dev/null
  echo "=== H361 ARM END $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
) > "$LOG" 2>&1
cat "$LOG"

# mirror the logs where the harness fetches them, if such a path is writable
for d in /mnt/run_logs/gaudi "$HOME/gaudi-device/run_logs/gaudi"; do
    if [ -d "$d" ] && [ -w "$d" ]; then
        cp -f "$LOG" gate_B.log arm_B.log "$d"/ 2>/dev/null
        echo "mirrored logs to $d"
    fi
done
[ "$(grep -c 'precard_gate_verdict=PASS' "$LOG")" -gt 0 ]
