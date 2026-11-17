#!/bin/bash
# h380 -- CAMPAIGN A GATE: THE VENDOR PACKET ORDER (no card submit).
#
#   bash h380_probe.sh gate    # host build + pre-card gate; ZERO submits
#
# This session has ONE arm. It builds the standalone host-gcc replay, runs it
# with GAUDI_RPY_GATE_ONLY=1, and asserts the pre-registered gate:
#
#   unit dword      rep 0's 12-B alloc unit == 0x11000a06 (arm B: rel 0 alloc 1)
#   WorkDist md5    the 256-B dynamic chunk == the captured h267 WorkDist list
#                   (md5 192dea95005be1fe3093bc014fa630a3); static chunk == the
#                   h336 control (5bcb4b319ec936eed199f37bddffd757)
#   recipe addrs    UPDATE_RECIPE_BASE_V2 num_recipe_addrs=2, index0=0, index1=2
#   packet order    UpdateRecipeBase -> DispatchComputeEcbList(7) -> NopCmd(0)
#                   -> AllocBarrier(6) -> DispatchBarrier(3) -> FenceInc(4)
#   C checker       the C-readback block is byte-identical to h361_replay.c
#
# It prints PROCEED or CLOSE. h381 may not submit unless this prints PROCEED.
#
# Transport (same as h361): the file set lives in /tmp/h380probe on the card
# host and is run over ssh there. It seeds the headers and the anchored image
# from /tmp/h340probe, so no backend artifact is needed.
#
#   ssh chraac@192.168.1.115 'bash /tmp/h380probe/h380_probe.sh gate'
#
# PRE-REGISTERED LADDER (item 1; defined here, RUN IN h381 -- each arm is a
# separate submit, one variable at a time; do not edit after the run):
#   A1  the vendor packet order                       -> retired > 2
#   A2  A1 + the alloc unit after the dispatch list   -> retired > 2 if A1 not enough
#   A3  A2 + the dispatch barrier placed last         -> retired > 2
#   A4  A3 with a 4-entry list instead of 16          -> retired > 2
#   stop rules: any fault ends the ladder (recorded); two consecutive arms with
#   identical rows (retired 2, CG 3/5/5, CQ_PI 3/5/5, C 98304/32768) exhaust the
#   order family. Comparator (do not re-measure): retired 2 of 16 (h361 11.89).
set -u
cd /tmp/h380probe || exit 2
MODE=${1:-gate}
case "$MODE" in
  gate) LOG=h380_gate.log ;;
  *) echo "usage: $0 [gate]  (h380 has no submit arm)"; exit 2 ;;
esac

IMG=/tmp/h380probe/h380_base.bin
SRC=/tmp/h340probe
ANCHOR=9862cc2edcbb812808b0602d0ecc5dd9
UD=0x11000a06
UB="06 0a 00 11 00 00 00 00 01 00 00 00"

# seed the headers + the anchored image from the h340 probe dir (byte-identical)
for f in gaudi2_arc_sched_packets.h gaudi2_arc_eng_packets.h \
         gaudi2_arc_common_packets.h gaudi-arc-cmds.h gaudi-ecb-list.h \
         gaudi-qids.h h289_desc.h scal.h; do
    [ -f "$f" ] || cp "$SRC/$f" . 2>/dev/null
done
[ -f "$IMG" ] || cp "$SRC/h340_base.bin" "$IMG" 2>/dev/null

# the C-checker block (from the readback comment to free(c);): h380 must carry
# it byte-identical to h361.
c_checker_block() {
    awk '/---- read C back and compare against the CPU product/{f=1}
         f{print}
         f&&/free\(c\);/{exit}' "$1" | tr -d '\r'
}

# item 1: the ladder must have a prediction per arm (pre-registered above and
# mirrored here so the gate can count them).
LADDER=(
  "A1|the vendor packet order|retired > 2"
  "A2|A1 + the alloc unit after the dispatch list|retired > 2 if A1 not enough"
  "A3|A2 + the dispatch barrier placed last|retired > 2"
  "A4|A3 with a 4-entry list instead of 16|retired > 2"
)

gate_check() {   # $1 = the gate log to judge; sets GATE_OK
  local L=$1
  GATE_OK=0
  if grep -qE '\[rpy\] (img-chunk|operands) +#[0-9]|\[rpy\] launch submit' "$L"; then
    echo "STOP: gate-only made a submit -- contract violated."
    return
  fi
  echo "no_submit=CONFIRMED"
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
     && grep -qE "GATE5 unit bytes: $UB \(want dword0=0x11000a06\) -> PASS" "$L" \
     && grep -q 'GATE5 order: UpdateRecipeBase -> Dispatch(7) -> Nop(0) -> AllocBarrier(6) -> DispatchBarrier(3) -> FenceInc(4): offsets=PASS kinds=PASS -> PASS' "$L" \
     && grep -q 'GATE release-only barrier at +[0-9]* dword0=0x10800a06' "$L" \
     && grep -q '\[cqpi\] pre-submit probe rc=0' "$L" \
     && grep -q 'GATE all invariants PASS -- gate-only, no submit' "$L"; then
    GATE_OK=1
  fi
}

(
  echo "=== H380 GATE (campaign A: the vendor packet order; GATE-ONLY) @ $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  echo "host=$(hostname) kernel=$(uname -r)"
  echo "--- image (h340 anchor $ANCHOR) ---"
  md5sum "$IMG" "$SRC/h340_base.bin" 2>/dev/null
  echo "--- pre: hl-smi (volatile uncorrectable counter is the last column) ---"
  hl-smi
  echo "--- sources ---"
  md5sum h380_replay.c h380_probe.sh 2>/dev/null
  echo "--- BUILD (host gcc; standalone replay, NOT a backend rebuild) ---"
  gcc -O2 -I. -I/usr/include/drm -o h380_replay h380_replay.c \
      -L/usr/lib/habanalabs -lscal -lhl-thunk 2>&1
  BRC=$?
  echo "build_exit=$BRC"

  if [ $BRC -ne 0 ]; then
    echo "STOP: the replay did not build -- no submit made."
    echo "precard_gate_verdict=FAIL"
    echo "GATE_VERDICT=CLOSE"
    exit 0
  fi

  echo "--- PRE-CARD GATE arm B (GAUDI_RPY_ARM=B GAUDI_RPY_GATE_ONLY=1; ZERO submits) ---"
  GAUDI_RPY_ARM=B GAUDI_RPY_GATE_ONLY=1 timeout 60 ./h380_replay 0000:01:00.0 "$IMG" \
      > gate_B.log 2>&1
  GRC=$?
  cat gate_B.log
  echo "gate_arm_B_exit=$GRC"
  gate_check gate_B.log
  echo "precard_gate_arm_B=$([ $GATE_OK -eq 1 ] && echo PASS || echo FAIL)"

  echo "--- the emitted WorkDist bytes, the recipe-addrs and the vendor order (the record) ---"
  grep -hE 'GATE0 dynamic WorkDist words|GATE4 update_recipe words|GATE5 vendor order|GATE5 unit bytes|GATE5 order|GATE builder dyn md5' gate_B.log || true

  echo "--- C checker: h380 must carry h361's readback block byte-identical ---"
  if [ -f h361_replay.c ]; then
    c_checker_block h380_replay.c > c_h380.txt
    c_checker_block h361_replay.c > c_h361.txt
    if [ -s c_h380.txt ] && cmp -s c_h380.txt c_h361.txt; then
      CCHK=MATCH
    else
      CCHK=MISMATCH
    fi
    echo "c_checker_bytes=$(wc -c < c_h380.txt) c_checker=$CCHK"
    md5sum c_h380.txt c_h361.txt 2>/dev/null
  else
    CCHK=NO_REFERENCE
    echo "c_checker=$CCHK (h361_replay.c not staged in /tmp/h380probe)"
  fi

  echo "--- item 1: the ladder has a prediction per arm ---"
  NLAD=${#LADDER[@]}
  LADOK=0
  for e in "${LADDER[@]}"; do
    case "$e" in *"|retired"*) LADOK=$((LADOK + 1)) ;; esac
    echo "  ${e}"
  done
  echo "ladder_arms=$NLAD predictions_registered=$LADOK/$NLAD"

  if [ $GATE_OK -eq 1 ] && [ "$CCHK" = "MATCH" ] && [ $LADOK -eq $NLAD ] && [ $NLAD -eq 4 ]; then
    echo "--- post: hl-smi (no submit made; counter must not move) ---"
    hl-smi | grep -E 'HL-225|Uncor|AIP  Name|=====' || true
    echo "--- files ---"
    md5sum h380_replay.c h380_replay gate_B.log 2>/dev/null
    echo "=== H380 GATE END $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
    echo "GATE_VERDICT=PROCEED"
    exit 0
  fi

  echo "--- gate item summary (RED) ---"
  grep -hE 'GATE0 |GATE1 |GATE2 |GATE4 |GATE5 |anchored image|cqpi|WARN|STOP' gate_B.log || true
  echo "ITEM 0 RED: do not submit; the emitted bytes above are the record."
  echo "GATE_VERDICT=CLOSE"
  exit 0
) > "$LOG" 2>&1
cat "$LOG"

# mirror the log where the harness fetches it, if such a path is writable
for d in /mnt/run_logs/gaudi "$HOME/gaudi-device/run_logs/gaudi"; do
    if [ -d "$d" ] && [ -w "$d" ]; then
        cp -f "$LOG" gate_B.log "$d"/ 2>/dev/null
        echo "mirrored logs to $d"
    fi
done
grep -q 'GATE_VERDICT=PROCEED' "$LOG"
