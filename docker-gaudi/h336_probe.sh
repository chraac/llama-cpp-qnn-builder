#!/bin/bash
# h336 -- the ECB list shell, one variable per submit.
#
# Runs on the card host from /tmp/h336probe. Host gcc; 0 model loads.
# Budget: ONE session, at most THREE launch submits:
#   (1) vendor control (rebuilt binary) -- must reproduce h333; else STOP
#   (2) yield0 -- the `ours` pair with only the two LIST_SIZE yield bits cleared
#   (3) scq0   -- ONLY if yield0 is consumed without executing: the vendor
#                published pair with only the two trailing-NOP switch_cq bits
#                cleared (h330: switch_cq rides the trailing chunk of a 256-B
#                list, so a 128-B list has nowhere to carry it)
# Stop at the first fault; no retry, no variant sweep.
# geom256 is NOT run: h333's control already publishes the vendor shell with our
# descriptor, so it is byte-identical to the control (proved in the gate).
set -u
cd /tmp/h336probe || exit 2
T0E=$(date +%s)
T0=$(date -u +%Y-%m-%dT%H:%M:%SZ)
LOG=h336_run.log
IMG=/tmp/h336probe/h336_base.bin
ANCHOR=9862cc2edcbb812808b0602d0ecc5dd9

{
  echo "=== H336 @ $T0 (epoch $T0E) ==="
  echo "host=$(hostname) kernel=$(uname -r)"
  echo "--- images (anchor h333_base.bin = h289_base.bin = $ANCHOR) ---"
  md5sum "$IMG" /tmp/h333probe/h333_base.bin 2>/dev/null
  echo "--- pre: hl-smi (volatile uncorrectable counter is the last column) ---"
  hl-smi
  echo "--- pre: compute processes (expect none) ---"
  hl-smi | sed -n '/Compute Processes/,$p'

  echo "--- BUILD (host gcc; the replay is a host program) ---"
  md5sum h336_replay.c
  gcc -O2 -I. -I/usr/include/drm -o h336_replay h336_replay.c \
      -L/usr/lib/habanalabs -lscal -lhl-thunk 2>&1
  BRC=$?
  echo "build_exit=$BRC"

  if [ $BRC -ne 0 ]; then
    echo "STOP: the replay did not build -- no submit made."
  else
    echo "--- PRE-CARD GATE (GAUDI_RPY_GATE_ONLY=1; device opened, ZERO submits) ---"
    GAUDI_RPY_GATE_ONLY=1 timeout 60 ./h336_replay 0000:01:00.0 "$IMG" > gate.log 2>&1
    GRC=$?
    cat gate.log
    echo "gate_exit=$GRC"

    GATE_OK=0
    if [ "$GRC" -eq 0 ] \
       && grep -q 'C transcription == gaudi-ecb-list.cpp golden bytes: MATCH' gate.log \
       && grep -q 'GATE src vendor shell == h333 log dwords: PASS' gate.log \
       && grep -q 'GATE src vendor dyn md5=6bc6ce121be9f26a82aad20f1ca1279f' gate.log \
       && grep -q 'GATE src vendor sta md5=f9dbfb0512958ab01aa53fd8dd5684a3' gate.log \
       && grep -q 'GATE vendor.*sta md5=5bcb4b319ec936eed199f37bddffd757' gate.log \
       && grep -q 'GATE ours.*dyn md5=ffe7ddfa1b928a70f6d581dcfdb13b85' gate.log \
       && grep -q 'GATE ours.*sta md5=3c18fb61c4dc08a386c1982ce9c0f90c' gate.log \
       && grep -q 'GATE yield0.*dyn md5=4facf4a298b55c62498f69eac670b57e' gate.log \
       && grep -q 'GATE yield0.*sta md5=ccf598ff5f7ae351712790bd4ed53108' gate.log \
       && grep -q 'GATE yield0 vs ours: diff=2 bit4-only=YES PASS' gate.log \
       && grep -q 'GATE scq0.*dyn md5=fb963e97a8fdcd9197db0ba30f03b161' gate.log \
       && grep -q 'GATE scq0.*sta md5=62cf64267a61ffc4886196d8d0d42676' gate.log \
       && grep -q 'GATE scq0 vs vendor-published dynamic: diff=1 .*PASS' gate.log \
       && grep -q 'GATE scq0 vs vendor-published static: diff=1 .*PASS' gate.log \
       && grep -q 'GATE geom256 vs control published: dyn diff=0 sta diff=0 PASS' gate.log \
       && grep -q 'GATE all invariants PASS' gate.log; then
      GATE_OK=1
    fi
    echo "precard_gate_verdict=$([ $GATE_OK -eq 1 ] && echo PASS || echo FAIL)"

    if [ $GATE_OK -ne 1 ]; then
      echo "STOP: the pre-card gate failed -- no submit made."
    else
      echo "--- ARM 1/3 vendor (control) : GAUDI_RPY_LISTS=vendor ---"
      GAUDI_RPY_LISTS=vendor timeout 150 ./h336_replay 0000:01:00.0 "$IMG" > arm_vendor.log 2>&1
      VRC=$?
      cat arm_vendor.log
      echo "vendor_exit=$VRC"
      echo "--- post-vendor: hl-smi ---"
      hl-smi | grep -E 'HL-225|Uncor'

      VOK=0
      if [ "$VRC" -eq 0 ] \
         && grep -q 'RESULT=LAUNCH_RETIRED' arm_vendor.log \
         && grep -q 'launch wait rc=0' arm_vendor.log \
         && grep -q '1536.0=131072 sentinel=131072 other=0 max_abs_diff=0 mismatches=0' arm_vendor.log; then
        VOK=1
      fi
      echo "vendor_control_verdict=$([ $VOK -eq 1 ] && echo PASS || echo FAIL)"

      if [ $VOK -ne 1 ]; then
        echo "STOP: the CONTROL did not reproduce h333 -- the rebuilt binary or the"
        echo "      host image is the variable. No yield0/scq0 submit made."
      else
        echo "--- ARM 2/3 yield0        : GAUDI_RPY_LISTS=yield0 ---"
        GAUDI_RPY_LISTS=yield0 timeout 150 ./h336_replay 0000:01:00.0 "$IMG" > arm_yield0.log 2>&1
        YRC=$?
        cat arm_yield0.log
        echo "yield0_exit=$YRC"
        echo "--- post-yield0: hl-smi ---"
        hl-smi | grep -E 'HL-225|Uncor'

        YOK=0; YCONSUMED=0
        if [ "$YRC" -eq 0 ] \
           && grep -q 'RESULT=LAUNCH_RETIRED' arm_yield0.log \
           && grep -q 'launch wait rc=0' arm_yield0.log \
           && grep -q '1536.0=131072 sentinel=131072 other=0 max_abs_diff=0 mismatches=0' arm_yield0.log; then
          YOK=1
        elif [ "$YRC" -eq 0 ] \
           && grep -q 'RESULT=LAUNCH_WAIT_TIMEOUT' arm_yield0.log \
           && grep -q 'launch wait rc=-2' arm_yield0.log \
           && grep -q '1536.0=0 sentinel=262144 other=0' arm_yield0.log \
           && ! grep -q 'moved CQ_TSZ' arm_yield0.log; then
          YCONSUMED=1
        fi
        if [ $YOK -eq 1 ]; then
          echo "yield0_verdict=EXECUTED"
          echo "RESULT: yield0 executes (C bit-exact, wait rc=0) -- the builder's"
          echo "        yield bit is the blocker. Arm 3 (scq0) NOT run."
        elif [ $YCONSUMED -eq 1 ]; then
          echo "yield0_verdict=CONSUMED_NOT_EXECUTED"
          echo "--- ARM 3/3 scq0          : GAUDI_RPY_LISTS=scq0 ---"
          GAUDI_RPY_LISTS=scq0 timeout 150 ./h336_replay 0000:01:00.0 "$IMG" > arm_scq0.log 2>&1
          SRC=$?
          cat arm_scq0.log
          echo "scq0_exit=$SRC"
          echo "--- post-scq0: hl-smi ---"
          hl-smi | grep -E 'HL-225|Uncor'
          SOK=0
          if [ "$SRC" -eq 0 ] \
             && grep -q 'RESULT=LAUNCH_RETIRED' arm_scq0.log \
             && grep -q 'launch wait rc=0' arm_scq0.log \
             && grep -q '1536.0=131072 sentinel=131072 other=0 max_abs_diff=0 mismatches=0' arm_scq0.log; then
            SOK=1
          fi
          echo "scq0_verdict=$([ $SOK -eq 1 ] && echo EXECUTED || echo NOT_EXECUTED_OR_FAULT)"
        else
          echo "yield0_verdict=STOP_FAULT_OR_OTHER"
          echo "STOP: yield0 did not run cleanly (fault/other) -- no scq0 submit."
        fi
      fi
    fi
  fi

  echo "--- kernel log since @$T0E (filtered) ---"
  journalctl -k --since "@$T0E" | grep -Ei 'habanalabs|OPCODE|PMMU|reset|QMAN|MME' || echo "(no matching kernel lines)"
  echo "--- kernel log since @$T0E (all lines count) ---"
  journalctl -k --since "@$T0E" | wc -l
  echo "--- files ---"
  md5sum h336_replay.c h336_replay gate.log arm_*.log 2>/dev/null
  echo "=== H336 END $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
} > "$LOG" 2>&1
cat "$LOG"
