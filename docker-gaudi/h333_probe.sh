#!/bin/bash
# h333 -- Arm 1: h289's working replay with ONLY its two captured ECB lists
# replaced by the backend's built 128-B pair.
#
# Runs on the card host from /tmp/h333probe. No model load, no ggml build.
# Budget: at most TWO launch submits -- (1) vendor control, (2) ours. Stop at
# the first fault; no retry, no third submit.
set -u
cd /tmp/h333probe || exit 2
T0E=$(date +%s)
T0=$(date -u +%Y-%m-%dT%H:%M:%SZ)
LOG=h333_run.log

{
  echo "=== H333 ARM1 @ $T0 (epoch $T0E) ==="
  echo "host=$(hostname) kernel=$(uname -r)"
  echo "--- images ---"
  md5sum /tmp/h333probe/h333_base.bin /tmp/h289probe/h289_base.bin 2>/dev/null
  echo "--- pre: hl-smi (volatile uncorrectable counter is the last column) ---"
  hl-smi
  echo "--- pre: compute processes (expect none) ---"
  hl-smi | sed -n '/Compute Processes/,$p'

  echo "--- ARM vendor (control) : GAUDI_RPY_LISTS=vendor ---"
  VSTART=$(date +%s)
  GAUDI_RPY_LISTS=vendor timeout 150 ./h333_replay 0000:01:00.0 /tmp/h333probe/h333_base.bin > arm_vendor.log 2>&1
  VRC=$?
  cat arm_vendor.log
  echo "vendor_exit=$VRC"
  echo "--- post-vendor: hl-smi (AIP row carries the uncorrectable counter) ---"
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
    echo "STOP: the CONTROL did not reproduce h289 -- the rebuilt binary or the"
    echo "      host image is the variable, not the lists. No ours submit made."
  else
    echo "--- ARM ours          : GAUDI_RPY_LISTS=ours ---"
    OSTART=$(date +%s)
    GAUDI_RPY_LISTS=ours timeout 150 ./h333_replay 0000:01:00.0 /tmp/h333probe/h333_base.bin > arm_ours.log 2>&1
    ORC=$?
    cat arm_ours.log
    echo "ours_exit=$ORC"
    echo "--- post-ours: hl-smi (AIP row carries the uncorrectable counter) ---"
    hl-smi | grep -E 'HL-225|Uncor'
  fi

  echo "--- kernel log since @$T0E (filtered) ---"
  journalctl -k --since "@$T0E" | grep -Ei 'habanalabs|OPCODE|PMMU|reset|QMAN|MME' || echo "(no matching kernel lines)"
  echo "--- kernel log since @$T0E (all lines count) ---"
  journalctl -k --since "@$T0E" | wc -l
  echo "=== H333 END $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
} > "$LOG" 2>&1
cat "$LOG"
