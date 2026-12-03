#!/bin/bash
# h1222 -- the first TPC dispatch through scal that the firmware can decode
# (mme-code-research.md §11.179 A; plans/h1222).
#
# h696's TPC control sent a static list whose command nibble was 4 (the card's
# firmware reads that as SCHED_DMA_V2; a static descriptor is 5) and ONE engine
# descriptor against a dispatch barrier that needs 24 TPC completions. The nibble
# and the engine count are two knobs of rung_h696_mixed; each arm changes one:
#
#   a0      control -- h696's TPC cell exactly as recorded: opcode 4, one engine
#   t1      T1 -- opcode 5, one engine, h696's register program. THE WITNESS IS
#           THE DESTINATION: one TPC runs the whole grid (to = 3.75 on every
#           element) while the barrier keeps waiting for 24.
#   t2      T2 -- opcode 5, one descriptor per engine (24), h696's register program
#   t3      T3 -- T2 with the switch-terminated register program (FORM=1)
#   ladder  a0, t1, t2; then t3 only if t2 filled the destination without a credit
#
# Every arm is its own process. A device FAULT ends the ladder: no retry.
# Usage: ./h1222_probe.sh <a0|t1|t2|t3|ladder>
#   H1222_IMAGE   carrier image (default h383_base.bin); the TPC cell rides its
#                 recipe context exactly as h696's did
#   H1222_TARGET  alloc-barrier target override (default 25 = 24 engines + order)
set -u

LADDER="${1:-}"

[ -d /mnt/build_gaudi ] || { echo "h1222: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
echo "h1222 rev=$REV out=$OUT arm=$LADDER"

FAULT_RE='tpc_hbw_rresp_err|not completed|Going to reset|reset device|AXI|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err|sei_intr'

run_arm() { # $1 = arm ; returns the bringup rc
    local arm="$1" opcode=4 cpus=1 form=0
    case "$arm" in
        a0) ;;
        t1) opcode=5 ;;
        t2) opcode=5; cpus=24 ;;
        t3) opcode=5; cpus=24; form=1 ;;
        *) echo "usage: h1222_probe.sh <a0|t1|t2|t3|ladder>" >&2; return 2 ;;
    esac
    local LOG="$OUT/h1222_${arm}.${REV}.log"
    echo "--- gaudi-bringup h696_mixed cell=tpc opcode=$opcode cpus=$cpus form=$form ---"
    env GAUDI_H696_CELL=tpc \
        GAUDI_MCARR_IMAGE="${H1222_IMAGE:-h383_base.bin}" \
        GAUDI_MCARR_SETTLE_MS="${GAUDI_MCARR_SETTLE_MS:-1000}" \
        GAUDI_H696_ABN=1 \
        GAUDI_H696_TARGET="${H1222_TARGET:-25}" \
        GAUDI_H696_TPC_OPCODE="$opcode" \
        GAUDI_H696_TPC_CPUS="$cpus" \
        GAUDI_H696_TPC_FORM="$form" \
        ./gaudi-bringup h696_mixed >"$LOG" 2>&1
    local rc=$?
    echo "  rc=$rc log=$LOG"
    grep -E '^\[(H696|H1222)\]' "$LOG" | sed 's/^/  /'

    ARM_LOG="$LOG"
    if grep -q 'MOCK launcher' "$LOG"; then ARM_STATE=MOCK; return $rc; fi
    # h1222 (card, 2026-12-03): a device fault lives in the KERNEL journal, not in
    # the rung's log -- the driver kills the process (rc 137) and the rung's last
    # lines look like an ordinary credit. rc 137 is therefore a fault here.
    if [ "$rc" -eq 137 ] || [ "$rc" -eq 138 ]; then ARM_STATE=FAULT; return $rc; fi
    if grep -Eq "$FAULT_RE" "$LOG"; then ARM_STATE=FAULT; return $rc; fi
    # the two witnesses, decoded
    if grep -q 'TPC to: NONVACUOUS-MATCH' "$LOG"; then ARM_FILL=yes; else ARM_FILL=no; fi
    if grep -q 'VERDICT cell=tpc: bar_wait=0 ' "$LOG"; then ARM_CREDIT=yes; else ARM_CREDIT=no; fi
    ARM_STATE=DONE
    return $rc
}

summary() { # $1 = arm
    local verdict
    verdict="$(grep -m1 'VERDICT cell=' "$ARM_LOG" | sed 's/.*-> //')"
    echo "h1222 $1: fill=$ARM_FILL credit=$ARM_CREDIT verdict=$verdict"
}

case "$LADDER" in
    a0|t1|t2|t3)
        run_arm "$LADDER"; summary "$LADDER"
        [ "$ARM_STATE" = DONE ] || { echo "  !! $ARM_STATE in $ARM_LOG -- read journalctl -k first" >&2; exit 2; }
        exit 0 ;;
    ladder) ;;
    *) echo "usage: h1222_probe.sh <a0|t1|t2|t3|ladder>" >&2; exit 2 ;;
esac

# ---- the ladder -------------------------------------------------------------
run_arm a0 || true
summary a0
[ "$ARM_STATE" = DONE ] || { echo "h1222 LADDER STOP after a0 ($ARM_STATE)" >&2; exit 2; }
if [ "$ARM_FILL" = yes ] || [ "$ARM_CREDIT" = yes ]; then
    echo "h1222 LADDER STOP: the control (opcode 4) is no longer the recorded negative -- re-read before going on" >&2
    exit 2
fi

run_arm t1 || true
summary t1
[ "$ARM_STATE" = DONE ] || { echo "h1222 LADDER STOP after t1 ($ARM_STATE)" >&2; exit 2; }
if [ "$ARM_FILL" = no ]; then
    echo "h1222 T1 FALSIFIER FIRED: the destination stayed vacuous with opcode 5 -- the nibble was not the only defect"
    exit 1
fi

run_arm t2 || true
summary t2
[ "$ARM_STATE" = DONE ] || { echo "h1222 LADDER STOP after t2 ($ARM_STATE)" >&2; exit 2; }
if [ "$ARM_CREDIT" = yes ]; then
    echo "h1222 T2 RETIRES: 24 engines, one credit, destination filled"
    exit 0
fi

echo "h1222 T2 filled=$ARM_FILL credit=$ARM_CREDIT -> running t3 (the switch-terminated program)"
run_arm t3 || true
summary t3
[ "$ARM_STATE" = DONE ] || { echo "h1222 LADDER STOP after t3 ($ARM_STATE)" >&2; exit 2; }
if [ "$ARM_CREDIT" = yes ]; then
    echo "h1222 T3 RETIRES: 24 engines with the switch-terminated program, one credit, destination filled"
    exit 0
fi
echo "h1222 LADDER CLOSE: t3 fill=$ARM_FILL credit=$ARM_CREDIT"
exit 1
