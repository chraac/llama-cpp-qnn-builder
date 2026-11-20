#!/bin/bash
# h572 -- the TPC->MME two-CS control: does an MME op that reads its B operand
# see the bytes a TPC op wrote?
#
# WHAT THIS SETTLES
#   TPC probe body `mme_chain` fills the MME's B tile with 2.0; the h289 GEMM
#   (A=3.0) reads it. C = 1536 at every cell proves the engine read the TPC's
#   2.0; B pre-staged as -1.0 (C = -768) proves it read the sentinel. The
#   control PASSES iff the sentinel read (-768) AND the 2.0 read (1536) both
#   land. This is a CONTROL, not the one-submit chain: the chain (TPC producer
#   + MME consumer under an ASO SW_INC -> PACKET_WAIT handshake in one submit)
#   is not expressible on today's `gaudi_raw_dispatch` (one engine group / one
#   static descriptor; no second-group field). See the record.
#
# IDENTITY (verify before running)
#   binary  build_rev.txt = the h572 probe rev (dev-tree dirty)
#   card    chraac@192.168.1.115, HL-225, real device (hlthunk launcher)
#   probe   gaudi-bringup mme_chain (kernel mme_chain, loaded by name; test
#           probe, no op, no sim test)
#
# ARMS (one container each; model-free)
#   lut      the LUT arena gate + the probe ELF present (h525/h134 trap)
#   chain    control: TPC fill -> MME (C -768 -> 1536), the visibility proof
#   stale    MME with B = -1 only (the sentinel measurement in isolation)
#
# A MOCK line or a missing hlthunk attestation voids the run. A device fault is
# recorded verbatim and the arm STOPS (no retry). Usage: ./h572_probe.sh arm
set -u

[ -d /mnt/build_gaudi ] || { echo "h572: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1

arm="${1:-chain}"
LOG="$OUT/h572_${arm}.${REV}.log"

FAULT_RE='tpc_hbw_rresp_err|tpc_hbw_|not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|alloc failed|PMMU|rresp_err|CQ not empty|EBUSY|calculated SO value'

case "$arm" in
lut)
    a=/mnt/build_gaudi/kernels/tpc_func_lut.bin
    b=/mnt/build_gaudi/kernels/tpc_func_lut32.bin
    [ -f "$a" ] && [ -f "$b" ] || { echo "  !! LUT arena incomplete -- refusing to launch (h525)" >&2; exit 1; }
    echo "  LUT: func32 $(stat -c %s "$b" 2>/dev/null || echo ?) B / func $(stat -c %s "$a" 2>/dev/null || echo ?) B, rev $REV"
    ls -la kernels/mme_chain_gaudi2.o 2>/dev/null \
        || { echo "  !! mme_chain probe ELF missing -- the build did not produce it" >&2; exit 1; }
    ;;
chain|stale)
    echo "  h572 mme_chain arm=$arm rev=$REV -> $LOG"
    GAUDI_CHAIN_ARM="$arm" ./gaudi-bringup mme_chain > "$LOG" 2>&1
    rc=$?
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$LOG" || {
        echo "  !! NO DEVICE ATTESTATION -- not a Gaudi2 run ($LOG)" >&2; exit 2; }
    grep -q '\[gaudi-device\] MOCK launcher' "$LOG" && {
        echo "  !! MOCK LAUNCHER -- nothing computed ($LOG)" >&2; exit 2; }
    if grep -Eq "$FAULT_RE" "$LOG"; then
        echo "  RESULT: DEVICE FAULT (verbatim):"
        grep -nE "$FAULT_RE" "$LOG" | sed 's/^/    /'
        exit 3
    fi
    grep -E '\[CHAIN' "$LOG" | sed 's/^/  /'
    if grep -q '\[CHAIN PASS\]' "$LOG"; then
        echo "  RESULT: PASS (two-CS control: TPC wrote pool B, MME read it, C -768 -> 1536)"
        exit 0
    elif grep -q '\[CHAIN PARTIAL\]' "$LOG"; then
        echo "  RESULT: PARTIAL (see [CHAIN PARTIAL] line)"
        exit 5
    else
        echo "  RESULT: rc=$rc (no [CHAIN PASS]) -- tail:"
        tail -15 "$LOG" | sed 's/^/    /'
        exit 4
    fi
    ;;
*)
    echo "usage: h572_probe.sh lut|chain|stale" >&2
    exit 2
    ;;
esac
