#!/bin/bash
# h144 — S27's first gate: is a TPC store visible to the next launch on the
# same queue, with no fence and no publish word?
#
# Uses the EXISTING s11_order rung (no build): `add,chain` makes the consumer
# read the producer's output slot, so the datum is value-visible:
#   6.0  = the chain read the add's fresh store   (visible)
#   1.25 = the chain read the stale -1 sentinel   (-1 + 2.25)  (stale)
# Arms:
#   vis_same_qid  add(q20) -> chain(q20), same CS, no wait chunk, no word
#   vis_diff_qid  add(q20) -> chain(q24), cross-queue control, no wait
#   vis_with_wait wait(q20), add(q24), chain(q20) — the h4 known-good ordering
#                 form; must read 6.0, proving the rung's check is not vacuous
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"

arm() {
  name=$1
  shift
  echo "=== arm $name ==="
  "$@" 2>&1 | tee "$OUT/h144_${name}.${REV}.log"
  st=${PIPESTATUS[0]}
  log="$OUT/h144_${name}.${REV}.log"
  p=$(grep -c '^\[S11 PASS\]' "$log" 2>/dev/null || true)
  f=$(grep -c '^\[S11 FAIL\]' "$log" 2>/dev/null || true)
  echo "=== arm $name exit $st s11_pass ${p:-0} s11_fail ${f:-0} ==="
  return 0
}

case "${1:-}" in
  attest)
    arm attest ./gaudi-bringup smoke
    ;;
  vis_same_qid)
    arm vis_same_qid env GAUDI_S11_CHUNKS=add,chain GAUDI_S11_QIDS=20,20 \
      ./gaudi-bringup s11_order
    ;;
  vis_diff_qid)
    arm vis_diff_qid env GAUDI_S11_CHUNKS=add,chain GAUDI_S11_QIDS=20,24 \
      ./gaudi-bringup s11_order
    ;;
  vis_with_wait)
    # h4: the CS wait only gates on the TPC with the engine barrier on execute
    arm vis_with_wait env GAUDI_S11_CHUNKS=wait,add,chain GAUDI_S11_QIDS=20,24,20 GAUDI_S11_SIGNAL=2 GAUDI_S11_EB=1 \
      ./gaudi-bringup s11_order
    ;;
  all)
    arm attest ./gaudi-bringup smoke
    arm vis_same_qid env GAUDI_S11_CHUNKS=add,chain GAUDI_S11_QIDS=20,20 \
      ./gaudi-bringup s11_order
    arm vis_diff_qid env GAUDI_S11_CHUNKS=add,chain GAUDI_S11_QIDS=20,24 \
      ./gaudi-bringup s11_order
    arm vis_with_wait env GAUDI_S11_CHUNKS=wait,add,chain GAUDI_S11_QIDS=20,24,20 \
      ./gaudi-bringup s11_order
    ;;
  *)
    echo "usage: h144_probe.sh attest|vis_same_qid|vis_diff_qid|vis_with_wait|all"
    exit 1
    ;;
esac
