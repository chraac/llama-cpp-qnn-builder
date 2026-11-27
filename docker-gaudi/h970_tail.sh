#!/bin/bash
# h961-h970 sprint tail -- batch the card arms so each run_device sync carries
# more than one, respecting the host's ~2 x 27B-per-container wall.
#
#   h861  : h962's re-pinned fixture, all three model-free arms
#   trace : h969's battery (model-free) + h968's 27B copy census   (1 x 27B)
#   cells : h969's four shipped-default cells (27B both regimes, 1B both dtypes)
set -u
[ -d /mnt/build_gaudi ] || { echo "h970_tail: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
case "${1:-}" in
  h861)  ./h861_probe.sh all ;;
  trace) ./h969_cell.sh battery; ./h968_trace.sh ;;
  cells) ./h969_cell.sh 27b; ./h969_cell.sh 1b ;;
  *) echo "usage: h970_tail.sh h861|trace|cells" >&2; exit 2 ;;
esac
echo "[h970_tail $1] done"
exit 0
