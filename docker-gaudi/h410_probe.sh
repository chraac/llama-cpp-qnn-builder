#!/bin/bash
# h410 -- the blk128 arithmetic gate over the q4x fixture.
#
#   matrix   the shape matrix: N in {512,1024,6144,8192,17408}
#            x K in {512,1024,5120,14336}; every cell must print
#            "spot-check PASS (0 bad of 8)". N covers the 512-multiple
#            boundary, a 2-item case and the 27B's widths; K includes 5120.
#   one <n> <k>   a single cell (for a scratch-body bite control)
#
# The fixture is single-TPC and card-only; GAUDI_SPMU_Q4X_KERNEL selects the
# ELF by name (the object name, not the source path).
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT"
KERNEL="${KERNEL:-ggml_gemv_q4_0_blk128shuf}"
RUNS="${RUNS:-20}"

attest() { # $1 log
  if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$1"; then
    echo "  !! NO DEVICE ATTESTATION" >&2; return 1
  fi
  if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
    echo "  !! CPU MOCK -- not a Gaudi2 run" >&2; return 1
  fi
  return 0
}

cell() { # $1 n, $2 k
  local n=$1 k=$2
  echo "--- cell N=$n K=$k kernel=$KERNEL ---"
  env GAUDI_SPMU_STIM=q4x GAUDI_SPMU_Q4X_KERNEL="$KERNEL" \
      GAUDI_SPMU_Q4X_BODY=q4_0 GAUDI_Q4X_K="$k" GAUDI_Q4X_N="$n" \
      GAUDI_SPMU_RUNS="$RUNS" ./gaudi-bringup spmu_probe 2>&1
}

case "${1:-}" in
  matrix)
    log="$OUT/h410_matrix.${REV}.log"
    echo "=== h410 matrix (rev $REV, kernel $KERNEL) -> $log ===" | tee "$log"
    for n in 512 1024 6144 8192 17408; do
      for k in 512 1024 5120 14336; do
        cell "$n" "$k" | tee -a "$log"
      done
    done
    attest "$log" || { echo "=== h410 matrix NOT ATTESTED ==="; exit 1; }
    echo "=== h410 matrix done: PASS cells=$(grep -c 'spot-check PASS (0 bad of 8)' "$log") / 20 ==="
    ;;
  one)
    n="${2:?n}"; k="${3:?k}"
    log="$OUT/h410_one_n${n}_k${k}.${REV}.log"
    echo "=== h410 one (rev $REV, kernel $KERNEL) -> $log ===" | tee "$log"
    cell "$n" "$k" | tee -a "$log"
    attest "$log" || { echo "=== h410 one NOT ATTESTED ==="; exit 1; }
    ;;
  *)
    echo "usage: $0 matrix|one <n> <k>  (KERNEL=..., RUNS=...)" >&2
    exit 2
    ;;
esac
