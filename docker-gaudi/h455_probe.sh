#!/bin/bash
# h455 -- attribute the pp1024 scratch refusal to one call site and one op
# (card slot 1).
#
# WHY THIS DRIVER EXISTS
#   h447 sweep1 died at its 5th -p point (run_logs/.../h447_sweep1.b4baab5fc.log):
#     ggml-gaudi: scratch: 2228224 B alloc/map failed
#     graph_compute: op not supported ffn_out-0 (MUL_MAT)
#   2,228,224 = (17408/32) * 512 * 4 * 2 -- 2 * xd_bytes for the ffn_out
#   MUL_MAT at n_tok = 512 (the default ubatch), i.e. the request at
#   gaudi-ops.cpp's `l.scratch(affine ? 4 * xd_bytes : 2 * xd_bytes)`. The
#   same size is allocated (one 768 MiB page) in every pp512-only process.
#   This driver measures the ORDERED scratch allocation history in a fresh
#   one-context pp512 and pp1024 process, then replays h447's five-point
#   cadence with the trace on, which is the only shape that reproduces.
#
# IDENTITY (verify before running)
#   dev    h:/code/cpp/ml/llama.cpp @ b4baab5fc
#   build  build_gaudi/ @ b4baab5fc (build_rev.txt)
#   card   chraac@192.168.1.115, HL225
#
# ARMS (one 27B load per arm; pages loads no model)
#   trace512   27B -p 512  -n 0 -r 1  BATCH_TRACE+OP_TRACE+LAUNCH_TIMING
#   trace1024  27B -p 1024 -n 0 -r 1  same
#   sweep5     27B -p 32,128,256,512,1024 -n 0 -r 1  same (h447's cadence)
#   pages      post-run device state only: /dev/accel, /sys/class/accel, kmsg,
#              dmesg, and a gaudi-bringup smoke liveness rung. Never resets.
#
# -v is REQUIRED: llama-bench installs a null log callback that forwards only
# GGML_LOG_LEVEL_ERROR, so the scratch trace (INFO) is invisible without it.
# A MOCK line or a missing [gaudi-device] attestation voids a run.
# Usage: ./h455_probe.sh trace512|trace1024|sweep5|pages
set -u
cd /mnt/build_gaudi || exit 1
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT"
M27=models/Qwen3.8-27B-q4.gguf

attest() {
  grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || {
    echo "  !! NO DEVICE ATTESTATION" >&2; return 1; }
  grep -q '\[gaudi-device\] MOCK launcher' "$1" && {
    echo "  !! MOCK LAUNCHER -- not a Gaudi2 run" >&2; return 1; }
  return 0
}

bench() { # $1 = log file; rest = -p ...
  local log="$1"; shift
  GGML_GAUDI_BATCH_TRACE=1 GGML_GAUDI_OP_TRACE=1 GGML_GAUDI_LAUNCH_TIMING=1 \
    ./llama-bench -m "$M27" -ngl 99 -nkvo 1 -lm dio "$@" -n 0 -r 1 -v > "$log" 2>&1
  local rc=$?
  attest "$log" || return 1
  echo "  exit $rc; launcher attestations: $(grep -c 'hlthunk launcher: card' "$log")"
  echo "  ordered scratch allocations: $(grep -cE 'scratch [0-9]+ B -> key' "$log")"
  grep -E 'scratch [0-9]+ B -> key' "$log" | sed 's/^/    /'
  echo "  MUL_MAT dispatch shapes (K, n_tok, d6 hit/miss):"
  grep '\[gaudi-d6\]' "$log" | \
    sed -E 's/.*\] (q[0-9]) K ([0-9]+) n_tok ([0-9]+).*d6 (hit|miss).*/    \1 K \2 n_tok \3 d6 \4/' | \
    sort | uniq -c
  echo "  failure / refusal lines:"
  grep -nE 'scratch: [0-9]+ B alloc/map failed|op not supported|failed to compute graph|failed to decode prompt|llama_bench: error|MOCK' "$log" | sed 's/^/  !! /'
  grep -E '^\| (qwen|Qwen)' "$log" | tail -6
}

case "${1:-}" in
  trace512)
    echo "=== h455 trace512 (rev $REV) ==="
    bench "$OUT/h455_trace512.$REV.log" -p 512
    ;;
  trace1024)
    echo "=== h455 trace1024 (rev $REV) ==="
    bench "$OUT/h455_trace1024.$REV.log" -p 1024
    ;;
  sweep5)
    echo "=== h455 sweep5 -- h447 cadence, five contexts in one process (rev $REV) ==="
    bench "$OUT/h455_sweep5.$REV.log" -p 32,128,256,512,1024
    ;;
  pages)
    echo "=== h455 pages -- post-run device state (rev $REV) ==="
    echo "--- /dev/accel ---"; ls -l /dev/accel/ 2>&1
    echo "--- /sys/class/accel ---"; ls -l /sys/class/accel/ 2>&1
    for f in uevent dev; do
      if [ -r "/sys/class/accel/accel0/$f" ]; then
        echo "--- /sys/class/accel/accel0/$f ---"; cat "/sys/class/accel/accel0/$f" 2>&1
      fi
    done
    echo "--- dmesg (container; expect EPERM without CAP_SYSLOG) ---"
    dmesg 2>&1 | tail -30
    echo "--- /dev/kmsg (container) ---"
    timeout 2 cat /dev/kmsg 2>&1 | tail -30
    echo "--- device liveness: gaudi-bringup smoke ---"
    timeout 120 ./gaudi-bringup smoke 2>&1 | tail -15
    ;;
  *)
    echo "usage: $0 trace512|trace1024|sweep5|pages" >&2; exit 2
    ;;
esac
