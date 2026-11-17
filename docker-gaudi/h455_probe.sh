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
#   dev    h:/code/cpp/ml/llama.cpp @ b4baab5fc (trace*/sweep5) /
#          3d8984ebf (pool/exact: the per-fd kernel cache + its test pin)
#   build  build_gaudi/ @ build_rev.txt (must match the dev tip)
#   card   chraac@192.168.1.115, HL225
#
# ARMS (one 27B load per arm; pages loads no model)
#   trace512   27B -p 512  -n 0 -r 1  BATCH_TRACE+OP_TRACE+LAUNCH_TIMING
#   trace1024  27B -p 1024 -n 0 -r 1  same
#   sweep5     27B -p 32,128,256,512,1024 -n 0 -r 1  same (h447's cadence)
#   pages      post-run device state only: /dev/accel, /sys/class/accel, kmsg,
#              dmesg, and a gaudi-bringup smoke liveness rung. Never resets.
#
# h455 item 1 (dev 1f952c564, tests pinned in 3d8984ebf) -- the per-fd
# kernel-ELF/LUT cache. The page lever is the loader: every launcher used to
# upload 13 ELFs + 1 LUT arena = 14 x 768 MiB pool pages; the cache makes
# launchers 2..N cost only their writable pages. Env A/B on ONE binary:
# GGML_GAUDI_KERNEL_CACHE empty = shared (default), "0" = per-launcher.
#   pool      27B multi-p sweep x2 (cache ON, then OFF), then one pp1024 cell
#             -- three 27B loads in one container (the slot budget). The OFF
#             arm is EXPECTED to refuse at the 5th launcher (the control).
#             Q8_TRACE=1 prints "... loaded at 0x..." per dispatch; the kernel
#             -cache page count is (LUT-arena INFO lines) + (distinct ELF VAs),
#             i.e. 14 once per process (ON) vs 14 per launcher (OFF).
#   poolcount summarize a named log under $OUT (no model load):
#             ./h455_probe.sh poolcount h455_pool_sweep_on.<rev>.log
# The KMD "Cannot allocate 1 contiguous pages" lines are host-kernel only
# (dmesg is EPERM in the container); correlate the printed date markers with
# `journalctl -k` on the card host.
#
# -v is REQUIRED: llama-bench installs a null log callback that forwards only
# GGML_LOG_LEVEL_ERROR, so the scratch trace (INFO) is invisible without it.
# A MOCK line or a missing [gaudi-device] attestation voids a run.
# Usage: ./h455_probe.sh trace512|trace1024|sweep5|pages|pool|poolcount <log>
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

# ---- h455 item 1: the kernel-ELF/LUT cache A/B ------------------------------
# The cache page count is visible in two INFO lines: one "TPC function LUT
# arena" per loader (1 per staged arena) and "launch trace: <k> loaded at
# 0x<va>" per dispatch (distinct VAs = distinct 768 MiB ELF pages). Cache ON:
# 1 LUT + 13 ELF once per process. Cache OFF: 14 per launcher.
pool_summary() { # $1 = log
  local log="$1" tmp="/tmp/h455_loaded.$$"
  echo "  launchers (hlthunk attestation): $(grep -c '\[gaudi-device\] hlthunk launcher: card' "$log")"
  echo "  LUT-arena INFO lines: $(grep -c 'TPC function LUT arena' "$log")"
  awk '/\[gaudi-device\] hlthunk launcher: card/ { L++; next }
       /TPC function LUT arena/ { print "    LUT arena staged under launcher " L }' "$log"
  sed -nE 's/.*launch trace: ([A-Za-z0-9_]+) loaded at (0x[0-9a-fA-F]+).*/\1 \2/p' "$log" > "$tmp"
  echo "  'loaded at' dispatch lines: $(wc -l < "$tmp")"
  echo "  distinct kernel names: $(awk '{print $1}' "$tmp" | sort -u | wc -l)"
  echo "  distinct ELF VAs: $(awk '{print $2}' "$tmp" | sort -u | wc -l)"
  echo "  kernel-cache pool pages (LUT arenas + distinct ELF VAs): $(( $(grep -c 'TPC function LUT arena' "$log") + $(awk '{print $2}' "$tmp" | sort -u | wc -l) ))"
  awk '/\[gaudi-device\] hlthunk launcher: card/ { L++; next }
       /launch trace: .* loaded at / { s=$0; sub(/.*loaded at /,"",s); sub(/[^0-9a-fA-Fx].*/,"",s); print L" "s }' "$log" \
    | sort -u | awk '{d[$1]++} END { for (k in d) printf "    launcher %s: %d distinct ELF VAs\n", k, d[k] }' | sort -k2 -n
  rm -f "$tmp"
  echo "  scratch alloc/map failures: $(grep -cE 'scratch: [0-9]+ B alloc/map failed' "$log")"
  echo "  launcher errors: $(grep -cE 'device alloc/map failed|kernel ELF not found|op not supported|failed to compute graph' "$log")"
  grep -nE 'scratch: [0-9]+ B alloc/map failed|op not supported|failed to compute graph|device alloc/map failed|kernel ELF not found' "$log" | sed 's/^/  !! /'
  echo "  KMD refusals visible in-container: $( (dmesg 2>/dev/null || true; timeout 1 cat /dev/kmsg 2>/dev/null || true) | grep -c 'Cannot allocate 1 contiguous pages')  (host journal is authoritative)"
  echo "  llama-bench rows:"
  grep -E '^\| (qwen|Qwen)' "$log" | sed 's/^/    /'
}

pool_sweep() { # $1 = log; $2 = GGML_GAUDI_KERNEL_CACHE value ("" = shared)
  local log="$1" cache="$2" rc
  echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC  GGML_GAUDI_KERNEL_CACHE='$cache'"
  GGML_GAUDI_KERNEL_CACHE="$cache" GGML_GAUDI_Q8_TRACE=1 \
  GGML_GAUDI_BATCH_TRACE=1 GGML_GAUDI_OP_TRACE=1 GGML_GAUDI_LAUNCH_TIMING=1 \
    ./llama-bench -m "$M27" -ngl 99 -nkvo 1 -lm dio -p 32,128,256,512,1024 -n 0 -r 1 -v > "$log" 2>&1
  rc=$?
  echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
  attest "$log" || return 1
  pool_summary "$log"
  return 0
}

pool_pp1024() { # one-context pp1024 cell, cache ON
  local log="$OUT/h455_pool_pp1024.$REV.log" rc
  echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC  pp1024 one-context, cache ON"
  GGML_GAUDI_KERNEL_CACHE= GGML_GAUDI_BATCH_TRACE=1 GGML_GAUDI_OP_TRACE=1 \
  GGML_GAUDI_LAUNCH_TIMING=1 \
    ./llama-bench -m "$M27" -ngl 99 -nkvo 1 -lm dio -p 1024 -n 0 -r 1 -v > "$log" 2>&1
  rc=$?
  echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
  attest "$log" || return 1
  echo "  launchers: $(grep -c 'hlthunk launcher: card' "$log")"
  echo "  scratch alloc/map failures: $(grep -cE 'scratch: [0-9]+ B alloc/map failed' "$log")"
  grep -E '^\| (qwen|Qwen)' "$log" | sed 's/^/    /'
  grep -nE 'scratch: [0-9]+ B alloc/map failed|op not supported|failed to compute graph' "$log" | sed 's/^/  !! /'
  return 0
}

# Exactness on the 1B (the 27B slot budget is spent by `pool`): greedy text and
# the 8-run determinism hash, cache ON vs cache OFF, same binary. `-nkvo` is
# the recipe's shipped control and P1_NKVO=1 is its numeric form (h463).
M1B=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
kc_val() { case "$1" in on) echo "" ;; off) echo "0" ;; esac; }

exact() {
  local arm det log txt
  for arm in on off; do
    det="$OUT/h455_exact_det_$arm.$REV.log"
    echo "--- determinism 8x 1B, cache $arm -> $det"
    GGML_GAUDI_KERNEL_CACHE="$(kc_val "$arm")" \
      env P1_MODEL="$M1B" P1_RUNS=8 P1_TOK=64 P1_NKVO=1 \
      ./p1_race.sh -c 512 2>&1 | tee "$det"
    grep -E '^determinism:' "$det"
  done
  for arm in on off; do
    log="$OUT/h455_exact_text_$arm.$REV.raw.log"
    txt="$OUT/h455_exact_text_$arm.$REV.txt"
    echo "--- greedy text 1B, cache $arm -> $txt"
    GGML_GAUDI_KERNEL_CACHE="$(kc_val "$arm")" \
      ./llama-cli -m "$M1B" -c 512 -p France -n 16 -ngl 99 -nkvo -st --temp 0 \
      > "$log" 2>&1
    sed -n '/^> France$/,/^Exiting/p' "$log" \
      | grep -v -E 't/s|llama_perf|^[[:space:]]*$|^Exiting|^> France' > "$txt"
    echo "  bytes: $(wc -c < "$txt"); sha256: $(sha256sum "$txt" | cut -c1-16)"
    sed 's/^/    /' "$txt"
  done
  if [ -s "$OUT/h455_exact_text_on.$REV.txt" ] && \
     [ -s "$OUT/h455_exact_text_off.$REV.txt" ] && \
     diff -q "$OUT/h455_exact_text_on.$REV.txt" "$OUT/h455_exact_text_off.$REV.txt" >/dev/null; then
    echo "greedy text: MATCH (2/2, cache ON vs OFF)"
  else
    echo "greedy text: DIVERGENCE (cache ON vs OFF)" >&2
  fi
  echo "--- hashes ---"
  grep -h '^determinism:' "$OUT"/h455_exact_det_{on,off}."$REV".log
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
  pool)
    echo "=== h455 pool -- the per-fd kernel cache A/B (rev $REV) ==="
    echo "--- a. multi-p sweep, cache ON (shared, default) ---"
    pool_sweep "$OUT/h455_pool_sweep_on.$REV.log" ""
    echo "--- b. multi-p sweep, cache OFF (GGML_GAUDI_KERNEL_CACHE=0, the control) ---"
    pool_sweep "$OUT/h455_pool_sweep_off.$REV.log" "0"
    echo "--- c. pp1024, one context, cache ON ---"
    pool_pp1024
    ;;
  exact)
    echo "=== h455 exact -- greedy text + determinism, cache ON vs OFF (rev $REV) ==="
    exact
    ;;
  poolcount)
    log="${2:-}"
    [ -n "$log" ] || { echo "usage: $0 poolcount <log-basename>" >&2; exit 2; }
    case "$log" in /*) ;; *) log="$OUT/$log" ;; esac
    [ -f "$log" ] || { echo "no such log: $log" >&2; exit 2; }
    echo "=== h455 poolcount $(basename "$log") (rev $REV) ==="
    pool_summary "$log"
    ;;
  *)
    echo "usage: $0 trace512|trace1024|sweep5|pages|pool|poolcount <log>" >&2; exit 2
    ;;
esac
