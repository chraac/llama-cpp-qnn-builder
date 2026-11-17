#!/bin/bash
# h442 -- the 27B prefill scaling sweep (pp32/128/256/512) and the decomposition
# at pp128 and pp512.
#
# QUESTION: does the deck's pp32 conclusion (device 81.2 % of the window, host
# tail 18.8 %, MUL_MAT the class) hold across the prefill range, and does any
# class's share of the window move > 2 pp?
#
# TREES (both at build_rev.txt = 2af5e2d14; the shipped tree is NOT rebuilt):
#   shipped   build_gaudi/       -- the cells (llama-bench, no instruments)
#   profiling build_gaudi_h435/  -- the decomposition (GGML_GAUDI_PROFILING=on).
#                                 Its t/s is NOT a cell; its host rows are upper
#                                 bounds (the profiler itself costs ~11 %).
#
# ARMS (one 27B load per invocation/container -- the card host has 14 GB RAM):
#   pp32|pp128|pp256|pp512 [A|B]  shipped -p N -n 0 -r 2, one load.
#                                 A = the forward invocation order 32->512,
#                                 B = the reverse order 512->32 (reversed pair).
#   prof128 | prof512             profiling tree, -p N -n 0 -r 1 -v, instruments:
#                                 GGML_GAUDI_PROFILE=<csv> GGML_SCHED_DEBUG=2
#                                 GGML_GAUDI_LAUNCH_TIMING=1
#                                 PERF_LOGGER is explicitly OFF (an empty
#                                 assignment is off; "0" would be ON).
#
# Regime: SHIPPED -nkvo 1, claims OFF, -lm dio.
# A MOCK line voids a run; attest() enforces the hlthunk card line.
#
# Usage: ./h442_probe.sh pp32 A     ./h442_probe.sh prof512
set -u
cd /mnt/build_gaudi || exit 1
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT"
M27=models/Qwen3.8-27B-q4.gguf
PROF="GGML_SCHED_DEBUG=2 GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_PERF_LOGGER="

identity() { # binary identity of the run, into every arm log
  echo "=== identity (rev $REV) ==="
  echo "  build_rev.txt : $REV"
  md5sum ./llama-bench ./llama-cli ./test-backend-ops 2>/dev/null | sed 's/^/  /'
}

attest() { # $1 log -> 0 only for a real Gaudi2 run
  if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$1"; then
    echo "  !! NO DEVICE ATTESTATION (no hlthunk launcher line)" >&2; return 1
  fi
  if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
    echo "  !! RAN ON THE CPU MOCK -- not a Gaudi2 run" >&2; return 1
  fi
  if grep -q '^alloc failed' "$1"; then
    echo "  !! DEVICE ALLOC FAILED" >&2; return 1
  fi
  return 0
}

cellval() { # $1 log, $2 test (pp32|pp128|...|pp512) -> "mean sd"
  awk -F'|' -v want="$2" '
    /^\|/ && /±/ {
      n = 0; delete f
      for (i = 1; i <= NF; i++) {
        gsub(/^[ \t]+|[ \t]+$/, "", $i)
        if ($i != "") f[++n] = $i
      }
      if (f[n-1] == want) {
        v = f[n]; gsub(/±/, " ", v)
        if (split(v, a, /[ \t]+/) >= 2) { print a[1], a[2]; exit }
      }
    }' "$1"
}

arm() { # $1 label, rest cmd
  local name=$1; shift
  local log="$OUT/h442_${name}.${REV}.log"
  echo "=== arm $name (rev $REV) -> $log ==="
  identity
  "$@" 2>&1 | tee "$log"
  local st=${PIPESTATUS[0]}
  identity >>"$log"
  attest "$log" || { echo "=== arm $name exit $st, NOT ATTESTED ===" >&2; return 1; }
  echo "=== arm $name exit $st, attested ==="
  return $st
}

bench_pp() { # $1 columns, $2 tag (A|B|empty)
  local n=$1 tag=${2:-} name="pp${1}${2:-}"
  arm "$name" env ./llama-bench -m "$M27" -p "$n" -n 0 -ngl 99 -nkvo 1 -r 2 -lm dio
  local st=$?
  local log="$OUT/h442_${name}.${REV}.log"
  local m s
  read -r m s <<<"$(cellval "$log" "pp${n}")"
  if [ -n "${m:-}" ]; then
    printf '  CELL pp%s %-1s : %s ± %s t/s\n' "$n" "$tag" "$m" "$s"
  else
    echo "  !! no pp${n} row parsed from $log" >&2
    return 1
  fi
  return $st
}

bench_prof() { # $1 columns
  local n=$1 name="prof${1}"
  local csv="$OUT/h442_${name}.${REV}.csv"
  arm "$name" env $PROF GGML_GAUDI_PROFILE="$csv" \
    ./llama-bench -m "$M27" -p "$n" -n 0 -ngl 99 -nkvo 1 -r 1 -lm dio -v
  local st=$?
  if [ ! -s "$csv" ]; then
    echo "  !! profile csv missing/empty: $csv" >&2
    return 1
  fi
  echo "  profile csv: $csv ($(wc -l <"$csv") rows)"
  return $st
}

case "${1:-}" in
  pp32|pp128|pp256|pp512)
    tag="${2:-}"
    case "$tag" in
      A|B|"") ;;
      *) echo "tag must be A or B (got '$tag')" >&2; exit 2 ;;
    esac
    bench_pp "${1#pp}" "$tag"
    ;;
  prof128|prof512)
    bench_prof "${1#prof}"
    ;;
  *)
    echo "usage: $0 {pp32|pp128|pp256|pp512} [A|B] | prof128 | prof512" >&2
    exit 2
    ;;
esac
