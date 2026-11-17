#!/bin/bash
# h420 -- the round-end reproducibility control against h406's anchor table.
#
# PREMISE (verified before this file was written, see the identity block each arm
# prints): the h412-h419 round shipped ZERO dev-source changes. Dev is 2af5e2d14,
# the same tip h406 anchored at; h418 rebuilt the tree from the same source.
# The binary is therefore the same binary, and this matrix is a REPRODUCIBILITY
# CONTROL, not a re-anchor. The reduced matrix:
#
#   cheap    1B Q8_0 tg16 + 1B Q4_K_M tg16 (claims on, -nkvo 0 -- h406's regime)
#            + a bracketing repeat of the Q8_0 cell (order/drift control)
#   m27pp    27B pp32, shipped -nkvo 1, -r 2          (one 27B load)
#   m27tg    27B tg16, shipped -nkvo 1, -r 3          (one 27B load)
#   det      8-run determinism hash on the 27B (h406's exact shape)
#   ops      MUL_MAT correctness gate (no model load)
#
# NOT re-measured (identical binary; h406's cells stand at 2af5e2d14):
#   1B Q4_0 pp32/tg16, 1B Q8_0 pp32, 1B Q4_K_M pp32, 3B pp32/tg16,
#   27B pp32/tg16 in the claimed -nkvo 0 regime.
#
# h406 anchors at 2af5e2d14 (claims on, -nkvo 0 unless noted):
#   1B Q8_0     pp32 883.12+-30.25   tg16 109.10+-0.10
#   1B Q4_0     pp32 870.01+-6.07    tg16 109.87+-0.46
#   1B Q4_K_M   pp32 785.03+-3.59    tg16 103.90+-0.89
#   3B Q4_0     pp32 410.19+-6.44    tg16  50.72+-0.07
#   27B (-nkvo 1)  pp32 71.32+-0.94  tg16   9.00+-0.04
#   determinism 8/8 333327a212256170; MUL_MAT 532/532, 2/2 backends.
#
# Regime trap: -nkvo 1 is the shipped regime and the only one quoted for the
# shipped path; the claims need -nkvo 0. Never cross them.
# One 27B load per container: m27pp, m27tg and det are three invocations.
# A MOCK line voids a run; the determinism hash must not be sha256("") (e3b0c44).
#
# Usage:  ./h420_probe.sh [cheap|m27pp|m27tg|det|ops|all]
set -u
cd /mnt/build_gaudi || exit 1
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT"

M1Q8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1KM=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
M27=models/Qwen3.8-27B-q4.gguf
CLAIM="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1"

# --- h406 anchors (the diff target) -----------------------------------------
a_1bq8_tg=109.10; a_1bq8_tg_sd=0.10
a_1bkm_tg=103.90; a_1bkm_tg_sd=0.89
a_27b_pp=71.32;   a_27b_pp_sd=0.94
a_27b_tg=9.00;    a_27b_tg_sd=0.04
a_det=333327a212256170

identity() { # binary identity of the run, into every arm log
  echo "=== identity (rev $REV) ==="
  echo "  build_rev.txt : $REV"
  md5sum ./llama-bench ./llama-cli ./test-backend-ops 2>/dev/null | sed 's/^/  /'
}

attest() { # $1 log -> 0 when a real Gaudi2 ran it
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

rowval() { # $1 log -> "mean sd" of the single bench row (works for pp32 and tg16)
  awk -F'|' '/^\|/ {
      for (i = 2; i <= NF; i++) if ($i ~ /±/) {
        v = $i; gsub(/±/, " ", v); gsub(/^[ \t]+|[ \t]+$/, "", v);
        if (split(v, a, /[ \t]+/) >= 2) { print a[1], a[2]; exit }
      }
    }' "$1"
}

rowtest() { # $1 log -> the test column (pp32|tg16)
  awk -F'|' '/^\|/ && /±/ {
      for (i = 2; i <= NF; i++) if ($i ~ /±/) {
        t = $(i-1); gsub(/^[ \t]+|[ \t]+$/, "", t); print t; exit
      }
    }' "$1"
}

# cmp406 <label> <log> <anchor> <anchor_sd>
cmp406() {
  local label=$1 log=$2 anc=$3 asd=$4 mean sd
  read -r mean sd <<<"$(rowval "$log")"
  [ -n "${mean:-}" ] || { echo "  !! NO BENCH ROW ($label)" >&2; return 1; }
  awk -v l="$label" -v m="$mean" -v d="$sd" -v a="$anc" -v s="$asd" -v t="$(rowtest "$log")" '
    function sd(x) { return x < 0 ? -x : x }
    BEGIN {
      pct = (m - a) / a * 100
      # CIs overlap unless one interval lies entirely above or below the other
      hi = (m + d) - (a - s); lo = (a + s) - (m - d)
      disp = (hi < 0 || lo < 0) ? "DISJOINT" : "overlapping CIs"
      printf "  %-12s %-5s now %8.2f ± %-6.2f  h406 %8.2f ± %-6.2f  delta %+7.2f %%  %s\n", \
             l, t, m, d, a, s, pct, disp
    }'
}

bench() { # <tag> <label> <anchor> <anchor_sd> <env...> -- <bench args...>
  local tag=$1 label=$2 anc=$3 asd=$4; shift 4
  local -a e=()
  while [ "$1" != "--" ]; do e+=("$1"); shift; done
  shift
  local log="$OUT/h420_${tag}.${REV}.log"
  echo "=== $tag ($label, rev $REV) -> $log ==="
  identity
  env ${e[@]+"${e[@]}"} ./llama-bench "$@" 2>&1 | tee "$log"
  local st=${PIPESTATUS[0]}
  attest "$log" || { echo "=== $tag NOT ATTESTED ===" >&2; return 1; }
  identity >>"$log"   # the cell log must carry its own binary identity
  grep -E '^build:' "$log" | sed 's/^/  /'
  cmp406 "$label" "$log" "$anc" "$asd" || return 1
  echo "=== $tag attested (exit $st) ==="
  return 0
}

arm_cheap() {
  local rc=0
  bench 1b_q8_tg16  "1B Q8_0"    "$a_1bq8_tg" "$a_1bq8_tg_sd" $CLAIM -- \
        -m "$M1Q8" -p 0 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio || rc=1
  bench 1b_km_tg16  "1B Q4_K_M"  "$a_1bkm_tg" "$a_1bkm_tg_sd" $CLAIM -- \
        -m "$M1KM" -p 0 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio || rc=1
  # bracketing repeat: same cell, after a different model was loaded
  bench 1b_q8_tg16b "1B Q8_0 b"  "$a_1bq8_tg" "$a_1bq8_tg_sd" $CLAIM -- \
        -m "$M1Q8" -p 0 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio || rc=1
  return $rc
}

arm_m27pp() {
  bench 27b_pp32 "27B pp32" "$a_27b_pp" "$a_27b_pp_sd" -- \
        -m "$M27" -p 32 -n 0 -ngl 99 -nkvo 1 -r 2 -lm dio
}

arm_m27tg() {
  bench 27b_tg16 "27B tg16" "$a_27b_tg" "$a_27b_tg_sd" -- \
        -m "$M27" -p 0 -n 16 -ngl 99 -nkvo 1 -r 3 -lm dio
}

arm_det() {
  local log="$OUT/h420_det.${REV}.log" h
  echo "=== det (rev $REV) -> $log ==="
  identity
  env P1_MODEL="$M27" P1_RUNS=8 P1_TOK=64 ./p1_race.sh -c 512 2>&1 | tee "$log"
  local st=${PIPESTATUS[0]}
  # NOTE (h420): p1_race.sh IS the device gate here -- it attests every run's raw
  # llama-cli log (hlthunk line present, no MOCK line) and refuses empty text, so
  # it prints "determinism: OK" only after 8 attested runs. The tee'd log holds
  # p1_race's stdout, which never contains the launcher line: an outer attest()
  # on it is a guaranteed false negative (h406's driver printed the same
  # "NOT ATTESTED" on a valid 8/8). Gate on p1_race's own verdict instead.
  if grep -q '!!' "$log"; then
    echo "=== det NOT ATTESTED (p1_race reported a device/empty-text failure) ===" >&2
    return 1
  fi
  identity >>"$log"
  h=$(grep -o 'determinism: OK (8/8 = [0-9a-f]*)' "$log" | grep -o '[0-9a-f]\{16\}$')
  if [ -z "${h:-}" ]; then
    echo "  !! det: no 8/8 result line" >&2; return 1
  fi
  if [ "$h" = "e3b0c44298fc1c14" ]; then
    echo "  !! det: hash is sha256(\"\") -- nothing was generated" >&2; return 1
  fi
  if [ "$h" = "$a_det" ]; then
    echo "  det $h = h406's hash (REPRODUCED)"
  else
    echo "  det $h != h406's $a_det (MOVED -- name the cause before ranking)"
  fi
  echo "=== det attested (exit $st) ==="
  return 0
}

arm_ops() {
  local log="$OUT/h420_ops.${REV}.log"
  echo "=== ops (rev $REV) -> $log ==="
  identity
  cp ./test-backend-ops /tmp/test-backend-ops && chmod +x /tmp/test-backend-ops
  env /tmp/test-backend-ops test -b GAUDI0 -o MUL_MAT 2>&1 | tee "$log"
  local st=${PIPESTATUS[0]}
  attest "$log" || { echo "=== ops NOT ATTESTED ===" >&2; return 1; }
  identity >>"$log"
  if grep -qE '^[[:space:]]+[0-9]+/[0-9]+ tests passed' "$log" \
     && grep -qE '^2/2 backends passed' "$log"; then
    grep -E '^[[:space:]]+[0-9]+/[0-9]+ tests passed|^2/2 backends passed' "$log" | sed 's/^/  /'
    echo "  ops gate GREEN"
  else
    echo "  !! ops gate RED (see the tails: tests passed / backends passed)" >&2
    grep -nE 'tests passed|backends passed|FAIL|Error' "$log" | tail -10 >&2
    return 1
  fi
  echo "=== ops attested (exit $st) ==="
  return 0
}

case "${1:-}" in
  cheap)  arm_cheap ;;
  m27pp)  arm_m27pp ;;
  m27tg)  arm_m27tg ;;
  det)    arm_det ;;
  ops)    arm_ops ;;
  all)
    echo "!! 'all' loads the 27B three times in one container -- the plan forbids"
    echo "!! it (one 27B load per container). Run the arms as separate invocations."
    exit 2 ;;
  *) echo "usage: $0 cheap|m27pp|m27tg|det|ops" >&2; exit 2 ;;
esac
