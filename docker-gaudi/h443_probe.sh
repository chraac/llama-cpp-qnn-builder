#!/bin/bash
# h443 -- the regime trade `-nkvo 0` vs `-nkvo 1`, SEPARATED from the claims axis.
#
# WHY THIS DRIVER EXISTS
#   The quoted trade (27B `-nkvo 0` 68.58/9.35 h362 vs `-nkvo 1` 71.32/9.00 h406:
#   decode +3.9 %, prefill -4.0 %) compared `-nkvo 0` with the claims ON against
#   `-nkvo 1` with the claims OFF. Regime and claims are two axes; that
#   comparison confounds them. This matrix forces all four corners on ONE rev
#   (build_rev.txt = 2af5e2d14, shipped tree, no rebuild), so the regime delta is
#   readable with the claims held fixed.
#
# IDENTITY (verified before this file was written)
#   dev    h:/code/cpp/ml/llama.cpp @ 2af5e2d14, clean -- no source edit this lane
#   build  build_gaudi/ shipped tree; build_rev.txt = 2af5e2d14 (checked first)
#   card   chraac@192.168.1.115, HL-225, 95.2 GiB HBM
#
# CLAIMS AXIS
#   ON  = GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1
#   OFF = both assigned EMPTY (env_on("0") is ON, so "0" is NOT the off arm)
#
# MATRIX (27B Q4_0, -lm dio, -r 2, ONE load yields BOTH pp32 and tg16 rows)
#   1. -nkvo 1 claims OFF  pp32      5. -nkvo 0 claims OFF  pp32
#   2. -nkvo 1 claims OFF  tg16      6. -nkvo 0 claims OFF  tg16   <- falsifier
#   3. -nkvo 1 claims ON   pp32      7. -nkvo 0 claims ON   pp32
#   4. -nkvo 1 claims ON   tg16      8. -nkvo 0 claims ON   tg16
#
# REVERSED PAIRS (the h406/h441 convention): pass A runs the corners forward
# (1off,1on then 0off,0on); pass B runs the exact REVERSE (0on,0off then 1on,1off).
# Every cell is measured twice, once per pass, so a within-session drift cancels.
# 8 loads over 4 invocations = 2 x 27B loads each (the 14 GB host budget).
#
# PRE-REGISTERED FALSIFIER
#   If cell 6 (-nkvo 0, claims OFF, tg16) is NOT >= +2 % over cell 2
#   (-nkvo 1, claims OFF, tg16), the h362 trade is a CLAIMS artefact -> record
#   it and CLOSE the lane with the table. Do not re-tune.
#
# ARMS
#   A1  pass A, invocation 1 : nkvo1 off, nkvo1 on       (2 loads)
#   A2  pass A, invocation 2 : nkvo0 off, nkvo0 on       (2 loads)
#   B1  pass B, invocation 1 : nkvo0 on,  nkvo0 off      (2 loads, reversed)
#   B2  pass B, invocation 2 : nkvo1 on,  nkvo1 off      (2 loads, reversed)
#   sum no loads; reads the 8 logs, prints the table, deltas and the falsifier
#   1b_local  1B Q4_0, four corners, LAUNCH_TIMING+OP_TRACE (<=6 loads; localizer)
#   inst     27B instrumented pair (LAUNCH_TIMING+OP_TRACE+SCHED_DEBUG), arg on|off
#
# COUNTERS the localizer/inst read (both emitted by the shipped binary):
#   [gaudi-timing] --- host maps: N ranges, X MiB pinned ---   (LAUNCH_TIMING)
#   sched_reserve: graph (...) splits = PP / TG                 (SCHED_DEBUG=2)
#   [gaudi-hostmap] host ... -> va ...                          (OP_TRACE)
#
# A MOCK line voids a run. An abort (exit 134 at sched_reserve) leaves no table
# row and is reported as such, not as a timing.
#
# Usage: ./h443_probe.sh A1|A2|B1|B2|sum|1b_local|inst <on|off>
set -u
cd /mnt/build_gaudi || exit 1
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT"

M27=models/Qwen3.8-27B-q4.gguf
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
CLAIM="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1"
NOENV="GGML_GAUDI_CLAIM_EXTRA= GGML_GAUDI_CLAIM_DELTA="
INST="GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_OP_TRACE=1"

identity() {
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

cellval() { # $1 log, $2 test (pp32|tg16) -> "mean sd"; empty when no row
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

bench27() { # <regime 0|1> <claims on|off> <pass A|B> [extra env pairs...]
  local regime=$1 claims=$2 pass=$3; shift 3
  local -a e=()
  if [ "$claims" = on ]; then e=($CLAIM); else e=($NOENV); fi
  while [ "$#" -gt 0 ]; do e+=("$1"); shift; done
  local tag="m27_nkvo${regime}_${claims}_${pass}"
  local log="$OUT/h443_${tag}.${REV}.log"
  echo "=== $tag (rev $REV) -> $log ==="
  identity
  # one load: -p 32 -n 16 -> both the pp32 and the tg16 row
  env ${e[@]+"${e[@]}"} ./llama-bench -m "$M27" -p 32 -n 16 -ngl 99 \
      -nkvo "$regime" -r 2 -lm dio 2>&1 | tee "$log"
  local st=${PIPESTATUS[0]}
  attest "$log" || { echo "=== $tag NOT ATTESTED ===" >&2; return 1; }
  identity >>"$log"
  if ! grep -q '^| qwen35' "$log"; then
    echo "  !! $tag NO TABLE ROW (exit $st) -- abort/unsupported?" >&2
    grep -nE 'abort|Aborted|GGML_ASSERT|cannot run|not supported|error' "$log" | tail -6 >&2
    return 1
  fi
  echo "=== $tag attested (exit $st) ==="
  return 0
}

bench27v() { # <regime> <claims> <pass> -- SCHED_DEBUG=2 split census, -v
  local regime=$1 claims=$2 pass=$3
  local -a e=()
  if [ "$claims" = on ]; then e=($CLAIM); else e=($NOENV); fi
  e+=(GGML_SCHED_DEBUG=2)
  local tag="m27_nkvo${regime}_${claims}_${pass}"
  local log="$OUT/h443_${tag}.${REV}.log"
  echo "=== $tag (rev $REV, SCHED_DEBUG=2 -v) -> $log ==="
  identity
  env ${e[@]+"${e[@]}"} ./llama-bench -m "$M27" -p 32 -n 16 -ngl 99 \
      -nkvo "$regime" -r 2 -lm dio -v 2>&1 | tee "$log"
  local st=${PIPESTATUS[0]}
  attest "$log" || { echo "=== $tag NOT ATTESTED ===" >&2; return 1; }
  identity >>"$log"
  if ! grep -q '^| qwen35' "$log"; then
    echo "  !! $tag NO TABLE ROW (exit $st) -- abort/unsupported?" >&2
    return 1
  fi
  echo "=== $tag attested (exit $st) ==="
  return 0
}

bench1b() { # <regime> <claims> [extra env pairs...]
  local regime=$1 claims=$2; shift 2
  local -a e=()
  if [ "$claims" = on ]; then e=($CLAIM); else e=($NOENV); fi
  while [ "$#" -gt 0 ]; do e+=("$1"); shift; done
  local tag="1b_nkvo${regime}_${claims}"
  local log="$OUT/h443_${tag}.${REV}.log"
  echo "=== $tag (rev $REV) -> $log ==="
  identity
  env ${e[@]+"${e[@]}"} ./llama-bench -m "$M1" -p 32 -n 16 -ngl 99 \
      -nkvo "$regime" -r 2 -lm dio 2>&1 | tee "$log"
  local st=${PIPESTATUS[0]}
  attest "$log" || { echo "=== $tag NOT ATTESTED ===" >&2; return 1; }
  identity >>"$log"
  echo "=== $tag attested (exit $st) ==="
  return 0
}

arm_A1() { local rc=0; bench27 1 off A || rc=1; bench27 1 on A || rc=1; return $rc; }
arm_A2() { local rc=0; bench27 0 off A || rc=1; bench27 0 on A || rc=1; return $rc; }
arm_B1() { local rc=0; bench27 0 on B  || rc=1; bench27 0 off B || rc=1; return $rc; }
arm_B2() { local rc=0; bench27 1 on B  || rc=1; bench27 1 off B || rc=1; return $rc; }

getcell() { # <regime> <claims> <pass> <test> -> "mean sd" (empty when absent)
  local log="$OUT/h443_m27_nkvo$1_$2_$3.${REV}.log"
  [ -f "$log" ] || return 0
  cellval "$log" "$4"
}

comb() { # <mA> <sA> <mB> <sB> -> "mean sd"; empty if either pass is missing
  awk -v a="$1" -v sa="$2" -v b="$3" -v sb="$4" 'BEGIN{
    if (a=="" || b=="") { exit }
    m = (a + b) / 2
    s = sqrt((sa*sa + sb*sb) / 2)
    g = (a > b) ? (a - b) / 2 : (b - a) / 2
    if (s < g) s = g
    printf "%.2f %.2f", m, s
  }'
}

corner() { # <regime> <claims> <label> -> prints the pp32/tg16 row for one corner
  local r=$1 c=$2 lab=$3
  local pa sa pb sb mp sp
  read -r pa sa <<<"$(getcell "$r" "$c" A pp32)"
  read -r pb sb <<<"$(getcell "$r" "$c" B pp32)"
  local mp32 sp32 mtg stg mpp spp mtp stp
  read -r mpp spp <<<"$(comb "$pa" "${sa:-0}" "$pb" "${sb:-0}")"
  read -r pa sa <<<"$(getcell "$r" "$c" A tg16)"
  read -r pb sb <<<"$(getcell "$r" "$c" B tg16)"
  read -r mtg stg <<<"$(comb "$pa" "${sa:-0}" "$pb" "${sb:-0}")"
  if [ -z "${mpp:-}" ] && [ -z "${mtg:-}" ]; then
    printf "  %-22s | %-18s | %-18s | NO ROW (abort?)\n" "$lab" "-" "-"
  else
    printf "  %-22s | %8s ± %-7s | %8s ± %-7s\n" "$lab" "${mpp:--}" "${spp:--}" "${mtg:--}" "${stg:--}"
  fi
}

arm_sum() {
  echo "=== h443 8-cell table (rev $REV) ==="
  echo "  cell                   | pp32 mean ± sd     | tg16 mean ± sd"
  echo "  -----------------------+--------------------+-------------------"
  corner 1 off "nkvo1 claims OFF (2)"
  corner 1 on  "nkvo1 claims ON  (4)"
  corner 0 off "nkvo0 claims OFF (6)"
  corner 0 on  "nkvo0 claims ON  (8)"
  echo
  echo "=== pass A / pass B raw means (reversed pair) ==="
  for spec in "1 off nkvo1_off" "1 on nkvo1_on" "0 off nkvo0_off" "0 on nkvo0_on"; do
    set -- $spec
    printf "  %-10s pp32 A=%s B=%s | tg16 A=%s B=%s\n" "$3" \
      "$(getcell "$1" "$2" A pp32 | awk '{print $1}')" \
      "$(getcell "$1" "$2" B pp32 | awk '{print $1}')" \
      "$(getcell "$1" "$2" A tg16 | awk '{print $1}')" \
      "$(getcell "$1" "$2" B tg16 | awk '{print $1}')"
  done
  echo
  echo "=== deltas that matter (nkvo0 - nkvo1) ==="
  local a1 sa1 a0 sa0
  # decode, claims OFF  (cell 6 - cell 2) -> THE FALSIFIER
  read -r a1 sa1 <<<"$(comb "$(getcell 1 off A tg16 | awk '{print $1}')" "$(getcell 1 off A tg16 | awk '{print $2}')" "$(getcell 1 off B tg16 | awk '{print $1}')" "$(getcell 1 off B tg16 | awk '{print $2}')")"
  read -r a0 sa0 <<<"$(comb "$(getcell 0 off A tg16 | awk '{print $1}')" "$(getcell 0 off A tg16 | awk '{print $2}')" "$(getcell 0 off B tg16 | awk '{print $1}')" "$(getcell 0 off B tg16 | awk '{print $2}')")"
  delta "tg16 claims OFF" "$a1" "$sa1" "$a0" "$sa0"
  # decode, claims ON   (cell 8 - cell 4)
  read -r a1 sa1 <<<"$(comb "$(getcell 1 on A tg16 | awk '{print $1}')" "$(getcell 1 on A tg16 | awk '{print $2}')" "$(getcell 1 on B tg16 | awk '{print $1}')" "$(getcell 1 on B tg16 | awk '{print $2}')")"
  read -r a0 sa0 <<<"$(comb "$(getcell 0 on A tg16 | awk '{print $1}')" "$(getcell 0 on A tg16 | awk '{print $2}')" "$(getcell 0 on B tg16 | awk '{print $1}')" "$(getcell 0 on B tg16 | awk '{print $2}')")"
  delta "tg16 claims ON " "$a1" "$sa1" "$a0" "$sa0"
  # prefill, both claims settings
  read -r a1 sa1 <<<"$(comb "$(getcell 1 off A pp32 | awk '{print $1}')" "$(getcell 1 off A pp32 | awk '{print $2}')" "$(getcell 1 off B pp32 | awk '{print $1}')" "$(getcell 1 off B pp32 | awk '{print $2}')")"
  read -r a0 sa0 <<<"$(comb "$(getcell 0 off A pp32 | awk '{print $1}')" "$(getcell 0 off A pp32 | awk '{print $2}')" "$(getcell 0 off B pp32 | awk '{print $1}')" "$(getcell 0 off B pp32 | awk '{print $2}')")"
  delta "pp32 claims OFF" "$a1" "$sa1" "$a0" "$sa0"
  read -r a1 sa1 <<<"$(comb "$(getcell 1 on A pp32 | awk '{print $1}')" "$(getcell 1 on A pp32 | awk '{print $2}')" "$(getcell 1 on B pp32 | awk '{print $1}')" "$(getcell 1 on B pp32 | awk '{print $2}')")"
  read -r a0 sa0 <<<"$(comb "$(getcell 0 on A pp32 | awk '{print $1}')" "$(getcell 0 on A pp32 | awk '{print $2}')" "$(getcell 0 on B pp32 | awk '{print $1}')" "$(getcell 0 on B pp32 | awk '{print $2}')")"
  delta "pp32 claims ON " "$a1" "$sa1" "$a0" "$sa0"
  echo
  # falsifier, recomputed from the two combined means with claims OFF, tg16
  read -r a1 _ <<<"$(comb "$(getcell 1 off A tg16 | awk '{print $1}')" 0 "$(getcell 1 off B tg16 | awk '{print $1}')" 0)"
  read -r a0 _ <<<"$(comb "$(getcell 0 off A tg16 | awk '{print $1}')" 0 "$(getcell 0 off B tg16 | awk '{print $1}')" 0)"
  if [ -n "${a1:-}" ] && [ -n "${a0:-}" ]; then
    awk -v c2="$a1" -v c6="$a0" 'BEGIN{
      p = (c6 - c2) / c2 * 100
      verdict = (p >= 2.0) ? "PASS" : "FAIL"
      printf "  FALSIFIER: cell6/cell2 tg16 claims OFF = %+6.2f %%  -> %s (bar +2 %%)\n", p, verdict
    }'
  else
    echo "  FALSIFIER: NOT EVALUABLE (a claims-OFF corner has no row)"
  fi
}

delta() { # <label> <m1> <s1> <m0> <s0>  -> regime delta 0-1
  awk -v l="$1" -v m1="$2" -v s1="$3" -v m0="$4" -v s0="$5" 'BEGIN{
    if (m1=="" || m0=="") { printf "  %-16s no row on one side\n", l; exit }
    p = (m0 - m1) / m1 * 100
    ci = (s1 + s0) / m1 * 100
    printf "  %-16s nkvo1 %8.2f -> nkvo0 %8.2f   %+6.2f %%  (±%.2f pp, %s)\n", \
           l, m1, m0, p, ci, ((p-ci>0)||(p+ci<0)) ? "DISJOINT" : "overlap"
  }'
}

arm_1b_local() {
  echo "=== 1B localizer: four corners with LAUNCH_TIMING + OP_TRACE (rev $REV) ==="
  local rc=0
  bench1b 1 off $INST || rc=1
  bench1b 1 on  $INST || rc=1
  bench1b 0 off $INST || rc=1
  bench1b 0 on  $INST || rc=1
  echo "--- localizer counters (host maps / hostmap lines / split census) ---"
  for spec in "1 off" "1 on" "0 off" "0 on"; do
    set -- $spec
    local log="$OUT/h443_1b_nkvo$1_$2.${REV}.log"
    local hm lines
    hm=$(grep -o 'host maps: [0-9]* ranges, [0-9.]* MiB pinned' "$log" | tail -1)
    lines=$(grep -c '\[gaudi-hostmap\]' "$log")
    printf "  nkvo%s %-3s | %s | hostmap lines %s\n" "$1" "$2" "${hm:-no host-maps line}" "$lines"
  done
  return $rc
}

arm_sched() {
  # the claims axis at -nkvo 1 (the arm that moves): split census ON vs OFF.
  # Two 27B loads, SCHED_DEBUG=2 + -v in the same invocation (the h205 convention).
  local rc=0
  bench27v 1 on S || rc=1
  bench27v 1 off S || rc=1
  echo "--- claims-axis counters at -nkvo 1 (splits / host maps) ---"
  for c in on off; do
    local log="$OUT/h443_m27_nkvo1_${c}_S.${REV}.log"
    printf "  nkvo1 claims %-3s | %s | %s\n" "$c" \
      "$(grep -o 'splits = [0-9]* / [0-9]*' "$log" | head -1)" \
      "$(grep -o 'host maps: [0-9]* ranges, [0-9.]* MiB pinned' "$log" | tail -1)"
  done
  return $rc
}

arm_sched0() {
  # the same claims (ON) at -nkvo 0: the regime's split census (1 load)
  local rc=0
  bench27v 0 on S0 || rc=1
  local log="$OUT/h443_m27_nkvo0_on_S0.${REV}.log"
  printf "  nkvo0 claims on  | %s\n" "$(grep -o 'splits = [0-9]* / [0-9]*' "$log" | head -1)"
  return $rc
}

arm_inst() { # <on|off> -> 2 instrumented 27B loads (nkvo1 then nkvo0)  local claims=${1:-on}
  local rc=0
  bench27 1 "$claims" I $INST || rc=1
  bench27 0 "$claims" I $INST || rc=1
  echo "--- 27B instrumented counters ---"
  for r in 1 0; do
    local log="$OUT/h443_m27_nkvo${r}_${claims}_I.${REV}.log"
    printf "  nkvo%s %-3s | %s | %s\n" "$r" "$claims" \
      "$(grep -o 'host maps: [0-9]* ranges, [0-9.]* MiB pinned' "$log" | tail -1)" \
      "$(grep -o 'splits = [0-9]* / [0-9]*' "$log" | head -1)"
  done
  return $rc
}

case "${1:-}" in
  A1) arm_A1 ;;
  A2) arm_A2 ;;
  B1) arm_B1 ;;
  B2) arm_B2 ;;
  sum) arm_sum ;;
  1b_local) arm_1b_local ;;
  sched) arm_sched ;;
  sched0) arm_sched0 ;;
  inst) shift; arm_inst "${1:-on}" ;;
  *)
    echo "usage: $0 A1|A2|B1|B2|sum|1b_local|sched|sched0|inst <on|off>" >&2
    echo "  run A1,A2 (pass A) then B1,B2 (pass B) as SEPARATE invocations (2 x 27B loads each)" >&2
    exit 2 ;;
esac
