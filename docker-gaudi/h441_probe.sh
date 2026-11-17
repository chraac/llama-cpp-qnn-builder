#!/bin/bash
# h441 -- re-measure the ten h406 anchor cells at the round's tip (extends h420).
#
# PREMISE (verified before this file was written, see the identity block):
#   dev    h:/code/cpp/ml/llama.cpp @ 2af5e2d14 -- `git rev-list --count
#          2af5e2d14..HEAD` is 0, so the anchor rev IS the dev tip. No dev source
#          edit shipped this round.
#   build  build_gaudi/build_rev.txt = 2af5e2d14 (the shipped tree; NOT rebuilt
#          for this lane). Same source tip as h406, so this is a reproducibility
#          control: a cell that moves has no commit to blame and is residual.
#
# MATRIX (claims ON = GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1,
#         -nkvo 0 unless noted, -lm dio):
#   1B Q8_0    pp32 883.12+-30.25   tg16 109.10+-0.10
#   1B Q4_0    pp32 870.01+-6.07    tg16 109.87+-0.46
#   1B Q4_K_M  pp32 785.03+-3.59    tg16 103.90+-0.89
#   3B Q4_0    pp32 410.19+-6.44    tg16  50.72+-0.07
#   27B -nkvo1 pp32  71.32+-0.94    tg16   9.00+-0.04   (SHIPPED regime)
#   27B -nkvo0 also measured (CLAIMED regime; not a h406 cell, the A/B)
#   determinism 8/8 333327a212256170; MUL_MAT 532/532, 2/2 backends.
#
# ARMS:
#   ops    MUL_MAT correctness gate, model-free (run this FIRST, before any load)
#   cheap  1B Q8_0/Q4_0/Q4_K_M + 3B Q4_0, each pp32 AND tg16 in one llama-bench
#          load (-r 3, -nkvo 0, claims on). Two passes: A in forward order, B in
#          REVERSE order -> every cell is a reversed pair; BOTH means reported.
#   m27pp  27B pp32 (-r 2): SHIPPED -nkvo1 first, then CLAIMED -nkvo0. 2 loads.
#   m27tg  27B tg16 (-r 3): CLAIMED -nkvo0 first, then SHIPPED -nkvo1. 2 loads.
#          Across m27pp/m27tg the two regimes are measured in both orders (the
#          27B reversed pair). 4 x 27B loads total, <= 2 per invocation.
#   det    p1_race.sh 8 runs x 64 tok on the 27B, -c 512; one non-empty hash.
#
# One 27B load per container is the safe rule (14 GB host, 14.63 GiB model); the
# plan allows 2. Never run m27pp and m27tg in one invocation (4 loads). 'all'
# refuses for that reason.
# Regime trap: -nkvo 1 is the shipped regime and the only one quoted for the
# shipped path; the claims need -nkvo 0. Never cross them.
# A MOCK line voids a run; the determinism hash must not be sha256("") (e3b0c44).
#
# Usage:  ./h441_probe.sh ops|cheap|m27pp|m27tg|det
set -u
cd /mnt/build_gaudi || exit 1
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT"

M1Q8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1Q4=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
M1KM=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
M3=models/meta-llama_Meta-Llama-3.2-3B-Instruct-Q4_0.gguf
M27=models/Qwen3.8-27B-q4.gguf
CLAIM="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1"
# an EMPTY assignment is the off arm (env_on() treats "0" as ON)
NOENV="GGML_GAUDI_CLAIM_EXTRA= GGML_GAUDI_CLAIM_DELTA="

# --- h406 anchors (the diff target) -----------------------------------------
a_1bq8_pp=883.12; a_1bq8_pp_sd=30.25
a_1bq8_tg=109.10; a_1bq8_tg_sd=0.10
a_1bq4_pp=870.01; a_1bq4_pp_sd=6.07
a_1bq4_tg=109.87; a_1bq4_tg_sd=0.46
a_1bkm_pp=785.03; a_1bkm_pp_sd=3.59
a_1bkm_tg=103.90; a_1bkm_tg_sd=0.89
a_3b_pp=410.19;   a_3b_pp_sd=6.44
a_3b_tg=50.72;    a_3b_tg_sd=0.07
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

cellval() { # $1 log, $2 test (pp32|tg16) -> "mean sd"; handles multi-row logs
  awk -F'|' -v want="$2" '
    /^\|/ && /±/ {
      n = 0; delete f
      for (i = 1; i <= NF; i++) {
        gsub(/^[ \t]+|[ \t]+$/, "", $i)
        if ($i != "") f[++n] = $i
      }
      # f[n] = t/s, f[n-1] = test
      if (f[n-1] == want) {
        v = f[n]; gsub(/±/, " ", v)
        if (split(v, a, /[ \t]+/) >= 2) { print a[1], a[2]; exit }
      }
    }' "$1"
}

cmpcell() { # <label> <test> <mean> <sd> <anchor> <anchor_sd>
  local l=$1 t=$2 m=$3 d=$4 a=$5 s=$6
  awk -v l="$l" -v t="$t" -v m="$m" -v d="$d" -v a="$a" -v s="$s" '
    function ad(x) { return x < 0 ? -x : x }
    BEGIN {
      pct = (m - a) / a * 100
      hi = (m + d) - (a - s); lo = (a + s) - (m - d)
      disp = (hi < 0 || lo < 0) ? "DISJOINT" : "overlap"
      inside = (ad(m - a) <= s) ? "inside" : "outside"
      printf "  %-14s %-5s now %8.2f ± %-6.2f  h406 %8.2f ± %-6.2f  delta %+7.2f %%  %s (%s prior CI)\n", \
             l, t, m, d, a, s, pct, disp, inside
    }'
}

bench() { # <tag> <env...> -- <bench args...>
  local tag=$1; shift
  local -a e=()
  while [ "$1" != "--" ]; do e+=("$1"); shift; done
  shift
  local log="$OUT/h441_${tag}.${REV}.log"
  echo "=== $tag (rev $REV) -> $log ==="
  identity
  env ${e[@]+"${e[@]}"} ./llama-bench "$@" 2>&1 | tee "$log"
  local st=${PIPESTATUS[0]}
  attest "$log" || { echo "=== $tag NOT ATTESTED ===" >&2; return 1; }
  identity >>"$log"   # the cell log must carry its own binary identity
  grep -E '^build:' "$log" | sed 's/^/  /'
  echo "=== $tag attested (exit $st) ==="
  return $st
}

# cheap_pair <label> <test> <anchor> <anchor_sd> <tagA> <tagB>
cheap_pair() {
  local label=$1 test=$2 anc=$3 asd=$4 ta=$5 tb=$6 la lb ma sa mb sb
  la="$OUT/h441_${ta}.${REV}.log"; lb="$OUT/h441_${tb}.${REV}.log"
  read -r ma sa <<<"$(cellval "$la" "$test")"
  read -r mb sb <<<"$(cellval "$lb" "$test")"
  [ -n "${ma:-}" ] || { echo "  !! NO ROW A ($label $test)" >&2; return 1; }
  [ -n "${mb:-}" ] || { echo "  !! NO ROW B ($label $test)" >&2; return 1; }
  cmpcell "$label A" "$test" "$ma" "$sa" "$anc" "$asd"
  cmpcell "$label B" "$test" "$mb" "$sb" "$anc" "$asd"
}

arm_cheap() {
  # one llama-bench load per model runs BOTH pp32 and tg16; -r 3, claims on.
  local rc=0
  # pass A: forward model order
  bench cheapA_q8 $CLAIM -- -m "$M1Q8" -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio || rc=1
  bench cheapA_q4 $CLAIM -- -m "$M1Q4" -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio || rc=1
  bench cheapA_km $CLAIM -- -m "$M1KM" -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio || rc=1
  bench cheapA_3b $CLAIM -- -m "$M3"   -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio || rc=1
  # pass B: REVERSE model order (the reversed pair for every cell)
  bench cheapB_3b $CLAIM -- -m "$M3"   -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio || rc=1
  bench cheapB_km $CLAIM -- -m "$M1KM" -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio || rc=1
  bench cheapB_q4 $CLAIM -- -m "$M1Q4" -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio || rc=1
  bench cheapB_q8 $CLAIM -- -m "$M1Q8" -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio || rc=1
  echo "--- cheap summary (A = forward order, B = reverse order) ---"
  cheap_pair "1B Q8_0"   pp32 "$a_1bq8_pp" "$a_1bq8_pp_sd" cheapA_q8 cheapB_q8 || rc=1
  cheap_pair "1B Q8_0"   tg16 "$a_1bq8_tg" "$a_1bq8_tg_sd" cheapA_q8 cheapB_q8 || rc=1
  cheap_pair "1B Q4_0"   pp32 "$a_1bq4_pp" "$a_1bq4_pp_sd" cheapA_q4 cheapB_q4 || rc=1
  cheap_pair "1B Q4_0"   tg16 "$a_1bq4_tg" "$a_1bq4_tg_sd" cheapA_q4 cheapB_q4 || rc=1
  cheap_pair "1B Q4_K_M" pp32 "$a_1bkm_pp" "$a_1bkm_pp_sd" cheapA_km cheapB_km || rc=1
  cheap_pair "1B Q4_K_M" tg16 "$a_1bkm_tg" "$a_1bkm_tg_sd" cheapA_km cheapB_km || rc=1
  cheap_pair "3B Q4_0"   pp32 "$a_3b_pp"   "$a_3b_pp_sd"   cheapA_3b cheapB_3b || rc=1
  cheap_pair "3B Q4_0"   tg16 "$a_3b_tg"   "$a_3b_tg_sd"   cheapA_3b cheapB_3b || rc=1
  return $rc
}

arm_m27pp() {
  # two 27B loads, SHIPPED regime first then CLAIMED (the pp32 half of the pair)
  local rc=0
  bench m27pp_nkvo1 $NOENV -- -m "$M27" -p 32 -n 0 -ngl 99 -nkvo 1 -r 2 -lm dio || rc=1
  bench m27pp_nkvo0 $CLAIM -- -m "$M27" -p 32 -n 0 -ngl 99 -nkvo 0 -r 2 -lm dio || rc=1
  echo "--- 27B pp32 summary ---"
  local m1 s1 m0 s0
  read -r m1 s1 <<<"$(cellval "$OUT/h441_m27pp_nkvo1.${REV}.log" pp32)"
  read -r m0 s0 <<<"$(cellval "$OUT/h441_m27pp_nkvo0.${REV}.log" pp32)"
  [ -n "${m1:-}" ] && cmpcell "27B nkvo1" pp32 "$m1" "$s1" "$a_27b_pp" "$a_27b_pp_sd" || rc=1
  [ -n "${m0:-}" ] && cmpcell "27B nkvo0" pp32 "$m0" "$s0" "$a_27b_pp" "$a_27b_pp_sd" || rc=1
  return $rc
}

arm_m27tg() {
  # two 27B loads, CLAIMED regime first then SHIPPED (the tg16 half, reversed)
  local rc=0
  bench m27tg_nkvo0 $CLAIM -- -m "$M27" -p 0 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio || rc=1
  bench m27tg_nkvo1 $NOENV -- -m "$M27" -p 0 -n 16 -ngl 99 -nkvo 1 -r 3 -lm dio || rc=1
  echo "--- 27B tg16 summary ---"
  local m1 s1 m0 s0
  read -r m1 s1 <<<"$(cellval "$OUT/h441_m27tg_nkvo1.${REV}.log" tg16)"
  read -r m0 s0 <<<"$(cellval "$OUT/h441_m27tg_nkvo0.${REV}.log" tg16)"
  [ -n "${m1:-}" ] && cmpcell "27B nkvo1" tg16 "$m1" "$s1" "$a_27b_tg" "$a_27b_tg_sd" || rc=1
  [ -n "${m0:-}" ] && cmpcell "27B nkvo0" tg16 "$m0" "$s0" "$a_27b_tg" "$a_27b_tg_sd" || rc=1
  return $rc
}

arm_det() {
  local log="$OUT/h441_det.${REV}.log" h
  echo "=== det (rev $REV) -> $log ==="
  identity
  env P1_MODEL="$M27" P1_RUNS=8 P1_TOK=64 ./p1_race.sh -c 512 2>&1 | tee "$log"
  local st=${PIPESTATUS[0]}
  # NOTE: p1_race.sh IS the device gate here -- it attests every run's raw
  # llama-cli log and refuses empty text, so it prints "determinism: OK" only
  # after 8 attested runs. The tee'd log holds p1_race's stdout, which never
  # contains the launcher line: an outer attest() on it is a guaranteed false
  # negative. Gate on p1_race's own verdict instead.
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
    echo "  det $h != h406's $a_det (MOVED -- residual unless a commit names it)"
  fi
  echo "=== det attested (exit $st) ==="
  return 0
}

arm_ops() {
  local log="$OUT/h441_ops.${REV}.log"
  echo "=== ops (rev $REV) -> $log ==="
  identity
  cp ./test-backend-ops /tmp/test-backend-ops && chmod +x /tmp/test-backend-ops
  env /tmp/test-backend-ops test -b GAUDI0 -o MUL_MAT 2>&1 | tee "$log"
  local st=${PIPESTATUS[0]}
  attest "$log" || { echo "=== ops NOT ATTESTED ===" >&2; return 1; }
  identity >>"$log"
  if grep -qE '^[[:space:]]+532/532 tests passed' "$log" \
     && grep -qE '^2/2 backends passed' "$log"; then
    grep -E '^[[:space:]]+532/532 tests passed|^2/2 backends passed' "$log" | sed 's/^/  /'
    echo "  ops gate GREEN: MUL_MAT 532/532, 2/2 backends"
  else
    echo "  !! ops gate RED (see the tails: tests passed / backends passed)" >&2
    grep -nE 'tests passed|backends passed|FAIL|Error' "$log" | tail -10 >&2
    return 1
  fi
  echo "=== ops attested (exit $st) ==="
  return 0
}

case "${1:-}" in
  ops)    arm_ops ;;
  cheap)  arm_cheap ;;
  m27pp)  arm_m27pp ;;
  m27tg)  arm_m27tg ;;
  det)    arm_det ;;
  all)
    echo "!! 'all' loads the 27B four times in one container -- the plan allows"
    echo "!! at most 2 per invocation. Run ops, cheap, m27pp, m27tg, det apart."
    exit 2 ;;
  *) echo "usage: $0 ops|cheap|m27pp|m27tg|det" >&2; exit 2 ;;
esac
