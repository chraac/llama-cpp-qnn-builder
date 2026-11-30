#!/bin/bash
# h443b -- RE-TEST of the one cell h443 left open: `-nkvo 0` + claims ON against
# the shipped `-nkvo 1` + claims OFF. h443 recorded decode +7.5 % / prefill
# -2.45 %; h448 at an earlier rev recorded +4.98 % / -5.53 %. The DECODE half is
# solid in both; the PREFILL half disagrees with itself by 3 points, and in h443
# the shipped pp32 cell itself read 72.90 +- 1.32 on one arm and 70.29 +- 1.55 on
# another -- a 3.6 % spread on a cell whose CI claims 1.8 %. pp32 is one 32-token
# step: the wrong ruler for a 2-5 % prefill effect.
#
# WHAT THIS FIXES (h443 could not)
#   1. THREE prefill sizes per load (-p 32,128,512). pp512 is the regime the
#      server actually runs; pp32 is a launch-dominated toy.
#   2. FIVE repetitions (-r 5) instead of two, so the sd is real.
#   3. The full 4-corner matrix is kept (the toll model needs the intermediate
#      corners: state-crossing cost = nkvo1/ON and nkvo0/OFF).
#   4. A greedy-text gate between shipped and candidate at the same rev, so a
#      faster RECIPE cannot also be a wrong one.
#   5. A state-placement witness: the CPU-vs-GAUDI0 KV/RS buffer lines, so the
#      run proves the flag actually moved the state (h1039: nkvo0 logs ZERO
#      CPU KV/RS lines; -nkvo 1 logs CPU KV 16 MiB + CPU RS 149.62 MiB).
#
# WHY THE PREFILL SIGN SHOULD FLIP, AND WHAT WOULD MAKE IT (the open question)
#   The claim predicate for GATED_DELTA_NET accepts any nt
#   (ggml-gaudi.cpp:2377) but the ONLY fused body is decode-shaped:
#   `if (nt != 1) return false;` (gaudi-ops.cpp:2494). So at decode nkvo0+claims
#   pays no toll at all; at prefill it pays the device GENERIC delta body and
#   collects nothing. h401's gate-lifted check was bit-exact at nt = 1, 7, 42 and
#   broken only at nt = 2, 4 -- the prefill ubatch (32, 512) was never tested.
#   PHASE 2 (not this script; needs a build + a bring-up rung): lift the gate for
#   nt >= 8, sweep exactness at 8/16/32/512, then re-run THIS matrix. If nt = 32
#   is exact, the prefill toll disappears and the recipe becomes a default.
#
# IDENTITY
#   dev    h:/code/cpp/ml/llama.cpp, clean -- NO source edit this lane
#   build  build_gaudi/ shipped tree; build_rev.txt is echoed and must match the
#          rev the caller intends. Do NOT rebuild for this script.
#   card   the shared Gaudi2; check the slot is yours BEFORE running.
#
# CLAIMS AXIS (h443 convention -- env_on("0") is ON, so "0" is NOT the off arm)
#   ON  = GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1
#   OFF = both assigned EMPTY
#
# MATRIX: 27B Q4_0, -lm dio, -p 32,128,512 -n 16 -r 5
#   corner             tag
#   nkvo1 claims OFF   shipped      (the baseline every delta is against)
#   nkvo1 claims ON    host-state   (device delta, host state -> crossing)
#   nkvo0 claims OFF   dev-state    (CPU delta, HBM state -> crossing)
#   nkvo0 claims ON    candidate    (no crossing, generic device delta)
#
# REVERSED PAIRS: pass A runs nkvo1 first, pass B runs nkvo0 first, and every
# cell is measured once per pass, so a within-session drift cancels.
#   2 loads per invocation (the 14 GB host budget holds two 27B loads).
#
# PRE-REGISTERED VERDICT (decided BEFORE the run; do not re-tune afterwards)
#   decode   tg16 : candidate / shipped  >= +3.0 %        (h443 +6.0, h448 +4.98)
#   prefill  pp512: candidate / shipped  >= -1.0 %        <-- THE OPEN AXIS
#   text          : candidate greedy 32 tokens == shipped, 2/2
#   SHIP-ELIGIBLE only if all three hold on ONE rev in ONE container.
#   prefill < -2.0 %  -> PREFILL-REGRESSION CONFIRMED: it stays a documented
#                        per-workload recipe (h448/h454/h467 verdict stands).
#   prefill in [-2,-1]% and pp128/pp512 disagree in sign -> INDETERMINATE,
#                        quote the three sizes separately and do not ship.
#   Any MOCK line, missing device attestation, or absent table row voids the run.
#
# Usage: ./h443b_regime_retest.sh precheck|A1|A2|B1|B2|sum|text|witness
#
# RUN CONDITION (h1132/h1142 rule): the 27B A/B needs the card to ITSELF and the
# host at load(1m) < 1.0. Each timing log records its own load(1m) header line,
# so an arm taken under load can be quarantined afterwards instead of quoted.
set -u
# BUILD_DIR is overridable only so `sum`/`text` logic can be dry-run off-card
# against saved logs; on the card it is always /mnt/build_gaudi.
cd "${BUILD_DIR:-/mnt/build_gaudi}" || exit 1
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT"

M27=models/Qwen3.8-27B-q4.gguf
CLAIM="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1"
NOENV="GGML_GAUDI_CLAIM_EXTRA= GGML_GAUDI_CLAIM_DELTA="
SIZES="32,128,512"

identity() {
  echo "=== identity (rev $REV) ==="
  echo "  build_rev.txt : $REV"
  md5sum ./llama-bench ./llama-cli 2>/dev/null | sed 's/^/  /'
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

cellval() { # $1 log, $2 test (pp32|pp128|pp512|tg16) -> "mean sd"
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

arm_precheck() { # the h1132/h1142 rule: a timing row taken under host load is not quotable
  echo "=== h443b preconditions (rev $REV) ==="
  identity
  local l1
  read -r l1 _ _ < /proc/loadavg
  echo "  load(1m) = $l1"
  awk -v l="$l1" 'BEGIN{
    if (l+0 >= 1.0)
      print "  REFUSE: load(1m) >= 1.0 -- h1132 read Q8/Q4 opposite moves under load; a row taken now is not quotable"
    else
      print "  OK: load(1m) < 1.0"
  }'
  echo "  other llama processes (the 27B A/B needs the card to itself):"
  if pgrep -a llama >/dev/null 2>&1; then pgrep -a llama | sed 's/^/    /'; else echo "    none"; fi
}

bench27() { # <regime 0|1> <claims on|off> <pass A|B>
  local regime=$1 claims=$2 pass=$3
  local -a e=()
  if [ "$claims" = on ]; then e=($CLAIM); else e=($NOENV); fi
  local tag="m27_nkvo${regime}_${claims}_${pass}"
  local log="$OUT/h443b_${tag}.${REV}.log"
  echo "=== $tag (rev $REV) -> $log ==="
  identity
  # the row carries its own precondition: load(1m) at run time (h1132)
  { echo "# h443b_arm $tag rev $REV"; echo "# load(1m) $(awk '{print $1}' /proc/loadavg)";
    echo "# $(date -u +%FT%TZ)"; } > "$log"
  # ONE load yields pp32, pp128, pp512 and tg16 rows.
  env ${e[@]+"${e[@]}"} ./llama-bench -m "$M27" -p "$SIZES" -n 16 -ngl 99 \
      -nkvo "$regime" -r 5 -lm dio 2>&1 | tee -a "$log"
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

# --- arms: 2 loads per invocation, reversed order between passes -------------
arm_A1() { local rc=0; bench27 1 off A || rc=1; bench27 0 on  A || rc=1; return $rc; }
arm_A2() { local rc=0; bench27 1 on  A || rc=1; bench27 0 off A || rc=1; return $rc; }
arm_B1() { local rc=0; bench27 0 off B || rc=1; bench27 1 on  B || rc=1; return $rc; }
arm_B2() { local rc=0; bench27 0 on  B || rc=1; bench27 1 off B || rc=1; return $rc; }

getcell() { # <regime> <claims> <pass> <test> -> "mean sd"
  local log="$OUT/h443b_m27_nkvo$1_$2_$3.${REV}.log"
  [ -f "$log" ] || return 0
  cellval "$log" "$4"
}

comb() { # <mA> <sA> <mB> <sB> -> "mean sd" over the two passes
  awk -v a="$1" -v sa="$2" -v b="$3" -v sb="$4" 'BEGIN{
    if (a=="" || b=="") { exit }
    m = (a + b) / 2
    s = sqrt((sa*sa + sb*sb) / 2)
    g = (a > b) ? (a - b) / 2 : (b - a) / 2
    if (s < g) s = g
    printf "%.2f %.2f", m, s
  }'
}

corner() { # <regime> <claims> <label>
  local r=$1 c=$2 lab=$3
  printf "  %-29s" "$lab"
  local t
  for t in pp32 pp128 pp512 tg16; do
    local pa sa pb sb
    read -r pa sa <<<"$(getcell "$r" "$c" A "$t")"
    read -r pb sb <<<"$(getcell "$r" "$c" B "$t")"
    local m s
    read -r m s <<<"$(comb "$pa" "${sa:-0}" "$pb" "${sb:-0}")"
    printf " | %10s" "${m:--}"
  done
  printf "\n"
}

delta() { # <test> <shipped-regime> <cand-regime> -- same claims setting
  local t=$1
  local pa sa pb sb pc sc pd sd
  read -r pa sa <<<"$(getcell 1 off A "$t")"; read -r pb sb <<<"$(getcell 1 off B "$t")"
  read -r pc sc <<<"$(getcell 0 on  A "$t")"; read -r pd sd <<<"$(getcell 0 on  B "$t")"
  local m1 s1 m0 s0
  read -r m1 s1 <<<"$(comb "$pa" "${sa:-0}" "$pb" "${sb:-0}")"
  read -r m0 s0 <<<"$(comb "$pc" "${sc:-0}" "$pd" "${sd:-0}")"
  awk -v t="$t" -v m1="$m1" -v s1="$s1" -v m0="$m0" -v s0="$s0" 'BEGIN{
    if (m1=="" || m0=="") { printf "  %-6s no row on one side\n", t; exit }
    p = (m0 - m1) / m1 * 100
    ci = (s1 + s0) / m1 * 100
    printf "  %-6s shipped %9.2f -> candidate %9.2f   %+7.2f %%  (±%.2f pp)\n", t, m1, m0, p, ci
  }'
}

pct() { # <expr-ok?> -- prints PASS/FAIL for one guard
  awk -v p="$1" -v bar="$2" 'BEGIN{ printf "%s (bar %+.1f %%)", (p >= bar) ? "PASS" : "FAIL", bar }'
}

arm_sum() {
  echo
  echo "=== h443b 4-corner table (rev $REV, -p $SIZES -n 16 -r 5) ==="
  echo "  corner                        |      pp32 |     pp128 |     pp512 |      tg16"
  echo "  ------------------------------+-----------+-----------+-----------+----------"
  corner 1 off "nkvo1 claims OFF (shipped)"
  corner 1 on  "nkvo1 claims ON"
  corner 0 off "nkvo0 claims OFF"
  corner 0 on  "nkvo0 claims ON (candidate)"
  echo
  echo "=== candidate - shipped, per test ==="
  delta tg16
  delta pp32
  delta pp128
  delta pp512
  echo

  local m1 m0 p_dec p_pf
  m1=$(comb "$(getcell 1 off A tg16 | awk '{print $1}')" 0 "$(getcell 1 off B tg16 | awk '{print $1}')" 0 | awk '{print $1}')
  m0=$(comb "$(getcell 0 on  A tg16 | awk '{print $1}')" 0 "$(getcell 0 on  B tg16 | awk '{print $1}')" 0 | awk '{print $1}')
  p_dec=$(awk -v a="$m1" -v b="$m0" 'BEGIN{ print (a==""||b=="") ? "" : (b-a)/a*100 }')
  m1=$(comb "$(getcell 1 off A pp512 | awk '{print $1}')" 0 "$(getcell 1 off B pp512 | awk '{print $1}')" 0 | awk '{print $1}')
  m0=$(comb "$(getcell 0 on  A pp512 | awk '{print $1}')" 0 "$(getcell 0 on  B pp512 | awk '{print $1}')" 0 | awk '{print $1}')
  p_pf=$(awk -v a="$m1" -v b="$m0" 'BEGIN{ print (a==""||b=="") ? "" : (b-a)/a*100 }')
  echo "=== PRE-REGISTERED VERDICT ==="
  if [ -z "${p_dec:-}" ] || [ -z "${p_pf:-}" ]; then
    echo "  NOT EVALUABLE -- a corner has no row on one side"
    return
  fi
  printf "  decode  tg16  %+7.2f %% -> %s\n" "$p_dec" "$(pct "$p_dec" 3.0)"
  printf "  prefill pp512 %+7.2f %% -> %s\n" "$p_pf"  "$(pct "$p_pf" -1.0)"
  awk -v d="$p_dec" -v p="$p_pf" 'BEGIN{
    if (d >= 3.0 && p >= -1.0)
      print "  ==> SHIP-ELIGIBLE (pending the text gate)"
    else if (p < -2.0)
      print "  ==> PREFILL-REGRESSION CONFIRMED -- per-workload recipe, do not ship"
    else
      print "  ==> NOT A SHIP -- quote the three prefill sizes separately"
  }'
}

arm_copies() { # is the device-delta loss COMPUTE or TRANSFER? count the bytes both ways.
  # The launcher prints one `[gaudi-copy] <tag>: d2h +N B, h2d +M B` per graph entry
  # whose interval moved bytes (gaudi-timing.h:196), i.e. the per-gap reading of the
  # copy counters; a token's volume is the sum over its graphs. Same prompt/gen as
  # h1038's recipe (-p 0 -n 64 -r 1), so the two regimes are comparable.
  echo "=== h443b copy census, per decode token (rev $REV) ==="
  identity
  local spec r c log ntok
  ntok=64
  printf "  %-18s | %8s | %11s | %11s | %9s | %9s\n" "corner" "gaps w/ cp" "d2h/token" "h2d/token" "d2h MB" "h2d MB"
  for spec in "1 off" "0 on"; do
    set -- $spec; r=$1; c=$2
    local -a e=()
    if [ "$c" = on ]; then e=($CLAIM); else e=($NOENV); fi
    log="$OUT/h443b_copies_nkvo${r}_${c}.${REV}.log"
    env ${e[@]+"${e[@]}"} GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M27" \
        -p 0 -n "$ntok" -ngl 99 -nkvo "$r" -r 1 -lm dio > "$log" 2>&1
    attest "$log" || { echo "  !! nkvo$r claims $c NOT ATTESTED" >&2; continue; }
    awk -v t="$ntok" -v lab="nkvo$r claims $c" '
      /\[gaudi-copy\]/ {
        # "[gaudi-copy] tag: d2h +N B, h2d +M B"
        d += substr($4, 2) + 0; h += substr($7, 2) + 0; n++
      }
      END {
        if (n == 0) { printf "  %-18s | no [gaudi-copy] lines -- counters off?\n", lab; exit }
        printf "  %-18s | %8.2f | %9.0f B | %9.0f B | %9.3f | %9.3f\n",
               lab, n / t, d / t, h / t, d / 1048576, h / 1048576
      }' "$log"
  done
  echo "  (gaps/token is the copy-line count / $ntok; the first line of a run seeds silently)"
}

# --- gates -------------------------------------------------------------------
arm_marginal() { # two-point slope: d2h bytes per DECODE TOKEN, load cancelled.
  # `-n 2` vs `-n 32` from the same binary: the one-time cost (lazy repack, first
  # graph) is the intercept, so (total32 - total2)/30 is the steady per-token
  # transfer. This is the number the "is it compute or transfer" question needs;
  # the raw totals in `copies` are dominated by the intercept.
  echo "=== h443b marginal transfer per decode token (rev $REV) ==="
  identity
  local spec r c
  for spec in "1 off" "0 on"; do
    set -- $spec; r=$1; c=$2
    local -a e=()
    if [ "$c" = on ]; then e=($CLAIM); else e=($NOENV); fi
    local t2="" t32=""
    local n
    for n in 2 32; do
      local log="$OUT/h443b_marg_nkvo${r}_${c}_n${n}.${REV}.log"
      env ${e[@]+"${e[@]}"} GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M27" \
          -p 0 -n "$n" -ngl 99 -nkvo "$r" -r 1 -lm dio > "$log" 2>&1
      attest "$log" || { echo "  !! nkvo$r n=$n NOT ATTESTED" >&2; continue 2; }
      local v
      v=$(awk '/\[gaudi-copy\]/ { d += substr($4, 2) + 0; h += substr($7, 2) + 0 }
               END { printf "%d %d", d, h }' "$log")
      if [ "$n" = 2 ]; then t2=$v; else t32=$v; fi
    done
    [ -n "$t2" ] && [ -n "$t32" ] || { echo "  nkvo$r: missing a size"; continue; }
    # llama-bench runs ONE pass of n tokens (no second measured pass), so the two
    # runs differ by 32-2 = 30 tokens. Verified against h955: the shipped slope
    # must read ~6.2 MB/token, which it does at 30 and reads half that at 60.
    awk -v a="$t2" -v b="$t32" -v lab="nkvo$r claims $c" 'BEGIN{
      split(a, x, " "); split(b, y, " ")
      printf "  %-18s | d2h %8.1f MB/token | h2d %8.1f MB/token\n",
             lab, (y[1]-x[1])/30/1048576, (y[2]-x[2])/30/1048576
    }'
  done
}

# --- rung 1: keep the KV CONSUMER on the device ------------------------------
# The 16.7 MiB/token pull exists because supports_op(FLASH_ATTN_EXT) refuses
# unless host_buft_on() (ggml-gaudi.cpp:2017) and, for head_dim 256, ATTN_D256
# (:2115). With both unset, resolve_fused_ops emits the 6-op CPU tower, which at
# -nkvo 0 is handed a DEVICE KV plane and copies it host-ward. These arms turn
# both gates on so the attention runs on the device and reads its own cache.
# The `host` variant (HOST_BUFT only) is the control: D256 still refuses head_dim
# 256, so it should reproduce the candidate exactly -- that is what proves any
# movement is the FA claim and not HOST_BUFT's global placement change.
attn_env() { # <d256|host> -> ATTNE
  ATTNE=($CLAIM GGML_GAUDI_HOST_BUFT=1)
  if [ "${1:-d256}" = d256 ]; then ATTNE+=(GGML_GAUDI_ATTN_D256=1); fi
}

arm_attn() { # <d256|host>
  local v=${1:-d256}
  attn_env "$v"
  local tag="m27_nkvo0_attn_${v}"
  local log="$OUT/h443b_${tag}.${REV}.log"
  echo "=== $tag (rev $REV) -> $log ==="
  identity
  { echo "# h443b_arm $tag rev $REV"; echo "# load(1m) $(awk '{print $1}' /proc/loadavg)";
    echo "# env ${ATTNE[*]}"; echo "# $(date -u +%FT%TZ)"; } > "$log"
  env "${ATTNE[@]}" ./llama-bench -m "$M27" -p "$SIZES" -n 16 -ngl 99 \
      -nkvo 0 -r 5 -lm dio 2>&1 | tee -a "$log"
  local st=${PIPESTATUS[0]}
  attest "$log" || { echo "=== $tag NOT ATTESTED ===" >&2; return 1; }
  identity >>"$log"
  grep -q '^| qwen35' "$log" || { echo "  !! $tag NO TABLE ROW (exit $st)" >&2; return 1; }
  echo "=== $tag attested (exit $st) ==="
}

arm_attnwitness() { # did the FA claim actually ENGAGE? splits + FLASH_ATTN in the dump
  local v=${1:-d256}
  attn_env "$v"
  local tag="m27_nkvo0_attnw_${v}"
  local log="$OUT/h443b_${tag}.${REV}.log"
  echo "=== $tag (rev $REV, SCHED_DEBUG=2 -v) -> $log ==="
  identity
  env "${ATTNE[@]}" GGML_SCHED_DEBUG=2 ./llama-bench -m "$M27" \
      -p 32 -n 1 -ngl 99 -nkvo 0 -r 1 -lm dio -v > "$log" 2>&1
  attest "$log" || { echo "  !! $tag NOT ATTESTED" >&2; return 1; }
  echo "  -- $tag"
  grep -E "sched_reserve: graph|FLASH_ATTN" "$log" | sort | uniq -c | sort -rn | head -8 | sed 's/^/     /'
}

arm_delta() { # CLAIM_DELTA ONLY: claim the 48 GATED_DELT, leave the ~240
  # elementwise nodes (SCALE / SILU / SOFTPLUS) on the CPU. If the missing ~6.9 ms
  # of rung 1 is the elementwise claim path, this recovers it; if not, the cost is
  # the 48 delta launches themselves and the whole device-delta direction closes.
  # HOST_BUFT + D256 are kept, so FA stays claimed and the KV stays in HBM -- the
  # only axis that moves against the rung-1 cell is CLAIM_EXTRA.
  echo "=== h443b delta-only claims, -nkvo 0 (rev $REV) ==="
  identity
  local log="$OUT/h443b_m27_nkvo0_deltaonly.${REV}.log"
  { echo "# h443b_arm m27_nkvo0_deltaonly rev $REV";
    echo "# load(1m) $(awk '{print $1}' /proc/loadavg)";
    echo "# env CLAIM_DELTA=1 HOST_BUFT=1 ATTN_D256=1";
    echo "# $(date -u +%FT%TZ)"; } > "$log"
  env GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_HOST_BUFT=1 GGML_GAUDI_ATTN_D256=1 \
      ./llama-bench -m "$M27" -p "$SIZES" -n 16 -ngl 99 -nkvo 0 -r 5 -lm dio \
      2>&1 | tee -a "$log"
  local st=${PIPESTATUS[0]}
  attest "$log" || { echo "=== deltaonly NOT ATTESTED ===" >&2; return 1; }
  identity >>"$log"
  grep -q '^| qwen35' "$log" || { echo "  !! deltaonly NO TABLE ROW (exit $st)" >&2; return 1; }
  echo "=== deltaonly attested (exit $st) ==="
}

arm_attntext() { # greedy text with the rung-1 envs -- the D256 claim needs a correctness gate
  local v=${1:-d256}
  attn_env "$v"
  echo "=== h443b text gate, -nkvo 0 + $v (rev $REV) ==="
  identity
  local i log h
  for i in 1 2; do
    log="$OUT/h443b_attntext_${v}.$i.${REV}.log"
    env "${ATTNE[@]}" ./llama-cli -m "$M27" -p France -n 32 -ngl 99 \
        -nkvo --temp 0 -c 512 > "$log" 2>&1
    attest "$log" || { echo "  !! run $i NOT ATTESTED" >&2; return 1; }
    h=$(sed -n '/^> France$/,/^Exiting/p' "$log" \
          | sed 's/\[gaudi-[^]]*\].*$//' \
          | grep -vE '^\[ Prompt:|^\[Start thinking\]$|^[[:space:]]*$|^[[:space:]]*>[[:space:]]*$|^Exiting' \
          | md5sum | awk '{print $1}')
    printf "  run %s  %s\n" "$i" "$h"
  done
  echo "  the shipped reference hash is 3647ee8594b9d0874dcbf44702293f20 (h443b text arm)"
}

arm_attncopies() { # marginal d2h/token with the FA claim on -- the 16.7 MiB class should go
  local v=${1:-d256}
  attn_env "$v"
  echo "=== h443b marginal transfer, -nkvo 0 + claims + $v (rev $REV) ==="
  identity
  local t2="" t32="" n
  for n in 2 32; do
    local log="$OUT/h443b_attn_marg_${v}_n${n}.${REV}.log"
    env "${ATTNE[@]}" GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M27" \
        -p 0 -n "$n" -ngl 99 -nkvo 0 -r 1 -lm dio > "$log" 2>&1
    attest "$log" || { echo "  !! n=$n NOT ATTESTED" >&2; return 1; }
    local val
    val=$(awk '/\[gaudi-copy\]/ { d += substr($4, 2) + 0; h += substr($7, 2) + 0; n++ }
               END { printf "%d %d %d", d, h, n }' "$log")
    if [ "$n" = 2 ]; then t2=$val; else t32=$val; fi
  done
  awk -v a="$t2" -v b="$t32" -v lab="nkvo0+claims+$v" 'BEGIN{
    split(a, x, " "); split(b, y, " ")
    printf "  %-20s | d2h %8.2f MiB/token | %6.1f copies/token\n",
           lab, (y[1]-x[1])/30/1048576, (y[3]-x[3])/30
  }'
  echo "  (compare: shipped 6.25 MiB / 337 copies; -nkvo0+claims 25.97 MiB / 97 copies)"
}

arm_text() { # greedy 32 tokens, shipped vs candidate, twice each
  echo "=== h443b text gate: greedy x2 per corner (rev $REV) ==="
  local r c i
  for r in 1 0; do
    if [ "$r" = 1 ]; then c=off; else c=on; fi
    for i in 1 2; do
      local -a e=()
      if [ "$c" = on ]; then e=($CLAIM); else e=($NOENV); fi
      # llama-cli's -nkvo is a BOOLEAN: bare -nkvo == llama-bench's -nkvo 0.
      # `-nkvo 1` is rejected outright ("invalid argument: 1"), so the shipped
      # corner (llama-bench -nkvo 1) is llama-cli with the flag ABSENT.
      local -a kvf=()
      [ "$r" = 0 ] && kvf=(-nkvo)
      local log="$OUT/h443b_text_nkvo${r}_${c}.$i.${REV}.log"
      env ${e[@]+"${e[@]}"} ./llama-cli -m "$M27" -p France -n 32 -ngl 99 \
          ${kvf[@]+"${kvf[@]}"} --temp 0 -c 512 > "$log" 2>&1
      attest "$log" || { echo "=== text arm NOT ATTESTED ===" >&2; return 1; }
      local h
      # The generated text is interleaved with the backend's own log lines
      # ([gaudi-pass-cache], [gaudi-timing]) written mid-line, so hashing the
      # raw region gave 4/4 different digests on the first run. Strip the
      # logger's `[gaudi-…]`-to-EOL fragments, the perf banner, the markers and
      # the blank lines; what remains is the model's text alone.
      h=$(sed -n '/^> France$/,/^Exiting/p' "$log" \
            | sed 's/\[gaudi-[^]]*\].*$//' \
            | grep -vE '^\[ Prompt:|^\[Start thinking\]$|^[[:space:]]*$|^[[:space:]]*>[[:space:]]*$|^Exiting' \
            | md5sum | awk '{print $1}')
      printf "  nkvo%s claims %-3s run %s  %s\n" "$r" "$c" "$i" "$h"
    done
  done
  echo "  PASS only when all four hashes are equal."
}

arm_witness() { # the state-placement lines: CPU-vs-device KV/RS buffers.
  # Its OWN short instrumented loads: the timing arms deliberately run without
  # `-v` (h443's convention, and a non-verbose bench log carries 0 of these
  # lines -- checked), so `-v` must not be folded into the timing matrix.
  echo "=== h443b state-placement witness (rev $REV) ==="
  identity
  local r c log
  for spec in "1 off" "0 on"; do
    set -- $spec; r=$1; c=$2
    local -a e=()
    if [ "$c" = on ]; then e=($CLAIM); else e=($NOENV); fi
    log="$OUT/h443b_witness_nkvo${r}_${c}.${REV}.log"
    env ${e[@]+"${e[@]}"} GGML_SCHED_DEBUG=2 ./llama-bench -m "$M27" \
        -p 32 -n 1 -ngl 99 -nkvo "$r" -r 1 -lm dio -v > "$log" 2>&1
    attest "$log" || { echo "  !! witness nkvo$r NOT ATTESTED" >&2; continue; }
    echo "  -- nkvo$r claims $c  ($(basename "$log"))"
    grep -E "KV buffer size|RS buffer size|sched_reserve: graph|\[gaudi-hostmap\]" "$log" \
      | sed 's/^/     /'
  done
  cat <<'EOF'
  expect: nkvo1 -> "CPU KV buffer size" + "CPU RS buffer size";
          nkvo0 -> NO CPU KV/RS lines, "GAUDI0 KV buffer size" + "GAUDI0 RS buffer size".
  A missing/extra line means the flag did not move the state -- the whole matrix is void.
EOF
}

case "${1:-}" in
  precheck|A1|A2|B1|B2|sum|text|witness|copies|marginal|attn|attnwitness|attncopies|delta|attntext) "arm_$1" "${2:-}";;
  *) echo "usage: $0 precheck|A1|A2|B1|B2|sum|text|witness|copies|marginal" >&2; exit 2 ;;
esac
