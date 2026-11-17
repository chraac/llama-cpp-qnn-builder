#!/bin/bash
# h417 -- the 1B Q4_K_M tg16 move: attribute the +2.89 % in the regime it was
# measured in (`-nkvo 0`), or close it as a residual. h394's bisect ran
# `-nkvo 1` and could not attribute it; this is the same one-knob matrix in
# h387's regime, with the shipped arm re-measured in the SAME container.
#
# Arms (one 1B load each; `matrix` is the whole 6-load sequence in ONE
# container, which is how this driver is meant to be run):
#   shipped     : no override; the claim pair ON (h387's regime).
#   claimsoff   : GGML_GAUDI_CLAIM_EXTRA= / _DELTA=  (empty; env_on("")==off).
#                 The only arm that changes dispatch on the 1B: CLAIM_EXTRA
#                 gates SILU/SIGMOID/SOFTPLUS (Llama runs SILU in every FFN),
#                 plus SCALE/CONCAT/CPY.
#   q4off       : GGML_GAUDI_Q4_KERNEL=  (empty => opt OUT of the blk128
#                 default to the shipped gemv_q4_0_zp path; UNSET would be
#                 blk128). The 1B Q4_K_M has no Q4_0 tensors => expected null.
#   sqzoff      : GGML_GAUDI_CPY_PACKED=0  (DEFAULT ON; literal 0 = OFF). The
#                 packed copy is the GDN conv-state copy => expected null here.
#
# matrix (the 6-load reversed design, budget 6 x 1B):
#   1 shipped   (anchor S1)
#   2 claimsoff (pair with S1: shipped -> off)
#   3 q4off
#   4 sqzoff
#   5 claimsoff (pair with S2: off -> shipped; the hypothesis arm reversed)
#   6 shipped   (anchor S2)
#   Every arm twice would be 8 loads, over the 6-load budget; the two predicted
#   hard nulls (q4off, sqzoff) get one cell each and the anchor brackets the
#   container. The attribute arm (claimsoff) is the genuine reversed pair.
#
# Regime: llama-bench -p 0 -n 16 -ngl 99 -nkvo 0 -lm dio -r 3 (h387's -nkvo 0).
# A MOCK line voids the run; every cell must carry the hlthunk attestation.
#
# Usage:  ./h417_probe.sh [matrix|shipped|q4off|sqzoff|claimsoff]
set -u
cd /mnt/build_gaudi || exit 1
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT"

M_Q4KM=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
CLAIMS_ON="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1"
CLAIMS_OFF="GGML_GAUDI_CLAIM_EXTRA= GGML_GAUDI_CLAIM_DELTA="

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

rowval() { # $1 log -> "mean sd" of the tg16 row, or empty
  awk -F'|' '/tg16/ {
      gsub(/±/," ",$9); gsub(/^[ \t]+|[ \t]+$/,"",$9);
      if (split($9,a,/[ \t]+/) >= 2) { print a[1], a[2]; exit }
    }' "$1"
}

bench() { # $1 label, rest: VAR=VAL overrides
  label=$1; shift
  log="$OUT/h417_${label}.${REV}.log"
  echo "=== cell $label (rev $REV, -nkvo 0) overrides: [$*] ==="
  # shellcheck disable=SC2086
  env "$@" ./llama-bench -m "$M_Q4KM" -p 0 -n 16 -ngl 99 -nkvo 0 \
      -lm dio -r 3 2>&1 | tee "$log"
  st=${PIPESTATUS[0]}
  attest "$log" || { echo "=== cell $label exit $st, NOT ATTESTED ==="; return 1; }
  grep -E '^\|' "$log" >/dev/null || { echo "  !! NO TABLE ROWS ($label)" >&2; return 1; }
  v=$(rowval "$log")
  echo "=== cell $label exit $st, attested, tg16 = ${v:-?} t/s ==="
  return 0
}

run_one() {
  case "$1" in
    shipped)    bench shipped   $CLAIMS_ON ;;
    claimsoff)  bench claimsoff $CLAIMS_OFF ;;
    q4off)      bench q4off     $CLAIMS_ON  GGML_GAUDI_Q4_KERNEL= ;;
    sqzoff)     bench sqzoff    $CLAIMS_ON  GGML_GAUDI_CPY_PACKED=0 ;;
    *) echo "usage: $0 [matrix|shipped|q4off|sqzoff|claimsoff]" >&2; return 2 ;;
  esac
}

summary() { # reads the six matrix logs; prints the arm table and the verdict inputs
  echo
  echo "=== h417 matrix summary (rev $REV, -nkvo 0, tg16) ==="
  echo "  pos arm        t/s        ci"
  local -A mean sd pos
  for spec in "1:shipped" "2:claimsoff" "3:q4off" "4:sqzoff" "5:claimsoff" "6:shipped"; do
    p=${spec%%:*}; a=${spec#*:}
    log="$OUT/h417_${p}_${a}.${REV}.log"
    read -r m s <<<"$(rowval "$log")" || { m=""; s=""; }
    printf "  %-3s %-10s %-10s %s\n" "$p" "$a" "${m:-MISSING}" "${s:-}"
    pos[$p]="$a"; mean[$p]="${m:-}"; sd[$p]="${s:-}"
  done
  awk -v s1="${mean[1]:-}" -v s2="${mean[6]:-}" \
      -v c2="${mean[2]:-}" -v c5="${mean[5]:-}" \
      -v q3="${mean[3]:-}" -v z4="${mean[4]:-}" \
      -v d2="${sd[2]:-0}" -v d5="${sd[5]:-0}" '
    function pct(x,b) { return (x==""||b=="") ? "n/a" : sprintf("%+.2f%%", (x-b)/b*100) }
    BEGIN {
      if (s1=="" || s2=="") { print "  anchor MISSING -- no delta"; exit }
      b = (s1+s2)/2
      printf "  anchor mean %.2f t/s (S1 %.2f, S2 %.2f, drift %+.2f%%)\n", b, s1, s2, (s2-s1)/s1*100
      printf "  claimsoff   %s (pos2 %s | pos5 %s)\n", pct(c2,b), pct(c2,b), pct(c5,b)
      printf "  q4off       %s\n", pct(q3,b)
      printf "  sqzoff      %s\n", pct(z4,b)
      if (c2!="" && c5!="" && d2!="" && d5!="") {
        # reversed-pair consistency: the two claimsoff cells must overlap each other
        gap = (c2>c5) ? (c2-d5) - (c5+d2) : (c5-d2) - (c2+d5)
        printf "  claimsoff reversed pair: %s\n", (gap>0) ? "DISJOINT between pos2 and pos5 (drift/order effect)" : "consistent (overlapping CIs)"
      }
    }'
  echo "  attribution rule: an arm RECOVERS the move iff its cell is disjoint"
  echo "  from BOTH shipped anchors AND in the +2.89 % direction; otherwise residual."
}

run_matrix() {
  rc=0
  bench 1_shipped   $CLAIMS_ON                || rc=1
  bench 2_claimsoff $CLAIMS_OFF               || rc=1
  bench 3_q4off     $CLAIMS_ON  GGML_GAUDI_Q4_KERNEL=    || rc=1
  bench 4_sqzoff    $CLAIMS_ON  GGML_GAUDI_CPY_PACKED=0  || rc=1
  bench 5_claimsoff $CLAIMS_OFF               || rc=1
  bench 6_shipped   $CLAIMS_ON                || rc=1
  summary
  echo "=== h417 matrix done (rc $rc) ==="
  return $rc
}

case "${1:-matrix}" in
  matrix|all) run_matrix ;;
  *)          run_one "$1" ;;
esac
