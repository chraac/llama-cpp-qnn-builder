#!/bin/bash
# h412 probe -- the registered 4-row fused GDN body (h392 form) at nt>1:
# reproduce the nt=2/4 failure, diagnose the first bad row's signature, and
# test the two targeted controls (a host-side per-token drain, and a determinism
# repeat). The nt==1 gate is lifted only for the CHECK arms by the h412 TEMP
# edit in gaudi-ops.cpp; the shipped path keeps it.
#
# One 27B load per arm. Arms:
#   canary                 gaudi-bringup smoke (no model load)
#   sweep <mode> [tag]     gate-lifted in-run check at GDN_BLOCK_CHECK=<mode>.
#                          mode 1 = fused + unfused-in-run compare (baseline).
#                          mode 2 = same but drain before the fused launch
#                                   (the h35 staleness control / per-token drain).
#                          tag = optional log suffix (e.g. run2 for determinism).
#                          Prints per-nt exact counts, the bad-node set order,
#                          the first bad nodes' signature, and the text hash.
#
# Regime: identical to h401's chk arm (claims on, -nkvo, -p France -n 16) so the
# numbers are comparable to h401's cb1c98909 measurement.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT"
M27=models/Qwen3.8-27B-q4.gguf
CLAIM="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1"
FUSED=ggml_gated_delta_net_f32_fused

attest() { # $1 log
  if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$1"; then
    echo "  !! NO DEVICE ATTESTATION" >&2; return 1
  fi
  if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
    echo "  !! CPU MOCK -- not a Gaudi2 run" >&2; return 1
  fi
  return 0
}

case "${1:-}" in
  canary)
    ./gaudi-bringup smoke 2>&1 | tee "$OUT/h412_canary.${REV}.log"
    attest "$OUT/h412_canary.${REV}.log" || exit 1
    ;;
  sweep)
    mode="${2:-1}"
    tag="${3:-}"
    suff="m${mode}${tag}"
    base="$OUT/h412_sweep_${suff}"
    log="$base.${REV}.log"; txt="$base.${REV}.txt"; trace="$base.${REV}.trace.log"
    echo "=== arm sweep $suff (rev $REV, BLOCK_CHECK=$mode) -> $log ==="
    env $CLAIM GGML_GAUDI_GDN_BLOCK=1 GGML_GAUDI_GDN_BLOCK_CHECK="$mode" \
        GGML_GAUDI_GDN_KERNEL="$FUSED" \
        GGML_GAUDI_GDN_TRACE=1 GGML_GAUDI_Q8_TRACE=1 \
        timeout 1200 ./llama-cli -m "$M27" -c 512 -ngl 99 -nkvo -p France -n 16 --temp 0 -st \
        </dev/null > "$txt.raw" 2> "$trace"
    st=$?
    { echo "=== stderr (check/trace) ==="; cat "$trace"; \
      echo "=== stdout ==="; cat "$txt.raw"; } > "$log"
    attest "$log" || { echo "=== arm sweep $suff exit $st, NOT ATTESTED ==="; exit $st; }

    echo "--- per-nt exactness (blk lines) ---"
    echo "  nt  nodes  exact  bad"
    for nt in 1 2 4 7 42; do
      tot=$(grep -cE "\] blk nt $nt " "$trace" 2>/dev/null || true)
      [ "$tot" = "0" ] && continue
      bad=$(grep -E "\] blk nt $nt " "$trace" | grep -cE 'exact 0' || true)
      echo "  $nt  $tot  $(( tot - bad ))  $bad"
    done
    echo "--- bad-node set (registration order; nt@idx) ---"
    grep -E '\] blk nt [0-9]+ .*exact [01] [01]' "$trace" \
      | awk '{n=NR; for(i=1;i<=NF;i++){if($i=="blk"){nt=$(i+1)}; if($i=="exact"){e=$(i+1)$(i+2)}}
             if(e=="00") printf "%s#%d ", nt, n}'
    echo
    echo "--- first bad nodes: mismatch / damage / computed-vs-input / row-alias ---"
    grep -E 'first (attn|state) mismatch|damage nt|state row mask|head mask|mismatched state:|damaged rows' "$trace" | head -40
    if [ -s "$txt" ]; then
      sed -n '/^> France$/,/^Exiting/p' "$txt.raw" \
        | grep -v -E 't/s|llama_perf|^[[:space:]]*$|^Exiting|^> France' > "$txt" || true
    fi
    if [ -s "$txt" ]; then
      echo "  text sha256: $(sha256sum "$txt" | cut -d' ' -f1)  ($txt)"
    else
      echo "  !! EMPTY GENERATION -- text hash withheld"
    fi
    echo "=== arm sweep $suff exit $st, attested ==="
    ;;
  *)
    echo "usage: $0 canary|sweep <mode 0|1|2> [tag]" >&2
    exit 2
    ;;
esac
