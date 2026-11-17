#!/bin/bash
# h401 probe -- the registered 4-row fused GDN body (h392 form): exactness at
# nt>1, engagement, and the price against the block body.
#
# One 27B load per arm. Arms:
#   canary              gaudi-bringup smoke
#   chk   <blk|fused>   block ON + in-run bitwise check. The fused arm selects
#                       GGML_GAUDI_GDN_KERNEL=ggml_gated_delta_net_f32_fused and
#                       records the launch trace (the binder proves the new ELF
#                       was loaded and dispatched). Prints the per-nt check
#                       lines and hashes the greedy text (h400's extraction).
#   txt   <blk|fused>   greedy text only (the MATCH gate)
#   tg16  <blk|fused> <nk>   27B -p 0 -n 16, -r 3, claims on
#   pp32  <blk|fused> <nk>   27B -p 32 -n 0, -r 3, claims on
#
# Regime: the price arms run the claimed tower at -nkvo 0 (the hook + claims
# require it; at -nkvo 1 the block-off comparator is the CPU tower).
# GDN_BLOCK is opt-in and parsed as exactly "1"; "0" and empty are off.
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

body_env() { # $1 blk|fused -> the kernel-name assignment
  case "$1" in
    fused) echo "GGML_GAUDI_GDN_KERNEL=$FUSED" ;;
    blk)   echo "GGML_GAUDI_GDN_KERNEL=" ;;
    *)     echo "usage: body must be blk|fused" >&2; return 2 ;;
  esac
}

arm() { # $1 label, rest cmd
  local name=$1; shift
  local log="$OUT/h401_${name}.${REV}.log"
  echo "=== arm $name (rev $REV) -> $log ==="
  "$@" 2>&1 | tee "$log"
  local st=${PIPESTATUS[0]}
  attest "$log" || { echo "=== arm $name exit $st, NOT ATTESTED ==="; return $st; }
  echo "=== arm $name exit $st, attested ==="
  return $st
}

text_of() { # $1 raw log, $2 out -- h400's extraction, verbatim
  sed -n '/^> France$/,/^Exiting/p' "$1" \
      | grep -v -E 't/s|llama_perf|^[[:space:]]*$|^Exiting|^> France' > "$2"
  if [ ! -s "$2" ]; then
    echo "!! EMPTY GENERATION ($2) -- last 12 lines:"; tail -12 "$1" | sed 's/^/  ! /'
    return 1
  fi
}

case "${1:-}" in
  canary)
    arm canary ./gaudi-bringup smoke
    ;;
  chk)
    b="${2:-fused}"
    be=$(body_env "$b") || exit 2
    base="$OUT/h401_chk_$b"
    log="$base.${REV}.log"; txt="$base.${REV}.txt"; trace="$base.${REV}.trace.log"
    echo "=== arm chk_$b (rev $REV) -> $log ==="
    # stderr carries the check/trace lines (the datum); stdout is the text.
    env $CLAIM GGML_GAUDI_GDN_BLOCK=1 GGML_GAUDI_GDN_BLOCK_CHECK=1 \
        GGML_GAUDI_GDN_TRACE=1 GGML_GAUDI_Q8_TRACE=1 "$be" \
        timeout 900 ./llama-cli -m "$M27" -c 512 -ngl 99 -nkvo -p France -n 16 --temp 0 -st \
        </dev/null > "$txt.raw" 2> "$trace"
    st=$?
    { echo "=== stderr (check/trace) ==="; cat "$trace"; \
      echo "=== stdout ==="; cat "$txt.raw"; } > "$log"
    attest "$log" || { echo "=== arm chk_$b exit $st, NOT ATTESTED ==="; exit $st; }
    text_of "$txt.raw" "$txt" || true
    echo "--- check lines by nt (attn/state bad, exact flags) ---"
    grep -E '\[gaudi-gdnblk\].* nt [0-9]+: attn bad|\[gaudi-gdnblk\] blk nt [0-9]+' "$trace" \
        | sed 's/^/  /' || echo "  (none -- the block did not fire)"
    n_nonexact=$(grep -c 'exact 0' "$trace" 2>/dev/null || true)
    n_total=$(grep -c '\[gaudi-gdnblk\] blk nt' "$trace" 2>/dev/null || true)
    echo "  exact-lines: $(( n_total - n_nonexact ))/$n_total exact (non-exact $n_nonexact)"
    if [ "$b" = fused ]; then
      echo "  engagement: fused launch-trace entries $(grep -c "launch trace: $FUSED entry" "$trace")" \
           "| FIRE attempts $(grep -c 'FIRE attempt' "$trace")"
    fi
    if [ -s "$txt" ]; then
      echo "  text sha256: $(sha256sum "$txt" | cut -d' ' -f1)  ($txt)"
    fi
    echo "=== arm chk_$b exit $st, attested ==="
    ;;
  txt)
    b="${2:-fused}"
    be=$(body_env "$b") || exit 2
    base="$OUT/h401_txt_$b"; log="$base.${REV}.log"; raw="$base.${REV}.raw"; txt="$base.${REV}.txt"
    echo "=== arm txt_$b (rev $REV) -> $log ==="
    env $CLAIM GGML_GAUDI_GDN_BLOCK=1 "$be" \
        timeout 900 ./llama-cli -m "$M27" -c 512 -ngl 99 -nkvo -p France -n 16 --temp 0 -st \
        </dev/null > "$raw" 2>&1
    st=$?
    cp "$raw" "$log"
    attest "$log" || { echo "=== arm txt_$b exit $st, NOT ATTESTED ==="; exit $st; }
    text_of "$raw" "$txt" || true
    echo "  text sha256: $(sha256sum "$txt" 2>/dev/null | cut -d' ' -f1)  ($txt)"
    echo "=== arm txt_$b exit $st, attested ==="
    ;;
  tg16)
    b="${2:-blk}"; nk="${3:-0}"; tag="${4:-}"
    be=$(body_env "$b") || exit 2
    arm "tg16_${b}_nk${nk}${tag}" env $CLAIM "$be" \
      ./llama-bench -m "$M27" -p 0 -n 16 -ngl 99 -nkvo "$nk" -r 3 -lm dio
    ;;
  pp32)
    b="${2:-blk}"; nk="${3:-0}"; tag="${4:-}"
    be=$(body_env "$b") || exit 2
    arm "pp32_${b}_nk${nk}${tag}" env $CLAIM "$be" \
      ./llama-bench -m "$M27" -p 32 -n 0 -ngl 99 -nkvo "$nk" -r 3 -lm dio
    ;;
  *)
    echo "usage: $0 canary|chk <blk|fused>|txt <blk|fused>|tg16 <blk|fused> <nk>|pp32 <blk|fused> <nk>" >&2
    exit 2
    ;;
esac
