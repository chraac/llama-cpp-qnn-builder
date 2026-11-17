#!/bin/bash
# h400 probe -- the GDN fusion's liveness contract on the card.
#
# One 27B load per arm. Arms:
#   canary        gaudi-bringup smoke
#   chk           block ON + in-run check (compares the block bitwise with the
#                 unfused chain at every GDN); the trace shows FIRE/liveness
#   txt <0|1>     greedy text, block off/on -- the MATCH gate
#   tg16 <0|1>    27B -p 0 -n 16, reversed pairs
#   pp32 <0|1>    27B -p 32 -n 0, the flat check
#
# Regime: claims on, -nkvo 1 (the shipped regime). GDN_BLOCK is opt-in and
# parsed as exactly "1"; "0" and empty are off.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT"
M27=models/Qwen3.8-27B-q4.gguf
CLAIM="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1"

attest() { # $1 log
  if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$1"; then
    echo "  !! NO DEVICE ATTESTATION" >&2; return 1
  fi
  if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
    echo "  !! CPU MOCK -- not a Gaudi2 run" >&2; return 1
  fi
  return 0
}

arm() { # $1 label, rest cmd
  local name=$1; shift
  local log="$OUT/h400_${name}.${REV}.log"
  echo "=== arm $name (rev $REV) -> $log ==="
  "$@" 2>&1 | tee "$log"
  local st=${PIPESTATUS[0]}
  attest "$log" || { echo "=== arm $name exit $st, NOT ATTESTED ==="; return $st; }
  echo "=== arm $name exit $st, attested ==="
  return $st
}

gen() { # outfile [ENV=VAL ...] -- llama-cli args
  local _out="$1"; shift
  local -a _e=()
  while [ "$1" != "--" ]; do _e+=("$1"); shift; done
  shift
  env "${_e[@]}" timeout 900 ./llama-cli "$@" -p France -n 16 --temp 0 -st \
      </dev/null > "$_out.log" 2>&1
  sed -n '/^> France$/,/^Exiting/p' "$_out.log" \
      | grep -v -E 't/s|llama_perf|^[[:space:]]*$|^Exiting|^> France' > "$_out"
  if [ ! -s "$_out" ]; then
    echo "!! EMPTY GENERATION ($_out) -- last 12 lines:"; tail -12 "$_out.log" | sed 's/^/  ! /'
    return 1
  fi
}

case "${1:-}" in
  canary)
    arm canary ./gaudi-bringup smoke
    ;;
  chk)
    # block ON + the in-run comparison. Prints one
    # "[gaudi-gdnblk] <op> nt N: attn bad X/Y ... | state bad Z/W" line per GDN
    # node and the liveness match trace.
    arm chk env $CLAIM GGML_GAUDI_GDN_BLOCK=1 GGML_GAUDI_GDN_BLOCK_CHECK=1 \
      GGML_GAUDI_GDN_TRACE=1 timeout 900 ./llama-cli -m "$M27" -c 512 -ngl 99 \
      -nkvo -p France -n 16 --temp 0 -st
    ;;
  txt)
    blk="${2:-1}"
    txtbase="$OUT/h400_txt_blk${blk}"
    log="$txtbase.${REV}.log"
    echo "=== arm txt_blk${blk} (rev $REV) -> $log ==="
    gen "$txtbase.txt" $CLAIM GGML_GAUDI_GDN_BLOCK="$blk" -- \
      -m "$M27" -c 512 -ngl 99 -nkvo
    st=$?
    cp "$txtbase.txt.log" "$log"
    attest "$log" || { echo "=== arm txt_blk${blk} exit $st, NOT ATTESTED ==="; exit $st; }
    echo "=== arm txt_blk${blk} exit $st, attested; text -> $txtbase.txt ==="
    ;;
  tg16)
    blk="${2:-0}"
    nk="${3:-1}"
    arm "tg16_blk${blk}_nk${nk}" env $CLAIM GGML_GAUDI_GDN_BLOCK="$blk" \
      ./llama-bench -m "$M27" -p 0 -n 16 -ngl 99 -nkvo "$nk" -r 3 -lm dio
    ;;
  pp32)
    blk="${2:-0}"
    arm "pp32_blk${blk}" env $CLAIM GGML_GAUDI_GDN_BLOCK="$blk" \
      ./llama-bench -m "$M27" -p 32 -n 0 -ngl 99 -nkvo 1 -r 2 -lm dio
    ;;
  *)
    echo "usage: $0 canary|chk|txt <0|1>|tg16 <0|1>|pp32 <0|1>" >&2
    exit 2
    ;;
esac
