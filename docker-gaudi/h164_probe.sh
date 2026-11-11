#!/bin/bash
# h164 probe arms — the GDN derived-address prefetch body vs the shipped body.
#
# Item 0 (card-free, PASS): the derived-address 2-row prefetch with a clamped
# single body compiles 30 VRF / 31 IRF / 0 SLM / 0 VLM, row loop 97-98 cw per
# 2 rows (48.5-49 words/row), look-ahead ld_tnsr before the pair's st_tnsr in
# both token bodies. The literal-address form of the same loop spills 20 B.
# ELF: gated_delta_net_f32_daddr, selected by GGML_GAUDI_GDN_KERNEL.
#
# Arms (one container invocation each; a 27B load costs ~2 GiB/s of the host's
# 14 GB, so no arm below carries more than TWO 27B loads):
#   free   : MUL_MAT op gate + GATED_DELTA_NET op A/B (no model) + 1B det 8x
#   pp32a  : 27B pp32 shipped, daddr                  (2 loads)
#   pp32b  : 27B pp32 daddr, shipped   (reversed)     (2 loads)
#   pp512a : 27B pp512 shipped, daddr                 (2 loads)
#   texta  : 27B greedy text shipped, daddr + trace   (2 loads)
#   textb  : 27B greedy text daddr, shipped (reversed)(2 loads)
#
# The A/B seam is GGML_GAUDI_GDN_KERNEL, read once by gaudi-ops.cpp. The loader
# strips the ggml_ prefix and appends _gaudi2.o. It is set with `env VAR=...`
# inside the container, so it needs no compose --env allowlist (the line is
# listed anyway as the knob of record).
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
M27=models/Qwen3.8-27B-q4.gguf
M1Q8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
SHIPPED=ggml_gated_delta_net_f32
DADDR=ggml_gated_delta_net_f32_daddr
CLAIM_ENV="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1"

arm() {
  name=$1
  shift
  echo "=== arm $name ==="
  "$@" 2>&1 | tee "$OUT/h164_${name}.${REV}.log"
  st=${PIPESTATUS[0]}
  echo "=== arm $name exit $st ==="
  return 0
}

bench32() {  # $1 label, $2 kernel name
  arm "bench32_$1" env $CLAIM_ENV GGML_GAUDI_GDN_KERNEL="$2" \
    ./llama-bench -m "$M27" -p 32 -n 0 -ngl 99 -nkvo 0 -r 3 -lm dio
}

bench512() {  # $1 label, $2 kernel name
  arm "bench512_$1" env $CLAIM_ENV GGML_GAUDI_GDN_KERNEL="$2" \
    ./llama-bench -m "$M27" -p 512 -n 0 -ngl 99 -nkvo 0 -r 2 -lm dio
}

text() {  # $1 label, $2 kernel name
  local lab=$1 k=$2
  echo "=== arm text_$lab ==="
  # -v (llama-cli verbosity) so the launcher's Q8_TRACE line is not filtered;
  # the trace is the engagement proof (llama-bench suppresses INFO logs).
  env $CLAIM_ENV GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_GDN_KERNEL="$k" \
    ./llama-cli -m "$M27" -c 512 -p "The capital of France is" -n 32 \
      -ngl 99 -nkvo -lm dio --temp 0 -st -v \
      > "$OUT/h164_text_${lab}.${REV}.out" 2> "$OUT/h164_text_${lab}.${REV}.log"
  echo "=== arm text_$lab exit $? ==="
  # hash the GENERATED text only: llama-cli appends a "[ Prompt: ... ]" timing
  # banner to stdout, which differs run to run and made a raw md5 a lie.
  grep -v '^\[ Prompt:' "$OUT/h164_text_${lab}.${REV}.out" | md5sum \
    | tee -a "$OUT/h164_text_${lab}.${REV}.log"
  echo -n "trace entries for $k: "
  grep -c "launch trace: ${k} entry" "$OUT/h164_text_${lab}.${REV}.log" \
    | tee -a "$OUT/h164_text_${lab}.${REV}.log"
  echo -n "trace entries for the OTHER GDN body: "
  local other=$SHIPPED; [ "$k" = "$SHIPPED" ] && other=$DADDR
  grep -c "launch trace: ${other} entry" "$OUT/h164_text_${lab}.${REV}.log" \
    | tee -a "$OUT/h164_text_${lab}.${REV}.log"
}

case "${1:-}" in
  free)
    arm mulmat ./test-backend-ops -o MUL_MAT
    arm gdnchk_shipped env GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_GDN_KERNEL="$SHIPPED" \
      ./test-backend-ops -o GATED_DELTA_NET
    arm gdnchk_daddr env GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_GDN_KERNEL="$DADDR" \
      ./test-backend-ops -o GATED_DELTA_NET
    arm det env P1_MODEL="$M1Q8" P1_RUNS=8 P1_TOK=64 ./p1_race.sh -c 512
    ;;
  diag)
    # why gdnchk said "not supported": env visibility, then each candidate gate
    arm envvis env GGML_GAUDI_CLAIM_DELTA=1 printenv GGML_GAUDI_CLAIM_DELTA
    arm gdn_extra env GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_CLAIM_EXTRA=1 \
      ./test-backend-ops -o GATED_DELTA_NET
    ;;
  pp32a)  bench32 ctl "$SHIPPED"; bench32 daddr "$DADDR" ;;
  pp32b)  bench32 daddr_b "$DADDR"; bench32 ctl_b "$SHIPPED" ;;
  pp512a) bench512 ctl "$SHIPPED"; bench512 daddr "$DADDR" ;;
  texta)  text shipped "$SHIPPED"; text daddr "$DADDR" ;;
  textb)  text daddr_b "$DADDR"; text shipped_b "$SHIPPED" ;;
  *)
    echo "usage: $0 free|pp32a|pp32b|pp512a|texta|textb"
    exit 1
    ;;
esac
