#!/bin/bash
# h139 probe arms — the GDN unroll-8 body vs the shipped 2-row body at 27B pp32.
#
# One 27B load per perf arm (the host budget is ~2 x 27B per container); the
# text arm is the correctness gate and is two loads (one per body). Run the
# shipped and uj8 arms as separate container invocations.
#
# The A/B seam is GGML_GAUDI_GDN_KERNEL, read once by gaudi-ops.cpp. The loader
# strips the ggml_ prefix and appends _gaudi2.o, so the env value
# "ggml_gated_delta_net_f32_uj8" resolves to
# kernels/gated_delta_net_f32_uj8_gaudi2.o. Empty/unset = the shipped body. It
# is set with `env VAR=... ./binary` INSIDE the container, so it does not need
# the compose --env allowlist.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
M27=models/Qwen3.8-27B-q4.gguf
CLAIM_ENV="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1"

arm() {
  name=$1
  shift
  echo "=== arm $name ==="
  "$@" 2>&1 | tee "$OUT/h139_${name}.${REV}.log"
  st=${PIPESTATUS[0]}
  echo "=== arm $name exit $st ==="
  return 0
}

case "${1:-}" in
  shipped)
    # control: no GGML_GAUDI_GDN_KERNEL -> "ggml_gated_delta_net_f32"
    arm shipped env $CLAIM_ENV \
      ./llama-bench -m "$M27" -p 32 -n 0 -ngl 99 -nkvo 0 -r 3 -lm dio
    ;;
  uj8)
    arm uj8 env $CLAIM_ENV GGML_GAUDI_GDN_KERNEL=ggml_gated_delta_net_f32_uj8 \
      ./llama-bench -m "$M27" -p 32 -n 0 -ngl 99 -nkvo 0 -r 3 -lm dio
    ;;
  text)
    # greedy text gate: the body's output is real, so the two bodies must match
    P="The capital of France is"
    # h139 engagement proof: Q8_TRACE prints "launch trace: <name> loaded at"
    # from the hlthunk loader, so each log names the body it actually ran.
    # ggml INFO maps to verbosity 4 (trace) and llama-cli's default thold is 3,
    # so -v (INT_MAX) is required or the trace is filtered out.
    env $CLAIM_ENV GGML_GAUDI_Q8_TRACE=1 \
      ./llama-cli -m "$M27" -c 512 -p "$P" -n 32 -ngl 99 -nkvo -st --temp 0 -v \
      > "$OUT/h139_text_shipped.${REV}.log" 2>&1
    env $CLAIM_ENV GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_GDN_KERNEL=ggml_gated_delta_net_f32_uj8 \
      ./llama-cli -m "$M27" -c 512 -p "$P" -n 32 -ngl 99 -nkvo -st --temp 0 -v \
      > "$OUT/h139_text_uj8.${REV}.log" 2>&1
    ext() { sed -n "/^\(> \)\?${P}/,/^\[ Prompt:/p" "$1" | sed '$d'; }
    ext "$OUT/h139_text_shipped.${REV}.log" > "$OUT/h139_text_shipped.txt"
    ext "$OUT/h139_text_uj8.${REV}.log"     > "$OUT/h139_text_uj8.txt"
    echo "=== text shipped ==="; cat "$OUT/h139_text_shipped.txt"
    echo "=== text uj8 ===";     cat "$OUT/h139_text_uj8.txt"
    if [ ! -s "$OUT/h139_text_shipped.txt" ] || [ ! -s "$OUT/h139_text_uj8.txt" ]; then
      echo "=== text_gate: EMPTY OUTPUT — not a comparison ==="
    elif diff -q "$OUT/h139_text_shipped.txt" "$OUT/h139_text_uj8.txt" >/dev/null; then
      echo "=== text_gate: MATCH ==="
    else
      echo "=== text_gate: MISMATCH ==="
    fi
    ;;
  *)
    echo "usage: h139_probe.sh shipped|uj8|text"
    exit 1
    ;;
esac
