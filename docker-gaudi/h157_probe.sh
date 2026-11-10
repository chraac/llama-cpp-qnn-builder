#!/bin/bash
# h157 — the decode launch ceiling: why a 7.86 % op win moved the token by 0.
#
# Item 0 (device-busy share). The arithmetic floor from the 1B Q8_0 shapes at
# the ladder's 955 GFLOPS is 2.588 ms of a 9.2336 ms token, but that is device
# time / wall time, not a share of the critical path: a launch-bound wall can
# leave the device idle. profile_ctl/profile_bc measure device-busy (the CSV
# goes to stderr, so it lands in the arm log under $OUT); census_ctl/census_bc
# measure the per-launch build/stage/submit/wait split that decides it.
#
# Item 0b (the diet may not win at the 1B's OWN shapes). The ladder cell is
# 4096x14336 with 16 work items; attn_q/o are 2048x2048 (8 items) and attn_k/v
# are 512x2048 (2). shapes_* runs each real shape at n=1, control vs diet,
# bracketed in BOTH arm orders. n=1 only: at n>1 split-K takes the dispatch
# and the seam is never consulted (h155's pp trap).
#
# Diet = GGML_GAUDI_Q8_KERNEL=ggml_gemv_q8_0_lanes_bc (the h155 untiled body).
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
M1B=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
BC=ggml_gemv_q8_0_lanes_bc

arm() {
  name=$1
  shift
  echo "=== arm $name ==="
  "$@" 2>&1 | tee "$OUT/h157_${name}.${REV}.log"
  st=${PIPESTATUS[0]}
  echo "=== arm $name exit $st ==="
  return 0
}

# the 1B's real weight shapes: label, M (output rows), K (reduction)
SHAPES=(
  "attn_qo     2048  2048"   # attn_q / attn_output
  "attn_kv      512  2048"   # attn_k / attn_v
  "ffn_gateup  8192  2048"   # ffn_gate / ffn_up
  "ffn_down    2048  8192"
  "output    128256  2048"   # tied token_embd
)

shape_arm() {  # $1 = order tag, $2 = label, $3 = M, $4 = K, $5 = ctl|bc
  local tag=$1 label=$2 m=$3 k=$4 which=$5
  local cell="type_a=q8_0,type_b=f32,m=${m},n=1,k=${k}"
  if [ "$which" = bc ]; then
    arm "shapes_${tag}_${label}_bc" env GGML_GAUDI_Q8_KERNEL=$BC \
      ./test-backend-ops perf -o MUL_MAT -p "$cell"
  else
    arm "shapes_${tag}_${label}_ctl" ./test-backend-ops perf -o MUL_MAT -p "$cell"
  fi
}

# the decode run shared by the profile and census arms (1B only)
cli() {  # then env pairs
  env "$@" ./llama-cli -m "$M1B" -c 512 -p "The capital of France is" \
    -n 32 -ngl 99 -nkvo -lm dio --temp 0 -st
}

case "${1:-}" in
  attest)
    arm attest ./gaudi-bringup smoke
    ;;
  # ---- item 0b: the 1B's own shapes, both arm orders ----
  shapes_ctl_first)
    for s in "${SHAPES[@]}"; do
      read -r label m k <<< "$s"
      shape_arm ctlfirst "$label" "$m" "$k" ctl
      shape_arm ctlfirst "$label" "$m" "$k" bc
    done
    ;;
  shapes_bc_first)
    # the whole set reversed: last shape first, diet before control
    for (( i = ${#SHAPES[@]} - 1; i >= 0; i-- )); do
      read -r label m k <<< "${SHAPES[$i]}"
      shape_arm bcfirst "$label" "$m" "$k" bc
      shape_arm bcfirst "$label" "$m" "$k" ctl
    done
    ;;
  # ---- item 0: device-busy share of a decode token ----
  profile_ctl)
    arm profile_ctl cli GGML_GAUDI_PROFILE=1
    ;;
  profile_bc)
    arm profile_bc cli GGML_GAUDI_PROFILE=1 GGML_GAUDI_Q8_KERNEL=$BC
    ;;
  # ---- item 0: per-launch build/stage/submit/wait census ----
  census_ctl)
    arm census_ctl cli GGML_GAUDI_LAUNCH_TIMING=1
    ;;
  census_bc)
    arm census_bc cli GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_Q8_KERNEL=$BC
    ;;
  *)
    echo "usage: $0 {attest|shapes_ctl_first|shapes_bc_first|profile_ctl|profile_bc|census_ctl|census_bc}"
    exit 1
    ;;
esac
