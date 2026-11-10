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
#
# h157 rev 2: the five cells are NOT in make_test_cases_perf() at 6108dfe16
# (only 4096x14336 and 4096x4096 are registered), so `-p` erased every case
# and the perf run measured nothing. They now come from h157_shapes.cases via
# --test-file; shapes_validate proves the file parses and yields five rows
# before any diet arm runs.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
M1B=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
BC=ggml_gemv_q8_0_lanes_bc
CASES=/mnt/build_gaudi/h157_shapes.cases
if [ ! -f "$CASES" ]; then
  echo "ERROR: $CASES missing (stage docker-gaudi/h157_shapes.cases into build_gaudi/)"
  exit 1
fi

arm() {
  name=$1
  shift
  echo "=== arm $name ==="
  "$@" 2>&1 | tee "$OUT/h157_${name}.${REV}.log"
  st=${PIPESTATUS[0]}
  echo "=== arm $name exit $st ==="
  return 0
}

# the 1B's real weight shapes: label, M (output rows), K (reduction), cases-file tag
SHAPES=(
  "attn_qo     2048  2048 q8_gemv_k2048_m2048_n1"     # attn_q / attn_output
  "attn_kv      512  2048 q8_gemv_k2048_m512_n1"      # attn_k / attn_v
  "ffn_gateup  8192  2048 q8_gemv_k2048_m8192_n1"     # ffn_gate / ffn_up
  "ffn_down    2048  8192 q8_gemv_k8192_m2048_n1"
  "output    128256  2048 q8_gemv_k2048_m128256_n1"   # tied token_embd
)

shape_arm() {  # $1 = order tag, $2 = label, $3 = cases tag, $4 = ctl|bc
  local tag=$1 label=$2 ctag=$3 which=$4
  if [ "$which" = bc ]; then
    arm "shapes_${tag}_${label}_bc" env GGML_GAUDI_Q8_KERNEL=$BC \
      ./test-backend-ops perf -o MUL_MAT --test-file "$CASES" -p "$ctag"
  else
    arm "shapes_${tag}_${label}_ctl" ./test-backend-ops perf -o MUL_MAT --test-file "$CASES" -p "$ctag"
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
  shapes_validate)
    # control only, whole file: MUST print five "runs - ... us/run" rows
    # before any diet arm is allowed to run.
    arm shapes_validate ./test-backend-ops perf -o MUL_MAT --test-file "$CASES"
    ;;
  shapes_ctl_first)
    for s in "${SHAPES[@]}"; do
      read -r label m k ctag <<< "$s"
      shape_arm ctlfirst "$label" "$ctag" ctl
      shape_arm ctlfirst "$label" "$ctag" bc
    done
    ;;
  shapes_bc_first)
    # the whole set reversed: last shape first, diet before control
    for (( i = ${#SHAPES[@]} - 1; i >= 0; i-- )); do
      read -r label m k ctag <<< "${SHAPES[$i]}"
      shape_arm bcfirst "$label" "$ctag" bc
      shape_arm bcfirst "$label" "$ctag" ctl
    done
    ;;
  # ---- engagement: the seam must actually select the diet body ----
  trace_ctl)
    arm trace_ctl env GGML_GAUDI_Q8_TRACE=1 ./test-backend-ops perf -o MUL_MAT \
      --test-file "$CASES" -p q8_gemv_k2048_m512_n1
    ;;
  trace_bc)
    arm trace_bc env GGML_GAUDI_Q8_KERNEL=$BC GGML_GAUDI_Q8_TRACE=1 ./test-backend-ops \
      perf -o MUL_MAT --test-file "$CASES" -p q8_gemv_k2048_m512_n1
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
  # control body, both instruments: Q8_TRACE prints one line per graph_compute,
  # so the census buckets can be divided by the real graph count
  census_trace)
    arm census_trace cli GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_LAUNCH_TIMING=1
    ;;
  *)
    echo "usage: $0 {attest|shapes_validate|shapes_ctl_first|shapes_bc_first|trace_ctl|trace_bc|profile_ctl|profile_bc|census_ctl|census_bc|census_trace}"
    exit 1
    ;;
esac
