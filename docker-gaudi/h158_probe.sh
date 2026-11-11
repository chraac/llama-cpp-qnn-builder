#!/bin/bash
# h158 — ship the q8 `_bc` body where it wins: a shape gate, not a diet.
#
# The gate (dev 8bde20a27) is a pure predicate over (n_tok, nrb, k):
#   n_tok == 1 && (nrb <= 2 || k >= 4096)
# from h157's five deployed-shape rows. It is wired into dispatch only after
# the boundary sweep below validates it; until then, the sweep's arms name
# their bodies explicitly, so the arms are independent of the default.
#
# sweep_* : the (k, items) grid, n=1, control vs diet, both arm orders.
#   control = GGML_GAUDI_Q8_KERNEL=ggml_gemv_q8_0_lanes (explicit: also the
#             control once the gate is the default)
#   diet    = GGML_GAUDI_Q8_KERNEL=ggml_gemv_q8_0_lanes_bc
# Cases come from h158_shapes.cases (20 cells: k in {2048,4096,8192,14336}
# x items in {2,4,8,32,128}, m = items*256). Validated by sweep_validate,
# which MUST print 20 `runs -` rows before any diet arm runs.
#
# e2e_*   : 1B Q8_0 `-p 32 -n 16` (pp32 and tg16 in one load), reversed pairs.
#   gate = shipped default (no env), control = all-lanes explicit.
#   pp32 must not move (decode-only gate).
#
# Load budget: each e2e arm is one 1B load; a pair is two. The trace arms are
# two more 1B loads. Six loads total -- all 1B, no 27B.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
M1Q8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1K=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
LANES=ggml_gemv_q8_0_lanes
BC=ggml_gemv_q8_0_lanes_bc
CASES=/mnt/build_gaudi/h158_shapes.cases
if [ ! -f "$CASES" ]; then
  echo "ERROR: $CASES missing (stage docker-gaudi/h158_shapes.cases into build_gaudi/)"
  exit 1
fi

arm() {
  name=$1
  shift
  echo "=== arm $name ==="
  "$@" 2>&1 | tee "$OUT/h158_${name}.${REV}.log"
  st=${PIPESTATUS[0]}
  echo "=== arm $name exit $st ==="
  return 0
}

# the 20 cells, in file order (labels match the cases-file tags)
CELLS=$(grep -o 'q8_gemv_k[0-9]*_m[0-9]*_n1' "$CASES")

sweep_arm() {  # $1 order tag, $2 cell tag, $3 ctl|bc
  local tag=$1 cell=$2 which=$3
  if [ "$which" = bc ]; then
    arm "sweep_${tag}_${cell}_bc" env GGML_GAUDI_Q8_KERNEL=$BC \
      ./test-backend-ops perf -o MUL_MAT --test-file "$CASES" -p "$cell"
  else
    arm "sweep_${tag}_${cell}_ctl" env GGML_GAUDI_Q8_KERNEL=$LANES \
      ./test-backend-ops perf -o MUL_MAT --test-file "$CASES" -p "$cell"
  fi
}

bench() {  # then env pairs
  env "$@" ./llama-bench -m "$M1Q8" -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio -v
}

cli() {  # then env pairs
  env "$@" ./llama-cli -m "$M1Q8" -c 512 -p "The capital of France is" -n 16 \
    -ngl 99 -nkvo -lm dio --temp 0 -st -lv 4
}

# deterministic-text arm: clean stdout to its own file + an md5 to compare
# between the gate and the all-lanes control (both bodies are exact)
text_arm() {  # $1 tag, then env pairs
  local tag=$1; shift
  echo "=== arm text_${tag} ==="
  env "$@" ./llama-cli -m "$M1Q8" -c 512 -p "The capital of France is" -n 16 \
    -ngl 99 -nkvo -lm dio --temp 0 -st \
    > "$OUT/h158_text_${tag}.${REV}.out" 2> "$OUT/h158_text_${tag}.${REV}.log"
  echo "=== arm text_${tag} exit $? ==="
  md5sum "$OUT/h158_text_${tag}.${REV}.out" | tee -a "$OUT/h158_text_${tag}.${REV}.log"
}

case "${1:-}" in
  attest)
    arm attest ./gaudi-bringup smoke
    ;;
  # ---- item 1: the boundary sweep ----
  sweep_validate)
    # one control run over the whole file: MUST print 20 `runs -` rows
    arm sweep_validate env GGML_GAUDI_Q8_KERNEL=$LANES \
      ./test-backend-ops perf -o MUL_MAT --test-file "$CASES"
    ;;
  sweep_ctl_first)
    for cell in $CELLS; do
      sweep_arm ctlfirst "$cell" ctl
      sweep_arm ctlfirst "$cell" bc
    done
    ;;
  sweep_diet_first)
    # the whole grid reversed: last cell first, diet before control
    for cell in $(echo "$CELLS" | tac); do
      sweep_arm dietfirst "$cell" bc
      sweep_arm dietfirst "$cell" ctl
    done
    ;;
  # ---- item 2: the e2e A/B (gate is the default) ----
  e2e_gate_first)
    arm e2e_gatefirst_gate bench
    arm e2e_gatefirst_ctl  bench GGML_GAUDI_Q8_KERNEL=$LANES
    ;;
  e2e_ctl_first)
    arm e2e_ctlfirst_ctl  bench GGML_GAUDI_Q8_KERNEL=$LANES
    arm e2e_ctlfirst_gate bench
    ;;
  # ---- engagement: which body did each shape take? ----
  trace_gate)
    arm trace_gate cli GGML_GAUDI_Q8_TRACE=1
    ;;
  trace_ctl)
    arm trace_ctl cli GGML_GAUDI_Q8_KERNEL=$LANES GGML_GAUDI_Q8_TRACE=1
    ;;
  # ---- numerics: both bodies are exact, so greedy text must be identical ----
  text_gate)
    text_arm gate
    ;;
  text_ctl)
    text_arm ctl GGML_GAUDI_Q8_KERNEL=$LANES
    ;;
  # ---- h159 item 1: price split-K at n=1 (the occupancy lever) ----
  # Control = the shipped default (gate on). The split-K arm forces the
  # splitk4 body for decode too (GGML_GAUDI_SPLITK=1), raising items per
  # launch at the cost of a second launch + reduce per GEMV.
  splitk_default_first)
    arm splitk_def_first_def bench
    arm splitk_def_first_sk  bench GGML_GAUDI_SPLITK=1
    ;;
  splitk_sk_first)
    arm splitk_sk_first_sk  bench GGML_GAUDI_SPLITK=1
    arm splitk_sk_first_def bench
    ;;
  # ---- closeout regressions ----
  closeout)
    arm closeout_q8 bench
    arm closeout_q4k env ./llama-bench -m "$M1K" -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio -v
    arm closeout_mulmat sh -c 'cp ./test-backend-ops /tmp/tbo && chmod +x /tmp/tbo && \
      GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
      /tmp/tbo test -b GAUDI0 -o MUL_MAT'
    arm closeout_det env P1_MODEL="$M1Q8" P1_RUNS=8 P1_TOK=64 ./p1_race.sh -c 512
    ;;
  *)
    echo "usage: $0 {attest|sweep_validate|sweep_ctl_first|sweep_diet_first|e2e_gate_first|e2e_ctl_first|trace_gate|trace_ctl|text_gate|text_ctl|splitk_default_first|splitk_sk_first|closeout}"
    exit 1
    ;;
esac
