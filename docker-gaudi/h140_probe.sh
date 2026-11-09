#!/bin/bash
# h140 item 0 probe — the q4_0 ladder NaN cause, CPU-side.
# Every arm is model-free and CPU-backend-only (the attest arm boots the
# device container so the hlthunk launcher line proves the run is real).
# The `--` command is split on ; | && by run_device.sh, so one arm per
# invocation; `all` runs them in order inside ONE container.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
LADDER=h135_mulmat_ladder.cases

arm() {
  name=$1
  shift
  echo "=== arm $name ==="
  "$@" 2>&1 | tee "$OUT/h140_${name}.${REV}.log"
  st=${PIPESTATUS[0]}
  log="$OUT/h140_${name}.${REV}.log"
  nn=$(grep -c "NaN at index" "$log" 2>/dev/null || true)
  mm=$(grep -c '\[MUL_MAT\]' "$log" 2>/dev/null || true)
  no=$(grep -c '\[NONE\]' "$log" 2>/dev/null || true)
  echo "=== arm $name exit $st nan_lines ${nn:-0} mulmat_lines ${mm:-0} none_lines ${no:-0} ==="
  return 0
}

case "${1:-}" in
  attest)
    arm attest ./gaudi-bringup smoke
    ;;
  cpu_ladder)
    arm cpu_ladder ./test-backend-ops test -o MUL_MAT -b CPU --test-file $LADDER
    ;;
  cpu_k32)
    arm cpu_k32 ./test-backend-ops test -o MUL_MAT -b CPU --test-file h140_k32.cases
    ;;
  cpu_nb)
    arm cpu_nb ./test-backend-ops test -o MUL_MAT -b CPU --test-file h140_nb.cases
    ;;
  cpu_ksweep)
    arm cpu_ksweep ./test-backend-ops test -o MUL_MAT -b CPU --test-file h140_ksweep.cases
    ;;
  cpu_f16)
    arm cpu_f16 ./test-backend-ops test -o MUL_MAT -b CPU --test-file h133_f16_mulmat.cases
    ;;
  cpu_f32src)
    arm cpu_f32src ./test-backend-ops test -o MUL_MAT -b CPU --test-file h140_f32src.cases
    ;;
  all)
    arm attest ./gaudi-bringup smoke
    arm cpu_ladder ./test-backend-ops test -o MUL_MAT -b CPU --test-file $LADDER
    arm cpu_k32 ./test-backend-ops test -o MUL_MAT -b CPU --test-file h140_k32.cases
    arm cpu_nb ./test-backend-ops test -o MUL_MAT -b CPU --test-file h140_nb.cases
    arm cpu_ksweep ./test-backend-ops test -o MUL_MAT -b CPU --test-file h140_ksweep.cases
    arm cpu_f16 ./test-backend-ops test -o MUL_MAT -b CPU --test-file h133_f16_mulmat.cases
    arm cpu_f32src ./test-backend-ops test -o MUL_MAT -b CPU --test-file h140_f32src.cases
    ;;
  card_shipped)
    # item 1 arm A: the shipped prefill q4_0 body on the h135 ladder
    arm card_shipped ./test-backend-ops test -o MUL_MAT -b GAUDI0 --test-file $LADDER
    ;;
  card_pre_diet)
    # item 1 arm B: pre-diet control. The plan names ggml_gemv_q4_0_lanes, but
    # every ladder case has n>=8 so dispatch takes the n_tok>=4 tile
    # (gaudi-ops.cpp:3689) -> the correct control is ..._lanes_tok4.
    arm card_pre_diet env GGML_GAUDI_Q4_TOK_KERNEL=ggml_gemv_q4_0_lanes_tok4 \
      ./test-backend-ops test -o MUL_MAT -b GAUDI0 --test-file $LADDER
    ;;
  card_csplit)
    # item 1 arm C: the h138 column-split alternate
    arm card_csplit env GGML_GAUDI_Q4_TOK_KERNEL=ggml_gemv_q4_0_lanes_tok_zw4_csplit \
      ./test-backend-ops test -o MUL_MAT -b GAUDI0 --test-file $LADDER
    ;;
  card_all)
    # item 2: the f16 MUL_MAT ladder. A = default (the wide f16a body),
    # B = GGML_GAUDI_WIDE_ACT=0 (the narrow f16 body). `env` inside the
    # container so the compose allowlist is not involved.
    arm f16_default ./test-backend-ops test -o MUL_MAT -b GAUDI0 --test-file h133_f16_mulmat.cases
    arm f16_wide_act_off env GGML_GAUDI_WIDE_ACT=0 \
      ./test-backend-ops test -o MUL_MAT -b GAUDI0 --test-file h133_f16_mulmat.cases
    ;;
  card_gemv)
    # item 2 decode arm: n_tok=1 is the only shape that dispatches the narrow
    # (WIDE_ACT=0, gemv_f16) / wide (gemv_f16a) f16 GEMV bodies.
    arm f16_gemv_default ./test-backend-ops test -o MUL_MAT -b GAUDI0 --test-file h140_f16_gemv.cases
    arm f16_gemv_wide_act_off env GGML_GAUDI_WIDE_ACT=0 \
      ./test-backend-ops test -o MUL_MAT -b GAUDI0 --test-file h140_f16_gemv.cases
    ;;
  *)
    echo "usage: h140_probe.sh attest|cpu_ladder|cpu_k32|cpu_nb|cpu_ksweep|cpu_f16|cpu_f32src|card_shipped|card_pre_diet|card_csplit|all|card_all|card_gemv"
    exit 1
    ;;
esac
