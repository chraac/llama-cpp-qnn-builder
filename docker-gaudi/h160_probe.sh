#!/bin/bash
# h160 — the ladder follow-ups: chain-splits where the skeleton binds.
#
# Item 0: re-earn the f32 mac arm. The 2026-11-11 ladder's f32_mac arm read
#   e7 = 16 (vs 385 M) because ABL_MAC built a NON-accumulating add
#   (`acc = add(w, a)`), so tpc-clang deleted the k loop -- the arm measured a
#   dead body, not a fast one. The body is now `acc = add(acc, add(w, a))`:
#   both loads stay live and the loop survives. A healthy e7 (>= ~1/cy, i.e.
#   millions per launch) is the gate; only then quote the number.
#
# Item 1: the q4_0 chain split (ABL_CHAINS=2/4 on the zp body) CLOSED
#   PRE-CARD at the build's counted gate: both arms compile at 40 VRF with
#   10496 B of spilled VLM (82 instructions) -- the zp body's four f64
#   accumulators + unpack live set leave no register headroom. VLM spill is
#   sim-invisible and garbage on the card, so the ELFs are budgeted as NOT for
#   dispatch and this script never launches them. No card time was spent.
#
# Item 2: both-gone arms (ABL_WTS=1 ABL_ACT=1) make the skeletons MEASURED.
#   f32_gone runs in f32_ladder; q4_gone is its own arm.
#
# Item 3 (f16/bf16 family) is NOT in this script -- only if the round has room.
#
# Model loads: none -- every arm here is model-free (SPMU fixtures only).
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"

arm() {
  name=$1
  shift
  echo "=== arm $name ==="
  "$@" 2>&1 | tee "$OUT/h160_${name}.${REV}.log"
  st=${PIPESTATUS[0]}
  echo "=== arm $name exit $st ==="
  return 0
}

# one SPMU sample row: `sweep 7 | <idle> | <run> | ...` + the stimulus line
spmu() {  # then env pairs
  env GAUDI_SPMU_SWEEP=24 GAUDI_SPMU_RUNS=100 "$@" ./gaudi-bringup spmu_probe 2>&1 \
    | grep -E "sweep +7 \||stimulus: kernel"
}

q4() {  # $1 = tag, $2 = K, $3 = N, then env pairs
  local tag=$1 k=$2 n=$3; shift 3
  echo "===== q4_${tag} K=$k N=$n ====="
  spmu GAUDI_SPMU_STIM=q4x GAUDI_Q4X_K=$k GAUDI_Q4X_N=$n "$@"
}

q4_zp_arm()  { q4 "$1" "$2" "$3" GAUDI_SPMU_Q4X_BODY=q4_0_zp; }
# the gone arm is wrong arithmetic: perf-only
q4_probe()   { local tag=$1 k=$2 n=$3 body=$4; q4 "$tag" "$k" "$n" \
                 GAUDI_Q4X_NOSCHECK=1 GAUDI_SPMU_Q4X_KERNEL="$body"; }

f32() {  # $1 = tag, then env pairs
  local tag=$1; shift
  echo "===== f32_${tag} ====="
  spmu GAUDI_SPMU_STIM=gemv GAUDI_GEMV_K=14336 GAUDI_GEMV_N=4096 "$@"
}

case "${1:-}" in
  attest)
    arm attest ./gaudi-bringup smoke
    ;;
  # ---- item 0: re-earn the f32 mac arm; the f32 ladder re-priced ----
  f32_ladder)
    f32 base
    f32 wts  GAUDI_SPMU_GEMV_KERNEL=ggml_gemv_f32_abl_wts
    f32 act  GAUDI_SPMU_GEMV_KERNEL=ggml_gemv_f32_abl_act
    f32 mac  GAUDI_SPMU_GEMV_KERNEL=ggml_gemv_f32_abl_mac
    f32 gone GAUDI_SPMU_GEMV_KERNEL=ggml_gemv_f32_abl_gone
    ;;
  # ---- item 1 CLOSED PRE-CARD: the q4_0 chain split spills 10496 B VLM ----
  # (c2/c4 compile at 40 VRF + 82 VLM instructions; the ELFs are recorded in
  #  spill_budgets.cmake as NOT for dispatch and are never launched. No card.)
  #
  # ---- item 2: the both-gone skeletons (q4_0 here; f32 in f32_ladder) ----
  q4_gone)
    for shape in "14336 4096" "5120 1024"; do
      set -- $shape
      q4_zp_arm zp "$1" "$2"
      q4_probe  gone "$1" "$2" ggml_gemv_q4_0_abl_gone
    done
    ;;
  # ---- closeout ----
  closeout)
    arm closeout_1b_q8 env ./llama-bench -m models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf \
      -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio -v
    arm closeout_mulmat sh -c 'cp ./test-backend-ops /tmp/tbo && chmod +x /tmp/tbo && \
      GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
      /tmp/tbo test -b GAUDI0 -o MUL_MAT'
    arm closeout_det env P1_MODEL=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf \
      P1_RUNS=8 P1_TOK=64 ./p1_race.sh -c 512
    ;;
  *)
    echo "usage: $0 {attest|f32_ladder|q4_gone|closeout}"
    exit 1
    ;;
esac
