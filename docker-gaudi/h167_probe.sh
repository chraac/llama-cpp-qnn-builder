#!/bin/bash
# h167 probe arms — GDN work-class ablations vs the shipped body.
#
# Item 0 (card-free, PASS): five timing-only ablation ELFs compile at the
# shipped flag set with the removed class absent from the row loop and the rest
# intact, 0 VLM / 0 spill / IRF <= 34; the shipped control reproduces
# 26 VRF / 26 IRF / 0 SLM / 0 VLM in the same run.
#   arm             VRF IRF SLM VLM  row loop (words/row; pair = 2 rows)  absence
#   shipped (ctl)    26  26   0   0   51 cw/row, 4 ld, 6 st (2 partial)/pair  —
#   gdn_abl_load     26  25   0   0   50.5 cw/row, 0 ld, 6 st (2 partial)  row ld_tnsr 0
#   gdn_abl_state    24  23   0   0   50.5 cw/row, 4 ld, 2 st (partial)    full state st 0
#   gdn_abl_attn     26  22   0   0   56 cw/row, 4 ld, 4 st, 0 partial     st_tnsr_partial 0
#   gdn_abl_reduce   20  26   0   0   26 cw/row, 4 ld, 6 st (2 partial)    mov_dg/shuffle 0
#   gdn_abl_skeleton 12   8   0   0   3.5 cw/row, 1 mul + 1 st per pair    loop floor
# ELFs are selected by GGML_GAUDI_GDN_KERNEL (read once by gaudi-ops.cpp; the
# loader strips ggml_ and appends _gaudi2.o). It is set with `env VAR=...`
# inside the container, so it needs no compose --env allowlist.
#
# Arms (one container invocation per case; a 27B load costs ~2 GiB/s of the
# host's 14 GB, so no case below carries more than TWO 27B loads):
#   free  : MUL_MAT op gate (no model) — the shipped-arm op check
#   pp32a : 27B pp32 shipped, load                        (2 loads)
#   pp32b : 27B pp32 state, attn                          (2 loads)
#   pp32c : 27B pp32 reduce, skeleton                     (2 loads)
#   rev   : 27B pp32 <k1>, <k2> in the ORDER GIVEN        (2 loads)
#           second pass on the two largest first-pass deltas: pass them in the
#           reverse of their first-pass order, e.g.
#             h167_probe.sh rev ggml_gdn_abl_load ggml_gdn_abl_state
#   text  : 27B greedy text, shipped + Q8 trace, then the MUL_MAT check
#           (1 load)
#   ctl   : repeat the shipped control alone (1 load) if a baseline drifts
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
M27=models/Qwen3.8-27B-q4.gguf
SHIPPED=ggml_gated_delta_net_f32
LOAD=ggml_gdn_abl_load
STATE=ggml_gdn_abl_state
ATTN=ggml_gdn_abl_attn
REDUCE=ggml_gdn_abl_reduce
SKELETON=ggml_gdn_abl_skeleton
CLAIM_ENV="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1"

arm() {
  name=$1
  shift
  echo "=== arm $name ==="
  "$@" 2>&1 | tee "$OUT/h167_${name}.${REV}.log"
  st=${PIPESTATUS[0]}
  echo "=== arm $name exit $st ==="
  return 0
}

bench32() {  # $1 label, $2 kernel name
  arm "bench32_$1" env $CLAIM_ENV GGML_GAUDI_GDN_KERNEL="$2" \
    ./llama-bench -m "$M27" -p 32 -n 0 -ngl 99 -nkvo 0 -r 3 -lm dio
}

case "${1:-}" in
  free)
    # op gate only; no model load
    arm mulmat ./test-backend-ops -o MUL_MAT
    ;;
  pp32a) bench32 ctl "$SHIPPED"; bench32 load "$LOAD" ;;
  pp32b) bench32 state "$STATE"; bench32 attn "$ATTN" ;;
  pp32c) bench32 reduce "$REDUCE"; bench32 skeleton "$SKELETON" ;;
  rev)
    # second pass on the two largest deltas, ORDER GIVEN (pass them reversed).
    # Label both arms with both names: a bare `rev2_<k2>` collides across two
    # rev containers whose second arm is the same control, and the second
    # container overwrote the first's log (h167 run, 2026-11-11).
    bench32 "rev1_${2##ggml_}_then_${3##ggml_}" "$2"
    bench32 "rev2_${2##ggml_}_then_${3##ggml_}" "$3"
    ;;
  text)
    # the shipped arm's engagement proof: llama-cli -v so the launcher's
    # Q8_TRACE line is not filtered (llama-bench suppresses INFO logs).
    arm text_shipped env $CLAIM_ENV GGML_GAUDI_Q8_TRACE=1 \
      GGML_GAUDI_GDN_KERNEL="$SHIPPED" \
      ./llama-cli -m "$M27" -c 512 -p "The capital of France is" -n 32 \
        -ngl 99 -nkvo -lm dio --temp 0 -st -v \
        > "$OUT/h167_text_shipped.${REV}.out" 2> "$OUT/h167_text_shipped.${REV}.log"
    echo "=== arm text_shipped exit $? ==="
    grep -v '^\[ Prompt:' "$OUT/h167_text_shipped.${REV}.out" | md5sum \
      | tee -a "$OUT/h167_text_shipped.${REV}.log"
    echo -n "trace entries for $SHIPPED: "
    grep -c "launch trace: ${SHIPPED} entry" "$OUT/h167_text_shipped.${REV}.log" \
      | tee -a "$OUT/h167_text_shipped.${REV}.log"
    # the shipped-arm op check (no model load)
    arm mulmat ./test-backend-ops -o MUL_MAT
    ;;
  ctl)
    bench32 ctl "$SHIPPED"
    ;;
  *)
    echo "usage: $0 free|pp32a|pp32b|pp32c|rev <k1> <k2>|text|ctl"
    exit 1
    ;;
esac
