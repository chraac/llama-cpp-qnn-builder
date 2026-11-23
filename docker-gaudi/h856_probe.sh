#!/bin/bash
# h856 -- the decode census. ONE small-model load (models/1B-F16.gguf, the fp16
# seam: NO MME_DT, NO F16_GEMM), one llama-cli decode. Coverage only: does a
# real llama.cpp decode MUL_MAT reach the MME claim and retire?
#
# Why this arm answers it (card-free pre-gate, 2026-11-23, PROCEED):
#   placement (ggml-gaudi.cpp:1404): the multi-token gate is SKIPPED when
#     x->ne[1]==1, so an f16 decode MUL_MAT is admitted unconditionally;
#   dispatch  (gaudi-ops.cpp:3338): mme_mul_mat_claim is tried FIRST, and has
#     no n_tok>=1 rejection (only dtype/contiguity/address gates, :2449-2474).
#   So the question is execution, not admission.
#
# Attribution (do NOT count the raw ENGAGED total):
#   `seam BOUND M=%u` prints M = shape.m = n_tok (gaudi-ops.cpp: "desc_shape
#   shape = { n_tok, n, k }"); `seam RETIRED M=` prints the same. ENGAGED does
#   NOT print M, so attribute it by ORDER: each claim attempt emits BOUND then
#   either RETIRED+ENGAGED or a STALL/error. The loader's placement probe only
#   fires for a >1-token BF16 weight with WEIGHT_ON_DEVICE, so it cannot fake an
#   M=1 here. The log's tail summary repeats lines; counts are taken from the
#   raw stream only (the whole log, deduped by nothing -- the run prints each
#   line once; the summary block is written AFTER the raw section and is also
#   counted by grep, so _count_raw strips it).
#
# FALSIFIERS (from the plan):
#   BOUND M=1 count 0                      => NOT-ENGAGED (a coverage answer)
#   BOUND M=1 present, no following
#       ENGAGED/RETIRED                    => reached-but-wedged (name the wall)
#   BOUND M=1 + ENGAGED                    => ENGAGED (count + per-token behaviour)
#
# The transport is expected incomplete (h848 copy CS / h849 group CS never
# complete; GGML_GAUDI_GROUP_SKIP_RESET=1 suppresses the 30 s TDR so the run
# survives). The 1B graph has ~100 f16 MUL_MATs per pass; the h840 sched-f16-on
# population retired 3 then hit `submit_at: ioctl failed ... Device or resource
# busy` (qid 0). Expect a wedge; the budget kill is NOT a fault.
#
# Usage: h856_probe.sh            (one load; H856_BUDGET=<sec> default 420)
#
# h856b (the corrected load, coordinator-authorized): the first attempt used the
# brief's `-b 1 -ub 1` and ABORTED before any graph node --
# `common_context_can_seq_rm` (common/common.cpp:1609->1631) always evals 2 tokens
# and common_batch's capacity is llama_n_batch(ctx) (src/llama-batch.cpp:1342), so
# with n_batch=1 the 2nd add returns -1 and GGML_ABORTs at common.cpp:2292. The
# corrected arm is `-b 2 -ub 2`: it clears the seq_rm guard AND restores the
# plan's M=1-is-decode separation (the prompt ubatch is M=2, off-device because
# no F16_GEMM, so every BOUND M=1 is a decode node).
set -u
[ -d /mnt/build_gaudi ] || { echo "h856: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1

CLI=./llama-cli; [ -f "$CLI" ] || CLI=./bin/llama-cli
[ -f "$CLI" ] || { echo "h856: llama-cli not found" >&2; exit 1; }
chmod +x "$CLI" 2>/dev/null || true
MODEL=models/1B-F16.gguf
[ -f "$MODEL" ] || { echo "h856: $MODEL not found (the card keeps its own models/)" >&2; exit 1; }

BUDGET="${H856_BUDGET:-420}"
LOG="$OUT/h856_census.${REV}.log"
RAW="$OUT/h856_census.raw.${REV}.log"

ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI'
STALL_RE='seam STALL|did not drain|did not reach|no C scratch|cast failed|weight has no device|opening device|no usable device'

# THE ARM (brief, verbatim) + two instrumentation-only additions:
#   -lv 3 : llama-cli defaults to LOG_LEVEL_ERROR; `seam ENGAGED` is GGML_LOG_INFO
#           and would be dropped. (BOUND/RETIRED/STALL are fprintf(stderr) and
#           arrive either way.)
#   -p "Hello" : without a prompt llama-cli reads stdin; </dev/null is EOF and it
#           exits before generating. -p forces exactly one prompt+generation.
# No MME_DT (1B-F16 is the fp16 seam) and no F16_GEMM (f16 prefill stays off-device).
ENV=( GGML_GAUDI_MME_MUL_MAT=1
      GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1 GGML_GAUDI_STAGING_CG=1
      GGML_GAUDI_BATCH_WAIT=words GGML_GAUDI_CCB_AREA=host_shared
      GGML_GAUDI_MME_STATIC_OPCODE=sfg GGML_GAUDI_CS_TIMEOUT_S=900
      GGML_GAUDI_CLAIM_SCOPED_DRAIN=1 GGML_GAUDI_STAGING_CG_WAIT=1
      GGML_GAUDI_GROUP_SKIP_RESET=1 )

{
    echo "=== h856 census @ rev=$REV $(date -u +%FT%TZ) budget=${BUDGET}s ==="
    echo "env: ${ENV[*]}"
    echo "cmd: $CLI -m $MODEL -ngl 99 -nkvo -c 512 -b 2 -ub 2 -n 4 --temp 0 --no-warmup -p Hello -lv 3"
    echo "host: $(hostname)  model: $(ls -l "$MODEL" | awk '{print $5}') bytes  dev: $(ls -l /dev/accel* 2>/dev/null | tr '\n' ' ')"
} >"$LOG" 2>&1

linebuf=""
command -v stdbuf >/dev/null 2>&1 && linebuf="stdbuf -oL -eL"
$linebuf env "${ENV[@]}" "$CLI" -m "$MODEL" -ngl 99 -nkvo -c 512 -b 2 -ub 2 \
    -n 4 --temp 0 --no-warmup -p "Hello" -lv 3 </dev/null >"$RAW" 2>&1 &
pid=$!
( sleep "$BUDGET"; kill -9 "$pid" 2>/dev/null ) & wd=$!
t0=$(date +%s)
while kill -0 "$pid" 2>/dev/null; do
    st=$(ps -o stat= -o pcpu= -p "$pid" 2>/dev/null | tr -s ' ')
    [ -n "$st" ] && echo "[h856-watch] t=$(( $(date +%s) - t0 ))s stat/cpu=$st" >>"$LOG"
    sleep 3
done
wait "$pid"; rc=$?
kill "$wd" 2>/dev/null
wall=$(( $(date +%s) - t0 ))
cat "$RAW" >>"$LOG"

# ---- analysis: the raw stream only (everything before the appended summary) ----
# the summary is appended AFTER $RAW, so the counts below are over the whole log;
# every count label is printed once, so a reader can re-derive them with grep.
n_bound1=$(grep -ac 'seam BOUND M=1 ' "$RAW")
n_boundgt=$(grep -ac 'seam BOUND M=' "$RAW"); n_boundgt=$(( n_boundgt - n_bound1 ))
n_ret1=$(grep -ac 'seam RETIRED M=1 ' "$RAW")
n_retgt=$(grep -ac 'seam RETIRED M=' "$RAW"); n_retgt=$(( n_retgt - n_ret1 ))
n_eng=$(grep -ac 'mme-mulmat seam ENGAGED' "$RAW")
n_stall=$(grep -acE 'seam STALL' "$RAW")
n_drain=$(grep -acE 'did not drain|did not reach' "$RAW")
n_ebusy=$(grep -ac 'submit_at: ioctl failed' "$RAW")
n_ebusy_res=$(grep -ac 'Device or resource busy' "$RAW")
n_msg=$(grep -ac 'mme-mulmat seam:' "$RAW")
n_transport_err=$(grep -acE 'seam: (submit|GGML_GAUDI_MME_CG|activation cast|no C scratch|weight has no device)' "$RAW")
n_fault=$(grep -acE "$FAULT_RE" "$RAW")
n_attr=$(grep -ac "$ATTR" "$RAW")
n_nodev=$(grep -ac 'no usable device\|MOCK launcher' "$RAW")
n_mock=$(grep -ac 'MOCK launcher' "$RAW")
n_prompt_eval=$(grep -ac 'prompt eval time\|eval time' "$RAW")
n_dt=$(grep -ac 'type *=.*F16\|F16  ' "$RAW")
n_tok_line=$(grep -ac 'llama_perf_context_print\|tokens per second' "$RAW")

{
    echo "---- h856 census summary rev=$REV rc=$rc wall=${wall}s ----"
    echo "attest: $(grep -a "$ATTR" "$RAW" | head -1)"
    echo "real-device lines: $(( n_attr ))  no-usable-device/mock: $(( n_nodev + n_mock ))"
    echo "BOUND   M=1 : $n_bound1     M>1 : $n_boundgt"
    echo "RETIRED M=1 : $n_ret1     M>1 : $n_retgt"
    echo "seam ENGAGED: $n_eng   (GGML_LOG_INFO -- needs -lv 3)"
    echo "STALL: $n_stall   drain-not-reached: $n_drain   seam-errors(other): $n_transport_err"
    echo "EBUSY submit_at: $n_ebusy   Device-or-resource-busy: $n_ebusy_res   fault-re: $n_fault"
    echo "seam lines (BOUND/RETIRED/STALL/errors): $n_msg   eval-timing lines: $n_prompt_eval   perf lines: $n_tok_line"
    echo
    echo "--- ordered claim events (first 40, M / wall / wall-name) ---"
    grep -aE 'seam BOUND|seam RETIRED|seam ENGAGED|seam STALL|mme-mulmat seam:' "$RAW" \
        | sed -E 's/A=0x[0-9a-f]+ B=0x[0-9a-f]+ C=0x[0-9a-f]+ C1=0x[0-9a-f]+ //; s/cb0=0x[0-9a-f]+ md5_0=[0-9a-f]+ cb1=0x[0-9a-f]+ md5_1=[0-9a-f]+ ssc=[0-9]+//' \
        | head -40 | sed 's/^/    /'
    echo
    echo "--- generated text (llama-cli output, tail) ---"
    grep -avE '^(ggml-gaudi:|\[h856-watch\]|llama_|load_|print_info|common_|build:|main:|init:)' "$RAW" \
        | grep -avE '^\s*$' | tail -8 | sed 's/^/    /'
    echo
    echo "--- eval / timing lines ---"
    grep -aE 'prompt eval time|eval time|tokens per second|llama_perf' "$RAW" | tail -10 | sed 's/^/    /'
    echo
    echo "--- wall-name witnesses ---"
    grep -aE 'submit_at: ioctl failed|Device or resource busy|no usable device|seam STALL|did not drain|did not reach|CS .*not completed|cs_timedout|reset' "$RAW" \
        | sort | uniq -c | sort -rn | head -10 | sed 's/^/    /'
    echo
    echo "--- last 8 raw lines ---"
    tail -8 "$RAW" | sed 's/^/    /'
} | tee -a "$LOG"

# verdict helper (a reading, not a decision -- the census line is the report's)
verdict="undetermined"
if [ "$n_eng" -gt 0 ] && [ "$n_bound1" -gt 0 ]; then
    verdict="ENGAGED (BOUND M=1=$n_bound1, ENGAGED=$n_eng, RETIRED M=1=$n_ret1)"
elif [ "$n_bound1" -gt 0 ]; then
    verdict="reached-but-wedged (BOUND M=1=$n_bound1, ENGAGED=0, RETIRED M=1=$n_ret1)"
elif [ "$n_attr" -gt 0 ]; then
    verdict="NOT-ENGAGED (attested device, BOUND M=1=0)"
else
    verdict="NOT-ATTESTED (no card line -- discard: fd=-1 / reset window)"
fi
echo "h856 reading: $verdict" | tee -a "$LOG"
echo "log=$LOG raw=$RAW"
exit 0
