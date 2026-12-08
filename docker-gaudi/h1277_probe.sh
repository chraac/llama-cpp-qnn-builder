#!/bin/bash
# h1277 item 1 -- the 1B flagless census after the 12-name retirement.
# Flagless (every inherited GGML_GAUDI_* removed), 1 load, no scal pass.
#   census1b : traced -n 2 (Q8_TRACE + OP_TRACE, PASS_CACHE=0), -v
#              -> launch_census.py table + GATE, plus the 12 retired-name counts.
set -u
WANT_REV="${1:-}"; PART="${2:-census1b}"
[ -n "$WANT_REV" ] || { echo "usage: $0 <rev> [census1b]" >&2; exit 1; }
[ "$PART" = census1b ] || { echo "bad part '$PART'" >&2; exit 2; }
[ -d /mnt/build_gaudi ] || { echo "not in container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null | tr -d '\r\n')"
case "$REV" in "$WANT_REV"*) ;; *) echo "rev '$REV' != '$WANT_REV*'" >&2; exit 1 ;; esac
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT"
export LD_LIBRARY_PATH="/mnt/build_gaudi:${LD_LIBRARY_PATH:-}"
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
PROMPT="The capital of France is"
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|completion STALLED|Device or resource busy|hlthunk_device_memory_alloc failed|spills to VLM|no usable device|segmentation|PAGE_FAULT|ggml_abort|kernel ELF not found'
RETIRED="gemv_q4_0_blk128c4 gemv_q4_0_blk128half stage0_blk128 stage1_blk128 stage2_blk128 stage3_blk128 stage4_blk128 stage5_blk128 stage6_blk128 stage7_blk128 stage9_blk128 stage10_blk128"
note() { echo "$@" | tee -a "$LOG"; }
LOG="$OUT/h1277_probe_${PART}.$REV.log"; : > "$LOG"
UNSET_ARGS=()
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do UNSET_ARGS+=(-u "$_k"); done
UNSET_ARGS+=(-u GAUDI_SUBMIT)
BASE_ENV=(GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_REQUIRE_LUTS=1 \
          GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_REQUIRE_DEVICE=1)
TRACE_ENV=(GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1 GGML_GAUDI_PASS_CACHE=0)
[ -f kernels/tpc_func_lut.bin ] && [ -f kernels/tpc_func_lut32.bin ] || { echo "LUT incomplete" >&2; exit 1; }
[ -f "$M1" ] || { echo "missing $M1" >&2; exit 1; }
TOOLS="${H1277_TOOLS:-/mnt/build_gaudi/h1277_tools}"

so="$OUT/h1277_1b_stdout.$REV.log"; se="$OUT/h1277_1b_stderr.$REV.log"
note "== census1b flagless (-n 2, --ignore-eos, Q8_TRACE+OP_TRACE, PASS_CACHE=0) $(date -u +%FT%TZ) load=$(awk '{print $1}' /proc/loadavg)"
env "${UNSET_ARGS[@]}" "${BASE_ENV[@]}" "${TRACE_ENV[@]}" ./llama-cli -m "$M1" -c 512 -p "$PROMPT" \
    -n 2 --ignore-eos -ngl 99 --temp 0 -st -v > "$so" 2> "$se"
rc=$?
note "  census1b rc=$rc stdout=$(stat -c %s "$so") B stderr=$(stat -c %s "$se") B"
grep -aq '\[gaudi-device\] hlthunk launcher: card' "$se" || { echo "  !! NO ATTESTATION" >&2; exit 1; }
grep -aq '\[gaudi-device\] MOCK launcher' "$se" && { echo "  !! MOCK" >&2; exit 1; }
if grep -aqE "$FAULT_RE" "$se"; then echo "  !! FAULT:" >&2; grep -aEm3 "$FAULT_RE" "$se" >&2; exit 1; fi
cat "$so" > "$OUT/h1277_1b_trace.$REV.log"; cat "$se" >> "$OUT/h1277_1b_trace.$REV.log"
note "  text produced: $(grep -ac '\[ Prompt:' "$so") [ Prompt: line(s), stdout non-empty=$([ -s "$so" ] && echo yes || echo no)"
# launch_census.py on the trace
python3 -I "$TOOLS/launch_census.py" "$OUT/h1277_1b_trace.$REV.log" --limit 40 > "$OUT/h1277_launchcensus.$REV.log" 2>&1
crc=$?
note "  launch_census rc=$crc -> $(basename "$OUT/h1277_launchcensus.$REV.log")"
cat "$OUT/h1277_launchcensus.$REV.log" | sed 's/^/    /' | tee -a "$LOG"
# the 12 retired names: launches must be 0 (bare and ggml_-prefixed)
note "  -- retired-name launch counts (must be 0) --"
for n in $RETIRED; do
    a=$(grep -ac "launch trace: ggml_${n} entry" "$se"); b=$(grep -ac "launch trace: ${n} entry" "$se")
    note "    ${n}: ggml_pref=$a bare=$b"
done
note "[h1277_probe $PART] done"
exit "$crc"
