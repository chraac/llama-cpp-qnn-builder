#!/bin/bash
# h1238 Part 2c: the GEOMETRY census of the GEMV-only fan-out hint
# (GGML_GAUDI_Q4_DECODE_PARTS=24). Runs INSIDE the device container,
# cwd /mnt/build_gaudi.  The h1238b bench added +617,447 chunks
# (about +3,200 per decode step) where the launcher formula predicts +1,312
# for the three blk128 GEMV classes (5x128 + 10x48 + 12x16); this run shows
# which ops the extra chunks belong to.  No timing is read from it.
#
#   T: traced   -- llama-cli -n 2, default then hint=24, both under
#                 GGML_GAUDI_Q8_TRACE + GGML_GAUDI_BATCH_TRACE (per-op
#                 "published op N (P part(s))" beside the "launch trace:
#                 <kernel> entry" lines).  2 model loads.
#   U: plain    -- llama-cli -n 4, default then hint=24, NO trace knob: the
#                 census delta / 4 is the untraced per-step chunk delta, to be
#                 compared with the traced one and with the bench.  2 loads.
#
# One arm per invocation (the 27B is 14.63 GiB on a 14 GB host).
# Flagless shipped regime, the h1238_ab.sh cli invocation (no -nkvo).
#
# AS RUN (2026-12-02): the census lines printed in all four arms, but NO
# per-op trace did -- llama-cli drops every GGML_LOG_INFO line unless it is
# given -v, so the "launch trace", "published op", "q4 trace" and knob lines
# never appeared. The T arm yields the census only; add -v to both traced
# commands if the per-op table is ever wanted (not verified here).
set -u
[ -d /mnt/build_gaudi ] || { echo "h1238c: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
export LD_LIBRARY_PATH="/mnt/build_gaudi:${LD_LIBRARY_PATH:-}"
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels

M27=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|completion STALLED|Device or resource busy|hlthunk_device_memory_alloc failed'

lut_gate() {
    [ -f /mnt/build_gaudi/kernels/tpc_func_lut.bin ] && [ -f /mnt/build_gaudi/kernels/tpc_func_lut32.bin ] \
        || { echo "  !! LUT arena incomplete -- refusing a model load (h525)" >&2; exit 1; }
}
attest() {
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || { echo "  !! NO ATTESTATION $1" >&2; return 1; }
    grep -q '\[gaudi-device\] MOCK launcher' "$1" && { echo "  !! MOCK $1" >&2; return 1; }
    grep -m1 '\[gaudi-device\] hlthunk launcher: card' "$1" | sed 's/^/  /'
    return 0
}
fault_gate() {
    if grep -Eq "$FAULT_RE" "$1"; then echo "  !! FAULT in $1:" >&2; grep -Em3 "$FAULT_RE" "$1" >&2; return 1; fi
    return 0
}

arm() { # $1 default|p24, $2 traced|plain, $3 tokens
    local mode="$1" kind="$2" ntok="$3" log rc
    log="$OUT/h1238c_${kind}_${mode}.$REV.log"
    if [ "$kind" = traced ]; then
        if [ "$mode" = p24 ]; then
            env GGML_GAUDI_Q4_DECODE_PARTS=24 GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_BATCH_TRACE=1 \
                ./llama-cli -m "$M27" -c 512 -p "The capital of France is" -n "$ntok" \
                --ignore-eos -ngl 99 --temp 0 -st > "$log" 2>&1
        else
            env -u GGML_GAUDI_Q4_DECODE_PARTS GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_BATCH_TRACE=1 \
                ./llama-cli -m "$M27" -c 512 -p "The capital of France is" -n "$ntok" \
                --ignore-eos -ngl 99 --temp 0 -st > "$log" 2>&1
        fi
    else
        if [ "$mode" = p24 ]; then
            env -u GGML_GAUDI_Q8_TRACE -u GGML_GAUDI_BATCH_TRACE GGML_GAUDI_Q4_DECODE_PARTS=24 \
                ./llama-cli -m "$M27" -c 512 -p "The capital of France is" -n "$ntok" \
                --ignore-eos -ngl 99 --temp 0 -st > "$log" 2>&1
        else
            env -u GGML_GAUDI_Q8_TRACE -u GGML_GAUDI_BATCH_TRACE -u GGML_GAUDI_Q4_DECODE_PARTS \
                ./llama-cli -m "$M27" -c 512 -p "The capital of France is" -n "$ntok" \
                --ignore-eos -ngl 99 --temp 0 -st > "$log" 2>&1
        fi
    fi
    rc=$?
    echo "== $kind $mode rc=$rc log=$log"
    attest "$log" || return 1
    fault_gate "$log" || return 1
    grep -m1 'Q4 decode GEMV parts hint' "$log" | sed 's/^/  /'
    grep -m1 'Q4 xd-in-plane ENGAGED' "$log" | sed 's/^/  /'
    grep -m1 '\[gaudi-timing\] --- L10 census:' "$log" | sed 's/^/  CENSUS /'
    echo "  lines: q4-trace=$(grep -c 'q4 trace: launching gemv' "$log") launch-entry=$(grep -c 'launch trace: .* entry' "$log") published-op=$(grep -c 'published op ' "$log")"
    return 0
}

lut_gate
case "${1:-}" in
    T) arm default traced 2 || exit 1; arm p24 traced 2 || exit 1 ;;
    U) arm default plain 4  || exit 1; arm p24 plain 4  || exit 1 ;;
    *) echo "usage: $0 T|U" >&2; exit 2 ;;
esac
echo "[h1238c $1] done"
