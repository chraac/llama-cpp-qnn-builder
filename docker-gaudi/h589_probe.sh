#!/bin/bash
# h589 -- the 96 x 192 B weight-vector d2h copies: what are they, and why per token?
#
# WHAT THIS SETTLES
#   h580's census: 337 copies/token = 336 split-input + 1 logits; span 4.31 ms;
#   96 of them are 192 B costing 1.46 ms/token = 25 % of the span, each a fixed
#   ~15 us submit+wait. No round named WHICH tensor(s) they are. If the 96 are
#   one named tensor read by one host-side op (<= 3 distinct names), item 2 may
#   shadow or coalesce it; otherwise the class is recorded and the lever closes.
#
# IDENTITY (verify before running)
#   build_gaudi/build_rev.txt names the dev rev; the trace knob
#   GGML_GAUDI_Q8_TRACE is forwarded (compose rows 250/693).
#   model 27B Qwen3.8-27B-q4.gguf, BATCH=1, -nkvo, one process.
#
# ARMS
#   lut     1B Q4_0 tiny load -> the `TPC function LUT arena` line (h525 gate).
#   trace   27B Q4_0, llama-cli -c 512 -p 0 -n 16, GGML_GAUDI_Q8_TRACE=1 and
#           GGML_GAUDI_PROFILE=<out>/h589_copy.csv. Prints the get_tensor
#           population at size 192 (name/op) and the copy rows from the CSV.
#
# A MOCK line or a missing attestation voids the run. A device fault is
# recorded verbatim and the arm STOPS (0 faults budgeted).
# Usage: ./h589_probe.sh lut | trace
set -u

[ -d /mnt/build_gaudi ] || { echo "h589: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1

M27=models/Qwen3.8-27B-q4.gguf
MQ0=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf

FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected'

lut_gate() {
    local a=/mnt/build_gaudi/kernels/tpc_func_lut.bin b=/mnt/build_gaudi/kernels/tpc_func_lut32.bin
    if [ ! -f "$a" ] || [ ! -f "$b" ]; then
        echo "  !! LUT arena incomplete -- refusing to load a model (h525)" >&2
        exit 1
    fi
    echo "  LUT: func32 $(stat -c %s "$b" 2>/dev/null || echo ?) B / func $(stat -c %s "$a" 2>/dev/null || echo ?) B, rev $REV"
}

attest() { # $1 = log
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || {
        echo "  !! NO DEVICE ATTESTATION -- not a Gaudi2 run ($1)" >&2; return 1; }
    if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
        echo "  !! MOCK LAUNCHER -- nothing was computed ($1)" >&2; return 1
    fi
    grep -m1 '\[gaudi-device\] hlthunk launcher: card' "$1" | sed 's/^/  /'
    return 0
}

fault_gate() { # $1 = log, $2 = rc
    if grep -Eq "$FAULT_RE" "$1"; then
        echo "  !! FAULT in $1:" >&2; grep -Em3 "$FAULT_RE" "$1" | sed 's/^/    /' >&2
        return 1
    fi
    [ "$2" -eq 0 ] || { echo "  !! rc=$2" >&2; return 1; }
    return 0
}

arm_lut() {
    local log="$OUT/h589_lut.log"
    lut_gate
    ./llama-cli -m "$MQ0" -c 128 -p hi -n 2 -ngl 99 -nkvo -st --temp 0 >"$log" 2>&1
    local rc=$?
    echo "  rc=$rc log=$log"
    grep -m1 'TPC function LUT arena' "$log" | sed 's/^/  /' || echo "  (no LUT-arena line)"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return 1
    echo "[h589 lut] OK"
}

arm_trace() {
    local log="$OUT/h589_trace.log"
    local csv="$OUT/h589_copy.csv"
    lut_gate
    rm -f "$csv"
    GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_PROFILE="$csv" \
        ./llama-cli -m "$M27" -c 512 -p 0 -n 16 -ngl 99 -nkvo -st --temp 0 -v >"$log" 2>&1
    local rc=$?
    echo "  rc=$rc log=$log csv=$csv"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return 1

    echo "== get_tensor population at size 192 (name (type)) =="
    grep -o 'get_tensor: [^ ]* ([^)]*) offset [0-9]* size 192' "$log" \
        | sed -E 's/^get_tensor: ([^ ]*) \(([^)]*)\).*/\1 (\2)/' | sort | uniq -c | sort -rn | head -20
    echo "  total 192-B get_tensor lines: $(grep -c 'size 192' "$log" || true)"

    echo "== profile copy rows =="
    if [ -f "$csv" ]; then
        awk -F, '$1=="copy"{n++; if ($5==192) m++} END{printf "  copy rows=%d, at 192 B=%d\n", n, m}' "$csv"
        echo "  first 192-B rows:"; awk -F, '$1=="copy"&&$5==192' "$csv" | head -3 | sed 's/^/    /'
    else
        echo "  (no profile csv written)"
    fi
    echo "[h589 trace] done"
}

case "${1:-}" in
    lut)   arm_lut ;;
    trace) arm_trace ;;
    *) echo "usage: $0 lut | trace" >&2; exit 2 ;;
esac
