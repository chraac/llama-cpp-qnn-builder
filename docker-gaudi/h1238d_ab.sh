#!/bin/bash
# h1238 Part 2d: the CLASS-SELECTIVE fan-out A/B. GGML_GAUDI_Q4_DECODE_PARTS=18
# widens ONLY the 34-item gate/up class (12x3 -> 17x2; items 19..32 keep
# rows_per 2, so the 20- and 24-item classes are unchanged). Runs INSIDE the
# device container, cwd /mnt/build_gaudi.
#
#   A, A2: bench default then 18      (2 model loads each)
#   B, B2: bench 18 then default      (2 model loads each)
#   C:     greedy llama-cli at 18     (1 model load; text compared offline)
#
# Flagless shipped regime (the h1234 g3 invocation), -r 5 for a tighter mean:
#   bench: llama-bench -p 512 -n 64 -r 5 -ngl 99 -lm dio   (no -nkvo)
#   cli:   llama-cli -m $M27 -c 512 -p "The capital of France is" -n 64
#          --ignore-eos -ngl 99 --temp 0 -st              (no -nkvo)
#
# Verdict (after the logs are fetched into run_logs/gaudi/device/; this driver
# only records, the gate decides):
#   D=run_logs/gaudi/device
#   bash docker-gaudi/ship_gate.sh --logs "$D" --prefix h1238d --baseline def \
#        --candidate p18 --rev <rev> --orders A,A2:B,B2 \
#        --cli-baseline "$D/h1234_g3_cli_on.102644a76b.log" \
#        --cli-candidate "$D/h1238d_cli_p18.<rev>.log"
#   Container pairing: order 1 = A,A2 (def -> p18), order 2 = B,B2 (p18 -> def).
#   C only ran the candidate, so the text baseline is the stored flagless-default
#   cli log (reported: a baseline at another rev). There is no battery part, so
#   the gate reports battery NOT MEASURED -- a note on EQUAL/NO-SHIP, a FAIL on a
#   SHIP claim. Recorded: EQUAL at 9b8728e16d (+0.28 / -0.03 % tg64, battery not
#   taken, text identical).
set -u
[ -d /mnt/build_gaudi ] || { echo "h1238d: not in the device container" >&2; exit 1; }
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

bench_arm() { # $1 id, $2 def|p18
    local id="$1" mode="$2" log rc
    log="$OUT/h1238d_bench_${id}_${mode}.$REV.log"
    if [ "$mode" = p18 ]; then
        env -u GGML_GAUDI_DECODE_PARTS GGML_GAUDI_Q4_DECODE_PARTS=18 \
            ./llama-bench -m "$M27" -p 512 -n 64 -r 5 -ngl 99 -lm dio > "$log" 2>&1
    else
        env -u GGML_GAUDI_DECODE_PARTS -u GGML_GAUDI_Q4_DECODE_PARTS \
            ./llama-bench -m "$M27" -p 512 -n 64 -r 5 -ngl 99 -lm dio > "$log" 2>&1
    fi
    rc=$?
    echo "== bench $id $mode rc=$rc log=$log"
    attest "$log" || return 1
    fault_gate "$log" || return 1
    sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -E '^\| [A-Za-z]|^\| +[0-9]' | sed 's/^/  /'
    echo "  CENSUS $(grep -m1 '\[gaudi-timing\] --- L10 census:' "$log" | sed 's/.*submitted/submitted/;s/ ---//')"
    return 0
}

cli_arm() { # $1 def|p18
    local mode="$1" log rc
    log="$OUT/h1238d_cli_${mode}.$REV.log"
    if [ "$mode" = p18 ]; then
        env -u GGML_GAUDI_DECODE_PARTS GGML_GAUDI_Q4_DECODE_PARTS=18 \
            ./llama-cli -m "$M27" -c 512 -p "The capital of France is" \
            -n 64 --ignore-eos -ngl 99 --temp 0 -st > "$log" 2>&1
    else
        env -u GGML_GAUDI_DECODE_PARTS -u GGML_GAUDI_Q4_DECODE_PARTS \
            ./llama-cli -m "$M27" -c 512 -p "The capital of France is" \
            -n 64 --ignore-eos -ngl 99 --temp 0 -st > "$log" 2>&1
    fi
    rc=$?
    echo "== cli $mode rc=$rc log=$log"
    attest "$log" || return 1
    fault_gate "$log" || return 1
    sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -E 'Prompt: .*Generation:' | tail -1 | cut -c1-120 | sed 's/^/  /'
    grep -m1 'Q4 xd-in-plane ENGAGED' "$log" | sed 's/^/  /'
    return 0
}

lut_gate
case "${1:-}" in
    A)  bench_arm A  def || exit 1; bench_arm A  p18 || exit 1 ;;
    A2) bench_arm A2 def || exit 1; bench_arm A2 p18 || exit 1 ;;
    B)  bench_arm B  p18 || exit 1; bench_arm B  def || exit 1 ;;
    B2) bench_arm B2 p18 || exit 1; bench_arm B2 def || exit 1 ;;
    C)  cli_arm p18 ;;
    *) echo "usage: $0 A|A2|B|B2|C" >&2; exit 2 ;;
esac
echo "[h1238d $1] done"
