#!/bin/bash
# h552 -- the tip class table at 0a1a2e02f, and the copy_stage_max lever.
#
# ONE program per arm, one container per invocation:
#   lut    1B Q4_0 verbose tiny load -> the `TPC function LUT arena` line
#          (h525: a fresh --output tree faults the card without the arena)
#   prof   27B pp512, -p 512 -n 0 -r 2 -nkvo 1 -v, GGML_GAUDI_PROFILE=<csv>
#          + GGML_SCHED_DEBUG=2 (the split dump prefill_classes.py needs).
#          One 27B load. The class table and the pp512 t/s both come from it.
#   ident  1B Q4_K_M llama-cli, 512+ token prompt, greedy, -st: the generated
#          text (sha256) is the byte-identity witness between the two arms.
#          The 1B fused Q+gate copy at this prompt is > 4 MiB, so the cell
#          crosses the old copy_stage_max and exercises the changed path.
#   det    p1_race, 1B Q8_0, -nkvo 1, 8 runs: the determinism hash.
#
# Arms are the SAME binary except the one constant (4u<<20 -> 32u<<20); the
# rev tag distinguishes them (a = 0a1a2e02f, b = 0a1a2e02f-s32).
#
# Usage (inside the device container, cwd /mnt/build_gaudi):
#   ./h552_probe.sh lut | prof | ident | det | all
# A MOCK attestation, a missing hlthunk attestation or a device fault voids
# the arm; a fault stops the lane (0 faults budgeted).
set -u

[ -d /mnt/build_gaudi ] || { echo "h552: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1

M27=models/Qwen3.8-27B-q4.gguf
MQ0=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
MKM=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
M1B=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
PROMPT=h552_prompt.txt

FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|llama_bench: error'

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
        echo "  RESULT: DEVICE FAULT (verbatim):"
        grep -nE 'not completed|no pass snapshot|LIN_DMA|repack|upload failed|ioctl failed|submit rejected|llama_bench: error' "$1" | sed 's/^/    /'
        return 3
    fi
    if [ "$2" -ne 0 ]; then
        echo "  RESULT: FAIL (exit $2, not a known fault). Tail:" >&2
        tail -20 "$1" | sed 's/^/    /' >&2
        return "$2"
    fi
    return 0
}

lut_arm() {
    local log="$OUT/h552_lut.$REV.log" rc
    [ -f "$MQ0" ] || { echo "  !! model missing: $MQ0" >&2; return 1; }
    echo "=== h552 lut proof (1B Q4_0, verbose tiny load) rev $REV log: $log ==="
    echo "  LUT files: $(ls kernels/tpc_func_lut*.bin 2>/dev/null | tr '\n' ' ')"
    ./llama-bench -v -m "$MQ0" -p 0 -n 2 -ngl 99 -nkvo 0 -r 1 -lm dio > "$log" 2>&1
    rc=$?
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    if grep -q 'TPC function LUT arena' "$log"; then
        grep -m1 'TPC function LUT arena' "$log" | sed 's/^/  LUT RUN: /'
    elif grep -q 'no TPC function LUTs' "$log"; then
        echo "  !! runtime reports NO LUTs -- refusing to run (h525)" >&2
        return 1
    else
        echo "  !! no LUT arena line in the verbose run -- cannot prove the LUT" >&2
        return 1
    fi
}

prof_arm() {
    local log="$OUT/h552_prof512.$REV.log" csv="$OUT/h552_prof512.$REV.csv" rc
    [ -f "$M27" ] || { echo "  !! model missing: $M27" >&2; return 1; }
    rm -f "$csv"
    echo "=== h552 pp512 profiled (27B) rev $REV log: $log csv: $csv ==="
    echo "  cell: -p 512 -n 0 -ngl 99 -nkvo 1 -r 2 -v (one 27B load)"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    GGML_GAUDI_PROFILE="$csv" GGML_SCHED_DEBUG=2 \
        ./llama-bench -m "$M27" -p 512 -n 0 -ngl 99 -nkvo 1 -r 2 -v -lm dio > "$log" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    echo "  csv rows: $(wc -l < "$csv" 2>/dev/null || echo 0)"
    grep -E '^\| (qwen|Qwen)' "$log" | sed 's/^/    /'
    grep -m1 '^build:' "$log" | sed 's/^/    /'
}

ident_arm() {
    local log="$OUT/h552_ident.$REV.log" rc h
    [ -f "$MKM" ] || { echo "  !! model missing: $MKM" >&2; return 1; }
    [ -f "$PROMPT" ] || { echo "  !! prompt missing: $PROMPT" >&2; return 1; }
    echo "=== h552 identity (1B Q4_K_M, greedy, 512+ token prompt) rev $REV log: $log ==="
    ./llama-cli -m "$MKM" -c 1024 -f "$PROMPT" -n 16 -ngl 99 -nkvo -st --temp 0 \
        > "$log" 2>&1
    rc=$?
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    # generation text only (drop the echoed prompt, perf and timing lines)
    h="$(sed -n '/^> /,/^Exiting/p' "$log" \
          | grep -v -E 't/s|llama_perf|^[[:space:]]*$|^Exiting|^> ' | sha256sum | cut -d' ' -f1)"
    if [ "$h" = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" ] || [ -z "$h" ]; then
        echo "  !! EMPTY generation -- not a identity witness" >&2
        return 1
    fi
    echo "  IDENT sha256 $h"
    echo "  IDENT text:"; sed -n '/^> /,/^Exiting/p' "$log" \
        | grep -v -E 't/s|llama_perf|^[[:space:]]*$|^Exiting|^> ' | sed 's/^/    /'
}

det_arm() {
    local log="$OUT/h552_det.$REV.log" rc
    [ -f "$M1B" ] || { echo "  !! model missing: $M1B" >&2; return 1; }
    echo "=== h552 determinism (1B Q8_0, -nkvo 1, 8 runs) rev $REV log: $log ==="
    P1_MODEL="$M1B" P1_RUNS=8 P1_TOK=64 P1_NKVO=1 \
        bash ./p1_race.sh -c 512 2>&1 | tee "$log"
    rc=${PIPESTATUS[0]}
    grep -E 'determinism:|^run [0-9]+:' "$log" | sed 's/^/  /' || true
    return $rc
}

case "${1:-}" in
    lut)   lut_arm ;;
    prof)  prof_arm ;;
    ident) ident_arm ;;
    det)   det_arm ;;
    all)
        lut_arm   || { echo "### LUT proof FAILED -- stopping before a 27B load" >&2; exit 1; }
        echo
        prof_arm  || { echo "### pp512 FAILED" >&2; exit 1; }
        echo
        ident_arm || { echo "### identity FAILED" >&2; exit 1; }
        echo
        det_arm   || { echo "### determinism FAILED" >&2; exit 1; }
        ;;
    *) echo "usage: $0 lut|prof|ident|det|all" >&2; exit 2 ;;
esac
