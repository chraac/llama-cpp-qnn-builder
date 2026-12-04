#!/bin/bash
# h1064 item 4 -- wire the HALF-item Q4_0 GEMV body (gemv_q4_0_blk128half) into
# the production dispatch behind GGML_GAUDI_Q4_HALF, then price it.
#
# SUPERSEDED by h1265 (2026-12-04): gemv_q4_0_blk128half and the stage-probe
# GAUDI_STAGE_BODY=half arm were retired; the rung now REFUSES "half". Kept for
# the round's log only.
#
# The knob (empty/unset = OFF, any non-empty value = ON -- env_on) swaps the
# shipped 512-row-item blk128 decode body for the 256-row-item body and the item
# count w_pad/512 -> w_pad/256. Every other field -- the blk128 plane, the
# repack, the tensors, the {w_pad,1} f32 store -- is the shipped body's, and the
# per-row accumulation is unchanged, so the text is expected BITWISE equal.
#
# Arms (one subcommand each, so a container never holds more than 2 model loads):
#   battery            test-backend-ops -o MUL_MAT with the knob ON + the q4
#                      dispatch trace (attests the kernel name / item count at
#                      every MUL_MAT shape). Must be 532/532.
#   text off on        27B llama-cli, 64 greedy tokens per arm, + the dispatch
#                      trace (the kernel-name attestation for BOTH arms). Two
#                      loads = one container.
#   bench27 off on     27B llama-bench tg64 A/A/B/B by giving the arms in order
#                      (two containers: `bench27 off off` then `bench27 on on`).
#                      No trace: it prints per launch and would move the timing.
#   bench1b off on     1B Q4_0 tg16, the non-regression arm.
#
# Usage (inside the device container, from /mnt/build_gaudi):
#   ./h1064_item4_probe.sh battery
#   ./h1064_item4_probe.sh text off on
#   ./h1064_item4_probe.sh bench27 off off
#   ./h1064_item4_probe.sh bench27 on on
#   ./h1064_item4_probe.sh bench1b off on
set -u
[ -d /mnt/build_gaudi ] || { echo "h1064i4: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1064i4.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
M1Q4=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
PROMPT="The capital of France is"
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device|segmentation'

# knob value for an arm tag: off -> "" (the empty-assignment OFF), on -> 1
kval() { [ "$1" = on ] && echo 1 || echo ""; }

attest() { # log-file tag
    local log=$1 tag=$2
    grep -aq 'hlthunk launcher: card' "$log" || { echo "  !! [$tag] no attestation" | tee -a "$LOG"; return 1; }
    if grep -Eq "$FAULT_RE" "$log"; then echo "  !! [$tag] FAULT" | tee -a "$LOG"; return 1; fi
    echo "  [$tag] attested: $(grep -ao 'card "HL[0-9]*"' "$log" | head -1)" | tee -a "$LOG"
}

trace_census() { # log tag -- the per-arm dispatch witness (kernel name + item count)
    local log=$1 tag=$2
    echo "  [$tag] gemv dispatch trace:" | tee -a "$LOG"
    grep -aoE 'q4 trace: launching gemv \(items [0-9]+, kernel [a-z0-9_]+\)' "$log" \
        | sort | uniq -c | sort -rn | head -12 | sed 's/^/     /' | tee -a "$LOG"
    echo "  [$tag] half=$(grep -ac 'kernel ggml_gemv_q4_0_blk128half)' "$log" || true)" \
         "shuf=$(grep -ac 'kernel ggml_gemv_q4_0_blk128shuf)' "$log" || true)" | tee -a "$LOG"
}

battery() { # tag
    local tag=$1 v; v=$(kval "$tag")
    local log="$OUT/h1064i4_battery_${tag}.$REV.log"
    env GGML_GAUDI_Q4_HALF="$v" GGML_GAUDI_Q8_TRACE=1 \
        ./test-backend-ops test -o MUL_MAT -b GAUDI0 > "$log" 2>&1
    echo "[battery $tag] rc=$?" | tee -a "$LOG"
    grep -aE 'tests passed|backends passed' "$log" | tail -2 | sed 's/^/   /' | tee -a "$LOG"
    echo "   FAIL lines: $(grep -ac 'FAIL' "$log" || true)" | tee -a "$LOG"
    # the dispatch attestation: every gemv trace names its kernel and item count
    grep -aoE 'q4 trace: launching gemv \(items [0-9]+, kernel [a-z0-9_]+\)' "$log" \
        | sort | uniq -c | sort -rn | head -12 | sed 's/^/   /' | tee -a "$LOG"
    echo "   half launches: $(grep -ac 'kernel ggml_gemv_q4_0_blk128half' "$log" || true)" | tee -a "$LOG"
    echo "   shuf launches: $(grep -ac 'kernel ggml_gemv_q4_0_blk128shuf)' "$log" || true)" | tee -a "$LOG"
}

text_arm() { # tag
    local tag=$1 v; v=$(kval "$tag")
    local log="$OUT/h1064i4_text_${tag}.$REV.log" err="$OUT/h1064i4_text_${tag}.$REV.err"
    # -v (log-verbose) is what UNFILTERS the backend's INFO lines in llama-cli:
    # common's thold maps GGML INFO to LOG_LEVEL_TRACE (4) and the default
    # threshold is 3, so without -v the q4 dispatch trace is silently dropped.
    env GGML_GAUDI_Q4_HALF="$v" GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_LAUNCH_TIMING=1 \
        ./llama-cli -m "$M27" -c 512 -p "$PROMPT" -n 64 -ngl 99 -nkvo -st --temp 0 -lm dio -v \
        > "$log" 2> "$err"
    echo "[text $tag] rc=$?  stdout=$(wc -c < "$log") B  stderr=$(wc -c < "$err") B" | tee -a "$LOG"
    attest "$err" "text-$tag" || return 1
    trace_census "$err" "text-$tag"
}

bench27_arm() { # tag
    local tag=$1 v; v=$(kval "$tag")
    local log="$OUT/h1064i4_bench27_${tag}.$REV.log" err="$OUT/h1064i4_bench27_${tag}.$REV.err"
    env GGML_GAUDI_Q4_HALF="$v" GGML_GAUDI_LAUNCH_TIMING=1 \
        ./llama-bench -m "$M27" -p 0 -n 64 -r 3 -ngl 99 -nkvo 1 -lm dio \
        > "$log" 2> "$err"
    echo "[bench27 $tag] rc=$?" | tee -a "$LOG"
    attest "$err" "bench27-$tag" || return 1
    grep -aE '^\| *qwen' "$log" | sed 's/^/   /' | tee -a "$LOG"
    grep -a 'L10 pass cache' "$err" | tail -1 | sed 's/^/  /' | tee -a "$LOG"
}

witness_arm() { # tag -- a SHORT untimed llama-bench arm whose ONLY job is the
    # per-arm kernel-name witness: llama-bench nulls its logger unless -v, and
    # -v prints a line per launch, so it must never be a timed arm.
    local tag=$1 v; v=$(kval "$tag")
    local log="$OUT/h1064i4_witness_${tag}.$REV.log"
    env GGML_GAUDI_Q4_HALF="$v" GGML_GAUDI_Q8_TRACE=1 \
        ./llama-bench -m "$M27" -p 0 -n 4 -r 1 -ngl 99 -nkvo 1 -lm dio -v \
        > "$log" 2>&1
    echo "[witness $tag] rc=$?" | tee -a "$LOG"
    grep -aq 'hlthunk launcher: card' "$log" || { echo "  !! no attestation" | tee -a "$LOG"; return 1; }
    trace_census "$log" "witness-$tag"
}

witness1b_arm() { # tag -- same witness on the 1B (the non-regression arm)
    local tag=$1 v; v=$(kval "$tag")
    local log="$OUT/h1064i4_witness1b_${tag}.$REV.log"
    env GGML_GAUDI_Q4_HALF="$v" GGML_GAUDI_Q8_TRACE=1 \
        ./llama-bench -m "$M1Q4" -p 0 -n 4 -r 1 -ngl 99 -nkvo 1 -lm dio -v \
        > "$log" 2>&1
    echo "[witness1b $tag] rc=$?" | tee -a "$LOG"
    grep -aq 'hlthunk launcher: card' "$log" || { echo "  !! no attestation" | tee -a "$LOG"; return 1; }
    trace_census "$log" "witness1b-$tag"
}

bench1b_arm() { # tag
    local tag=$1 v; v=$(kval "$tag")
    local log="$OUT/h1064i4_bench1b_${tag}.$REV.log" err="$OUT/h1064i4_bench1b_${tag}.$REV.err"
    env GGML_GAUDI_Q4_HALF="$v" GGML_GAUDI_LAUNCH_TIMING=1 \
        ./llama-bench -m "$M1Q4" -p 0 -n 16 -r 5 -ngl 99 -nkvo 1 -lm dio \
        > "$log" 2> "$err"
    echo "[bench1b $tag] rc=$?" | tee -a "$LOG"
    attest "$err" "bench1b-$tag" || return 1
    grep -aE '^\| *llama' "$log" | sed 's/^/   /' | tee -a "$LOG"
}

echo "== h1064 item 4 rev=$REV ($*) ==" | tee -a "$LOG"
./gaudi-bringup smoke > "$OUT/h1064i4_smoke.$REV.log" 2>&1
grep -aqE 'card: HL' "$OUT/h1064i4_smoke.$REV.log" || { echo "  !! smoke (no card)" | tee -a "$LOG"; exit 2; }
echo "  smoke OK: $(grep -aoE 'card: HL[0-9]+' "$OUT/h1064i4_smoke.$REV.log" | head -1)" | tee -a "$LOG"

sub=${1:-}; shift || true
case "$sub" in
    battery) battery "${1:-on}" ;;
    text)    for a in "$@"; do text_arm "$a" || exit 1; done ;;
    bench27) for a in "$@"; do bench27_arm "$a" || exit 1; done ;;
    witness) for a in "$@"; do witness_arm "$a" || exit 1; done ;;
    witness1b) for a in "$@"; do witness1b_arm "$a" || exit 1; done ;;
    bench1b) for a in "$@"; do bench1b_arm "$a" || exit 1; done ;;
    *) echo "usage: $0 battery|text|bench27|bench1b [off|on ...]" >&2; exit 2 ;;
esac
echo "== h1064 item 4 done ==" | tee -a "$LOG"
