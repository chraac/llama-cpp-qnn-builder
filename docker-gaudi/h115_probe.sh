#!/bin/bash
# h115 probe: D16, the tail-predicated 48-element ADD, on the 27B.
#
#   ab        OFF first, then ON   (one container, two 27B loads)
#   ab_rev    ON first,  then OFF  (the arm-order control)
#   engage    llama-cli OFF vs ON with GGML_GAUDI_DUMP_DESC=1: the tail kernel
#             name must appear in the ON descriptor dump, and the greedy text
#             must be identical (f32 add is exact)
#   closeout  MUL_MAT gate + 1B Q8_0 determinism (8/8) on the ON arm
#
# The 27B arms hold one model per process: the card host has 14 GB RAM and the
# file is 14.6 GiB. The claim env is set in-script (a caller's --env must not
# leave the launcher on the mock, which CPU-computes and looks identical, or
# the -nkvo 0 graphs failing graph reserve without the delta set).
#
# Logs go under $RUN_LOG_PATH/gaudi/ (the builder's run_logs/gaudi/device/),
# tagged so same-rev arms that differ only by env cannot overwrite each other.

cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH

unset GGML_GAUDI_FAKE
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GGML_GAUDI_REQUIRE_DEVICE=1
export GGML_GAUDI_CLAIM_EXTRA=1
export GGML_GAUDI_CLAIM_DELTA=1
unset GGML_GAUDI_CLAIM_OFF

M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M27=models/Qwen3.8-27B-q4.gguf

_logs="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$_logs"
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
TAG=${H115_TAG:-$(date +%m%d%H%M%S)}

ARM=${1:-}

_tail() { # _tail on|off -- SHIPPED ON: unset/empty is ON, "0" is the A/B off
    case "${1:-}" in
        on)  unset GGML_GAUDI_ADD_TAIL ;;
        off) export GGML_GAUDI_ADD_TAIL=0 ;;
        *)   echo "FAIL: _tail needs on|off (got '${1:-}')" >&2; exit 2 ;;
    esac
    echo "  tail: GGML_GAUDI_ADD_TAIL='${GGML_GAUDI_ADD_TAIL-<unset>}'"
}

_attest() { # _attest <raw log> <label>
    local raw=$1 label=$2
    if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$raw"; then
        echo "  FAIL: $label: no '[gaudi-device] hlthunk launcher: card' line in $raw" >&2
        echo "        (llama-bench needs -v; an extracted summary never carries it)" >&2
        return 1
    fi
    if grep -q '\[gaudi-device\] MOCK launcher' "$raw"; then
        echo "  FAIL: $label: the MOCK launcher ran -- not a Gaudi2 measurement ($raw)" >&2
        return 1
    fi
    if grep -q 'kernel ELF not found' "$raw"; then
        echo "  FAIL: $label: a kernel ELF was missing ($raw)" >&2
        grep -m3 'kernel ELF not found' "$raw" | sed 's/^/    /' >&2
        return 1
    fi
    grep -m1 '\[gaudi-device\] hlthunk launcher: card' "$raw" | sed 's/^/  attested: /'
    return 0
}

_bench() { # _bench <tag> <model> <p> <n> <r>
    local tag=$1 model=$2 p=$3 n=$4 r=$5
    local raw="$_logs/h115_bench_${tag}.${REV}.${TAG}.log"
    echo "=== BENCH $tag model=$model -p $p -n $n -r $r -nkvo 0 raw=$raw start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    ./llama-bench -m "$model" -p "$p" -n "$n" -ngl 99 -nkvo 0 -r "$r" -v > "$raw" 2>&1
    local rc=$?
    echo "    $tag end=$(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc"
    _attest "$raw" "bench $tag" || return 1
    local rows
    rows=$(grep -E '^\|' "$raw" | grep -v -E '^\| *(model|---)')
    printf '%s\n' "$rows" | sed 's/^/  /'
    [ -n "$rows" ] || { echo "  FAIL: no result rows in $raw" >&2; return 1; }
    [ "$rc" -eq 0 ] || { echo "  FAIL: llama-bench rc=$rc (see $raw)" >&2; return 1; }
    return 0
}

_greedy() { # _greedy <tag> <model> <n> [extra env via caller]
    local tag=$1 model=$2 n=$3
    local raw="$_logs/h115_text_${tag}.${REV}.${TAG}.log"
    local err="${raw}.stderr"
    echo "=== TEXT $tag raw=$raw"
    # stdout is the generated text, stderr is the log: merging them (2>&1)
    # interleaves the log into the text and makes a text diff meaningless
    ./llama-cli -m "$model" -c 512 -p France -n "$n" -ngl 99 -st --temp 0 -lv 4 > "$raw" 2> "$err"
    local rc=$?
    _attest "$err" "text $tag" || return 1
    echo "  text sha256: $(sha256sum < "$raw" | cut -d' ' -f1) ($(wc -c < "$raw") B)"
    cat "$raw" | sed 's/^/  | /'
    [ "$rc" -eq 0 ] || echo "  WARN: llama-cli rc=$rc (see $err)"
    return 0
}

case "$ARM" in
    ab)
        _tail off; _bench 27b_off $M27 32 16 3 || exit 1
        _tail on;  _bench 27b_on  $M27 32 16 3 || exit 1
        ;;
    ab_rev)
        _tail on;  _bench 27b_on_first   $M27 32 16 3 || exit 1
        _tail off; _bench 27b_off_second $M27 32 16 3 || exit 1
        ;;
    engage)
        _tail off; _greedy off $M27 4 || exit 1
        _tail on;  export GGML_GAUDI_DUMP_DESC=1
        _greedy on $M27 4 || exit 1
        unset GGML_GAUDI_DUMP_DESC
        local_log="$_logs/h115_text_on.${REV}.${TAG}.log.stderr"
        echo "=== ENGAGEMENT: kernel names in the ON descriptor dump"
        echo "  ggml_add_f32_tail launches: $(grep -c 'kernel=ggml_add_f32_tail ' "$local_log")"
        echo "  ggml_add_f32 launches:      $(grep -c 'kernel=ggml_add_f32 ' "$local_log")"
        grep -m2 'kernel=ggml_add_f32_tail ' "$local_log" | sed 's/^/  /'
        ;;
    closeout)
        # MUL_MAT gate (no model) + the ON arm's determinism
        raw="$_logs/h115_mulmat.${REV}.${TAG}.log"
        ./test-backend-ops test -b GAUDI0 -o MUL_MAT > "$raw" 2>&1
        echo "=== MUL_MAT: $(grep -c '^OK' "$raw") OK / $(grep -c '^FAIL' "$raw") FAIL (raw=$raw)"
        grep -m2 -E 'backends|OK' "$raw" | sed 's/^/  /'
        _tail on
        P1_MODEL=$M1 P1_RUNS=8 P1_TOK=64 ./p1_race.sh -c 512 2>&1 | tail -12 | sed 's/^/  /'
        ;;
    *)
        echo "usage: $0 ab|ab_rev|engage|closeout" >&2
        exit 2
        ;;
esac
