#!/bin/bash
# h61 · card probe for the `-nkvo 0` route (one arm per invocation).
#
# Invocation (every arm):
#   ./run_device.sh --host <h> \
#       --env GGML_GAUDI_CLAIM_EXTRA=1 --env GGML_GAUDI_CLAIM_DELTA=1 \
#       -- ./h61_probe.sh <arm>
#
# Arms:
#   det1b    1B Q8_0 determinism, P1_RUNS=8 P1_TOK=64   (compare 63781a1bd50fc509 at 8e75a71f7)
#   det27b   27B Q4_0 determinism, P1_RUNS=3            (host budget; compare 333327a212256170)
#   text1b   1B Q8_0 + 1B Q4_K_M text, device KV vs host KV (bare -nkvo)
#   text27b  27B Q4_0 text, device KV vs host KV (bare -nkvo)
#
# Every model arm runs with BOTH claim envs = 1 and WITHOUT -nkvo (device KV);
# the *_host comparator arms are the only -nkvo invocations. The script refuses
# to run at all if either claim env is not 1: an unclaimed op on a device-
# resident recurrent cache aborts graph reserve, and nobody may silently take
# the device-KV arm unclaimed.
#
# Text arms print TWO hashes per arm, both measured, never asserted against a
# hard-coded value:
#   compact  — the h58 arm's extraction (blank lines dropped), e.g. len 42/47/52
#   h54      — the "h54 convention": the generated region with blank lines kept
#              and a trailing newline. This is the pipeline that reproduces the
#              27B len 55 3cb6f3e3…f8d2ce value from the h58 raw logs; it is
#              printed for the 1B too, where its length differs by design.
# An empty extraction is never hashed (the e3b0c442… empty-string trap), and
# both sides' lengths are printed so an empty arm cannot pass.

cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
mkdir -p /mnt/run_logs/gaudi

M8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
# NB the loadable Q4_K_M file has NO "-bf16" tag; the tag on the Q8_0 file is
# that file's own name. The `-bf16-Q4_K_M` name does not exist on the card.
MK=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
M27=models/Qwen3.8-27B-q4.gguf

ARM=${1:-}
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)

case "$ARM" in
    det1b)   MODEL="$M8" ;;
    det27b)  MODEL="$M27" ;;
    text1b)  MODEL="$M8 + $MK" ;;
    text27b) MODEL="$M27" ;;
    *)       MODEL="<none>" ;;
esac

echo "=== h61 arm=$ARM rev=$REV ==="
echo "  model: $MODEL"
echo "  claims: GGML_GAUDI_CLAIM_EXTRA=${GGML_GAUDI_CLAIM_EXTRA:-<unset>} GGML_GAUDI_CLAIM_DELTA=${GGML_GAUDI_CLAIM_DELTA:-<unset>}"
echo "  kv: -nkvo ABSENT (device-resident KV) -- the *_host comparator arms are the explicit -nkvo exception"
echo "  launch: GGML_GAUDI_LAUNCH=${GGML_GAUDI_LAUNCH:-<unset>}"

if [ "${GGML_GAUDI_CLAIM_EXTRA:-}" != "1" ] || [ "${GGML_GAUDI_CLAIM_DELTA:-}" != "1" ]; then
    echo "FAIL: the device-KV route needs GGML_GAUDI_CLAIM_EXTRA=1 AND GGML_GAUDI_CLAIM_DELTA=1; refusing to run."
    exit 2
fi

if [ ! -x ./p1_race.sh ]; then
    echo "FAIL: ./p1_race.sh is missing in $(pwd)"
    exit 2
fi

# ---- determinism arms -------------------------------------------------------
# p1_race already refuses an empty generation; this asserts the printed hash is
# not the e3b0c442… prefix as a second guard.
_det() { # _det <model> <runs> <raw>
    local model=$1 runs=$2 raw=$3
    local out
    out=/mnt/run_logs/gaudi/h61_det_$(basename "$model" .gguf)_r${runs}.log
    echo "=== DET model=$model P1_RUNS=$runs P1_TOK=64 raw=$raw"
    P1_MODEL=$model P1_RUNS=$runs P1_TOK=64 P1_RAW=$raw ./p1_race.sh -c 512 2>&1 |
        tee "$out"
    local rc=${PIPESTATUS[0]}
    local line hash
    line=$(grep -E '^determinism: OK \(' "$out" | tail -1)
    if [ "$rc" -ne 0 ] || [ -z "$line" ]; then
        echo "=== DET FAIL model=$model rc=$rc (no 'determinism: OK' line; see $out)"
        return 1
    fi
    hash=$(printf '%s' "$line" | sed -E 's/.*= ([0-9a-fA-F]+)\).*/\1/')
    echo "=== DET model=$model runs=$runs hash=$hash"
    case "$hash" in
        ''|e3b0c442*)
            echo "=== DET FAIL model=$model: empty-generation hash ($hash)"
            return 1 ;;
    esac
}

# ---- text arms --------------------------------------------------------------
# The helper is the h58 arm's extraction, extended to print the h54-convention
# hash from the same raw log for every arm.
_arm() { # _arm <tag> <model> [extra llama-cli args]
    local tag=$1 model=$2; shift 2
    local raw out
    raw=/mnt/run_logs/gaudi/h61_raw_${tag}.log
    out=/mnt/run_logs/gaudi/h61_${tag}.log
    echo "=== ARM ${tag}: model=$model args=-c 512 $*"
    P1_MODEL=$model P1_RAW=$raw P1_RUNS=1 P1_TOK=8 ./p1_race.sh -c 512 "$@" 2>&1 |
        tee "$out"
    local rc=${PIPESTATUS[0]}

    # compact: the h58 extraction (blank lines dropped, no trailing newline)
    local txt sha len
    txt=$(sed -n '/^> France$/,/^Exiting/p' "$raw" |
        grep -v -E 't/s|llama_perf|^[[:space:]]*$|^Exiting|^> France')
    if [ -z "$txt" ]; then
        echo "=== ARM ${tag} rc=${rc} FAIL: empty extraction -- refusing to hash (e3b0c442 trap)"
        LAST_LEN=0
        return 1
    fi
    sha=$(printf '%s' "$txt" | sha256sum | cut -d' ' -f1)
    len=${#txt}

    # h54 convention: generated region, blank lines kept, trailing newline.
    # Reproduces the 27B len 55 3cb6f3e3…f8d2ce from h58's raw logs; written
    # to a file so the trailing newlines survive command substitution.
    local tmp54 sha54 len54
    tmp54=/tmp/h61_${tag}_h54.txt
    sed -n '/^> France$/,/^\[ Prompt:/p' "$raw" | sed '1d;$d' | sed '1{/^$/d}' > "$tmp54"
    sha54=$(sha256sum "$tmp54" | cut -d' ' -f1)
    len54=$(wc -c < "$tmp54")
    if [ "$len54" -eq 0 ]; then
        echo "=== ARM ${tag} rc=${rc} FAIL: empty h54 extraction -- refusing to hash"
        LAST_LEN=0
        return 1
    fi

    printf '=== ARM %s rc=%d model=%s\n' "$tag" "$rc" "$model"
    printf '    compact_sha256=%s compact_len=%d\n' "$sha" "$len"
    printf '    h54_sha256=%s h54_len=%d\n' "$sha54" "$len54"
    LAST_LEN=$len
    if [ "$rc" -ne 0 ]; then
        echo "    FAIL: p1_race rc=$rc (see the raw/load errors above)"
        return 1
    fi
}

_pair() { # _pair <label> <dev_len> <host_len>
    echo "=== PAIR $1: dev_len=$2 host_len=$3"
    if [ "$2" -eq 0 ] || [ "$3" -eq 0 ]; then
        echo "=== PAIR $1 FAIL: an empty side cannot be compared"
        return 1
    fi
}

case "$ARM" in
    det1b)
        _det "$M8" 8 /mnt/run_logs/gaudi/h61_p1raw_1b.log || exit 1
        ;;
    det27b)
        _det "$M27" 3 /mnt/run_logs/gaudi/h61_p1raw_27b.log || exit 1
        ;;
    text1b)
        _arm 1b_q8_dev  "$M8"   || exit 1;  dlen=$LAST_LEN
        _arm 1b_q8_host "$M8"   -nkvo || exit 1;  hlen=$LAST_LEN
        _pair 1b_q8 "$dlen" "$hlen" || exit 1
        _arm 1b_q4km_dev  "$MK" || exit 1;  dlen=$LAST_LEN
        _arm 1b_q4km_host "$MK" -nkvo || exit 1;  hlen=$LAST_LEN
        _pair 1b_q4km "$dlen" "$hlen" || exit 1
        ;;
    text27b)
        _arm 27b_dev  "$M27" || exit 1;  dlen=$LAST_LEN
        _arm 27b_host "$M27" -nkvo || exit 1;  hlen=$LAST_LEN
        _pair 27b "$dlen" "$hlen" || exit 1
        ;;
    '')
        echo "usage: ./h61_probe.sh {det1b|det27b|text1b|text27b}"
        exit 2
        ;;
    *)
        echo "FAIL: unknown arm '$ARM' (expected det1b|det27b|text1b|text27b)"
        exit 2
        ;;
esac

echo "=== h61 arm=$ARM DONE rev=$REV ==="
