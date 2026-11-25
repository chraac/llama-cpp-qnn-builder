#!/bin/bash
# h878 — look at the model's actual output, cache OFF vs ON, before any hash.
#   show <prompt> <n>   : one 27B load per arm, the text printed for both.
# One container, two sequential loads.
set -u
[ -d /mnt/build_gaudi ] || { echo "h878_show: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
M27=models/Qwen3.8-27B-q4.gguf
# run_device.sh splits -- arguments on spaces, so the prompt is fixed and
# only the token count is taken from argv.
NTOK="${1:-200}"
PSEL="${2:-1}"
case "$PSEL" in
    1) PROMPT="The capital of France is" ;;
    2) PROMPT="Once upon a time there was a machine that could" ;;
    3) PROMPT="A matrix multiply on a tensor processing core is scheduled by" ;;
    *) PROMPT="The capital of France is" ;;
esac
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED'

gate() {
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || { echo "  !! no attestation ($1)" >&2; return 1; }
    grep -q '\[gaudi-device\] MOCK launcher' "$1" && { echo "  !! MOCK ($1)" >&2; return 1; }
    grep -Eq "$FAULT_RE" "$1" && { echo "  !! FAULT ($1)" >&2; return 1; }
    return 0
}

run() { # $1 tag, $2 pass-cache
    local tag="$1"
    local pc="$2"
    local log="$OUT/h878_show_${tag}.$REV.log"
    local err="$OUT/h878_show_${tag}.$REV.err"
    GGML_GAUDI_PASS_CACHE="$pc" ./llama-cli -m "$M27" -c 1024 \
        -p "$PROMPT" -n "$NTOK" --ignore-eos -ngl 99 -nkvo --temp 0 -st \
        > "$log" 2> "$err" < /dev/null
    gate "$err" || return 1
    echo "----- $tag (rev $REV, n=$NTOK) -----"
    tr -d '\r' < "$log" | sed -E 's/\x1b\[[0-9;]*m//g' \
        | sed -n "/^> ${PROMPT//\//\\/}/,\$p" | head -60
    echo
    grep -aE "L10 pass cache FINAL" "$err" | tail -1
    echo "sha: $(tr -d '\r' < "$log" | sed -E 's/\x1b\[[0-9;]*m//g' \
        | sed -n "/^> ${PROMPT//\//\\/}/,\$p" | grep -v '^\[ Prompt' | sha256sum | cut -c1-16)"
    echo
}

run off ""
run on  1
