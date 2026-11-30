#!/bin/bash
# h1187 items 2/3 -- the GGML_OP_FILL unblock + exactness. TWO 27B loads total
# (the budget). Each load is the proven h1088 greedy text harness, whose sha is
# anchored at 5329eb6234e42966: -n 64, -st, --temp 0, --ignore-eos, the fixed
# prompt. That harness yields BOTH the generated text (hashed for item 3) AND
# llama_perf "eval time" rows -- the item-2 "timing row" (a run that reaches
# generation rather than aborting at sched_reserve).
#
#   Cell A = SHIPPED: -nkvo (KV on host), claims off. This is the arm the
#            pre-merge sha 5329eb6234e42966 was recorded at, so item 3 is a
#            real match-or-diverge check, not just a recorded anchor.
#   Cell B = the plan's device-KV cell: KV offloaded (-kvo == `-nkvo 0`) +
#            CLAIM_DELTA + HOST_BUFT + ATTN_D256.
#
# NO OP_TRACE (it inflates host work -- h1182). No commits; raw output only.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1187: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
M27=models/Qwen3.8-27B-q4.gguf
PROMPT="Once upon a time there was a machine that could"
REF=5329eb6234e42966
load() { echo "[load] $1  load $(cut -d' ' -f1 /proc/loadavg)  $(grep MemAvailable /proc/meminfo)  $(date +%H:%M:%S)"; }

# run_text <tag> <kvo-flag> <extra env...>
run_text() {
    local tag="$1" kvo="$2"; shift 2
    echo "===================== CELL $tag  $kvo  env: ${*:-<none>} ====================="
    load "$tag"
    # shellcheck disable=SC2086
    env "$@" ./llama-cli -m "$M27" -c 512 -p "$PROMPT" -n 64 --ignore-eos \
        -ngl 99 "$kvo" --temp 0 -st \
        > "/tmp/h1187_${tag}.out" 2> "/tmp/h1187_${tag}.err" < /dev/null
    local rc=$?
    echo "rc=$rc"
    # item 2: a perf timing row proves the run reached generation.
    grep -aE 'eval time|prompt eval time|tokens per second' "/tmp/h1187_${tag}.err" | tail -4 | sed 's/^/  PERF /'
    # a DIFFERENT op refused behind FILL is the next handover -- record verbatim.
    grep -aiE 'not supported|unsupported|cannot run the operation|ggml_abort|abort' "/tmp/h1187_${tag}.err" | sed 's/^/  REFUSE /'
    # item 3: the h1088 sha recipe, verbatim.
    local sha
    sha=$(tr -d '\r' < "/tmp/h1187_${tag}.out" | sed -E 's/\x1b\[[0-9;]*m//g' \
          | sed -n "/^> Once upon a time/,\$p" | grep -v '^\[ Prompt' | sha256sum | cut -c1-16)
    echo "TEXT_SHA_$tag=$sha  (pre-merge ref=$REF)"
    if [ "$sha" = "$REF" ]; then echo "TEXT_MATCH_$tag=YES"; else echo "TEXT_MATCH_$tag=NO"; fi
    echo "TEXT_$tag<<<"
    tr -d '\r' < "/tmp/h1187_${tag}.out" | sed -E 's/\x1b\[[0-9;]*m//g' \
        | sed -n "/^> Once upon a time/,\$p" | head -8
    echo ">>>"
    load "$tag"
    echo
}

run_text A_shipped -nkvo
run_text B_claim   -kvo GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_HOST_BUFT=1 GGML_GAUDI_ATTN_D256=1
exit 0
