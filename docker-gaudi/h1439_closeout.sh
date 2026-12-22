#!/bin/bash
# h1439 closeout for the flipped MoE-hoist default (dev 643eaeae1a, release tree):
#   1. determinism 8/8 on the aligned full-F8 fixture, flagless (hoist default ON)
#   2. op battery: test-backend-ops correctness for MUL_MAT, MUL_MAT_ID, ADD_ID
# Waits while the card host is not idle (exact-name pgrep, as the h1439
# launcher) and stops at the first step that exits non-zero. Run it when no
# other launcher owns the card.
set -u
cd "$(dirname "$0")/.." || exit 1
HOST="${H1439_HOST:-chraac@192.168.1.115}"
OUT=run_logs/gaudi/device/h1439
LOG="$OUT/closeout.log"
mkdir -p "$OUT" || exit 1

say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }

card_busy() { # 0 = idle; prints what is running otherwise
    ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" '
        c=$(docker ps -q | wc -l)
        p=$(pgrep -x llama-bench; pgrep -x llama-cli; pgrep -x test-backend-ops)
        if [ "$c" != 0 ] || [ -n "$p" ]; then echo "busy: containers=$c procs=$(echo $p | tr "\n" " ")"; exit 0; fi
        exit 1' 2>/dev/null
}

wait_card() {
    local n=0 why
    while :; do
        why=$(card_busy) || return 0
        n=$((n + 1))
        [ $((n % 10)) = 1 ] && say "card host not idle, waiting ($why)"
        [ "$n" -lt 480 ] || { say "card host still not idle after $n minutes -- giving up"; exit 3; }
        sleep 60
    done
}

step() { # <name> <run_device args...>
    local name=$1 rc; shift
    wait_card
    say "START $name"
    bash docker-gaudi/run_device.sh --host "$HOST" --sync-check "$@" >>"$LOG" 2>&1
    rc=$?
    if [ "$rc" = 0 ]; then
        say "DONE  $name"
        return 0
    fi
    say "STOP  $name rc=$rc -- nothing further is launched"
    return 1
}

# The first attempt OOM-killed llama-cli on the card host (13.9 GB anonymous, no reset): p1_race.sh
# does not set GGML_GAUDI_WEIGHT_ON_DEVICE, so the weights sat in host buffers. The h1439
# driver sets it for every arm; the determinism run needs it and -lm mmap as well.
step det_aligned --env GGML_GAUDI_WEIGHT_ON_DEVICE=1 -- env P1_MODEL=/mnt/models/h1409_qwen4_lossless_l0_39_f8_aligned.gguf P1_RUNS=8 P1_TOK=64 ./p1_race.sh -c 512 -lm mmap || exit 1
step ops_mul_mat --ops "MUL_MAT" || exit 1
step ops_mul_mat_id --ops "MUL_MAT_ID" || exit 1
step ops_add_id --ops "ADD_ID" || exit 1
say "closeout complete"
