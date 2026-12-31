#!/bin/bash
# Phase 6 L1 (h1487) staged host runner (dev box). ONE card owner, sequential stages.
# Usage: bash docker-gaudi/p6_l1_run.sh <bench|guard_text|ppl_dec|ppl_pre>
set -u
STAGE="${1:-}"
case "$STAGE" in bench|guard_text|ppl_dec|ppl_pre) ;; *) echo "bad stage" >&2; exit 2 ;; esac
cd "$(dirname "$0")/.." || exit 1
HOST="chraac@192.168.1.115"
TREE=/h/code/cpp/ml/llama-cpp-qnn-builder/build_gaudi_h1487_l1
REV=32016f58b4
TAG=p6l1
OUT="run_logs/gaudi/device/p6_l1_${STAGE}"
RAW="$OUT/raw"
mkdir -p "$RAW" "$OUT/arms" || exit 1
LOG="$OUT/launch.log"
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@" 2>/dev/null; }
resets() {
    local o; o=$(sshq "journalctl -k | tr -d '\r' | grep -c 'Successfully finished resetting' || true") || { echo ERR; return; }
    o=$(printf '%s' "$o" | tr -d '\r' | tail -1)
    printf '%s' "${o:-ERR}"
}
busy_state() {
    local o; o=$(sshq 'test -e /tmp/gaudi_card.lock && printf "lock "; c=$(docker ps -q | wc -l); [ "$c" != 0 ] && printf "containers=%s " "$c"; p=$(ps -eo comm= | grep -cE "^(test-backend|llama-|gaudi-bringup)" || true); [ "$p" != 0 ] && printf "procs=%s" "$p"; true') || { echo ssh_err; return; }
    o=$(printf '%s' "$o" | tr -d '\r')
    printf '%s' "$o"
}

[ -f "$TREE/test-gaudi-conv-update" ] && [ -f "$TREE/test-gaudi-silu-exact" ] && [ -f "$TREE/llama-perplexity" ] || { say "missing binaries in $TREE"; exit 2; }
cmp -s docker-gaudi/p6_l1_card.sh "$TREE/p6_l1_card.sh" || cp docker-gaudi/p6_l1_card.sh "$TREE/p6_l1_card.sh"
chmod +x "$TREE/p6_l1_card.sh"
[ "$(cat "$TREE/build_rev.txt" 2>/dev/null | tr -d '\r\n')" = "$REV" ] || printf '%s\n' "$REV" > "$TREE/build_rev.txt"

okp=0; waited=0
while [ "$okp" -lt 3 ]; do
    b=$(busy_state)
    if [ -z "$b" ]; then okp=$((okp+1)); else okp=0; say "card busy ($b) waiting..."; fi
    [ "$okp" -lt 3 ] && sleep 15
    waited=$((waited+15))
    if [ "$waited" -ge 2400 ]; then say "TIMEOUT waiting for card free"; exit 3; fi
done

TOKEN="p6l1-${STAGE}-$(date +%s)-$$"
[ "$(sshq "mkdir /tmp/gaudi_card.lock 2>/dev/null && echo $TOKEN > /tmp/gaudi_card.lock/owner && echo got || echo held")" = "got" ] || { say "STOP: lock acquire failed"; exit 4; }
release_lock() {
    sshq "o=\$(cat /tmp/gaudi_card.lock/owner 2>/dev/null || true); if [ \"\$o\" = '$TOKEN' ]; then rm -f /tmp/gaudi_card.lock/owner && rmdir /tmp/gaudi_card.lock; fi; test -e /tmp/gaudi_card.lock && echo lock_still_held || echo lock_absent" | tr -d '\r' | tail -1 | tee -a "$LOG"
}
cleanup() { release_lock >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

b2=$(sshq 'c=$(docker ps -q | wc -l); p=$(ps -eo comm= | grep -cE "^(test-backend|llama-|gaudi-bringup)" || true); echo "c=$c p=$p"' | tr -d '\r')
r_init=$(resets)
say "STAGE_START stage=$STAGE token=$TOKEN postcheck=$b2 resets=$r_init"
[ "$b2" = "c=0 p=0" ] || { say "STOP: card busy right after lock"; exit 4; }

drop_model_cache() {
    ssh -o ConnectTimeout=120 -o BatchMode=yes "$HOST" 'python3 -c "
import os
d = \"/home/chraac/gaudi-device/build_gaudi/models\"
names = (\"Qwen3.8-27B-q4.gguf\", \"meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf\")
for n in names:
    p = os.path.join(d, n)
    try:
        fd = os.open(p, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
    except OSError: pass
"' >/dev/null 2>&1
}

archive_remote_logs() {
    sshq 'python3 -c "
import os, shutil
src = os.path.expanduser(\"~/gaudi-device-phase6/run_logs/gaudi\")
dst = os.path.expanduser(\"~/gaudi-device-phase6/run_archive\")
if os.path.isdir(src):
    for root, dirs, files in os.walk(src):
        for f in files:
            p = os.path.join(root, f)
            rel = os.path.relpath(p, src)
            q = os.path.join(dst, rel)
            os.makedirs(os.path.dirname(q), exist_ok=True)
            shutil.move(p, q)
"' >/dev/null 2>&1
}

run_one() {
    local mode=$1 label=$2 r0 r1 rc=0 gate dlog rawl
    local why
    why=$(sshq 'c=$(docker ps -q | wc -l); p=$(ps -eo comm= | grep -cE "^(test-backend|llama-|gaudi-bringup)" || true); echo "c=$c p=$p"' | tr -d '\r')
    [ "$why" = "c=0 p=0" ] || { say "STOP: remote not idle before $label ($why)"; exit 4; }
    case "$mode" in cell_*) ;; *) drop_model_cache ;; esac
    r0=$(resets)
    say "ARM_START $label mode=$mode r0=$r0"
    bash docker-gaudi/run_device.sh --host "$HOST" --remote-dir '~/gaudi-device-phase6' \
        --sync-check --build-dir "$TREE" \
        --env COMPOSE_PROJECT_NAME=gaudi-p6l1 \
        -- bash ./p6_l1_card.sh "$mode" "$TAG" "$label" \
        > "$OUT/arms/${label}.console.log" 2>&1 || rc=$?
    r1=$(resets)
    dlog=$(ls run_logs/gaudi/device/${TAG}/p6l1_${label}.*.log 2>/dev/null | head -1 || true)
    if [ -z "$dlog" ] || [ ! -f "$dlog" ]; then
        say "STOP: fetched log missing for $label (rc=$rc)"; exit 5
    fi
    cp "$dlog" "$RAW/${label}.log"
    local sout="run_logs/gaudi/device/${TAG}/p6l1_${label}.stdout.txt"
    [ -f "$sout" ] && cp "$sout" "$RAW/${label}.stdout"
    archive_remote_logs
    gate=$(grep -a '^  gate: ' "$RAW/${label}.log" 2>/dev/null | tail -1 | sed 's/^  gate: //')
    say "ARM_END $label rc=$rc resets=$r0->$r1 gate=${gate:-MISSING}"
    echo "ARM $label mode=$mode rc=$rc resets=$r0->$r1 gate=${gate:-MISSING}" >> "$OUT/summary_arms.txt"
    if [ "$r0" != "$r1" ] || [ "$r0" = "ERR" ]; then say "STOP: reset count changed/unknown $r0 -> $r1 at $label"; exit 4; fi
    if [ "$rc" != 0 ] || [ "$gate" != "PASS" ]; then say "STOP: arm harness gate failed $label (rc=$rc gate=$gate)"; exit 5; fi
}

: > "$OUT/summary_arms.txt"
case "$STAGE" in
    bench)
        run_one cell_silu cell_silu
        run_one cell_conv cell_conv
        for r in 1 2 3 4; do
            if [ $((r % 2)) = 1 ]; then run_one bench_off bench_off_r$r; run_one bench_on bench_on_r$r
            else run_one bench_on bench_on_r$r; run_one bench_off bench_off_r$r; fi
        done
        run_one bench_empty bench_empty_e1
        run_one bench_empty bench_empty_e2
        run_one bench_diag_cu0 bench_diag_cu0_d1
        ;;
    guard_text)
        for r in 1 2 3 4; do
            if [ $((r % 2)) = 1 ]; then run_one 1b_off 1b_off_r$r; run_one 1b_on 1b_on_r$r
            else run_one 1b_on 1b_on_r$r; run_one 1b_off 1b_off_r$r; fi
        done
        run_one text_off text_off
        run_one text_on text_on
        run_one text_empty text_empty
        ;;
    ppl_dec)
        run_one ppl_dec_off ppl_dec_off1
        run_one ppl_dec_on ppl_dec_on
        run_one ppl_dec_off ppl_dec_off2
        ;;
    ppl_pre)
        run_one ppl_pre_off ppl_pre_off1
        run_one ppl_pre_on ppl_pre_on
        run_one ppl_pre_off ppl_pre_off2
        ;;
esac

# Release lock before local analysis so card is free immediately once arms finish.
rl=$(release_lock)
say "LOCK_RELEASED result=$rl"
trap - EXIT
# Verify remote clean state post-release
sleep 2
st=$(busy_state)
say "POST_RELEASE busy_state='${st:-free}'"

python -I docker-gaudi/tools/p6_l1_analyze.py "$STAGE" --raw "$RAW" --out "$OUT" | tee -a "$LOG"
exit ${PIPESTATUS[0]}
