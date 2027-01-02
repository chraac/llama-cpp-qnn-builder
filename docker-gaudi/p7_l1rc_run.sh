#!/bin/bash
# L1 PPL root-cause host runner. ONE card owner, token lock, idle polls, reset equality.
set -u
cd "$(dirname "$0")/.." || exit 1
HOST="chraac@192.168.1.115"
TREE="${P7_TREE:-/h/code/cpp/ml/llama-cpp-qnn-builder/build_gaudi_l1rc}"
TAG="${P7_TAG:-p7l1rc}"
OUT="${P7_OUT:-run_logs/gaudi/device/p7_l1rc}"
mkdir -p "$OUT" || exit 1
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

[ -x "$TREE/llama-perplexity" ] || [ -f "$TREE/llama-perplexity" ] || { say "missing llama-perplexity"; exit 2; }
[ -f "$TREE/h1363_ppl_corpus.txt" ] || { say "missing corpus"; exit 2; }
cp docker-gaudi/p7_l1rc_card.sh "$TREE/p7_l1rc_card.sh"
chmod +x "$TREE/p7_l1rc_card.sh" "$TREE/llama-perplexity"
printf '0f546af404\n' > "$TREE/build_rev.txt"
md5sum "$TREE/libggml-gaudi.so" "$TREE/kernels/gemv_q4_0_blk128shuf_xp_gaudi2.o" > "$OUT/staged_md5.txt"

okp=0; waited=0
while [ "$okp" -lt 3 ]; do
    b=$(busy_state)
    if [ -z "$b" ]; then okp=$((okp+1)); else okp=0; say "card busy ($b) waiting..."; fi
    [ "$okp" -lt 3 ] && sleep 15
    waited=$((waited+15))
    if [ "$waited" -ge 1800 ]; then say "TIMEOUT waiting for card free"; exit 3; fi
done

TOKEN="${TAG}-$(date +%s)-$$"
[ "$(sshq "mkdir /tmp/gaudi_card.lock 2>/dev/null && echo $TOKEN > /tmp/gaudi_card.lock/owner && echo got || echo held")" = "got" ] || { say "STOP: lock acquire failed"; exit 4; }
release_lock() {
    sshq "o=\$(cat /tmp/gaudi_card.lock/owner 2>/dev/null || true); if [ \"\$o\" = '$TOKEN' ]; then rm -f /tmp/gaudi_card.lock/owner && rmdir /tmp/gaudi_card.lock; fi; test -e /tmp/gaudi_card.lock && echo lock_still_held || echo lock_absent" | tr -d '\r' | tail -1
}
trap 'release_lock >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

b2=$(sshq 'c=$(docker ps -q | wc -l); p=$(ps -eo comm= | grep -cE "^(test-backend|llama-|gaudi-bringup)" || true); echo "c=$c p=$p"' | tr -d '\r')
r0=$(resets)
say "WINDOW_START r0=$r0 postcheck=$b2 token=$TOKEN"
[ "$b2" = "c=0 p=0" ] || { say "STOP: raced after mkdir ($b2)"; exit 4; }

rc=0
bash docker-gaudi/run_device.sh --host "$HOST" --remote-dir '~/gaudi-device-phase6' \
    --sync-check --build-dir "$TREE" \
    --env COMPOSE_PROJECT_NAME=gaudi-p6cells \
    -- bash "./p7_l1rc_card.sh" "$TAG" > "$OUT/console.log" 2>&1 || rc=$?
r1=$(resets)

rm -rf "$OUT/raw"
mkdir -p "$OUT/raw"
sshq "tar -C ~/gaudi-device-phase6/run_logs/gaudi/$TAG -cf - . 2>/dev/null" | tar -C "$OUT/raw" -xf - 2>/dev/null || true
# also clean remote scratch outside run_logs/gaudi explicitly (card script trap should have removed it)
sshq 'rm -rf ~/gaudi-device-phase6/run_logs/l1rc_scratch' || true

rl=$(release_lock)
say "LOCK_RELEASED result=$rl"
trap - EXIT
sleep 2
st=$(busy_state)
say "WINDOW_END proc_rc=$rc r0=$r0 r1=$r1 post_release_busy='${st:-free}'"

[ "$r0" != "ERR" ] && [ "$r0" = "$r1" ] || { say "STOP: reset count changed or unknown ($r0 -> $r1)"; exit 4; }
[ -f "$OUT/raw/summary.txt" ] || { say "STOP: summary missing locally (proc_rc=$rc)"; exit 5; }
grep -aq 'gate: HARNESS_OK' "$OUT/raw/summary.txt" || { say "harness FAIL in summary"; exit 6; }

python -I docker-gaudi/tools/p7_l1rc_analyze.py --raw "$OUT/raw" --out "$OUT" | tee -a "$LOG"
exit ${PIPESTATUS[0]}
