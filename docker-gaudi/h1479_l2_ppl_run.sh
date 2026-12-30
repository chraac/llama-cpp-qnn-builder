#!/bin/bash
# h1479 L2 perplexity runner (dev box). Chains after phase 12's card lock releases cleanly.
set -u
cd "$(dirname "$0")/.." || exit 1
HOST="chraac@192.168.1.115"
TREE=/h/code/cpp/ml/llama-cpp-qnn-builder/build_gaudi_h1479_l2_ppl
TAG=h1479l2ppl; REV=3455f8f9a2
OUT=run_logs/gaudi/device/${TAG}
mkdir -p "$OUT/arms"
LOG=$OUT/launch.log
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@" 2>/dev/null; }
resets() { sshq 'journalctl -k | tr -d "\r" | grep -c "Successfully finished resetting" || true' | tr -d '\r' | tail -1; }

cp docker-gaudi/h1479_l2_ppl_card.sh "$TREE/"
printf '3455f8f9a2\n' > "$TREE/build_rev.txt"

idle_remote() {
    local s
    s=$(sshq 'test -e /tmp/gaudi_card.lock && echo lock || echo nolock; echo c=$(docker ps -q | wc -l); pgrep -x llama-bench; pgrep -x llama-perplexity; pgrep -x llama-cli; pgrep -x gaudi-bringup; true')
    s=$(echo "$s" | tr -d '\r')
    [ "$s" = $'nolock\nc=0' ]
}

# Need 4 consecutive idle polls 20 s apart (80 s stable free window) before taking lock.
ok=0; waited=0
while [ "$ok" -lt 4 ]; do
    if idle_remote; then ok=$((ok+1)); else ok=0; fi
    say "waiting for card free (stable polls=$ok waited=${waited}s)"
    [ "$ok" -lt 4 ] && sleep 20
    waited=$((waited+20))
    if [ "$waited" -ge 7200 ]; then say "TIMEOUT waiting 2h for card free -- exiting"; exit 3; fi
done

if [ "$(sshq 'mkdir /tmp/gaudi_card.lock 2>/dev/null && echo got || echo held')" != "got" ]; then
    say "STOP: lost lock race at acquire"; exit 4
fi
trap 'sshq "rmdir /tmp/gaudi_card.lock 2>/dev/null || true"; say "lock released by trap"' EXIT
say "LOCK TAKEN rev=$REV resets=$(resets)"

drop_cache() {
    ssh -o ConnectTimeout=180 -o BatchMode=yes "$HOST" 'python3 -c "
import os
for base, dirs, files in os.walk(os.path.expanduser(\"~/gaudi-device\")):
    for f in files:
        p = os.path.join(base, f)
        try:
            fd = os.open(p, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
        except OSError: pass
"' >/dev/null 2>&1
}
run_one() { # <mode> <label> <bs> <ch>
    local mode=$1 label=$2 bs=$3 ch=$4 why r0 r1 rc=0 t0 el gate dlog summary
    why=$(sshq 'c=$(docker ps -q | wc -l); p=$(pgrep -x llama-bench; pgrep -x llama-cli; pgrep -x llama-perplexity; pgrep -x gaudi-bringup); if [ "$c" != 0 ] || [ -n "$p" ]; then echo busy; else echo idle; fi')
    [ "$why" = "idle" ] || { say "STOP: card not idle before $label ($why)"; exit 4; }
    sshq 'test -f ~/gaudi-device/build_gaudi/h1479_l2_ppl_card.sh' || sshq 'rm -f ~/gaudi-device/.sync_hash'
    drop_cache
    r0=$(resets); t0=$(date +%s)
    say "ARM_START $label mode=$mode bs=$bs ch=$ch resets=$r0"
    bash docker-gaudi/run_device.sh --host "$HOST" --sync-check --build-dir "$TREE" -- env PPL_CHUNKS="$ch" PPL_BS="$bs" bash ./h1479_l2_ppl_card.sh "$mode" "$TAG" "$label" \
        > "$OUT/arms/${label}.console.log" 2>&1 || rc=$?
    el=$(( $(date +%s) - t0 ))
    r1=$(resets)
    dlog="$OUT/h1479l2_${label}.${REV}.log"
    gate=$(grep -a '^  gate: ' "$dlog" 2>/dev/null | tail -1 | sed 's/^  gate: //')
    summary=$(grep -aE 'Final estimate|attest=' "$dlog" 2>/dev/null | tr '\n' ' ' | cut -c1-200)
    say "ARM_END $label rc=$rc elapsed_s=$el resets=$r0->$r1 gate=${gate:-MISSING} | $summary"
    echo "ARM $label rc=$rc resets=$r0->$r1 gate=${gate:-MISSING}" >> "$OUT/summary_arms.txt"
    if [ "$r0" != "$r1" ]; then say "STOP: reset count changed $r0 -> $r1 at $label"; exit 4; fi
    if [ "$rc" != 0 ] || [ "$gate" != "PASS" ]; then say "STOP: arm $label failed (rc=$rc gate=$gate)"; exit 1; fi
}

run_one off ppl_dec_off1 1 4
run_one on  ppl_dec_on   1 4
run_one off ppl_dec_off2 1 4
run_one off ppl_pre_off  512 20
run_one on  ppl_pre_on   512 20
say "ALL L2 PPL DONE"
