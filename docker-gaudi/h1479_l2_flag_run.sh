#!/bin/bash
# h1479 L2 FLAGLESS default-ON gate runner (dev box). Run ONLY after PPL PASS and flip binary built in build_gaudi_h1479_l2_flip.
set -u
cd "$(dirname "$0")/.." || exit 1
HOST="chraac@192.168.1.115"
TREE=/h/code/cpp/ml/llama-cpp-qnn-builder/build_gaudi_h1479_l2_flip
TAG=h1479l2flag; REV=3455f8f9a2
OUT=run_logs/gaudi/device/${TAG}
mkdir -p "$OUT/arms"
LOG=$OUT/launch.log
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@" 2>/dev/null; }
resets() { sshq 'journalctl -k | tr -d "\r" | grep -c "Successfully finished resetting" || true' | tr -d '\r' | tail -1; }

cp docker-gaudi/h1479_l2_flag_card.sh "$TREE/"
printf '3455f8f9a2\n' > "$TREE/build_rev.txt"

# wait until card free (lock free + 0 containers + no compute procs, 3 polls 20 s apart)
ok=0; waited=0
while [ "$ok" -lt 3 ]; do
    st=$(sshq 'test -e /tmp/gaudi_card.lock && echo held || echo free; docker ps -q | wc -l; pgrep -x llama-bench; pgrep -x llama-perplexity; pgrep -x llama-cli; pgrep -x gaudi-bringup; true' | tr -d '\r')
    if [ "$st" = $'free\n0' ]; then ok=$((ok+1)); else ok=0; fi
    [ "$ok" -lt 3 ] && sleep 20
    waited=$((waited+20))
    if [ "$waited" -ge 3600 ]; then say "TIMEOUT waiting for card free"; exit 3; fi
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
run_one() { # <mode> <label>
    local mode=$1 label=$2 why r0 r1 rc=0 t0 el gate dlog lines
    why=$(sshq 'c=$(docker ps -q | wc -l); p=$(pgrep -x llama-bench; pgrep -x llama-cli; pgrep -x llama-perplexity); if [ "$c" != 0 ] || [ -n "$p" ]; then echo busy; else echo idle; fi')
    [ "$why" = "idle" ] || { say "STOP: card not idle before $label ($why)"; exit 4; }
    sshq 'test -f ~/gaudi-device/build_gaudi/h1479_l2_flag_card.sh' || sshq 'rm -f ~/gaudi-device/.sync_hash'
    drop_cache
    r0=$(resets); t0=$(date +%s)
    say "ARM_START $label cmd=$mode"
    bash docker-gaudi/run_device.sh --host "$HOST" --sync-check --build-dir "$TREE" -- bash ./h1479_l2_flag_card.sh "$mode" "$TAG" "$label" \
        > "$OUT/arms/${label}.console.log" 2>&1 || rc=$?
    el=$(( $(date +%s) - t0 ))
    r1=$(resets)
    dlog="$OUT/h1479l2flag_${label}.${REV}.log"
    gate=$(grep -a '^  gate: ' "$dlog" 2>/dev/null | tail -1 | sed 's/^  gate: //')
    lines=$(grep -aE 'pool_sram_loads=|bench:' "$dlog" 2>/dev/null | tr '\n' ' ' | cut -c1-240)
    say "ARM_END $label rc=$rc elapsed_s=$el resets=$r0->$r1 gate=${gate:-MISSING} | $lines"
    echo "ARM $label mode=$mode rc=$rc resets=$r0->$r1 gate=${gate:-MISSING}" >> "$OUT/summary_arms.txt"
    if [ "$r0" != "$r1" ]; then say "STOP: reset count changed $r0 -> $r1 at $label"; exit 4; fi
    if [ "$rc" != 0 ] || [ "$gate" != "PASS" ]; then say "STOP: arm $label failed (rc=$rc gate=$gate)"; exit 1; fi
}

for r in 1 2 3 4; do
    if [ $((r % 2)) = 1 ]; then ord="off on"; else ord="on off"; fi
    for o in $ord; do run_one "bench_${o}" "bench_${o}_r${r}"; done
done
run_one bench_empty bench_empty_e1
run_one 1b_off 1b_off_r1
run_one 1b_on  1b_on_r1
run_one 1b_on  1b_on_r2
run_one 1b_off 1b_off_r2
run_one text_off text_off
run_one text_on text_on
say "ALL L2 FLAG GATE DONE"
