#!/bin/bash
# Window 6 partition-sweep host runner. ONE card owner; same lock/reset etiquette as p7_q4abl_run.sh.
set -u
cd "$(dirname "$0")/.." || exit 1
HOST="chraac@192.168.1.115"
TREE=/h/code/cpp/ml/llama-cpp-qnn-builder/build_gaudi_p7_base
VARIANTS="${P7_VARIANTS:-full,nomem_nocvt,floor}"
SHAPES="${P7_SHAPES:-s24_5120x12288,in_proj_5120x10240,down_17408x5120}"
PARTS_LIST="${P7_PARTS:-24,12,6,3,2}"
VDIR="${P7_VDIR:-run_logs/gaudi/device/p7_q4abl5/variants}"
TAG="${P7_TAG:-p7q4ablparts}"
OUT="${P7_OUT:-run_logs/gaudi/device/p7_q4abl_w6}"
mkdir -p "$OUT/raw" || exit 1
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

[ -f "$TREE/test-gaudi-q4xp-abl-card" ] || { say "missing cell binary"; exit 2; }
rm -rf "run_logs/gaudi/device/$TAG"
IFS=',' read -r -a VARLIST <<< "$VARIANTS"
for v in "${VARLIST[@]}"; do
    src="$VDIR/q4xp_ab_${v}_gaudi2.o"
    [ -f "$src" ] || { say "missing variant $src"; exit 2; }
    cp "$src" "$TREE/kernels/q4xp_ab_${v}_gaudi2.o" || exit 2
done
(cd "$TREE/kernels" && for v in "${VARLIST[@]}"; do md5sum "q4xp_ab_${v}_gaudi2.o"; done) > "$OUT/staged_o_md5.txt"
cp docker-gaudi/p7_q4abl_parts_card.sh "$TREE/p7_q4abl_parts_card.sh"
chmod +x "$TREE/p7_q4abl_parts_card.sh" "$TREE/test-gaudi-q4xp-abl-card"
printf '0f546af404\n' > "$TREE/build_rev.txt"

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
say "WINDOW_START r0=$r0 postcheck=$b2 token=$TOKEN parts=$PARTS_LIST"
[ "$b2" = "c=0 p=0" ] || { say "STOP: raced after mkdir ($b2)"; exit 4; }

rc=0
bash docker-gaudi/run_device.sh --host "$HOST" --remote-dir '~/gaudi-device-phase6' \
    --sync-check --build-dir "$TREE" \
    --env COMPOSE_PROJECT_NAME=gaudi-p6cells \
    -- bash "./p7_q4abl_parts_card.sh" "$TAG" "$SHAPES" "$VARIANTS" "$PARTS_LIST" > "$OUT/console.log" 2>&1 || rc=$?
r1=$(resets)

rm -f "$OUT/raw"
mkdir -p "$OUT/raw"
# pull the run logs from the run archive under run_logs/gaudi/device/<TAG> that run_device.sh fetched
SRC=""
[ -d "run_logs/gaudi/device/$TAG" ] && SRC="run_logs/gaudi/device/$TAG"
if [ -z "$SRC" ]; then
    sshq "tar -C ~/gaudi-device-phase6/run_logs/gaudi/$TAG -cf - . 2>/dev/null" | tar -C "$OUT/raw" -xf - 2>/dev/null || true
else
    cp -r "$SRC"/. "$OUT/raw/" 2>/dev/null || true
fi

rl=$(release_lock)
say "LOCK_RELEASED result=$rl"
trap - EXIT
sleep 2
st=$(busy_state)
say "WINDOW_END proc_rc=$rc r0=$r0 r1=$r1 post_release_busy='${st:-free}'"

[ "$r0" != "ERR" ] && [ "$r0" = "$r1" ] || { say "STOP: reset count changed or unknown ($r0 -> $r1)"; exit 4; }
[ -f "$OUT/raw/summary.txt" ] || { say "STOP: summary missing locally (proc_rc=$rc)"; exit 5; }

python -I "${P7_ANALYZER:-docker-gaudi/tools/p7_q4abl_parts_analyze.py}" --raw "$OUT/raw" --out "$OUT" | tee -a "$LOG"
exit ${PIPESTATUS[0]}
