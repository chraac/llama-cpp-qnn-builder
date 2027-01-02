#!/bin/bash
# Phase 7 Q4 xp GEMV ablation ladder host runner (dev box). ONE card owner.
# Pre-reg: 3 fresh processes x (20 warm rounds + 100 timed rounds per variant, 8 variants interleaved Latin-square).
set -u
cd "$(dirname "$0")/.." || exit 1
HOST="chraac@192.168.1.115"
TREE=/h/code/cpp/ml/llama-cpp-qnn-builder/build_gaudi_p7_base
VARIANTS="${P7_VARIANTS:-full,nocvt,noshuf,nomac,nowld,noact,noepi,floor}"
VDIR="${P7_VDIR:-run_logs/gaudi/device/p7_q4xp_abl/variants}"
TAG="${P7_TAG:-p7q4abl}"
OUT="${P7_OUT:-run_logs/gaudi/device/p7_q4abl}"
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

[ -x "$TREE/test-gaudi-q4xp-abl-card" ] || [ -f "$TREE/test-gaudi-q4xp-abl-card" ] || { say "missing cell binary $TREE/test-gaudi-q4xp-abl-card"; exit 2; }
SHAPES="${P7_SHAPES:-gate_up_5120x17408,in_proj_5120x10240,qcur_5120x6144,down_17408x5120}"
PAIR="${P7_PAIR:-0}"
STREAMS="${P7_STREAMS:-0}"
IFS=',' read -r -a VARLIST <<< "$VARIANTS"
for v in "${VARLIST[@]}"; do
    src="$VDIR/q4xp_ab_${v}_gaudi2.o"
    [ -f "$src" ] || { say "missing variant $src"; exit 2; }
    cp "$src" "$TREE/kernels/q4xp_ab_${v}_gaudi2.o" || exit 2
done
# Record md5 manifest of exact staged variant objects locally BEFORE sync.
(cd "$TREE/kernels" && md5sum q4xp_ab_*_gaudi2.o) > "$OUT/staged_o_md5.txt"
cp docker-gaudi/p7_q4abl_card.sh "$TREE/p7_q4abl_card.sh"
chmod +x "$TREE/p7_q4abl_card.sh" "$TREE/test-gaudi-q4xp-abl-card"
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
say "WINDOW_START r0=$r0 postcheck=$b2 token=$TOKEN"
[ "$b2" = "c=0 p=0" ] || { say "STOP: raced after mkdir ($b2)"; exit 4; }

rc=0
bash docker-gaudi/run_device.sh --host "$HOST" --remote-dir '~/gaudi-device-phase6' \
    --sync-check --build-dir "$TREE" \
    --env COMPOSE_PROJECT_NAME=gaudi-p6cells \
    -- bash ./p7_q4abl_card.sh "$TAG" "$VARIANTS" "$SHAPES" "$PAIR" "$STREAMS" > "$OUT/console.log" 2>&1 || rc=$?
r1=$(resets)

# Pull raw per-run logs directly from isolated remote dir into $OUT/raw
rm -f "$OUT/raw"/run_r*.log
sshq "tar -C ~/gaudi-device-phase6/run_logs/gaudi/$TAG -cf - run_r1.log run_r2.log run_r3.log summary.txt 2>/dev/null" | tar -C "$OUT/raw" -xf - 2>/dev/null || true

rl=$(release_lock)
say "LOCK_RELEASED result=$rl"
trap - EXIT
sleep 2
st=$(busy_state)
say "WINDOW_END proc_rc=$rc r0=$r0 r1=$r1 post_release_busy='${st:-free}'"

[ "$r0" != "ERR" ] && [ "$r0" = "$r1" ] || { say "STOP: reset count changed or unknown ($r0 -> $r1)"; exit 4; }
[ -f "$OUT/raw/run_r1.log" ] && [ -f "$OUT/raw/run_r3.log" ] || { say "STOP: raw run logs missing locally"; exit 5; }
# the cell must have timed exactly the requested bodies (a dropped list falls back to the default)
if ! grep -aq "^variants=${VARIANTS}\r\?\$" "$OUT/raw/summary.txt"; then
    say "STOP: wrong variant list on card: $(grep -a '^variants=' "$OUT/raw/summary.txt" | tr -d '\r') (wanted ${VARIANTS})"; exit 6
fi
grep -a '^RUN ' "$OUT/raw/summary.txt" | tee -a "$LOG"
if ! grep -aF "shapes=${SHAPES} count=" "$OUT/raw/run_r1.log" >/dev/null; then
    say "STOP: shape list not confirmed in run_r1.log: $(grep -a 'Q4ABL] shapes=' "$OUT/raw/run_r1.log" | head -1 | tr -d '\r')"; exit 6
fi

python -I docker-gaudi/tools/p7_q4abl_analyze.py --raw "$OUT/raw" --out "$OUT" | tee -a "$LOG"
exit ${PIPESTATUS[0]}
