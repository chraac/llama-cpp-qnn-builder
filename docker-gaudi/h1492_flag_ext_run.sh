#!/bin/bash
# Pre-registered sequential extension of h1492 flag A/B: +2 ABBA pairs of
# pure pp512 and +2 ABBA pairs of tg64 on the same two trees, STORE_PARTS unset.
set -u
LOCK=/tmp/gaudi_card.lock
HOST=chraac@192.168.1.115
ROOT=/h/code/cpp/ml/llama-cpp-qnn-builder
TOKEN="h1492flagext_$$_$(date +%s)"
RUN_ID="ext$(date +%s)"
our=0
rel() { if [ "$our" = 1 ]; then ssh -o BatchMode=yes "$HOST" "if [ -f $LOCK/owner ] && [ \"\$(cat $LOCK/owner)\" = '$TOKEN' ]; then rm -rf $LOCK; fi" >/dev/null 2>&1; fi }
trap rel EXIT INT TERM
say() { echo "[$(date -u +%FT%TZ)] $*"; }
sshqn() { ssh -o BatchMode=yes -o ConnectTimeout=10 "$HOST" "$@"; }

cp "$ROOT/docker-gaudi/h1492_flag_arm.sh" "$ROOT/build_gaudi_p3_sp1flag/h1492_flag_arm.sh" || exit 1
cp "$ROOT/docker-gaudi/h1492_flag_arm.sh" "$ROOT/build_gaudi_p3_sp8flag/h1492_flag_arm.sh" || exit 1

t0=$(date +%s)
while :; do
    if ! sshqn "test -e $LOCK" 2>/dev/null; then
        busy=$(sshqn "(docker ps --format '{{.Names}}' | grep -c 'gaudi-device' || true); (ps -eo comm | grep -cE '^(llama-|test-backend|gaudi-bringup)' || true)" 2>/dev/null | tr -d '\r' | tr '\n' ' ')
        set -- $busy
        if [ "${1:-1}" = 0 ] && [ "${2:-1}" = 0 ]; then
            if sshqn "mkdir $LOCK 2>/dev/null && echo '$TOKEN' > $LOCK/owner"; then
                our=1; break
            fi
        fi
    fi
    [ $(( $(date +%s) - t0 )) -gt 1800 ] && { say "LOCK_TIMEOUT"; exit 5; }
    sleep 15
done
R0=$(sshqn 'journalctl -k -b --no-pager | grep -c "Successfully finished resetting"' | tr -d '\r')
say "RUN_ID=$RUN_ID R0=$R0 lock=acquired"

run_arm() {
    local role=$1 tag=$2 kind=$3 tree rdir proj
    if [ "$role" = ctrl ]; then tree="$ROOT/build_gaudi_p3_sp1flag"; rdir='~/gaudi-device-p3sp1flag'; proj=gaudi-p3sp1flag; else tree="$ROOT/build_gaudi_p3_sp8flag"; rdir='~/gaudi-device-p3sp8flag'; proj=gaudi-p3sp8flag; fi
    ./docker-gaudi/run_device.sh --host "$HOST" --build-dir "$tree" --remote-dir "$rdir" --env COMPOSE_PROJECT_NAME=$proj --sync-check -- \
        env H1492_FLAG_RUN_ID="$RUN_ID" H1492_FLAG_TAG="$tag" H1492_FLAG_KIND="$kind" bash ./h1492_flag_arm.sh >/dev/null 2>&1
    local sum="$ROOT/run_logs/gaudi/device/h1492flag_$RUN_ID/${tag}.summary.txt"
    [ -s "$sum" ] || { say "MISSING_SUM tag=$tag"; exit 1; }
    local sp rc lib exp
    exp="e0e49d703e6c1741b22f47c53013783e"; [ "$role" = cand ] && exp="50f9cc154388bf669123b78ffecd1942"
    sp=$(grep -a '^KNOB_SP=' "$sum" | cut -d= -f2- | tr -d '\r')
    rc=$(grep -a '^ARM_RC=' "$sum" | cut -d= -f2- | tr -d '\r')
    lib=$(grep -a '^LIB_SO_MD5=' "$sum" | cut -d= -f2- | tr -d '\r')
    say "ARM tag=$tag rc=$rc sp=$sp lib_ok=$([ "$lib" = "$exp" ] && echo 1 || echo 0)"
    [ "$rc" = 0 ] && [ "$sp" = "(unset)" ] && [ "$lib" = "$exp" ] || { say "STOP arm gate failed tag=$tag"; exit 6; }
}
cd "$ROOT" || exit 1
# Pair A/B indices 4 and 5 for clean tagging; ABBA order within pair 4 and pair 5
run_arm ctrl pp512_ctrl_r4 pp512; run_arm cand pp512_cand_r4 pp512; run_arm cand pp512_cand_r5 pp512; run_arm ctrl pp512_ctrl_r5 pp512
run_arm ctrl tg64_ctrl_r3 tg64; run_arm cand tg64_cand_r3 tg64; run_arm cand tg64_cand_r4 tg64; run_arm ctrl tg64_ctrl_r4 tg64

R1=$(sshqn 'journalctl -k -b --no-pager | grep -c "Successfully finished resetting"' | tr -d '\r')
say "DONE ext resets=$R0->$R1 RUN_ID=$RUN_ID"
exit 0
