#!/bin/bash
# h1500_tail.sh -- small completion slot for h1500 (tg64 off/on hit check + fl pp512).
# Appends to the SAME remote/local run dir h1500_1798791151 (distinct tags).
# One lock hold, owner-checked release, resets N->N, fault=0, mock=0, HL225 attested.
set -u
HOST=chraac@192.168.1.115
LOCK=/tmp/gaudi_card.lock
ROOT=/h/code/cpp/ml/llama-cpp-qnn-builder
TOKEN="h1500tail_$(date +%s)_$$"
RUN=1798791151
OUTROOT="$ROOT/run_logs/gaudi/device/h1500_${RUN}"
LOG="$ROOT/run_logs/gaudi/h1500_tail_${RUN}.log"
: > "$LOG"
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
sshqn() { ssh -o BatchMode=yes -o ConnectTimeout=10 "$HOST" "$@"; }

PC_DIR=/home/chraac/gaudi-device-h1500k
PK_DIR=/home/chraac/gaudi-device-h1500c
TREE_PC="$ROOT/build_gaudi_h1505_ctrl"
TREE_PK="$ROOT/build_gaudi_h1500_cand"

STATE_CMD='echo "LOCK:$(test -e /tmp/gaudi_card.lock && echo held || echo free) DOCKER:$(docker ps -q 2>/dev/null | wc -l | tr -d " ") COMPUTE:$(ps -eo comm= | grep -cE "^(llama-|test-backend|gaudi-bringup)" || true) RESETS:$(journalctl -k -b --no-pager | grep -c "Successfully finished resetting")"'
state_line() { sshqn "$STATE_CMD" 2>/dev/null | tr -d '\r' | tail -1; }
field() { printf '%s\n' "$1" | sed -nE "s/.*$2:([^ ]*).*/\1/p"; }

our=0
release() {
    if [ "$our" = 1 ]; then
        local res
        res=$(sshqn "o=\$(cat $LOCK/owner 2>/dev/null | tr -d '\r\n'); if [ \"\$o\" = '$TOKEN' ]; then rm -rf $LOCK && echo RELEASED; else echo NOT_OWNER; fi" 2>/dev/null | tr -d '\r')
        say "LOCK_RELEASE token=$TOKEN result=${res:-NONE}"
        our=0
    fi
}
trap release EXIT INT TERM

t0=$(date +%s)
while :; do
    st=$(state_line)
    lk=$(field "$st" LOCK); dk=$(field "$st" DOCKER); cp=$(field "$st" COMPUTE)
    say "CARD_STATE $st"
    if [ "$lk" = free ] && [ "$dk" = 0 ] && [ "$cp" = 0 ]; then
        if sshqn "mkdir $LOCK 2>/dev/null && printf '%s' '$TOKEN' > $LOCK/owner" 2>/dev/null; then
            our=1
            break
        fi
    fi
    if [ $(( $(date +%s) - t0 )) -ge 1800 ]; then say "PENDING-BUSY"; exit 5; fi
    sleep 30
done
R0=$(sshqn 'journalctl -k -b --no-pager | grep -c "Successfully finished resetting"' 2>/dev/null | tr -d '\r')
say "LOCK_ACQUIRED R0=$R0"

run_one() { # tree rdir tag extra
    local tree=$1 rdir=$2 tag=$3 extra=$4
    local st R lmd5 lmd5_exp sum kv rc fl mock hl
    st=$(state_line)
    R=$(field "$st" RESETS)
    [ "$R" = "$R0" ] && [ "$(field "$st" LOCK)" = held ] && [ "$(field "$st" DOCKER)" = 0 ] && [ "$(field "$st" COMPUTE)" = 0 ] || { say "STOP_BOUNDARY tag=$tag st=$st"; exit 6; }
    sshqn "python3 -c 'import os
for root in [\"$rdir/build_gaudi/models\"]:
    for b,ds,fs in os.walk(root):
        for f in fs:
            p=os.path.join(b,f)
            try:
                fd=os.open(p,os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)
            except OSError: pass'" 2>/dev/null || true
    say "RUN tag=$tag extra=[$extra]"
    cd "$ROOT" || exit 1
    ./docker-gaudi/run_device.sh --host "$HOST" --build-dir "$tree" \
        --remote-dir "$rdir" --env COMPOSE_PROJECT_NAME=h1505rc --sync-check -- \
        env H1500_M=pp H1500_T="$tag" H1500_R="$RUN" $extra bash /mnt/run_logs/h1500_arm.sh \
        > "$ROOT/run_logs/gaudi/h1500_${tag}_driver.log" 2>&1 || true
    sum="$OUTROOT/${tag}.summary.txt"
    [ -s "$sum" ] || { say "MISSING_SUM tag=$tag"; exit 1; }
    kv=$(tr -d '\r' < "$sum")
    rc=$(printf '%s\n' "$kv" | grep '^ARM_RC=' | cut -d= -f2)
    fl=$(printf '%s\n' "$kv" | grep '^FAULT_LINES=' | cut -d= -f2)
    mock=$(printf '%s\n' "$kv" | grep '^MOCK_LINES=' | cut -d= -f2)
    hl=$(printf '%s\n' "$kv" | grep '^HL225_LINES=' | cut -d= -f2)
    lmd5=$(printf '%s\n' "$kv" | grep '^LIB_SO_MD5=' | cut -d= -f2)
    lmd5_exp=$(md5sum "$tree/libggml-gaudi.so" | awk '{print $1}')
    say "ARM_DONE tag=$tag rc=$rc fault=$fl mock=$mock hl225=$hl lib_ok=$([ "$lmd5" = "$lmd5_exp" ] && echo yes || echo NO) bench=$(grep -c 'pp512\|tg64' "$sum")"
    st=$(state_line); R=$(field "$st" RESETS)
    [ "$R" = "$R0" ] || { say "STOP_RESET_CHANGED R0=$R0 R=$R"; exit 4; }
    if [ "$rc" != 0 ] || [ "$fl" != 0 ] || [ "$mock" != 0 ] || [ "${hl:-0}" -lt 1 ] || [ "$lmd5" != "$lmd5_exp" ]; then
        say "STOP_ARM_BAD tag=$tag"; exit 7
    fi
}

run_one "$TREE_PK" "$PK_DIR" tg27_off "H1500_G=q8 H1500_Q=0 H1500_N=64"
run_one "$TREE_PK" "$PK_DIR" tg27_on "H1500_G=q8 H1500_Q=0 H1500_N=64 H1500_K=1"
run_one "$TREE_PC" "$PC_DIR" fl_pp_ctrl_1 "H1500_G=q8 H1500_Q=512 H1500_N=0"
run_one "$TREE_PK" "$PK_DIR" fl_pp_cand_2 "H1500_G=q8 H1500_Q=512 H1500_N=0"
run_one "$TREE_PK" "$PK_DIR" fl_pp_cand_3 "H1500_G=q8 H1500_Q=512 H1500_N=0"
run_one "$TREE_PC" "$PC_DIR" fl_pp_ctrl_4 "H1500_G=q8 H1500_Q=512 H1500_N=0"

REND=$(sshqn 'journalctl -k -b --no-pager | grep -c "Successfully finished resetting"' 2>/dev/null | tr -d '\r')
release
say "TAIL_DONE resets=$R0->$REND lock_absent=$(sshqn "test -e $LOCK && echo no || echo yes" | tr -d '\r')"
