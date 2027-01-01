#!/bin/bash
# mm_perf_safe_launch.sh -- local driver for filtered MUL_MAT perf on user's card go.
# Uses build_gaudi_h1505_ctrl (88fbf15234, exact same tree/rev as user's perf run).
# Key auth only. One lock hold, smoke first (post-reset first contact), resets R0->R0.
set -u
HOST=chraac@192.168.1.115
LOCK=/tmp/gaudi_card.lock
ROOT=/h/code/cpp/ml/llama-cpp-qnn-builder
TOKEN="mmsafe_$(date +%s)_$$"
RUN="$(date +%s)"
RDIR=/home/chraac/gaudi-device-mmsafe
TREE="$ROOT/build_gaudi_h1505_ctrl"
OUTROOT="$ROOT/run_logs/gaudi/device/mmsafe_${RUN}"
LOG="$ROOT/run_logs/gaudi/mm_perf_safe_${RUN}.log"
mkdir -p "$ROOT/run_logs/gaudi"
: > "$LOG"
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
sshqn() { ssh -o BatchMode=yes -o ConnectTimeout=10 "$HOST" "$@"; }

STATE_CMD='echo "LOCK:$(test -e /tmp/gaudi_card.lock && echo held || echo free) DOCKER:$(docker ps -q 2>/dev/null | wc -l | tr -d " ") COMPUTE:$(ps -eo comm= | grep -cE "^(llama-|test-backend|gaudi-bringup)" || true) RESETS:$(journalctl -k -b --no-pager | grep -c "Successfully finished resetting")"'
state_line() { sshqn "$STATE_CMD" 2>/dev/null | tr -d '\r' | tail -1; }
field() { printf '%s\n' "$1" | sed -nE "s/.*$2:([^ ]*).*/\1/p"; }
ready_check() {
    sshqn 'python3 -c "
import subprocess,time
o=subprocess.run([\"journalctl\",\"-k\",\"-b\",\"--no-pager\",\"-o\",\"short-unix\"],capture_output=True,text=True).stdout
ls=[l for l in o.splitlines() if (\"Going to reset device\" in l or \"Successfully finished resetting\" in l)]
if not ls: print(\"READY:1 age=noreset\")
else:
    last=ls[-1]; age=time.time()-float(last.split()[0])
    ok=(\"Successfully finished resetting\" in last) and age>=45.0
    print(\"READY:%d age=%.1f\" % (1 if ok else 0, age))
"' 2>/dev/null | tr -d '\r' | tail -1
}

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

st=$(state_line)
rd=$(ready_check)
lk=$(field "$st" LOCK); dk=$(field "$st" DOCKER); cp=$(field "$st" COMPUTE)
say "PRECHECK state=$st ready=[$rd]"
if [ "$lk" != free ] || [ "$dk" != 0 ] || [ "$cp" != 0 ] || [ "$(printf '%s' "$rd" | grep -c '^READY:1')" != 1 ]; then
    say "ABORT_CARD_NOT_FREE_OR_NOT_READY"; exit 5
fi
if ! sshqn "mkdir $LOCK 2>/dev/null && printf '%s' '$TOKEN' > $LOCK/owner" 2>/dev/null; then
    say "ABORT_LOCK_RACE"; exit 5
fi
our=1
R0=$(sshqn 'journalctl -k -b --no-pager | grep -c "Successfully finished resetting"' | tr -d '\r')
say "LOCK_ACQUIRED R0=$R0"

sshqn "mkdir -p $RDIR/run_logs $RDIR/run_logs/_assets" >/dev/null 2>&1 || exit 1
sshqn "cat > '$RDIR/run_logs/mm_perf_safe_arm.sh'" < "$ROOT/docker-gaudi/mm_perf_safe_arm.sh" || exit 1
lmd=$(md5sum "$ROOT/docker-gaudi/mm_perf_safe_arm.sh" | awk '{print $1}')
rmd=$(sshqn "md5sum '$RDIR/run_logs/mm_perf_safe_arm.sh'" | awk '{print $1}' | tr -d '\r')
[ "$lmd" = "$rmd" ] || { say "ABORT_SCRIPT_MD5_MISMATCH"; exit 8; }
say "STAGED arm md5=$rmd"

run_arm() { # mode tag
    local mode=$1 tag=$2 rrc sum kv rc fl mock hl
    st=$(state_line)
    [ "$(field "$st" LOCK)" = held ] && [ "$(field "$st" DOCKER)" = 0 ] && [ "$(field "$st" COMPUTE)" = 0 ] || { say "STOP_BOUNDARY $st"; exit 6; }
    [ "$(field "$st" RESETS)" = "$R0" ] || { say "STOP_RESET_BEFORE tag=$tag state=$st"; exit 4; }
    say "RUN tag=$tag"
    cd "$ROOT" || exit 1
    ./docker-gaudi/run_device.sh --host "$HOST" --build-dir "$TREE" \
        --remote-dir "$RDIR" --env COMPOSE_PROJECT_NAME=h1505rc --sync-check -- \
        env MMSAFE_M="$mode" MMSAFE_T="$tag" MMSAFE_R="$RUN" bash /mnt/run_logs/mm_perf_safe_arm.sh \
        > "$ROOT/run_logs/gaudi/mmsafe_${tag}_driver.log" 2>&1 || true
    sum="$OUTROOT/${tag}.summary.txt"
    [ -s "$sum" ] || { say "MISSING_SUM tag=$tag"; exit 1; }
    kv=$(tr -d '\r' < "$sum")
    rc=$(printf '%s\n' "$kv" | grep '^ARM_RC=' | cut -d= -f2)
    fl=$(printf '%s\n' "$kv" | grep '^FAULT_LINES=' | cut -d= -f2)
    mock=$(printf '%s\n' "$kv" | grep '^MOCK_LINES=' | cut -d= -f2)
    hl=$(printf '%s\n' "$kv" | grep '^HL225_ATTEST=' | cut -d= -f2)
    say "ARM_DONE tag=$tag rc=$rc fault=$fl mock=$mock hl=$hl timed=$(printf '%s\n' "$kv" | grep '^TIMED_MULMAT=') nemo=$(printf '%s\n' "$kv" | grep '^NEMO_ROWS=')"
    R=$(sshqn 'journalctl -k -b --no-pager | grep -c "Successfully finished resetting"' | tr -d '\r')
    say "RESETS_NOW=$R (R0=$R0)"
    [ "$R" = "$R0" ] || { say "STOP_RESET_AFTER tag=$tag R=$R R0=$R0"; exit 4; }
    [ "$rc" = 0 ] && [ "$fl" = 0 ] && [ "$mock" = 0 ] && [ "${hl:-0}" -ge 1 ] || { say "STOP_ARM_BAD tag=$tag"; exit 7; }
}

run_arm smoke smoke_mmsafe || exit 1
[ "$(sed -nE 's/^SMOKE_OK=(.*)$/\1/p' "$OUTROOT/smoke_mmsafe.summary.txt" | tr -d '\r')" = 1 ] || { say "STOP_SMOKE_NOT_OK"; exit 7; }
run_arm perf mm_perf_filtered || exit 1

SUM="$OUTROOT/mm_perf_filtered.summary.txt"
L_T=$(sed -nE 's/^TBO_MD5=(.*)$/\1/p' "$SUM" | tr -d '\r')
L_T_LOCAL=$(md5sum "$TREE/test-backend-ops" | awk '{print $1}')
[ "$L_T" = "$L_T_LOCAL" ] || { say "TBO_MD5_MISMATCH $L_T vs $L_T_LOCAL"; exit 8; }
grep -E '^(TIMED_MULMAT|NEMO_ROWS|NOT_SUPPORTED_ROWS|STATUS_LINES|FAULT_LINES)=' "$SUM" | while read -r l; do say "RESULT $l"; done
[ "$(sed -nE 's/^NEMO_ROWS=(.*)$/\1/p' "$SUM" | tr -d '\r')" = 0 ] || { say "STOP_NEMO_LEAK"; exit 7; }

REND=$(sshqn 'journalctl -k -b --no-pager | grep -c "Successfully finished resetting"' | tr -d '\r')
release
say "DONE R0=$R0 REND=$REND lock_absent=$(sshqn "test -e $LOCK && echo yes || echo no" | tr -d '\r') out=$OUTROOT"
[ "$REND" = "$R0" ] || exit 4
exit 0
