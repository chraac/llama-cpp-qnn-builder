#!/bin/bash
# Usage: mctx_lock_wrap.sh <tag> -- <local cmd...>
# Holds /tmp/gaudi_card.lock on card host for the duration of local cmd.
set -uo pipefail

TAG="$1"; shift
if [ "${1:-}" = "--" ]; then shift; fi
HOST="chraac@192.168.1.115"
TOKEN="mctx-${TAG}-$(date +%s)-$$"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15 "$HOST")

ACQ=$("${SSH[@]}" 'bash -s --' "$TOKEN" <<'EOF'
set -e
TOKEN="$1"
if [ -e /tmp/gaudi_card.lock ]; then echo "LOCK_BUSY" >&2; exit 20; fi
NP=$(docker ps -q | wc -l)
if [ "$NP" -ne 0 ]; then echo "DOCKER_BUSY n=$NP" >&2; exit 21; fi
PROCS=$(ps -eo comm | python3 -c "import sys; pats=('test-backend-op','llama-','gaudi-bringup'); print(sum(1 for l in sys.stdin if l.strip().startswith(pats)))")
if [ "$PROCS" -ne 0 ]; then echo "PROCS_BUSY n=$PROCS" >&2; exit 22; fi
mkdir /tmp/gaudi_card.lock || { echo "MKDIR_FAIL" >&2; exit 23; }
printf '%s' "$TOKEN" > /tmp/gaudi_card.lock/owner
R0=$(journalctl -k -b --no-pager | awk '/Successfully finished resetting/{n++} END{print n+0}')
echo "ACQUIRED R0=$R0"
EOF
)
ARC=$?
echo "$ACQ"
if [ "$ARC" -ne 0 ] || ! echo "$ACQ" | grep -q "ACQUIRED R0="; then
    echo "LOCK_ACQUIRE_FAILED rc=$ARC"
    exit 1
fi
R0=$(echo "$ACQ" | sed -n 's/.*R0=\([0-9][0-9]*\).*/\1/p')

set +e
"$@"
RC=$?
set -e

REL=$("${SSH[@]}" 'bash -s --' "$TOKEN" <<'EOF'
TOKEN="$1"
OWN=$(cat /tmp/gaudi_card.lock/owner 2>/dev/null || true)
R1=$(journalctl -k -b --no-pager | awk '/Successfully finished resetting/{n++} END{print n+0}')
ND=$(docker ps -q | wc -l)
PROCS=$(ps -eo comm | python3 -c "import sys; pats=('test-backend-op','llama-','gaudi-bringup'); print(sum(1 for l in sys.stdin if l.strip().startswith(pats)))")
RELEASED=0
if [ "$OWN" = "$TOKEN" ]; then
    rm -f /tmp/gaudi_card.lock/owner
    if rmdir /tmp/gaudi_card.lock 2>/dev/null; then RELEASED=1; fi
fi
echo "POST R1=$R1 DOCKER=$ND PROCS=$PROCS RELEASED=$RELEASED OWNER_MATCH=$([ "$OWN" = "$TOKEN" ] && echo yes || echo no)"
EOF
)
echo "$REL"
SUM="F:/temp/${TAG}_lock_summary.txt"
{
    echo "TAG=$TAG"
    echo "TOKEN=$TOKEN"
    echo "LOCAL_RC=$RC"
    echo "ACQ=$ACQ"
    echo "R0=$R0"
    echo "POST=$REL"
} | tee "$SUM"
echo "$REL" | grep -q "R1=$R0 " || { echo "RESET_COUNT_CHANGED_OR_MISMATCH R0=$R0"; exit 90; }
echo "$REL" | grep -q "RELEASED=1" || { echo "LOCK_NOT_RELEASED"; exit 91; }
exit "$RC"
