#!/bin/bash
# h1458 registry-bite card arms (bite tree vs tip merge tree). Card lock, idle
# check, reset count before/after every arm, one process at a time.
set -u
cd "$(dirname "$0")/.." || exit 1
HOST="${H1458_HOST:-chraac@192.168.1.115}"
OUT=run_logs/gaudi/device/h1458_slot_bite
mkdir -p "$OUT/arms" || exit 1
LOG="$OUT/launch.log"
TREE_BITE="$(cd build_gaudi_h1458_slot_bite && pwd)"; TREE_BITE="${TREE_BITE%/}"
TREE_TIP="$(cd build_gaudi_h1458_slot_merge && pwd)"; TREE_TIP="${TREE_TIP%/}"
REV=4f82f7cc69
FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device'
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }
reset_count() { sshq "journalctl -k | tr -d '\r' | grep -c 'Successfully finished resetting' || true" 2>/dev/null | tr -d '\r' | tail -1; }
card_busy() { sshq 'c=$(docker ps -q | wc -l); p=$(pgrep -x llama-bench; pgrep -x llama-cli; pgrep -x gaudi-bringup; pgrep -f "[t]est-backend-ops"); if [ "$c" != 0 ] || [ -n "$p" ]; then echo "busy: containers=$c procs=$(echo $p | tr "\n" " ")"; exit 0; fi; exit 1' 2>/dev/null; }
drop_page_cache() {
    ssh -o ConnectTimeout=120 -o BatchMode=yes "$HOST" 'python3 -c "
import os
for base in (os.path.expanduser(\"~/gaudi-device/build_gaudi/models\"), os.path.expanduser(\"~/gaudi-device/models\")):
    for root, dirs, files in os.walk(base):
        for f in files:
            p = os.path.join(root, f)
            try:
                fd = os.open(p, os.O_RDONLY)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                os.close(fd)
            except OSError:
                pass
"' 2>/dev/null
}
OUR_LOCK=0
lock_acquire() {
    local waited=0 ans
    while :; do
        ans=$(sshq 'if [ ! -e /tmp/gaudi_card.lock ]; then mkdir /tmp/gaudi_card.lock 2>/dev/null && echo GOT || echo RACE; else echo HELD; fi' 2>/dev/null | tr -d '\r' | tail -1)
        case "$ans" in
            GOT) OUR_LOCK=1; return 0 ;;
            RACE) sleep 2 ;;
            HELD) [ "$waited" -ge 600 ] && { say "STOP: card lock held 10 min; not running"; return 1; }; sleep 5; waited=$((waited+5)) ;;
            *) sleep 5; waited=$((waited+5)); [ "$waited" -le 600 ] || { say "STOP: ssh/lock probe failed"; return 1; } ;;
        esac
    done
}
lock_release() { if [ "$OUR_LOCK" = 1 ]; then sshq 'rmdir /tmp/gaudi_card.lock 2>/dev/null || true' >/dev/null 2>&1; OUR_LOCK=0; fi; }
trap 'lock_release' EXIT

run_arm() { # <name> <build-dir-name> <mode>
    local name=$1 bdir=$2 mode=$3
    local raw="run_logs/gaudi/device/bash_._h1458_bite_arm.sh_${mode}.${REV}.log"
    local r0 r1 rc=0 t0 elapsed fault=0
    drop_page_cache
    r0=$(reset_count); t0=$(date +%s)
    say "ARM_START $name resets_before=${r0:-?} tree=$bdir mode=$mode"
    bash docker-gaudi/run_device_flip.sh --host "$HOST" --sync-check \
        --build-dir "../$bdir" -- bash ./h1458_bite_arm.sh "$mode" \
        > "$OUT/arms/${name}.log" 2>&1 || rc=$?
    elapsed=$(( $(date +%s) - t0 )); r1=$(reset_count)
    if [ -f "$raw" ]; then cp -f "$raw" "$OUT/${name}.raw.log"; fi
    if [ -f "$OUT/${name}.raw.log" ] && grep -aqE "$FAULT_RE" "$OUT/${name}.raw.log"; then fault=1; fi
    if grep -aqE "$FAULT_RE" "$OUT/arms/${name}.log" 2>/dev/null; then fault=1; fi
    say "ARM_END $name rc=$rc elapsed_s=$elapsed resets=${r0:-?}->${r1:-?} fault=$fault raw=$OUT/${name}.raw.log"
    if [ "${r0:-x}" != "${r1:-y}" ]; then say "STOP: reset count changed at $name"; lock_release; exit 4; fi
    if [ "$fault" != 0 ]; then say "STOP: hard fault at $name"; lock_release; exit 6; fi
    if [ "$rc" != 0 ]; then say "STOP: arm $name failed rc=$rc"; lock_release; exit 1; fi
    [ -f "$OUT/${name}.raw.log" ] || { say "STOP: raw log missing at $name"; lock_release; exit 7; }
}

lock_acquire || exit 5
why=$(card_busy)
if [ -n "$why" ]; then say "STOP: card not idle ($why)"; exit 3; fi
say "START resets_before=$(reset_count)"
run_arm tbo_bite build_gaudi_h1458_slot_bite tbo
run_arm decode64_bite build_gaudi_h1458_slot_bite decode64
run_arm decode1_bite build_gaudi_h1458_slot_bite decode1
run_arm decode64_tip build_gaudi_h1458_slot_merge decode64
run_arm decode1_tip build_gaudi_h1458_slot_merge decode1
say "ALL_DONE resets_after=$(reset_count)"
lock_release
exit 0
