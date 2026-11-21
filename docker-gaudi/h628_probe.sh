#!/bin/bash
# h628 item 0 -- the ONE assumption the MME port rests on.
#
# The carrier that computes (mme-code-research §11.122) has always staged its
# operands into scal's own `hbm_shared` pool. The backend's operands are hlthunk
# allocations (`hlthunk_device_memory_alloc` + `hlthunk_device_memory_map`) on
# the launcher's fd. If a libscal-owned stream cannot PDMA-publish into that
# buffer class, the port changes shape: the backend would have to route GEMM
# operands through scal pools -- a memory-architecture change, not a transport
# swap.
#
# WHAT THIS SETTLES
#   R1  does scal_init come up on the launcher's own fd?   (the carrier's floor)
#   R2  does an hlthunk allocation SURVIVE a PDMA_TX -> PDMA_RX round trip?
#       (byte-for-byte; the whole point of the rung)
#
# The rung itself is `gaudi-bringup mme_scal_hlthunk_probe`: NO MME, NO ECB
# list, NO launch. One buffer through launcher::scratch, one TX submit + one
# completion credit on compute0, one RX submit + one credit on pdma_rx0. It
# makes no ARC0 DCCM block read, so (unlike the h627 arms that faulted) it walks
# the clean-teardown path. A device fault STOPS the arm.
#
# IDENTITY: build_gaudi/build_rev.txt names the dev rev. One container, one
# process at a time. Usage: ./h628_probe.sh probe | page | big | settle | nodst
set -u

[ -d /mnt/build_gaudi ] || { echo "h628: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
echo "h628 rev=$REV out=$OUT arm=${1:-}"

# The rung needs only scal's host_shared pool (rings + two stage buffers at the
# pattern size), never hbm_shared, so the shipped 128 MB config is enough and
# the §11.112 256 MB patch is NOT required. Export it only if it is staged, so a
# run is not surprised by a stale override either way.
PATCH="/mnt/build_gaudi/scal_patch_256.json"
[ -f "$PATCH" ] && export SCAL_CFG_OVERRIDE_PATH="$PATCH"

FAULT_RE='tpc_hbw_rresp_err|not completed|reset|AXI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR'

attest() { # $1 = log
    if grep -q 'MOCK' "$1"; then
        echo "  !! MOCK LAUNCHER -- nothing was submitted ($1)" >&2; return 1
    fi
    grep -q '^\[H628\] scal_init rc=0' "$1" || {
        echo "  !! no scal_init rc=0 -- the FW is not up, this is not a scal run ($1)" >&2; return 1; }
    grep -m1 '^\[H628\] scal_init rc=0' "$1" | sed 's/^/  /'
    return 0
}

fault_gate() { # $1 = log
    if grep -Eq "$FAULT_RE" "$1"; then
        echo "  !! FAULT in $1:" >&2; grep -Em3 "$FAULT_RE" "$1" | sed 's/^/    /' >&2
        echo "  !! kernel log (journalctl -k) is the authority -- read it before anything else" >&2
        return 1
    fi
    return 0
}

run_arm() { # $1 = name, rest = env assignments
    local arm="$1"; shift
    local log="$OUT/h628_hlthunk_$arm.$REV.log"
    echo "--- mme_scal_hlthunk_probe arm=$arm${SCAL_CFG_OVERRIDE_PATH:+ (SCAL_CFG_OVERRIDE_PATH set)} ---"
    env "$@" ./gaudi-bringup mme_scal_hlthunk_probe >"$log" 2>&1
    local rc=$?
    echo "  rc=$rc log=$log"
    grep -E '^\[H628|^\[gaudi-device\]' "$log" | sed 's/^/  /' | tail -30
    attest "$log"   || return 1
    fault_gate "$log" || return 1
    # the one number, read off the log (not inferred)
    echo "  R2 round-trip: $(grep -m1 '^\[H628\] round-trip:' "$log" | sed 's/^\[H628\] //')"
    grep -q '^\[H628 PASS\]' "$log" || { echo "  !! the rung did not print PASS" >&2; return 1; }
    return 0
}

case "${1:-probe}" in
    # The verdict: a 1 MiB known pattern round-trips through one hlthunk
    # allocation obtained from the launcher's own allocator.
    probe|run) run_arm probe ;;
    # The smallest meaningful transfer: one 4 KiB page.
    page) run_arm page GAUDI_H628_BYTES=4096 ;;
    # The largest single chunk the host_shared stage allows (8 MiB, STAGE_CAP).
    big)  run_arm big  GAUDI_H628_BYTES=8388608 ;;
    # Teardown controls. Item 0 makes no DCCM read, so a reset should not occur;
    # these isolate one if it does (settle = the fixture's one-second window,
    # nodst = skip scal_destroy and let the fd close be the teardown).
    settle) run_arm settle GAUDI_H628_SETTLE_MS=1000 ;;
    nodst)  run_arm nodst  GAUDI_H628_NODESTROY=1 ;;
    *) echo "usage: $0 probe | page | big | settle | nodst" >&2; exit 2 ;;
esac

echo "h628 arm ${1:-probe} DONE (rev $REV)"
