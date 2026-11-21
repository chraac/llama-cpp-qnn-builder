#!/bin/bash
# h628 item 0 -- the ONE assumption the MME port rests on.
#
# The carrier that computes (mme-code-research §11.122) has always staged its
# operands into scal's own `hbm_shared` pool. The backend's operands are hlthunk
# allocations (`hlthunk_device_memory_alloc` + `hlthunk_device_memory_map`,
# usually via `ggml_backend_gaudi_buffer_type_impl::alloc_buffer`). If a
# libscal-owned stream cannot PDMA-publish into that buffer class -- or if an
# hlthunk buffer and a live scal runtime cannot coexist in one process -- the
# port changes shape: the backend would have to route GEMM operands through scal
# pools, a memory-architecture change, not a transport swap.
#
# The rung is `gaudi-bringup mme_scal_hlthunk_probe`. Two knobs make the
# isolation matrix one build:
#   GAUDI_H628_ALLOC = scratch (launcher::scratch) | buffer (alloc_buffer shape)
#   GAUDI_H628_ORDER = allocfirst (backend's real order) | scalinitfirst (plan)
#
# ARMS (the decisive one first)
#   buffer       buffer alloc BEFORE scal, NO launcher -- the backend's real
#                shape; PASS here means the operand class is publishable.
#   probe        scratch (launcher::scratch) before scal.
#   buffer_scal  buffer alloc AFTER scal (raw pair, post-scal).
#   probe_scal   scratch after scal (the first build's order).
#   page         scratch at one 4 KiB page.
#
# Any DEVICE FAULT stops the run (the item closes); a clean API refusal does not.
# No ARC0 DCCM block read is made, so the clean-teardown path is walked.
#
# Usage: ./h628_probe.sh buffer | probe | buffer_scal | probe_scal | page | all
set -u

[ -d /mnt/build_gaudi ] || { echo "h628: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
echo "h628 rev=$REV out=$OUT arm=${1:-}"

# The rung uses only scal's host_shared pool (rings + stages), never hbm_shared,
# so the shipped 128 MB config is enough; export the §11.112 patch only if staged.
PATCH="/mnt/build_gaudi/scal_patch_256.json"
[ -f "$PATCH" ] && export SCAL_CFG_OVERRIDE_PATH="$PATCH"

FAULT_RE='tpc_hbw_rresp_err|not completed|reset|AXI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR'

# run_arm $1=name, rest=env. Returns 0 PASS, 1 clean non-PASS, 2 FAULT/MOCK.
run_arm() {
    local arm="$1"; shift
    local log="$OUT/h628_hlthunk_$arm.$REV.log"
    echo "--- mme_scal_hlthunk_probe arm=$arm${*:+ ($*)} ---"
    env "$@" ./gaudi-bringup mme_scal_hlthunk_probe >"$log" 2>&1
    local rc=$?
    echo "  rc=$rc log=$log"
    grep -E '^\[H628|^\[gaudi-device\]' "$log" | sed 's/^/  /' | tail -20
    if grep -Eq "$FAULT_RE" "$log"; then
        echo "  !! FAULT in $log -- journalctl -k is the authority" >&2
        grep -Em3 "$FAULT_RE" "$log" | sed 's/^/    /' >&2
        return 2
    fi
    grep -q 'MOCK' "$log" && { echo "  !! MOCK launcher" >&2; return 2; }
    echo "  round-trip: $(grep -m1 '^\[H628\] round-trip:' "$log" | sed 's/^\[H628\] //')"
    grep -q '^\[H628 PASS\]' "$log" && return 0
    return 1
}

# env per arm
arm_env() {
    case "$1" in
        buffer)      echo "GAUDI_H628_ALLOC=buffer" ;;
        buffer_scal) echo "GAUDI_H628_ALLOC=buffer GAUDI_H628_ORDER=scalinitfirst" ;;
        probe)       echo "" ;;
        probe_scal)  echo "GAUDI_H628_ORDER=scalinitfirst" ;;
        page)        echo "GAUDI_H628_BYTES=4096" ;;
        settle)      echo "GAUDI_H628_SETTLE_MS=1000" ;;
        nodst)       echo "GAUDI_H628_NODESTROY=1" ;;
    esac
}

run_one() { # $1 = arm
    local envs; envs="$(arm_env "$1")"
    # shellcheck disable=SC2086
    run_arm "$1" $envs
}

case "${1:-all}" in
    buffer|probe|buffer_scal|probe_scal|page|settle|nodst)
        run_one "$1" ;;
    all)
        # Decisive first; STOP on a device fault; a clean refusal continues.
        rc_all=0
        for a in buffer probe buffer_scal probe_scal page; do
            run_one "$a"; r=$?
            if [ "$r" -eq 2 ]; then
                echo "!! FAULT on arm '$a' -- STOP (the fault branch closes item 0)" >&2
                exit 1
            fi
            [ "$r" -ne 0 ] && rc_all=1
        done
        echo "h628 item-0 matrix done (rc_all=$rc_all)"
        exit "$rc_all" ;;
    *) echo "usage: $0 buffer | probe | buffer_scal | probe_scal | page | settle | nodst | all" >&2; exit 2 ;;
esac

echo "h628 arm ${1:-all} DONE (rev $REV)"
