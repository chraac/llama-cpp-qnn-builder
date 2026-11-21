#!/bin/bash
# h637 -- the scal-owned operand arena's two gates, model-free.
#
# The MME route's operand plane (h639: 47.72 GiB in f16) must live in scal's
# `hbm_shared` pool (region 5, the only core-addressable HBM window — h628 item
# 0). Two numbers decide whether it can exist:
#
#   1. the POOL CEILING  -- can hbm_shared hold a single 47.72 GiB buffer?
#   2. the FILL RATE     -- can a copy into it reach >= 468 GB/s D2D (h642)?
#
# One gaudi-bringup process per arm (separate logs). A device FAULT stops the
# sequence — no variant sweep. No ARC0 DCCM read anywhere; clean teardown.
#
#   ceiling   the pool allocation ladder under the 256 MB config: hbm_shared and
#             global_hbm, 64/128/200/256 MiB and 1/4/8/16/32/48 GiB, freed
#             between. Decisive: the largest single allocation that succeeds.
#   poolcfg   the same ladder under a generated *48 GiB* pool config. scal_init
#             is expected to REFUSE it (§11.112: 512 MB -> -1, 1024 MB -> -8),
#             which is why the ceiling cannot be raised.
#   fill      PDMA h2d and PDMA d2d into a scal-pool buffer: 4 MiB x1, 64 MiB
#             x1, 64 MiB x16 (= 1 GiB of traffic; a 1 GiB buffer cannot exist in
#             a 256 MB pool). Safe arm: cannot be a stray fault.
#   edma      SCHED_GROUP_EDMA_COMPUTE d2d at the same cells. Its own process —
#             the only genuinely new (untested) dispatch. If it cannot credit a
#             scal-pool destination, that is a result.
#   engine    reconfirm the raw-QMAN EDMA 4-channel D2D (qids 8,12,48,52; the
#             proven 619.7 GB/s into hlthunk DRAM — a NOT-scal-pool dest).
#   all       ceiling -> poolcfg -> fill -> engine (the safe set; edma excluded).
#
# Usage: ./h637_probe.sh ceiling | poolcfg | fill | edma | engine | rawedma | all
set -u

[ -d /mnt/build_gaudi ] || { echo "h637: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
echo "h637 rev=$REV out=$OUT arm=${1:-all}"

PATCH256="/mnt/build_gaudi/scal_patch_256.json"
PATCH48G="/mnt/build_gaudi/scal_patch_h637_48g.json"
[ -f "$PATCH256" ] || { echo "h637: $PATCH256 missing (stage docker-gaudi/scal_patch_256.json)" >&2; exit 1; }

# A fault stops the lane. These are the device-level signals; a clean API
# refusal (scal_init rc != 0, alloc FAIL) is NOT a fault and must not match.
FAULT_RE='tpc_hbw_rresp_err|not completed|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err'

gen_pool48g() {
    cat >"$PATCH48G" <<'EOF'
{
  "gaudi2": {
    "memory": {
      "control_cores_memory_pools": [
        { "name": "global_hbm",  "size": 0,     "type": "HBM",  "region_base": 0 },
        { "name": "host_shared", "size": 49152, "type": "HOST", "region_base": 9, "fill_region": true },
        { "name": "hbm_shared",  "size": 49152, "type": "HBM",  "region_base": 5 },
        { "name": "hbm_binary",  "size": 32,    "type": "HBM",  "region_base": 0 }
      ]
    }
  }
}
EOF
}

run_arm() { # $1 = rung-arm, $2 = log tag, rest = extra env assignments
    local arm="$1"; shift
    local tag="$1"; shift
    local log="$OUT/h637_${tag}.$REV.log"
    echo "--- gaudi-bringup h637_scal_arena arm=$arm ${*:+($*)} ---"
    env GAUDI_H637_ARM="$arm" "$@" ./gaudi-bringup h637_scal_arena >"$log" 2>&1
    local rc=$?
    echo "  rc=$rc log=$log"
    grep -E '^\[H637' "$log" | sed 's/^/  /'
    if grep -Eq "$FAULT_RE" "$log"; then
        echo "  !! FAULT in $log -- journalctl -k is the authority; STOP" >&2
        grep -Em3 "$FAULT_RE" "$log" | sed 's/^/    /' >&2
        return 2
    fi
    if grep -q 'MOCK' "$log"; then echo "  !! MOCK launcher -- nothing ran" >&2; return 2; fi
    return "$rc"
}

do_ceiling() { SCAL_CFG_OVERRIDE_PATH="$PATCH256" run_arm ceiling ceiling; }

do_poolcfg() {
    gen_pool48g
    SCAL_CFG_OVERRIDE_PATH="$PATCH48G" run_arm ceiling poolcfg
}

do_fill() { SCAL_CFG_OVERRIDE_PATH="$PATCH256" run_arm fill fill; }

do_edma() {
    SCAL_CFG_OVERRIDE_PATH="$PATCH256" GAUDI_H637_TIMEOUT_US=2000000 run_arm edma edma
}

do_engine() {
    local mb="${H637_PDMA_MB:-47}"
    local log="$OUT/h637_engine.$REV.log"
    echo "--- gaudi-bringup pdma_bw ENGINE=edma qids 8,12,48,52 dst=dram mb=$mb ---"
    env GAUDI_PDMA_ENGINE=edma GAUDI_PDMA_QIDS=8,12,48,52 GAUDI_PDMA_MB="$mb" \
        GAUDI_PDMA_CB=dram GAUDI_PDMA_RUNS=5 ./gaudi-bringup pdma_bw >"$log" 2>&1
    local rc=$?
    echo "  rc=$rc log=$log"
    grep -E '^\[PDMA' "$log" | sed 's/^/  /'
    if grep -Eq "$FAULT_RE" "$log"; then
        echo "  !! FAULT in $log -- STOP" >&2
        grep -Em3 "$FAULT_RE" "$log" | sed 's/^/    /' >&2
        return 2
    fi
    return "$rc"
}

# h647: the ONE arm the h637 rung never ran -- raw QMAN EDMA (4 channels,
# qids 8/12/48/52) with the scal pool's DEVICE VA as source and destination.
# The dev-VA form first; if it faults, STOP (a fault closes the lane). If it
# simply never credits (a clean wait=-1, no fault), run the ONE fallback: the
# 32-bit core VA (GAUDI_H637_DSTFORM=core). No further sweep.
do_rawedma() {
    local log="$OUT/h637_rawedma.$REV.log"
    echo "--- gaudi-bringup h637_scal_arena arm=rawedma form=dev (pool DEVICE VA) ---"
    env GAUDI_H637_ARM=rawedma SCAL_CFG_OVERRIDE_PATH="$PATCH256" GAUDI_H637_TIMEOUT_US=5000000 \
        ./gaudi-bringup h637_scal_arena >"$log" 2>&1
    local rc=$?
    echo "  rc=$rc log=$log"
    grep -E '^\[H637' "$log" | sed 's/^/  /'
    if grep -Eq "$FAULT_RE" "$log"; then
        echo "  !! FAULT in $log (dev-VA form) -- STOP, no fallback" >&2
        grep -Em3 "$FAULT_RE" "$log" | sed 's/^/    /' >&2
        exit 2
    fi
    if [ "$rc" -eq 0 ]; then
        echo "  dev-VA form PASSED -- the fallback is not needed"
        return 0
    fi
    echo "--- fallback (ONLY one): destination = the buffer's core VA ---"
    local log2="$OUT/h637_rawedma_core.$REV.log"
    env GAUDI_H637_ARM=rawedma GAUDI_H637_DSTFORM=core SCAL_CFG_OVERRIDE_PATH="$PATCH256" \
        GAUDI_H637_TIMEOUT_US=5000000 ./gaudi-bringup h637_scal_arena >"$log2" 2>&1
    local rc2=$?
    echo "  rc=$rc2 log=$log2"
    grep -E '^\[H637' "$log2" | sed 's/^/  /'
    if grep -Eq "$FAULT_RE" "$log2"; then
        echo "  !! FAULT in $log2 (core-VA fallback) -- STOP" >&2
        grep -Em3 "$FAULT_RE" "$log2" | sed 's/^/    /' >&2
        return 2
    fi
    return "$rc2"
}

seq_arm() { # $1 = function; stop on a fault (rc 2)
    "$1"; local r=$?
    if [ "$r" -eq 2 ]; then
        echo "!! FAULT on '$1' -- STOP (a fault closes the lane)" >&2
        exit 1
    fi
}

case "${1:-all}" in
    ceiling) do_ceiling; exit $? ;;
    poolcfg) do_poolcfg; exit $? ;;
    fill)    do_fill; exit $? ;;
    edma)    do_edma; exit $? ;;
    engine)  do_engine; exit $? ;;
    rawedma) do_rawedma; exit $? ;;
    all)
        seq_arm do_ceiling
        seq_arm do_poolcfg
        seq_arm do_fill
        seq_arm do_engine
        echo "h637 all (safe set) done -- run 'edma' deliberately, it is the risky arm"
        exit 0 ;;
    *) echo "usage: $0 ceiling | poolcfg | fill | edma | engine | rawedma | all" >&2; exit 2 ;;
esac
