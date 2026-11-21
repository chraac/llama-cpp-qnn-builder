#!/bin/bash
# h676 -- the EDMA group with FIVE descriptors: does 5 real, or 4 real + 1 NOP,
# dispatch where four never did?
#
# h653/h654 CLOSEd the EDMA route on "accepted, never dispatched": submit 0, the
# scheduler FENCE_INC never credits, the destination untouched. But the group is
# FIVE engines (default.json:160-183) and the vendor emits a NOP descriptor for
# an idle engine (dma_desc.cpp:98-104); our arm clamped the list to FOUR. A
# 4-of-5 list is exactly "accepted, never dispatched". This probe buys the one
# arm that tests the NOP theory.
#
#   form four : 4 real chunks (the h654 control -- must reproduce NEVER DISPATCHED)
#   form five : 5 real chunks
#   form nop  : 4 real + 1 empty (NOP) chunk
#
# Cell 1 (4 MiB) per form in a FRESH process (a wedge must not contaminate the
# next form); a form that credits + writes then gets cell 3 (1 GiB) for the rate.
# A DISPATCH is: submit=0 wait=0 AND witness >0 AND head/tail MATCH.
#
# A device FAULT ends the lane: no variant sweep, no retry, no second form.
#
# Usage (inside the device container, from /mnt/build_gaudi):
#   ./h676_probe.sh
set -u

[ -d /mnt/build_gaudi ] || { echo "h676: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
[ -x ./gaudi-bringup ] || { echo "h676: ./gaudi-bringup missing" >&2; exit 1; }
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
PATCH="/mnt/build_gaudi/scal_patch_256.json"
[ -f "$PATCH" ] || { echo "h676: $PATCH missing (stage docker-gaudi/scal_patch_256.json)" >&2; exit 1; }

FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err|EDMA.*AXI'

run_form() { # <name> <engines> <nop> <cell> <timeout_us>
    local name="$1" engines="$2" nop="$3" cell="$4" timeout="$5"
    local log="$OUT/h676_${name}.${REV}.log"
    : > "$log"
    echo "===== h676 form $name (engines=$engines nop=$nop cell=$cell) rev=$REV =====" | tee -a "$log"
    env GAUDI_H637_ARM=h654 \
        SCAL_CFG_OVERRIDE_PATH="$PATCH" \
        GAUDI_H654_ENGINES="$engines" \
        GAUDI_H654_NOP="$nop" \
        GAUDI_H654_CELL="$cell" \
        GAUDI_H654_REPS="${H676_REPS:-16}" \
        GAUDI_H654_TIMEOUT_US="$timeout" \
        ./gaudi-bringup h637_scal_arena 2>&1 | tee -a "$log"
    local rc=${PIPESTATUS[0]}
    echo "  form $name rc=$rc" | tee -a "$log"
    if grep -Eq "$FAULT_RE" "$log"; then
        echo "  !! FAULT signature in $log -- the lane ends here (no retry)" >&2
        return 3
    fi
    if grep -q 'MOCK launcher' "$log"; then
        echo "  !! MOCK launcher -- nothing ran" >&2
        return 4
    fi
    grep -E '^\[H654\] (cell|.*cluster)' "$log" | tail -2 | sed 's/^/  /' | tee -a "$log"
    return 0
}

dispatched() { # <log>
    grep -Eq '^\[H654\] cell .*submit=0 wait=0 .*witness [1-9][0-9]*/' "$1"
}

echo "h676 rev=$REV out=$OUT"

run_form four 4 0 1 2000000; r=$?
[ "$r" -ge 3 ] && exit "$r"
run_form five 5 0 1 2000000; r5=$?
[ "$r5" -ge 3 ] && exit "$r5"
run_form nop  4 1 1 2000000; rn=$?
[ "$rn" -ge 3 ] && exit "$rn"

# The price, only where the verdict was DISPATCHES.
if dispatched "$OUT/h676_five.${REV}.log"; then
    run_form five_1gib 5 0 3 5000000
fi
if dispatched "$OUT/h676_nop.${REV}.log"; then
    run_form nop_1gib 4 1 3 5000000
fi

echo "h676 done: forms four=$r five=$r5 nop=$rn (rc 2 = did not execute, not a fault)"
grep -hE '^\[H654 (PASS|FAIL|cell)' "$OUT"/h676_*.${REV}.log 2>/dev/null | sed 's/^/  /'
exit 0
