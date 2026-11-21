#!/bin/bash
# h697 -- the shipped MME seam's NODE overhead: the five terms, timed on the
# launcher the seam would run on.
#
# The shipped seam (gaudi-ops.cpp:2398-2452) is, per node: cast A f32->f16 ;
# l.synchronize() ; MME GEMM ; C fp16 d2h ; host widen ; dst f32 h2d. The GEMM
# is priced on the only carrier that retires it (h679: 331 us @ 512x17408x5120,
# 515 us @ 512x5120x17408) and is NOT re-run here -- that carrier needs
# scal_init and the seam's own carrier STALLS on the SOB without it (the
# h597/h612/h616 logs). This rung times the five OVERHEAD terms on a plain
# hlthunk launcher (the seam's environment): same scratch_slot planes, same
# gaudi_session_copy_* path, same cast kernel. node = GEMM(record) + the five.
#
#   shape 1   n_tok=512 n=17408 k=5120   (the pp512 N axis)
#   shape 2   n_tok=512 n=5120  k=17408  (the K axis)
#
# One fresh process per shape. Card-only, model-free, read-mostly (allocate +
# copy + one TPC cast): no scal_init, no MME submit, no ECB list.
#
# Usage (inside the device container, from /mnt/build_gaudi):
#   bash h697_probe.sh
set -u

[ -d /mnt/build_gaudi ] || { echo "h697: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
[ -x ./gaudi-bringup ] || { echo "h697: ./gaudi-bringup missing" >&2; exit 1; }
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1

FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err'

run_shape() { # <n_tok> <N> <K>
    local NTOK="$1" N="$2" K="$3"
    local log="$OUT/h697_node_n${N}k${K}.${REV}.log"
    : > "$log"
    echo "===== h697 node n_tok=$NTOK n=$N k=$K rev=$REV =====" | tee -a "$log"
    GAUDI_NODE_NTOK="$NTOK" GAUDI_NODE_N="$N" GAUDI_NODE_K="$K" GAUDI_NODE_RUNS="${GAUDI_NODE_RUNS:-20}" \
        ./gaudi-bringup mme_node_cost 2>&1 | tee -a "$log"
    local rc=${PIPESTATUS[0]}
    echo "  shape n=$N k=$K rc=$rc" | tee -a "$log"
    if grep -Eq "$FAULT_RE" "$log"; then
        echo "  !! FAULT signature in $log -- the lane ends here (no retry)" >&2
        return 3
    fi
    if grep -q 'MOCK launcher' "$log"; then
        echo "  !! MOCK launcher -- nothing ran" >&2
        return 4
    fi
    grep -E '^\[NODE' "$log" | sed 's/^/  /' | tee -a "$log"
    return 0
}

echo "h697 rev=$REV out=$OUT"
run_shape 512 17408 5120; r0=$?
[ "$r0" -ge 3 ] && exit "$r0"
run_shape 512 5120 17408; r1=$?
[ "$r1" -ge 3 ] && exit "$r1"
echo "h697 done: n17408k5120=$r0 n5120k17408=$r1 (rung rc: 0 PASS, 1 PARTIAL)"
exit 0
