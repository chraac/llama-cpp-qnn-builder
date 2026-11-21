#!/bin/bash
# h679 -- the MME shape rung: the 27B's OWN prefill GEMMs on the carrier,
# pre-registered.
#
# h674 established that every real 27B prefill GEMM is ONE PAIR (1 activation ->
# 2 descriptors -> 2 CBs -> 1 submit, 1 credit). h650 retired 512x27648x5120;
# 512x5120x5120 retired earlier. What is unproven is the MODEL's own shapes and
# the K axis (only K=5120 has ever retired). The port also takes
# activations[0] unconditionally (h674), so the NMSE/coverage gate is a
# half-output gate too.
#
#   shape 1   M=512 N=17408 K=5120   (the largest real N)
#   shape 2   M=512 N=5120  K=17408  (the K axis)
#
# One fresh process per shape. PASS = the rung's own [MCARR PASS] with coverage
# full, wrong 0, nmse <= 1e-6 (stricter than the rung's 1e-4) and one credit.
#
# A device FAULT ends the lane: no variant sweep, no retry.
#
# Usage (inside the device container, from /mnt/build_gaudi):
#   ./h679_probe.sh
set -u

[ -d /mnt/build_gaudi ] || { echo "h679: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
[ -x ./gaudi-bringup ] || { echo "h679: ./gaudi-bringup missing" >&2; exit 1; }
# the shared recorded-carrier env block + its assertion. Staged flat beside this
# probe (docker-gaudi/tools/carrier_env.sh is NOT shipped by run_device.sh):
#   cp docker-gaudi/tools/carrier_env.sh build_gaudi/
CARRIER_ENV_SH="${CARRIER_ENV_SH:-/mnt/build_gaudi/carrier_env.sh}"
[ -f "$CARRIER_ENV_SH" ] || { echo "h679: $CARRIER_ENV_SH missing (stage docker-gaudi/tools/carrier_env.sh beside the probe)" >&2; exit 1; }
# shellcheck source=docker-gaudi/tools/carrier_env.sh
. "$CARRIER_ENV_SH"
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
PATCH="$CARRIER_PATCH"
[ -f "$PATCH" ] || { echo "h679: $PATCH missing (stage docker-gaudi/scal_patch_256.json)" >&2; exit 1; }
IMG="$CARRIER_IMAGE"
[ -f "$IMG" ] || { echo "h679: $IMG missing (the h340 carrier image) -- the static descriptors would stay pristine" >&2; exit 1; }

FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err'

run_shape() { # <M> <N> <K>
    local M="$1" N="$2" K="$3"
    local log="$OUT/h679_n${N}k${K}.${REV}.log"
    : > "$log"
    echo "===== h679 shape M=$M N=$N K=$K rev=$REV =====" | tee -a "$log"
    # THE RECORDED CARRIER ENV is one named block in carrier_env.sh (the six
    # h650 knobs: the image seed, the two modes, FWPRINT, the global pool, the
    # pool config). The shape is the ONE arm variable.
    env "${CARRIER_ENV[@]}" \
        GAUDI_H650_SHAPE=ffn \
        GAUDI_MMEMAT_M="$M" GAUDI_MMEMAT_N="$N" GAUDI_MMEMAT_K="$K" \
        ./gaudi-bringup mme_scal_carrier 2>&1 | tee -a "$log"
    local rc=${PIPESTATUS[0]}
    echo "  shape N=$N K=$K rc=$rc" | tee -a "$log"
    if grep -Eq "$FAULT_RE" "$log"; then
        echo "  !! FAULT signature in $log -- the lane ends here (no retry)" >&2
        return 3
    fi
    if grep -q 'MOCK launcher' "$log"; then
        echo "  !! MOCK launcher -- nothing ran" >&2
        return 4
    fi
    # apparatus assertion BEFORE the verdict: the seeded line, the recorded pool,
    # the retire witness (MME_CMD 0x83ff). A miss is "no verdict", never a result.
    carrier_assert "$log" || return $?
    grep -E '^\[MCARR (PASS|FAIL|NMSE|C |h650 SUMMARY)' "$log" | sed 's/^/  /' | tee -a "$log"
    return 0
}

echo "h679 rev=$REV out=$OUT"
# The control FIRST: the recorded-PASS shape on the same binary/carrier. If it
# does not pass, no shape claim is admissible.
run_shape 512 27648 5120; r0=$?
[ "$r0" -ge 3 ] && exit "$r0"
run_shape 512 17408 5120; r1=$?
[ "$r1" -ge 3 ] && exit "$r1"
run_shape 512 5120 17408; r2=$?
[ "$r2" -ge 3 ] && exit "$r2"
echo "h679 done: control=$r0 n17408k5120=$r1 n5120k17408=$r2 (rung rc: 0 PASS, 1 not-pass)"
grep -hE '^\[MCARR (PASS|FAIL|NMSE)' "$OUT"/h679_*.${REV}.log 2>/dev/null | sed 's/^/  /'
exit 0
