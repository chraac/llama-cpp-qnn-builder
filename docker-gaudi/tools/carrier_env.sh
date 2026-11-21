#!/bin/bash
# carrier_env.sh -- h692: the ONE recorded MME carrier env, plus its assertion.
#
# A carrier probe that prints a verdict must first prove it ran the RECORDED
# env. h679's first two attempts read `MME_CMD 0x0`, `desc0 0x0`, coverage 0 --
# indistinguishable from "the shape does not retire" -- because
# GAUDI_MCARR_IMAGE was unset (the static descriptors stayed pristine) and the
# operands ran in `hbm_shared` instead of the recorded `global_hbm`. Both were
# apparatus, not results. This block is the h650 `BASE_ENV` verbatim (h679 used
# it inline); `carrier_assert` is the seed/pool/witness gate.
#
# STAGING: run_device.sh ships build_gaudi/ only -- a docker-gaudi/ file is not
# shipped. Copy this beside the probe, flat, like every other probe script:
#     cp docker-gaudi/tools/carrier_env.sh build_gaudi/
#
# USAGE in a carrier probe (the shape is the ONE arm variable, kept by caller):
#     CARRIER_ENV_SH="${CARRIER_ENV_SH:-/mnt/build_gaudi/carrier_env.sh}"
#     [ -f "$CARRIER_ENV_SH" ] || { ... exit 1; }
#     . "$CARRIER_ENV_SH"
#     ( cd /tmp && env "${CARRIER_ENV[@]}" GAUDI_MMEMAT_M=.. N=.. K=.. \
#           /mnt/build_gaudi/gaudi-bringup mme_scal_carrier ) >"$log" 2>&1
#     carrier_assert "$log" || return $?        # default witness MME_CMD 0x000083ff
#
# A memcpy/fill arm passes its OWN witness marker instead of a 0x command:
#     carrier_assert "$log" wr_comp            # grep the marker, not MME_CMD
#
# A carrier variant that deliberately moves the operand pool (the h649
# `control` arm is hbm_shared; the h648 hlthunk arm is hlthunk) sets
# CARRIER_EXPECT_POOL for its call; the default is the recorded PASS's pool.

# The six h650/h679 knobs. GAUDI_MCARR_IMAGE seeds the recipe image AND patches
# the static descriptors: without it they stay pristine (MME_CMD 0, desc0 0).
# OPONE/RINGPLACE/FWPRINT are the recorded carrier modes; H649_OPS=global is the
# operand pool the recorded PASS (h650 ffn) used. The shape stays with the
# caller so it remains the one variable.
CARRIER_PATCH="${CARRIER_PATCH:-/mnt/build_gaudi/scal_patch_256.json}"
CARRIER_IMAGE="${CARRIER_IMAGE:-/mnt/build_gaudi/h383_base.bin}"

CARRIER_ENV=(
    SCAL_CFG_OVERRIDE_PATH="${CARRIER_PATCH}"
    GAUDI_MCARR_IMAGE="${CARRIER_IMAGE}"
    GAUDI_MCARR_OPONE=1
    GAUDI_MCARR_RINGPLACE=1
    GAUDI_MCARR_FWPRINT=0
    GAUDI_H649_OPS=global
)

# The recorded env WITHOUT the operand-pool switch: the five knobs the h649
# `control` arm ran (A/B/C in hbm_shared, every other knob identical).
CARRIER_ENV_BASE=()
for _carrier_kv in "${CARRIER_ENV[@]}"; do
    case "${_carrier_kv}" in
        GAUDI_H649_OPS=*) ;;
        *) CARRIER_ENV_BASE+=("${_carrier_kv}") ;;
    esac
done
unset _carrier_kv

# carrier_assert <log> [<expected-cmd>|<witness-marker>]
#   Always: the `image seeded from CARRIER` line and the operands-pool line.
#   Witness: a 0x argument is an MME_CMD value (default 0x000083ff -- the h505
#   retire oracle: 0x83ff executed / 0x3ff fetched-only / 0 nothing); any other
#   argument is a literal marker a memcpy/fill arm publishes instead.
#   Returns 0 when the apparatus is proven, 5 (no verdict) on any miss. A caller
#   must stop on nonzero -- an unproven env is never a result.
carrier_assert() {
    local log="${1:?carrier_assert: <log> path required}"
    local want="${2:-0x000083ff}"
    local pool="${CARRIER_EXPECT_POOL:-global_hbm}"
    local rc=0 got

    if [ ! -f "$log" ]; then
        echo "  !! carrier log $log missing -- nothing to assert; no verdict" >&2
        return 5
    fi

    # 1. the image seed. A pristine image is indistinguishable from a non-retire.
    if ! grep -q 'image seeded from CARRIER' "$log"; then
        echo "  !! carrier image NOT seeded from CARRIER -- descriptors pristine (MME_CMD 0, desc0 0); no verdict ($log)" >&2
        rc=5
    fi

    # 2. the operand pool. The recorded PASS is global_hbm (h649/h650/h679).
    if ! grep -qE "operands dev 0x[0-9a-f]+ core 0x[0-9a-f]+ \(${pool}\)" "$log"; then
        echo "  !! operands pool is not ${pool} -- not the recorded env; no verdict ($log)" >&2
        rc=5
    fi

    # 3. the retire witness.
    case "$want" in
        0x*)
            got=$(grep -m1 'witness after:' "$log" | sed -n 's/.*MME_CMD=\(0x[0-9a-fA-F]*\).*/\1/p')
            if [ "${got:-}" != "$want" ]; then
                echo "  !! MME_CMD=${got:-none} != expected ${want} (0x83ff executed / 0x3ff fetched-only / 0 nothing) -- no verdict ($log)" >&2
                rc=5
            fi
            ;;
        *)
            if ! grep -qF -- "$want" "$log"; then
                echo "  !! witness marker '${want}' absent -- no verdict ($log)" >&2
                rc=5
            fi
            ;;
    esac

    if [ "$rc" -eq 0 ]; then
        echo "  carrier_assert OK: seeded, pool ${pool}, witness ${want}" | tee -a "$log"
    fi
    return "$rc"
}
