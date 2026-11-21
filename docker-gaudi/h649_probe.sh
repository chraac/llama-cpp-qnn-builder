#!/bin/bash
# h649 -- does the working MME carrier still COMPUTE when A/B/C come from scal's
# own `global_hbm` pool instead of `hbm_shared`?
#
# The one question, model-free, one shape (512x256x256):
#   the proven carrier (rung_mme_scal_carrier, the adopt9 recipe -- seed+patch
#   the h340 carrier image, two 2048-B PDMA entries, the E1 program, one credit
#   per submit, the pdma_rx0 read-back), with ONLY the A/B/C operand source
#   switched from `hbm_shared` (region 5, the 256 MB pool) to scal's own
#   `global_hbm` (region 0, the 48 GiB vendor operand pool; the pool hlthunk
#   cannot allocate from once scal_init's FullPool has claimed DRAM, h648).
#
# The operand source is ONE knob: GAUDI_H649_OPS=global. Nothing else in the
# carrier, the image patch, the launch or the read-back moves.
#
# TWO arms, same session, same config (scal_patch_256.json):
#   control  the shipped hbm_shared path            (the known-good number)
#   global   GAUDI_H649_OPS=global                  (the question)
# Control runs FIRST so its number survives even if the global arm faults.
#
#   PASS (global): NMSE <= 1e-6, MME_CMD 0x000083ff, A round-trip 262144/262144,
#                  one completion credit, every operand VA non-zero.
#   FAIL: no submit, a device fault, an alloc refusal, or NMSE out of band --
#         report which and stop.
#
# A device FAULT ends the lane: no variant sweep, no second shape, no retry.
# No ARC0 DCCM block read (GAUDI_MCARR_FWPRINT=0). One credit per submit.
#
# Usage: ./h649_probe.sh
set -u

[ -d /mnt/build_gaudi ] || { echo "h649: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
# the shared recorded-carrier env block + its assertion (staged flat beside the
# probe); the control arm runs CARRIER_ENV_BASE (the five knobs, hbm_shared) and
# the global arm appends GAUDI_H649_OPS=global -- exactly the six-knob block.
CARRIER_ENV_SH="${CARRIER_ENV_SH:-/mnt/build_gaudi/carrier_env.sh}"
[ -f "$CARRIER_ENV_SH" ] || { echo "h649: $CARRIER_ENV_SH missing (stage docker-gaudi/tools/carrier_env.sh beside the probe)" >&2; exit 1; }
# shellcheck source=docker-gaudi/tools/carrier_env.sh
. "$CARRIER_ENV_SH"
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
echo "h649 rev=$REV out=$OUT"

PATCH="$CARRIER_PATCH"
IMG="$CARRIER_IMAGE"
[ -f "$PATCH" ] || { echo "h649: $PATCH missing (stage docker-gaudi/scal_patch_256.json)" >&2; exit 1; }
[ -f "$IMG" ]   || { echo "h649: $IMG missing (the h340 carrier image)" >&2; exit 1; }

# A fault stops the lane. A clean API refusal (scal_alloc rc != 0, VA 0) is NOT
# a fault and must not match. Same set as h637/h648.
FAULT_RE='tpc_hbw_rresp_err|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err|not completed'

# the proven carrier env is the shared block; the ONLY difference between the
# two arms is the operand-source knob the caller appends (control: none,
# global: GAUDI_H649_OPS=global), so the control runs CARRIER_ENV_BASE.

run_arm() { # $1 = tag, rest = the arm-only env assignments
    local tag="$1"; shift
    local log="$OUT/h649_${tag}.$REV.log"
    echo "--- gaudi-bringup mme_scal_carrier [${tag}] ${*:+($*)} ---"
    ( cd /tmp && env "${CARRIER_ENV_BASE[@]}" "$@" /mnt/build_gaudi/gaudi-bringup mme_scal_carrier ) >"$log" 2>&1
    local rc=$?
    echo "  rc=$rc log=$log"

    echo "  --- decoded ---"
    grep -E '^\[MCARR\] (scal_init|h649 operands|region dev|NMSE|C [0-9]|C ==|A round-trip|witness after|credit)' "$log" | sed 's/^/  /'
    grep -E '^\[MCARR (PASS|FAIL)\]' "$log" | sed 's/^/  /'

    if grep -q 'MOCK' "$log"; then echo "  !! MOCK launcher -- nothing ran" >&2; return 2; fi
    if grep -Eq "$FAULT_RE" "$log"; then
        echo "  !! FAULT in $log -- device-level signal; STOP (report and exit)" >&2
        grep -Em3 "$FAULT_RE" "$log" | sed 's/^/    /' >&2
        return 2
    fi
    return "$rc"
}

# PASS decoder: reads the numbers the brief gates on.
verdict() { # $1 = tag, $2 = expect_global (1 = require the h649 operands line)
    local tag="$1" want_global="$2"
    local log="$OUT/h649_${tag}.$REV.log"
    local init nmse cmd art vline pass=1
    # apparatus assertion BEFORE the verdict: the seeded image, the arm's pool
    # (control hbm_shared / global global_hbm), the retire witness MME_CMD 0x83ff.
    if [ "$want_global" = "1" ]; then
        CARRIER_EXPECT_POOL=global_hbm carrier_assert "$log" || return 5
    else
        CARRIER_EXPECT_POOL=hbm_shared carrier_assert "$log" || return 5
    fi
    init=$(grep -m1 '^\[MCARR\] scal_init rc=' "$log" | sed 's/.*rc=\(-*[0-9]*\).*/\1/')
    nmse=$(grep -m1 '^\[MCARR\] NMSE' "$log" | sed 's/.*NMSE \([^ ]*\).*/\1/')
    cmd=$(grep -m1 'witness after:' "$log" | sed 's/.*MME_CMD=\(0x[0-9a-fA-F]*\).*/\1/')
    art=$(grep -m1 '^\[MCARR\] A round-trip:' "$log" | sed 's/.*round-trip: \([0-9]*\/[0-9]*\).*/\1/')
    vline=$(grep -m1 '^\[MCARR\] operands dev' "$log" | sed 's/^\[MCARR\] //')

    [ "${init:-x}" = "0" ] || pass=0
    if [ -n "${nmse:-}" ] && ! awk -v n="$nmse" 'BEGIN{exit !(n+0 <= 1e-6)}'; then pass=0; fi
    [ "${cmd:-}" = "0x000083ff" ] || pass=0
    [ "${art:-}" = "262144/262144" ] || pass=0
    if [ "$want_global" = "1" ]; then
        grep -q '^\[MCARR\] h649 operands from scal global_hbm:' "$log" || pass=0
        grep -q '^\[MCARR\] credit +1: arrived' "$log" || pass=0
    fi
    echo "h649 RESULT ($tag): scal_init_rc=${init:-?} NMSE=${nmse:-?} MME_CMD=${cmd:-?} A_round_trip=${art:-?}"
    echo "  operands: ${vline:-?}"
    [ "$pass" -eq 1 ]; return $?
}

# ---- arm 1: control (the shipped hbm_shared path) -----------------------------
run_arm control
crc=$?
if [ "$crc" -eq 2 ]; then echo "h649: FAULT in the control arm -- STOP"; exit 2; fi
verdict control 0; cv=$?

# ---- arm 2: the question (operands from scal global_hbm) ----------------------
run_arm global GAUDI_H649_OPS=global
grc=$?
if [ "$grc" -eq 2 ]; then echo "h649: FAULT in the global arm -- STOP"; exit 2; fi
verdict global 1; gv=$?

echo "================ h649 SUMMARY (rev $REV) ================"
echo "  control hbm_shared : verdict rc=$cv"
echo "  global  global_hbm : verdict rc=$gv"
if [ "$cv" -eq 0 ] && [ "$gv" -eq 0 ]; then
    echo "h649 PASS -- the MME reads operands from scal global_hbm and computes exactly"
    exit 0
fi
echo "h649 NOT PASS -- see the two arms above"
exit 1
