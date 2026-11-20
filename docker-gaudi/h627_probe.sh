#!/bin/bash
# h627 -- the carrier port: the generator's `abt` GEMM carried the way the only
# MME program that ever retired is carried (§11.104.1 / h402_c_fp16_probe.c).
#
#   scal_init on the rung's own fd -> operands + image in scal's hbm_shared
#   pools -> PDMA staging with signal_to_cg on compute0 -> the 80-B E1 program
#   on scal's compute0 ring -> scal_completion_group_wait.
#
# WHAT THIS SETTLES
#   R1  does MME_CMD (+0xB004) leave 0?          (the h505 ladder's first rung)
#   R2  is C exact against the host reference?   (the GEMM the generator emits)
#   and, before either: are the four descriptor base dwords NON-ZERO in the CB
#   that actually reached the device (§11.120's discriminator -- a zero here
#   means the operand patch did not land and no launch is made).
#
# IDENTITY: build_gaudi/build_rev.txt names the dev rev. One container, one
# process at a time; no launcher is used, so the attestation is the rung's own
# scal_init rc=0 + its witness lines. Any device fault STOPS the arm.
# Budget: 0 resets (two were spent on 2026-11-20).
# Usage: ./h627_probe.sh small | num | run
set -u

[ -d /mnt/build_gaudi ] || { echo "h627: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
echo "h627 rev=$REV out=$OUT arm=${1:-}"

FAULT_RE='tpc_hbw_rresp_err|not completed|reset|AXI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault'

# §11.112: the shipped scal config caps hbm_shared at 128 MB (~32-64 MiB usable
# per allocation). The default arm needs more; the patch is versioned in the
# builder repo as docker-gaudi/scal_patch_256.json and staged next to this file.
PATCH="${H627_SCAL_PATCH:-/mnt/build_gaudi/scal_patch_256.json}"
if [ ! -f "$PATCH" ]; then
    echo "h627: $PATCH missing -- stage docker-gaudi/scal_patch_256.json into build_gaudi/" >&2
    exit 1
fi
export SCAL_CFG_OVERRIDE_PATH="$PATCH"

attest() { # $1 = log
    if grep -q 'MOCK' "$1"; then
        echo "  !! MOCK LAUNCHER -- nothing was computed ($1)" >&2; return 1
    fi
    grep -q '^\[MCARR\] scal_init rc=0' "$1" || {
        echo "  !! no scal_init rc=0 -- the FW is not up, this is not an MME run ($1)" >&2; return 1; }
    grep -m1 '^\[MCARR\] scal_init rc=0' "$1" | sed 's/^/  /'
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
    local log="$OUT/h627_mcarr_$arm.$REV.log"
    echo "--- mme_scal_carrier arm=$arm (SCAL_CFG_OVERRIDE_PATH=$PATCH) ---"
    env "$@" ./gaudi-bringup mme_scal_carrier >"$log" 2>&1
    local rc=$?
    echo "  rc=$rc log=$log"
    grep -E '^\[MCARR|^\[gaudi-device\]' "$log" | sed 's/^/  /' | tail -30
    attest "$log"   || return 1
    fault_gate "$log" || return 1
    # the two pre-registered rungs, read off the log (not inferred)
    echo "  R1 MME_CMD: $(grep -m1 'witness after:' "$log" | sed 's/.*MME_CMD=\(0x[0-9a-f]*\).*/\1/')"
    echo "  R2 C: $(grep -m1 '^\[MCARR\] C ' "$log" | sed 's/^\[MCARR\] //')"
    grep -q '^\[MCARR PASS\]' "$log" || { echo "  !! the rung did not print PASS" >&2; return 1; }
    return 0
}

case "${1:-run}" in
    # 16x5120x16: A 512 B, B/C 160 KiB -- two PDMA chunks, the same code path.
    small) run_arm small GAUDI_MMEMAT_M=16 GAUDI_MMEMAT_N=5120 GAUDI_MMEMAT_K=16 ;;
    # the h597 default: 512x5120x5120 = 63 MiB of operands, 8 PDMA chunks.
    num)   run_arm num ;;
    run)   run_arm num ;;
    *)     echo "usage: $0 small | num | run" >&2; exit 2 ;;
esac

echo "h627 arm ${1:-run} DONE (rev $REV)"
