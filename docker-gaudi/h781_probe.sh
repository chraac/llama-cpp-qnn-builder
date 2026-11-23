#!/bin/bash
# h781 -- the carrier-parity rung: h627's carrier with ONE of the claim's
# objects swapped in, one knob per arm, one fresh process per arm.
#
# New sibling rung `mme_claim_parity` (rung_mme_claim_parity). It reproduces the
# carrier (A0 must credit at seed+1 with C complete, NMSE <= 4e-8) and then
# swaps exactly one claim-side object per arm:
#   a0  CB=region A=host  OPS=one    control: all carrier values
#   a1  CB=global                    the claim's separate global_hbm CB alloc
#   a2  A=cast                       the claim's device-cast A staging
#   a3  OPS=three                    A,B,C from three separate scal allocations
# One value change per arm; exactly one of a1..a3 is predicted to stall.
#
# Carrier env (the recorded h650/h679 set, verbatim from tools/carrier_env.sh):
#   SCAL_CFG_OVERRIDE_PATH=<scal_patch_256.json: the carrier needs > 200 MB pool>
#   GAUDI_MCARR_IMAGE=<h383_base.bin: WITHOUT it the static descriptors stay
#                       pristine, MME_CMD 0, and the log mimics a non-retire>
#   GAUDI_MCARR_OPONE=1 GAUDI_MCARR_RINGPLACE=1 GAUDI_MCARR_FWPRINT=0
#   GAUDI_H649_OPS=global  (the operand pool the recorded PASS used)
# All four arms carry this identical base so the ONLY variable is the one
# GAUDI_H781_* knob. The rung's own comment block (tests/gaudi-bringup.cpp:18262)
# describes the carrier mechanism but does not enumerate env; these six are the
# verified set (tools/carrier_env.sh + h749_probe.sh).
#
# Paths: the script runs in-container at /mnt/build_gaudi, where run_device.sh
# stages the patch/image flat. `docker-gaudi/scal_patch_256.json` is the builder
# SOURCE path (not valid in-container); we resolve the staged copies and refuse
# (no silent fallback) if neither is present. Override with SCAL_CFG_OVERRIDE_PATH
# / GAUDI_MCARR_IMAGE (or CARRIER_IMAGE) if the orchestrator stages elsewhere.
#
# Usage: h781_probe.sh a0|a1|a2|a3
set -u
[ -d /mnt/build_gaudi ] || { echo "h781: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
BIN=./gaudi-bringup; [ -f "$BIN" ] || BIN=./bin/gaudi-bringup
[ -f "$BIN" ] || { echo "h781: gaudi-bringup not found under /mnt/build_gaudi" >&2; exit 1; }
chmod +x "$BIN" 2>/dev/null || true
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI'

# resolve the staged carrier patch + seed image (never fall back silently)
resolve_one() { # $1=explicit $2..=candidates -> echo first existing, else empty
    local c
    [ -n "${1:-}" ] && [ -f "$1" ] && { printf '%s\n' "$1"; return 0; }
    shift || true
    for c in "$@"; do [ -n "$c" ] && [ -f "$c" ] && { printf '%s\n' "$c"; return 0; }; done
    return 1
}
PATCH="$(resolve_one "${SCAL_CFG_OVERRIDE_PATH:-}" /mnt/build_gaudi/scal_patch_256.json /mnt/build_gaudi/docker-gaudi/scal_patch_256.json docker-gaudi/scal_patch_256.json || true)"
[ -n "$PATCH" ] || { echo "h781: scal_patch_256.json not found (set SCAL_CFG_OVERRIDE_PATH); no verdict" >&2; exit 1; }
IMAGE="$(resolve_one "${GAUDI_MCARR_IMAGE:-}" "${CARRIER_IMAGE:-}" /mnt/build_gaudi/h383_base.bin /mnt/build_gaudi/docker-gaudi/h383_base.bin docker-gaudi/h383_base.bin || true)"
[ -n "$IMAGE" ] || { echo "h781: h383_base.bin (the carrier seed) not found (set GAUDI_MCARR_IMAGE); no verdict" >&2; exit 1; }

# the six recorded carrier knobs, identical across arms
CARRIER_ENV=( SCAL_CFG_OVERRIDE_PATH="$PATCH" GAUDI_MCARR_IMAGE="$IMAGE"
              GAUDI_MCARR_OPONE=1 GAUDI_MCARR_RINGPLACE=1 GAUDI_MCARR_FWPRINT=0
              GAUDI_H649_OPS=global )

arm_env() { # $1=a0..a3 -> echoes the one GAUDI_H781_* triple
    case "$1" in
        a0) echo "GAUDI_H781_CB=region GAUDI_H781_A=host GAUDI_H781_OPS=one" ;;
        a1) echo "GAUDI_H781_CB=global GAUDI_H781_A=host GAUDI_H781_OPS=one" ;;
        a2) echo "GAUDI_H781_CB=region GAUDI_H781_A=cast GAUDI_H781_OPS=one" ;;
        a3) echo "GAUDI_H781_CB=region GAUDI_H781_A=host GAUDI_H781_OPS=three" ;;
        *)  return 1 ;;
    esac
}

run_arm() {
    local arm="$1" log="$OUT/h781_${1}.${REV}.log"
    local knobs; knobs="$(arm_env "$arm")" || { echo "usage: $0 a0|a1|a2|a3" >&2; exit 1; }
    {
        echo "=== h781 $arm @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $BIN mme_claim_parity"
        echo "carrier: SCAL_CFG_OVERRIDE_PATH=$PATCH GAUDI_MCARR_IMAGE=$IMAGE OPONE=1 RINGPLACE=1 FWPRINT=0 H649_OPS=global"
        echo "arm knob: $knobs"
    } >"$log" 2>&1
    local out rc; out=$(env "${CARRIER_ENV[@]}" GGML_GAUDI_SCAL_COPY="${GGML_GAUDI_SCAL_COPY:-}" $knobs "$BIN" mme_claim_parity 2>&1); rc=$?
    printf '%s\n' "$out" >>"$log"

    local res arm_line credit nmse cov seeded pool
    res="$(printf '%s\n' "$out" | grep -m1 '^RESULT ' || true)"
    arm_line="$(printf '%s\n' "$out" | grep -m1 '^ARM ' || true)"
    credit="$(printf '%s\n' "$res" | sed -n 's/.*credit=\([0-9]*\).*/\1/p')"
    nmse="$(printf '%s\n' "$res" | sed -n 's/.*nmse=\([^ ]*\).*/\1/p')"
    cov="$(printf '%s\n' "$res" | sed -n 's/.*cov=\([^ ]*\).*/\1/p')"
    seeded="$(printf '%s\n' "$out" | grep -m1 'image seeded from CARRIER' || true)"
    pool="$(printf '%s\n' "$out" | grep -m1 -E 'operands dev 0x[0-9a-f]+ core 0x[0-9a-f]+ \(' || true)"

    echo "---- summary $arm (rev=$REV) ----"
    echo "RESULT $arm rc=$rc rev=$REV"
    echo "  attest: $(printf '%s\n' "$out" | grep -m1 "$ATTR" || echo '(none)')"
    printf '%s\n' "$out" | grep -q 'MOCK' && echo "  !! MOCK -- nothing computed" >&2
    echo "  staged: $([ -n "$seeded" ] && echo "$seeded" || echo '(ABSENT -- descriptors pristine; log mimics a non-retire)')"
    echo "  pool:   ${pool:-(absent)}"
    echo "  RESULT line: ${res:-(absent)}"
    echo "  ARM line:    ${arm_line:-(absent)}"
    echo "  CG credit:   $(printf '%s\n' "$out" | grep -m1 -E 'compute_completion_queue0 credit|completion .* credit .* ->|CG: wait: .*rc=' || echo '(no credit/wait line)')"
    echo "  dispatched:  $(printf '%s\n' "$out" | grep -m1 -E 'mme-mulmat seam DISPATCHED|mme-mulmat seam RETIRED|\[MCARR' || echo '(none)')"

    # the per-arm line the orchestrator reads
    [ -n "$credit" ] || credit=0
    echo "CREDIT arm=$arm credit=$credit nmse=${nmse:-none} cov=${cov:-none}"

    if printf '%s\n' "$out" | grep -Eq "$FAULT_RE"; then
        echo "  !! FAULT -- stop, read dmesg / journalctl -k" >&2
        return 2
    fi
    return $rc
}

case "${1:-}" in
    a0|a1|a2|a3) run_arm "$1"; exit $? ;;
    *) echo "usage: $0 a0|a1|a2|a3" >&2; exit 1;;
esac
