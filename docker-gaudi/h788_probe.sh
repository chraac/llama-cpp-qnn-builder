#!/bin/bash
# h788 -- the ECB-lists memory class, isolated from the working side. The carrier
# rung `mme_claim_parity` already executes this MME pair; this probe moves ONLY
# where the engine fetches the ECB lists and asks whether the execution survives.
#
#   a0  (control)  lists = region       the carrier's class: lists inside the
#                                       hbm_shared region image (core 0x5200_8400)
#   a4             lists = host         the claim's class: the same list bytes in
#                                       a host_shared buffer (core 0x90xx_xxxx)
#
# A0 MUST credit/execute (C complete, SOB 0->2) before A4 is read; A4 stalling
# (SOB 0->0, C unread) while A0 executes is the dose/response that proves the
# list class. Every arm carries the identical recorded carrier env, so the ONLY
# variable is GAUDI_H781_LISTS.
#
# Usage: h788_probe.sh a0|a4
set -u
[ -d /mnt/build_gaudi ] || { echo "h788: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
BIN=./gaudi-bringup; [ -f "$BIN" ] || BIN=./bin/gaudi-bringup
[ -f "$BIN" ] || { echo "h788: gaudi-bringup not found under /mnt/build_gaudi" >&2; exit 1; }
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
[ -n "$PATCH" ] || { echo "h788: scal_patch_256.json not found (set SCAL_CFG_OVERRIDE_PATH); no verdict" >&2; exit 1; }
IMAGE="$(resolve_one "${GAUDI_MCARR_IMAGE:-}" "${CARRIER_IMAGE:-}" /mnt/build_gaudi/h383_base.bin /mnt/build_gaudi/docker-gaudi/h383_base.bin docker-gaudi/h383_base.bin || true)"
[ -n "$IMAGE" ] || { echo "h788: h383_base.bin (the carrier seed) not found (set GAUDI_MCARR_IMAGE); no verdict" >&2; exit 1; }

# the six recorded carrier knobs, identical across arms
CARRIER_ENV=( SCAL_CFG_OVERRIDE_PATH="$PATCH" GAUDI_MCARR_IMAGE="$IMAGE"
              GAUDI_MCARR_OPONE=1 GAUDI_MCARR_RINGPLACE=1 GAUDI_MCARR_FWPRINT=0
              GAUDI_H649_OPS=global )

arm_env() { # $1=a0|a4 -> echoes the one GAUDI_H781_LISTS value
    case "$1" in
        a0) echo "GAUDI_H781_LISTS=region" ;;
        a4) echo "GAUDI_H781_LISTS=host" ;;
        *)  return 1 ;;
    esac
}

run_arm() {
    local arm="$1" log="$OUT/h788_${1}.${REV}.log"
    local knobs; knobs="$(arm_env "$arm")" || { echo "usage: $0 a0|a4" >&2; exit 1; }
    {
        echo "=== h788 $arm @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $BIN mme_claim_parity"
        echo "carrier: SCAL_CFG_OVERRIDE_PATH=$PATCH GAUDI_MCARR_IMAGE=$IMAGE OPONE=1 RINGPLACE=1 FWPRINT=0 H649_OPS=global"
        echo "arm knob: $knobs"
    } >"$log" 2>&1
    local out rc; out=$(env "${CARRIER_ENV[@]}" $knobs "$BIN" mme_claim_parity 2>&1); rc=$?
    printf '%s\n' "$out" >>"$log"

    local res arm_line credit nmse cov seeded lists plancore
    res="$(printf '%s\n' "$out" | grep -m1 '^RESULT ' || true)"
    arm_line="$(printf '%s\n' "$out" | grep -m1 '^ARM ' || true)"
    credit="$(printf '%s\n' "$res" | sed -n 's/.*credit=\([0-9]*\).*/\1/p')"
    nmse="$(printf '%s\n' "$res" | sed -n 's/.*nmse=\([^ ]*\).*/\1/p')"
    cov="$(printf '%s\n' "$res" | sed -n 's/.*cov=\([^ ]*\).*/\1/p')"
    seeded="$(printf '%s\n' "$out" | grep -m1 'image seeded from CARRIER' || true)"
    lists="$(printf '%s\n' "$out" | grep -m1 -E 'lists host core|A4' || true)"
    plancore="$(printf '%s\n' "$out" | grep -m1 -E 'plan: .*dyn core' || true)"

    echo "---- summary $arm (rev=$REV) ----"
    echo "RESULT $arm rc=$rc rev=$REV"
    echo "  attest: $(printf '%s\n' "$out" | grep -m1 "$ATTR" || echo '(none)')"
    printf '%s\n' "$out" | grep -q 'MOCK' && echo "  !! MOCK -- nothing computed" >&2
    echo "  staged: $([ -n "$seeded" ] && echo "$seeded" || echo '(ABSENT -- descriptors pristine; log mimics a non-retire)')"
    echo "  lists:  ${lists:-(absent)}"
    echo "  plan:   ${plancore:-(absent)}"
    echo "  RESULT line: ${res:-(absent)}"
    echo "  ARM line:    ${arm_line:-(absent)}"
    echo "  dispatched:  $(printf '%s\n' "$out" | grep -m1 -E 'mme-mulmat seam DISPATCHED|mme-mulmat seam RETIRED|\[MCARR' || echo '(none)')"
    echo "  SOB:         $(printf '%s\n' "$out" | grep -m1 -E 'SOB \(so0Addr\)' || echo '(absent)')"

    # the per-arm line the orchestrator reads; the core address separates the arms
    [ -n "$credit" ] || credit=0
    echo "CREDIT arm=$arm credit=$credit nmse=${nmse:-none} cov=${cov:-none}"

    if printf '%s\n' "$out" | grep -Eq "$FAULT_RE"; then
        echo "  !! FAULT -- stop, read dmesg / journalctl -k" >&2
        return 2
    fi
    return $rc
}

case "${1:-}" in
    a0|a4) run_arm "$1"; exit $? ;;
    *) echo "usage: $0 a0|a4" >&2; exit 1;;
esac
