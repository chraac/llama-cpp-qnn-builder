#!/bin/bash
# h835 -- the nibble-6 negative control for the MME static-descriptor fetch.
#
# h824 established that the byte the campaign calls "ECB_CMD_SFG (5)" is really
# the FW's STATIC_DESC_V2 (5): the vendored header is the OLD enum
# (STATIC_DESC_V2=4, SFG=5); Intel's patch inserts SCHED_DMA_V2=4 and shifts
# them to STATIC_DESC_V2=5, SFG=6. This probe is the ONE-VALUE-AWAY falsifier:
# the shipped carrier (nibble 5) executes; nibble 6 (the FW's SFG, a bare SOB
# increment with NO descriptor fetch -- gaudi2_arc_eng_packets.h) must NOT.
#
#   n   (positive control) GGML_GAUDI_MME_STATIC_OPCODE=sfg  -> nibble 5
#                          must reach RETIRED / ENGAGED with the SOB move
#   s6  (negative control) GGML_GAUDI_MME_STATIC_OPCODE=6    -> nibble 6
#                          pre-registered prediction: STALL -- sob_before=0,
#                          sob_now=0, no RETIRED, no ENGAGED
#
# A `s6` arm that EXECUTES contradicts "the byte is a descriptor fetch" (a
# second mechanism exists): record it and re-open h824, do NOT delete the arm.
# Everything else is the recorded h798 arm n claim env, verbatim; the ONLY
# variable between arms is GGML_GAUDI_MME_STATIC_OPCODE.
#
# Card-free registration: this driver exists so the clean-pass campaign runs
# the control honestly ("not measured" is visible). Usage: h835_probe.sh n|s6
set -u
[ -d /mnt/build_gaudi ] || { echo "h835: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
BIN=./test-gaudi-mulmat-shipped; [ -f "$BIN" ] || BIN=./bin/test-gaudi-mulmat-shipped
[ -f "$BIN" ] || { echo "h835: test-gaudi-mulmat-shipped not found under /mnt/build_gaudi" >&2; exit 1; }
chmod +x "$BIN" 2>/dev/null || true
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI'

# the recorded h798 arm n claim env, identical across arms
CLAIM_ENV=( GGML_GAUDI_MME_MUL_MAT=1 GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1
            GGML_GAUDI_STAGING_CG=1 GGML_GAUDI_BATCH_WAIT=words
            GGML_GAUDI_CCB_AREA=host_shared )

arm_opcode() { # $1=n|s6 -> the static-desc nibble token
    case "$1" in
        n)  echo "GGML_GAUDI_MME_STATIC_OPCODE=sfg" ;;  # nibble 5 (FW STATIC_DESC_V2)
        s6) echo "GGML_GAUDI_MME_STATIC_OPCODE=6"   ;;  # nibble 6 (FW SFG) -- must NOT execute
        *)  return 1 ;;
    esac
}

run_arm() {
    local arm="$1" log="$OUT/h835_${1}.${REV}.log"
    local op; op="$(arm_opcode "$arm")" || { echo "usage: $0 n|s6" >&2; exit 1; }
    {
        echo "=== h835 $arm @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $BIN"
        echo "claim env: MME_MUL_MAT=1 SCAL_OPERANDS=1 SCAL_COPY=1 STAGING_CG=1 BATCH_WAIT=words CCB_AREA=host_shared"
        echo "arm opcode: $op"
    } >"$log" 2>&1
    local out rc; out=$(env "${CLAIM_ENV[@]}" "$op" "$BIN" 2>&1); rc=$?
    printf '%s\n' "$out" >>"$log"

    local seam sob acq
    seam="$(printf '%s\n' "$out" | grep -m1 -E 'mme-mulmat seam (STALL|EXECUTES|RETIRED|DISPATCHED|ENGAGED)' || true)"
    sob="$(printf '%s\n' "$out" | grep -m1 -E 'SOB did not move|sob_before=|sob_now=' || true)"
    acq="$(printf '%s\n' "$out" | grep -m1 -E 'scal-stream: fd [0-9]+ ready .*ecb_area=' || true)"

    echo "---- summary $arm (rev=$REV) ----"
    echo "RESULT $arm rc=$rc rev=$REV nibble=$([ "$arm" = s6 ] && echo 6 || echo 5)"
    echo "  attest: $(printf '%s\n' "$out" | grep -m1 "$ATTR" || echo '(none)')"
    printf '%s\n' "$out" | grep -q 'MOCK' && echo "  !! MOCK -- nothing computed" >&2
    echo "  ready:  ${acq:-(absent)}"
    echo "  seam:   ${seam:-(absent)}"
    echo "  sob:    ${sob:-(absent)}"
    if [ "$arm" = s6 ]; then
        echo "  -- expect: s6 STALL (sob_before=0 sob_now=0, no RETIRED/ENGAGED); executes => re-open h824 --"
    else
        echo "  -- expect: n EXECUTES (RETIRED/ENGAGED, SOB moves) --"
    fi

    if printf '%s\n' "$out" | grep -Eq "$FAULT_RE"; then
        echo "  !! FAULT -- stop, read dmesg / journalctl -k" >&2
        return 2
    fi
    return $rc
}

case "${1:-}" in
    n|s6) run_arm "$1"; exit $? ;;
    *) echo "usage: $0 n|s6" >&2; exit 1 ;;
esac
