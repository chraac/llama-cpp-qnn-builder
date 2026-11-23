#!/bin/bash
# h798 -- the aperture test. The claim's our-ring ECB lists live in an
# hlthunk_host_memory_map region (core 0xa0010000, region 10) and the MME never
# executes them (SOB 0->0). h788 A4 proved a scal `host_shared` window
# (core 0x90..., region 9) IS fetchable. This probe moves ONLY where the engine
# fetches the our-ring list area and asks whether execution follows.
#
#   d  (control)  GGML_GAUDI_LIST_AREA unset   list area = the hlthunk host map
#                                              (ecb 0xa0010000) -- must STALL
#   h             GGML_GAUDI_LIST_AREA=host_shared
#                                              list area = a scal host_shared
#                                              buffer (ecb 0x90...) -- predicted to EXECUTE
#
# D MUST stall (sob_before=0 sob_now=0) before H is read; a D arm that credits is
# APPARATUS, not a result. The ONLY variable between arms is GGML_GAUDI_LIST_AREA;
# the ring stays hlthunk-mapped in both.
#
# The claim env is the recorded h780 arm, verbatim:
#   MME_MUL_MAT=1 SCAL_OPERANDS=1 SCAL_COPY=1 STAGING_CG=1 BATCH_WAIT=words
#   (MME_CG / MME_STREAM_SUBMIT unset -> the witness is the descriptor SOB)
#
# Usage: h798_probe.sh d|h
set -u
[ -d /mnt/build_gaudi ] || { echo "h798: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
BIN=./test-gaudi-mulmat-shipped; [ -f "$BIN" ] || BIN=./bin/test-gaudi-mulmat-shipped
[ -f "$BIN" ] || { echo "h798: test-gaudi-mulmat-shipped not found under /mnt/build_gaudi" >&2; exit 1; }
chmod +x "$BIN" 2>/dev/null || true
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI'

# the recorded h780 claim env, identical across arms
CLAIM_ENV=( GGML_GAUDI_MME_MUL_MAT=1 GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1
            GGML_GAUDI_STAGING_CG=1 GGML_GAUDI_BATCH_WAIT=words )

arm_env() { # $1=d|h|c|e -> echoes the knobs (empty assignment for d)
    case "$1" in
        d) echo "GGML_GAUDI_LIST_AREA=" ;;                          # control: list+ring on host map (0xa0..)
        h) echo "GGML_GAUDI_LIST_AREA=host_shared" ;;               # h798: list only -> region 9 (ring still 0xa0)
        c) echo "GGML_GAUDI_CCB_AREA=host_shared" ;;                # h799: ring+list -> region 9
        e) echo "GGML_GAUDI_CCB_AREA=host_shared GGML_GAUDI_MME_SHAPE=e1" ;;  # h799: ring+list r9 AND carrier's exact 80-B E1 program
        t) echo "GGML_GAUDI_MME_STREAM_SUBMIT=1 GGML_GAUDI_MME_CG=1 GGML_GAUDI_MME_SHAPE=e1" ;;  # transport: identical e1 program on compute0's scal stream
        u) echo "GGML_GAUDI_MME_STREAM_SUBMIT=1 GGML_GAUDI_MME_SHAPE=e1" ;;  # h808: compute0 transport with the SOB witness (MME_CG off)
        n) echo "GGML_GAUDI_CCB_AREA=host_shared GGML_GAUDI_MME_STATIC_OPCODE=sfg" ;;  # h817: ring+list r9 AND the static-desc nibble 5 (ECB_CMD_SFG)
        m) echo "GGML_GAUDI_MME_STATIC_OPCODE=sfg" ;;               # h817: nibble 5 only (transport/region unchanged; control)
        *)  return 1 ;;
    esac
}

run_arm() {
    local arm="$1" log="$OUT/h798_${1}.${REV}.log"
    local knob; knob="$(arm_env "$arm")" || { echo "usage: $0 d|h|c|e" >&2; exit 1; }
    {
        echo "=== h798 $arm @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $BIN (claim: MME_MUL_MAT=1 SCAL_OPERANDS=1 SCAL_COPY=1 STAGING_CG=1 BATCH_WAIT=words)"
        echo "arm knob: ${knob:-GGML_GAUDI_LIST_AREA=}"
    } >"$log" 2>&1
    local out rc; out=$(env "${CLAIM_ENV[@]}" $knob "$BIN" 2>&1); rc=$?
    printf '%s\n' "$out" >>"$log"

    local ecb_line sob_line stall_line credit_line acq
    ecb_line="$(printf '%s\n' "$out" | grep -m1 -E 'scal-stream: (fd [0-9]+ ready|accepted the driver)' || true)"
    sob_line="$(printf '%s\n' "$out" | grep -m1 -E 'mme-mulmat seam (STALL|EXECUTES|RETIRED|DISPATCHED)' || true)"
    stall_line="$(printf '%s\n' "$out" | grep -m1 -E 'SOB did not move|sob_before=|sob_now=' || true)"
    acq="$(printf '%s\n' "$out" | grep -m1 -E 'scal-stream: fd [0-9]+ ready .*ecb_area=' || true)"
    # the ecb core address is the discriminator: 0xa0... (d) vs 0x90... (h).
    # The ready line is: "... ecb_area=<host_map|host_shared> core 0x<addr>"
    local ecbcore ecbarea
    ecbcore="$(printf '%s\n' "$out" | sed -n 's/.*ecb_area=[a-z_]* core \(0x[0-9a-f]*\).*/\1/p' | head -1)"
    ecbarea="$(printf '%s\n' "$out" | sed -n 's/.*ecb_area=\([a-z_]*\).*/\1/p' | head -1)"
    # C coverage / NMSE, if the arm executed
    credit_line="$(printf '%s\n' "$out" | grep -m1 -E 'cov=|NMSE|nmse=' || true)"

    echo "---- summary $arm (rev=$REV) ----"
    echo "RESULT $arm rc=$rc rev=$REV"
    echo "  attest: $(printf '%s\n' "$out" | grep -m1 "$ATTR" || echo '(none)')"
    printf '%s\n' "$out" | grep -q 'MOCK' && echo "  !! MOCK -- nothing computed" >&2
    echo "  ecb area: ${ecbarea:-(absent)}  core: ${ecbcore:-(absent)}   (D expects host_map/0xa0010000; H expects host_shared/0x90....)"
    echo "  ready:  ${ecb_line:-(absent)}"
    echo "  seam:   ${sob_line:-(absent)}"
    echo "  sob:    ${stall_line:-(absent)}"
    echo "  cover:  ${credit_line:-(absent)}"
    echo "  -- expect: d STALL (sob_before=0 sob_now=0); h EXECUTES (SOB 0->2, C complete) --"

    if printf '%s\n' "$out" | grep -Eq "$FAULT_RE"; then
        echo "  !! FAULT -- stop, read dmesg / journalctl -k" >&2
        return 2
    fi
    return $rc
}

case "${1:-}" in
    d|h|c|e|t|u|n|m) run_arm "$1"; exit $? ;;
    *) echo "usage: $0 d|h|c" >&2; exit 1;;
esac
