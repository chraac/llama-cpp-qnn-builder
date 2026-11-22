#!/bin/bash
# h780 -- the SOB axis, ONE model-free arm. Does the engine's sync object move
# under scal_init, and does the engine ever write it?
#
# The claim binds the descriptor's own so0Addr to sob_addr(dcore0, 0x400) and
# the shipped default completion is the descriptor-SOB poll (GGML_GAUDI_MME_CG
# UNSET -> the 2 s SOB poll in gaudi-mme-desc.h). h756 measured "the SOB did not
# move in 2 s" but the stall line did not print the addresses; h780's build adds
# sob32 / sob_before / first_available_sync_object (and sob_now) to that stall
# path. This arm runs the shipped claim with CG off and reads them back.
#
# Mechanically the env is h772's `stream` arm MINUS MME_CG and MME_STREAM_SUBMIT:
# the shipped ccb-ring launch, the descriptor-SOB completion. MME_CG is force-
# unset (env -u) so an inherited "1" cannot silently flip the completion path
# (`env_on("0")` is ON, so only an explicit unset is safe).
#
# The shipped claim is driven by test-gaudi-mulmat-shipped at its two
# pre-registered axes (17408/5120 x 5120, baked into the binary). The C diff is
# the only oracle that separates a dispatch credit from a compute.
#
# Usage: h780_probe.sh sob
set -u
[ -d /mnt/build_gaudi ] || { echo "h780: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
BIN=./test-gaudi-mulmat-shipped; [ -f "$BIN" ] || BIN=./bin/test-gaudi-mulmat-shipped
[ -f "$BIN" ] || { echo "h780: test-gaudi-mulmat-shipped not found under /mnt/build_gaudi" >&2; exit 1; }
chmod +x "$BIN" 2>/dev/null || true
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI'

# first number (hex 0x.. or decimal, optional sign) following a label
num_after() { # $1=label-regex $2=text
    printf '%s\n' "$2" | grep -m1 -oE "$1[[:space:]=:]+(-?0x[0-9a-fA-F]+|-?[0-9]+)" 2>/dev/null \
        | grep -oE '(-?0x[0-9a-fA-F]+|-?[0-9]+)$' | head -1
}
line_of() { # $1=label-regex $2=text -> the whole matching line, else marker
    local l; l="$(printf '%s\n' "$2" | grep -m1 -i -- "$1" 2>/dev/null)"
    [ -n "$l" ] && printf '%s\n' "$l" || echo "(absent)"
}

run_sob() {
    local log="$OUT/h780_sob.${REV}.log"
    {
        echo "=== h780 sob @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $BIN"
        echo "env: GGML_GAUDI_MME_MUL_MAT=1 GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1 GGML_GAUDI_STAGING_CG=1 GGML_GAUDI_BATCH_WAIT=words ; MME_CG/MME_STREAM_SUBMIT unset"
    } >"$log" 2>&1
    local out rc
    out=$(env -u GGML_GAUDI_MME_CG -u GGML_GAUDI_MME_STREAM_SUBMIT \
            GGML_GAUDI_MME_MUL_MAT=1 GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1 \
            GGML_GAUDI_STAGING_CG=1 GGML_GAUDI_BATCH_WAIT=words \
            "$BIN" 2>&1); rc=$?
    printf '%s\n' "$out" >>"$log"

    echo "---- summary sob (rev=$REV) ----"
    echo "RESULT sob rc=$rc rev=$REV"
    echo "  attest: $(printf '%s\n' "$out" | grep -m1 "$ATTR" || echo '(none)')"
    printf '%s\n' "$out" | grep -q 'MOCK' && echo "  !! MOCK -- nothing computed" >&2
    echo "  dispatch: $(printf '%s\n' "$out" | grep -m1 -E 'mme-mulmat seam (DISPATCHED|RETIRED)|completion STALLED' || echo '(no seam line)')"

    # --- the h780 fields (added to the stall path by the build; absent if not) ---
    local sob32 sob_bf sob_sw firstso
    sob32="$(num_after 'sob32' "$out")"
    sob_bf="$(num_after 'sob_before' "$out")"
    sob_sw="$(num_after 'sob_now' "$out")"
    # the build prints `first_available_sob=%u`; older drafts called it
    # first_available_sync_object — accept either rather than report (absent).
    firstso="$(num_after 'first_available_sob' "$out")"
    [ -n "$firstso" ] || firstso="$(num_after 'first_available_sync_object' "$out")"
    # fallback: a RETIRED line prints `sob %u->%u`; take the pair as before/now
    if [ -z "$sob_bf" ] || [ -z "$sob_sw" ]; then
        local pair; pair="$(printf '%s\n' "$out" | grep -m1 -oE 'sob [0-9]+->[0-9]+' 2>/dev/null)"
        if [ -n "$pair" ]; then
            [ -z "$sob_bf" ] && sob_bf="$(printf '%s' "$pair" | sed -n 's/sob \([0-9]*\)->.*/\1/p')"
            [ -z "$sob_sw" ] && sob_sw="$(printf '%s' "$pair" | sed -n 's/.*->\([0-9]*\)/\1/p')"
        fi
    fi

    echo "  sob32:      $( [ -n "$sob32" ] && printf '0x%08x' "$((sob32))" || echo '(absent)')"
    echo "  sob_before: $( [ -n "$sob_bf" ] && printf '%d (0x%08x)' "$((sob_bf))" "$((sob_bf))" || echo '(absent)')"
    echo "  sob_now:    $( [ -n "$sob_sw" ] && printf '%d (0x%08x)' "$((sob_sw))" "$((sob_sw))" || echo '(absent)')"
    echo "  first_available_sync_object: $( [ -n "$firstso" ] && printf '%d' "$((firstso))" || echo '(absent)')"
    echo "  stall line: $(line_of 'completion STALLED' "$out")"
    echo "  sob32 line: $(line_of 'sob32' "$out")"

    if [ -n "$sob_bf" ] && [ -n "$sob_sw" ]; then
        if [ "$((sob_bf))" -ne "$((sob_sw))" ]; then echo "INCREMENT 1"; else echo "INCREMENT 0"; fi
    else
        echo "INCREMENT (absent: sob_before='${sob_bf:-}' sob_now='${sob_sw:-}')"
    fi

    echo "  --- per-axis diffs ---"
    printf '%s\n' "$out" | grep -E '^\[MULMAT' | grep -E 'axis |total=|NMSE|residual is NaN|first bad' | sed 's/^/    /'
    printf '%s\n' "$out" | grep -E 'mme-mulmat seam (ENGAGED|DISPATCHED|RETIRED)' | sed 's/^/    /'

    if printf '%s\n' "$out" | grep -Eq "$FAULT_RE"; then
        echo "  !! FAULT signature in log -- STOP (confirm in dmesg / journalctl -k)" >&2
        return 2
    fi
    return $rc
}

case "${1:-}" in
    sob)
        run_sob; exit $?
        ;;
    *)
        echo "usage: $0 sob" >&2; exit 1;;
esac
