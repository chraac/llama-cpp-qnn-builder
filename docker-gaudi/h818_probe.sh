#!/bin/bash
# h818 -- make the MME seam's post-C-widen drain visible and bounded.
#
# h798 arm n (region 9 + nibble 5) makes the MME EXECUTE (SOB 0->1, RETIRED)
# and the run then dies with rc=137. The h798_n log shows BOTH batch passes
# reaching their published words (value 1 = the activation cast, value 2 = the
# C-widen cast), so the cast IS submitted (via batch_flush/submit_at_group) and
# DOES complete -- yet nothing prints after value 2. The test's own [MULMAT ...]
# printf lines go to stdout, which command-substitution fully buffers, so on a
# kill they are LOST. This probe runs the SAME armed binary with
#   * stdbuf -oL       -> stdout line-buffered, so the last [MULMAT ...] line
#                         and the last stderr line pin the exact hang site, and
#   * timeout <N>      -> a hung arm returns control instead of wedging the box.
# No source change, no build: build_gaudi is already at dev HEAD (6ec035c95).
#
# The knob behind each arm is the ONE variable it changes:
#   a1  locator : baseline + short CS/batch timeouts (3 s). Any stuck wait that
#                 would hang now FAILS in 3 s with a named error line -> the
#                 cause is printed rather than slept through.
#   a0  baseline: the exact h798 arm n with line-buffered stdout. Must reproduce
#                 RETIRED + the value-2 drain + a stall past it (confirms a1's
#                 locator did not perturb the MME).
#   a2  nobatch : baseline with GGML_GAUDI_BATCH= (off). If the drain is the
#                 batch deferral, per-op submit+wait reaches the C compare.
#
# Usage: h818_probe.sh <arm> [arm ...]   (arms run in the order given)
set -u
[ -d /mnt/build_gaudi ] || { echo "h818: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
BIN=./test-gaudi-mulmat-shipped; [ -f "$BIN" ] || BIN=./bin/test-gaudi-mulmat-shipped
[ -f "$BIN" ] || { echo "h818: test-gaudi-mulmat-shipped not found under /mnt/build_gaudi" >&2; exit 1; }
chmod +x "$BIN" 2>/dev/null || true
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI'

# the recorded h798 arm n claim env, identical across arms
CLAIM_ENV=( GGML_GAUDI_MME_MUL_MAT=1 GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1
            GGML_GAUDI_STAGING_CG=1 GGML_GAUDI_BATCH_WAIT=words
            GGML_GAUDI_CCB_AREA=host_shared GGML_GAUDI_MME_STATIC_OPCODE=sfg )

# per-arm: knob (one variable) and wall-clock budget (s)
arm_knob() {
    case "$1" in
        a0) echo "" ;;
        a1) echo "GGML_GAUDI_CS_TIMEOUT_US=3000000 GGML_GAUDI_BATCH_TIMEOUT_US=3000000" ;;
        a2) echo "GGML_GAUDI_BATCH=0" ;;   # knob is strcmp "0": empty keeps batch ON
        a4) echo "GGML_GAUDI_BATCH=0 GGML_GAUDI_CS_SINGLE=0" ;;  # h818: per-partition submit+wait (group_cs off)
        *)  return 1 ;;
    esac
}
arm_budget() { case "$1" in a0) echo 240 ;; a1) echo 150 ;; a2) echo 150 ;; a4) echo 150 ;; esac; }

# line-buffered stdout: prefer stdbuf, fall back to a pty via script.
# The binary runs in the BACKGROUND so a passive sampler can record its
# STAT/%CPU every 3 s: R/~100 == the CPU reference loop (not a hang); D/S/~0
# == blocked in a driver wait (the d2h or a CS). A watchdog SIGKILLs at budget.
run_bin_watched() { # $1=budget  $2..=command ; $BPID gets the binary pid
    local bud="$1"; shift
    local linebuf=""
    if command -v stdbuf >/dev/null 2>&1; then linebuf="stdbuf -oL"; fi
    # shellcheck disable=SC2086
    $linebuf "$@" </dev/null >>"$CUR_LOG" 2>&1 &
    BPID=$!
    ( sleep "$bud"; kill -9 "$BPID" 2>/dev/null ) &
    local wd=$!
    local t0 n=0
    t0=$(date +%s)
    while kill -0 "$BPID" 2>/dev/null; do
        local st
        st=$(ps -o stat= -o pcpu= -p "$BPID" 2>/dev/null | tr -s ' ')
        [ -n "$st" ] && echo "[h818-watch] t=$(( $(date +%s) - t0 ))s stat/cpu=$st" >>"$CUR_LOG"
        sleep 3
    done
    wait "$BPID"; local rc=$?
    kill "$wd" 2>/dev/null
    return $rc
}

run_arm() {
    local arm="$1" log="$OUT/h818_${1}.${REV}.log" bud knob
    knob="$(arm_knob "$arm")" || { echo "usage: $0 a0|a1|a2|a3" >&2; return 1; }
    bud="$(arm_budget "$arm")"
    {
        echo "=== h818 $arm @ rev=$REV $(date -u +%FT%TZ) budget=${bud}s ==="
        echo "binary: $BIN (claim: MME_MUL_MAT=1 SCAL_OPERANDS=1 SCAL_COPY=1 STAGING_CG=1 BATCH_WAIT=words CCB_AREA=host_shared STATIC_OPCODE=sfg)"
        echo "arm knob: ${knob:-<none>}"
    } >"$log" 2>&1

    local t0 t1 rc
    t0=$(date +%s)
    CUR_LOG="$log"
    # shellcheck disable=SC2086
    run_bin_watched "$bud" env "${CLAIM_ENV[@]}" $knob "$BIN"
    rc=$?
    t1=$(date +%s)

    {
        echo "---- h818 summary $arm (rev=$REV) rc=$rc wall=$((t1-t0))s ----"
        echo "  attest: $(grep -m1 "$ATTR" "$log" || echo '(none)')"
        grep -m1 'MOCK' "$log" >/dev/null && echo "  !! MOCK -- nothing computed"
        echo "  seam:   $(grep -m1 -E 'mme-mulmat seam (RETIRED|BOUND|ENGAGED|STALL|DISPATCHED)' "$log" || echo '(none)')"
        echo "  engaged:$(grep -m1 'seam ENGAGED' "$log" || echo ' (none)')"
        echo "  passes:"
        grep -E 'gaudi-h667-words|gaudi-h756-word' "$log" | sed 's/^/    /'
        echo "  last stdout [MULMAT]:"
        grep -E '^\[MULMAT' "$log" | tail -8 | sed 's/^/    /'
        echo "  last 6 lines:"
        tail -6 "$log" | sed 's/^/    /'
    } | tee -a "$log"

    if grep -Eq "$FAULT_RE" "$log"; then
        echo "  !! FAULT -- stop, read dmesg / journalctl -k" >&2
        return 2
    fi
    return 0   # keep going even on rc=124 (timeout) so the next arm still runs
}

overall=0
for arm in "$@"; do
    run_arm "$arm"; r=$?
    [ "$r" = 2 ] && { overall=2; break; }
done
exit $overall
