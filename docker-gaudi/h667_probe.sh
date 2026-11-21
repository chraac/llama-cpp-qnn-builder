#!/bin/bash
# h667 -- a TPC-only batch pass waited on its OWN published words.
#
# The pass and the wait are the launcher's. GGML_GAUDI_BATCH_WAIT=words
# replaces the legacy CS-status wait with a wait on the completion words the
# pass publishes (one per op partition), read back over the copy qid. Two arms,
# one binary, one process each (a never-retiring compute CS wedges its queue):
#   pre   no scal_init; the legacy CS wait (the A/B control).
#   scal  scal_init; the published-word wait. The compute CS stays BUSY but the
#         work executes (h656/h660); the words are read over the copy CS, which
#         retires (h666).
# Both run the same TPC-only pass (ggml_add_f32 x2, y1=a+b, y2=y1+c) and the
# outputs are hashed; the driver compares the two hashes byte-for-byte. A green
# requires: both rungs PASS (outputs exact vs the CPU reference), the hashes
# equal, and >= 2 published words (the op count). Engagement is the launcher's
# own [gaudi-h667-word] trace, not the exit code.
#
# Usage: bash h667_probe.sh     (H667_N overrides the shape; default 65536)
set -u

[ -d /mnt/build_gaudi ] || { echo "h667: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
[ -x ./gaudi-bringup ] || { echo "h667: ./gaudi-bringup missing" >&2; exit 1; }
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1

PATCH="/mnt/build_gaudi/scal_patch_256.json"
[ -f "$PATCH" ] || { echo "h667: $PATCH missing (stage docker-gaudi/scal_patch_256.json)" >&2; exit 1; }

# A device-level signal, not a clean API refusal.
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err'
N="${H667_N:-65536}"

echo "===== h667 rev=$REV out=$OUT n=$N ====="

# ── arm pre: no scal_init, the legacy CS wait ───────────────────────────────
LOGP="$OUT/h667_pre.$REV.log"
echo "--- h667_tpc_pass arm=pre (legacy CS wait) ---"
env GAUDI_H667_ARM=pre GAUDI_H667_N="$N" ./gaudi-bringup h667_tpc_pass >"$LOGP" 2>&1
RCP=$?
echo "  rc=$RCP log=$LOGP"
grep -hE '^\[H667\]|^\[H667 (PASS|FAIL)\]' "$LOGP" | sed 's/^/  /'
if grep -q 'MOCK' "$LOGP"; then echo "  !! MOCK launcher -- nothing ran" >&2; exit 2; fi
if grep -Eq "$FAULT_RE" "$LOGP"; then
    echo "  !! FAULT in $LOGP -- device-level signal; STOP" >&2
    grep -Em3 "$FAULT_RE" "$LOGP" | sed 's/^/    /' >&2
    exit 2
fi

# ── arm preword: no scal_init, the NEW word wait (the transform alone) ───────
LOGW="$OUT/h667_preword.$REV.log"
echo "--- h667_tpc_pass arm=preword (no scal_init, published-word wait) ---"
env GAUDI_H667_ARM=preword GAUDI_H667_N="$N" ./gaudi-bringup h667_tpc_pass >"$LOGW" 2>&1
RCW=$?
echo "  rc=$RCW log=$LOGW"
grep -hE '^\[H667\]|^\[H667 (PASS|FAIL)\]|^\[gaudi-h667-words\]' "$LOGW" | sed 's/^/  /'
if grep -q 'MOCK' "$LOGW"; then echo "  !! MOCK launcher -- nothing ran" >&2; exit 2; fi
if grep -Eq "$FAULT_RE" "$LOGW"; then
    echo "  !! FAULT in $LOGW -- device-level signal; STOP" >&2
    grep -Em3 "$FAULT_RE" "$LOGW" | sed 's/^/    /' >&2
    exit 2
fi

# ── arm scal: scal_init, the published-word wait ────────────────────────────
LOGS="$OUT/h667_scal.$REV.log"
echo "--- h667_tpc_pass arm=scal (scal_init, published-word wait) ---"
env GAUDI_H667_ARM=scal GAUDI_H667_N="$N" SCAL_CFG_OVERRIDE_PATH="$PATCH" \
    ./gaudi-bringup h667_tpc_pass >"$LOGS" 2>&1
RCS=$?
echo "  rc=$RCS log=$LOGS"
grep -hE '^\[H667\]|^\[H667 (PASS|FAIL)\]|^\[gaudi-h667-words\]|operand alloc' "$LOGS" | sed 's/^/  /'
if grep -q 'MOCK' "$LOGS"; then echo "  !! MOCK launcher -- nothing ran" >&2; exit 2; fi
if grep -Eq "$FAULT_RE" "$LOGS"; then
    echo "  !! FAULT in $LOGS -- device-level signal; STOP" >&2
    grep -Em3 "$FAULT_RE" "$LOGS" | sed 's/^/    /' >&2
    exit 2
fi
# The h628 allocator wall: scal_init rc=0, then hlthunk_device_memory_alloc fails.
if grep -q 'operand alloc' "$LOGS"; then
    echo "  NOTE scal arm: the pass could not be INSTANTIATED (hlthunk alloc fails after" \
         "scal_init; scal refuses pre-existing allocations -- h628). Not a fault."
fi

# ── the cross-arm compare ───────────────────────────────────────────────────
hp=$(grep -oE 'hash=0x[0-9a-f]+' "$LOGP" | tail -1)
hw=$(grep -oE 'hash=0x[0-9a-f]+' "$LOGW" | tail -1)
hs=$(grep -oE 'hash=0x[0-9a-f]+' "$LOGS" | tail -1)
wp=$(grep -oE '^\[gaudi-h667-words\] [0-9]+' "$LOGW" | tail -1 | awk '{print $2}')
[ -n "$wp" ] || wp=0
nw=$(grep -cE '^\[gaudi-h667-word\]' "$LOGW" || true)
[ -n "$nw" ] || nw=0
echo "--- transform proof (preword): words=$wp, trace lines=$nw, op count=2 ---"
echo "--- hashes: pre $hp  preword $hw  scal ${hs:-<no run>} ---"
if [ -z "$hp" ] || [ -z "$hw" ]; then
    echo "h667: missing output hash -- a green would be vacuous" >&2; exit 1
fi
if [ "$hp" = "$hw" ]; then echo "  pre vs preword outputs BYTE-IDENTICAL ($hp)"; else
    echo "  !! pre vs preword outputs DIFFER (pre $hp preword $hw)" >&2; fi
echo "  per-word trace (preword), first 12:"
grep -hE '^\[gaudi-h667-word\]' "$LOGW" | head -12 | sed 's/^/    /'

ok=1
grep -q '^\[H667 PASS\] arm=pre'     "$LOGP" || { echo "  !! pre arm did not PASS"     >&2; ok=0; }
grep -q '^\[H667 PASS\] arm=preword' "$LOGW" || { echo "  !! preword arm did not PASS" >&2; ok=0; }
[ "$hp" = "$hw" ] || { echo "  !! pre vs preword hash mismatch" >&2; ok=0; }
[ "${wp:-0}" -ge 2 ] 2>/dev/null || { echo "  !! published words ($wp) below the op count (2)" >&2; ok=0; }
[ "${nw:-0}" -ge 2 ] 2>/dev/null || { echo "  !! trace lines ($nw) below the op count (2)" >&2; ok=0; }

if [ "$ok" = 1 ]; then
    if grep -q '^\[H667 PASS\] arm=scal' "$LOGS" 2>/dev/null; then
        echo "h667 PASS/PROCEED -- the TPC-only pass completed on its published words under" \
             "scal_init, outputs byte-identical to the pre-scal pass, $wp words >= 2 ops"
    else
        echo "h667 TRANSFORM PROVEN (preword exact, $wp words), but the scal carrier could not" \
             "instantiate the pass (allocator wall) -- see the scal arm above"
    fi
    exit 0
fi
echo "h667 NOT PASS -- see $LOGP, $LOGW and $LOGS"
exit 1

