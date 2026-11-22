#!/bin/bash
# h738 -- the allocator move, MODEL-FREE smoke: with the seam ON, every one of
# the five device-DRAM site groups allocates from a scal pool and returns a
# NON-ZERO VA (no h628 wall); with the seam OFF the identical command is inert
# (no [h738] line) and the op still runs.
#
# One small quantized MUL_MAT exercises all five groups in a single pass:
#   src0 = Q4_0 2880x2880, src1 = f32 k=2880, n_tok=32
#   (the test-backend-ops case `type_a=q4_0,type_b=f32,m=2880,n=32,k=2880`,
#    tests/test-backend-ops.cpp:11235). On that one op:
#     operands  the device buffer alloc (ggml-gaudi alloc_buffer)  -> global_hbm
#     elf       the first kernel ELF upload (kernel_loader::upload) -> hbm_shared
#     lut       the first-launch func-LUT arena (stage_func_luts)   -> hbm_shared
#               (func_luts() runs on EVERY launch and stages once; needs
#                tpc_func_lut.bin in the kernel dir or it returns before alloc)
#     scratch   the Q4_0 activation-quantize scratch()             -> global_hbm
#     repack    gaudi_q4_0_repack's arena chunk (repack_alloc_device) -> global_hbm
#     mailbox,one  ensure_batch() (batch ON by default; GGML_GAUDI_BATCH=1) -> hbm_shared
#
# The shim prints ONE line per successful seam-ON allocation:
#   [h738] scal alloc site=<tag> pool=<pool> size=<n> va=0x<hex>
# Gate (seam ON): all seven tags present with a NON-ZERO VA, no fault, op OK.
# Gate (seam OFF): the identical command prints NO [h738] line and runs OK.
#
# IDENTITY: build_gaudi/build_rev.txt names the dev rev. A MOCK line voids the
# arm. A device fault (read from dmesg, not this log) ends the slot.
# Copy this into build_gaudi/ before running (a docker-gaudi/ script is NOT
# shipped by run_device.sh -- h347).
# Usage: ./h738_smoke.sh
set -u
[ -d /mnt/build_gaudi ] || { echo "h738: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
[ -x ./test-backend-ops ] || { echo "h738: ./test-backend-ops not built in /mnt/build_gaudi" >&2; exit 1; }
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
echo "h738 rev=$REV out=$OUT"

FAULT_RE='tpc_hbw_rresp_err|not completed|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI'
OPS="${H738_OPS:-MUL_MAT}"
PARAMS="${H738_PARAMS-type_a=q4_0,type_b=f32,m=2880,n=32,k=2880}"  # H738_PARAMS= (empty) is honoured   # small Q4_0 weight x f32
# Arm overrides (h738 diagnosis, b146c834d): the Q4_0 arm aborts at the repack
# read-back copy (copy_d2h) BEFORE any dispatch, so it reaches only `operands`.
# A non-quantized op dispatches despite the failing set_tensor copies and so
# reaches elf/lut/mailbox/one:
#   H738_OPS=ADD H738_PARAMS='' ./h738_smoke.sh on
# (scratch and repack stay unreachable until the h2d/d2h copy path retires).
SITES='operands scratch repack elf lut mailbox one'

check_sites() { # $1=log  $2=require(1 seam-ON)/forbid(0 seam-OFF)
    local log="$1" require="$2"
    local lines; lines="$(grep -E '^\[h738\] scal alloc' "$log" || true)"
    if [ "$require" -eq 0 ]; then
        if [ -z "$lines" ]; then echo "    OFF control: no [h738] lines -> seam inert"; return 0; fi
        echo "  !! OFF control printed [h738] lines -- the seam is NOT inert:" >&2
        echo "$lines" | sed 's/^/    /' >&2; return 1
    fi
    local bad=0 s l
    for s in $SITES; do
        l="$(grep -E "site=$s " <<<"$lines" | head -1)"
        if [ -z "$l" ]; then echo "  !! site=$s: NO allocation line (site not exercised on this op?)" >&2; bad=1; continue; fi
        echo "    $l"
        if ! grep -Eq "site=$s .*va=0x0*[1-9a-f]" <<<"$l"; then
            echo "  !! site=$s: VA is zero (the h628 wall)" >&2; bad=1
        fi
    done
    return $bad
}

ARM="${1:-both}"   # on | off | both. One arm per container: a seam-ON process
                   # exits with the device in scal debug mode and the NEXT open
                   # in the same container can fail (fd=-1 -> MOCK).

run_arm() { # $1=name  $2=seam value  $3=require(1/0)
    local name="$1" seam="$2" require="$3"
    local log="$OUT/h738_${name}.${REV}.log"
    echo "--- h738 arm=$name GGML_GAUDI_SCAL_OPERANDS=$seam ---"
    env GGML_GAUDI_SCAL_OPERANDS="$seam" GGML_GAUDI_BATCH=1 \
        ./test-backend-ops test -o "$OPS" -p "$PARAMS" -b GAUDI0 >"$log" 2>&1
    local rc=$?
    echo "  rc=$rc log=$log"
    grep -E 'MUL_MAT\(type_a=q4_0|backends passed|^OK$|^FAIL$|not supported' "$log" | tail -4 | sed 's/^/    /'
    if grep -q 'MOCK launcher' "$log"; then echo "  !! MOCK -- nothing ran" >&2; return 2; fi
    if grep -Eq "$FAULT_RE" "$log"; then echo "  !! FAULT -- stop (confirm in dmesg)" >&2; grep -Em2 "$FAULT_RE" "$log" >&2; return 2; fi
    if [ "$require" -eq 1 ] && grep -q 'MUL_MAT(type_a=q4_0.*not supported' "$log"; then
        echo "  !! the Q4_0 MUL_MAT was NOT claimed -- it never ran; widen PARAMS (sites not exercised)" >&2
        return 1
    fi
    [ "$rc" -eq 0 ] || { echo "  !! test-backend-ops rc=$rc (see log)" >&2; return 1; }
    check_sites "$log" "$require" || return 1
    echo "  => arm $name OK"
    return 0
}

rc_on=0; rc_off=0
# The control FIRST: a seam-ON process can wedge the device for the next open.
if [ "$ARM" = both ] || [ "$ARM" = off ]; then
    run_arm off 0 0; rc_off=$?
    [ "$rc_off" -eq 2 ] && { echo "h738: seam-OFF fault/mock -- stop"; exit 2; }
fi
if [ "$ARM" = both ] || [ "$ARM" = on ]; then
    run_arm on  1 1; rc_on=$?
    [ "$rc_on" -eq 2 ] && { echo "h738: seam-ON fault/mock -- stop"; exit 2; }
fi

# The named artifact: one transcript with both arms (each arm keeps its own
# log too, for attestation).
COMBINED="$OUT/h738_smoke.${REV}.log"
{
    echo "== h738 seam-ON ($OUT/h738_on.${REV}.log) ==";  cat "$OUT/h738_on.${REV}.log"  2>/dev/null
    echo "== h738 seam-OFF control ($OUT/h738_off.${REV}.log) =="; cat "$OUT/h738_off.${REV}.log" 2>/dev/null
} >"$COMBINED"
echo "combined log: $COMBINED"

echo "== h738 verdict (arm=$ARM): seam-ON=$rc_on seam-OFF=$rc_off (0=ok) =="
if [ "$ARM" != both ]; then
    if [ "$ARM" = off ] && [ "$rc_off" -eq 0 ]; then
        echo "h738: arm $ARM OK in isolation (the other arm needs its own container)"
        exit 0
    fi
    [ "$rc_on" -eq 0 ] && [ "$rc_off" -eq 0 ] && exit 0
    echo "h738: arm $ARM did NOT pass -- see the named site"
    exit 1
fi
if [ "$rc_on" -eq 0 ] && [ "$rc_off" -eq 0 ]; then
    echo "h738: MOVED -- all five site groups allocated from scal pools, OFF control inert"
    exit 0
fi
echo "h738: did NOT move -- see the named site (CLOSE iff a site returns 0)"
exit 1
