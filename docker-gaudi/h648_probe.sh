#!/bin/bash
# h648 -- does a FIXED global_hbm size dissolve the hlthunk/scal allocation
# exclusion, and can the MME read hlthunk memory?
#
# h628 item 0 measured the exclusion cleanly: a live hlthunk allocation before
# scal_init => scal_init rc -5; scal_init first => every later hlthunk alloc
# returns VA 0. It ran under scal_patch_256.json, where `global_hbm` has size 0
# ("use all the HBM not used by other pools", default.json:18-22) and
# scal_init_gaudi2.cpp:287-290 sets that pool to dram_size - totalMem - 4KiB.
#
# The hypothesis this run decides: give `global_hbm` a FIXED size (512 MB) and
# scal_init on the launcher's fd; then the backend's OWN hlthunk allocations
# succeed, and the working MME carrier computes with A/B/C in hlthunk memory
# (the MME translates 64-bit device VAs under the fd's ASID).
#
# ONE arm, model-free. scal_init first (step 2), then A/B/C via the backend's
# hlthunk alloc+map pair (step 3), then the proven 512x256x256 carrier with only
# where A/B/C come from swapped (GAUDI_H648_OPS=hlthunk). The CB, recipe image,
# launch and pdma_rx0 read-back are untouched.
#
#   PASS: scal_init rc 0, every operand VA non-zero, NMSE <= 1e-6,
#         MME_CMD 0x83ff, A round-trip 262144/262144.
#
# If scal_init refuses at 512 MB, ONE retry at 1024 MB (the brief's single
# fallback), then STOP -- no size sweep. Any DEVICE FAULT ends the lane: report
# what was decoded and exit. No ARC0 DCCM block read (the rung makes none).
#
# Usage: ./h648_probe.sh
set -u

[ -d /mnt/build_gaudi ] || { echo "h648: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
echo "h648 rev=$REV out=$OUT"

# A fault stops the lane. A clean API refusal (scal_init rc != 0, VA 0) is NOT a
# fault and must not match. Same set as h637.
FAULT_RE='tpc_hbw_rresp_err|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err|not completed'

# The merge patch is a FULL pool array: scal's override loader applies
# `json.merge_patch()` (scal_init.cpp:807), and RFC 7386 REPLACES arrays, so a
# patch carrying only global_hbm would drop host_shared/hbm_shared/hbm_binary.
# host_shared/hbm_shared/binary keep default.json's values; only global_hbm moves.
gen_patch() { # $1 = size in MB -> path
    cat >"$1" <<EOF
{
  "gaudi2": {
    "memory": {
      "control_cores_memory_pools": [
        { "name": "global_hbm",  "size": $2, "type": "HBM",  "region_base": 0 },
        { "name": "host_shared", "size": 128, "type": "HOST", "region_base": 9, "fill_region": true },
        { "name": "hbm_shared",  "size": 128, "type": "HBM",  "region_base": 5 },
        { "name": "hbm_binary",  "size": 32,  "type": "HBM",  "region_base": 0 }
      ]
    }
  }
}
EOF
}

run_arm() { # $1 = global_hbm MB, $2 = tag
    local mb="$1" tag="$2"
    local patchdir="/tmp/h648"
    local patch="$patchdir/scal_patch_h648_${mb}m.json"
    local log="$OUT/h648_${tag}.$REV.log"
    mkdir -p "$patchdir" || exit 1
    gen_patch "$patch" "$mb"
    echo "--- gaudi-bringup mme_scal_carrier (global_hbm=${mb}MB, ops=hlthunk) ---"
    # Run from the patch dir so SCAL_DUMP_JSON's CWD-relative scal_merged_conf.json
    # lands somewhere writable; the binary is absolute and libscal resolves through
    # LD_LIBRARY_PATH=/mnt/build_gaudi (the compose env), not the CWD.
    ( cd "$patchdir" && \
      env SCAL_CFG_OVERRIDE_PATH="$patch" SCAL_DUMP_JSON=1 \
          GAUDI_H648_OPS=hlthunk \
          GAUDI_MMEMAT_M=512 GAUDI_MMEMAT_N=256 GAUDI_MMEMAT_K=256 \
          /mnt/build_gaudi/gaudi-bringup mme_scal_carrier ) >"$log" 2>&1
    local rc=$?
    echo "  rc=$rc log=$log"

    # the resolved config, to prove the size took (scal dumps it to CWD)
    if [ -f "$patchdir/scal_merged_conf.json" ]; then
        cp "$patchdir/scal_merged_conf.json" "$OUT/h648_resolved_${tag}.$REV.json" 2>/dev/null || true
        echo "  resolved global_hbm: $(python3 -c 'import json,sys;d=json.load(open(sys.argv[1]));\
p=[x for x in d["gaudi2"]["memory"]["control_cores_memory_pools"] if x["name"]=="global_hbm"][0];\
print("size=%s MB type=%s region_base=%s"%(p["size"],p["type"],p["region_base"]))' \
            "$patchdir/scal_merged_conf.json" 2>/dev/null || echo '(parse failed)')"
    else
        echo "  (no resolved dump at $patchdir/scal_merged_conf.json)"
    fi

    echo "  --- decoded ---"
    grep -E '^\[MCARR\] (scal_init|h648 operands|region dev|NMSE|C [0-9]|A round-trip|witness after)' "$log" | sed 's/^/  /'
    grep -E '^\[MCARR (PASS|FAIL)\]' "$log" | sed 's/^/  /'

    if grep -Eq "$FAULT_RE" "$log"; then
        echo "  !! FAULT in $log -- device-level signal; STOP (report and exit)" >&2
        grep -Em3 "$FAULT_RE" "$log" | sed 's/^/    /' >&2
        return 2
    fi
    if grep -q 'MOCK' "$log"; then echo "  !! MOCK launcher -- nothing ran" >&2; return 2; fi
    return "$rc"
}

# PASS decoder: read the numbers the brief gates on.
verdict() { # $1 = tag
    local log="$OUT/h648_$1.$REV.log"
    local init va nmse cmd art pass=1
    init=$(grep -m1 '^\[MCARR\] scal_init rc=' "$log" | sed 's/.*rc=\(-*[0-9]*\).*/\1/')
    va=$(grep -m1 '^\[MCARR\] h648 operands:' "$log" | sed 's/.* VA \(0x[0-9a-f]*\).*/\1/')
    nmse=$(grep -m1 '^\[MCARR\] NMSE' "$log" | sed 's/.*NMSE \([^ ]*\).*/\1/')
    cmd=$(grep -m1 'witness after:' "$log" | sed 's/.*MME_CMD=\(0x[0-9a-fA-F]*\).*/\1/')
    art=$(grep -m1 '^\[MCARR\] A round-trip:' "$log" | sed 's/.*round-trip: \([0-9]*\/[0-9]*\).*/\1/')

    echo "h648 RESULT ($1): scal_init_rc=${init:-?} operand_va=${va:-?} NMSE=${nmse:-?} MME_CMD=${cmd:-?} A_round_trip=${art:-?}"
    [ "${init:-x}" = "0" ] || pass=0
    case "${va:-0x0}" in 0x0|0x|'') pass=0 ;; esac
    if [ -n "${nmse:-}" ] && ! awk -v n="$nmse" 'BEGIN{exit !(n+0 <= 1e-6)}'; then pass=0; fi
    [ "${cmd:-}" = "0x000083ff" ] || pass=0
    [ "${art:-}" = "262144/262144" ] || pass=0
    if [ "$pass" -eq 1 ]; then
        echo "h648 PASS -- the exclusion dissolved; the MME reads hlthunk memory"
        return 0
    fi
    echo "h648 NOT PASS -- see the table above (a VA 0 is the finding: the exclusion is not just pool size)"
    return 1
}

run_arm 512 a512
r=$?
if [ "$r" -eq 2 ]; then exit 2; fi

# scal_init refused at 512 MB? ONE retry at 1024 MB, then stop.
if ! grep -q '^\[MCARR\] scal_init rc=0' "$OUT/h648_a512.$REV.log" 2>/dev/null; then
    echo "--- scal_init refused at 512 MB; ONE retry at 1024 MB ---"
    run_arm 1024 a1024
    r=$?
    if [ "$r" -eq 2 ]; then exit 2; fi
    verdict a1024; vr=$?
    echo "h648 DONE (1024 MB fallback, verdict rc=$vr)"
    exit "$vr"
fi

verdict a512
vr=$?
echo "h648 DONE (512 MB, verdict rc=$vr)"
exit "$vr"
