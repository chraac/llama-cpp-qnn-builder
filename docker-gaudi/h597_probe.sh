#!/bin/bash
# h597 -- the backend MME seam's first GEMM on the card: correctness, completion,
# wall. Model-free: the rung owns fp16 A/B/C and calls the seam
# (mme_submit_fp16_abt: generator `abt` pair -> bound operands -> two 768-B
# QMAN CBs -> the two-chunk ssc=1 carrier -> wait on the descriptor's SOB).
#
# WHAT THIS SETTLES
#   Item 1: is C correct, complete (M*N), with an identity row AND column map?
#   Item 2: does the engine signal (the SOB moves) or does it stall?
#   the rate: wall at 512x5120x5120 against 123.0 us / 218.2 TFLOPS (h565).
#
# The map arm is the map proof: A[i][i]=1 and B[j][k] = bit k of j, so every
# C[i][j] is exact in fp16 and a permuted/half-read map cannot pass.
# The eng0 arm (GGML_GAUDI_MME_ENG1=0) is the both-engines control: it must
# cover exactly half.
#
# IDENTITY: build_gaudi/build_rev.txt names the dev rev; the tree was dirty at
# the h597 edits (see the record). One container, one process at a time.
# A MOCK line or a missing attestation voids the arm. Any device fault is
# recorded verbatim and the arm STOPS (0 faults budgeted).
# Usage: ./h597_probe.sh map | num | eng0 | gate
set -u

[ -d /mnt/build_gaudi ] || { echo "h597: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
echo "h597 rev=$REV out=$OUT arm=${1:-}"

FAULT_RE='tpc_hbw_rresp_err|not completed|reset|AXI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed'

attest() { # $1 = log
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || {
        echo "  !! NO DEVICE ATTESTATION -- not a Gaudi2 run ($1)" >&2; return 1; }
    if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
        echo "  !! MOCK LAUNCHER -- nothing was computed ($1)" >&2; return 1
    fi
    grep -m1 '\[gaudi-device\] hlthunk launcher: card' "$1" | sed 's/^/  /'
    return 0
}

fault_gate() { # $1 = log, $2 = rc
    if grep -Eq "$FAULT_RE" "$1"; then
        echo "  !! FAULT in $1:" >&2; grep -Em3 "$FAULT_RE" "$1" | sed 's/^/    /' >&2
        return 1
    fi
    [ "${2:-1}" -eq 0 ] || { echo "  !! rc=$2" >&2; return 1; }
    return 0
}

arm_mulmat() { # $1 = arm name, rest = env assignments
    local arm="$1"; shift
    local log="$OUT/h597_mme_$arm.$REV.log"
    echo "--- mme_mulmat arm=$arm ---"
    env GAUDI_MMEMAT_ARM="$arm" "$@" ./gaudi-bringup mme_mulmat >"$log" 2>&1
    local rc=$?
    echo "  rc=$rc log=$log"
    grep -E '^\[MMEMAT|mme-mulmat seam|^\[gaudi-device\]' "$log" | sed 's/^/  /' | head -20
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return 1
    grep -qE '^\[MMEMAT PASS\]' "$log" || { echo "  !! the rung did not print PASS" >&2; return 1; }
    echo "[h597 $arm] OK"
}

arm_gate() {
    local log="$OUT/h597_gate_mulmat.$REV.log"
    echo "--- MUL_MAT regression (the standing gate) ---"
    ./test-backend-ops test -o MUL_MAT -b GAUDI0 >"$log" 2>&1
    local rc=$?
    echo "  rc=$rc log=$log"
    grep -E 'MUL_MAT.*(OK|FAIL)|Tests|backends' "$log" | tail -6 | sed 's/^/  /'
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return 1
    echo "[h597 gate] OK"
}

case "${1:-}" in
    map)  arm_mulmat map  ;;
    num)  arm_mulmat num  ;;
    eng0) arm_mulmat eng0 GGML_GAUDI_MME_ENG1=0 ;;
    # h626 arm S: the SAME CB and program, registered on an *instantiated* scal
    # stream instead of CCB_DEFAULT_STREAM_ID=31. One variable; stream 31 stays
    # the default, so `map` above is this arm's control.
    stream) arm_mulmat "s${2:-2}" GGML_GAUDI_MME_STREAM="${2:-2}" ;;
    # h626 arm F: load the scheduler FW in this process first (GAUDI_MMEMAT_SCAL),
    # so the CB has a consumer at all. Optional second arg = the scal stream id.
    # Steps 0x0f = halt + SM + sched + sched-hb only: the scheduler is what stages
    # a CCB, and the later steps (nop/engine/activate) are what OOM-killed the
    # first attempt in this container.
    scal)   arm_mulmat scal GAUDI_MMEMAT_SCAL=1 GAUDI_MMEMAT_M=16 GAUDI_MMEMAT_K=16 GAUDI_FW_STEPS=0x0f ;;
    scalstream) arm_mulmat "scal_s${2:-2}" GAUDI_MMEMAT_SCAL=1 GGML_GAUDI_MME_STREAM="${2:-2}" ;;
    gate) arm_gate ;;
    # slot 2: the attribution arm. The map submit (now with the MME_CTRL/CMD
    # witness printed after the wait) plus the standing MUL_MAT regression.
    witness)
        arm_mulmat map || echo "  (map arm did not pass -- the witness above is the datum)" >&2
        arm_gate
        ;;
    *) echo "usage: $0 map | num | eng0 | gate | witness" >&2; exit 2 ;;
esac
