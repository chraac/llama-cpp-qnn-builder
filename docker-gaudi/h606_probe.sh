#!/bin/bash
# h606 -- the MME delivery gate. CENSUS-ARM DESIGN; NOT run this session
# (card-free gate: this file encodes the h607 ladder, it does not execute it).
#
# DECISION (h606): the "accepted, never executed" submit is a HOST CB/credit
# problem, not the FW fetch/completion mechanism. Evidence: the engine register
# that the CB itself writes -- MME_CMD (0xB004) -- reads back a three-valued
# delivery ladder {0x0000 never fetched | 0x03FF CB packets ran, engine not
# started | 0x83FF executed} (h505 legend + 11.104.1). h597 sees 0x0000, and
# 11.104.1 E1 sees 0x83FF on the SAME engine with a different host launch
# program. PROCEED with MME_CMD @ 0xB004 as the named register.
#
# THE ONE REGISTER: MME_CMD 0xB004 (host-readable via gaudi_cfg_read; the CB
# WREG_32-writes mme_cmd_val=0x3FF to it, the engine sets bit15=0x8000 on start).
#   arm A census   -> CP_CUR_INST_LO_4 0xA38C (moves iff the QMAN CP fetched)
#   arm B sched    -> MME_CMD 0xB004      (0x03FF/0x83FF iff a serviced path ran)
#   arm C ssc      -> MME_CMD bit15        (0x03FF <-> 0x83FF across the chunk bit)
#   arm D shape    -> CQ_TSZ 0xA1B0 + CQ_PTR 0xA1C4 + MME_CMD 0xB004
#
# BRANCH SEPARATION (H = host CB/credit, recoverable; F = FW fetch/completion,
# closed): A prints FLAT under both (it localizes "never fetched" vs "fetched,
# not started"; it is the item-0 census, NOT an H/F discriminator). B and D ARE
# the discriminators: H predicts 0xB004 leaves 0x0000; F predicts it stays 0x0000
# with C at the NaN sentinel. C only bites after A/B stop at 0x03FF.
#
# ARMS B/C/D each need ONE dev edit (reported to the orchestrator, NOT made at
# h606): the seam hardcodes the stream-31 transport, ssc=1, and the 1-base/
# 1-dispatch/no-fence launch program. Until those edits land this script REFUSES
# to run B/C/D rather than silently fall back to stream-31 (a restatement that
# would print the same readout under both branches -- the plan's Item 2 trap).
#
# IDENTITY: build_gaudi/build_rev.txt names the rev; one container, one process
# at a time. Any device fault is recorded verbatim and the arm STOPS.
# Usage: ./h606_probe.sh census | sched | ssc | shape | all
set -u

[ -d /mnt/build_gaudi ] || { echo "h606: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
echo "h606 rev=$REV out=$OUT arm=${1:-}"

FAULT_RE='tpc_hbw_rresp_err|not completed|reset|AXI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed'
attest() { grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || { echo "  !! no device attestation ($1)" >&2; return 1; }
           grep -q '\[gaudi-device\] MOCK launcher' "$1" && { echo "  !! MOCK launcher ($1)" >&2; return 1; }; return 0; }
fault_gate() { grep -Eq "$FAULT_RE" "$1" && { echo "  !! FAULT in $1" >&2; grep -Em3 "$FAULT_RE" "$1" >&2; return 1; }
               [ "${2:-1}" -eq 0 ] || { echo "  !! rc=$2" >&2; return 1; }; return 0; }

# ---- ARM A: the item-0 census (runnable today, no build) -------------------
# Non-executed MME ECB submit with the MME-QMAN witness sampler on (h244):
# mme_hello_mul arm 2 is the same MME QMAN + ECB delivery that does not execute.
# PREDICTED (both branches): every 0xA1B0..0xA3A0 register FLAT 0->0 and
# MME_CMD 0x0000 -> 0x0000. If 0xA38C MOVES while MME_CMD stays 0, the CB was
# fetched and the failure is engine-start (F); if flat, never fetched (H).
# Then mme_mulmat map gives the seam's own MME_CTRL/CMD/desc0/C witness.
arm_census() {
    local log="$OUT/h606_census_qman.$REV.log"
    echo "--- ARM A: MME-QMAN CP/CQ census around a non-executed MME submit ---"
    env GAUDI_MME_ARM=2 GAUDI_MME_SCAN=1 ./gaudi-bringup mme_hello_mul >"$log" 2>&1
    local rc=$?; echo "  rc=$rc log=$log"
    grep -E '\[MME QMAN\]|\[MME WIT\]|MME_CTRL|MME_CMD' "$log" | sed 's/^/  /'
    attest "$log" && fault_gate "$log" "$rc" || return 1
    local slog="$OUT/h606_census_seam.$REV.log"
    env GAUDI_MMEMAT_ARM=map ./gaudi-bringup mme_mulmat >"$slog" 2>&1
    local src=$?; echo "  seam rc=$src log=$slog"
    grep -E 'MME_CTRL|MME_CMD|desc0|coverage|seam' "$slog" | sed 's/^/  /' | head -12
    attest "$slog" && fault_gate "$slog" "$src"
}

need_edit() { # $1 arm, $2 exact change
    echo "  ARM $1 needs a dev edit (not made at h606; report to h607):" >&2
    echo "    $2" >&2
}

# ---- ARM B: submit path stream-31 -> sched-arc (one variable) --------------
# Writable register that must move: MME_CMD 0xB004. PREDICTED H: 0x0000 ->
# 0x03FF then 0x83FF, engine-0 half of C fills; F: 0x0000, C still sentinel.
# DEV EDIT needed: gaudi_dispatch_ecb_raw (gaudi-scal-stream.cpp) always
# calls dispatch_ecb_stream. Add a GGML_GAUDI_MME_TRANSPORT=sched branch that
# calls gaudi_sched_arc_dispatch_ecb(fd, raw.cb_dev_va, raw.cb_bytes, raw.qid)
# -- the h274-h276 CP-reaching path -- for the MME qid. (Shipped in
# 9105fd170; arm B ran at 6f0ba199a and is NEGATIVE: CMD stays 0.)
arm_sched() {
    need_edit B "gaudi_dispatch_ecb_raw: honour GGML_GAUDI_MME_TRANSPORT=sched (call gaudi_sched_arc_dispatch_ecb)"
    return 3
}

# ---- ARM C: the chunk bit (one variable) -----------------------------------
# Writable register: MME_CMD bit15 (0x03FF <-> 0x83FF). PREDICTED H: toggling
# single_static_chunk 1<->0 moves the pair; F: stuck <= 0x03FF. Only bites after
# A/B stop at 0x03FF (per 11.104.1 arm-D vs E1).
# DEV EDIT needed: plan_fp16_abt_pair hardcodes single_static_chunk=1
# (gaudi-mme-desc.cpp:241). Forward a GGML_GAUDI_MME_SSC knob into it.
arm_ssc() {
    need_edit C "gaudi-mme-desc.cpp:241: forward GGML_GAUDI_MME_SSC into plan.single_static_chunk"
    return 3
}

# ---- ARM D: launch-program shape (one variable) ----------------------------
# Writable register: CQ_TSZ 0xA1B0 + CQ_PTR 0xA1C4 (the CG/CQ completion) and
# MME_CMD 0xB004. PREDICTED H: CQ advances to the target and 0xB004 moves;
# F: CQ flat, 0xB004 = 0x0000. This is h317's named next variable: production
# carries 4 bases / 2 groups / a 4-group dispatch barrier / two dispatches +
# FENCE_INC + trailing release; the raw form carries 1 base / 1 dispatch /
# no fence (gaudi-ecb-list.cpp:305-329).
# DEV EDIT needed: thread a production/fence flag through gaudi_raw_dispatch ->
# dispatch_ecb_stream -> launch.production (bits builder already exist at
# gaudi-ecb-list.cpp:236-299).
arm_shape() {
    need_edit D "gaudi-scal-stream.cpp dispatch_ecb_stream: set launch.production (4-base/2-dispatch) + FENCE_INC/trailing release"
    return 3
}

case "${1:-}" in
    census) arm_census ;;
    sched)  arm_sched  ;;
    ssc)    arm_ssc    ;;
    shape)  arm_shape  ;;
    all)    arm_census || true; arm_sched; arm_ssc; arm_shape ;;
    *) echo "usage: $0 census | sched | ssc | shape | all" >&2; exit 2 ;;
esac
