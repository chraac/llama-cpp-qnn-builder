#!/bin/bash
# h627 -- the carrier port: the generator's `abt` GEMM carried the way the only
# MME program that ever retired is carried (§11.104.1 / h402_c_fp16_probe.c).
#
#   scal_init on the rung's own fd -> operands + image in scal's hbm_shared
#   pools -> PDMA staging with signal_to_cg on compute0 -> the 80-B E1 program
#   on scal's compute0 ring -> scal_completion_group_wait.
#
# WHAT THIS SETTLES
#   R1  does MME_CMD (+0xB004) leave 0?          (the h505 ladder's first rung)
#   R2  is C exact against the host reference?   (the GEMM the generator emits)
#   and, before either: are the four descriptor base dwords NON-ZERO in the CB
#   that actually reached the device (§11.120's discriminator -- a zero here
#   means the operand patch did not land and no launch is made).
#
# IDENTITY: build_gaudi/build_rev.txt names the dev rev. One container, one
# process at a time; no launcher is used, so the attestation is the rung's own
# scal_init rc=0 + its witness lines. Any device fault STOPS the arm.
# Budget: 0 resets (two were spent on 2026-11-20).
# Usage: ./h627_probe.sh small | num | run
set -u

[ -d /mnt/build_gaudi ] || { echo "h627: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
echo "h627 rev=$REV out=$OUT arm=${1:-}"

FAULT_RE='tpc_hbw_rresp_err|not completed|reset|AXI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault'

# §11.112: the shipped scal config caps hbm_shared at 128 MB (~32-64 MiB usable
# per allocation). The default arm needs more; the patch is versioned in the
# builder repo as docker-gaudi/scal_patch_256.json and staged next to this file.
PATCH="${H627_SCAL_PATCH:-/mnt/build_gaudi/scal_patch_256.json}"
if [ ! -f "$PATCH" ]; then
    echo "h627: $PATCH missing -- stage docker-gaudi/scal_patch_256.json into build_gaudi/" >&2
    exit 1
fi
export SCAL_CFG_OVERRIDE_PATH="$PATCH"

attest() { # $1 = log
    if grep -q 'MOCK' "$1"; then
        echo "  !! MOCK LAUNCHER -- nothing was computed ($1)" >&2; return 1
    fi
    grep -q '^\[MCARR\] scal_init rc=0' "$1" || {
        echo "  !! no scal_init rc=0 -- the FW is not up, this is not an MME run ($1)" >&2; return 1; }
    grep -m1 '^\[MCARR\] scal_init rc=0' "$1" | sed 's/^/  /'
    return 0
}

fault_gate() { # $1 = log
    if grep -Eq "$FAULT_RE" "$1"; then
        echo "  !! FAULT in $1:" >&2; grep -Em3 "$FAULT_RE" "$1" | sed 's/^/    /' >&2
        echo "  !! kernel log (journalctl -k) is the authority -- read it before anything else" >&2
        return 1
    fi
    return 0
}

run_arm() { # $1 = name, rest = env assignments
    local arm="$1"; shift
    local log="$OUT/h627_mcarr_$arm.$REV.log"
    echo "--- mme_scal_carrier arm=$arm (SCAL_CFG_OVERRIDE_PATH=$PATCH) ---"
    env "$@" ./gaudi-bringup mme_scal_carrier >"$log" 2>&1
    local rc=$?
    echo "  rc=$rc log=$log"
    grep -E '^\[MCARR|^\[gaudi-device\]' "$log" | sed 's/^/  /' | tail -30
    attest "$log"   || return 1
    fault_gate "$log" || return 1
    # the two pre-registered rungs, read off the log (not inferred)
    echo "  R1 MME_CMD: $(grep -m1 'witness after:' "$log" | sed 's/.*MME_CMD=\(0x[0-9a-f]*\).*/\1/')"
    echo "  R2 C: $(grep -m1 '^\[MCARR\] C ' "$log" | sed 's/^\[MCARR\] //')"
    grep -q '^\[MCARR PASS\]' "$log" || { echo "  !! the rung did not print PASS" >&2; return 1; }
    return 0
}

case "${1:-run}" in
    # h627.28: PRICING at a shape where one GEMM is not launch overhead --
    # 512x5120x5120 is 26.8 GFLOP, the `num` arm's shape and the one h565 will
    # price. Same carrier, same everything.
    price4) run_arm price4 GAUDI_MCARR_IMAGE=/mnt/build_gaudi/h383_base.bin                          GAUDI_MCARR_OPONE=1 GAUDI_MCARR_RINGPLACE=1 GAUDI_MCARR_REPS=4                          GAUDI_MMEMAT_M=512 GAUDI_MMEMAT_N=5120 GAUDI_MMEMAT_K=5120 ;;
    price8) run_arm price8 GAUDI_MCARR_IMAGE=/mnt/build_gaudi/h383_base.bin                          GAUDI_MCARR_OPONE=1 GAUDI_MCARR_RINGPLACE=1 GAUDI_MCARR_REPS=8                          GAUDI_MMEMAT_M=512 GAUDI_MMEMAT_N=5120 GAUDI_MMEMAT_K=5120 ;;
    price2) run_arm price2 GAUDI_MCARR_IMAGE=/mnt/build_gaudi/h383_base.bin                          GAUDI_MCARR_OPONE=1 GAUDI_MCARR_RINGPLACE=1 GAUDI_MCARR_REPS=2                          GAUDI_MMEMAT_M=512 GAUDI_MMEMAT_N=5120 GAUDI_MMEMAT_K=5120 ;;
    price)  run_arm price GAUDI_MCARR_IMAGE=/mnt/build_gaudi/h383_base.bin                          GAUDI_MCARR_OPONE=1 GAUDI_MCARR_RINGPLACE=1                          GAUDI_MMEMAT_M=512 GAUDI_MMEMAT_N=5120 GAUDI_MMEMAT_K=5120 ;;
    # h627.27: REPEAT LAUNCH -- four dispatches on one alloc unit, one submit.
    # The backend needs a stream that runs many GEMMs, not one per process. The
    # fixture's shape: rep 0 carries the alloc unit and the release barrier, reps
    # 1..3 carry neither (56 B each), and the completion delta is N
    # (h495_sob_probe.c:1567 with_alloc = r == 0; :1963 wait_delta = g_reps).
    adopt15) run_arm adopt15 GAUDI_MCARR_IMAGE=/mnt/build_gaudi/h383_base.bin                          GAUDI_MCARR_OPONE=1 GAUDI_MCARR_RINGPLACE=1 GAUDI_MCARR_REPS=4                          GAUDI_MMEMAT_M=512 GAUDI_MMEMAT_N=256 GAUDI_MMEMAT_K=256 ;;
    # h627.26: adopt9 with the ARC0 DCCM block read at init removed. With
    # scal_destroy, the pdma_rx stream and the settle window all excluded, the
    # only device access this rung makes that the fixture never makes is
    # mme_print_fw_state (a host->device read of the FW's DCCM block, §11.130's
    # native suspect: PCIE_ADDR_DEC_ERR is an INBOUND decode error).
    adopt14) run_arm adopt14 GAUDI_MCARR_IMAGE=/mnt/build_gaudi/h383_base.bin                          GAUDI_MCARR_OPONE=1 GAUDI_MCARR_RINGPLACE=1 GAUDI_MCARR_FWPRINT=0                          GAUDI_MMEMAT_M=512 GAUDI_MMEMAT_N=256 GAUDI_MMEMAT_K=256 ;;
    # h627.25: adopt9 + the probe's one-second settle before teardown. The fixture
    # sleeps 1 s between its verdict and scal_destroy; this rung tears down the
    # instant the last completion lands. The reset survives scal_destroy being
    # skipped, the pdma_rx stream never being registered, and a failed verdict,
    # so the only remaining difference at the end of a run is this window.
    adopt13) run_arm adopt13 GAUDI_MCARR_IMAGE=/mnt/build_gaudi/h383_base.bin                          GAUDI_MCARR_OPONE=1 GAUDI_MCARR_RINGPLACE=1 GAUDI_MCARR_SETTLE_MS=1000                          GAUDI_MMEMAT_M=512 GAUDI_MMEMAT_N=256 GAUDI_MMEMAT_K=256 ;;
    # h627.24: adopt9 with the pdma_rx stream never registered. The fixture
    # control leaves the card clean, so the one device-facing thing this rung
    # does that the fixture never does is register a SECOND scal stream (its own
    # 64 KiB CCB in the scheduler's DCCM). GAUDI_MCARR_NORX=1 skips it and falls
    # back to the block read; the verdict for 512x256x256 is already known, so
    # the only question this arm asks is whether the teardown fault survives.
    adopt12) run_arm adopt12 GAUDI_MCARR_IMAGE=/mnt/build_gaudi/h383_base.bin                          GAUDI_MCARR_OPONE=1 GAUDI_MCARR_RINGPLACE=1 GAUDI_MCARR_NORX=1                          GAUDI_MMEMAT_M=512 GAUDI_MMEMAT_N=256 GAUDI_MMEMAT_K=256 ;;
    # h627.23: adopt9 with scal_destroy SKIPPED. adopt9 passes (NMSE 4.28e-08,
    # A round-trips) and then the card resets -- once per run, ~2 min apart,
    # journalctl -k: PCIE_ADDR_DEC_ERR / "No error cause for H/W event 412". The
    # suspect is scal's teardown, which halts the cores and releases the whole
    # host_shared pool with no stream quiesce (§11.131). One variable.
    adopt11) run_arm adopt11 GAUDI_MCARR_IMAGE=/mnt/build_gaudi/h383_base.bin                          GAUDI_MCARR_OPONE=1 GAUDI_MCARR_RINGPLACE=1 GAUDI_MCARR_NODESTROY=1                          GAUDI_MMEMAT_M=512 GAUDI_MMEMAT_N=256 GAUDI_MMEMAT_K=256 ;;
    # h627.19 repeat + a second geometry: does the pass belong to the shape?
    adopt10) run_arm adopt10 GAUDI_MCARR_IMAGE=/mnt/build_gaudi/h383_base.bin                          GAUDI_MCARR_OPONE=1 GAUDI_MCARR_RINGPLACE=1                          GAUDI_MMEMAT_M=256 GAUDI_MMEMAT_N=128 GAUDI_MMEMAT_K=512 ;;
    # h627.19: adopt8 with the GENERATOR's own CB instead of the hand-built
    # fixture descriptor. adopt8 retired (MME_CMD 0x83ff, C 100% stored) but at
    # NMSE 1.05 -- the h289 fixture convention, exactly as 11.106 recorded. This
    # arm keeps every delivery byte identical and swaps only whose 182 dwords
    # ride in the CB: plan_fp16_abt_pair's, both engines.
    adopt9) run_arm adopt9 GAUDI_MCARR_IMAGE=/mnt/build_gaudi/h383_base.bin                         GAUDI_MCARR_OPONE=1 GAUDI_MCARR_RINGPLACE=1                         GAUDI_MMEMAT_M=512 GAUDI_MMEMAT_N=256 GAUDI_MMEMAT_K=256 ;;
    # h627.18: adopt7 + the static descriptors the probe actually publishes.
    # The carrier file is pristine: size=128 / offset=0x20 in chunk 0, chunk 1
    # all zeros. The probe patches chunk 0 to 768/0x820 and mirrors it into
    # chunk 1 (cpu 1, 0x820+0x400) before publishing. adopt..adopt7 published the
    # pristine values, i.e. told the engine to execute 128 B at recipe+0x20 --
    # which is what the KMD named as "CP error due to undefined OPCODE, qid 16"
    # on adopt7. This arm is otherwise adopt7, byte for byte.
    adopt8) run_arm adopt8 GAUDI_MCARR_IMAGE=/mnt/build_gaudi/h383_base.bin                         GAUDI_MCARR_GOLDEN_CB=/mnt/build_gaudi/fixture_desc.txt                         GAUDI_MCARR_OPONE=1 GAUDI_MCARR_RINGPLACE=1                         GAUDI_MMEMAT_M=512 GAUDI_MMEMAT_N=256 GAUDI_MMEMAT_K=256 ;;
    # h627.17: adopt6 REPAIRED. adopt6's ring-place path rewound nothing: it
    # placed the fixture's 88-B programme at 216..304 and then submitted 384 B,
    # so its last 80 B were untouched ring (zeros = opcode 0) and its PI was 80
    # larger than the fixture's. That arm was therefore not the fixture's
    # submission and its result does not close ring-place packing. This arm is
    # adopt6 with `np`/`off` fixed: 304-B PI, programme at 216, 8-B straddle NOP
    # at 248 -- byte-for-byte the probe's own 304-B programme region, which the
    # §11.106 dump proved equals our E1 programme.
    adopt7) run_arm adopt7 GAUDI_MCARR_IMAGE=/mnt/build_gaudi/h383_base.bin                         GAUDI_MCARR_GOLDEN_CB=/mnt/build_gaudi/fixture_desc.txt                         GAUDI_MCARR_OPONE=1 GAUDI_MCARR_RINGPLACE=1                         GAUDI_MMEMAT_M=512 GAUDI_MMEMAT_N=256 GAUDI_MMEMAT_K=256 ;;
    # h627.16: adopt3 + the fixture's ring-place packing (launch appended at the
    # running offset, padding only where a packet straddles a 256-B window).
    # MIS-BUILT -- see adopt7: it submitted 384 B, not the fixture's 304 B.
    adopt6) run_arm adopt6 GAUDI_MCARR_IMAGE=/mnt/build_gaudi/h383_base.bin                         GAUDI_MCARR_GOLDEN_CB=/mnt/build_gaudi/fixture_desc.txt                         GAUDI_MCARR_OPONE=1 GAUDI_MCARR_RINGPLACE=1                         GAUDI_MMEMAT_M=512 GAUDI_MMEMAT_N=256 GAUDI_MMEMAT_K=256 ;;
    # h627.16: adopt3 + NO DCCM block read (the runtime never maps a DCCM block
    # outside init; our mme_print_fw_state does).
    adopt5) run_arm adopt5 GAUDI_MCARR_IMAGE=/mnt/build_gaudi/h383_base.bin                         GAUDI_MCARR_GOLDEN_CB=/mnt/build_gaudi/fixture_desc.txt                         GAUDI_MCARR_OPONE=1 GAUDI_MCARR_FWPRINT=0                         GAUDI_MMEMAT_M=512 GAUDI_MMEMAT_N=256 GAUDI_MMEMAT_K=256 ;;
    # h627.15: adopt3 + no CCB zeroing (the probes never wipe their ring).
    adopt4) run_arm adopt4 GAUDI_MCARR_IMAGE=/mnt/build_gaudi/h383_base.bin                         GAUDI_MCARR_GOLDEN_CB=/mnt/build_gaudi/fixture_desc.txt                         GAUDI_MCARR_OPONE=1 GAUDI_MCARR_NOMEMSET=1                         GAUDI_MMEMAT_M=512 GAUDI_MMEMAT_N=256 GAUDI_MMEMAT_K=256 ;;
    # h627.14: adopt2 + the fixture's single operands transfer (3 PDMA chunks,
    # 8-B ring pad) -- the last structural difference from the probe that retires.
    adopt3) run_arm adopt3 GAUDI_MCARR_IMAGE=/mnt/build_gaudi/h383_base.bin                         GAUDI_MCARR_GOLDEN_CB=/mnt/build_gaudi/fixture_desc.txt                         GAUDI_MCARR_OPONE=1                         GAUDI_MMEMAT_M=512 GAUDI_MMEMAT_N=256 GAUDI_MMEMAT_K=256 ;;
    # h627.13: the clean adoption -- carrier image (lists included), the fixture's
    # CB, and the E1 launch (TWO recipe bases + release barrier), which the dump
    # proved is byte-identical to the fixture's own launch. No CARVE (that arm
    # published operands over its own image) and no FORM_A (one base resolves the
    # carrier's sched_dma index 2 to 0).
    adopt2) run_arm adopt2 GAUDI_MCARR_IMAGE=/mnt/build_gaudi/h383_base.bin                         GAUDI_MCARR_GOLDEN_CB=/mnt/build_gaudi/fixture_desc.txt                         GAUDI_MMEMAT_M=512 GAUDI_MMEMAT_N=256 GAUDI_MMEMAT_K=256 ;;
    # h627.11 STEP 2: adoption + the probes' operand carve (A +0x2000, B +0x42000,
    # C +0x62000 in ONE buffer, one 0x82000+ transfer) -- the last difference
    # between our rung and the fixture that retires.
    carve) run_arm carve GAUDI_MCARR_IMAGE=/mnt/build_gaudi/h383_base.bin                        GAUDI_MCARR_GOLDEN_CB=/mnt/build_gaudi/fixture_desc.txt                        GAUDI_MCARR_FORM_A=1 GAUDI_MCARR_CARVE=1                        GAUDI_MMEMAT_M=512 GAUDI_MMEMAT_N=256 GAUDI_MMEMAT_K=256 ;;
    # h627.11 STEP 1 of the adoption ladder: the probe's own device-facing state
    # driven by our rung -- carrier image (lists included), fixture CB, form A.
    # Only the two CBs are written by us.
    adopt) run_arm adopt GAUDI_MCARR_IMAGE=/mnt/build_gaudi/h383_base.bin                        GAUDI_MCARR_GOLDEN_CB=/mnt/build_gaudi/fixture_desc.txt                        GAUDI_MCARR_FORM_A=1                        GAUDI_MMEMAT_M=512 GAUDI_MMEMAT_N=256 GAUDI_MMEMAT_K=256 ;;
    # h627.10: FORM A -- the launch the probes actually emit (one recipe base,
    # no release-only barrier, 60 B). Same proven CB, same image, same shape.
    forma) run_arm forma GAUDI_MCARR_FORM_A=1                        GAUDI_MCARR_GOLDEN_CB=/mnt/build_gaudi/fixture_desc.txt                        GAUDI_MMEMAT_M=512 GAUDI_MMEMAT_N=256 GAUDI_MMEMAT_K=256 ;;
    # h627.9: THE ONE-SUBMIT ARM. The fixture that retires submits its PDMA
    # chunks and its launch in ONE scal_stream_submit (304 B, pi=304); this rung
    # submits each chunk separately plus a sixth launch submit. Same CB (proven),
    # same image, same shape -- only the submission shape changes.
    onesub) run_arm onesub GAUDI_MCARR_ONE_SUBMIT=1                         GAUDI_MCARR_GOLDEN_CB=/mnt/build_gaudi/fixture_desc.txt                         GAUDI_MMEMAT_M=512 GAUDI_MMEMAT_N=256 GAUDI_MMEMAT_K=256 ;;
    # h627.8: THE DECISIVE ARM. The h495 E1 control RETIRED on this card at
    # 00:59 (wait rc=0, MME_CMD 0x83ff, C exact) -- so the card is fine and the
    # fixture's own CB is captured. This arm puts that proven descriptor on OUR
    # carrier: GAUDI_MCARR_GOLDEN_CB loads it and binds our four operand VAs.
    # Shape = the fixture's own geometry (M=512 N=256 K=256: A 0x40000, B 0x20000,
    # C 0x40000, C1 = C+0x200), so the descriptor's shape fields are consistent
    # with the buffers. One variable: the CB.
    goldfix) run_arm goldfix GAUDI_MCARR_GOLDEN_CB=/mnt/build_gaudi/fixture_desc.txt                               GAUDI_MMEMAT_M=512 GAUDI_MMEMAT_N=256 GAUDI_MMEMAT_K=256 ;;
    # h627.7: the CB is a PINNED h556 golden descriptor (182 dwords, engine 0's
    # in both chunks) instead of the generator's output, bound exactly as the
    # generated one is. One variable: the CB contents (mme-code-research 11.133).
    # Shape = the golden's own: M=32 N=32 K=64.
    gold)  run_arm gold GAUDI_MCARR_GOLDEN_CB=/mnt/build_gaudi/desc_m32n32k64.txt \
                       GAUDI_MMEMAT_M=32 GAUDI_MMEMAT_N=32 GAUDI_MMEMAT_K=64 ;;
    # h627.6: the first arm at a shape inside the probe's own validated domain
    # (dimW/dimK >= 32, multiples of 32 -> M=32 N=64 K=32). Every failing run so
    # far used M=16 / K=16, which that gate refuses (mme-code-research 11.132).
    m32)   run_arm m32 GAUDI_MMEMAT_M=32 GAUDI_MMEMAT_N=64 GAUDI_MMEMAT_K=32 ;;
    # h627.5: run 7's exact sequence (tiny, no read-back) with scal_destroy
    # SKIPPED. One variable: whether the fault is scal's own teardown unmapping
    # the whole host_shared pool while an operation is still in flight
    # (mme-code-research 11.131).
    nodst) run_arm nodst GAUDI_MCARR_NODESTROY=1 GAUDI_MMEMAT_M=16 GAUDI_MMEMAT_N=64 GAUDI_MMEMAT_K=16 ;;
    # h627.4: the same tiny arm as run 7 (no read-back) with the ARC0 DCCM block
    # read removed. One variable: the host→device PCIe access in
    # mme_print_fw_state, the only thing this rung does that raw_mme's proven
    # path never does before its dispatch (mme-code-research 11.130).
    nofw)  run_arm nofw GAUDI_MCARR_FWPRINT=0 GAUDI_MMEMAT_M=16 GAUDI_MMEMAT_N=64 GAUDI_MMEMAT_K=16 ;;
    tiny)  run_arm tiny GAUDI_MMEMAT_M=16 GAUDI_MMEMAT_N=64 GAUDI_MMEMAT_K=16 ;;
    # h627.1 S2: B = 16 KiB, one step up.
    s512)  run_arm s512 GAUDI_MMEMAT_M=16 GAUDI_MMEMAT_N=512 GAUDI_MMEMAT_K=16 ;;
    # 16x5120x16: A 512 B, B/C 160 KiB -- the size that faulted four times.
    small) run_arm small GAUDI_MMEMAT_M=16 GAUDI_MMEMAT_N=5120 GAUDI_MMEMAT_K=16 ;;
    # the h597 default: 512x5120x5120 = 63 MiB of operands, 8 PDMA chunks.
    num)   run_arm num ;;
    run)   run_arm num ;;
    *)     echo "usage: $0 tiny | s512 | small | num | run" >&2; exit 2 ;;
esac

echo "h627 arm ${1:-run} DONE (rev $REV)"
