#!/bin/bash
# h1222 -- the first TPC dispatch through scal that the firmware can decode
# (mme-code-research.md §11.179 A; plans/h1222).
#
# h696's TPC control sent a static list whose command nibble was 4 (the card's
# firmware reads that as SCHED_DMA_V2; a static descriptor is 5) and ONE engine
# descriptor against a dispatch barrier that needs 24 TPC completions. The nibble
# and the engine count are two knobs of rung_h696_mixed; each arm changes one:
#
#   a0      control -- h696's TPC cell exactly as recorded: opcode 4, one engine
#   t1      T1 -- opcode 5, one engine, h696's register program. THE WITNESS IS
#           THE DESTINATION: one TPC runs the whole grid (to = 3.75 on every
#           element) while the barrier keeps waiting for 24.
#   t2      T2 -- opcode 5, one descriptor per engine (24), h696's register program
#   t3      T3 -- T2 with the switch-terminated register program (FORM=1)
#   ladder  a0, t1, t2; then t3 only if t2 filled the destination without a credit
#
# The seven ladder2 arms separate the four suspects of §11.179 A (a program too
# big for a static list, a form only the QMAN decoder accepts, an opcode the
# TPC block refuses, and the engine count):
#   tnop    FORM=2 NOP16, CPUS=1, TARGET=25 -- NO credit, bar_wait=-2, no fault
#   tnop2   FORM=2 NOP16, CPUS=1, TARGET=2  -- credit, no fault; destination not written
#   twreg   FORM=3 WREG_BULK, CPUS=1, TARGET=2 -- credit, no fault; destination not written
#   t1b     FORM=1, CPUS=1, TARGET=2        -- credit, destination 256/256
#   t1pad   FORM=1, CPUS=1, PAD=1600, CMD=0x0F, SO_INDEX=0x400, TARGET=2 -- credit, destination 256/256
#   t3n     FORM=1, CPUS=24, CMD=0x0F, SO_INDEX=0x400, TARGET=25 -- credit, destination filled
#   t3x     FORM=1, CPUS=24, CMD=0x0F, SO_INDEX=0x400, TARGET=577 -- NO credit, bar_wait=-2, no fault
#
# t1b is the hybrid kept for reproducibility: form 1 with NO icache-base write
# and CMD unset (0x1F), so its bit 4 asks for icache_prefetch_64kb; it faulted
# on 2026-12-03 (tpc_hbw_rresp_err + PMMU page fault va 0x4000).
#
# The five ladder3 arms change only tpc_cmd: the vendor's exec form writes 0x0F
# (queue_command.cpp:1405-1415) while the launcher's 0x1F pairs with an
# icache-base write that form 1 never programs (gaudi-tpc-desc.h:307,318,327):
#   t1c     FORM=1, CPUS=1, CMD=0x0F, TARGET=2 -- credit, destination 256/256, no fault
#   t1pad   FORM=1, CPUS=1, CMD=0x0F, PAD=1600, SO_INDEX=0x400, TARGET=2 -- credit, destination 256/256
#   t3n     FORM=1, CPUS=24, CMD=0x0F, SO_INDEX=0x400, TARGET=25 -- credit, destination filled
#   t3x     FORM=1, CPUS=24, CMD=0x0F, SO_INDEX=0x400, TARGET=577 -- NO credit, bar_wait=-2, no fault
#   t1c2    identical to t1c (the repeat check; its own log name)
#
# t1pad, t3n and t3x now also carry SO_INDEX=0x400 in both ladder2 and ladder3
# (they previously left the sync object zeroed). t1c is the zeroed-sync-object
# fault kept for reproducibility: rung_h696_mixed set d.so.addr=0 and the TPC
# writes that object on retire, so it faulted and reset the card (2026-12-03).
#
# The six ladder4 arms point the descriptor's sync object at a real SOB of the
# engine's dcore (SO_INDEX=0x400; dcore = engine/6, six TPCs per dcore):
#   t1d     FORM=1, CPUS=1, CMD=0x0F, SO_INDEX=0x400, TARGET=2 -- credit, destination 256/256, no fault
#   t1e     t1d + SO_MSG=0x80000001 -- credit, destination 256/256; SOB delta 1 if cpu 0
#           addresses one engine, 24 if every ARC ran the kernel
#   t1pad   t1d + PAD=1600 -- credit, destination 256/256
#   t3n     FORM=1, CPUS=24, CMD=0x0F, SO_INDEX=0x400, TARGET=25 -- credit, destination filled
#   t3x     FORM=1, CPUS=24, CMD=0x0F, SO_INDEX=0x400, TARGET=577 -- NO credit, bar_wait=-2, no fault
#   t1d2    identical to t1d (the repeat check; its own log name)
#
# The four ladder5 arms put MME + TPC (+ PDMA) in ONE compute0 submission
# (phase 5a). All four are expected to RETIRE:
#   mix1        CELL=mix,      CPUS=1,  FORM=1, CMD=0x0F, SO_INDEX=0x401, ABN=2, TARGET=29 -- MME + one TPC engine, one credit, both destinations filled
#   mix24       CELL=mix,      CPUS=24, ... -- MME + 24 TPC engines, one credit, both destinations filled
#   mix24_pdma  CELL=pdma_sig, CPUS=24, ... -- MME + 24 TPC engines + a signal_to_cg PDMA packet, two credits, all three destinations filled
#   mix24_rep4  CELL=mix,      CPUS=24, REPS=4, ... -- four back-to-back mixed launches in one scal session, each one credit, both destinations filled
#
# The three ladder6 arms re-run the mixed submission with H2D=1, staging every
# H2D copy (image/A/B/C/ta/tb/to/kernel/pdma-in and each per-rep sentinel refill)
# on scal's dedicated pdma_tx stream (pdma_tx0 / pdma_tx_completion_queue0)
# instead of compute0. Ladder5's mix24_rep4 died on inter-rep refill
# (pdma C-in #8 wait=-2): after a compute barrier cycle on compute0 a PDMA
# signal_to_cg stops crediting compute_completion_queue0 (§11.185). The launch
# program and every d2h readback stay on compute0 / pdma_rx0.
#   mix1_tx        CELL=mix,      H2D=1, CPUS=1,  ... -- MME + one TPC engine, H2D on pdma_tx0, one credit, both destinations filled
#   mix24_rep4_tx  CELL=mix,      H2D=1, CPUS=24, REPS=4, ... -- the ladder5 failure's fix: four back-to-back launches, H2D and every refill on pdma_tx0, each one credit, both destinations filled
#   mix24_pdma_tx  CELL=pdma_sig, H2D=1, CPUS=24, ... -- MME + 24 TPC engines + a signal_to_cg PDMA packet in ONE compute0 program, H2D on pdma_tx0; the program's own signal_to_cg is NOT moved, so this arm is pre-registered to print CLOSE on its credit count (ladder6 does not stop on CLOSE)
#
# The three ladder7 arms test whether the per-launch ALLOC_BARRIER_V2 lifecycle
# (recipe_launcher.cpp:1403 addAllocBarrierForLaunch(allocSoSet=true,
# relSoSet=true); the firmware combo table at gaudi2_arc_sched_packets.h:588-638:
# allocate|rel `1 1` = "Single command handles BARRIER + SO SET allocation +
# FREEing") -- ONE leading alloc(1,1) with NO trailing release barrier -- is what
# lets the second compute0 program in the same scal session execute and credit,
# rather than the H2D stream (ladder6's fix). Before this the MME cell had only
# ever run in E1 form (leading alloc(1,0) + trailing release(0,1)):
#   mme_vl         CELL=mme, H2D=1, ABN=1, TARGET=5, LIFECYCLE=1 -- single-launch control: does the vendor lifecycle retire the FIRST launch at all?
#   mix24_rep4_vl  CELL=mix, H2D=1, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x401, ABN=2, TARGET=29, REPS=4, LIFECYCLE=1 -- the ladder6 4-rep mixed form under the vendor lifecycle
#   mix24_rep4_chk CELL=mix, H2D=1, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x401, ABN=2, TARGET=29, REPS=4, LIFECYCLE=0, REP_ALIGN=1 -- the E1 lifecycle with every rep's program at a fresh 256-B scheduler chunk (ladder6's rep-2 program landed at +0x5c, inside rep 1's 256-B chunk); the secondary discriminator
#
# The three ladder8 arms test the ALLOC_BARRIER_V2 back-to-back fence bit
# (gaudi2_arc_sched_packets.h:616-619, sched_arc_cmd_alloc_barrier_v2_t bit 25
# b2b_exec_with_no_fence: "0: Default: B2B List Execution is FENCED via SM for
# all-Engine idleness; 1: B2B List Execution will happen with no FENCE") under
# the vendor lifecycle. Ladder7 showed a second launch in one scal_init session
# credits and the MME re-runs, but the 24-engine TPC static ECB list does not
# execute a second time (rep 2: TPC destination still sentinel). GAUDI_H696_B2B=1
# sets the bit on the LEADING alloc barrier only. The TPC-only control is the
# informative arm; a CLOSE is a result here, not a failure:
#   t24_rep2_vl       CELL=tpc, ABN=1, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x400, TARGET=25, REPS=2, H2D=1, LIFECYCLE=1 -- TPC-only re-dispatch control, B2B=0
#   t24_rep2_vl_b2b   the same + B2B=1 -- does the no-fence bit let the TPC static list execute on rep 2?
#   mix24_rep2_vl_b2b CELL=mix, ABN=2, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x401, TARGET=29, REPS=2, H2D=1, LIFECYCLE=1, B2B=1 -- the mixed form under the no-fence bit
#
# The three ladder9 arms test the barrier-less "Direct" program (GAUDI_H696_BARRIERS=1):
# UPDATE_RECIPE_BASE_V2 + the sched NOP + the DISPATCH_COMPUTE_ECB_LIST(s) only --
# NO ALLOC_BARRIER_V2, DISPATCH_BARRIER, FENCE_INC or trailing release -- the form
# GaudiInfer's chained Direct MME/TPC runtime uses to re-dispatch static TPC lists
# repeatedly, each descriptor completing on its own sync object (m_so = 0x80000001).
# GAUDI_H696_WAIT=1 waits on the descriptor's dcore-0 SOB instead of the completion
# group, so there is no CG credit to count; a device FAULT ends the ladder and a
# rep2 arm PASSES when its log RETIRES with two `rep [12]/2 ... bar_wait=0` lines:
#   t1_rep1_nb  CELL=tpc, OPCODE=5, CPUS=1,  FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, H2D=1, BARRIERS=1, WAIT=1 -- single-launch control: does a barrier-less dispatch execute and does the SOB wait see 1?
#   t1_rep2_nb  the same + REPS=2 -- does the TPC static list execute a SECOND time without barriers? (SOB should advance by 2)
#   t24_rep2_nb CPUS=24, REPS=2 -- 24 engines, two launches (SOB should advance by 12)
# The first ladder9 run (builder 6197125e) passed BARRIERS=0 by mistake, which is
# the WITH-barrier form; those three logs are the with-barrier negative, not this test.
#
# The three ladder10 arms test the packet yield bit (bit 4 of a command's first
# word; gaudi2_arc_eng_packets.h, eng_arc_cmd_static_desc_v2_t / eng_arc_cmd_nop_t:
# "Yield ARC control to the other list (s/d) after execution") -- the one bit the
# vendor's TPC recipe (tpc_template_gen.h, static_desc_v2[2].init(..., /*yieldEn*/ true,
# ...)) and GaudiInfer's Direct runtime set on the last static descriptor (and, in
# GaudiInfer, the dynamic chunk's switch NOP) and our two-chunk builders leave off.
# GAUDI_H696_YIELD=1 sets it on the TPC static list's LAST descriptor; 2 also on the
# dynamic NOP. The mixed arms ride the ladder7/8 vendor lifecycle (LIFECYCLE=1); the
# TPC-only arm is the ladder9 barrier-less Direct form whose SOB wait is its verdict:
#   mix24_rep2_y1 CELL=mix, ABN=2, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x401, SO_MSG=0x80000001, TARGET=29, REPS=2, H2D=1, LIFECYCLE=1, YIELD=1, BARRIERS=0, WAIT=0 -- mixed 2-rep control + the last-descriptor yield bit
#   mix24_rep2_y2 the same with YIELD=2 -- also the dynamic NOP's yield bit
#   t24_rep2_y2   CELL=tpc, ABN=1, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, REPS=2, H2D=1, BARRIERS=1, WAIT=1, YIELD=2 -- the ladder9 barrier-less TPC-only arm + both yield bits
# PASS as soon as a rep2 arm RETIRES with two `rep [12]/2 ... bar_wait=0 mme_ok=1
# tpc_ok=1` lines; a fault or a missing VERDICT stops it.
#
# The five ladder11 arms reshape the two TPC chunks toward the ONE production form
# known to re-dispatch a static TPC list without re-uploading it (GaudiInfer's Direct
# runtime; UNLICENSED -- mechanism only). Field-by-field three list differences
# remain: (1) the static chunk's end is ONE padding NOP, not a switch-CQ NOP plus
# filler; (2) the static descriptors use address index 6 and each run writes one base
# there, not PATCHING(0) with a two-address {0,2} update; (4) the dynamic chunk is
# LIST_SIZE + ONE NOP (switch_cq=1, yield=1, padding 62 dwords). GAUDI_H696_LISTFORM
# is a bit mask 1|2|4 (bit 1 needs a TPC-only cell); every arm rides the ladder9
# barrier-less TPC form, whose SOB wait is its verdict:
#   t1_rep2_d7  CELL=tpc, ABN=1, OPCODE=5, CPUS=1, FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, REPS=2, H2D=1, BARRIERS=1, WAIT=1, LISTFORM=7 -- all three reshapes
#   t1_rep2_d1  the same with LISTFORM=1 -- only the padding-only static end
#   t1_rep2_d2  the same with LISTFORM=2 -- only address index 6
#   t1_rep2_d4  the same with LISTFORM=4 -- only the dynamic one-NOP
#   t24_rep2_d7 LISTFORM=7 at CPUS=24 (SOB should advance by 12)
#
# The five ladder17 arms carry the ladder11 LISTFORM=1 result (the padding-only
# static end is what lets a second launch re-run the TPC list; LISTFORM 2 faults
# and LISTFORM 4 does not help) into the two shapes the backend's completion
# would use. Ladder11's passing arms are BARRIER-LESS and wait on the TPC
# descriptor's own sync object: there is no completion-group credit in them.
#   t24_rep2_vl_d1   CELL=tpc, ABN=1, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x400, TARGET=25, REPS=2, H2D=1, LIFECYCLE=1, BARRIERS=0, WAIT=0, LISTFORM=1 -- ladder8's t24_rep2_vl control (which credited on rep 2 but left the TPC destination at its sentinel) plus ONLY the padding-only static end: does rep 2's TPC list execute AND credit the completion group?
#   mix24_rep2_vl_d1 CELL=mix, ABN=2, ..., SO_INDEX=0x401, SO_MSG=0x80000001, TARGET=29, REPS=2, H2D=1, LIFECYCLE=1, BARRIERS=0, WAIT=0, LISTFORM=1 -- the same question in the mixed MME + 24-TPC cell
#   t24_rep4_d1      CELL=tpc, ABN=1, ..., REPS=4, H2D=1, BARRIERS=1, WAIT=1, LISTFORM=1 -- ladder11's passing t24_rep2_d1 with FOUR launches: does the static list re-dispatch on reps 3 and 4 (SOB should advance by 24)?
#   mix24_rep4_d1    CELL=mix, ABN=2, ..., SO_INDEX=0x401, SO_MSG=0x80000001, TARGET=29, REPS=4, H2D=1, LIFECYCLE=0, BARRIERS=1, WAIT=1, LISTFORM=1 -- four mixed launches with every H2D and every per-rep sentinel refill on pdma_tx0 (ladder6's fix); ladder5's rep-2 refill death is the thing this must not repeat
#   mix24_rep4_vl_d1 CELL=mix, ABN=2, ..., REPS=4, H2D=1, LIFECYCLE=1, BARRIERS=0, WAIT=0, LISTFORM=1 -- four mixed launches under the vendor per-launch lifecycle with a completion-group credit each: the full backend shape
# A CLOSE is a result, not a failure: ladder17 runs all five unless a device
# FAULT or a missing VERDICT line stops it. Every arm's verdict is its per-rep
# `rep N/4: ... mme_ok= tpc_ok= pdma_ok=` lines and destinations, never its exit code.
#
# The four ladder18 arms are the h1311 C1 apparatus (2026-12-06), built on the
# ladder17 lifecycle and the ladder11 LISTFORM=1 end. Three new rung knobs:
# GAUDI_H1222_CBHOME=1 puts the per-engine TPC command buffers (and the NOP
# kernel) in the launcher's SRAM window (sram_base+0x1000; the TPC engine
# group's recipe base is registered as that SRAM address) while the MME's
# CB/recipe base and the TPC static/dynamic lists stay in the scal DRAM region
# -- R3's "can an engine fetch a static descriptor's CB from hlthunk SRAM?",
# isolated from the scheduler's own list fetch. GAUDI_H1222_MULTIDESC=1 sends every
# descriptor of the static list to cpu 0, each keeping its own CB and its own
# destination slice, and points every descriptor's sync object at dcore 0.
# GAUDI_H1222_PERENG=1 emits one DISPATCH_COMPUTE_ECB_LIST_V3 per engine, each
# naming its own 1-descriptor static list and its own 256-B dynamic list
# (program > 256 B spans scheduler chunks -- the card decides).
#   c1_sram      CELL=mix, ABN=2, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x401, SO_MSG=0x80000001, TARGET=29, REPS=4, H2D=1, LIFECYCLE=1, BARRIERS=0, WAIT=0, LISTFORM=1, CBHOME=1 -- the mix24_rep4_vl_d1 backend shape with the TPC CBs where the launcher keeps them
#   c1_sram_t    CELL=tpc, ABN=1, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, REPS=2, H2D=1, BARRIERS=1, WAIT=1, LISTFORM=1, CBHOME=1 -- the same fetch question TPC-only, barrier-less (SOB wait is the verdict)
#   c1_multidesc CELL=tpc, ABN=1, CPUS=24, ..., SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, REPS=1, H2D=1, BARRIERS=1, WAIT=1, LISTFORM=1, MULTIDESC=1 -- all 24 destinations filled by one engine? (dcore-0 SOB delta 24, not 6)
#   c1_pereng    CELL=tpc, ABN=1, CPUS=24, ..., SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, REPS=1, H2D=1, BARRIERS=1, WAIT=1, LISTFORM=1, PERENG=1 -- can one dispatch program name 24 per-engine lists?
# ladder18 runs them LOWEST RISK FIRST: c1_multidesc, c1_pereng (list bytes and
# dispatch packets only, in the proven DRAM home), then c1_sram_t and c1_sram
# (the SRAM fetch, the one arm family that changes where the engine reads a
# command buffer from). It stops only on a device FAULT or a missing VERDICT
# line, so the two list-shape questions are answered even if an SRAM arm faults.
# LISTFORM is 1 everywhere; 2 faults and is never emitted.
#
# The four ladder19 arms are h1311 C1 ROUND 2 (2026-12-06): do two successive
# dispatches to the TPC engine group execute in order with NO host round trip
# between them? A pass is a sequence of per-launch lists, so a wait kernel that
# started before its producer on the same engine would spin forever. All four
# forms are TPC-only, 24 engines, LISTFORM=1, and build TWO static lists, each
# with 24 descriptors (cpu_index = i) and each ending in the padding-only NOP
# (ecb::build_static_ecb_list_2chunk_padend). List P is the rung's per-engine
# producer command buffers (add_f32 writes 3.75 into engine i's slice of the
# rung's destination `to`); list C reads that slice and writes it + 2.25 into a
# second destination `to2`, so C is 6.0 when P ran first and 1.25 when it read
# the -1 sentinel. GAUDI_H1222_B2B selects what ONE scheduler program carries:
#   c2_b2b_p     B2B=3  P alone:    to=3.75, to2 stays -1 (control)
#   c2_b2b_c     B2B=4  C alone:    to stays -1, to2=1.25 (what the consumer
#                                   reads without a producer; control)
#   c2_b2b       B2B=1  P then C:   to=3.75, to2=6.0 everywhere (the witness)
#   c2_b2b_plant B2B=2  C then P:   the PLANT; if the scheduler preserves
#                                   program order C reads the sentinel and
#                                   to2=1.25, if to2 is still 6.0 the scheduler
#                                   reorders/overlaps the two dispatches
# The host waits ONCE at the end on the dcore-0 sync object (2 x 6 = 12 for
# forms 1/2, 6 for the controls) and reads BOTH destinations. Each program is
# asserted to fit in ONE 256-B scheduler chunk and its size is printed.
# ladder19 runs them CONTROLS FIRST (p, c, b2b, plant) and stops only on a
# device FAULT or a missing VERDICT line -- a CLOSE is a result.
#
# Arms that predate this phase (a0 t1 t2 t3 tnop tnop2 twreg t1b t1c t1c2)
# leave GAUDI_H696_TPC_SO_INDEX and _SO_MSG EMPTY (both 0), so their descriptor
# bytes stay reproducible.
#
# Every arm is its own process. A device FAULT ends the ladder: no retry.
# FAULT also covers an arm that reset the card but exited rc 1: its log carries
# `rx to-out ... wait=-1` or `readback=0` (t1c, 2026-12-03).
# Usage: ./h1222_probe.sh <a0|t1|t2|t3|tnop|tnop2|twreg|t1b|t1c|t1c2|t1d|t1d2|t1e|t1pad|t3n|t3x|mix1|mix24|mix24_pdma|mix24_rep4|mix1_tx|mix24_rep4_tx|mix24_pdma_tx|mme_vl|mix24_rep4_vl|mix24_rep4_chk|t24_rep2_vl|t24_rep2_vl_b2b|mix24_rep2_vl_b2b|t1_rep1_nb|t1_rep2_nb|t24_rep2_nb|mix24_rep2_y1|mix24_rep2_y2|t24_rep2_y2|t1_rep2_d7|t1_rep2_d1|t1_rep2_d2|t1_rep2_d4|t24_rep2_d7|t24_rep2_d1|mix24_rep2_d1|t1_pend|t1_pend_f1|t1_pend_f7|t1_pend_f8|t1_pend_pqc|t1_pend_sob|t24_rep2_vl_d1|mix24_rep2_vl_d1|t24_rep4_d1|mix24_rep4_d1|mix24_rep4_vl_d1|c1_sram|c1_sram_t|c1_multidesc|c1_pereng|c2_b2b|c2_b2b_plant|c2_b2b_p|c2_b2b_c|u0|u1|u2|u3|u5|u6|u7|u8|u9|u10|u11|u12|u13|u14|u15|u16|u17|u18|u19|u20|u21|u22|ladder|ladder2|ladder3|ladder4|ladder5|ladder6|ladder7|ladder8|ladder9|ladder10|ladder11|ladder12|ladder13|ladder15|ladder16|ladder17|ladder18|ladder19>
#   H1222_IMAGE   carrier image (default h383_base.bin); the TPC cell rides its
#                 recipe context exactly as h696's did
#   H1222_TARGET  alloc-barrier target override (default 25 = 24 engines + order);
#                 it applies only to the pre-existing arms (a0|t1|t2|t3) -- a
#                 ladder2/3/4 arm's own target always wins
set -u

LADDER="${1:-}"

[ -d /mnt/build_gaudi ] || { echo "h1222: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
echo "h1222 rev=$REV out=$OUT arm=$LADDER"

FAULT_RE='tpc_hbw_rresp_err|not completed|Going to reset|reset device|AXI|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err|sei_intr'

run_arm() { # $1 = arm ; returns the bringup rc
    local arm="$1" cell=tpc abn=1 reps="" opcode=4 cpus=1 form=0 pad=0 target="" cmd="" so_index="" so_msg="" h2d=0 lifecycle=0 rep_align=0 b2b=0 barriers=0 wait=0 yield=0 listform=0 qmread=0 pending=0 pqcread=0 sobdump=0 force=0 cbhome=0 multidesc=0 pereng=0 h1222_b2b=0 unit=0 scalcopy="" route=""
    case "$arm" in
        a0) ;;
        t1) opcode=5 ;;
        t2) opcode=5; cpus=24 ;;
        t3) opcode=5; cpus=24; form=1 ;;
        tnop)  opcode=5; cpus=1;  form=2; target=25 ;;
        tnop2) opcode=5; cpus=1;  form=2; target=2 ;;
        twreg) opcode=5; cpus=1;  form=3; target=2 ;;
        t1b)   opcode=5; cpus=1;  form=1; target=2 ;;
        t1c)   opcode=5; cpus=1;  form=1; cmd=0x0F; target=2 ;;
        t1c2)  opcode=5; cpus=1;  form=1; cmd=0x0F; target=2 ;;
        t1d)   opcode=5; cpus=1;  form=1; cmd=0x0F; so_index=0x400; target=2 ;;
        t1d2)  opcode=5; cpus=1;  form=1; cmd=0x0F; so_index=0x400; target=2 ;;
        t1e)   opcode=5; cpus=1;  form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=2 ;;
        t1pad) opcode=5; cpus=1;  form=1; pad=1600; cmd=0x0F; so_index=0x400; target=2 ;;
        t3n)   opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; target=25 ;;
        t3x)   opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; target=577 ;;
        mix1)       cell=mix;      abn=2; opcode=5; cpus=1;  form=1; cmd=0x0F; so_index=0x401; target=29 ;;
        mix24)      cell=mix;      abn=2; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x401; target=29 ;;
        mix24_pdma) cell=pdma_sig; abn=2; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x401; target=29 ;;
        mix24_rep4) cell=mix;      abn=2; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x401; target=29; reps=4 ;;
        mix1_tx)       cell=mix;      abn=2; opcode=5; cpus=1;  form=1; cmd=0x0F; so_index=0x401; target=29; h2d=1 ;;
        mix24_rep4_tx) cell=mix;      abn=2; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x401; target=29; reps=4; h2d=1 ;;
        mix24_pdma_tx) cell=pdma_sig; abn=2; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x401; target=29; h2d=1 ;;
        mme_vl)         cell=mme;     abn=1; h2d=1; lifecycle=1; target=5 ;;
        mix24_rep4_vl)  cell=mix;     abn=2; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x401; target=29; reps=4; h2d=1; lifecycle=1 ;;
        mix24_rep4_chk) cell=mix;     abn=2; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x401; target=29; reps=4; h2d=1; lifecycle=0; rep_align=1 ;;
        t24_rep2_vl)       cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; target=25; reps=2; h2d=1; lifecycle=1 ;;
        t24_rep2_vl_b2b)   cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; target=25; reps=2; h2d=1; lifecycle=1; b2b=1 ;;
        mix24_rep2_vl_b2b) cell=mix; abn=2; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x401; target=29; reps=2; h2d=1; lifecycle=1; b2b=1 ;;
        t1_rep1_nb)   cell=tpc; abn=1; opcode=5; cpus=1;  form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; h2d=1; barriers=1; wait=1 ;;
        t1_rep2_nb)   cell=tpc; abn=1; opcode=5; cpus=1;  form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps=2; h2d=1; barriers=1; wait=1 ;;
        t24_rep2_nb)  cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps=2; h2d=1; barriers=1; wait=1 ;;
        mix24_rep2_y1) cell=mix; abn=2; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x401; so_msg=0x80000001; target=29; reps=2; h2d=1; lifecycle=1; yield=1; barriers=0; wait=0 ;;
        mix24_rep2_y2) cell=mix; abn=2; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x401; so_msg=0x80000001; target=29; reps=2; h2d=1; lifecycle=1; yield=2; barriers=0; wait=0 ;;
        t24_rep2_y2)  cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps=2; h2d=1; barriers=1; wait=1; yield=2 ;;
        t1_rep2_d7)   cell=tpc; abn=1; opcode=5; cpus=1;  form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps=2; h2d=1; barriers=1; wait=1; listform=7 ;;
        t1_rep2_d1)   cell=tpc; abn=1; opcode=5; cpus=1;  form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps=2; h2d=1; barriers=1; wait=1; listform=1 ;;
        t1_rep2_d2)   cell=tpc; abn=1; opcode=5; cpus=1;  form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps=2; h2d=1; barriers=1; wait=1; listform=2 ;;
        t1_rep2_d4)   cell=tpc; abn=1; opcode=5; cpus=1;  form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps=2; h2d=1; barriers=1; wait=1; listform=4 ;;
        t24_rep2_d7)  cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps=2; h2d=1; barriers=1; wait=1; listform=7 ;;
        # h1222 (2026-12-06): the LISTFORM=1 24-engine TPC-only arm (SOB should
        # advance by 12 over two launches), and the mixed-cell counterpart built
        # from mix24_rep2_y1's fields (no mix24_rep2_d7 arm exists).
        t24_rep2_d1)  cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps=2; h2d=1; barriers=1; wait=1; listform=1 ;;
        mix24_rep2_d1) cell=mix; abn=2; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x401; so_msg=0x80000001; target=29; reps=2; h2d=1; lifecycle=0; barriers=1; wait=1; listform=1 ;;
        # ladder17 (2026-12-06): the LISTFORM=1 result carried into the shapes the
        # backend's completion would use -- the vendor per-launch lifecycle with a
        # completion-group credit (t24_rep2_vl's exact fields plus LISTFORM=1, so
        # SO_MSG stays unset), and more than two launches. LISTFORM is 1 everywhere;
        # 2 faults and 4 does not help, so neither appears here.
        t24_rep2_vl_d1)   cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; target=25; reps=2; h2d=1; lifecycle=1; barriers=0; wait=0; listform=1 ;;
        mix24_rep2_vl_d1) cell=mix; abn=2; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x401; so_msg=0x80000001; target=29; reps=2; h2d=1; lifecycle=1; barriers=0; wait=0; listform=1 ;;
        t24_rep4_d1)      cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps=4; h2d=1; barriers=1; wait=1; listform=1 ;;
        mix24_rep4_d1)    cell=mix; abn=2; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x401; so_msg=0x80000001; target=29; reps=4; h2d=1; lifecycle=0; barriers=1; wait=1; listform=1 ;;
        mix24_rep4_vl_d1) cell=mix; abn=2; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x401; so_msg=0x80000001; target=29; reps=4; h2d=1; lifecycle=1; barriers=0; wait=0; listform=1 ;;
        # ladder18 (h1311 C1, 2026-12-06): the backend shape with the TPC CBs and
        # the TPC recipe region in the launcher's SRAM window (CBHOME=1, the
        # recipe base registered as that SRAM address; the MME's CB/recipe base
        # stay in the scal DRAM region), and the two list-shape questions:
        #   c1_sram      mixed MME + 24 TPC, the vendor per-launch lifecycle, four
        #                launches: the full backend shape with the TPC CBs where
        #                the launcher keeps them (does the engine fetch a static
        #                descriptor's CB from hlthunk SRAM?)
        #   c1_sram_t    the same fetch question TPC-only, barrier-less (the SOB
        #                wait is the verdict), two launches: credit removed
        #   c1_multidesc TPC-only, every descriptor cpu=0, each keeping its own CB
        #                and destination slice: do all 24 destinations fill, and
        #                does the dcore-0 SOB advance by 24 (not 6)?
        #   c1_pereng    TPC-only, one DISPATCH_COMPUTE_ECB_LIST_V3 per engine,
        #                each naming its own 1-descriptor static list and its own
        #                dynamic list: can one dispatch program name 24 lists?
        # A CLOSE is a result; ladder18 stops only on a device FAULT or a missing
        # VERDICT. LISTFORM is 1 everywhere; 2 faults and must never be emitted.
        c1_sram)      cell=mix; abn=2; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x401; so_msg=0x80000001; target=29; reps=4; h2d=1; lifecycle=1; barriers=0; wait=0; listform=1; cbhome=1 ;;
        c1_sram_t)    cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps=2; h2d=1; barriers=1; wait=1; listform=1; cbhome=1 ;;
        c1_multidesc) cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps=1; h2d=1; barriers=1; wait=1; listform=1; multidesc=1 ;;
        c1_pereng)    cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps=1; h2d=1; barriers=1; wait=1; listform=1; pereng=1 ;;
        # ladder19 (h1311 C1 round 2, 2026-12-06): two successive dispatches to
        # the TPC engine group with NO host wait between them -- P then C, the
        # plant C then P, and the two single-dispatch controls. Two static lists,
        # 24 descriptors each, padding-only ends; one 256-B scheduler program;
        # the dcore-0 SOB wait (12 for forms 1/2, 6 for 3/4) and BOTH
        # destinations are the verdict.
        c2_b2b_p)     cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps=1; h2d=1; barriers=1; wait=1; listform=1; h1222_b2b=3 ;;
        c2_b2b_c)     cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps=1; h2d=1; barriers=1; wait=1; listform=1; h1222_b2b=4 ;;
        c2_b2b)       cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps=1; h2d=1; barriers=1; wait=1; listform=1; h1222_b2b=1 ;;
        c2_b2b_plant) cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps=1; h2d=1; barriers=1; wait=1; listform=1; h1222_b2b=2 ;;
        # h1317 Item 1 (2026-12-06): the unit-bytes ladder -- the two-list pass
        # built by scal_tpc_pass_build (the unit's pure builder; its own submit
        # wrapper is NOT called) and submitted through the rung's proven
        # compute0 path, waited on the dcore-0 SOB (2 x 6 = 12). Each arm starts
        # from c2_b2b and changes ONE thing:
        #   u0 (UNIT=1) control: the unit's lists at the proven DRAM home/placement
        #   u1 (UNIT=2) the unit's lists in the scal stream's ECB area
        #   u2 (UNIT=3) the CBs packed from offset 0 on the launcher's 64-B granule,
        #               the packed area's base registered as the recipe base
        #   u3 (UNIT=4) the CBs padded to the launcher's sizes (P0 1664 B, C0
        #               3200 B; the 3200-B one needs a 4-KiB consumer stride)
        #   u5 (UNIT=5) the proven U0 pass PLUS the A3 scal_copy transport
        #               (GGML_GAUDI_SCAL_COPY=1: pdma_tx0 cg 6 / pdma_rx0 cg 3):
        #               one h2d + one d2h of 4 KiB BEFORE the pass and AGAIN after
        #               it, each printing rc and elapsed us
        #   u6 (UNIT=6) the clean copy arm: ONE scal_copy for all four calls, no
        #               setStreamBuffer rebind (U5's post timeout was the rebind),
        #               the proven U0 pass between the pre and post pairs
        #   u7 (UNIT=7) the proven U0 pass through the unit's OWN submit route
        #               (register_ring + submit_packet + ACP PI doorbell), not the
        #               rung's compute0 submit — the last structural difference
        u0) cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps=1; h2d=1; barriers=1; wait=1; listform=1; unit=1 ;;
        u1) cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps=1; h2d=1; barriers=1; wait=1; listform=1; unit=2 ;;
        u2) cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps=1; h2d=1; barriers=1; wait=1; listform=1; unit=3 ;;
        u3) cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps=1; h2d=1; barriers=1; wait=1; listform=1; unit=4 ;;
        u5) cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps=1; h2d=1; barriers=1; wait=1; listform=1; unit=5; scalcopy=1 ;;
        u6) cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps=1; h2d=1; barriers=1; wait=1; listform=1; unit=6; scalcopy=1 ;;
        u7) cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps=1; h2d=1; barriers=1; wait=1; listform=1; unit=7; scalcopy=1 ;;
        # h1317 Item 7 (2026-12-07): the sequence-read probe. One arm per shape,
        # N iterations (H1222_ITERS, default 500 via GAUDI_H696_REPS), each:
        # the sequence word written by the scal copy transport (completion
        # waited), the pass's lists staged by scal_tpc_pass_submit, ONE program
        # per iteration whose lists are all on qid 20 in program order, the
        # descriptors' sync objects waited (compute first; never the probe's
        # word), the witness copied back and compared with i+1. The vendor
        # compute0 route is the card-proven submit for this program shape.
        #   u8  compute + probe(mode 0)            the production shape
        #   u9  probe(mode 0) alone                is a preceding compute needed?
        #   u10 probe(0) + compute + probe(0)      does the read BEFORE compute also go bad?
        #   u11 compute + mode 1 (flush+invalidate)
        #   u12 compute + mode 2 (invalidate/load/invalidate/load)
        #   u13 compute + mode 3 (retry on 0)
        #   u14 compute + mode 4 (no invalidate: the control)
        #   u15 compute + mode 0 on a FRESH sequence line every iteration
        u8)  cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps="${H1222_ITERS:-500}"; h2d=1; barriers=1; wait=1; listform=1; unit=8; scalcopy=1; route=vendor ;;
        u9)  cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps="${H1222_ITERS:-500}"; h2d=1; barriers=1; wait=1; listform=1; unit=9; scalcopy=1; route=vendor ;;
        u10) cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps="${H1222_ITERS:-500}"; h2d=1; barriers=1; wait=1; listform=1; unit=10; scalcopy=1; route=vendor ;;
        u11) cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps="${H1222_ITERS:-500}"; h2d=1; barriers=1; wait=1; listform=1; unit=11; scalcopy=1; route=vendor ;;
        u12) cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps="${H1222_ITERS:-500}"; h2d=1; barriers=1; wait=1; listform=1; unit=12; scalcopy=1; route=vendor ;;
        u13) cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps="${H1222_ITERS:-500}"; h2d=1; barriers=1; wait=1; listform=1; unit=13; scalcopy=1; route=vendor ;;
        u14) cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps="${H1222_ITERS:-500}"; h2d=1; barriers=1; wait=1; listform=1; unit=14; scalcopy=1; route=vendor ;;
        u15) cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps="${H1222_ITERS:-500}"; h2d=1; barriers=1; wait=1; listform=1; unit=15; scalcopy=1; route=vendor ;;
        # h1317 Item 12 (2026-12-07): isolate wait_idx_const_flush (the Item 11
        # kernel that faulted the device at pass 0 of the production pass) in the
        # rung. One program per iteration, all lists on qid 20, the descriptors'
        # sync objects are the only wait, and mailbox word 0 is the final check:
        #   u16 the wait ALONE, image by the rung's own load_tpc_elf + pdma_h2d
        #       (word 0 pre-written 1, so the spin exits at once)
        #   u17 the same through the launcher's kernel_loader (hbm_shared alloc +
        #       the session's copy_h2d upload)
        #   u18 signal_const then the wait (the production-like pair) through the
        #       launcher's loader (word 0 pre-written 0; the signal stores 1)
        u16) cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps="${H1222_ITERS:-30}"; h2d=1; barriers=1; wait=1; listform=1; unit=16; scalcopy=1; route=vendor ;;
        # h1317 Item 12d: the launcher-loader arms use the PRODUCTION CB form and
        # the vendor exec tpc_cmd (0x1F default here; H1222_CMD overrides the
        # value for the prefetch arm, e.g. H1222_CMD=0x0F).
        u17) cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd="${H1222_CMD:-0x1F}"; so_index=0x400; so_msg=0x80000001; target=25; reps="${H1222_ITERS:-30}"; h2d=1; barriers=1; wait=1; listform=1; unit=17; scalcopy=1; route=vendor ;;
        u18) cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd="${H1222_CMD:-0x1F}"; so_index=0x400; so_msg=0x80000001; target=25; reps="${H1222_ITERS:-30}"; h2d=1; barriers=1; wait=1; listform=1; unit=18; scalcopy=1; route=vendor ;;
        # h1317 Item 12d: signal_fence isolated (u19 alone, u20 then the shipped
        # wait_idx), both on the card-proven u16 shape (gp image + probe CB).
        u19) cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps="${H1222_ITERS:-30}"; h2d=1; barriers=1; wait=1; listform=1; unit=19; scalcopy=1; route=vendor ;;
        u20) cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps="${H1222_ITERS:-30}"; h2d=1; barriers=1; wait=1; listform=1; unit=20; scalcopy=1; route=vendor ;;
        # h1317 Item 19: signal_fence then wait_idx_rstpref (Synapse's
        # cache_invalidate(SW_D | SW_RST_D_PREF) wait), both through the launcher's
        # kernel_loader with the production CB form — u20's shape with the
        # reset-prefetch wait in place of the shipped wait_idx.
        u21) cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps="${H1222_ITERS:-30}"; h2d=1; barriers=1; wait=1; listform=1; unit=22; scalcopy=1; route=vendor ;;
        # h1317 Item 22: signal_fence then the h28 wait_nop (a closer-wait body that
        # does not poll: the CLOSER_NOP knob is launcher-side; this arm proves the
        # kernel/launch shape in the rung).
        u22) cell=tpc; abn=1; opcode=5; cpus=24; form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; reps="${H1222_ITERS:-30}"; h2d=1; barriers=1; wait=1; listform=1; unit=22; scalcopy=1; route=vendor ;;
        # ladder12 (2026-12-04): ladder9's barrier-less single launch, then ONE
        # legacy hlthunk TPC CS on qid 20 left pending under scal_init and the
        # TPC0 QMAN handshake registers read at that moment. TPC-only cell so
        # the legacy descriptor's SOB delta is attributable to this launch.
        t1_pend)       cell=tpc; abn=1; opcode=5; cpus=1;  form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; h2d=1; barriers=1; wait=1; qmread=1; pending=1 ;;
        # ladder13 (2026-12-06): t1_pend plus ONE legacy register-write CB on
        # qid 20, submitted BEFORE the legacy TPC CS, resetting the QMAN
        # handshake registers to 0 (bit 0 = cp_ext_switch, 1 = arc_cq_cfg0,
        # 2 = cq_cfg0[4]); falsifier: if the TPC CS still stays BUSY with
        # cp_ext_switch read back as 0, cp_ext_switch=1 alone is not the gate.
        t1_pend_f1)    cell=tpc; abn=1; opcode=5; cpus=1;  form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; h2d=1; barriers=1; wait=1; qmread=1; pending=1; force=1 ;;
        t1_pend_f8)    cell=tpc; abn=1; opcode=5; cpus=1;  form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; h2d=1; barriers=1; wait=1; qmread=1; pending=1; force=8 ;;
        t1_pend_f7)    cell=tpc; abn=1; opcode=5; cpus=1;  form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; h2d=1; barriers=1; wait=1; qmread=1; pending=1; force=7 ;;
        # ladder15 (2026-12-06): t1_pend plus GAUDI_H1222_PQCREAD=1 -- the TPC0
        # QMAN completion block (PQC) and the DCORE0 sync-manager SOB/MON pair
        # read before scal_init, after it, and while the legacy TPC CS is
        # pending. One arm, one container, reset-bearing by design.
        t1_pend_pqc)   cell=tpc; abn=1; opcode=5; cpus=1;  form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; h2d=1; barriers=1; wait=1; qmread=1; pending=1; pqcread=1 ;;
        # ladder16 (2026-12-06): t1_pend plus GAUDI_H1222_SOBDUMP=1 -- the 64
        # driver-reserved completion sync objects read before scal_init, after
        # it, and while the legacy TPC CS is pending. One arm, one container,
        # reset-bearing by design.
        t1_pend_sob)   cell=tpc; abn=1; opcode=5; cpus=1;  form=1; cmd=0x0F; so_index=0x400; so_msg=0x80000001; target=25; h2d=1; barriers=1; wait=1; qmread=1; pending=1; pqcread=1; sobdump=1 ;;
        *) echo "usage: h1222_probe.sh <a0|t1|t2|t3|tnop|tnop2|twreg|t1b|t1c|t1c2|t1d|t1d2|t1e|t1pad|t3n|t3x|mix1|mix24|mix24_pdma|mix24_rep4|mix1_tx|mix24_rep4_tx|mix24_pdma_tx|mme_vl|mix24_rep4_vl|mix24_rep4_chk|t24_rep2_vl|t24_rep2_vl_b2b|mix24_rep2_vl_b2b|t1_rep1_nb|t1_rep2_nb|t24_rep2_nb|mix24_rep2_y1|mix24_rep2_y2|t24_rep2_y2|t1_rep2_d7|t1_rep2_d1|t1_rep2_d2|t1_rep2_d4|t24_rep2_d7|t24_rep2_d1|mix24_rep2_d1|t1_pend|t1_pend_f1|t1_pend_f7|t1_pend_f8|t1_pend_pqc|t1_pend_sob|t24_rep2_vl_d1|mix24_rep2_vl_d1|t24_rep4_d1|mix24_rep4_d1|mix24_rep4_vl_d1|c1_sram|c1_sram_t|c1_multidesc|c1_pereng|c2_b2b|c2_b2b_plant|c2_b2b_p|c2_b2b_c|u0|u1|u2|u3|u5|u6|u7|u8|u9|u10|u11|u12|u13|u14|u15|u16|u17|u18|u19|u20|u21|u22|ladder|ladder2|ladder3|ladder4|ladder5|ladder6|ladder7|ladder8|ladder9|ladder10|ladder11|ladder12|ladder13|ladder15|ladder16|ladder17|ladder18|ladder19>" >&2; return 2 ;;
    esac
    # an arm's own target wins; H1222_TARGET only applies where the arm has none
    [ -n "$target" ] || target="${H1222_TARGET:-25}"
    local LOG="$OUT/h1222_${arm}.${REV}.log"
    # cmd/so_*/reps empty = unset = the rung's defaults (0x1F / 0 / 0 / 1)
    echo "--- gaudi-bringup h696_mixed cell=$cell abn=$abn reps=${reps:-1(default)} opcode=$opcode cpus=$cpus form=$form pad=$pad h2d=$h2d lifecycle=$lifecycle rep_align=$rep_align b2b=$b2b barriers=$barriers wait=$wait yield=$yield listform=$listform qmread=$qmread pending=$pending pqcread=$pqcread sobdump=$sobdump force=$force cbhome=$cbhome multidesc=$multidesc pereng=$pereng h1222_b2b=$h1222_b2b unit=$unit scalcopy=$scalcopy cmd=${cmd:-0x1F(default)} so_index=${so_index:-0(default)} so_msg=${so_msg:-0(default)} target=$target ---"
    env GAUDI_H696_CELL="$cell" \
        GAUDI_MCARR_IMAGE="${H1222_IMAGE:-h383_base.bin}" \
        GAUDI_MCARR_SETTLE_MS="${GAUDI_MCARR_SETTLE_MS:-1000}" \
        GAUDI_H696_ABN="$abn" \
        GAUDI_H696_REPS="$reps" \
        GAUDI_H696_H2D="$h2d" \
        GAUDI_H696_LIFECYCLE="$lifecycle" \
        GAUDI_H696_REP_ALIGN="$rep_align" \
        GAUDI_H696_B2B="$b2b" \
        GAUDI_H696_BARRIERS="$barriers" \
        GAUDI_H696_WAIT="$wait" \
        GAUDI_H696_YIELD="$yield" \
        GAUDI_H696_LISTFORM="$listform" \
        GAUDI_H696_QMREAD="$qmread" \
        GAUDI_H1222_QMREAD_PENDING="$pending" \
        GAUDI_H1222_PQCREAD="$pqcread" \
        GAUDI_H1222_SOBDUMP="$sobdump" \
        GAUDI_H1222_FORCE_QMAN="$force" \
        GAUDI_H1222_CBHOME="$cbhome" \
        GAUDI_H1222_MULTIDESC="$multidesc" \
        GAUDI_H1222_PERENG="$pereng" \
        GAUDI_H1222_B2B="$h1222_b2b" \
        GAUDI_H1222_UNIT="$unit" \
        GGML_GAUDI_SCAL_COPY="$scalcopy" \
        GGML_GAUDI_SCAL_PASS_ROUTE="$route" \
        GAUDI_H696_TARGET="$target" \
        GAUDI_H696_TPC_OPCODE="$opcode" \
        GAUDI_H696_TPC_CPUS="$cpus" \
        GAUDI_H696_TPC_FORM="$form" \
        GAUDI_H696_TPC_PAD="$pad" \
        GAUDI_H696_TPC_CMD="$cmd" \
        GAUDI_H696_TPC_SO_INDEX="$so_index" \
        GAUDI_H696_TPC_SO_MSG="$so_msg" \
        ./gaudi-bringup h696_mixed >"$LOG" 2>&1
    local rc=$?
    echo "  rc=$rc log=$LOG"
    grep -E '^\[(H696|H1222)\]' "$LOG" | sed 's/^/  /'

    ARM_LOG="$LOG"
    if grep -q 'MOCK launcher' "$LOG"; then ARM_STATE=MOCK; return $rc; fi
    # h1222 (card, 2026-12-03): a device fault lives in the KERNEL journal, not in
    # the rung's log -- the driver kills the process (rc 137) and the rung's last
    # lines look like an ordinary credit. rc 137 is therefore a fault here.
    if [ "$rc" -eq 137 ] || [ "$rc" -eq 138 ]; then ARM_STATE=FAULT; return $rc; fi
    if grep -Eq "$FAULT_RE" "$LOG"; then ARM_STATE=FAULT; return $rc; fi
    # h1222 phase 4a: an arm that reset the card can still exit rc 1 (t1c,
    # 2026-12-03) -- the d2h wait=-1 or a failed destination readback is the fault.
    if grep -Eq 'rx (to-out|C-out|pdma-out) .*wait=-1' "$LOG" || grep -q 'readback=0' "$LOG"; then
        ARM_STATE=FAULT
        return $rc
    fi
    # the witnesses, decoded: ARM_FILL needs EVERY active destination to match
    case "$cell" in
        tpc)      { grep -q 'TPC to: NONVACUOUS-MATCH' "$LOG"; } && ARM_FILL=yes || ARM_FILL=no ;;
        mme)      { grep -q 'MME C: NONVACUOUS-MATCH' "$LOG"; } && ARM_FILL=yes || ARM_FILL=no ;;
        mix)      { grep -q 'MME C: NONVACUOUS-MATCH' "$LOG" && grep -q 'TPC to: NONVACUOUS-MATCH' "$LOG"; } && ARM_FILL=yes || ARM_FILL=no ;;
        pdma_sig) { grep -q 'MME C: NONVACUOUS-MATCH' "$LOG" && grep -q 'TPC to: NONVACUOUS-MATCH' "$LOG" && grep -q 'PDMA dst: NONVACUOUS-MATCH' "$LOG"; } && ARM_FILL=yes || ARM_FILL=no ;;
        *) ARM_FILL=no ;;
    esac
    if grep -q "VERDICT cell=${cell}: bar_wait=0 " "$LOG" && grep -q -- '-> RETIRES' "$LOG"; then
        ARM_CREDIT=yes
    else
        ARM_CREDIT=no
    fi
    ARM_STATE=DONE
    return $rc
}

summary() { # $1 = arm
    local verdict
    verdict="$(grep -m1 'VERDICT cell=' "$ARM_LOG" | sed 's/.*-> //')"
    [ -n "$verdict" ] || verdict="$(grep -m1 'seq VERDICT' "$ARM_LOG" | sed 's/.*-> //')"
    [ -n "$verdict" ] || verdict="$(grep -m1 'wait VERDICT' "$ARM_LOG" | sed 's/.*-> //')"
    [ -n "$verdict" ] || verdict="<none>"
    echo "h1222 $1: fill=$ARM_FILL credit=$ARM_CREDIT verdict=$verdict"
}

summary2() { # $1 = arm, $2 = rc
    local verdict
    verdict="$(grep -m1 'VERDICT cell=' "$ARM_LOG" | sed 's/.*-> //')"
    [ -n "$verdict" ] || verdict="<none>"
    echo "h1222 $1: fill=$ARM_FILL credit=$ARM_CREDIT rc=$2 verdict=$verdict"
}

summary4() { # $1 = arm, $2 = rc ; adds the sync-object witness
    local verdict sob
    verdict="$(grep -m1 'VERDICT cell=' "$ARM_LOG" | sed 's/.*-> //')"
    [ -n "$verdict" ] || verdict="<none>"
    sob="$(grep -oE '\[H1222\] TPC SOB .*delta=-?[0-9]+' "$ARM_LOG" | tail -1 | sed 's/.*delta=//')"
    [ -n "$sob" ] || sob="-"
    echo "h1222 $1: fill=$ARM_FILL credit=$ARM_CREDIT rc=$2 verdict=$verdict sob=$sob"
}

expect_for() { # $1 = ladder2/ladder3/ladder4 arm
    case "$1" in
        tnop)  echo "FORM=2 NOP16, CPUS=1, OPCODE=5, TARGET=25 -- NO credit, bar_wait=-2, no fault (one engine cannot reach 25)" ;;
        tnop2) echo "FORM=2 NOP16, CPUS=1, OPCODE=5, TARGET=2 -- credit, no fault; destination not written" ;;
        twreg) echo "FORM=3 WREG_BULK, CPUS=1, OPCODE=5, TARGET=2 -- credit, no fault; destination not written" ;;
        t1b)   echo "FORM=1, CPUS=1, OPCODE=5, TARGET=2 -- credit, destination 256/256" ;;
        t1c)   echo "FORM=1, CPUS=1, OPCODE=5, CMD=0x0F, TARGET=2 -- credit, destination 256/256, no fault" ;;
        t1c2)  echo "FORM=1, CPUS=1, OPCODE=5, CMD=0x0F, TARGET=2 -- credit, destination 256/256, no fault (repeat)" ;;
        t1d)   echo "FORM=1, CPUS=1, OPCODE=5, CMD=0x0F, SO_INDEX=0x400, TARGET=2 -- credit, destination 256/256, no fault" ;;
        t1d2)  echo "FORM=1, CPUS=1, OPCODE=5, CMD=0x0F, SO_INDEX=0x400, TARGET=2 -- credit, destination 256/256, no fault (repeat)" ;;
        t1e)   echo "FORM=1, CPUS=1, OPCODE=5, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=2 -- credit, destination 256/256; SOB delta 1 if cpu 0 addresses one engine, 24 if every ARC ran the kernel" ;;
        t1pad) echo "FORM=1, CPUS=1, OPCODE=5, CMD=0x0F, PAD=1600, SO_INDEX=0x400, TARGET=2 -- credit, destination 256/256" ;;
        t3n)   echo "FORM=1, CPUS=24, OPCODE=5, CMD=0x0F, SO_INDEX=0x400, TARGET=25 -- credit, destination filled" ;;
        t3x)   echo "FORM=1, CPUS=24, OPCODE=5, CMD=0x0F, SO_INDEX=0x400, TARGET=577 -- NO credit, bar_wait=-2, no fault" ;;
        mix1)       echo "CELL=mix, OPCODE=5, CPUS=1, FORM=1, CMD=0x0F, SO_INDEX=0x401, ABN=2, TARGET=29 -- MME + one TPC engine in one program, one credit, both destinations filled" ;;
        mix24)      echo "CELL=mix, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x401, ABN=2, TARGET=29 -- MME + 24 TPC engines in one program, one credit, both destinations filled" ;;
        mix24_pdma) echo "CELL=pdma_sig, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x401, ABN=2, TARGET=29 -- MME + 24 TPC engines + a signal_to_cg PDMA packet, two credits, all three destinations filled" ;;
        mix24_rep4) echo "CELL=mix, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x401, ABN=2, TARGET=29, REPS=4 -- four back-to-back mixed launches in one scal session, each one credit, both destinations filled" ;;
        mix1_tx)       echo "CELL=mix, H2D=1, OPCODE=5, CPUS=1, FORM=1, CMD=0x0F, SO_INDEX=0x401, ABN=2, TARGET=29 -- MME + one TPC engine, H2D on pdma_tx0, one credit, both destinations filled" ;;
        mix24_rep4_tx) echo "CELL=mix, H2D=1, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x401, ABN=2, TARGET=29, REPS=4 -- four back-to-back mixed launches, H2D + every refill on pdma_tx0 (the ladder5 failure's fix: the compute0 signal stopped crediting), each one credit, both destinations filled" ;;
        mix24_pdma_tx) echo "CELL=pdma_sig, H2D=1, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x401, ABN=2, TARGET=29 -- MME + 24 TPC engines + a signal_to_cg PDMA packet in one compute0 program, H2D on pdma_tx0; the program's own signal_to_cg is unaffected by H2D=1, so this arm is pre-registered CLOSE on its credit count" ;;
        mme_vl)         echo "CELL=mme, H2D=1, ABN=1, TARGET=5, LIFECYCLE=1 -- single-launch control under the vendor per-launch lifecycle (leading alloc(1,1), no trailing release): does the FIRST launch retire at all?" ;;
        mix24_rep4_vl)  echo "CELL=mix, H2D=1, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x401, ABN=2, TARGET=29, REPS=4, LIFECYCLE=1 -- four back-to-back mixed launches under the vendor per-launch lifecycle, each one credit, both destinations filled" ;;
        mix24_rep4_chk) echo "CELL=mix, H2D=1, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x401, ABN=2, TARGET=29, REPS=4, LIFECYCLE=0, REP_ALIGN=1 -- E1 lifecycle with every rep's program at a fresh 256-B scheduler chunk (the secondary discriminator); each one credit, both destinations filled" ;;
        t24_rep2_vl)       echo "CELL=tpc, ABN=1, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x400, TARGET=25, REPS=2, H2D=1, LIFECYCLE=1, B2B=0 -- TPC-only re-dispatch control under the vendor lifecycle: does the 24-engine static list execute on rep 2 without the no-fence bit?" ;;
        t24_rep2_vl_b2b)   echo "CELL=tpc, ABN=1, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x400, TARGET=25, REPS=2, H2D=1, LIFECYCLE=1, B2B=1 -- the same with b2b_exec_with_no_fence on the leading alloc barrier: does rep 2's TPC list execute?" ;;
        mix24_rep2_vl_b2b) echo "CELL=mix, ABN=2, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x401, TARGET=29, REPS=2, H2D=1, LIFECYCLE=1, B2B=1 -- MME + 24 TPC engines with the no-fence bit; expect RETIRES, and rep 2's TPC destination is the discriminator" ;;
        t1_rep1_nb)  echo "CELL=tpc, ABN=1, OPCODE=5, CPUS=1, FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, H2D=1, BARRIERS=1, WAIT=1 -- barrier-less Direct form, single launch: does the TPC static list execute and does the SOB wait see 1?" ;;
        t1_rep2_nb)  echo "CELL=tpc, ABN=1, OPCODE=5, CPUS=1, FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, REPS=2, H2D=1, BARRIERS=1, WAIT=1 -- barrier-less, two launches: does the TPC static list execute a SECOND time? (SOB should advance by 2)" ;;
        t24_rep2_nb) echo "CELL=tpc, ABN=1, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, REPS=2, H2D=1, BARRIERS=1, WAIT=1 -- barrier-less, 24 engines, two launches (SOB should advance by 12)" ;;
        mix24_rep2_y1) echo "CELL=mix, ABN=2, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x401, SO_MSG=0x80000001, TARGET=29, REPS=2, H2D=1, LIFECYCLE=1, YIELD=1, BARRIERS=0, WAIT=0 -- mixed 2-rep control with the yield bit on the LAST static descriptor: does rep 2's TPC list execute?" ;;
        mix24_rep2_y2) echo "CELL=mix, ABN=2, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x401, SO_MSG=0x80000001, TARGET=29, REPS=2, H2D=1, LIFECYCLE=1, YIELD=2, BARRIERS=0, WAIT=0 -- the same with the dynamic chunk's switch NOP also yielding" ;;
        t24_rep2_y2)   echo "CELL=tpc, ABN=1, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, REPS=2, H2D=1, BARRIERS=1, WAIT=1, YIELD=2 -- barrier-less, both yield bits: does the TPC static list execute a SECOND time? (SOB should advance by 12)" ;;
        t1_rep2_d7)  echo "CELL=tpc, ABN=1, OPCODE=5, CPUS=1, FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, REPS=2, H2D=1, BARRIERS=1, WAIT=1, LISTFORM=7 -- ladder9's barrier-less TPC arm with all three list reshapes (padding-only static end, dynamic one-NOP switch/yield, index 6): does the static list re-dispatch without re-upload?" ;;
        t1_rep2_d1)  echo "CELL=tpc, ABN=1, OPCODE=5, CPUS=1, FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, REPS=2, H2D=1, BARRIERS=1, WAIT=1, LISTFORM=1 -- only the static end becomes ONE padding NOP (no switch-CQ NOP)" ;;
        t1_rep2_d2)  echo "CELL=tpc, ABN=1, OPCODE=5, CPUS=1, FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, REPS=2, H2D=1, BARRIERS=1, WAIT=1, LISTFORM=2 -- only the descriptors move to address index 6 with a one-base recipe update" ;;
        t1_rep2_d4)  echo "CELL=tpc, ABN=1, OPCODE=5, CPUS=1, FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, REPS=2, H2D=1, BARRIERS=1, WAIT=1, LISTFORM=4 -- only the dynamic chunk becomes ONE switch/yield NOP" ;;
        t24_rep2_d7) echo "CELL=tpc, ABN=1, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, REPS=2, H2D=1, BARRIERS=1, WAIT=1, LISTFORM=7 -- the all-reshapes form at 24 engines (SOB should advance by 12)" ;;
        t24_rep2_d1) echo "CELL=tpc, ABN=1, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, REPS=2, H2D=1, BARRIERS=1, WAIT=1, LISTFORM=1 -- only the static end becomes ONE padding NOP, at 24 engines (SOB should advance by 12)" ;;
        mix24_rep2_d1) echo "CELL=mix, ABN=2, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x401, SO_MSG=0x80000001, TARGET=29, REPS=2, H2D=1, LIFECYCLE=0, BARRIERS=1, WAIT=1, LISTFORM=1 -- the mixed cell with only the padding-only static end reshaped: does the TPC static list execute on rep 2 (and does the MME re-run)?" ;;
        t24_rep2_vl_d1) echo "CELL=tpc, ABN=1, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x400, TARGET=25, REPS=2, H2D=1, LIFECYCLE=1, BARRIERS=0, WAIT=0, LISTFORM=1 -- ladder8's t24_rep2_vl control (rep 2 credited but the TPC destination stayed at its sentinel) plus ONLY the padding-only static end: does rep 2's TPC list execute AND credit the completion group? the verdict is the two `rep [12]/2:` lines' tpc_ok and the `TPC to:` line" ;;
        mix24_rep2_vl_d1) echo "CELL=mix, ABN=2, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x401, SO_MSG=0x80000001, TARGET=29, REPS=2, H2D=1, LIFECYCLE=1, BARRIERS=0, WAIT=0, LISTFORM=1 -- the same question in the mixed MME + 24-TPC cell under the vendor lifecycle: rep 2's `mme_ok= tpc_ok=` and both destinations" ;;
        t24_rep4_d1) echo "CELL=tpc, ABN=1, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, REPS=4, H2D=1, BARRIERS=1, WAIT=1, LISTFORM=1 -- ladder11's passing t24_rep2_d1 with FOUR launches: does the static list re-dispatch on reps 3 and 4? (the SOB should advance by 24; every `rep N/4:` line should carry bar_wait=0 tpc_ok=1)" ;;
        mix24_rep4_d1) echo "CELL=mix, ABN=2, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x401, SO_MSG=0x80000001, TARGET=29, REPS=4, H2D=1, LIFECYCLE=0, BARRIERS=1, WAIT=1, LISTFORM=1 -- four mixed launches with every H2D and every per-rep sentinel refill on pdma_tx0: does every rep re-run both halves (ladder5's rep-2 refill death must not repeat)?" ;;
        mix24_rep4_vl_d1) echo "CELL=mix, ABN=2, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x401, SO_MSG=0x80000001, TARGET=29, REPS=4, H2D=1, LIFECYCLE=1, BARRIERS=0, WAIT=0, LISTFORM=1 -- four mixed launches under the vendor per-launch lifecycle with a completion-group credit each: the full backend shape; every `rep N/4:` line should carry bar_wait=0 mme_ok=1 tpc_ok=1 pdma_ok=1" ;;
        c1_sram)      echo "CELL=mix, ABN=2, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x401, SO_MSG=0x80000001, TARGET=29, REPS=4, H2D=1, LIFECYCLE=1, BARRIERS=0, WAIT=0, LISTFORM=1, CBHOME=1 -- the mix24_rep4_vl_d1 backend shape with the TPC CBs and recipe region in the launcher's SRAM window (sram_base+0x1000): does the engine fetch a static descriptor's CB from hlthunk SRAM, with the MME's CB/recipe base still in the scal DRAM region, four launches, one credit each?" ;;
        c1_sram_t)    echo "CELL=tpc, ABN=1, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, REPS=2, H2D=1, BARRIERS=1, WAIT=1, LISTFORM=1, CBHOME=1 -- the same SRAM CB fetch question TPC-only and barrier-less (the dcore-0 SOB wait is the verdict), two launches: isolates the fetch from the completion-group credit question" ;;
        c1_multidesc) echo "CELL=tpc, ABN=1, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, REPS=1, H2D=1, BARRIERS=1, WAIT=1, LISTFORM=1, MULTIDESC=1 -- every descriptor cpu=0, each keeping its own CB and destination slice: do all 24 destinations fill and does the dcore-0 SOB advance by 24 instead of 6 (one engine executed N descriptors)?" ;;
        c1_pereng)    echo "CELL=tpc, ABN=1, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, REPS=1, H2D=1, BARRIERS=1, WAIT=1, LISTFORM=1, PERENG=1 -- one DISPATCH_COMPUTE_ECB_LIST_V3 per engine, each naming its own 1-descriptor static list and its own dynamic list: can one dispatch program name 24 per-engine lists and start them together? (program > 256 B spans scheduler chunks; the dest check is the verdict)" ;;
        t1_pend) echo "CELL=tpc, ABN=1, OPCODE=5, CPUS=1, FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, H2D=1, BARRIERS=1, WAIT=1, QMREAD=1, PENDING=1 -- ladder9's barrier-less single launch, then ONE legacy hlthunk TPC CS on qid 20 left pending under scal_init: does the CS stay BUSY, does the descriptor SOB move (work ran), and what are cp_ext_switch / arc_cq_cfg0 / cq_cfg0[4] / TPC STATUS at that moment?" ;;
        t1_pend_f1) echo "CELL=tpc, ABN=1, OPCODE=5, CPUS=1, FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, H2D=1, BARRIERS=1, WAIT=1, QMREAD=1, PENDING=1, FORCE_QMAN=1 -- t1_pend plus ONE legacy register-write CB on qid 20 forcing cp_ext_switch to 0 BEFORE the legacy TPC CS: does the CS still stay BUSY (read the [H1222] FORCE verdict line)?" ;;
        t1_pend_f8) echo "CELL=tpc, ABN=1, OPCODE=5, CPUS=1, FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, H2D=1, BARRIERS=1, WAIT=1, QMREAD=1, PENDING=1, FORCE_QMAN=8 -- t1_pend plus ONE legacy register-write CB on qid 20 writing scal's OWN resetQMANs values (cp_ext_switch=0 twice, arc_cq_cfg0=1, cq_cfg0[4]=1) BEFORE the legacy TPC CS: does the register-write submission itself complete (force_cs=), and does the TPC CS complete? (read the [H1222] FORCE verdict line)" ;;
        t1_pend_f7) echo "CELL=tpc, ABN=1, OPCODE=5, CPUS=1, FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, H2D=1, BARRIERS=1, WAIT=1, QMREAD=1, PENDING=1, FORCE_QMAN=7 -- t1_pend plus ONE legacy register-write CB on qid 20 forcing cp_ext_switch, arc_cq_cfg0 and cq_cfg0[4] all to 0 BEFORE the legacy TPC CS (read the [H1222] FORCE verdict line)" ;;
        t1_pend_pqc) echo "CELL=tpc, ABN=1, OPCODE=5, CPUS=1, FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, H2D=1, BARRIERS=1, WAIT=1, QMREAD=1, PENDING=1, PQCREAD=1 -- t1_pend plus the TPC0 QMAN PQC block and the DCORE0 sync-manager SOB/MON pair read before/after scal_init and at the pending moment: is PQC_CFG.en set, is PQC_PI advancing, does PQC_STS show a completion in flight, and does the reserved SOB equal the job count?" ;;
        t1_pend_sob) echo "CELL=tpc, ABN=1, OPCODE=5, CPUS=1, FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, H2D=1, BARRIERS=1, WAIT=1, QMREAD=1, PENDING=1, PQCREAD=1, SOBDUMP=1 -- t1_pend plus the driver's 64 reserved completion sync objects read before/after scal_init and at the pending moment: does any object hold an increment (which index, and does it equal seq & 63) although the driver's monitor saw nothing?" ;;
        c2_b2b)       echo "CELL=tpc, ABN=1, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, REPS=1, H2D=1, BARRIERS=1, WAIT=1, LISTFORM=1, B2B=1 -- ONE scheduler program with TWO dispatch packets, P then C, no host wait between them: is to2 6.0 on every element (P executed first), and does the dcore-0 SOB advance by 12?" ;;
        c2_b2b_plant) echo "CELL=tpc, ABN=1, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, REPS=1, H2D=1, BARRIERS=1, WAIT=1, LISTFORM=1, B2B=2 -- the PLANT: the same two dispatches C then P; if the scheduler preserves program order C reads the -1 sentinel and to2 is 1.25, if to2 is still 6.0 the scheduler reorders/overlaps them" ;;
        c2_b2b_p)     echo "CELL=tpc, ABN=1, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, REPS=1, H2D=1, BARRIERS=1, WAIT=1, LISTFORM=1, B2B=3 -- P alone (control): to is 3.75, to2 stays the -1 sentinel, dcore-0 SOB advances by 6" ;;
        c2_b2b_c)     echo "CELL=tpc, ABN=1, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, TARGET=25, REPS=1, H2D=1, BARRIERS=1, WAIT=1, LISTFORM=1, B2B=4 -- C alone (control): to stays the -1 sentinel, to2 is 1.25 (what the consumer reads without a producer), dcore-0 SOB advances by 6" ;;
        u0) echo "UNIT=1 (U0 control): cell=tpc, OPCODE=5, CPUS=24, FORM=1, CMD=0x0F, SO_INDEX=0x400, SO_MSG=0x80000001, BARRIERS=1, WAIT=1 -- the unit's own two-list pass (P then C) at the proven DRAM list home and CB placement: to=3.75, to2=6.0, dcore-0 SOB +12" ;;
        u1) echo "UNIT=2 (U1): the unit's lists move to the scal stream's ECB area (ecb_area/ecb_area_core_addr); CBs and recipe base stay at the proven home/placement: if the list home is the wall, to/to2 stay -1 and the SOB does not move" ;;
        u2) echo "UNIT=3 (U2): the CBs are packed from offset 0 on the launcher's 64-B granule and the packed area's base is the registered recipe base (the failing pass's placement); to/to2 and the SOB are the verdict" ;;
        u3) echo "UNIT=4 (U3): the CBs are padded to the launcher's sizes (P0 1664 B, C0 3200 B, the latter on a 4-KiB consumer stride) at the proven home/placement; to/to2 and the SOB are the verdict" ;;
        u5) echo "UNIT=5 (U5): the proven U0 pass PLUS the A3 scal_copy transport (GGML_GAUDI_SCAL_COPY=1, pdma_tx0 cg 6 / pdma_rx0 cg 3): one 4-KiB h2d + d2h BEFORE the pass (control) and AGAIN after it, each printing rc and elapsed us; if the copy transport is the wall, the pre pair succeeds and the post pair fails with scal-copy's own completion-wait line" ;;
        u6) echo "UNIT=6 (U6): the clean copy arm -- ONE scal_copy object for the pre pair, the post pair and both readbacks, with NO setStreamBuffer rebind (U5's post timeout is explained by the rebind, not the compute submit): the proven U0 pass runs between the pairs; the four calls' rc/us and both diff tallies are the verdict" ;;
        u7) echo "UNIT=7 (U7): the proven U0 two-list pass through the unit's OWN submit route (scal_tpc_pass_submit: adopt the operand shim, the unit's scal_dram list home staged by the session's cached copy transport, register_ring + submit_packet + the ACP PI doorbell) instead of the rung's compute0 submit; the unit's returned plan/boolean and the U0-style SOB +12 / destination readback / RETIRES verdict decide it; stream id 31 by default, 0 only if 31 retires" ;;
    esac
}

ladder2() {
    local arm rc
    for arm in tnop tnop2 twreg t1b t1pad t3n t3x; do
        echo "h1222 ladder2 $arm expect: $(expect_for "$arm")"
        ARM_FILL=no
        ARM_CREDIT=no
        ARM_STATE=DONE
        run_arm "$arm"; rc=$?
        summary2 "$arm" "$rc"
        if [ "$ARM_STATE" != DONE ]; then
            echo "h1222 LADDER2 STOP after $arm ($ARM_STATE)" >&2
            exit 2
        fi
        if ! grep -q 'VERDICT cell=' "$ARM_LOG"; then
            echo "h1222 LADDER2 STOP after $arm (no VERDICT)" >&2
            exit 2
        fi
    done
    echo "h1222 LADDER2 COMPLETE"
    exit 0
}

ladder3() {
    local arm rc
    for arm in t1c t1pad t3n t3x t1c2; do
        echo "h1222 ladder3 $arm expect: $(expect_for "$arm")"
        ARM_FILL=no
        ARM_CREDIT=no
        ARM_STATE=DONE
        run_arm "$arm"; rc=$?
        summary2 "$arm" "$rc"
        if [ "$ARM_STATE" != DONE ]; then
            echo "h1222 LADDER3 STOP after $arm ($ARM_STATE)" >&2
            exit 2
        fi
        if ! grep -q 'VERDICT cell=' "$ARM_LOG"; then
            echo "h1222 LADDER3 STOP after $arm (no VERDICT)" >&2
            exit 2
        fi
    done
    echo "h1222 LADDER3 COMPLETE"
    exit 0
}

ladder4() {
    local arm rc
    for arm in t1d t1e t1pad t3n t3x t1d2; do
        echo "h1222 ladder4 $arm expect: $(expect_for "$arm")"
        ARM_FILL=no
        ARM_CREDIT=no
        ARM_STATE=DONE
        run_arm "$arm"; rc=$?
        summary4 "$arm" "$rc"
        if [ "$ARM_STATE" != DONE ]; then
            echo "h1222 LADDER4 STOP after $arm ($ARM_STATE)" >&2
            exit 2
        fi
        if ! grep -q 'VERDICT cell=' "$ARM_LOG"; then
            echo "h1222 LADDER4 STOP after $arm (no VERDICT)" >&2
            exit 2
        fi
    done
    echo "h1222 LADDER4 COMPLETE"
    exit 0
}

ladder5() {
    local arm rc verdict
    for arm in mix1 mix24 mix24_pdma mix24_rep4; do
        echo "h1222 ladder5 $arm expect: $(expect_for "$arm")"
        ARM_FILL=no
        ARM_CREDIT=no
        ARM_STATE=DONE
        run_arm "$arm"; rc=$?
        summary2 "$arm" "$rc"
        if [ "$ARM_STATE" != DONE ]; then
            echo "h1222 LADDER5 STOP after $arm ($ARM_STATE)" >&2
            exit 2
        fi
        verdict="$(grep -m1 'VERDICT cell=' "$ARM_LOG" | sed 's/.*-> //')"
        if [ -z "$verdict" ]; then
            echo "h1222 LADDER5 STOP after $arm (no VERDICT)" >&2
            exit 2
        fi
        if [ "$verdict" != RETIRES ]; then
            echo "h1222 LADDER5 STOP after $arm (verdict $verdict, want RETIRES)" >&2
            exit 2
        fi
    done
    echo "h1222 LADDER5 COMPLETE"
    exit 0
}

ladder6() {
    local arm rc verdict
    # A CLOSE is NOT a stop here: mix24_pdma_tx is pre-registered to CLOSE on its
    # credit count. Only a device FAULT (ARM_STATE != DONE) or a missing VERDICT
    # line ends the ladder.
    for arm in mix1_tx mix24_rep4_tx mix24_pdma_tx; do
        echo "h1222 ladder6 $arm expect: $(expect_for "$arm")"
        ARM_FILL=no
        ARM_CREDIT=no
        ARM_STATE=DONE
        run_arm "$arm"; rc=$?
        summary2 "$arm" "$rc"
        if [ "$ARM_STATE" != DONE ]; then
            echo "h1222 LADDER6 STOP after $arm ($ARM_STATE)" >&2
            exit 2
        fi
        verdict="$(grep -m1 'VERDICT cell=' "$ARM_LOG" | sed 's/.*-> //')"
        if [ -z "$verdict" ]; then
            echo "h1222 LADDER6 STOP after $arm (no VERDICT)" >&2
            exit 2
        fi
    done
    echo "h1222 LADDER6 COMPLETE"
    exit 0
}

ladder7() {
    local arm rc verdict reps_ok
    # A CLOSE is not a stop here either -- but a device FAULT (ARM_STATE != DONE)
    # or a missing VERDICT line is. The ladder succeeds as soon as one of the
    # rep4 arms RETIRES with four `[H1222] rep k/4: ... bar_wait=0 mme_ok=1
    # tpc_ok=1` lines (that is the answer the ladder is looking for).
    for arm in mme_vl mix24_rep4_vl mix24_rep4_chk; do
        echo "h1222 ladder7 $arm expect: $(expect_for "$arm")"
        ARM_FILL=no
        ARM_CREDIT=no
        ARM_STATE=DONE
        run_arm "$arm"; rc=$?
        summary2 "$arm" "$rc"
        if [ "$ARM_STATE" != DONE ]; then
            echo "h1222 LADDER7 STOP after $arm ($ARM_STATE)" >&2
            exit 2
        fi
        verdict="$(grep -m1 'VERDICT cell=' "$ARM_LOG" | sed 's/.*-> //')"
        if [ -z "$verdict" ]; then
            echo "h1222 LADDER7 STOP after $arm (no VERDICT)" >&2
            exit 2
        fi
        if [ "$verdict" = RETIRES ] && { [ "$arm" = mix24_rep4_vl ] || [ "$arm" = mix24_rep4_chk ]; }; then
            reps_ok="$(grep -cE '^\[H1222\] rep [0-9]+/4: bar_wait=0 .*mme_ok=1 tpc_ok=1' "$ARM_LOG")"
            if [ "${reps_ok:-0}" -eq 4 ]; then
                echo "h1222 LADDER7 COMPLETE ($arm RETIRES: four reps, one credit each, both destinations filled)"
                exit 0
            fi
        fi
    done
    echo "h1222 LADDER7 COMPLETE"
    exit 0
}

ladder8() {
    local arm rc verdict reps_ok
    # A CLOSE is NOT a stop here: the TPC-only control is expected to be the
    # informative arm. Only a device FAULT (ARM_STATE != DONE) or a missing
    # VERDICT line ends the ladder. PASS as soon as an arm RETIRES with BOTH
    # `[H1222] rep [12]/2: ... bar_wait=0 ... mme_ok=1 tpc_ok=1` lines -- i.e.
    # the second launch's TPC static list executed.
    for arm in t24_rep2_vl t24_rep2_vl_b2b mix24_rep2_vl_b2b; do
        echo "h1222 ladder8 $arm expect: $(expect_for "$arm")"
        ARM_FILL=no
        ARM_CREDIT=no
        ARM_STATE=DONE
        run_arm "$arm"; rc=$?
        summary2 "$arm" "$rc"
        if [ "$ARM_STATE" != DONE ]; then
            echo "h1222 LADDER8 STOP after $arm ($ARM_STATE)" >&2
            exit 2
        fi
        verdict="$(grep -m1 'VERDICT cell=' "$ARM_LOG" | sed 's/.*-> //')"
        if [ -z "$verdict" ]; then
            echo "h1222 LADDER8 STOP after $arm (no VERDICT)" >&2
            exit 2
        fi
        if [ "$verdict" = RETIRES ]; then
            reps_ok="$(grep -cE '^\[H1222\] rep [12]/2: bar_wait=0 .*mme_ok=1 tpc_ok=1' "$ARM_LOG")"
            if [ "${reps_ok:-0}" -eq 2 ]; then
                echo "h1222 LADDER8 PASS ($arm)"
                exit 0
            fi
        fi
    done
    echo "h1222 LADDER8 COMPLETE"
    exit 0
}

ladder9() {
    local arm rc verdict reps_ok
    # The barrier-less Direct form, metered on the TPC descriptor's dcore-0 SOB.
    # A device FAULT (ARM_STATE != DONE) or a missing VERDICT line ends the
    # ladder. PASS as soon as a rep2 arm RETIRES with BOTH
    # `[H1222] rep [12]/2: ... bar_wait=0 ... mme_ok=1 tpc_ok=1` lines -- i.e.
    # the TPC static list executed a SECOND time with no barrier at all.
    for arm in t1_rep1_nb t1_rep2_nb t24_rep2_nb; do
        echo "h1222 ladder9 $arm expect: $(expect_for "$arm")"
        ARM_FILL=no
        ARM_CREDIT=no
        ARM_STATE=DONE
        run_arm "$arm"; rc=$?
        summary2 "$arm" "$rc"
        if [ "$ARM_STATE" != DONE ]; then
            echo "h1222 LADDER9 STOP after $arm ($ARM_STATE)" >&2
            exit 2
        fi
        verdict="$(grep -m1 'VERDICT cell=' "$ARM_LOG" | sed 's/.*-> //')"
        if [ -z "$verdict" ]; then
            echo "h1222 LADDER9 STOP after $arm (no VERDICT)" >&2
            exit 2
        fi
        if [ "$verdict" = RETIRES ]; then
            reps_ok="$(grep -cE '^\[H1222\] rep [12]/2: bar_wait=0 .*mme_ok=1 tpc_ok=1' "$ARM_LOG")"
            if [ "${reps_ok:-0}" -eq 2 ]; then
                echo "h1222 LADDER9 PASS ($arm)"
                exit 0
            fi
        fi
    done
    echo "h1222 LADDER9 COMPLETE"
    exit 0
}

ladder10() {
    local arm rc verdict reps_ok
    # The yield bit on the two-chunk TPC lists. A device FAULT (ARM_STATE != DONE)
    # or a missing VERDICT line ends the ladder. PASS as soon as an arm RETIRES
    # with BOTH `[H1222] rep [12]/2: ... bar_wait=0 ... mme_ok=1 tpc_ok=1` lines
    # -- i.e. the second launch's TPC static list executed with the yield bit set.
    for arm in mix24_rep2_y1 mix24_rep2_y2 t24_rep2_y2; do
        echo "h1222 ladder10 $arm expect: $(expect_for "$arm")"
        ARM_FILL=no
        ARM_CREDIT=no
        ARM_STATE=DONE
        run_arm "$arm"; rc=$?
        summary2 "$arm" "$rc"
        if [ "$ARM_STATE" != DONE ]; then
            echo "h1222 LADDER10 STOP after $arm ($ARM_STATE)" >&2
            exit 2
        fi
        verdict="$(grep -m1 'VERDICT cell=' "$ARM_LOG" | sed 's/.*-> //')"
        if [ -z "$verdict" ]; then
            echo "h1222 LADDER10 STOP after $arm (no VERDICT)" >&2
            exit 2
        fi
        if [ "$verdict" = RETIRES ]; then
            reps_ok="$(grep -cE '^\[H1222\] rep [12]/2: bar_wait=0 .*mme_ok=1 tpc_ok=1' "$ARM_LOG")"
            if [ "${reps_ok:-0}" -eq 2 ]; then
                echo "h1222 LADDER10 PASS ($arm)"
                exit 0
            fi
        fi
    done
    echo "h1222 LADDER10 COMPLETE"
    exit 0
}

ladder11() {
    local arm rc verdict reps_ok
    # The two TPC chunks reshaped toward GaudiInfer's Direct form. A device FAULT
    # (ARM_STATE != DONE) or a missing VERDICT line ends the ladder. PASS as soon
    # as an arm RETIRES with BOTH `[H1222] rep [12]/2: ... bar_wait=0 ...
    # mme_ok=1 tpc_ok=1` lines -- i.e. the second launch's TPC static list
    # executed with the reshaped lists.
    for arm in t1_rep2_d7 t1_rep2_d1 t1_rep2_d2 t1_rep2_d4 t24_rep2_d7; do
        echo "h1222 ladder11 $arm expect: $(expect_for "$arm")"
        ARM_FILL=no
        ARM_CREDIT=no
        ARM_STATE=DONE
        run_arm "$arm"; rc=$?
        summary2 "$arm" "$rc"
        if [ "$ARM_STATE" != DONE ]; then
            echo "h1222 LADDER11 STOP after $arm ($ARM_STATE)" >&2
            exit 2
        fi
        verdict="$(grep -m1 'VERDICT cell=' "$ARM_LOG" | sed 's/.*-> //')"
        if [ -z "$verdict" ]; then
            echo "h1222 LADDER11 STOP after $arm (no VERDICT)" >&2
            exit 2
        fi
        if [ "$verdict" = RETIRES ]; then
            reps_ok="$(grep -cE '^\[H1222\] rep [12]/2: bar_wait=0 .*mme_ok=1 tpc_ok=1' "$ARM_LOG")"
            if [ "${reps_ok:-0}" -eq 2 ]; then
                echo "h1222 LADDER11 PASS ($arm)"
                exit 0
            fi
        fi
    done
    echo "h1222 LADDER11 COMPLETE"
    exit 0
}

# ---- ladder12: the pending-moment read (2026-12-04) -------------------------
# ONE arm, ONE container, reset-bearing by design: after the rung's own
# barrier-less TPC launch and verdict, the probe submits a LEGACY hlthunk TPC CS
# on qid 20 and reads the TPC0 QMAN handshake registers while it is pending.
# The verdict is NOT a ladder exit code -- it is the three lines in the log
# (`legacy TPC CS: ... status=`, `legacy TPC SOB: ... delta=`, `qmread pending:`)
# plus the kernel journal, and the orchestrator reads both. This arm therefore
# never runs more than once per container and never loops.
ladder12() {
    local arm=t1_pend rc verdict
    echo "h1222 ladder12 $arm expect: $(expect_for "$arm")"
    ARM_FILL=no
    ARM_CREDIT=no
    ARM_STATE=DONE
    run_arm "$arm"; rc=$?
    summary2 "$arm" "$rc"
    if [ "$ARM_STATE" != DONE ]; then
        echo "h1222 LADDER12 STOP after $arm ($ARM_STATE) -- read journalctl -k" >&2
        exit 2
    fi
    echo "h1222 LADDER12 COMPLETE -- read the [H1222] pending lines in $ARM_LOG"
    exit 0
}

# ---- ladder13: force the QMAN handshake registers (2026-12-06) --------------
# ONE arm, ONE container, reset-bearing by design. After the rung's own
# barrier-less TPC launch and verdict, the probe submits ONE legacy
# register-write CB on qid 20 forcing cp_ext_switch (and, in the f7 arm,
# arc_cq_cfg0 + cq_cfg0[4]) to 0, then the SAME legacy TPC CS that stayed BUSY
# on 2026-12-04. The verdict is the [H1222] FORCE verdict line plus the kernel
# journal, not a ladder exit code -- the orchestrator reads both. Never two
# arms in one container, never a loop.
ladder13() {
    local arm=t1_pend_f1 rc
    echo "h1222 ladder13 $arm expect: $(expect_for "$arm")"
    ARM_FILL=no
    ARM_CREDIT=no
    ARM_STATE=DONE
    run_arm "$arm"; rc=$?
    summary2 "$arm" "$rc"
    if [ "$ARM_STATE" != DONE ]; then
        echo "h1222 LADDER13 STOP after $arm ($ARM_STATE) -- read journalctl -k" >&2
        exit 2
    fi
    echo "h1222 LADDER13 COMPLETE -- read the [H1222] FORCE verdict line in $ARM_LOG"
    exit 0
}

# ---- ladder15: the PQC block and the reserved SOB/MON pair (2026-12-06) -----
# ONE arm, ONE container, reset-bearing by design: t1_pend plus
# GAUDI_H1222_PQCREAD=1, which reads the TPC0 QMAN completion block (PQC) and
# the DCORE0 sync manager's reserved SOB/MON pair before scal_init, right after
# it, and while the legacy TPC CS is pending. The verdict is NOT a ladder exit
# code -- it is the `[H1222] pqcread pending:` line plus the kernel journal,
# and the orchestrator reads both. Never two arms in one container, never a loop.
ladder15() {
    local arm=t1_pend_pqc rc
    echo "h1222 ladder15 $arm expect: $(expect_for "$arm")"
    ARM_FILL=no
    ARM_CREDIT=no
    ARM_STATE=DONE
    run_arm "$arm"; rc=$?
    summary2 "$arm" "$rc"
    if [ "$ARM_STATE" != DONE ]; then
        echo "h1222 LADDER15 STOP after $arm ($ARM_STATE) -- read journalctl -k" >&2
        exit 2
    fi
    echo "h1222 LADDER15 COMPLETE -- read the [H1222] pqcread pending line in $ARM_LOG plus journalctl -k"
    exit 0
}

# ---- ladder16: the reserved-sync-object dump (2026-12-06) -------------------
# ONE arm, ONE container, reset-bearing by design: t1_pend plus
# GAUDI_H1222_SOBDUMP=1, which reads the driver's 64 reserved completion sync
# objects (SOB_OBJ_0 + 4*i, i = 0..63) before scal_init, right after it, and
# while the legacy TPC CS is pending. The verdict is NOT a ladder exit code --
# it is the `[H1222] sobdump pending` lines plus the kernel journal, and the
# orchestrator reads both. Never two arms in one container, never a loop.
ladder16() {
    local arm=t1_pend_sob rc
    echo "h1222 ladder16 $arm expect: $(expect_for "$arm")"
    ARM_FILL=no
    ARM_CREDIT=no
    ARM_STATE=DONE
    run_arm "$arm"; rc=$?
    summary2 "$arm" "$rc"
    if [ "$ARM_STATE" != DONE ]; then
        echo "h1222 LADDER16 STOP after $arm ($ARM_STATE) -- read journalctl -k" >&2
        exit 2
    fi
    echo "h1222 LADDER16 COMPLETE -- read the [H1222] sobdump pending lines in $ARM_LOG plus journalctl -k"
    exit 0
}

# ---- ladder17: the backend shape (2026-12-06) -------------------------------
# Five arms, each its own process/container. The padding-only static end
# (LISTFORM=1) closed ladder11's repeat-launch gate in the BARRIER-LESS form,
# which carries no completion-group credit. These arms ask the two questions the
# backend wiring needs answered: (1) does it still re-dispatch under the vendor
# per-launch lifecycle, where a CG credit exists (t24_rep2_vl_d1,
# mix24_rep2_vl_d1); (2) does it re-dispatch more than twice, with every H2D and
# every per-rep refill on pdma_tx0 (t24_rep4_d1, mix24_rep4_d1, mix24_rep4_vl_d1).
# A CLOSE is a result, so the ladder runs all five unless a device FAULT or a
# missing VERDICT line stops it. The verdict of an arm is its per-rep
# `rep N/M: bar_wait= ... mme_ok= tpc_ok= pdma_ok=` lines, its destination
# NONVACUOUS-MATCH lines and its SOB delta -- never this function's exit code.
ladder17() {
    local arm rc verdict
    for arm in t24_rep2_vl_d1 mix24_rep2_vl_d1 t24_rep4_d1 mix24_rep4_d1 mix24_rep4_vl_d1; do
        echo "h1222 ladder17 $arm expect: $(expect_for "$arm")"
        ARM_FILL=no
        ARM_CREDIT=no
        ARM_STATE=DONE
        run_arm "$arm"; rc=$?
        summary4 "$arm" "$rc"
        if [ "$ARM_STATE" != DONE ]; then
            echo "h1222 LADDER17 STOP after $arm ($ARM_STATE) -- read journalctl -k; do NOT retry" >&2
            exit 2
        fi
        verdict="$(grep -m1 'VERDICT cell=' "$ARM_LOG" | sed 's/.*-> //')"
        if [ -z "$verdict" ]; then
            echo "h1222 LADDER17 STOP after $arm (no VERDICT) -- read $ARM_LOG" >&2
            exit 2
        fi
        grep -E '^\[H1222\] rep [0-9]+/[0-9]+:' "$ARM_LOG" | sed "s/^/  $arm /"
    done
    echo "h1222 LADDER17 COMPLETE -- the verdict is the per-rep lines above and the destination lines in each log"
    exit 0
}

# ---- ladder18: the h1311 C1 apparatus (2026-12-06) -------------------------
# Four arms, each its own process/container, LOWEST RISK FIRST: the two
# list-shape questions (c1_multidesc: one engine running N descriptors;
# c1_pereng: one dispatch program naming N per-engine lists), then the SRAM
# fetch (c1_sram_t TPC-only, c1_sram mixed) -- the only family that changes
# where the engine reads a command buffer from, so a fault there must not cost
# the other two answers. A CLOSE is a result, so the ladder runs all four
# unless a device FAULT or a missing VERDICT line stops it. The verdict of an
# arm is its per-rep `rep N/M:` lines, its destination NONVACUOUS-MATCH lines,
# its SOB delta and the [H1222] cbhome/multidesc/pereng lines -- never this
# function's exit code. Never emits LISTFORM 2.
ladder18() {
    local arm rc verdict
    for arm in c1_multidesc c1_pereng c1_sram_t c1_sram; do
        echo "h1222 ladder18 $arm expect: $(expect_for "$arm")"
        ARM_FILL=no
        ARM_CREDIT=no
        ARM_STATE=DONE
        run_arm "$arm"; rc=$?
        summary4 "$arm" "$rc"
        if [ "$ARM_STATE" != DONE ]; then
            echo "h1222 LADDER18 STOP after $arm ($ARM_STATE) -- read journalctl -k; do NOT retry" >&2
            exit 2
        fi
        verdict="$(grep -m1 'VERDICT cell=' "$ARM_LOG" | sed 's/.*-> //')"
        if [ -z "$verdict" ]; then
            echo "h1222 LADDER18 STOP after $arm (no VERDICT) -- read $ARM_LOG" >&2
            exit 2
        fi
        grep -E '^\[H1222\] (rep [0-9]+/[0-9]+:|cbhome|multidesc|pereng)' "$ARM_LOG" | sed "s/^/  $arm /"
    done
    echo "h1222 LADDER18 COMPLETE -- a CLOSE is a result; read each log's VERDICT/destination lines"
    exit 0
}

# ---- ladder19: back-to-back TPC dispatches (h1311 C1 round 2, 2026-12-06) ---
# Four arms, each its own process/container, CONTROLS FIRST: c2_b2b_p and
# c2_b2b_c (one dispatch each), then c2_b2b (P then C, the witness) and
# c2_b2b_plant (C then P, the plant that makes the witness meaningful). A CLOSE
# is a result, so the ladder runs all four unless a device FAULT or a missing
# VERDICT line stops it. The verdict of an arm is its `[H1222] b2b form=...`
# line (both destinations tallied), its `[H1222] b2b program:` size line, its
# `[H1222] TPC SOB ... delta` line and the VERDICT line -- never this
# function's exit code.
ladder19() {
    local arm rc verdict
    for arm in c2_b2b_p c2_b2b_c c2_b2b c2_b2b_plant; do
        echo "h1222 ladder19 $arm expect: $(expect_for "$arm")"
        ARM_FILL=no
        ARM_CREDIT=no
        ARM_STATE=DONE
        run_arm "$arm"; rc=$?
        summary4 "$arm" "$rc"
        if [ "$ARM_STATE" != DONE ]; then
            echo "h1222 LADDER19 STOP after $arm ($ARM_STATE) -- read journalctl -k; do NOT retry" >&2
            exit 2
        fi
        verdict="$(grep -m1 'VERDICT cell=' "$ARM_LOG" | sed 's/.*-> //')"
        if [ -z "$verdict" ]; then
            echo "h1222 LADDER19 STOP after $arm (no VERDICT) -- read $ARM_LOG" >&2
            exit 2
        fi
        grep -E '^\[H1222\] (b2b form=|b2b program:|TPC SOB )' "$ARM_LOG" | sed "s/^/  $arm /"
    done
    echo "h1222 LADDER19 COMPLETE -- P/C order, the plant and both controls ran; read each log's b2b lines"
    exit 0
}

case "$LADDER" in
    a0|t1|t2|t3|tnop|tnop2|twreg|t1b|t1c|t1c2|t1d|t1d2|t1e|t1pad|t3n|t3x|mix1|mix24|mix24_pdma|mix24_rep4|mix1_tx|mix24_rep4_tx|mix24_pdma_tx|mme_vl|mix24_rep4_vl|mix24_rep4_chk|t24_rep2_vl|t24_rep2_vl_b2b|mix24_rep2_vl_b2b|t1_rep1_nb|t1_rep2_nb|t24_rep2_nb|mix24_rep2_y1|mix24_rep2_y2|t24_rep2_y2|t1_rep2_d7|t1_rep2_d1|t1_rep2_d2|t1_rep2_d4|t24_rep2_d7|t24_rep2_d1|mix24_rep2_d1|t1_pend|t1_pend_f1|t1_pend_f7|t1_pend_f8|t1_pend_pqc|t1_pend_sob|t24_rep2_vl_d1|mix24_rep2_vl_d1|t24_rep4_d1|mix24_rep4_d1|mix24_rep4_vl_d1|c1_sram|c1_sram_t|c1_multidesc|c1_pereng|c2_b2b|c2_b2b_plant|c2_b2b_p|c2_b2b_c|u0|u1|u2|u3|u5|u6|u7|u8|u9|u10|u11|u12|u13|u14|u15|u16|u17|u18|u19|u20|u21|u22)
        # h1317: a single arm that takes run_arm's early-FAULT path (readback=0)
        # never sets these, and `set -u` then kills the script with "ARM_FILL:
        # unbound variable" AFTER the device work is complete -- a false FAULT
        # classification. Initialise them here; the ladder groups set them anyway.
        ARM_FILL=no ARM_CREDIT=no
        run_arm "$LADDER"; summary "$LADDER"
        [ "$ARM_STATE" = DONE ] || { echo "  !! $ARM_STATE in $ARM_LOG -- read journalctl -k first" >&2; exit 2; }
        exit 0 ;;
    ladder) ;;
    ladder2) ladder2 ;;
    ladder3) ladder3 ;;
    ladder4) ladder4 ;;
    ladder5) ladder5 ;;
    ladder6) ladder6 ;;
    ladder7) ladder7 ;;
    ladder8) ladder8 ;;
    ladder9) ladder9 ;;
    ladder10) ladder10 ;;
    ladder11) ladder11 ;;
    ladder12) ladder12 ;;
    ladder13) ladder13 ;;
    ladder15) ladder15 ;;
    ladder16) ladder16 ;;
    ladder17) ladder17 ;;
    ladder18) ladder18 ;;
    ladder19) ladder19 ;;
    *) echo "usage: h1222_probe.sh <a0|t1|t2|t3|tnop|tnop2|twreg|t1b|t1c|t1c2|t1d|t1d2|t1e|t1pad|t3n|t3x|mix1|mix24|mix24_pdma|mix24_rep4|mix1_tx|mix24_rep4_tx|mix24_pdma_tx|mme_vl|mix24_rep4_vl|mix24_rep4_chk|t24_rep2_vl|t24_rep2_vl_b2b|mix24_rep2_vl_b2b|t1_rep1_nb|t1_rep2_nb|t24_rep2_nb|mix24_rep2_y1|mix24_rep2_y2|t24_rep2_y2|t1_rep2_d7|t1_rep2_d1|t1_rep2_d2|t1_rep2_d4|t24_rep2_d7|t24_rep2_d1|mix24_rep2_d1|t1_pend|t1_pend_f1|t1_pend_f7|t1_pend_f8|t1_pend_pqc|t1_pend_sob|t24_rep2_vl_d1|mix24_rep2_vl_d1|t24_rep4_d1|mix24_rep4_d1|mix24_rep4_vl_d1|c1_sram|c1_sram_t|c1_multidesc|c1_pereng|c2_b2b|c2_b2b_plant|c2_b2b_p|c2_b2b_c|u0|u1|u2|u3|u5|u6|u7|u8|u9|u10|u11|u12|u13|u14|u15|u16|u17|u18|u19|u20|u21|u22|ladder|ladder2|ladder3|ladder4|ladder5|ladder6|ladder7|ladder8|ladder9|ladder10|ladder11|ladder12|ladder13|ladder15|ladder16|ladder17|ladder18|ladder19>" >&2; exit 2 ;;
esac

# ---- the ladder -------------------------------------------------------------
run_arm a0 || true
summary a0
[ "$ARM_STATE" = DONE ] || { echo "h1222 LADDER STOP after a0 ($ARM_STATE)" >&2; exit 2; }
if [ "$ARM_FILL" = yes ] || [ "$ARM_CREDIT" = yes ]; then
    echo "h1222 LADDER STOP: the control (opcode 4) is no longer the recorded negative -- re-read before going on" >&2
    exit 2
fi

run_arm t1 || true
summary t1
[ "$ARM_STATE" = DONE ] || { echo "h1222 LADDER STOP after t1 ($ARM_STATE)" >&2; exit 2; }
if [ "$ARM_FILL" = no ]; then
    echo "h1222 T1 FALSIFIER FIRED: the destination stayed vacuous with opcode 5 -- the nibble was not the only defect"
    exit 1
fi

run_arm t2 || true
summary t2
[ "$ARM_STATE" = DONE ] || { echo "h1222 LADDER STOP after t2 ($ARM_STATE)" >&2; exit 2; }
if [ "$ARM_CREDIT" = yes ]; then
    echo "h1222 T2 RETIRES: 24 engines, one credit, destination filled"
    exit 0
fi

echo "h1222 T2 filled=$ARM_FILL credit=$ARM_CREDIT -> running t3 (the switch-terminated program)"
run_arm t3 || true
summary t3
[ "$ARM_STATE" = DONE ] || { echo "h1222 LADDER STOP after t3 ($ARM_STATE)" >&2; exit 2; }
if [ "$ARM_CREDIT" = yes ]; then
    echo "h1222 T3 RETIRES: 24 engines with the switch-terminated program, one credit, destination filled"
    exit 0
fi
echo "h1222 LADDER CLOSE: t3 fill=$ARM_FILL credit=$ARM_CREDIT"
exit 1
