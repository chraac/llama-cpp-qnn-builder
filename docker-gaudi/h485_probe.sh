#!/bin/bash
# h485 -- THE MME CREDIT PATH: whose increment is it, and what is the six-dispatch cap?
#
# Plan: plans/h485-mme-credit-path-handover.md (the round's primary, slot 1).
# The lane has one decision: is the 2-per-dispatch SOB increment the SLAVE MME
# applying the descriptor's SO write to the master's SO (control: slaveEn = 0),
# or a master-path reason the ARC FW document must name; and is the six-dispatch
# stop a CREDIT (6 dispatches / 12 signals) or a COUNTER WIDTH (12 signals)?
#
# ARMS
#   dump    item 0 -- build the 728-B descriptor and print its slave bits + the
#           SO words VERBATIM (h402 generator vs the h289 builder). ZERO submits;
#           card-free once the sources are staged. This is the decisive read:
#           slave0UseMasterSOAddrPlus4 = 0 refutes the slave hypothesis PRE-CARD,
#           and item 1's card control is then NOT spent (plan item 0 falsifier).
#   slave0  item 1 -- the slaveEn = 0 control. GATED: it rebuilds the descriptor
#           with slaveEn cleared and prints the fields, but makes NO submit when
#           item 0's falsifier fired (the plan says the card control is not
#           spent). The arm exists so the gate is auditable, not implied.
#   cap     item 2 -- ON THE CARD: the h475 sweep arm at N = 6 and N = 7, one
#           submit each, SOB + CG + CQ read at t=1/5 s. Two rows separate a
#           12-signal counter (12,14) from a 6-dispatch credit (12,12).
#   doc     item 3 -- card-free: the vendor-source citations, the host-readable
#           credit registers, and the measured rows the ARC-FW document quotes.
#   --selftest  card-free: the item-2 map over planted (N=6,N=7) SOB pairs.
#
# WHAT THIS SCRIPT DOES NOT DO
#   It does not edit h470_sob_probe.c (not in the h485 writable set): item 2 is
#   the unchanged h475 arm with only GAUDI_RPY_REPS varied, and item 1 is not
#   spent. It does not build the tree (the probes are host-built gcc).
#
# SOURCE (recorded, not re-derived): specs/gaudi2/mme.h:248-286 (MmeSyncObject);
#   mme/src/mme_common/mme_signal_info.cpp:82-150 (countSignals = 1 per storing
#   descriptor), :256-263 (initializeSlaveSignaling), :264-272 (soValue=1, soOp=1);
#   mme/src/gaudi2/mme_descriptor_generator.cpp:866-874 (a slave SO addr is valid
#   only when signalEnX && slaveSignalEn && slaveXUseSlaveSOAddr);
#   specs/gaudi2/asic_reg_structs/qman_regs.h (credit regs, offsets below).
set -u

IMG_DEFAULT="/tmp/h383probe/h383_base.bin"
IMG_MD5="9862cc2edcbb812808b0602d0ecc5dd9"
DIR="${H485_DIR:-/tmp/h485probe}"
BUSID="${H485_BUSID:-0000:01:00.0}"
H402_SRC_DIR="${H485_H402_DIR:-/tmp/h383probe}"
H470_SRC_DIR="${H485_H470_DIR:-/tmp/h475probe}"
SOB_ADDR_HEX="0x1000007FFC101000"

usage() { sed -n '2,40p' "$0"; }

# ---------------------------------------------------------------------------
# stage: the two ancestor probe dirs hold everything this lane needs. Copy the
# sources into $DIR so the run is reproducible from one directory (h347 paid
# for a probe that exited 127 because its source was not where the gcc was).
# ---------------------------------------------------------------------------
stage() {
    mkdir -p "$DIR" || return 2
    local f
    for f in h402_c_fp16_probe.c h289_desc.h; do
        [ -f "$DIR/$f" ] || cp -f "$H402_SRC_DIR/$f" "$DIR/$f" 2>/dev/null || true
    done
    for f in h470_sob_probe.c h289_desc.h scal.h \
             gaudi2_arc_sched_packets.h gaudi2_arc_common_packets.h gaudi2_arc_eng_packets.h; do
        [ -f "$DIR/$f" ] || cp -f "$H470_SRC_DIR/$f" "$DIR/$f" 2>/dev/null || true
    done
    if [ ! -f "$DIR/h402_c_fp16_probe.c" ] || [ ! -f "$DIR/h470_sob_probe.c" ]; then
        echo "h485: sources missing (h402 in $H402_SRC_DIR, h470 in $H470_SRC_DIR)" >&2
        return 2
    fi
    return 0
}

# ---------------------------------------------------------------------------
# item 0 / item 1 -- the descriptor field read (zero submits)
# ---------------------------------------------------------------------------
h485_dump_build() {
    cd "$DIR" || return 2
    cat > h485_dump.c <<'H485_DUMP_EOF'
/* h485 -- dump the 728-B MME descriptor this lane's probes build, field by
 * field. The generator is h402's `mme_build_mul_desc_shape`; the reference is
 * h289's `h289_build_mul_desc` (the same 728 B at (256,512,256) dt 8/8). The
 * h475 sweep arm builds the h289 form, so both are printed and compared.
 * ZERO submits: -DH383_SELFTEST strips every scal/hlthunk include. */
#define main h402_selftest_main
#include "h402_c_fp16_probe.c"
#undef main

static const uint64_t DUMP_A_VA = 0x1001600152040000ull;
static const uint64_t DUMP_B_VA = 0x1001600152060000ull;
static const uint64_t DUMP_C_VA = 0x1001600152080000ull;

static int bit(uint32_t v, unsigned n) { return (int)((v >> n) & 1u); }

static void fields(const char *who, const uint32_t *d)
{
    const uint32_t s0 = d[0x140 / 4], a0 = d[0x144 / 4], v0 = d[0x148 / 4];
    const uint32_t a1 = d[0x14C / 4], v1 = d[0x150 / 4];
    const uint32_t b0 = d[0x020 / 4], b1 = d[0x024 / 4];
    printf("[h485dump] %-4s dw0@0x140=0x%08x signalMask0=%u signalEn0=%u signalMask1=%u "
           "signalEn1=%u masterWaitFence=%u slaveSendFence=%u slaveSignalEn=%u "
           "slave0UseSlaveSO=%u slave1UseSlaveSO=%u slave0UseMasterSOPlus4=%u "
           "slave1UseMasterSOPlus4=%u\n",
           who, s0, s0 & 0x3Fu, bit(s0, 6), (s0 >> 8) & 0x3Fu, bit(s0, 14),
           bit(s0, 15), bit(s0, 16), bit(s0, 17),
           bit(s0, 18), bit(s0, 19), bit(s0, 20), bit(s0, 21));
    printf("[h485dump] %-4s so0Addr@0x144=0x%08x so0Val@0x148=0x%08x soValue=%u soOp=%u | "
           "so1Addr@0x14c=0x%08x so1Val@0x150=0x%08x soValue=%u soOp=%u\n",
           who, a0, v0, v0 & 0x7FFFu, bit(v0, 31), a1, v1, v1 & 0x7FFFu, bit(v1, 31));
    printf("[h485dump] %-4s brains @0x020=0x%08x @0x024=0x%08x", who, b0, b1);
    for (unsigned i = 0; i < 4; i++)
        printf(" %02x(masterEn=%d slaveEn=%d)", (b0 >> (8 * i)) & 0xffu,
               bit(b0 >> (8 * i), 6), bit(b0 >> (8 * i), 7));
    for (unsigned i = 0; i < 4; i++)
        printf(" %02x(masterEn=%d slaveEn=%d)", (b1 >> (8 * i)) & 0xffu,
               bit(b1 >> (8 * i), 6), bit(b1 >> (8 * i), 7));
    printf("\n");
}

int main(int argc, char **argv)
{
    static uint32_t mine[H289_DESC_DW], ref[H289_DESC_DW];
    const int slave0 = (argc > 1 && strcmp(argv[1], "slave0") == 0);
    unsigned i, diffs = 0;

    mme_build_mul_desc_shape(mine, DUMP_A_VA, DUMP_B_VA, DUMP_C_VA, GATE_SOB,
                             8u, 8u, 256u, 512u, 256u);
    h289_build_mul_desc(ref, DUMP_A_VA, DUMP_B_VA, DUMP_C_VA, GATE_SOB);
    for (i = 0; i < H289_DESC_DW * 4u; i++)
        if (((const uint8_t *)mine)[i] != ((const uint8_t *)ref)[i]) diffs++;

    if (slave0) {
        /* The item-1 control's descriptor: clear slaveEn (bit 7) on all six
         * brains. Nothing else changes -- the one-variable control. */
        uint8_t *m8 = (uint8_t *)mine;
        static const unsigned brain_byte[6] = { 0x020, 0x021, 0x022, 0x023, 0x024, 0x025 };
        for (i = 0; i < 6; i++) m8[brain_byte[i]] &= 0x7Fu;
        printf("[h485dump] SLAVE0 CONTROL descriptor (slaveEn cleared on all six brains):\n");
    }

    printf("[h485dump] descriptor 728 B (%u dwords); h402 generator vs h289 builder: %s diff_bytes=%u\n",
           H289_DESC_DW, diffs == 0 ? "MATCH" : "MISMATCH", diffs);
    printf("[h485dump] dwords@0x000..0x01c:");
    for (i = 0x000; i < 0x020; i += 4) printf(" %08x", mine[i / 4]);
    printf("\n[h485dump] dwords@0x020..0x037:");
    for (i = 0x020; i < 0x038; i += 4) printf(" %08x", mine[i / 4]);
    printf("\n[h485dump] dwords@0x140..0x153:");
    for (i = 0x140; i < 0x154; i += 4) printf(" %08x", mine[i / 4]);
    printf("\n[h485dump] full 728-B hex (182 dwords):\n");
    for (i = 0; i < H289_DESC_DW; i++) {
        printf("%08x%c", mine[i], ((i % 8u) == 7u) ? '\n' : ' ');
    }
    if ((H289_DESC_DW % 8u) != 0u) printf("\n");

    fields("h402", mine);
    fields("h289", ref);

    {
        const uint32_t s0 = mine[0x140 / 4], a1 = mine[0x14C / 4];
        const int plus4 = bit(s0, 20) | bit(s0, 21);
        const int ssig = bit(s0, 17);
        const int sladdr = (bit(s0, 18) | bit(s0, 19));
        printf("[h485dump] ITEM0_GATE slave0UseMasterSOAddrPlus4=%d slave1UseMasterSOAddrPlus4=%d "
               "slaveSignalEn=%d slaveSOaddr_selected=%d so1Addr=0x%08x => ",
               bit(s0, 20), bit(s0, 21), ssig, sladdr, a1);
        if (!plus4 && !ssig && a1 == 0u) {
            printf("SLAVE_HYPOTHESIS_REFUTED (the slave has no SO address and no slave-signal "
                   "route; item 1 card control NOT spent)\n");
        } else {
            printf("SLAVE_HYPOTHESIS_LIVE (item 1 card control must run)\n");
        }
    }
    return 0;
}
H485_DUMP_EOF
    gcc -O2 -Wall -I. -DH383_SELFTEST -o h485_dump h485_dump.c 2>&1 || return 3
    return 0
}

dump() {
    stage || return $?
    h485_dump_build || { echo "STOP: h485_dump did not build -- no device touched."; return 3; }
    cd "$DIR" || return 2
    ./h485_dump | tee h485_dump.log
    echo "DUMP_VERDICT=$(grep -o 'SLAVE_HYPOTHESIS_[A-Z]*' h485_dump.log | tail -1)"
}

slave0() {
    stage || return $?
    h485_dump_build || { echo "STOP: h485_dump did not build."; return 3; }
    cd "$DIR" || return 2
    echo "=== item 1: the slaveEn=0 control (one variable: bit 7 of the six brain bytes) ==="
    ./h485_dump slave0 | tee h485_slave0_desc.log | grep -E "SLAVE0|brains|ITEM0_GATE"
    if ./h485_dump | grep -q SLAVE_HYPOTHESIS_REFUTED; then
        echo "SLAVE0_VERDICT=GATED (item 0 fired: slave0UseMasterSOAddrPlus4=0, slaveSignalEn=0,"
        echo "  slave SO addr=0. The slave cannot write the master's SO; per the plan's item-0"
        echo "  falsifier the card control is NOT spent. No submit made.)"
        return 0
    fi
    echo "SLAVE0_VERDICT=LIVE (item 0 did not fire; the card control must run -- but this arm"
    echo "  has no slaveEn override in h470_sob_probe.c, which is outside the h485 writable set."
    echo "  STOP and report; do not improvise a descriptor edit.)"
    return 4
}

# ---------------------------------------------------------------------------
# item 2 -- the six-dispatch cap (two submits)
# ---------------------------------------------------------------------------
h485_row() {   # $1 log  $2 N  -> the h475 CSV row (same awk, unchanged)
    awk -v N="$2" '
        /^\[sob\] summary:/ {
            for (i = 1; i <= NF; i++) { n = split($i, a, "="); if (n == 2) v[a[1]] = a[2] }
            pre = v["pre"]; t1 = v["t1"]; t5 = v["t5"]; src = v["rc"];
            cgp = v["cg_pre"]; cgt1 = v["cg_t1"]; cgt5 = v["cg_t5"];
            cqp = v["cq_pi_pre"]; cq1 = v["cq_pi_t1"]; cq5 = v["cq_pi_t5"];
        }
        /^\[rpy\] launch submit / {
            if (match($0, /wait rc=[-0-9]+/)) { wrc = substr($0, RSTART + 8, RLENGTH - 8) }
            if (match($0, /wall=[0-9.]+/))    { wall = substr($0, RSTART + 5, RLENGTH - 5) }
        }
        /^\[rpy\] CG counter probe:/ {
            if (match($0, /retired=[-0-9]+/)) { ret = substr($0, RSTART + 8, RLENGTH - 8) }
        }
        /^\[rpy\] C\[/ {
            if (match($0, /1536\.0=[0-9]+/))    { cc = substr($0, RSTART + 7, RLENGTH - 7) }
            if (match($0, /mismatches=[0-9]+/)) { cw = substr($0, RSTART + 11, RLENGTH - 11) }
        }
        /^\[rpy\] RESULT=/ { res = $0; sub(/^\[rpy\] RESULT=/, "", res) }
        END {
            if (ret == "") ret = (res == "LAUNCH_RETIRED") ? N : "NA";
            if (pre == "") { print N ",NA,NA,NA,NA,NA,NA,NA,NA,NA,NA,NA,NA,1," (wrc == "" ? "NA" : wrc) ",NO_SUMMARY"; exit }
            print N "," pre "," t1 "," t5 "," cgp "," cgt1 "," cgt5 "," cqp "," cq1 "," cq5 "," \
                  ret "," cc "," cw "," src "," (wrc == "" ? "NA" : wrc) "," res
        }' "$1"
}

# the item-2 map, pre-registered before the data: ($1 N=6 SOB t=5, $2 N=7 SOB t=5)
h485_cap_verdict() {
    local s6=$1 s7=$2
    case "$s6$s7" in
        *[!0-9]*) echo "INCONCLUSIVE (a SOB read is not an integer)"; return 2 ;;
    esac
    if [ "$s6" -eq 12 ] && [ "$s7" -eq 14 ]; then
        echo "CAP_COUNTER12 (12 at N=6, 14 at N=7: the cap is a 12-signal counter width, not six dispatches)"
        return 0
    fi
    if [ "$s6" -eq 12 ] && [ "$s7" -eq 12 ]; then
        echo "CAP_CREDIT6 (12 at both: the engine stops after six dispatches -- a 6-dispatch credit)"
        return 0
    fi
    echo "INCONCLUSIVE (S6=$s6 S7=$s7 matches neither pre-registered pair; a fifth shape of the cap)"
    return 1
}

cap() {
    stage || return $?
    cd "$DIR" || return 2
    local IMG="${H485_IMG:-$IMG_DEFAULT}"
    [ -f "$IMG" ] || { echo "STOP: no anchored image at $IMG -- no submit made."; return 3; }
    echo "=== H485 CAP @ $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
    echo "host=$(hostname) kernel=$(uname -r) image=$IMG dir=$DIR"
    md5sum h470_sob_probe.c "$IMG" 2>/dev/null
    if [ "$(md5sum "$IMG" 2>/dev/null | awk '{print $1}')" != "$IMG_MD5" ]; then
        echo "STOP: image md5 != $IMG_MD5 (the h475 carrier) -- no submit made."; return 3
    fi

    echo "--- BUILD (host gcc; the unchanged h475 sweep arm) ---"
    gcc -O2 -Wall -Wextra -I. -I/usr/include/drm -o h485_sob_probe h470_sob_probe.c \
        -L/usr/lib/habanalabs -lscal -lhl-thunk 2>&1
    [ $? -eq 0 ] || { echo "STOP: the probe did not build -- no submit made."; return 4; }

    echo "--- GATE (N=6, GATE_ONLY=1; ZERO submits) ---"
    GAUDI_RPY_ARM=B GAUDI_RPY_REPS=6 GAUDI_RPY_GATE_ONLY=1 timeout 120 \
        ./h485_sob_probe "$BUSID" "$IMG" > h485_cap_gate.log 2>&1
    grep -E 'GATE all invariants PASS|dispatch count N=' h485_cap_gate.log
    if grep -qE '\[rpy\] (img-chunk|operands) +#[0-9]|\[rpy\] launch submit' h485_cap_gate.log; then
        echo "STOP: the gate-only arm made a submit -- contract violated."; return 6
    fi
    grep -q 'GATE all invariants PASS -- gate-only, no submit' h485_cap_gate.log || {
        echo "STOP: the pre-card gate is RED -- no submit made."; return 6; }

    : > h485_cap.csv
    echo "N,sob_pre,sob_t1,sob_t5,cg_pre,cg_t1,cg_t5,cq_pre,cq_t1,cq_t5,retired,c_correct,c_wrong,sob_read_rc,wait_rc,result,wall_ms" >> h485_cap.csv
    local N row fault=0
    for N in 6 7; do
        echo "--- SUBMIT N=$N (GAUDI_RPY_ARM=B GAUDI_RPY_REPS=$N) ---"
        GAUDI_RPY_ARM=B GAUDI_RPY_REPS="$N" timeout 120 \
            ./h485_sob_probe "$BUSID" "$IMG" > "h485_cap_N$N.log" 2>&1
        grep -m1 '^\[sobdesc\] dw0' "h485_cap_N$N.log" || true
        grep -m1 '^\[sobdesc\] brains' "h485_cap_N$N.log" || true
        row=$(h485_row "h485_cap_N$N.log" "$N")
        local wall
        wall=$(grep -m1 -o 'wall=[0-9.]* ms' "h485_cap_N$N.log" | head -1 | sed 's/wall=//; s/ ms//')
        row="${row},${wall:-NA}"
        echo "  row: $row"
        echo "$row" >> h485_cap.csv
        local rN rpre rt1 rt5 rcgp rcg1 rcg5 rq0 rq1 rq5 rret rcc rcw rsrc rwrc rres rwall
        IFS=, read -r rN rpre rt1 rt5 rcgp rcg1 rcg5 rq0 rq1 rq5 rret rcc rcw rsrc rwrc rres rwall <<< "$row"
        if [ "$rsrc" != "0" ] || [ "$rwrc" = "-99" ] || [ "$rres" = "NO_SUMMARY" ]; then
            echo "STOP: N=$N produced no clean row (sob_read_rc=$rsrc wait_rc=$rwrc result=$rres)."
            echo "CAP_VERDICT=INCONCLUSIVE (N=$N; a reset is reported, not hidden)"
            fault=1; break
        fi
    done

    echo "=== CAP TABLE (terminal SOB at t=5 s; all three witnesses) ==="
    printf '%-3s %-7s %-7s %-7s %-6s %-6s %-6s %-8s %-7s %-7s %-7s %-6s %s\n' \
           N SOB_pre SOB_1s SOB_5s CG_pre CG_1s CG_5s retired C_ok C_bad sob_rc wait_rc wall_ms
    awk -F, 'NR > 1 { printf "%-3s %-7s %-7s %-7s %-6s %-6s %-6s %-8s %-7s %-7s %-7s %-6s %s\n",
               $1,$2,$3,$4,$5,$6,$7,$11,$12,$13,$14,$15,$17 }' h485_cap.csv
    if [ "$fault" -ne 0 ]; then
        echo "CAP_VERDICT=INCONCLUSIVE (a fault was seen; a reset is reported, not hidden)"
        return 7
    fi
    local s6 s7
    s6=$(awk -F, 'NR==2{print $4}' h485_cap.csv)
    s7=$(awk -F, 'NR==3{print $4}' h485_cap.csv)
    local v
    v=$(h485_cap_verdict "$s6" "$s7")
    local rc=$?
    echo "CAP_VERDICT=$v"
    echo "  (S6=$s6 S7=$s7; the h475 datum is S1,S2,S4,S8,S16 = 2,4,8,12,12)"
    return "$rc"
}

# ---------------------------------------------------------------------------
# item 3 -- the evidence block the ARC-FW document quotes
# ---------------------------------------------------------------------------
doc() {
    echo "=== H485 ITEM 3 -- the ARC-FW credit path, evidence block ==="
    echo "--- the host driver has no 'credit' symbol in mme/src (grep -rni credit mme/src: 0 hits) ---"
    echo "--- the ARC FW implementation is NOT in the tree; only the host<->ARC packet ABI: ---"
    echo "  qman_fw/engines-arc/include/gaudi2_arc_sched_packets.h:31  SCHED_COMPUTE_ARC_CMD_DISPATCH_COMPUTE_ECB_LIST_V3 = 7 (the probe's dispatch)"
    echo "  qman_fw/engines-arc/include/gaudi2_arc_sched_packets.h:269 MON_EXP_UPDATE_Q_CREDIT = 3"
    echo "  qman_fw/engines-arc/include/gaudi2_arc_sched_packets.h:354 update_slave_credit (SOB credit with Master)"
    echo "  qman_fw/engines-arc/include/gaudi2_arc_sched_packets.h:1098 required_q_credits_inbytes"
    echo "--- the host-readable credit/counter surface (QMAN window, CFG_BASE + 0x40C0000): ---"
    echo "  specs/gaudi2/asic_reg_structs/qman_regs.h:3317 ARB_MST_CRED_STS        @ +0x7b0 (+0x40 x N)"
    echo "  specs/gaudi2/asic_reg_structs/qman_regs.h:3311 ARB_MST_AVAIL_CRED     @ +0x4c0 (+0x40 x 64)  per-slave available credits"
    echo "  specs/gaudi2/asic_reg_structs/qman_regs.h:3295 CQ_STS1                @ +0x11c (5)  {credit_cnt:8, free_cnt:8, inflight_cnt:8}"
    echo "  specs/gaudi2/asic_reg_structs/qman_regs.h:3321 ARC_CQ_STS1            @ +0x824       ARC completion-queue credit/free/inflight"
    echo "  specs/gaudi2/asic_reg_structs/qman_regs.h:535  CQ_CFG1 {credit_lim:8, max_inflight:8}"
    echo "--- the probe's own witnesses already read (h475): ---"
    echo "  SOB 0x1000007FFC101000; SYNC_MNGR_GLBL CQ_PI window at sm_base+0x1E000+0x350 (h470_sob_probe.c:164-168)"
    echo "  QMAN window base CFG_BASE+0x40C0000 (h470_sob_probe.c:165); the M6 surface @+0xA1B0.. /MME_CTRL @+0xB000 (h470:478-482)"
    echo "--- the measured rows (h485 cap + the h475 sweep datum): ---"
    [ -f "$DIR/h485_cap.csv" ] && cat "$DIR/h485_cap.csv" || echo "  (h485_cap.csv absent: run './h485_probe.sh cap' first)"
    return 0
}

# ---------------------------------------------------------------------------
_selftest() {
    local fails=0 out
    echo "=== h485 --selftest: the item-2 map over planted (N=6,N=7) SOB pairs ==="
    out=$(h485_cap_verdict 12 14); case "$out" in CAP_COUNTER12*) echo "  12,14 -> $out";; *) echo "  FAIL 12,14 -> $out"; fails=$((fails+1));; esac
    out=$(h485_cap_verdict 12 12); case "$out" in CAP_CREDIT6*)  echo "  12,12 -> $out";; *) echo "  FAIL 12,12 -> $out"; fails=$((fails+1));; esac
    out=$(h485_cap_verdict 10 12); case "$out" in INCONCLUSIVE*) echo "  10,12 -> $out";; *) echo "  FAIL 10,12 -> $out"; fails=$((fails+1));; esac
    out=$(h485_cap_verdict 12 NA); case "$out" in INCONCLUSIVE*) echo "  12,NA -> $out";; *) echo "  FAIL 12,NA -> $out"; fails=$((fails+1));; esac
    [ "$fails" -eq 0 ] && { echo "h485 --selftest: PASS (counter and credit separated; two off-map pairs refused)"; return 0; }
    echo "h485 --selftest: FAIL ($fails)"; return 1
}

case "${1:---help}" in
    dump)    dump ;;
    slave0)  slave0 ;;
    cap)     cap ;;
    doc)     doc ;;
    --selftest) _selftest ;;
    --help|-h|*) usage ;;
esac
