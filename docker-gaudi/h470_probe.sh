#!/bin/bash
# h470 -- S1: COUNT THE DESCRIPTOR'S OWN SYNC OBJECT ACROSS THE 16-DISPATCH ARM
# (mme-code-research.md 11.99.4; plan plans/h470-mme-fp16c-contract-handover.md).
#
# WHY THIS DRIVER EXISTS
#   The MME executes the list while the CG counter increments exactly twice
#   (h361/h380/h381) and h402's wait returned rc=0 only at the 5000.14 ms
#   timeout. The source says the engine's completion object is the SOB at the
#   descriptor's so0Addr (11.99.2a) and that the host wait is a separate long-SO
#   counter. It cannot say whether the engine emits 16 SO increments and the
#   monitor drops them, or emits 2 and stops. NO CARD ARM HAS EVER READ THE
#   SOB: every replay hardcodes so0Addr = 0xFC101000 (h340_replay.c:638,
#   h361_replay.c:1016) and every witness reads MME_CTRL/CMD, the CQ and
#   CP_STS4, never the SOB (h402 log lines 37-52).
#
# THE ARM (one variable, ADDED READS ONLY)
#   h470_sob_probe.c is h361_replay.c BYTE-IDENTICAL except for three
#   HL_DEBUG_OP_READBLOCK reads of the 4-byte SOB at 0x1000007FFC101000, one at
#   each existing witness point (before submit, t=1 s, t=5 s), printed next to
#   the CG counter and CQ_PI. The program, the one (1,0) alloc, the 16
#   dispatches and the one target+16 wait are h361's bytes unchanged.
#   The address is LAUNCH_SO_BASE 0x1000007F00000000 | so0Addr 0xFC101000, the
#   same absolute form the gaudi-bringup m6_dccm positive control uses for
#   0x1000007FFC7006D8 (launch SOB read 0x0 -> 0x1).
#
# PRE-REGISTERED FALSIFIERS (11.99.4, verbatim; no fifth verdict)
#   1. SOB = 16 (one per dispatch, or per engine per dispatch) while the CG
#      stays at 2 -> the engine signals and the deficit is BETWEEN THE SOB AND
#      THE LONG-SO COUNTER; the monitor/alloc lane reopens and the "execution
#      side" reading (11.89) is too broad.
#   2. SOB = exactly the CG count (2, or 4 for two engines) -> the ENGINE stops
#      emitting; the completion lane is closed at the engine and the next
#      document is the FW/micro-arch.
#   3. SOB = 0 -> the descriptor's SO write NEVER LANDS at 0xFC101000; h327's
#      refutation was about equality, not landing, and the production patch path
#      (setSyncObject -> [desc+0x144]) becomes the lead.
#   4. A read faults -> INCONCLUSIVE; do not re-run (the documented observer
#      effect); print no verdict.
#   NOTE ON "CG": the raw h361 host counter reads 3 / 5 / 5 (h358), so the
#   dispatch count is the DELTA from the pre-submit read (5 - 3 = 2). This
#   driver maps "CG = 2" against that delta, and prints both forms.
#
# CARD INVOCATION (one submit, one model-free invocation, <=1 fault)
#   ssh chraac@192.168.1.115 'bash /tmp/h470probe/h470_probe.sh s1'
#   the file set (h470_sob_probe.c + the headers) lives in /tmp/h470probe; the
#   anchored image is resolved from /tmp/h383probe/h383_base.bin (the plan's
#   probe image), then the h361/h340 copies.
#
# USAGE
#   ./h470_probe.sh records    # the 11.99.1 ledger pointers (no-op, no card)
#   ./h470_probe.sh trees      # the 11.99.2 source pointers (no-op, no card)
#   ./h470_probe.sh contract   # the 11.99.4 arm + falsifiers (no-op, no card)
#   ./h470_probe.sh s1         # build, gate (zero submits), ONE arm-B submit
#   ./h470_probe.sh --selftest # card-free: the four branches + a fifth shape
#   GAUDI_H470_GATE_ONLY=1 ./h470_probe.sh s1   # build + gate only
set -u

# ---------------------------------------------------------------------------
# --selftest: parse a planted {pre, t1, t5} read sequence and map it onto the
# four pre-registered branches. Anything else is refused (exit 1).
# ---------------------------------------------------------------------------
h470_verdict() {   # $1 pre  $2 t1  $3 t5  $4 cg_retired  $5 rc  -> prints the branch
    local pre=$1 t1=$2 t5=$3 cg=$4 rc=$5 sob
    case "$pre$t1$t5$cg$rc" in
        *[!0-9]*) echo "NO VERDICT: non-numeric read sequence"; return 1 ;;
    esac
    if [ "$rc" -ne 0 ]; then
        echo "BRANCH 4 (inconclusive): a read faulted -- do not re-run; no verdict"
        return 0
    fi
    if [ "$pre" -gt "$t1" ] || [ "$t1" -gt "$t5" ]; then
        echo "NO VERDICT: non-monotone read sequence (pre=$pre t1=$t1 t5=$t5)"
        return 1
    fi
    sob=$t5
    if [ "$sob" -eq 0 ]; then
        echo "BRANCH 3 (SO write never lands): SOB=0 at the terminal read"
        return 0
    fi
    if [ "$sob" -eq 16 ] && [ "$cg" -eq 2 ]; then
        echo "BRANCH 1 (between SOB and CG): SOB=16 while the CG stays at 2"
        return 0
    fi
    if [ "$sob" -eq "$cg" ] && { [ "$cg" -eq 2 ] || [ "$cg" -eq 4 ]; }; then
        echo "BRANCH 2 (engine stops emitting): SOB=CG=$cg"
        return 0
    fi
    echo "NO VERDICT: {pre=$pre,t1=$t1,t5=$t5,cg=$cg} is not one of the four pre-registered shapes"
    return 1
}

# parse the probe's [sob] summary line -> "pre t1 t5 rc cg_pre cg_t5"
h470_parse() {
    awk '/^\[sob\] summary:/ {
        for (i = 1; i <= NF; i++) { n = split($i, a, "="); if (n == 2) v[a[1]] = a[2] }
        print v["pre"], v["t1"], v["t5"], v["rc"], v["cg_pre"], v["cg_t5"]
        found = 1; exit
    }' "$1"
}

_selftest_case() {   # $1 label  $2 want (1|2|3|4|REFUSE)  $3..$8 pre t1 t5 cg_pre cg_t5 rc
    local label=$1 want=$2 pre=$3 t1=$4 t5=$5 cgp=$6 cgt=$7 rc=$8
    local tmp parsed p t v r cp ct cg out vrc
    tmp=$(mktemp "${TMPDIR:-/tmp}/h470_self.XXXXXX") || return 1
    printf '[sob] summary: pre=%s t1=%s t5=%s rc=%s cg_pre=%s cg_t1=%s cg_t5=%s cq_pi_pre=0x0 cq_pi_t1=0x0 cq_pi_t5=0x0\n' \
        "$pre" "$t1" "$t5" "$rc" "$cgp" "$cgp" "$cgt" > "$tmp"
    parsed=$(h470_parse "$tmp")
    rm -f "$tmp"
    if [ -z "$parsed" ]; then
        echo "  $label -> PARSE FAILED"
        return 1
    fi
    set -- $parsed
    p=$1 t=$2 v=$3 r=$4 cp=$5 ct=$6
    cg=$((ct - cp))
    out=$(h470_verdict "$p" "$t" "$v" "$cg" "$r")
    vrc=$?
    echo "  $label -> $out"
    if [ "$want" = "REFUSE" ]; then
        [ $vrc -ne 0 ] && ! printf '%s' "$out" | grep -q 'BRANCH'
    else
        [ $vrc -eq 0 ] && printf '%s' "$out" | grep -q "BRANCH $want"
    fi
}

_selftest() {
    local fails=0
    echo "=== h470 --selftest: planted [sob] summaries -> the four branches ==="

    # 1. SOB=16 while the CG dispatch delta stays at 2 -> between SOB and CG
    _selftest_case "SOB=16 CG delta=2 " 1 16 16 16 3 5 0 || fails=$((fails+1))

    # 2. SOB = the CG count, one engine (2) -> the engine stops emitting
    _selftest_case "SOB=CG=2 (1 eng)"   2 2 2 2 3 5 0 || fails=$((fails+1))

    # 2b. SOB = the CG count, two engines (4) -> the engine stops emitting
    _selftest_case "SOB=CG=4 (2 eng)"   2 4 4 4 3 7 0 || fails=$((fails+1))

    # 3. SOB=0 -> the SO write never lands
    _selftest_case "SOB=0            " 3 0 0 0 3 5 0 || fails=$((fails+1))

    # 4. a read fault -> inconclusive
    _selftest_case "read fault rc=1   " 4 0 0 0 3 5 1 || fails=$((fails+1))

    # 5. a fifth shape must be REFUSED (nonzero exit, no branch named)
    _selftest_case "SOB=5 (5th shape)" REFUSE 5 5 5 3 5 0 || fails=$((fails+1))

    # 5b. a second fifth shape: SOB=16 with a CG delta of 3
    _selftest_case "SOB=16 CG delta=3 " REFUSE 16 16 16 3 6 0 || fails=$((fails+1))

    if [ "$fails" -ne 0 ]; then
        echo "h470 --selftest: FAIL ($fails case(s)) -- the four-branch map is not live"
        return 1
    fi
    echo "h470 --selftest: PASS (parsed summaries; branches 1-4 mapped; two fifth shapes refused)"
    return 0
}

case "${1:-}" in
    --selftest) _selftest; exit $? ;;
    --help|-h)
        sed -n '2,62p' "$0" | sed 's/^# \{0,1\}//'
        exit 0 ;;
esac

cd /tmp/h470probe 2>/dev/null || true
MODE=${1:-}
case "$MODE" in
    records|trees|contract|s1) ;;
    *) echo "usage: $0 records|trees|contract|s1|--selftest|--help" >&2; exit 2 ;;
esac

# ---- the three documentation/no-op arms -----------------------------------
records() {
    cat <<'EOF'
=== h470 records arm (11.99.1 ledger; no card, no submit) ===
  h340  fp16 C 256x512x256, 5 reps retire, rep 6 times out; 0.0218 ms floor
  h351  (0,0)/(1,0)/(1,1): one allocation does not lift the cutoff; CG 2 of 16
  h355  b2b bit 25: 2 of 16, same C, same MME_CTRL -- the fence bit is closed
  h358  CG host counter + CQ_PI both read 3 / 5 / 5 and freeze for 4 s
  h361  WorkDist added, byte-identical to the vendor capture: still 2 of 16
  h380/381  vendor packet order / alloc-after-list / 4-entry list: 2 of 4..16
  h402  fp16 C dimW=32: 8192/8192 (100 %), wait rc=0 only at 5000.14 ms,
        MME_CTRL 0x827fe600 at t1 and t5 (never idle)
  GAP   no card arm has ever read the SOB at 0x1000007FFC101000.
  The pre-registered falsifiers are in 11.99.4 and in the probe header.
EOF
}

trees() {
    cat <<'EOF'
=== h470 trees arm (11.99.2 source pointers; no card) ===
  mme-code-research.md 11.99.2a  completion object:
    descriptor MmeSyncObject   specs/gaudi2/mme.h:235-286,449
    generator soValue/soOp      mme/src/gaudi2/mme_descriptor_generator.cpp:218-225
    scheduler SOB pair          qman_fw/engines-arc/include/gaudi2_arc_host_packets.h:324-340
    host wait (long SO / CG)    scal/src/common/completion_group.cpp:25;
                                scal/src/common/scal_rt.cpp:113-125;
                                synapse/src/runtime/scal/.../scal_completion_group_base.cpp:75-100
    NOT the signal             MME_CTRL ARCH_STATUS (corroborative only, 11.89)
  11.99.2b  fp16 C is an ordinary dataTypeOut (mme.h:56,116); no in-tree card test
  11.99.2c  the b2b fence bit is documented, never required (h355 agrees)
  11.99.2d  our raw path is fire-and-forget; no completion_group_wait in the backend
  SILENT    the ARC scheduler FW (headers only) -- the 2-of-16 cutoff is not in source
EOF
}

contract() {
    cat <<'EOF'
=== h470 contract arm (11.99.4; no card) ===
  ARM     h361 bytes unchanged: one (1,0) alloc, 16 dispatches, one target+16 wait
          PLUS three READBLOCK reads of the 4-byte SOB at 0x1000007FFC101000
          at before-submit / t=1 s / t=5 s, next to the CG counter and CQ_PI.
  BRANCH 1  SOB=16 while CG(delta)=2 -> between SOB and long-SO counter
  BRANCH 2  SOB=CG (2, or 4 for two engines) -> engine stops emitting
  BRANCH 3  SOB=0 -> SO write never lands at 0xFC101000
  BRANCH 4  a read fault -> inconclusive; do not re-run; no verdict
  COST    zero tree builds, one submit, ~6 4-byte reads, risk one reset
  CAVEAT  the t=1s/t=5s witness points are inherited from h361 and run AFTER
          the blocking target+16 wait; the series resolves the COUNT, not when.
EOF
}

# ---- the s1 arm: build, no-submit gate, then ONE submit -------------------
s1() {
    cd /tmp/h470probe || {
        echo "h470 s1: /tmp/h470probe missing -- stage h470_sob_probe.c + the headers there first" >&2
        echo "S1_VERDICT=NOT_RUN (probe dir absent)" >&2
        return 2
    }
    local IMG="" c
    for c in "${GAUDI_H470_IMG:-}" \
             /tmp/h383probe/h383_base.bin \
             /tmp/h361probe/h361_base.bin /tmp/h361probe/h340_base.bin \
             /tmp/h340probe/h340_base.bin /tmp/h380probe/h380_base.bin; do
        [ -n "$c" ] && [ -f "$c" ] && { IMG=$c; break; }
    done
    if [ -z "$IMG" ]; then
        echo "h470 s1: no anchored image (h383/h361/h340_base.bin); the card half is not runnable" >&2
        echo "S1_VERDICT=NOT_RUN (probe image absent; 11.99.4 / plan trap)" >&2
        return 3
    fi
    for c in /tmp/h340probe /tmp/h361probe /tmp/h383probe /tmp/h380probe; do
        for f in scal.h h289_desc.h gaudi2_arc_sched_packets.h \
                 gaudi2_arc_eng_packets.h gaudi2_arc_common_packets.h; do
            [ -f "$f" ] || cp "$c/$f" . 2>/dev/null
        done
    done

    echo "=== H470 S1 @ $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
    echo "host=$(hostname) kernel=$(uname -r) image=$IMG"
    md5sum h470_sob_probe.c "$IMG" 2>/dev/null
    echo "--- BUILD (host gcc; standalone replay, NOT a backend rebuild) ---"
    gcc -O2 -Wall -Wextra -I. -I/usr/include/drm -o h470_sob_probe h470_sob_probe.c \
        -L/usr/lib/habanalabs -lscal -lhl-thunk 2>&1
    local brc=$?
    echo "build_exit=$brc"
    if [ $brc -ne 0 ]; then
        echo "STOP: the probe did not build -- no submit made."
        echo "S1_VERDICT=NOT_RUN (build failed)"
        return 4
    fi

    echo "--- PRE-CARD GATE arm B (GAUDI_RPY_ARM=B GAUDI_RPY_GATE_ONLY=1; ZERO submits) ---"
    GAUDI_RPY_ARM=B GAUDI_RPY_GATE_ONLY=1 timeout 60 ./h470_sob_probe 0000:01:00.0 "$IMG" \
        > h470_gate.log 2>&1
    local grc=$?
    cat h470_gate.log
    echo "gate_arm_B_exit=$grc"
    if grep -qE '\[rpy\] (img-chunk|operands) +#[0-9]|\[rpy\] launch submit' h470_gate.log; then
        echo "STOP: the gate-only arm made a submit -- contract violated."
        echo "S1_VERDICT=NOT_RUN (gate violated)"
        return 5
    fi
    if ! grep -q 'GATE all invariants PASS -- gate-only, no submit' h470_gate.log; then
        echo "STOP: the pre-card gate is RED -- no submit made."
        echo "S1_VERDICT=NOT_RUN (gate RED)"
        return 5
    fi
    if [ "${GAUDI_H470_GATE_ONLY:-0}" = "1" ]; then
        echo "GAUDI_H470_GATE_ONLY=1: gate GREEN, no submit made."
        return 0
    fi

    echo "--- THE S1 SUBMIT (arm B; one submit, target+16 wait) ---"
    GAUDI_RPY_ARM=B timeout 120 ./h470_sob_probe 0000:01:00.0 "$IMG" > h470_arm.log 2>&1
    local arc=$?
    cat h470_arm.log
    echo "arm_exit=$arc"

    local parsed pre t1 t5 rc cgp cgt
    parsed=$(h470_parse h470_arm.log)
    if [ -z "$parsed" ]; then
        echo "[h470] no [sob] summary line: the probe stopped before the read sequence."
        echo "S1_VERDICT=NOT_RUN (no read sequence)"
        return 6
    fi
    set -- $parsed
    pre=$1 t1=$2 t5=$3 rc=$4 cgp=$5 cgt=$6
    local cg=$((cgt - cgp))
    echo "[h470] SOB pre=$pre t1=$t1 t5=$t5 rc=$rc | CG raw pre=$cgp t5=$cgt delta=$cg"
    local verdict
    verdict=$(h470_verdict "$pre" "$t1" "$t5" "$cg" "$rc") && local vrc=0 || local vrc=1
    echo "S1_VERDICT=$verdict"
    # h361 comparator (read from the records, not from memory): retired 2 of 16,
    # CG 3/5/5, wait rc=-2; do not re-measure it here.
    echo "[h470] comparator h361: retired 2 of 16, CG 3/5/5, C 98304/32768"
    return $vrc
}

case "$MODE" in
    records)  records ;;
    trees)    trees ;;
    contract) contract ;;
    s1)       s1; exit $? ;;
esac
