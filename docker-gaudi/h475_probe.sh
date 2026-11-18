#!/bin/bash
# h475 -- THE MME N-SWEEP: the same form-A arm at N = 1, 2, 4, 8, 16, one
# submit per N, the descriptor SOB / CG counter / CQ_PI read before submit,
# at t=1 s and t=5 s. (plan plans/h475-mme-nsweep-handover.md; 11.100.)
#
# WHY THIS DRIVER EXISTS
#   11.100 read the descriptor SOB for the first time: at the unchanged
#   16-dispatch arm the SOB went 0 -> 12 -> 12 while the CG counter moved
#   3 -> 5 -> 5 (delta 2) and C lost exactly a quarter (98,304/131,072 held).
#   12/16 = 3/4, the same fraction as the store. The N-sweep makes that
#   fraction say whether it is a partition, a saturation, or a stall.
#
# THE ARM (one variable: the dispatch count)
#   h470_sob_probe.c is h361_replay.c unchanged (the h361/h381 A1 bytes: one
#   (1,0) alloc, N identical dispatches, one target+N wait) plus three reads
#   of the 4-byte SOB at 0x1000007FFC101000 and the CG/CQ_PI witnesses. The
#   ONLY change for this driver is GAUDI_RPY_REPS = N (h475, default 16), which
#   bounds the rep loop; rep0's alloc bytes and the wait target+N are unchanged.
#   Every run prints the descriptor's own sync words (engagement proof):
#   dw0@0x140, so0Val@0x148, so1Val@0x150 and the brains bytes @0x020/0x024.
#
# SOURCE READING (h:/code/cpp/ml/intel/Intel_Gaudi3_Software; recorded, not
# re-derived here, and quoted alongside every table):
#   specs/gaudi2/mme.h:248-286  MmeSyncObject: dw0 = signalMask0:6, signalEn0:1,
#     signalMask1:6, signalEn1:1, masterWaitForSlaveFence, slaveSendFence2Master,
#     slaveSignalEn, slave0/1UseSlaveSOAddr, slave0/1UseMasterSOAddrPlus4;
#     dw2 = so0Val {soValue:15, soReserved:15, soPerfEn:1, soOp:1}.
#   mme/src/mme_common/mme_signal_info.cpp:121-150  countSignals: with
#     signalMask = e_mme_outer_loop (63, all loops) the count is 1 -- ONE signal
#     per descriptor; a storing descriptor must signal (:58-61 MME_ASSERT).
#   mme_signal_info.cpp:264-272  initializeSyncObjectConfig: so0Addr=0,
#     soValue=1, soOp=1 (the vendor default the probe's 0x80000001 mirrors).
#   mme_signal_info.cpp:256-263  initializeSlaveSignaling: masterWaitForSlaveFence
#     = 1 iff some aguX.slaveEn is set and slaveSignaling is false;
#     slaveSendFence2Master follows; slaveSignalEn = slaveSignaling.
#   mme/src/gaudi2/mme_descriptor_generator.cpp:866-874  a slave SO address is
#     valid only when signalEnX && slaveSignalEn && slaveXUseSlaveSOAddr.
#   CONSEQUENCE, pre-registered before the data: with mask=all-loops and a
#   storing descriptor the source predicts SOB = N, not 3N/4. A 12-at-16 is
#   NOT a mask/descriptor defect. The two live readings are (a) four dispatches
#   never completed their outer loop (stall/queue, execution side) or (b) the
#   slave MME is enabled on every brain and its completions are fenced to the
#   master, not signalled -- the SOB counts master-side signals only. (b) is
#   the only source-level account of "the store and the signal lose the same
#   quarter"; its next arm (read the slave SO address, or set slaveSignalEn +
#   slave0UseSlaveSOAddr with a second SOB) belongs to a NEXT round.
#
# THE FOUR PRE-REGISTERED SHAPES (11.100 verbatim; NO fifth branch)
#   a  SOB = 3N/4 at every N        -> the lost quarter is a fixed partition
#                                       (store/signal share the same lane mask)
#   b  SOB = 12 for every N >= 12   -> a saturating counter, not a dispatch term
#   c  SOB = N at small N and 12 at 16 -> the engine stalls at 12
#   d  SOB = 0 at N = 1             -> the single dispatch never signals
#                                       (the cleanest arm)
#   Any other table is a FIFTH SHAPE: record it and CLOSE; do not invent one.
#   DISAMBIGUATION (fixed here, before the data): 3N/4 is integral only at
#   N=4,8,16, so shape a is asserted there; the predicates are evaluated in the
#   order d, a, c, b and the first that holds is the branch. A table matching
#   none is refused (exit 1). A read fault or a failed submit is INCONCLUSIVE
#   (exit 2), never a branch.
#
# USAGE
#   ./h475_probe.sh --selftest   # card-free: the four branches + refusals + fault
#   ./h475_probe.sh sweep        # ON THE CARD: build, gate (0 submits), 5 submits
#   ./h475_probe.sh branch [csv] # card-free: apply exactly one pre-registered shape
#   ./h475_probe.sh fp16         # ON THE CARD: h402 fp16 dimW=32 per-submit arm
#   ./h475_probe.sh append [csv] # card-free: the 11.101 draft (table + one branch)
#   ./h475_probe.sh --help
set -u

SOB_ADDR_HEX="0x1000007FFC101000"
PROBE_IMG_DEFAULT="/tmp/h383probe/h383_base.bin"
PROBE_DIR_DEFAULT="/tmp/h475probe"
BUSID="0000:01:00.0"

# ---------------------------------------------------------------------------
# the pre-registered classifier. $1..$5 = S(1) S(2) S(4) S(8) S(16) terminal
# SOB; $6 = fault flag (0|1). Prints the branch, returns 0; a fifth shape /
# non-monotone returns 1; a fault returns 2.
# ---------------------------------------------------------------------------
h475_verdict() {
    local s1=$1 s2=$2 s4=$3 s8=$4 s16=$5 fault=${6:-0}
    case "$s1$s2$s4$s8$s16$fault" in
        *[!0-9]*) echo "NO VERDICT: non-numeric sweep"; return 1 ;;
    esac
    if [ "$fault" -ne 0 ]; then
        echo "INCONCLUSIVE: a read faulted or a submit failed -- no verdict, stop (<=1 fault)"
        return 2
    fi
    # d: the single dispatch never signals (checked first -- "the cleanest arm")
    if [ "$s1" -eq 0 ]; then
        echo "BRANCH d (SOB = 0 at N = 1): the single dispatch never signals (the cleanest arm)"
        return 0
    fi
    # a: SOB = 3N/4 at the integral N (4,8,16)
    if [ "$s4" -eq 3 ] && [ "$s8" -eq 6 ] && [ "$s16" -eq 12 ]; then
        echo "BRANCH a (SOB = 3N/4 at every N): the lost quarter is a fixed partition (store/signal share the same lane mask)"
        return 0
    fi
    # c: SOB = N at small N and 12 at 16
    if [ "$s1" -eq 1 ] && [ "$s2" -eq 2 ] && [ "$s4" -eq 4 ] && [ "$s8" -eq 8 ] && [ "$s16" -eq 12 ]; then
        echo "BRANCH c (SOB = N at small N and 12 at 16): the engine stalls at 12"
        return 0
    fi
    # b: SOB = 12 for every N >= 12 (only N=16 in the sweep)
    if [ "$s16" -eq 12 ]; then
        echo "BRANCH b (SOB = 12 for every N >= 12): a saturating counter, not a dispatch term"
        return 0
    fi
    echo "NO VERDICT: {S1=$s1,S2=$s2,S4=$s4,S8=$s8,S16=$s16} is not one of the four pre-registered shapes (fifth shape -- record and CLOSE)"
    return 1
}

# parse one sweep log into a CSV row: N,sob_pre,sob_t1,sob_t5,cg_pre,cg_t1,
# cg_t5,cq_pre,cq_t1,cq_t5,retired,c_correct,c_wrong,sob_read_rc,wait_rc,result
h475_row() {   # $1 log  $2 N
    awk -v N="$2" '
        /^\[sob\] summary:/ {
            for (i = 1; i <= NF; i++) { n = split($i, a, "="); if (n == 2) v[a[1]] = a[2] }
            pre = v["pre"]; t1 = v["t1"]; t5 = v["t5"]; src = v["rc"];
            cgp = v["cg_pre"]; cgt1 = v["cg_t1"]; cgt5 = v["cg_t5"];
            cqp = v["cq_pi_pre"]; cq1 = v["cq_pi_t1"]; cq5 = v["cq_pi_t5"];
        }
        /^\[rpy\] launch submit / {
            if (match($0, /launch submit [-0-9]+/)) { x = substr($0, RSTART + 14, RLENGTH - 14); ssub = x }
            if (match($0, /wait rc=[-0-9]+/))        { wrc = substr($0, RSTART + 8, RLENGTH - 8) }
        }
        /^\[rpy\] CG counter probe:/ {
            if (match($0, /retired=[-0-9]+/)) { ret = substr($0, RSTART + 8, RLENGTH - 8) }
        }
        /^\[rpy\] C\[/ {
            if (match($0, /1536\.0=[0-9]+/))   { cc = substr($0, RSTART + 7, RLENGTH - 7) }
            if (match($0, /mismatches=[0-9]+/)) { cw = substr($0, RSTART + 11, RLENGTH - 11) }
        }
        /^\[rpy\] RESULT=/ { res = $0; sub(/^\[rpy\] RESULT=/, "", res) }
        END {
            if (ret == "") ret = (res == "LAUNCH_RETIRED") ? N : "NA";
            if (pre == "") { print N ",NA,NA,NA,NA,NA,NA,NA,NA,NA,NA,NA,NA,1," (ssub == "" ? "NA" : ssub) ",NO_SUMMARY"; exit }
            print N "," pre "," t1 "," t5 "," cgp "," cgt1 "," cgt5 "," cqp "," cq1 "," cq5 "," \
                  ret "," cc "," cw "," src "," (wrc == "" ? "NA" : wrc) "," res
        }' "$1"
}

_selftest_case() {   # $1 label  $2 want(a|b|c|d|REFUSE|FAULT)  $3..$7 S1 S2 S4 S8 S16  [$8 fault]
    local label=$1 want=$2 s1=$3 s2=$4 s4=$5 s8=$6 s16=$7 fault=${8:-0}
    local out rc
    out=$(h475_verdict "$s1" "$s2" "$s4" "$s8" "$s16" "$fault")
    rc=$?
    echo "  $label -> $out"
    case "$want" in
        FAULT)  [ "$rc" -eq 2 ] && printf '%s' "$out" | grep -q INCONCLUSIVE ;;
        REFUSE) [ "$rc" -eq 1 ] && ! printf '%s' "$out" | grep -q 'BRANCH' ;;
        *)      [ "$rc" -eq 0 ] && printf '%s' "$out" | grep -q "BRANCH $want" ;;
    esac
}

_selftest() {
    local fails=0
    echo "=== h475 --selftest: planted sweep tables -> exactly four branches + refusal ==="
    # d: single dispatch never signals (S1=0)
    _selftest_case "d  S=[0,1,3,6,12] " d 0 1 3 6 12 || fails=$((fails + 1))
    _selftest_case "d  S=[0,0,0,0,0]  " d 0 0 0 0 0  || fails=$((fails + 1))
    # a: 3N/4 at the integral N
    _selftest_case "a  S=[1,2,3,6,12] " a 1 2 3 6 12 || fails=$((fails + 1))
    _selftest_case "a  S=[1,1,3,6,12] " a 1 1 3 6 12 || fails=$((fails + 1))
    # c: SOB = N at small N and 12 at 16
    _selftest_case "c  S=[1,2,4,8,12] " c 1 2 4 8 12 || fails=$((fails + 1))
    # b: top=12, neither proportional nor linear nor dead-single
    _selftest_case "b  S=[1,1,3,5,12] " b 1 1 3 5 12 || fails=$((fails + 1))
    _selftest_case "b  S=[2,2,2,2,12] " b 2 2 2 2 12 || fails=$((fails + 1))
    # fifth shapes must be REFUSED (nonzero, no branch named)
    _selftest_case "5th S=[1,2,3,5,7]" REFUSE 1 2 3 5 7 || fails=$((fails + 1))
    _selftest_case "5th S=[2,2,2,2,2]" REFUSE 2 2 2 2 2 || fails=$((fails + 1))
    _selftest_case "5th S=[1,2,4,8,10]" REFUSE 1 2 4 8 10 || fails=$((fails + 1))
    # a fault is INCONCLUSIVE, never a branch
    _selftest_case "fault S1=0        " FAULT 0 0 0 0 0 1 || fails=$((fails + 1))
    if [ "$fails" -ne 0 ]; then
        echo "h475 --selftest: FAIL ($fails case(s)) -- the four-shape map is not live"
        return 1
    fi
    echo "h475 --selftest: PASS (four shapes named; three fifth shapes and one fault refused)"
    return 0
}

# ---------------------------------------------------------------------------
# sweep (ON THE CARD): build, a zero-submit gate, then N = 1,2,4,8,16 (one
# submit each). Writes h475_sweep_N<N>.log, h475_sweep.csv, prints the table.
# ---------------------------------------------------------------------------
sweep() {
    local DIR="${GAUDI_H475_DIR:-$PROBE_DIR_DEFAULT}"
    cd "$DIR" 2>/dev/null || { echo "h475 sweep: $DIR missing -- stage the probe first" >&2
        echo "SWEEP_VERDICT=NOT_RUN (probe dir absent)"; return 2; }

    local IMG=""
    for c in "${GAUDI_H475_IMG:-}" "$PROBE_IMG_DEFAULT" \
             /tmp/h361probe/h361_base.bin /tmp/h340probe/h340_base.bin; do
        [ -n "$c" ] && [ -f "$c" ] && { IMG=$c; break; }
    done
    if [ -z "$IMG" ]; then
        echo "h475 sweep: no anchored image (h383/h361/h340_base.bin)" >&2
        echo "SWEEP_VERDICT=NOT_RUN (probe image absent)"; return 3
    fi

    echo "=== H475 SWEEP @ $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
    echo "host=$(hostname) kernel=$(uname -r) image=$IMG dir=$DIR"
    md5sum h470_sob_probe.c "$IMG" 2>/dev/null

    echo "--- BUILD (host gcc; standalone replay, NOT a backend rebuild) ---"
    gcc -O2 -Wall -Wextra -I. -I/usr/include/drm -o h475_sob_probe h470_sob_probe.c \
        -L/usr/lib/habanalabs -lscal -lhl-thunk 2>&1
    local brc=$?
    echo "build_exit=$brc"
    if [ "$brc" -ne 0 ]; then
        echo "STOP: the probe did not build -- no submit made."
        echo "SWEEP_VERDICT=NOT_RUN (build failed)"; return 4
    fi

    echo "--- pre-card branch selftest (must enumerate exactly four branches) ---"
    bash "$0" --selftest || { echo "STOP: the branch map is not live -- no submit made."
        echo "SWEEP_VERDICT=NOT_RUN (selftest FAIL)"; return 5; }

    echo "--- GATE (GAUDI_RPY_ARM=B GAUDI_RPY_REPS=16 GAUDI_RPY_GATE_ONLY=1; ZERO submits) ---"
    GAUDI_RPY_ARM=B GAUDI_RPY_REPS=16 GAUDI_RPY_GATE_ONLY=1 timeout 120 \
        ./h475_sob_probe "$BUSID" "$IMG" > h475_gate.log 2>&1
    local grc=$?
    grep -E 'GATE|dispatch count N=|sobdesc|STOP' h475_gate.log
    echo "gate_exit=$grc"
    if grep -qE '\[rpy\] (img-chunk|operands) +#[0-9]|\[rpy\] launch submit' h475_gate.log; then
        echo "STOP: the gate-only arm made a submit -- contract violated."
        echo "SWEEP_VERDICT=NOT_RUN (gate violated)"; return 6
    fi
    if ! grep -q 'GATE all invariants PASS -- gate-only, no submit' h475_gate.log; then
        echo "STOP: the pre-card gate is RED -- no submit made."
        echo "SWEEP_VERDICT=NOT_RUN (gate RED)"; return 6
    fi

    : > h475_sweep.csv
    echo "N,sob_pre,sob_t1,sob_t5,cg_pre,cg_t1,cg_t5,cq_pre,cq_t1,cq_t5,retired,c_correct,c_wrong,sob_read_rc,wait_rc,result" >> h475_sweep.csv
    local N row fault=0
    for N in 1 2 4 8 16; do
        echo "--- SUBMIT N=$N (GAUDI_RPY_ARM=B GAUDI_RPY_REPS=$N) ---"
        GAUDI_RPY_ARM=B GAUDI_RPY_REPS="$N" timeout 120 \
            ./h475_sob_probe "$BUSID" "$IMG" > "h475_sweep_N$N.log" 2>&1
        local arc=$?
        local sobdesc
        sobdesc=$(grep -m1 '^\[sobdesc\] dw0' "h475_sweep_N$N.log")
        echo "  ${sobdesc:-[sobdesc] MISSING}"
        grep -m1 '^\[sobdesc\] so0Val' "h475_sweep_N$N.log" || true
        grep -m1 '^\[sobdesc\] brains' "h475_sweep_N$N.log" || true
        row=$(h475_row "h475_sweep_N$N.log" "$N")
        echo "  row: $row"
        echo "$row" >> h475_sweep.csv
        grep -m1 '^\[rpy\] C\[' "h475_sweep_N$N.log" || true
        grep -m1 '^\[rpy\] CG counter probe' "h475_sweep_N$N.log" || true
        grep -m1 '^\[rpy\] launch submit' "h475_sweep_N$N.log" || true
        grep -m1 '^\[rpy\] RESULT=' "h475_sweep_N$N.log" || true
        local rN rpre rt1 rt5 rcgp rcg1 rcg5 rq0 rq1 rq5 rret rcc rcw rsrc rwrc rres
        IFS=, read -r rN rpre rt1 rt5 rcgp rcg1 rcg5 rq0 rq1 rq5 rret rcc rcw rsrc rwrc rres <<< "$row"
        if [ "$rsrc" != "0" ] || [ "$rwrc" = "-99" ] || [ "$rres" = "NO_SUMMARY" ]; then
            echo "STOP: N=$N produced no clean sweep row (sob_read_rc=$rsrc wait_rc=$rwrc result=$rres)."
            echo "SWEEP_VERDICT=INCONCLUSIVE (N=$N; a reset is reported, not hidden)"
            fault=1; break
        fi
    done

    echo "=== SWEEP TABLE (terminal SOB at t=5 s; all three witnesses) ==="
    printf '%-3s %-8s %-8s %-8s %-7s %-7s %-7s %-8s %-9s %-6s\n' \
           N SOB_pre SOB_1s SOB_5s CG_pre CG_1s CG_5s retired C_ok C_bad
    awk -F, 'NR > 1 { printf "%-3s %-8s %-8s %-8s %-7s %-7s %-7s %-8s %-9s %-6s\n",
               $1,$2,$3,$4,$5,$6,$7,$11,$12,$13 }' h475_sweep.csv
    if [ "$fault" -ne 0 ]; then
        echo "SWEEP_VERDICT=INCONCLUSIVE (a fault was seen; a reset is reported, not hidden)"
        return 7
    fi
    # the ruling, from the pre-registered map (no post-hoc branch)
    local vrc=0
    h475_sweep_branch h475_sweep.csv || vrc=$?
    [ "$vrc" -eq 0 ] && echo "SWEEP_VERDICT=BRANCH_NAMED" || echo "SWEEP_VERDICT=NO_BRANCH"
    return "$vrc"
}

# read the CSV and run the pre-registered classifier on it
h475_sweep_branch() {   # $1 csv
    local csv=$1
    local -a s1 s2 s4 s8 s16
    local n pre t1 t5 cgp cg1 cg5 cqp cq1 cq5 ret cc cw src wrc res fault=0 seen=0
    local have1=0 have2=0 have4=0 have8=0 have16=0
    S1=""; S2=""; S4=""; S8=""; S16=""
    while IFS=, read -r n pre t1 t5 cgp cg1 cg5 cqp cq1 cq5 ret cc cw src wrc res; do
        [ "$n" = "N" ] && continue
        [ -z "$n" ] && continue
        seen=$((seen + 1))
        case "$n" in
            1) have1=1; S1=$t5 ;;
            2) have2=1; S2=$t5 ;;
            4) have4=1; S4=$t5 ;;
            8) have8=1; S8=$t5 ;;
            16) have16=1; S16=$t5 ;;
        esac
        # monotone sanity per row (pre <= t1 <= t5)
        case "$pre$t1$t5" in
            *[!0-9]*) fault=1 ;;
            *) [ "$pre" -le "$t1" ] && [ "$t1" -le "$t5" ] || fault=1 ;;
        esac
        [ "$src" = "NA" ] && fault=1
        [ "$src" != "NA" ] && [ "$src" -ne 0 ] 2>/dev/null && fault=1
        [ "$wrc" = "-99" ] && fault=1
    done < "$csv"
    if [ "$seen" -ne 5 ] || [ $((have1 + have2 + have4 + have8 + have16)) -ne 5 ]; then
        echo "  RULING: REFUSED -- the CSV does not hold exactly the five N rows (1,2,4,8,16)"
        return 1
    fi
    echo "  RULING (pre-registered shapes, evaluated d,a,c,b):"
    h475_verdict "$S1" "$S2" "$S4" "$S8" "$S16" "$fault"
}
S1=""; S2=""; S4=""; S8=""; S16=""

# ---------------------------------------------------------------------------
# branch (card-free): the ruling on a fetched CSV
# ---------------------------------------------------------------------------
branch() {
    local csv=${1:-h475_sweep.csv}
    if [ ! -f "$csv" ]; then
        echo "h475 branch: $csv not found (run the sweep or pass the CSV)" >&2
        return 2
    fi
    echo "=== H475 BRANCH ruling on $csv ==="
    printf '%-3s %-8s %-8s %-8s %-7s %-7s %-7s %-8s %-9s %-6s %-6s\n' \
           N SOB_pre SOB_1s SOB_5s CG_pre CG_1s CG_5s retired C_ok C_bad wait_rc
    awk -F, 'NR > 1 { printf "%-3s %-8s %-8s %-8s %-7s %-7s %-7s %-8s %-9s %-6s %-6s\n",
               $1,$2,$3,$4,$5,$6,$7,$11,$12,$13,$15 }' "$csv"
    echo "  source reading: mask=all-loops (mme_signal_info.cpp:121-150) predicts SOB=N;"
    echo "  slave signaling (mme_signal_info.cpp:256-263; generator:866-874) is the"
    echo "  only source-level account of a store/signal common quarter."
    local vrc=0
    h475_sweep_branch "$csv" || vrc=$?
    return "$vrc"
}

# ---------------------------------------------------------------------------
# fp16 (ON THE CARD): h402 fp16 C dimW=32 per-submit arm (h340 posting form)
# ---------------------------------------------------------------------------
fp16() {
    local DIR="${GAUDI_H475_DIR:-$PROBE_DIR_DEFAULT}"
    cd "$DIR" 2>/dev/null || { echo "h475 fp16: $DIR missing" >&2
        echo "FP16_VERDICT=NOT_RUN (probe dir absent)"; return 2; }
    local IMG=""
    for c in "${GAUDI_H475_IMG:-}" "$PROBE_IMG_DEFAULT" /tmp/h361probe/h361_base.bin; do
        [ -n "$c" ] && [ -f "$c" ] && { IMG=$c; break; }
    done
    [ -z "$IMG" ] && { echo "h475 fp16: no anchored image" >&2
        echo "FP16_VERDICT=NOT_RUN (probe image absent)"; return 3; }

    echo "=== H475 FP16 dimW=32 per-submit arm @ $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
    echo "host=$(hostname) kernel=$(uname -r) image=$IMG"
    md5sum h402_c_fp16_probe.c "$IMG" 2>/dev/null
    echo "--- BUILD (host gcc; plain probe, NOT a tree kernel) ---"
    gcc -O2 -Wall -Wextra -I. -I/usr/include/drm -o h402_c_fp16_probe h402_c_fp16_probe.c \
        -L/usr/lib/habanalabs -lscal -lhl-thunk 2>&1
    local brc=$?
    echo "build_exit=$brc"
    [ "$brc" -ne 0 ] && { echo "FP16_VERDICT=NOT_RUN (build failed)"; return 4; }

    echo "--- gate-only (GAUDI_RPY_SHAPE=a GAUDI_RPY_GATE_ONLY=1; ZERO submits) ---"
    GAUDI_RPY_SHAPE=a GAUDI_RPY_GATE_ONLY=1 timeout 120 ./h402_c_fp16_probe "$BUSID" "$IMG" \
        > h475_fp16_gate.log 2>&1
    grep -E 'GATE|STOP' h475_fp16_gate.log || true
    if ! grep -q 'GATE_VERDICT=PASS' h475_fp16_gate.log; then
        echo "STOP: fp16 gate RED -- no submit made."; echo "FP16_VERDICT=NOT_RUN (gate RED)"; return 5
    fi

    echo "--- THE FP16 SUBMIT (one dispatch, (1,1) alloc, one barrier, wait target+1) ---"
    GAUDI_RPY_SHAPE=a timeout 120 ./h402_c_fp16_probe "$BUSID" "$IMG" > h475_fp16.log 2>&1
    echo "arm_exit=$?"
    grep -E 'h383 shape=|launch submit|launch wait rc|C_VERDICT|TIMING|RESULT=|MME_CTRL' h475_fp16.log || true

    local cv wrc wcall
    cv=$(grep -m1 '^\[rpy\] C_VERDICT=' h475_fp16.log | sed 's/^.*C_VERDICT=\([A-Z]*\).*/\1/')
    wrc=$(grep -m1 '^\[rpy\] launch wait rc=' h475_fp16.log | sed 's/^.*wait rc=\([-0-9]*\).*/\1/')
    wcall=$(grep -m1 '^\[rpy\] wait_call_ms=' h475_fp16.log | sed 's/^.*wait_call_ms=\([0-9.]*\).*/\1/')
    local pass=FAIL
    if [ "$cv" = "PASS" ] && [ "$wrc" = "0" ] && [ -n "$wcall" ]; then
        awk -v w="$wcall" 'BEGIN { exit !(w < 5000.0) }' && pass=PASS
    fi
    echo "FP16_VERDICT=$pass (C_VERDICT=$cv wait_rc=$wrc wait_call_ms=${wcall:-NA}; pass = C PASS AND wait rc 0 AND wait-call < 5000 ms)"
    [ "$pass" = "PASS" ] && return 0 || return 1
}

# ---------------------------------------------------------------------------
# append (card-free): the 11.101 draft -- table + exactly one branch
# ---------------------------------------------------------------------------
append() {
    local csv=${1:-h475_sweep.csv}
    echo "=== 11.101 DRAFT (dropped into the report; mme-code-research.md is NOT edited) ==="
    echo "### 11.101 the MME N-sweep -- <table> and the one branch"
    if [ -f "$csv" ]; then
        branch "$csv"
    else
        echo "  (no CSV: run the sweep first; every cell below is NOT MEASURED)"
        printf '%-3s %-8s %-8s %-8s %-7s %-7s %-7s %-8s %-9s %-6s\n' \
               N SOB_pre SOB_1s SOB_5s CG_pre CG_1s CG_5s retired C_ok C_bad
        echo "  RULING: NOT MEASURED"
    fi
    cat <<'EOF'
  Source reading (recorded, not re-derived):
    - mme.h:248-286          MmeSyncObject; dw2 so0Val {soValue:15, soOp:1}.
    - mme_signal_info.cpp:121-150  mask=all loops -> countSignals = 1 signal/desc.
    - mme_signal_info.cpp:256-263  masterWaitForSlaveFence iff aguX.slaveEn && !slaveSignaling.
    - mme_signal_info.cpp:264-272  so0Addr=0, soValue=1, soOp=1 (vendor default).
    - mme_descriptor_generator.cpp:866-874  slave SO addr valid iff signalEnX && slaveSignalEn && slaveXUseSlaveSOAddr.
  Predicted before data: SOB = N (one signal per storing descriptor).
EOF
}

case "${1:-}" in
    --selftest) _selftest; exit $? ;;
    --help|-h)  sed -n '2,86p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    sweep)      sweep; exit $? ;;
    branch)     branch "${2:-h475_sweep.csv}"; exit $? ;;
    fp16)       fp16; exit $? ;;
    append)     append "${2:-h475_sweep.csv}"; exit $? ;;
    *) echo "usage: $0 --selftest|sweep|branch [csv]|fp16|append [csv]|--help" >&2; exit 2 ;;
esac
