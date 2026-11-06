#!/bin/bash
# h66 · isolate the S26 fence carrier's `tpc_lbw_bresp_err` on DCORE0_TPC0.
#
# h65 named three suspects and picked none. This probe separates them by
# MECHANISM rather than by knob: the error is a TPC-initiated LBW access, and
# the carrier has exactly one of those - the descriptor's completion SO write
# (`so.message` -> the dcore's SM objects 32..37). The arm CB is QMAN packets
# and the gate is a QMAN packet_fence, so neither can raise a TPC LBW error.
#
# ORDER_FENCE_NOWAIT=1 does NOT test this: it omits only packet_fence and keeps
# so.message. GGML_GAUDI_ORDER_FENCE_SO_WRITE=0 (h66) drops the write itself.
#
#   ./run_device.sh --host <h> -- ./h66_probe.sh <arm> <attempt-tag> [arg]
#
# Arms (ONE model run each - the fault budget is one reset per invocation):
#   default  no fence; the text baseline (expect compact 39661e80 len 42)
#   fence    ORDER_FENCE=1, full carrier (expect the h65 fault)
#   nowait   ORDER_FENCE=1 + NOWAIT=1   -> still faults? the fence is innocent
#   nowrite  ORDER_FENCE=1 + NOWAIT=1 + SO_WRITE=0 -> still faults? the write is
#            innocent and the arm CB is implicated
#   dcore3   ORDER_FENCE=1 + TPC_DCORE_MASK=8 (dcore3 only): if coherent, the
#            fault is dcore0-specific and no dcore0 TPC may write an SOB
#   sobase   ORDER_FENCE=1 + SO_BASE=<arg> (moves the SOB objects; needs a value)
#
# ORDER_FENCE is never set to 0: env_on() treats "0" as ON.

cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
mkdir -p /mnt/run_logs/gaudi

M8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf

ARM=${1:-}
ATT=${2:-a1}
ARG=${3:-}
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)

echo "=== h66 arm=$ARM attempt=$ATT rev=$REV arg=${ARG:-<none>} ==="
echo "  launch: GGML_GAUDI_LAUNCH=${GGML_GAUDI_LAUNCH:-<unset>}"

if [ ! -x ./p1_race.sh ]; then
    echo "FAIL: ./p1_race.sh is missing in $(pwd)"
    exit 2
fi

# the h65 text extraction, unchanged: a failure is a non-empty text mismatch or
# an empty extraction (never hash an empty side)
_arm() {
    local tag=$1
    local raw out
    raw=/mnt/run_logs/gaudi/h66_raw_${tag}_${ATT}.log
    out=/mnt/run_logs/gaudi/h66_${tag}_${ATT}.log
    echo "=== ARM ${tag}"
    P1_MODEL=$M8 P1_RAW=$raw P1_RUNS=1 P1_TOK=8 ./p1_race.sh -c 512 2>&1 | tee "$out"
    local rc=${PIPESTATUS[0]}

    # h66 signals, always printed: the cfg line, the actual SO/monitor ids, the
    # teardown counters, and any card-fault signature.
    echo "--- cfg/ids ---"
    grep -E '^\[s26-cfg\]|^\[s26-so\]' "$raw" | head -8
    echo "--- teardown ---"
    grep -E '^\[gaudi-timing\] --- S26' "$raw" | tail -1
    echo "--- faults ---"
    grep -E 'not completed|Compute error|EBUSY|reset|AXI' "$raw" | head -8

    local txt sha len
    txt=$(sed -n '/^> France$/,/^Exiting/p' "$raw" |
        grep -v -E 't/s|llama_perf|^[[:space:]]*$|^Exiting|^> France')
    if [ -z "$txt" ]; then
        echo "=== ARM ${tag} rc=${rc} FAIL: empty extraction -- refusing to hash (e3b0c442 trap)"
        ARM_SHA=""
        return 1
    fi
    sha=$(printf '%s' "$txt" | sha256sum | cut -d' ' -f1)
    len=${#txt}

    local tmp54 sha54 len54
    tmp54=/tmp/h66_${tag}_${ATT}_h54.txt
    sed -n '/^> France$/,/^\[ Prompt:/p' "$raw" | sed '1d;$d' | sed '1{/^$/d}' > "$tmp54"
    sha54=$(sha256sum "$tmp54" | cut -d' ' -f1)
    len54=$(wc -c < "$tmp54")
    printf '=== ARM %s rc=%d\n' "$tag" "$rc"
    printf '    compact_sha256=%s compact_len=%d\n' "$sha" "$len"
    printf '    h54_sha256=%s h54_len=%d\n' "$sha54" "$len54"
    ARM_SHA=$sha
    ARM_SHA54=$sha54
    if [ "$rc" -ne 0 ]; then
        echo "    FAIL: p1_race rc=$rc"
        return 1
    fi
}

# the round's baseline env for every arm, identical to h65's text1b
export GGML_GAUDI_CLAIM_EXTRA=1
export GGML_GAUDI_CLAIM_DELTA=1
unset GGML_GAUDI_ORDER_FENCE GGML_GAUDI_ORDER_FENCE_NOWAIT \
      GGML_GAUDI_ORDER_FENCE_SO_WRITE GGML_GAUDI_ORDER_FENCE_SO_BASE \
      GGML_GAUDI_ORDER_FENCE_POLL GGML_GAUDI_ORDER_FENCE_TRACE \
      GGML_GAUDI_TPC_DCORE_MASK

case "$ARM" in
    default)
        _arm default || exit 1
        echo "=== RESULT default compact=$ARM_SHA"
        ;;
    # the fence carrier at a chosen pass size: ARG-3 = GGML_GAUDI_BATCH_CHUNKS
    fencechunks)
        export GGML_GAUDI_ORDER_FENCE=1 GGML_GAUDI_BATCH_CHUNKS="${3:-64}"
        _arm fencechunks
        echo "=== RESULT fencechunks(${3:-64}) compact=${ARM_SHA:-<none>}"
        ;;
    # control for fencesmall: the same tiny passes with the carrier OFF
    smallbase)
        export GGML_GAUDI_BATCH_CHUNKS=16
        unset GGML_GAUDI_ORDER_FENCE
        _arm smallbase
        echo "=== RESULT smallbase compact=${ARM_SHA:-<none>}"
        ;;
    # the fence carrier with tiny passes: if a pass holding one or two gates
    # retires and the full pass does not, the defect is how gates interact
    # inside one CS, not any single gate.
    fencesmall)
        export GGML_GAUDI_ORDER_FENCE=1 GGML_GAUDI_BATCH_CHUNKS=16
        _arm fencesmall
        echo "=== RESULT fencesmall compact=${ARM_SHA:-<none>}"
        ;;
    # the producer queue writes the consumer's fence register, then the gate
    fenceprod)
        export GGML_GAUDI_ORDER_FENCE=1 GGML_GAUDI_ORDER_FENCE_PROBE=3
        _arm fenceprod
        echo "=== RESULT fenceprod compact=${ARM_SHA:-<none>}"
        ;;
    # the monitor's action without the LBW bit (the vendor source never sets it)
    fencenolbw)
        export GGML_GAUDI_ORDER_FENCE=1 GGML_GAUDI_ORDER_LBW=0
        _arm fencenolbw
        echo "=== RESULT fencenolbw compact=${ARM_SHA:-<none>}"
        ;;
    # the QMAN itself writes 1 to the address we arm the monitor at, then the
    # fence waits for it: separates "wrong address" from "CP does not see LBW"
    fenceqman)
        export GGML_GAUDI_ORDER_FENCE=1 GGML_GAUDI_ORDER_FENCE_PROBE=2
        _arm fenceqman
        echo "=== RESULT fenceqman compact=${ARM_SHA:-<none>}"
        ;;
    # a fence that is satisfied by construction (dec 0, target 0): if the pass
    # still wedges, packet_fence cannot be used from this submission shape
    fencezero)
        export GGML_GAUDI_ORDER_FENCE=1 GGML_GAUDI_ORDER_FENCE_PROBE=1
        _arm fencezero
        echo "=== RESULT fencezero compact=${ARM_SHA:-<none>}"
        ;;
    # the vendor sets REGISTER|MESSAGE on every packet of the wait CB; ours carry
    # no barrier by default.
    fencebar)
        export GGML_GAUDI_ORDER_FENCE=1 GGML_GAUDI_ORDER_FENCE_BARRIERS=1
        _arm fencebar
        echo "=== RESULT fencebar compact=${ARM_SHA:-<none>}"
        ;;
    # the QMAN producer signal instead of the TPC descriptor SO write
    fencedsig)
        export GGML_GAUDI_ORDER_FENCE=1 GGML_GAUDI_ORDER_SIGNAL=1
        _arm fencedsig
        echo "=== RESULT fencedsig compact=${ARM_SHA:-<none>}"
        ;;
    # the fence carrier with pass pipelining OFF: two passes in flight share the
    # same monitor ids and fence registers, and a later pass's arm overwrites a
    # monitor whose wait is still pending.
    fencenp)
        export GGML_GAUDI_ORDER_FENCE=1 GGML_GAUDI_BATCH_PIPE=0
        _arm fencenp
        echo "=== RESULT fencenp compact=${ARM_SHA:-<none>}"
        ;;
    fence)
        export GGML_GAUDI_ORDER_FENCE=1 GGML_GAUDI_ORDER_FENCE_TRACE=1
        _arm fence
        echo "=== RESULT fence compact=${ARM_SHA:-<none>}"
        ;;
    nowait)
        export GGML_GAUDI_ORDER_FENCE=1 GGML_GAUDI_ORDER_FENCE_NOWAIT=1
        _arm nowait
        echo "=== RESULT nowait compact=${ARM_SHA:-<none>}"
        ;;
    nowrite)
        export GGML_GAUDI_ORDER_FENCE=1 GGML_GAUDI_ORDER_FENCE_NOWAIT=1
        export GGML_GAUDI_ORDER_FENCE_SO_WRITE=0
        _arm nowrite
        echo "=== RESULT nowrite compact=${ARM_SHA:-<none>}"
        ;;
    dcore3)
        export GGML_GAUDI_ORDER_FENCE=1
        export GGML_GAUDI_TPC_DCORE_MASK=8
        _arm dcore3
        echo "=== RESULT dcore3 compact=${ARM_SHA:-<none>}"
        ;;
    sobase)
        if [ -z "$ARG" ]; then
            echo "FAIL: sobase needs an object id (e.g. 60)"
            exit 2
        fi
        export GGML_GAUDI_ORDER_FENCE=1
        export GGML_GAUDI_ORDER_FENCE_SO_SLOT="$ARG"
        _arm sobase
        echo "=== RESULT sobase($ARG) compact=${ARM_SHA:-<none>}"
        ;;
    # in-flight poll: the pass stalls, but the [s26-poll] rows printed while it
    # is live say whether the producer SOB reached the arm target and whether
    # the fence counter ever moved.
    poll)
        export GGML_GAUDI_ORDER_FENCE=1 GGML_GAUDI_ORDER_FENCE_POLL=50
        raw=/mnt/run_logs/gaudi/h66_poll_${ATT}.log
        echo "=== POLL: --temp 0 -n 4, poll every 50 ms"
        ./llama-cli -m "$M8" -p France -n 4 -ngl 99 --temp 0 -st 2>&1 | tee "$raw"
        rc=${PIPESTATUS[0]}
        echo "=== POLL rc=$rc cfg=$(grep -ac 's26-cfg' "$raw") poll_rows=$(grep -ac 's26-poll' "$raw")"
        grep -aE 's26-cfg|s26-so|s26-poll' "$raw" | head -80
        ;;
    # the card-proven control: monitor A's action writes 1 into the QMAN fence
    # register and the host reads it back (S26 §13). If this fails, the device or
    # the toolchain is the problem, not the new rung.
    sob0)
        echo "=== RUNG sob_fence0 --lbwprobe (proven shim)"
        GGML_GAUDI_BATCH=0 GAUDI_S26_LBWPROBE=1 ./gaudi-bringup sob_fence0 2>&1 | tail -20
        ;;
    # h67 rung: one monitor fire, N waits on the same fence id.
    #   ./h66_probe.sh fmulti <att> "<n> <dec>"
    # the decisive producer question: a TPC descriptor's SO write (the engine,
    # on retirement) releasing a gate that is ALREADY stalled. ARM=2 so the SOB
    # has to reach 2; the descriptor writes exactly that.
    # the in-flight poll on the monitor path with a leading arm CS
    pollearly)
        export GGML_GAUDI_ORDER_FENCE=1 GGML_GAUDI_ORDER_MON=1 \
            GGML_GAUDI_ORDER_ARM_EARLY=1 GGML_GAUDI_ORDER_FENCE_POLL=50
        raw=/mnt/run_logs/gaudi/h66_pollearly_${ATT}.log
        echo "=== POLLEARLY -n 4"
        ./llama-cli -m "$M8" -p France -n 4 -ngl 99 --temp 0 -st 2>&1 | tee "$raw"
        ;;
    # the arm in a leading, waited CS (the shape fence_multi just proved)
    fenceearly)
        export GGML_GAUDI_ORDER_FENCE=1 GGML_GAUDI_ORDER_MON=1 GGML_GAUDI_ORDER_ARM_EARLY=1
        _arm fenceearly
        echo "=== RESULT fenceearly compact=${ARM_SHA:-<none>}"
        ;;
    fmultitpc)
        echo "=== RUNG fence_multi TPC producer (arm/thr=${3:-2} target=${4:-1})"
        GGML_GAUDI_BATCH=0 GAUDI_FENCE_MULTI_N=1 GAUDI_FENCE_MULTI_DEC=0 \
            GAUDI_FENCE_MULTI_TARGET="${4:-1}" GAUDI_FENCE_MULTI_ARM="${3:-2}" \
            GAUDI_FENCE_MULTI_DATA=1 GAUDI_FENCE_MULTI_TPC=1 \
            ./gaudi-bringup fence_multi 2>&1 | tail -20
        ;;
    # h68 item 1: the SAME rung, but the gate queue first runs an
    # exec_eng_barrier'ed TPC launch (unwaited), so the gate is queued behind a
    # live engine launch — the launcher's shape, and the last structural
    # difference between it and the passing rung.
    fmultiafter)
        echo "=== RUNG fence_multi TPC, launch ahead of the gate (arm/thr=${3:-2} target=${4:-1})"
        GGML_GAUDI_BATCH=0 GAUDI_FENCE_MULTI_N=1 GAUDI_FENCE_MULTI_DEC=0 \
            GAUDI_FENCE_MULTI_TARGET="${4:-1}" GAUDI_FENCE_MULTI_ARM="${3:-2}" \
            GAUDI_FENCE_MULTI_DATA=1 GAUDI_FENCE_MULTI_TPC=1 GAUDI_FENCE_MULTI_GATE_AFTER=1 \
            ./gaudi-bringup fence_multi 2>&1 | tail -25
        ;;
    # h68: the placement-induced cycle in isolation — two queues, two gates, two
    # independent launches, no dependency edge that is cyclic.
    # h73: is the DRIVER signal CS ordered after the engine? K launches add 1 to
    # an SOB, then signal(q0) + wait(q1), then the SOB is read: ordered => K.
    # h73: the DRIVER-wait carrier — signal(producer) + wait(consumer) between
    # pass segments, no monitor, no fence, no mailbox.
    # h73: the determinism gate on the driver-wait carrier
    drvwaitdet)
        export GGML_GAUDI_ORDER_DRVWAIT=1
        echo "=== DET DRVWAIT 8x64"
        P1_MODEL=$M8 P1_RUNS=8 P1_TOK=64 ./p1_race.sh -c 512 2>&1 | tail -12
        ;;
    drvwait)
        export GGML_GAUDI_ORDER_DRVWAIT=1
        _arm drvwait
        echo "=== RESULT drvwait compact=${ARM_SHA:-<none>}"
        ;;
    # h73: the driver wait ONLY on cross-dcore edges — where the spin is already
    # the fallback, so the cost replaces one instead of adding to a fast path.
    drvwaitx)
        echo "=== BENCH DRVWAIT=cross"
        GGML_GAUDI_ORDER_DRVWAIT=cross P1_MODEL=$M8 P1_RUNS=1 P1_TOK=64 ./p1_race.sh -c 512 2>&1 | tail -8
        ;;
    swait)
        echo "=== RUNG signal_wait K=${3:-200}"
        GGML_GAUDI_BATCH=0 GAUDI_SW_K="${3:-200}" ./gaudi-bringup signal_wait 2>&1 | tail -12
        ;;
    fcycle)
        echo "=== RUNG fence_cycle (gate A/q0 waits L1, gate B/q1 waits L0; L1 behind B, L0 behind A)"
        GGML_GAUDI_BATCH=0 ./gaudi-bringup fence_cycle 2>&1 | tail -25
        ;;
    # the control: the same two gates and launches, submitted launches-first
    fcycleorder)
        echo "=== RUNG fence_cycle control (launches before the gates)"
        GGML_GAUDI_BATCH=0 GAUDI_FCYCLE_ORDER=1 ./gaudi-bringup fence_cycle 2>&1 | tail -25
        ;;
    fmulti)
        echo "=== RUNG fence_multi N=${3:-1} DEC=${4:-1} SEQ=${5:-0} QID=${8:-132}"
        GGML_GAUDI_BATCH=0 GAUDI_FENCE_MULTI_N="${3:-1}" GAUDI_FENCE_MULTI_DEC="${4:-1}" \
            GAUDI_FENCE_MULTI_SEQ="${5:-0}" \
            GAUDI_FENCE_MULTI_ARM="${6:-1}" GAUDI_FENCE_MULTI_DATA="${7:-1}" \
            GAUDI_FENCE_MULTI_QID="${8:-132}" \
            ./gaudi-bringup fence_multi 2>&1 | tail -25
        ;;
    # the rung question, without a model run: can the ENGINE write an SOB at
    # SO slot ARG? Prints the before/after cfg readback of that object.
    sosig)
        if [ -z "$ARG" ]; then
            echo "FAIL: sosig needs an SO slot (0 = id 438, 384 = id 1206)"
            exit 2
        fi
        echo "=== RUNG so_signal slot=$ARG"
        GGML_GAUDI_BATCH=0 GAUDI_SOSIG_SLOT="$ARG" ./gaudi-bringup so_signal 2>&1 | tail -30
        ;;
    # the arm CB byte-identical to Synapse's generateWaitCommand: no MON_STATUS
    # clear, no mon_config write, payload low before high. The source diff of
    # h68 leaves these two packets as the only difference between our arm CB
    # and the one the released runtime emits.
    fencevendor)
        export GGML_GAUDI_ORDER_FENCE=1 GGML_GAUDI_ORDER_VENDOR_ARM=1
        _arm fencevendor
        echo "=== RESULT fencevendor compact=${ARM_SHA:-<none>}"
        ;;
    # the same, with the vendor's leading arm CS (edge-triggered: the arm has to
    # precede every producer)
    fencevendorearly)
        export GGML_GAUDI_ORDER_FENCE=1 GGML_GAUDI_ORDER_VENDOR_ARM=1 \
            GGML_GAUDI_ORDER_MON=1 GGML_GAUDI_ORDER_ARM_EARLY=1
        _arm fencevendorearly
        echo "=== RESULT fencevendorearly compact=${ARM_SHA:-<none>}"
        ;;
    # h68 item 2: one op per pass. A pass then holds a single gate in a CS with
    # a single launch, so if this retires while a 256-chunk pass hangs, the
    # defect is how gates interact across edges, not any one gate.
    fence1op)
        export GGML_GAUDI_ORDER_FENCE=1 GGML_GAUDI_ORDER_MON=1 GGML_GAUDI_BATCH_FLUSH_EACH=1
        _arm fence1op
        echo "=== RESULT fence1op compact=${ARM_SHA:-<none>}"
        ;;
    # the one-op pass again, with the per-arm trace: proves the gates in the
    # fence1op run were really emitted (and not all skipped to the spin).
    fence1optrace)
        export GGML_GAUDI_ORDER_FENCE=1 GGML_GAUDI_ORDER_MON=1 GGML_GAUDI_BATCH_FLUSH_EACH=1 \
            GGML_GAUDI_ORDER_FENCE_TRACE=1
        _arm fence1optrace
        echo "=== RESULT fence1optrace compact=${ARM_SHA:-<none>}"
        echo "--- arms ---"
        tr '\r' '\n' < /mnt/run_logs/gaudi/h66_raw_fence1optrace_${ATT}.log 2>/dev/null |
            grep -ac 's26-arm'
        ;;
    # a capped pass on the MONITOR carrier (fencesmall above runs the V2 signal,
    # which §27.23 killed). Small enough that the §27.22 hang does not appear,
    # large enough that intra-pass gates still exist — the first configuration
    # that could show a working gate in the launcher.
    # h73: the W-chunk dump — does a wait depend on a launch placed after it, or
    # on a publish a later chunk carries? Host-side data, printed at build time.
    fencedump)
        export GGML_GAUDI_ORDER_FENCE=1 GGML_GAUDI_ORDER_MON=1 \
            GGML_GAUDI_BATCH_CHUNKS="${3:-64}" GGML_GAUDI_ORDER_WDUMP=1 \
            GGML_GAUDI_ORDER_FENCE_TRACE=1
        _arm fencedump
        echo "=== RESULT fencedump(${3:-64}) compact=${ARM_SHA:-<none>}"
        echo "--- W chunks ---"
        tr '\r' '\n' < /mnt/run_logs/gaudi/h66_raw_fencedump_${ATT}.log 2>/dev/null |
            grep -a 's26-w' | head -40
        ;;
    fencesmallmon)
        export GGML_GAUDI_ORDER_FENCE=1 GGML_GAUDI_ORDER_MON=1 \
            GGML_GAUDI_BATCH_CHUNKS="${3:-64}" GGML_GAUDI_ORDER_FENCE_TRACE=1
        _arm fencesmallmon
        echo "=== RESULT fencesmallmon(${3:-64}) compact=${ARM_SHA:-<none>}"
        echo "--- arms ---"
        tr '\r' '\n' < /mnt/run_logs/gaudi/h66_raw_fencesmallmon_${ATT}.log 2>/dev/null |
            grep -ac 's26-arm'
        ;;
    # the same capped pass, but the arm CS is submitted and waited BEFORE any
    # producer chunk — the only shape that can survive an edge-triggered monitor
    # when the producer is fast.
    fencesmallmonearly)
        export GGML_GAUDI_ORDER_FENCE=1 GGML_GAUDI_ORDER_MON=1 GGML_GAUDI_ORDER_ARM_EARLY=1 \
            GGML_GAUDI_BATCH_CHUNKS="${3:-64}" GGML_GAUDI_ORDER_FENCE_TRACE=1
        _arm fencesmallmonearly
        echo "=== RESULT fencesmallmonearly(${3:-64}) compact=${ARM_SHA:-<none>}"
        echo "--- arms ---"
        tr '\r' '\n' < /mnt/run_logs/gaudi/h66_raw_fencesmallmonearly_${ATT}.log 2>/dev/null |
            grep -ac 's26-arm'
        ;;
    # the in-flight state of the capped pass: does the monitor ever fire (f>0)
    # or does the gate sit on a register nobody wrote?
    fencesmallmonpoll)
        export GGML_GAUDI_ORDER_FENCE=1 GGML_GAUDI_ORDER_MON=1 GGML_GAUDI_ORDER_ARM_EARLY=1 \
            GGML_GAUDI_BATCH_CHUNKS="${3:-64}" GGML_GAUDI_ORDER_FENCE_POLL=50
        raw=/mnt/run_logs/gaudi/h66_smallpoll_${ATT}.log
        echo "=== SMALLPOLL -n 4"
        ./llama-cli -m "$M8" -p France -n 4 -ngl 99 --temp 0 -st 2>&1 | tee "$raw"
        echo "=== SMALLPOLL rows ==="
        tr '\r' '\n' < "$raw" | grep -a "s26-arm\|s26-poll" | tail -40
        ;;
    # h69: h68's fencesmallmonpoll, WITHOUT the leading arm CS — the same
    # emission shape as fencesmallmon (monitors embedded in the gate chunk), so
    # the [s26-poll] sod/prod rows and the build-time [s26-bk] rows describe
    # the same pass image.
    fencesmallmonpoll2)
        export GGML_GAUDI_ORDER_FENCE=1 GGML_GAUDI_ORDER_MON=1 \
            GGML_GAUDI_BATCH_CHUNKS="${3:-64}" GGML_GAUDI_ORDER_FENCE_TRACE=1 \
            GGML_GAUDI_ORDER_FENCE_POLL=50
        raw=/mnt/run_logs/gaudi/h69_smallpoll_${ATT}.log
        echo "=== SMALLPOLL2 (no early arm) -n 4"
        ./llama-cli -m "$M8" -p France -n 4 -ngl 99 --temp 0 -st 2>&1 | tee "$raw"
        echo "=== SMALLPOLL2 rows ==="
        tr '\r' '\n' < "$raw" | grep -a "s26-arm\|s26-poll" | tail -40
        ;;
    # h69 discriminator, PRE-REGISTERED before the run: the non-early shape
    # arms the monitor AFTER the launch it watches (arm chunk index > the
    # needed launch's chunk), which is a lost edge for an edge-triggered
    # monitor. This arm hoists the arm into a leading, waited CS and keeps both
    # the [s26-bk] rows and the poll. Retires / coherent text => H4 (the
    # emission shape was the defect). Still stalls => H3 (a gate opens and the
    # queue does not act), and f0 is trustworthy here because the leading arm
    # CS carries the fence-counter reset.
    fencesmallmonearlypoll)
        export GGML_GAUDI_ORDER_FENCE=1 GGML_GAUDI_ORDER_MON=1 GGML_GAUDI_ORDER_ARM_EARLY=1 \
            GGML_GAUDI_BATCH_CHUNKS="${3:-64}" GGML_GAUDI_ORDER_FENCE_TRACE=1 \
            GGML_GAUDI_ORDER_FENCE_POLL=50
        raw=/mnt/run_logs/gaudi/h69_earlypoll_${ATT}.log
        echo "=== SMALLEARLYPOLL (leading arm CS + poll + trace) -n 4"
        ./llama-cli -m "$M8" -p France -n 4 -ngl 99 --temp 0 -st 2>&1 | tee "$raw"
        echo "=== SMALLEARLYPOLL rows ==="
        tr '\r' '\n' < "$raw" | grep -a "s26-arm\|s26-poll" | tail -40
        ;;
    # h69 last invocation: the same stalling shape as fencesmallmon (passes 1-4
    # retire, pass 5 parks q20 at launch 0 of generation 5). This arm changes
    # nothing about the emission; it makes the launcher dump the PASS STRUCTURE
    # at the stall: per queue, every chunk in pass order with its kind (launch /
    # gate / wait_idx / publish / signal), the gate targets, the arm words
    # decoded by sm_objs::mon_arm_word, the producers' SOBs and the four fence
    # registers. PRE-REGISTERED: q20's launch 0 behind a gate on q20 that waits
    # on a later q20 launch => the §27.28 cycle (redesign, stop). q20's launch 0
    # first on its queue and still not running => the block is outside q20's
    # list; report what the CS holds, propose no fix.
    fencesmalldump)
        export GGML_GAUDI_ORDER_FENCE=1 GGML_GAUDI_ORDER_MON=1 \
            GGML_GAUDI_BATCH_CHUNKS="${3:-64}" GGML_GAUDI_ORDER_FENCE_TRACE=1
        raw=/mnt/run_logs/gaudi/h69_dump_${ATT}.log
        echo "=== SMALLDUMP (mon carrier + stall-time pass dump) -n 4"
        ./llama-cli -m "$M8" -p France -n 4 -ngl 99 --temp 0 -st 2>&1 | tee "$raw"
        echo "=== SMALLDUMP stall ==="
        tr '\r' '\n' < "$raw" | grep -a "s26-stall" | head -80
        echo "=== SMALLDUMP faults ==="
        tr '\r' '\n' < "$raw" | grep -a "not completed" | head -4
        ;;
    # h68: only fan-out edges get a gate (one producer). The dependency signal
    # is "queue q reached launch k" — queue-granular — so multi-producer arms
    # overlap into a cycle (§27.28). If this retires and the text is the
    # baseline, the single-producer carrier works end to end.
    fencesingle)
        export GGML_GAUDI_ORDER_FENCE=1 GGML_GAUDI_ORDER_MON=1 \
            GGML_GAUDI_ORDER_FENCE_MAXPROD=1 GGML_GAUDI_BATCH_CHUNKS="${3:-64}" \
            GGML_GAUDI_ORDER_FENCE_TRACE=1
        _arm fencesingle
        echo "=== RESULT fencesingle(${3:-64}) compact=${ARM_SHA:-<none>}"
        echo "--- arms ---"
        tr '\r' '\n' < /mnt/run_logs/gaudi/h66_raw_fencesingle_${ATT}.log 2>/dev/null |
            grep -ac 's26-arm'
        ;;
    '')
        echo "usage: ./h66_probe.sh {default|fence|nowait|nowrite|dcore3|sobase} [attempt] [arg]"
        exit 2
        ;;
    *)
        echo "FAIL: unknown arm '$ARM'"
        exit 2
        ;;
esac

echo "=== h66 arm=$ARM attempt=$ATT DONE rev=$REV ==="
