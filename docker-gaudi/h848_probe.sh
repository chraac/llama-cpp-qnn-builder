#!/bin/bash
# h848 -- Route W: does a PDMA CS submitted through hlthunk on the staging qid
# RETIRE TO THE DRIVER under scal_init? The h843 control reproduced the 8-word
# floor, but it was measured on the *word* path: `staging_upload_at` computes
# `seq` and discards it under STAGING_CG. This arm adds `wait(seq)` behind
# GGML_GAUDI_STAGING_CG_WAIT=1 and prints the driver's answer.
#
# Driver: the committed h782 `nine` driver (same binary, same shape feed as the
# h843 control), GGML_GAUDI_STAGING_CG=1 from h782_probe.sh plus:
#     GGML_GAUDI_STAGING_CG_WAIT=1     (the new knob; h848 item 0)
#     GGML_GAUDI_STAGING_QID=<qid>     (0/unset => copy_qid(); 4 and 1 = real PDMA)
#     GGML_GAUDI_CS_TIMEOUT_US=500000  (the WAIT budget per CS/word; bounds the run)
#     GGML_GAUDI_CS_TIMEOUT_S=900      (the SUBMISSION budget; keeps the KMD's 30 s
#                                       per-CS watchdog from resetting the card)
#
# PRE-REGISTERED READOUT (written before the arm):
#   qid0 : B is the prediction. The 8 words fire (h843: the engine executes the
#          copy) but dcore0's completion queue is scal-owned (h840
#          first_available_cq>=2), so hlthunk_wait_for_cs cannot observe the
#          retire: expect 8 lines `status=IOCTL_ERR`/`BUSY`, words=8.
#   qid4/1: the discriminating rungs. Both are real PDMA qids
#          (gaudi2_pdma_qid(1,0)=4, (0,1)=1). COMPLETED on either that qid 0
#          does not show => MOVED (name the QMAN->CQ binding for h853).
#   FALSIFIER: words still advance while the CS wait times out => B (the word
#   path was the completion). All COMPLETE but words < 8 => a third finding.
#
# Arms: qid0|qid4|qid1|close|pdma
#   close = qid0 + GGML_GAUDI_CS_TRACE=1 so the session-dtor `[cs-live]` count
#           is printed; RUN IT LATE -- a close crash can starve the device (h840).
#   pdma  = h853's spare-budget readback: PDMA0 QM inflight counters read once
#           idle and once while qid 0 is blocked (after the 8th word / the 9th
#           submit). so_read reads any address from GAUDI_SO_READ_ADDR with the
#           same HL_DEBUG_OP_READBLOCK the launcher uses -- no extra build. Reads
#           the driver DIRECTLY (h782's `nine` buffers its output, so it cannot
#           be polled). RUN IT ABSOLUTE LAST: it kills a live driver.
#
# Usage: h848_probe.sh qid0|qid4|qid1|close|pdma
set -u
[ -d /mnt/build_gaudi ] || { echo "h848: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1

ARM="${1:-}"

run_staging() {
    local label="$1" qid="$2" trace="${3:-}"
    export GGML_GAUDI_STAGING_QID="$qid"
    export GGML_GAUDI_STAGING_CG_WAIT=1
    : "${GGML_GAUDI_CS_TIMEOUT_US:=500000}"; export GGML_GAUDI_CS_TIMEOUT_US
    : "${GGML_GAUDI_CS_TIMEOUT_S:=900}";    export GGML_GAUDI_CS_TIMEOUT_S
    if [ -n "$trace" ]; then export GGML_GAUDI_CS_TRACE=1; fi
    echo "=== h848 staging $label (STAGING_QID=${qid:-unset}, CG_WAIT=1, cs_timeout_us=$GGML_GAUDI_CS_TIMEOUT_US, cs_timeout_s=$GGML_GAUDI_CS_TIMEOUT_S, cs_trace=${trace:-off}) @ rev=$REV $(date -u +%FT%TZ) ==="
    bash ./h782_probe.sh nine
    local rc=$?

    local src="$OUT/h782_nine.${REV}.log" f="$OUT/h848_${label}.${REV}.log"
    if [ -f "$src" ]; then mv "$src" "$f"; fi
    if [ ! -f "$f" ]; then
        echo "h848: no driver log ($src) -- driver did not run" >&2
        return 1
    fi

    local words copycs comp busy st_busy ioerr other ebusy rej notreached watchdog
    words=$(grep -c 'gaudi-h756-word] completion word' "$f")
    copycs=$(grep -c 'gaudi-h848-copycs] copycs' "$f")
    comp=$(grep -c 'gaudi-h848-copycs] copycs.*status=COMPLETED' "$f")
    st_busy=$(grep -c 'gaudi-h848-copycs] copycs.*status=BUSY' "$f")
    ioerr=$(grep -c 'gaudi-h848-copycs] copycs.*status=IOCTL_ERR' "$f")
    other=$(( copycs - comp - st_busy - ioerr ))
    ebusy=$(grep -c 'Device or resource busy' "$f")
    rej=$(grep -c 'staging_upload submit rejected' "$f")
    notreached=$(grep -c 'word not reached' "$f")
    watchdog=$(grep -c 'not finished in\|Going to reset\|reset device' "$f")

    echo "---- h848 staging $label summary (rev=$REV) ----"
    echo "H848_STAGE $label rc=$rc words=$words copycs=$copycs COMPLETED=$comp BUSY=$st_busy IOCTL_ERR=$ioerr OTHER=$other ebusy_total=$ebusy submit_rejected=$rej word_not_reached=$notreached watchdog=$watchdog"
    echo "  copycs lines (seq/status/qid in order):"
    grep 'gaudi-h848-copycs] copycs' "$f" | sed 's/^/    /' | head -20
    echo "  word advances (value after N polls):"
    grep 'gaudi-h756-word] completion word' "$f" | sed 's/^/    /' | head -12
    echo "  cs-live (close arm only):"
    grep '\[cs-live\]' "$f" | sed 's/^/    /' | head -20
    echo "  fault/reset lines:"
    grep -iE 'AXI|RAZWI|EDMA0|not finished in|Going to reset|reset device|no usable device' "$f" | tail -5 | sed 's/^/    /'
    return $rc
}

# h853 (spare budget): PDMA0's QMAN in-flight counters. [23:16] of each:
#   0x4C8A0B0  PQ_CFG1_0.max_inflight       0x4C8A0C0  PQ_STS0_0.inflight_cnt
#   0x4C8A0F4  CQ_STS0_0.inflight_cnt       0x4C8A744  ARB_MSG_MAX_INFLIGHT [5:0]
# Read via the committed `so_read` rung (GAUDI_SO_READ_ADDR) -- same debug-read
# ioctl path, no build. A block read from 0x4C8A0B0 covers 0x0F4 (17 words in).
read_regs() {
    local tag="$1" log="$2"
    {
        echo "--- PDMA0 QM read ($tag) @ $(date -u +%FT%TZ) ---"
        env GAUDI_SO_READ_ADDR=0x4c8a0b0 GAUDI_SO_READ_WORDS=18 ./gaudi-bringup so_read
        env GAUDI_SO_READ_ADDR=0x4c8a744 GAUDI_SO_READ_WORDS=1 ./gaudi-bringup so_read
    } >>"$log" 2>&1
}

run_pdma() {
    local log="$OUT/h848_pdma.${REV}.log" raw="$OUT/h848_pdma.raw.${REV}.log"
    : > "$log"
    echo "=== h848 pdma readback (PDMA0 QM inflight; idle vs qid0-blocked) @ rev=$REV $(date -u +%FT%TZ) ===" >>"$log"
    echo "regs: 0x4c8a0b0 max_inflight | 0x4c8a0c0 PQ_STS0.inflight | 0x4c8a0f4 CQ_STS0.inflight | 0x4c8a744 ARB_MSG_MAX [5:0]" >>"$log"
    read_regs idle "$log"
    # the h782 `nine` env, driven DIRECTLY so its output can be polled
    env GGML_GAUDI_SCAL_COPY=1 GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_STAGING_CG=1 \
        GGML_GAUDI_STAGING_CG_WAIT=1 GGML_GAUDI_STAGING_QID= \
        GGML_GAUDI_BATCH_WAIT=words GGML_GAUDI_BATCH=1 \
        GGML_GAUDI_CS_TIMEOUT_US=500000 GGML_GAUDI_CS_TIMEOUT_S=900 \
        ./test-backend-ops test -o ADD -p '' -b GAUDI0 >"$raw" 2>&1 &
    local pid=$!
    local i
    for i in $(seq 1 900); do
        grep -q 'completion word .* = 8 after' "$raw" 2>/dev/null && break
        sleep 0.1
    done
    echo "poll: ~$((i * 100)) ms elapsed waiting for the 8th word" >>"$log"
    sleep 0.3
    read_regs blocked "$log"
    sleep 0.5
    read_regs blocked2 "$log"
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    echo "raw driver: $raw  words=$(grep -c 'gaudi-h756-word' "$raw") copycs=$(grep -c 'gaudi-h848-copycs' "$raw")" >>"$log"
    grep 'gaudi-h848-copycs\|gaudi-h756-word' "$raw" | tail -12 >>"$log"
    echo "---- h848 pdma summary ----"
    grep -E 'PDMA0 QM read|SOREAD|poll:|raw driver:' "$log"
}

case "$ARM" in
    qid0)  run_staging qid0  '';    exit $? ;;
    qid4)  run_staging qid4  '4';   exit $? ;;
    qid1)  run_staging qid1  '1';   exit $? ;;
    close) run_staging close '' trace; exit $? ;;
    pdma)  run_pdma; exit $? ;;
    *) echo "usage: $0 qid0|qid4|qid1|close|pdma" >&2; exit 1 ;;
esac
