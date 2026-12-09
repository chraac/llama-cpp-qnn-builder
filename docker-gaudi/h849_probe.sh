#!/bin/bash
# h849 -- the engine-group close half. Two questions, one card slot:
#
#  ITEM 0' (copy path, qid binding + the QMAN window): re-run h848's
#    GGML_GAUDI_STAGING_CG_WAIT knob on qid 4 then qid 1 (qid 0 is h848's, do
#    not redo) and read the PDMA0 QM in-flight witnesses at saturation (the 8th
#    word has advanced, the copy CS is blocked) and idle:
#      0x4C8A0B0 PQ_CFG1_0.max_inflight       [23:16]
#      0x4C8A0C0 PQ_STS0_0.inflight_cnt       [23:16]
#      0x4C8A0F4 CQ_STS0_0.inflight_cnt       [23:16]
#      0x4C8A744 ARB_MSG_MAX_INFLIGHT         [5:0]
#    inflight==8 while blocked => the QMAN window is full; <8 => our host pool.
#
#  ITEM 1 (engine path, the group CS): with GGML_GAUDI_GROUP_SKIP_RESET=1 the
#    KMD's per-CS watchdog logs the timeout WITHOUT resetting (cs_timedout), so
#    the group CS's own completion is no longer masked by the TDR.
#      shipped  : the h829 claim env, CS_TIMEOUT_S UNSET (30 s default TDR),
#                 flag ON, CS_TRACE=1 => does the run survive past 30 s, does
#                 PASS(0/0) hold, what does [cs-live] show at exit, and (host
#                 journal) does the fd-close reset remain?
#      cswait   : same, but BATCH_WAIT=cs (the launcher WAITS the group CS
#                 via hlthunk_wait_for_cs, BATCH_TIMEOUT_US=8000 bounds it). A
#                 "CS N not completed" line / [cs-live] LIVE => the group CS does
#                 NOT retire; absence => DRIVER-VISIBLE.
#
# PRE-REGISTERED READOUT (before the arm). h848 is B on qid 0 (copy CS submits,
# is tracked, never completes). Prediction: qid 4/1 are the same object
# (BUSY raw=1, words still advance); the group CS never completes either, so the
# flag suppresses the TDR (run survives, close reset remains) but the CS stays
# word-witness only. FALSIFIERS: the group CS completes (cswait clean, LIVE drops)
# => DRIVER-VISIBLE; qid 4 retires but qid 1/0 does not => MOVED (name the
# QMAN->CQ binding for h853); the flag suppresses TDR but the CS still never
# completes => TDR-SUPPRESSED.
#
# Arms (one per container invocation -- each that exits resets the card):
#   qid4 | qid1 | shipped | cswait
set -u
[ -d /mnt/build_gaudi ] || { echo "h849: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1

BOP=./test-backend-ops;    [ -f "$BOP" ] || BOP=./bin/test-backend-ops
MSH=./test-gaudi-mulmat-shipped; [ -f "$MSH" ] || MSH=./bin/test-gaudi-mulmat-shipped
BUP=./gaudi-bringup;       [ -f "$BUP" ] || BUP=./bin/gaudi-bringup
chmod +x "$BOP" "$MSH" "$BUP" 2>/dev/null || true

# the recorded h829 claim env (the 2-op dedicated test); CS_TIMEOUT_S is NOT in
# it here -- the 30 s default TDR is the thing the flag must suppress.
CLAIM_ENV=( GGML_GAUDI_MME_MUL_MAT=1 GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1
            GGML_GAUDI_STAGING_CG=1 GGML_GAUDI_BATCH_WAIT=words
            GGML_GAUDI_CCB_AREA=host_shared GGML_GAUDI_MME_STATIC_OPCODE=sfg )

# ---- PDMA0 QM register read (0x4C8A0B0.. + 0x4C8A744), BEST-EFFORT ----------
# The PDMA0 QM window the plan names may not be in the CFG aperture the debug
# READBLOCK does RREG32 through (the vendor TPC QM sits at raw 0x400A0C0; the
# PDMA0 QM at 0x4C8A.. failed here on first contact). So: read the task's
# addresses, ALSO read a known-readable control (the dcore0 launch SOB the m6
# positive control reads without scal_init), and never let a failed read / a
# non-hex token abort the arm. Each read decodes at the moment it is taken.
reg_val() {  # (<so-read output>, <addr>) -> the value token if it is hex, else ""
    printf '%s\n' "$1" | grep -iE "0x$2 =" | tail -1 | sed -nE 's/.*= (0x[0-9a-fA-F]+).*/\1/p'
}
read_regs() {
    local tag="$1" log="$2"
    local raw ctl
    raw=$( {
        env GAUDI_SO_READ_ADDR=0x4c8a0b0 GAUDI_SO_READ_WORDS=18 "$BUP" so_read
        env GAUDI_SO_READ_ADDR=0x4c8a744 GAUDI_SO_READ_WORDS=1  "$BUP" so_read
        env GAUDI_SO_READ_ADDR=0x1000007ffc7006d8 GAUDI_SO_READ_WORDS=1 "$BUP" so_read
    } 2>&1 )
    {
        echo "--- PDMA0 QM read ($tag) @ $(date -u +%FT%TZ) ---"
        printf '%s\n' "$raw"
    } >>"$log"
    local v_b0 v_c0 v_f4 v_744 v_ctl maxi pqi cqi arb
    v_b0=$(reg_val "$raw" 4c8a0b0); v_c0=$(reg_val "$raw" 4c8a0c0)
    v_f4=$(reg_val "$raw" 4c8a0f4); v_744=$(reg_val "$raw" 4c8a744)
    v_ctl=$(reg_val "$raw" 1000007ffc7006d8)
    maxi=-1 pqi=-1 cqi=-1 arb=-1
    [ -n "$v_b0" ]  && maxi=$(( (0x${v_b0#0x} >> 16) & 0xff ))
    [ -n "$v_c0" ]  && pqi=$(( (0x${v_c0#0x} >> 16) & 0xff ))
    [ -n "$v_f4" ]  && cqi=$(( (0x${v_f4#0x} >> 16) & 0xff ))
    [ -n "$v_744" ] && arb=$(( 0x${v_744#0x} & 0x3f ))
    printf '[reg] %-12s max_inflight=%s PQ_inflight=%s CQ_inflight=%s ARB_MSG_MAX=%s  control(SOB)=%s  (raw b0=%s c0=%s f4=%s 744=%s)\n' \
        "$tag" "$maxi" "$pqi" "$cqi" "$arb" "${v_ctl:-READ-FAIL}" \
        "${v_b0:-FAIL}" "${v_c0:-FAIL}" "${v_f4:-FAIL}" "${v_744:-FAIL}" >>"$log"
}

# ---- Item 0': the copy CS on qid <n> + the QMAN witness -------------------
run_copyqid() {
    local label="$1" qid="$2"
    local log="$OUT/h849_qid${label}.${REV}.log" raw="$OUT/h849_qid${label}.raw.${REV}.log"
    : > "$log"
    echo "=== h849 qid${label} (STAGING_QID=$qid, CG_WAIT=1) @ rev=$REV $(date -u +%FT%TZ) ===" >>"$log"
    read_regs idle-before "$log"
    env GGML_GAUDI_SCAL_COPY=1 GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_STAGING_CG=1 \
        GGML_GAUDI_STAGING_CG_WAIT=1 GGML_GAUDI_STAGING_QID="$qid" \
        GGML_GAUDI_BATCH_WAIT=words GGML_GAUDI_BATCH=1 \
        GGML_GAUDI_CS_TIMEOUT_S=900 \
        "$BOP" test -o ADD -p '' -b GAUDI0 >"$raw" 2>&1 &
    local pid=$! i
    for i in $(seq 1 900); do
        grep -q 'completion word .* = 8 after' "$raw" 2>/dev/null && break
        sleep 0.1
    done
    echo "poll: ~$((i * 100)) ms elapsed waiting for the 8th word" >>"$log"
    sleep 0.3; read_regs blocked "$log"
    sleep 0.5; read_regs blocked2 "$log"
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    read_regs idle-after "$log"
    local words copycs comp busy ioerr other ebusy
    words=$(grep -c 'gaudi-h756-word] completion word' "$raw")
    copycs=$(grep -c 'gaudi-h848-copycs] copycs' "$raw")
    comp=$(grep -c 'gaudi-h848-copycs] copycs.*status=COMPLETED' "$raw")
    busy=$(grep -c 'gaudi-h848-copycs] copycs.*status=BUSY' "$raw")
    ioerr=$(grep -c 'gaudi-h848-copycs] copycs.*status=IOCTL_ERR' "$raw")
    other=$(( copycs - comp - busy - ioerr ))
    ebusy=$(grep -c 'Device or resource busy' "$raw")
    {
        echo "---- h849 qid${label} summary (rev=$REV) ----"
        echo "H849_COPYQID $label words=$words copycs=$copycs COMPLETED=$comp BUSY=$busy IOCTL_ERR=$ioerr OTHER=$other ebusy_total=$ebusy"
        echo "  copycs lines:"
        grep 'gaudi-h848-copycs] copycs' "$raw" | sed 's/^/    /' | head -20
        echo "  regs (idle before / saturated / idle after):"
        grep '\[reg\]' "$log" | sed 's/^/    /'
    } | tee -a "$log"
    echo "raw driver: $raw" >>"$log"
}

# ---- Item 1: the engine-group arm -----------------------------------------
run_engine() {
    local mode="$1"   # shipped | cswait
    local log="$OUT/h849_engine_${mode}.${REV}.log"
    local -a menv=( "${CLAIM_ENV[@]}" GGML_GAUDI_GROUP_SKIP_RESET=1 GGML_GAUDI_CS_TRACE=1 )
    if [ "$mode" = cswait ]; then
        # flip the wait target to the CS (BATCH_WAIT=cs => the CS wait); the
        # wait budget is now a compile-time constant (5 s per CS, 60 s per batch
        # pass; the knob is gone as of h1327) so a never-retiring CS cannot hang
        # the arm
        menv=( GGML_GAUDI_MME_MUL_MAT=1 GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1
               GGML_GAUDI_STAGING_CG=1 GGML_GAUDI_BATCH_WAIT=cs GGML_GAUDI_CCB_AREA=host_shared
               GGML_GAUDI_MME_STATIC_OPCODE=sfg
               GGML_GAUDI_GROUP_SKIP_RESET=1 GGML_GAUDI_CS_TRACE=1 )
    fi
    local bud=360
    {
        echo "=== h849 engine ${mode} @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "env: ${menv[*]}  (CS_TIMEOUT_S UNSET => 30 s default TDR)"
    } >"$log"
    local t0 t1 rc
    t0=$(date +%s)
    timeout "$bud" env "${menv[@]}" "$MSH" </dev/null >>"$log" 2>&1
    rc=$?
    t1=$(date +%s)
    {
        echo "---- h849 engine ${mode} summary (rev=$REV) rc=$rc wall=$((t1-t0))s ----"
        echo "  attest: $(grep -m1 'hlthunk launcher: card' "$log" || echo '(none)')"
        grep -m1 'MOCK' "$log" >/dev/null && echo "  !! MOCK -- nothing computed"
        echo "  skipreset marker: $(grep -c 'gaudi-h849-skipreset' "$log")"
        echo "  PASS lines:"; grep -E '^\[MULMAT (AXIS_N|AXIS_K)\] (PASS|FAIL|NMSE)' "$log" | sed 's/^/    /'
        echo "  seam:"; grep -E 'mme-mulmat seam (ENGAGED|RETIRED|BOUND)' "$log" | sed 's/^/    /'
        echo "  group-CS wait statuses (cswait):"; grep -E 'batch: CS .* not completed|CS .* not completed' "$log" | sed 's/^/    /' | head
        echo "  [cs-live] lines:"; grep '\[cs-live\]' "$log" | sed 's/^/    /' | head -20
        echo "  KMD-timeout/timeout markers in-log:"
        grep -iE 'not finished in|timed out|Going to reset|reset device' "$log" | tail -5 | sed 's/^/    /'
        echo "  last 6 lines:"; tail -6 "$log" | sed 's/^/    /'
    } | tee -a "$log"
}

case "${1:-}" in
    qid4)   run_copyqid 4 4; exit 0 ;;
    qid1)   run_copyqid 1 1; exit 0 ;;
    shipped) run_engine shipped; exit 0 ;;
    cswait)  run_engine cswait;  exit 0 ;;
    *) echo "usage: $0 qid4|qid1|shipped|cswait" >&2; exit 1 ;;
esac
