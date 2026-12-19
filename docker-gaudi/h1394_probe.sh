#!/bin/bash
# h1394 -- KxN strip ping-pong: hide the dequant latency under the previous strip's MME.
# Plan: agent-plans/llama.cpp/gaudi/plans/h1394-kxn-strip-pingpong-handover.md
#
# ARMS (one arm per invocation, run INSIDE the device container):
#   serial [runs] [warmup] [ntok]
#       gaudi-bringup kxn_strip, GAUDI_KXN_MODE=serial (defaults 10 3
#       16,32,64,128,256,512). Five K=1 strip passes; bit-exact reference.
#       PASS requires the final [KXN PASS] line.
#   pingpong [runs] [warmup] [ntok]
#       gaudi-bringup kxn_strip, GAUDI_KXN_MODE=db GAUDI_KXN_DB=cumulative.
#       Two K=2 cumulative-SOB ping-pong passes + one K=1 tail; bit-exact for
#       both strips. PASS requires the final [KXN PASS] line.
#   disjoint [runs] [warmup] [ntok]   (optional control)
#       gaudi-bringup kxn_strip, GAUDI_KXN_MODE=db GAUDI_KXN_DB=disjoint.
#       Expected: the old per-record disjoint chain is refused at flush
#       (scheduler program 264 B > 256-B chunk). A named refusal is reported,
#       not treated as a crash; the arm passes on the refusal and no fault.
#   plant [ntok]
#       gaudi-bringup kxn_strip, GAUDI_KXN_MODE=db GAUDI_KXN_DB=cumulative
#       GAUDI_KXN_PLANT=1 (default ntok 16). Negative plant: record 1's cast
#       target is forced to 1, so its MME fires before strip 1's dequant.
#       Expected: [KXN PLANT] ... wrong=N>0 and the rung FAILS (nonzero rc).
#       The arm exits 0 when the plant is detected (wrong>0, no PLANT FAIL).
#
# Run inside the device container (copy this file into the build tree first;
# run_device.sh does not ship scripts out of docker-gaudi/):
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi_h1391 -- ./h1394_probe.sh pingpong
#
# NEVER set GGML_GAUDI_MME_STREAM_SUBMIT, GGML_GAUDI_TPC_LAUNCH_FORM, or any
# GGML_GAUDI_TPC_CMD*.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1394: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1394"; mkdir -p "$OUT" || exit 1
BIN=./gaudi-bringup
[ -x "$BIN" ] || { echo "h1394: gaudi-bringup not found in /mnt/build_gaudi" >&2; exit 1; }
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault'
MD5_FILES="./gaudi-bringup ./kernels/dequant_q4_0_f16_blk128_gaudi2.o ./kernels/cast_f32_to_f16_gaudi2.o ./kernels/cast_f16_to_f32_gaudi2.o ./kernels/signal_gaudi2.o ./kernels/wait_idx_gaudi2.o ./kernels/closer_fused_gaudi2.o"

ARM="${1:-}"; shift || true
case "$ARM" in
    serial)
        runs="${1:-10}"; warm="${2:-3}"; ntok="${3:-16,32,64,128,256,512}"
        log="$OUT/h1394_serial.${REV}.log"
        {
            echo "=== h1394 serial @ rev=$REV $(date -u +%FT%TZ) ==="
            echo "binary: $(md5sum $MD5_FILES 2>/dev/null | tr '\n' ' ')"
            echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GAUDI_KXN_RUNS=$runs GAUDI_KXN_WARMUP=$warm GAUDI_KXN_MODE=serial GAUDI_KXN_NTOK=$ntok"
            echo "--- BEGIN serial ---"
        } >"$log" 2>&1
        timeout 300 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
            GAUDI_KXN_RUNS="$runs" GAUDI_KXN_WARMUP="$warm" \
            GAUDI_KXN_MODE=serial GAUDI_KXN_NTOK="$ntok" \
            "$BIN" kxn_strip </dev/null >>"$log" 2>&1
        rc=$?
        fault=0; grep -aqE "$FAULT_RE" "$log" && fault=1
        mock=0; grep -aq 'MOCK launcher' "$log" && mock=1
        {
            echo "--- END serial rc=$rc ---"
            [ "$rc" = 124 ] && echo "  !! TIMED OUT after 300s"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
            grep -aE '^\[KXN' "$log" | sed 's/\x1b\[[0-9;]*m//g'
            echo "  refusals/timeouts (raw): $(grep -acE 'submit refused|STALLED|timed out|timeout' "$log")"
            grep -aE 'submit refused|STALLED|timed out' "$log" | head -4 | sed 's/\x1b\[[0-9;]*m//g'
            if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
            echo "  log: $log"
        } | tee -a "$log"
        [ "$fault" = 0 ] && [ "$mock" = 0 ] || exit 1
        grep -aqx '\[KXN PASS\]' "$log" || exit 1
        ;;
    pingpong)
        runs="${1:-10}"; warm="${2:-3}"; ntok="${3:-16,32,64,128,256,512}"
        log="$OUT/h1394_pingpong.${REV}.log"
        {
            echo "=== h1394 pingpong @ rev=$REV $(date -u +%FT%TZ) ==="
            echo "binary: $(md5sum $MD5_FILES 2>/dev/null | tr '\n' ' ')"
            echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GAUDI_KXN_RUNS=$runs GAUDI_KXN_WARMUP=$warm GAUDI_KXN_MODE=db GAUDI_KXN_DB=cumulative GAUDI_KXN_NTOK=$ntok"
            echo "--- BEGIN pingpong ---"
        } >"$log" 2>&1
        timeout 300 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
            GAUDI_KXN_RUNS="$runs" GAUDI_KXN_WARMUP="$warm" \
            GAUDI_KXN_MODE=db GAUDI_KXN_DB=cumulative GAUDI_KXN_NTOK="$ntok" \
            "$BIN" kxn_strip </dev/null >>"$log" 2>&1
        rc=$?
        fault=0; grep -aqE "$FAULT_RE" "$log" && fault=1
        mock=0; grep -aq 'MOCK launcher' "$log" && mock=1
        {
            echo "--- END pingpong rc=$rc ---"
            [ "$rc" = 124 ] && echo "  !! TIMED OUT after 300s"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
            grep -aE '^\[KXN' "$log" | sed 's/\x1b\[[0-9;]*m//g'
            echo "  refusals/timeouts (raw): $(grep -acE 'submit refused|STALLED|timed out|timeout' "$log")"
            grep -aE 'submit refused|STALLED|timed out' "$log" | head -4 | sed 's/\x1b\[[0-9;]*m//g'
            if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
            echo "  log: $log"
        } | tee -a "$log"
        [ "$fault" = 0 ] && [ "$mock" = 0 ] || exit 1
        grep -aqx '\[KXN PASS\]' "$log" || exit 1
        ;;
    disjoint)
        runs="${1:-10}"; warm="${2:-3}"; ntok="${3:-16,32,64,128,256,512}"
        log="$OUT/h1394_disjoint.${REV}.log"
        {
            echo "=== h1394 disjoint @ rev=$REV $(date -u +%FT%TZ) ==="
            echo "binary: $(md5sum $MD5_FILES 2>/dev/null | tr '\n' ' ')"
            echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GAUDI_KXN_RUNS=$runs GAUDI_KXN_WARMUP=$warm GAUDI_KXN_MODE=db GAUDI_KXN_DB=disjoint GAUDI_KXN_NTOK=$ntok"
            echo "--- BEGIN disjoint ---"
        } >"$log" 2>&1
        timeout 300 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
            GAUDI_KXN_RUNS="$runs" GAUDI_KXN_WARMUP="$warm" \
            GAUDI_KXN_MODE=db GAUDI_KXN_DB=disjoint GAUDI_KXN_NTOK="$ntok" \
            "$BIN" kxn_strip </dev/null >>"$log" 2>&1
        rc=$?
        fault=0; grep -aqE "$FAULT_RE" "$log" && fault=1
        mock=0; grep -aq 'MOCK launcher' "$log" && mock=1
        refused=0
        grep -aq 'submit refused' "$log" && grep -aq 'scheduler program 264 B' "$log" && refused=1
        {
            echo "--- END disjoint rc=$rc ---"
            [ "$rc" = 124 ] && echo "  !! TIMED OUT after 300s"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
            grep -aE '^\[KXN' "$log" | sed 's/\x1b\[[0-9;]*m//g'
            echo "  named flush refusal (264 B > 256): $([ "$refused" = 1 ] && echo yes || echo no)"
            grep -aE 'submit refused|scheduler program 264 B' "$log" | head -4 | sed 's/\x1b\[[0-9;]*m//g'
            echo "  refusals/timeouts (raw): $(grep -acE 'submit refused|STALLED|timed out|timeout' "$log")"
            grep -aE 'STALLED|timed out' "$log" | head -4 | sed 's/\x1b\[[0-9;]*m//g'
            if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
            echo "  log: $log"
        } | tee -a "$log"
        [ "$fault" = 0 ] && [ "$mock" = 0 ] || exit 1
        [ "$rc" = 124 ] && exit 1
        [ "$refused" = 1 ] || exit 1
        ;;
    plant)
        ntok="${1:-16}"
        log="$OUT/h1394_plant.${REV}.log"
        {
            echo "=== h1394 plant @ rev=$REV $(date -u +%FT%TZ) ==="
            echo "binary: $(md5sum $MD5_FILES 2>/dev/null | tr '\n' ' ')"
            echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GAUDI_KXN_MODE=db GAUDI_KXN_DB=cumulative GAUDI_KXN_PLANT=1 GAUDI_KXN_NTOK=$ntok"
            echo "--- BEGIN plant ---"
        } >"$log" 2>&1
        timeout 300 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
            GAUDI_KXN_MODE=db GAUDI_KXN_DB=cumulative GAUDI_KXN_PLANT=1 GAUDI_KXN_NTOK="$ntok" \
            "$BIN" kxn_strip </dev/null >>"$log" 2>&1
        rc=$?
        fault=0; grep -aqE "$FAULT_RE" "$log" && fault=1
        mock=0; grep -aq 'MOCK launcher' "$log" && mock=1
        plant_fail=0; grep -aqE '^\[KXN PLANT FAIL\]' "$log" && plant_fail=1
        wrong=0
        for w in $(grep -aoE 'wrong=[0-9]+' "$log" | cut -d= -f2); do
            [ "$w" -gt "$wrong" ] 2>/dev/null && wrong=$w
        done
        ok=0
        [ "$fault" = 0 ] && [ "$mock" = 0 ] && [ "$rc" != 124 ] && [ "$plant_fail" = 0 ] && [ "$wrong" -gt 0 ] && ok=1
        {
            echo "--- END plant rc=$rc ---"
            [ "$rc" = 124 ] && echo "  !! TIMED OUT after 300s"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
            grep -aE '^\[KXN PLANT' "$log" | sed 's/\x1b\[[0-9;]*m//g'
            echo "  rung rc: $rc (expected nonzero on a detected plant)"
            echo "  plant: wrong_max=$wrong plant_fail=$plant_fail -> $([ "$ok" = 1 ] && echo 'detected (expected)' || echo 'NOT detected')"
            echo "  refusals/timeouts (raw): $(grep -acE 'submit refused|STALLED|timed out|timeout' "$log")"
            grep -aE 'submit refused|STALLED|timed out' "$log" | head -4 | sed 's/\x1b\[[0-9;]*m//g'
            if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
            echo "  log: $log"
        } | tee -a "$log"
        [ "$ok" = 1 ] || exit 1
        ;;
    rows)
        sr="${1:-4096}"; mode="${2:-all}"; runs="${3:-5}"; warm="${4:-2}"; ntok="${5:-16,64,512}"
        kN="${6:-17408}"; kK="${7:-5120}"
        case "$mode" in serial|db|all) ;; *) echo "h1394: rows mode must be serial|db|all" >&2; exit 2 ;; esac
        dbenv=""
        [ "$mode" = db ] && dbenv="GAUDI_KXN_DB=cumulative"
        log="$OUT/h1394_rows${sr}_${mode}_N${kN}K${kK}.${REV}.log"
        {
            echo "=== h1394 rows $sr $mode N=$kN K=$kK @ rev=$REV $(date -u +%FT%TZ) ==="
            echo "binary: $(md5sum $MD5_FILES 2>/dev/null | tr '\n' ' ')"
            echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GAUDI_KXN_STRIP_ROWS=$sr GAUDI_KXN_N=$kN GAUDI_KXN_K=$kK GAUDI_KXN_RUNS=$runs GAUDI_KXN_WARMUP=$warm GAUDI_KXN_MODE=$mode $dbenv GAUDI_KXN_NTOK=$ntok"
            echo "--- BEGIN rows $sr $mode N=$kN K=$kK ---"
        } >"$log" 2>&1
        timeout 600 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
            GAUDI_KXN_STRIP_ROWS="$sr" GAUDI_KXN_N="$kN" GAUDI_KXN_K="$kK" \
            GAUDI_KXN_RUNS="$runs" GAUDI_KXN_WARMUP="$warm" \
            GAUDI_KXN_MODE="$mode" $dbenv GAUDI_KXN_NTOK="$ntok" \
            "$BIN" kxn_strip </dev/null >>"$log" 2>&1
        rc=$?
        fault=0; grep -aqE "$FAULT_RE" "$log" && fault=1
        mock=0; grep -aq 'MOCK launcher' "$log" && mock=1
        geom=0; grep -aq "\[KXN STRIP\] strip_rows=$sr " "$log" && geom=1
        pass=0; [ "$rc" = 0 ] && [ "$fault" = 0 ] && [ "$mock" = 0 ] && [ "$geom" = 1 ] && grep -aqx '\[KXN PASS\]' "$log" && pass=1
        {
            echo "--- END rows $sr $mode rc=$rc ---"
            [ "$rc" = 124 ] && echo "  !! TIMED OUT after 600s"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
            grep -aE '^\[KXN' "$log" | sed 's/\x1b\[[0-9;]*m//g'
            echo "  refusals/timeouts (raw): $(grep -acE 'submit refused|STALLED|timed out|timeout' "$log")"
            grep -aE 'submit refused|STALLED|timed out' "$log" | head -4 | sed 's/\x1b\[[0-9;]*m//g'
            if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
            echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
            echo "  log: $log"
        } | tee -a "$log"
        [ "$pass" = 1 ] || exit 1
        ;;
    *)
        echo "usage: h1394_probe.sh serial [runs] [warmup] [ntok] | pingpong [runs] [warmup] [ntok] | disjoint [runs] [warmup] [ntok] | plant [ntok] | rows <strip_rows> [serial|db|all] [runs] [warmup] [ntok]" >&2
        exit 2
        ;;
esac
