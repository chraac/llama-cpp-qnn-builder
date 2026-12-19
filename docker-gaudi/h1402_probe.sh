#!/bin/bash
# h1402 -- FP8 E4M3 MME GEMM on the card: Item 0 encoding/numerics, Item 1 rate
# cells (abt on rung_mme_scal_carrier, ab/abt on rung_mme_mulmat). Model-free
# rung arms only.
# Plan: agent-plans/llama.cpp/gaudi/plans/h1402-gaudi2-fp8-mme-card-run-handover.md
#
# ARMS (one arm per invocation, run INSIDE the device container):
#   carrier <tag> <M> <N> <K> <dt> [K=V ...]
#       one gaudi-bringup mme_scal_carrier run on the recorded carrier env
#       (carrier_env.sh: image h383_base.bin, patch scal_patch_256.json, OPONE,
#       RINGPLACE, FWPRINT=0, global_hbm), plus GAUDI_MME_DT=<dt> and
#       GAUDI_MMEMAT_M/N/K and the extra K=V knobs (e.g. GAUDI_MMEMAT_FP8_MODE=safe,
#       GAUDI_MMEMAT_FP8_C=fp32, GAUDI_MMEMAT_FP8_MODE=exp15, GAUDI_MMEMAT_SENSE=ab).
#       Log: $OUT/h1402_<tag>.${REV}.log.
#   time <tag> <M> <N> <K> <dt> <reps> <invs> [K=V ...]
#       timing point: <invs> invocations of mme_scal_carrier with
#       GAUDI_MMEMAT_SKIP_REF=1 and GAUDI_MCARR_REPS=<reps>. Each invocation's
#       [MCARR TIMING] per_op_us (= wall/reps) is collected; the arm reports
#       min/median/mean over the <invs> invocations. Log: $OUT/h1402_<tag>.${REV}.log.
#   ratesweep <tag> <reps> <rounds> [shapes] [ms]
#       Item 1 abt grid on mme_scal_carrier (GAUDI_MMEMAT_SKIP_REF=1, sense abt):
#       for each shape N x K and each M, both GAUDI_MME_DT=8 (f16) and 12 (fp8)
#       arms, order alternated by (cell + round) parity. shapes = comma list
#       NxK (default all 7 27B shapes); ms = comma list (default 1,2,4,8,16,64,
#       128,256,512). One log per run: $OUT/h1402_rate_<tag>_<N>x<K>_M<M>_dt<dt>_r<round>.${REV}.log;
#       table $OUT/h1402_rates_<tag>.${REV}.txt.
#   matsweep <tag> <rounds> [shapes] [ms] [senses]
#       ab/abt senses on gaudi-bringup mme_mulmat (GAUDI_MMEMAT_SKIP_REF=1), f16
#       vs fp8, order alternated. mme_mulmat bounds its SOB wait at 2 s, so a
#       non-retiring cell is recorded STALL/REFUSED, never looped. senses
#       default "ab,abt"; shapes default 17408x5120,5120x17408.
#   epilogue [tag] [runs] [warmup]
#       Item 2 (h1402): (a) gaudi-bringup widen_scale_probe -- small-shape
#       value-exact check then median us/GB/s for zero(nop launch floor)/plain/
#       scaled/sscale on the MME C layout at 17408x512 and 5120x512, C in
#       {f16 (shipped cast control), bf16, fp32}; log
#       $OUT/h1402_epilogue_<tag>.${REV}.log. (b) the fp8 GEMM carrier
#       (mme_scal_carrier, SKIP_REF, dt=12, sense abt, M=512) at 17408x5120 and
#       5120x17408 with GAUDI_MMEMAT_FP8_C in {fp16, bf16, fp32}, 2 invocations
#       each, to expose the C-dtype store share; table
#       $OUT/h1402_epilogue_gemm_<tag>.${REV}.txt, logs
#       $OUT/h1402_epilogue_gemm_<tag>_<N>x<K>_M512_abt_dt12_c<C>.${REV}.log.
#
# Every arm: rev/md5 header, device attestation ('hlthunk launcher: card')
# checked on every log, MOCK launcher rejected, fault regex checked (a fault
# ends the sweep and the arm returns nonzero), logs pulled by run_device.sh.
#
# NEVER set GGML_GAUDI_MME_STREAM_SUBMIT, GGML_GAUDI_TPC_LAUNCH_FORM=default, any
# GGML_GAUDI_TPC_CMD*, or vendor_init_pf.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1402: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1402"; mkdir -p "$OUT" || exit 1
BIN=./gaudi-bringup
[ -x "$BIN" ] || { echo "h1402: gaudi-bringup not found in /mnt/build_gaudi" >&2; exit 1; }
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault'
MD5_FILES="./gaudi-bringup ./libggml-gaudi.so"
TIMEOUT="${H1402_TIMEOUT:-300}"

CARRIER_ENV_SH="${CARRIER_ENV_SH:-/mnt/build_gaudi/carrier_env.sh}"
[ -f "$CARRIER_ENV_SH" ] || { echo "h1402: $CARRIER_ENV_SH missing -- stage docker-gaudi/tools/carrier_env.sh" >&2; exit 1; }
# shellcheck source=docker-gaudi/tools/carrier_env.sh
. "$CARRIER_ENV_SH"
for f in "$CARRIER_PATCH" "$CARRIER_IMAGE"; do
    [ -f "$f" ] || { echo "h1402: $f missing -- stage scal_patch_256.json and h383_base.bin in build_gaudi/" >&2; exit 1; }
done

hdr() { # $1=log $2=title $3=env-desc
    {
        echo "=== h1402 $2 @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $(md5sum $MD5_FILES 2>/dev/null | tr '\n' ' ')"
        echo "env: $3"
        echo "--- BEGIN $2 ---"
    } >>"$1"
}

fault_in() { grep -aqE "$FAULT_RE" "$1"; }
mock_in()  { grep -aq 'MOCK launcher' "$1"; }

# carrier_inv <log> <tmo> <dt> <M> <N> <K> [extra K=V ...]: one rung process.
carrier_inv() {
    local log="$1" tmo="$2" dt="$3" M="$4" N="$5" K="$6"
    shift 6
    ( cd /tmp && timeout "$tmo" env "${CARRIER_ENV[@]}" \
        GAUDI_MME_DT="$dt" GAUDI_MMEMAT_M="$M" GAUDI_MMEMAT_N="$N" GAUDI_MMEMAT_K="$K" \
        "$@" /mnt/build_gaudi/gaudi-bringup mme_scal_carrier ) >>"$log" 2>&1
}

# mulmat_inv <log> <tmo> <dt> <M> <N> <K> [extra K=V ...]: one rung process.
mulmat_inv() {
    local log="$1" tmo="$2" dt="$3" M="$4" N="$5" K="$6"
    shift 6
    ( cd /tmp && timeout "$tmo" env \
        GAUDI_MME_DT="$dt" GAUDI_MMEMAT_M="$M" GAUDI_MMEMAT_N="$N" GAUDI_MMEMAT_K="$K" \
        "$@" /mnt/build_gaudi/gaudi-bringup mme_mulmat ) >>"$log" 2>&1
}

ATTEST_NOTE=""
attest_in() { # $1=log: record and report the attestation line
    local line
    line="$(grep -am1 "$ATTR" "$1" 2>/dev/null || true)"
    ATTEST_NOTE="${line:-(none)}"
    [ -n "$line" ]
}

ARM="${1:-}"; shift || true
case "$ARM" in
    carrier)
        tag="${1:?tag}"; M="${2:?M}"; N="${3:?N}"; K="${4:?K}"; dt="${5:?dt}"; shift 5 || true
        log="$OUT/h1402_${tag}.${REV}.log"
        : >"$log"
        envdesc="CARRIER_ENV + GAUDI_MME_DT=$dt GAUDI_MMEMAT_M=$M N=$N K=$K $*"
        hdr "$log" "$tag" "$envdesc"
        carrier_inv "$log" "$TIMEOUT" "$dt" "$M" "$N" "$K" "$@"
        rc=$?
        fault=0; fault_in "$log" && fault=1
        mock=0;  mock_in  "$log" && mock=1
        {
            echo "--- END $tag rc=$rc ---"
            [ "$rc" = 124 ] && echo "  !! TIMED OUT after ${TIMEOUT}s"
            if attest_in "$log"; then echo "  attest: $ATTEST_NOTE"; else echo "  attest: (none)"; fi
            [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
            grep -aE '^\[(MCARR|gaudi-device)' "$log" | sed 's/\x1b\[[0-9;]*m//g'
            # apparatus assertion: seeded image, recorded global_hbm pool, MME_CMD 0x83ff
            if [ "$fault" = 0 ] && [ "$mock" = 0 ] && [ "$rc" != 124 ] && grep -aq 'witness after:' "$log"; then
                if ! carrier_assert "$log"; then
                    echo "  !! carrier_assert failed -- apparatus unproven"
                fi
            fi
            if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
            echo "  log: $log"
        } | tee -a "$log"
        [ "$fault" = 0 ] && [ "$mock" = 0 ] || exit 1
        exit "$rc"
        ;;
    time)
        tag="${1:?tag}"; M="${2:?M}"; N="${3:?N}"; K="${4:?K}"; dt="${5:?dt}"; reps="${6:?reps}"; invs="${7:?invs}"
        shift 7 || true
        log="$OUT/h1402_${tag}.${REV}.log"
        : >"$log"
        envdesc="CARRIER_ENV + GAUDI_MMEMAT_SKIP_REF=1 GAUDI_MCARR_REPS=$reps GAUDI_MME_DT=$dt GAUDI_MMEMAT_M=$M N=$N K=$K $*"
        hdr "$log" "$tag" "$envdesc"
        vals=""; allok=1
        for i in $(seq 1 "$invs"); do
            echo "--- inv $i/$invs @ $(date -u +%FT%TZ) ---" >>"$log"
            carrier_inv "$log" "$TIMEOUT" "$dt" "$M" "$N" "$K" GAUDI_MMEMAT_SKIP_REF=1 \
                GAUDI_MCARR_REPS="$reps" "$@"
            rc=$?
            echo "--- inv $i end @ $(date -u +%FT%TZ) rc=$rc ---" >>"$log"
            if fault_in "$log"; then echo "  !! DEVICE FAULT -- stop" | tee -a "$log"; exit 1; fi
            if mock_in "$log"; then echo "  !! MOCK launcher -- nothing ran" | tee -a "$log"; exit 1; fi
            per="$(grep -a '^\[MCARR TIMING\]' "$log" | tail -1 | sed -n 's/.*per_op_us \([0-9.][0-9.]*\).*/\1/p')"
            [ "$rc" = 124 ] && per="TIMEOUT"
            [ -z "$per" ] && per="FAIL"
            echo "  inv $i: rc=$rc per_op_us=${per:-FAIL}" | tee -a "$log"
            case "$per" in FAIL|TIMEOUT|"") allok=0 ;; *) vals="$vals $per" ;; esac
        done
        line="$(grep -am1 '^\[MCARR TIMING\]' "$log" || true)"
        summ="$(printf '%s\n' $vals | sort -n | awk '{a[NR]=$1} END { if (NR==0) {print "no-valid-runs"; exit} s=0; for(i=1;i<=NR;i++) s+=a[i]; printf "min %.3f median %.3f mean %.3f n=%d", a[1], a[int((NR+1)/2)], s/NR, NR }')"
        wit="$(grep -ac 'MME_CMD=0x000083ff' "$log" || true)"
        {
            echo "--- END $tag ---"
            grep -aE '^\[MCARR TIMING\]' "$log" | sed 's/\x1b\[[0-9;]*m//g'
            if attest_in "$log"; then echo "  attest: $ATTEST_NOTE"; else echo "  attest: (none)"; fi
            echo "  [H1402 TIME] tag=$tag shape=${N}x${K} M=$M dt=$dt reps=$reps invocations=$invs per_op_us $summ"
            echo "  witness MME_CMD=0x000083ff hits: $wit"
            echo "  faults: none in log"
            echo "  log: $log"
        } | tee -a "$log"
        [ "$allok" = 1 ] && [ "$wit" = "$invs" ] || exit 1
        exit 0
        ;;
    ratesweep)
        tag="${1:?tag}"; reps="${2:-1}"; rounds="${3:-1}"
        shapes="${4:-1024x5120,5120x6144,5120x17408,6144x5120,10240x5120,12288x5120,17408x5120}"
        ms="${5:-1,2,4,8,16,64,128,256,512}"
        sense="${6:-abt}"
        tab="$OUT/h1402_rates_${tag}.${REV}.txt"
        printf 'round\tshape\tM\tsense\tdt\treps\tper_op_us\twall_us\tstatus\tlog\n' >"$tab"
        IFS=',' read -ra SHAPES <<<"$shapes"
        IFS=',' read -ra MS <<<"$ms"
        cell=0; nfail=0
        for sh in "${SHAPES[@]}"; do
            N="${sh%%x*}"; K="${sh##*x}"
            for M in "${MS[@]}"; do
                for r in $(seq 1 "$rounds"); do
                    if [ $(( (cell + r) % 2 )) -eq 0 ]; then order="8 12"; else order="12 8"; fi
                    for dt in $order; do
                        log="$OUT/h1402_rate_${tag}_${N}x${K}_M${M}_${sense}_dt${dt}_r${r}.${REV}.log"
                        : >"$log"
                        hdr "$log" "rate_${tag}_${N}x${K}_M${M}_${sense}_dt${dt}_r${r}" \
                            "CARRIER_ENV + GAUDI_MMEMAT_SENSE=$sense GAUDI_MMEMAT_SKIP_REF=1 GAUDI_MCARR_REPS=$reps GAUDI_MME_DT=$dt GAUDI_MMEMAT_M=$M N=$N K=$K"
                        carrier_inv "$log" "$TIMEOUT" "$dt" "$M" "$N" "$K" GAUDI_MMEMAT_SENSE="$sense" \
                            GAUDI_MMEMAT_SKIP_REF=1 GAUDI_MCARR_REPS="$reps"
                        rc=$?
                        echo "--- END rate ${N}x${K} M=$M dt=$dt r=$r @ $(date -u +%FT%TZ) rc=$rc ---" >>"$log"
                        if fault_in "$log"; then
                            echo "  !! DEVICE FAULT at ${N}x${K} M=$M dt=$dt -- STOP" | tee -a "$log"
                            printf '%s\t%s\t%s\tabt\t%s\t%s\tFAULT\t\tFAULT\t%s\n' "$r" "$sh" "$M" "$dt" "$reps" "$log" >>"$tab"                            exit 1
                        fi
                        mock=0; mock_in "$log" && mock=1
                        att=0; attest_in "$log" && att=1
                        tline="$(grep -a '^\[MCARR TIMING\]' "$log" | tail -1 || true)"
                        per="$(printf '%s' "$tline" | sed -n 's/.*per_op_us \([0-9.][0-9.]*\).*/\1/p')"
                        wall="$(printf '%s' "$tline" | sed -n 's/.* wall \([0-9][0-9]*\) us.*/\1/p')"
                        status="OK"
                        if [ "$rc" = 124 ]; then status="TIMEOUT"
                        elif [ "$mock" = 1 ]; then status="MOCK"
                        elif [ "$rc" != 0 ]; then status="FAIL"
                        elif ! grep -aq 'MME_CMD=0x000083ff' "$log"; then status="NOWIT"
                        fi
                        [ -z "$per" ] && per="NA"
                        [ -z "$wall" ] && wall="NA"
                        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$r" "$sh" "$M" "$sense" "$dt" "$reps" \
                            "$per" "$wall" "$status" "$log" >>"$tab"
                        echo "[H1402 RATE] r=$r shape=$sh M=$M sense=$sense dt=$dt reps=$reps per_op_us=$per wall_us=$wall status=$status att=$att"
                        [ "$status" = OK ] || nfail=$((nfail + 1))
                        [ "$att" = 1 ] || nfail=$((nfail + 1))
                    done
                done
                cell=$((cell + 1))
            done
        done
        echo "[H1402 RATES DONE] table=$tab ok=$([ "$nfail" = 0 ] && echo yes || echo "no (bad=$nfail)")"
        [ "$nfail" = 0 ] || exit 1
        ;;
    matsweep)
        tag="${1:?tag}"; rounds="${2:-1}"
        shapes="${3:-17408x5120,5120x17408}"
        ms="${4:-1,2,4,8,16,64,128,256,512}"
        senses="${5:-ab,abt}"
        tab="$OUT/h1402_mat_${tag}.${REV}.txt"
        printf 'round\tshape\tM\tsense\tdt\twall_us\tstatus\tattest\tlog\n' >"$tab"
        IFS=',' read -ra SHAPES <<<"$shapes"
        IFS=',' read -ra MS <<<"$ms"
        IFS=',' read -ra SENSES <<<"$senses"
        cell=0; nfail=0
        for sh in "${SHAPES[@]}"; do
            N="${sh%%x*}"; K="${sh##*x}"
            for M in "${MS[@]}"; do
                for r in $(seq 1 "$rounds"); do
                    if [ $(( (cell + r) % 2 )) -eq 0 ]; then order="8 12"; else order="12 8"; fi
                    for sense in "${SENSES[@]}"; do
                        for dt in $order; do
                            log="$OUT/h1402_mat_${tag}_${N}x${K}_M${M}_${sense}_dt${dt}_r${r}.${REV}.log"
                            : >"$log"
                            hdr "$log" "mat_${tag}_${N}x${K}_M${M}_${sense}_dt${dt}_r${r}" \
                                "GAUDI_MME_DT=$dt GAUDI_MMEMAT_SKIP_REF=1 GAUDI_MMEMAT_SENSE=$sense GAUDI_MMEMAT_M=$M N=$N K=$K"
                            mulmat_inv "$log" 90 "$dt" "$M" "$N" "$K" GAUDI_MMEMAT_SKIP_REF=1 \
                                GAUDI_MMEMAT_SENSE="$sense"
                            rc=$?
                            if fault_in "$log"; then
                                echo "  !! DEVICE FAULT at ${N}x${K} M=$M sense=$sense dt=$dt -- STOP" | tee -a "$log"
                                printf '%s\t%s\t%s\t%s\t%s\t\tFAULT\t\t%s\n' "$r" "$sh" "$M" "$sense" "$dt" "$log" >>"$tab"
                                exit 1
                            fi
                            mock=0; mock_in "$log" && mock=1
                            att=0; attest_in "$log" && att=1
                            tline="$(grep -a '^\[MMEMAT TIMING\]' "$log" | tail -1 || true)"
                            wall="$(printf '%s' "$tline" | sed -n 's/.* wall \([0-9][0-9]*\) us.*/\1/p')"
                            status="OK"
                            if [ "$rc" = 124 ]; then status="TIMEOUT"
                            elif [ "$mock" = 1 ]; then status="MOCK"
                            elif [ "$rc" != 0 ]; then status="STALL/REFUSED"
                            fi
                            [ -z "$wall" ] && wall="NA"
                            printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$r" "$sh" "$M" "$sense" "$dt" \
                                "$wall" "$status" "$att" "$log" >>"$tab"
                            echo "[H1402 MAT] r=$r shape=$sh M=$M sense=$sense dt=$dt wall_us=$wall status=$status att=$att"
                            [ "$status" = OK ] || nfail=$((nfail + 1))
                            [ "$att" = 1 ] || nfail=$((nfail + 1))
                        done
                    done
                done
                cell=$((cell + 1))
            done
        done
        echo "[H1402 MAT DONE] table=$tab ok=$([ "$nfail" = 0 ] && echo yes || echo "no (bad=$nfail)")"
        [ "$nfail" = 0 ] || exit 1
        ;;
    item0)
        tag="${1:-item0}"
        tab="$OUT/h1402_item0_${tag}.${REV}.txt"
        printf 'name\tM\tN\tK\tdt\tfill\tC\tsense\trc\tgate\tstatus\tlog\n' >"$tab"
        run_case() { # name M N K dt fill C sense [extra K=V...]
            local name="$1" M="$2" N="$3" K="$4" dt="$5" fill="$6" cdt="$7" sense="$8"
            shift 8 || true
            local log="$OUT/h1402_item0_${name}.${REV}.log"
            : >"$log"
            hdr "$log" "item0_${name}" \
                "CARRIER_ENV + GAUDI_MME_DT=$dt GAUDI_MMEMAT_M=$M N=$N K=$K fill=${fill:-default} C=${cdt:-fp16} sense=${sense:-abt} $*"
            local envs=() extra=("$@")
            [ -n "$fill" ]  && envs+=("GAUDI_MMEMAT_FP8_MODE=$fill")
            [ -n "$cdt" ]   && envs+=("GAUDI_MMEMAT_FP8_C=$cdt")
            [ -n "$sense" ] && envs+=("GAUDI_MMEMAT_SENSE=$sense")
            carrier_inv "$log" "$TIMEOUT" "$dt" "$M" "$N" "$K" "${envs[@]}" "${extra[@]}"
            local rc=$?
            local fault=0 mock=0 att=0 gate="none" status="OK"
            fault_in "$log" && fault=1
            mock_in "$log" && mock=1
            attest_in "$log" && att=1
            gate="$(grep -aE '^\[MCARR (PASS|FAIL)\]' "$log" | tail -1 | sed -n 's/^\[MCARR \([A-Z]*\)\].*/\1/p')"
            [ -z "$gate" ] && gate="none"
            if [ "$rc" = 124 ]; then status="TIMEOUT"
            elif [ "$mock" = 1 ]; then status="MOCK"
            elif [ "$fault" = 1 ]; then status="FAULT"
            elif [ "$rc" != 0 ]; then status="RC$rc"
            fi
            [ "$att" = 1 ] || { [ "$status" = OK ] && status="NOATTEST"; }
            if [ "$fault" = 0 ] && [ "$mock" = 0 ] && [ "$status" = OK ] && grep -aq 'witness after:' "$log"; then
                carrier_assert "$log" >/dev/null 2>&1 || status="CARRIER_ASSERT_FAIL"
            fi
            printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
                "$name" "$M" "$N" "$K" "$dt" "${fill:-default}" "${cdt:-fp16}" "${sense:-abt}" \
                "$rc" "$gate" "$status" "$log" >>"$tab"
            {
                echo "--- END item0_${name} rc=$rc gate=$gate status=$status att=$att ---"
                grep -aE '^\[(MCARR|gaudi-device)' "$log" | sed 's/\x1b\[[0-9;]*m//g'
            } | tee -a "$log"
            if [ "$fault" = 1 ]; then
                echo "  !! DEVICE FAULT -- STOP" | tee -a "$log"
                return 1
            fi
            [ "$status" = OK ] || return 1
            return 0
        }
        bad=0
        run_case base_f16_64x512x512     64 512 512 8  "" "" "" || bad=1
        if [ "$bad" = 1 ]; then
            echo "h1402 item0: baseline f16 failed -- STOP (apparatus uncalibrated)"
            exit 1
        fi
        run_case safe_cfp16_64x512x512   64 512 512 12 safe fp16 abt || bad=1
        run_case safe_cbf16_64x512x512   64 512 512 12 safe bf16 abt || bad=1
        run_case safe_cfp32_64x512x512   64 512 512 12 safe fp32 abt || bad=1
        run_case exp15_cfp16_32x64x5120  32 64 5120 12 exp15 fp16 abt || bad=1
        run_case exp15_cfp32_32x64x5120  32 64 5120 12 exp15 fp32 abt || bad=1
        run_case fullscale_cfp16_32x64x5120        32 64 5120 12 fullscale        fp16 abt || bad=1
        run_case fullscale_cbf16_32x64x5120        32 64 5120 12 fullscale        bf16 abt || bad=1
        run_case fullscale_cfp32_32x64x5120        32 64 5120 12 fullscale        fp32 abt || bad=1
        run_case fullscale_div16_cbf16_32x64x5120  32 64 5120 12 fullscale_div16  bf16 abt || bad=1
        run_case fullscale_div16_cfp32_32x64x5120  32 64 5120 12 fullscale_div16  fp32 abt || bad=1
        run_case fullscale_div256_cfp16_32x64x5120 32 64 5120 12 fullscale_div256 fp16 abt || bad=1
        run_case fullscale_div256_cfp32_32x64x5120 32 64 5120 12 fullscale_div256 fp32 abt || bad=1
        run_case safe_cfp16_512x5120x5120 512 5120 5120 12 safe fp16 abt || bad=1
        run_case safe_cbf16_512x5120x5120 512 5120 5120 12 safe bf16 abt || bad=1
        run_case safe_cfp32_512x5120x5120 512 5120 5120 12 safe fp32 abt || bad=1
        echo "[H1402 ITEM0 DONE] table=$tab bad=$bad"
        [ "$bad" = 0 ] || exit 1
        ;;
    epilogue)
        tag="${1:-epilogue}"; runs="${2:-10}"; warm="${3:-3}"
        plog="$OUT/h1402_epilogue_${tag}.${REV}.log"
        : >"$plog"
        hdr "$plog" "epilogue_${tag}" \
            "GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GAUDI_WIDEN_RUNS=$runs GAUDI_WIDEN_WARMUP=$warm GAUDI_WIDEN_SHAPES=17408x512,5120x512 GAUDI_WIDEN_DTYPES=f16,bf16,fp32 GAUDI_WIDEN_ARMS=zero,plain,scaled,sscale"
        timeout "$TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
            GAUDI_WIDEN_RUNS="$runs" GAUDI_WIDEN_WARMUP="$warm" \
            "$BIN" widen_scale_probe </dev/null >>"$plog" 2>&1
        rc=$?
        fault=0; fault_in "$plog" && fault=1
        mock=0;  mock_in  "$plog" && mock=1
        att=0;   attest_in "$plog" && att=1
        pass=0
        [ "$rc" = 0 ] && [ "$fault" = 0 ] && [ "$mock" = 0 ] && [ "$att" = 1 ] \
            && grep -aq '^\[WIDEN PASS\]' "$plog" && pass=1
        {
            echo "--- END epilogue_${tag} rc=$rc ---"
            [ "$rc" = 124 ] && echo "  !! TIMED OUT after ${TIMEOUT}s"
            if [ "$att" = 1 ]; then echo "  attest: $ATTEST_NOTE"; else echo "  attest: (none)"; fi
            [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
            grep -aE '^\[WIDEN' "$plog" | sed 's/\x1b\[[0-9;]*m//g'
            if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
            echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
            echo "  log: $plog"
        } | tee -a "$plog"
        [ "$fault" = 1 ] && exit 1
        [ "$pass" = 1 ] || exit 1
        gtab="$OUT/h1402_epilogue_gemm_${tag}.${REV}.txt"
        printf 'shape\tM\tdt\tsense\tC\tinvs\tper_op_us_median\tper_op_us_raw\tstatus\tatt\tlog\n' >"$gtab"
        gbad=0
        for sh in 17408x5120 5120x17408; do
            N="${sh%%x*}"; K="${sh##*x}"
            for cdt in fp16 bf16 fp32; do
                glog="$OUT/h1402_epilogue_gemm_${tag}_${N}x${K}_M512_abt_dt12_c${cdt}.${REV}.log"
                : >"$glog"
                hdr "$glog" "epilogue_gemm_${tag}_${N}x${K}_M512_c${cdt}" \
                    "CARRIER_ENV + GAUDI_MMEMAT_SKIP_REF=1 GAUDI_MCARR_REPS=1 GAUDI_MME_DT=12 GAUDI_MMEMAT_M=512 N=$N K=$K GAUDI_MMEMAT_SENSE=abt GAUDI_MMEMAT_FP8_C=$cdt (2 invocations)"
                gvals=""; gallok=1
                for i in 1 2; do
                    echo "--- inv $i/2 @ $(date -u +%FT%TZ) ---" >>"$glog"
                    carrier_inv "$glog" "$TIMEOUT" 12 512 "$N" "$K" GAUDI_MMEMAT_SKIP_REF=1 \
                        GAUDI_MCARR_REPS=1 GAUDI_MMEMAT_SENSE=abt GAUDI_MMEMAT_FP8_C="$cdt"
                    irc=$?
                    echo "--- inv $i end @ $(date -u +%FT%TZ) rc=$irc ---" >>"$glog"
                    if fault_in "$glog"; then
                        echo "  !! DEVICE FAULT at epilogue_gemm ${N}x${K} C=$cdt -- STOP" | tee -a "$glog"
                        printf '%s\t512\t12\tabt\t%s\t2\tFAULT\t\tFAULT\t\t%s\n' "$sh" "$cdt" "$glog" >>"$gtab"
                        exit 1
                    fi
                    if mock_in "$glog"; then
                        echo "  !! MOCK launcher at epilogue_gemm ${N}x${K} C=$cdt -- STOP" | tee -a "$glog"
                        gallok=0; continue
                    fi
                    per="$(grep -a '^\[MCARR TIMING\]' "$glog" | tail -1 | sed -n 's/.*per_op_us \([0-9.][0-9.]*\).*/\1/p')"
                    [ "$irc" = 124 ] && per="TIMEOUT"
                    [ -z "$per" ] && per="FAIL"
                    echo "  inv $i: rc=$irc per_op_us=${per:-FAIL}" | tee -a "$glog"
                    case "$per" in FAIL|TIMEOUT|"") gallok=0 ;; *) gvals="$gvals $per" ;; esac
                done
                gmed="$(printf '%s\n' $gvals | sort -n | awk '{a[NR]=$1} END { if (NR==0) {print "NA"; exit} printf "%.3f", (NR%2)?a[(NR+1)/2]:(a[NR/2]+a[NR/2+1])/2 }')"
                grat="$(echo $gvals | tr ' ' ',')"
                wit="$(grep -ac 'witness after:' "$glog" || true)"
                gatt=0; attest_in "$glog" && gatt=1
                gstatus="OK"
                [ "$gallok" = 1 ] || gstatus="FAIL"
                [ "$gatt" = 1 ] || gstatus="NOATTEST"
                [ "$wit" -ge 2 ] || gstatus="NOWIT"
                if [ "$gstatus" = OK ]; then
                    carrier_assert "$glog" >/dev/null 2>&1 || gstatus="CARRIER_ASSERT_FAIL"
                fi
                printf '%s\t512\t12\tabt\t%s\t2\t%s\t%s\t%s\t%s\t%s\n' \
                    "$sh" "$cdt" "$gmed" "$grat" "$gstatus" "$gatt" "$glog" >>"$gtab"
                echo "[H1402 EPILOGUE GEMM] shape=$sh M=512 dt=12 sense=abt C=$cdt per_op_us_median=$gmed raw=$grat status=$gstatus att=$gatt witness=$wit"
                [ "$gstatus" = OK ] || gbad=1
            done
        done
        echo "[H1402 EPILOGUE DONE] probe_log=$plog gemm_table=$gtab ok=$([ "$gbad" = 0 ] && echo yes || echo "no")"
        [ "$gbad" = 0 ] || exit 1
        exit 0
        ;;
    *)
        cat >&2 <<'EOF'
usage: h1402_probe.sh <arm> [...]
  carrier  <tag> <M> <N> <K> <dt> [K=V ...]
  time     <tag> <M> <N> <K> <dt> <reps> <invs> [K=V ...]
  item0    [tag]
  ratesweep <tag> <reps> <rounds> [shapes] [ms]
  matsweep <tag> <rounds> [shapes] [ms] [senses]
  epilogue [tag] [runs] [warmup]
EOF
        exit 2
        ;;
esac
