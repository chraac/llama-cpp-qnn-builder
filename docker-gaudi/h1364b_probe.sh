#!/bin/bash
# h1364b -- the TPC blk128 dequant as the MME's default resident-copy builder.
# Plan: agent-plans/llama.cpp/gaudi/plans/h1364-on-the-fly-strip-dequant-handover.md
# (h1364b = the h1364 body promoted to the shipped MME Q4_0 path; the KxN strip
#  campaign plans are h1391 / h1392).
#
# The resident f16 copy of a Q4_0 weight is now built ON THE DEVICE by
# dequant_q4_0_f16_blk128 from the decode blk128 planes, in the MME `ab` sense
# (GGML_GAUDI_Q4_F16_TPC default ON, exact "0" = the host `abt` builder).
#
# Run INSIDE the device container, ONE arm per invocation (copy this file into
# the build tree first; run_device.sh does not ship scripts out of docker-gaudi/):
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi_dqblk -- ./h1364b_probe.sh <arm> [...]
#
# ARMS
#   cell <rows> <k> <n> <arm>   test-backend-ops perf, one Q4_0 MUL_MAT case
#                               arm = default (TPC copy, ab) | tpc0 (host copy, abt)
#                                   | ncopy (GGML_GAUDI_Q4_F16_COPY=0, TPC direct)
#   battery <arm>               test-backend-ops test -b GAUDI0 -o MUL_MAT
#                               arm = default | tpc0 | ncopy
#   bench27 <arm>               llama-bench 27B Q4 -p 512 -n 16,64,256 -r 3
#                               arm = default | tpc0
#   ppl27 <arm>                 llama-perplexity 27B Q4, 51,200 tokens
#                               arm = default | tpc0
#
# NEVER set GGML_GAUDI_MME_STREAM_SUBMIT, GGML_GAUDI_TPC_LAUNCH_FORM, or any
# GGML_GAUDI_TPC_CMD*.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1364b: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1364b"; mkdir -p "$OUT" || exit 1
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault'
M27=models/Qwen3.8-27B-q4.gguf
CORPUS=/mnt/build_gaudi/h1363_ppl_corpus.txt
ARM="${1:-}"

arm_env() {
    case "$1" in
        default) echo "" ;;
        tpc0)    echo "GGML_GAUDI_Q4_F16_TPC=0" ;;
        ncopy)   echo "GGML_GAUDI_Q4_F16_COPY=0" ;;
        *) echo "h1364b: unknown arm '$1' (default|tpc0|ncopy)" >&2; return 1 ;;
    esac
}

# One --test-file line: op 28 MUL_MAT, out f32 [rows, n], weight Q4_0 [K, rows],
# activation f32 [K, n] (same format as h1363_probe.sh).
case_line() {
    local rows=$1 k=$2 n=$3
    local b0=18
    local b1=$(( (k / 32) * 18 ))
    local b2=$(( rows * b1 ))
    local a1=$(( 4 * k ))
    local a2=$(( 4 * k * n ))
    echo "28 0 $rows $n 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 2 $k $rows 1 1 $b0 $b1 $b2 $b2 0 $k $n 1 1 4 $a1 $a2 $a2 -"
}

case "$ARM" in
    cell)
        rows="${2:?rows}"; k="${3:?k}"; n="${4:?n}"; a="${5:?arm}"
        envs="$(arm_env "$a")" || exit 2
        CASES="$OUT/h1364b_cases"; mkdir -p "$CASES" || exit 1
        tag="cell_${rows}x${k}_n${n}_${a}"
        cf="$CASES/${tag}.cases" log="$OUT/h1364b_${tag}.${REV}.log"
        line="$(case_line "$rows" "$k" "$n")"
        echo "$line" >"$cf"
        {
            echo "=== h1364b $tag @ rev=$REV $(date -u +%FT%TZ) ==="
            echo "binary: $(md5sum ./test-backend-ops ./libggml-gaudi.so ./kernels/dequant_q4_0_f16_blk128_gaudi2.o 2>/dev/null | tr '\n' ' ')"
            echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_CLAIM_TRACE=1 $envs"
            echo "--- BEGIN $tag ---"
        } >"$log" 2>&1
        timeout 600 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_CLAIM_TRACE=1 $envs \
            ./test-backend-ops perf -b GAUDI0 --test-file "$cf" </dev/null >>"$log" 2>&1
        rc=$?
        body=$(awk '/^Failing tests:/{exit} {print}' "$log" | sed 's/\x1b\[[0-9;]*m//g')
        {
            echo "--- END $tag rc=$rc ---"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            grep -aq 'MOCK launcher' "$log" && echo "  !! MOCK launcher -- nothing ran on the card"
            echo "  perf line: $(printf '%s\n' "$body" | grep -aE 'runs - .* us/run' | head -1)"
            echo "  not supported: $(printf '%s\n' "$body" | grep -ac 'not supported')"
            echo "  copies built: $(grep -ac 'f16 copy .* built for' "$log")"
            echo "  last copy line: $(grep -a 'f16 copy .* built for' "$log" | tail -1 | sed 's/\x1b\[[0-9;]*m//g')"
            echo "  ab-claims (ENGAGED): $(grep -ac 'mme-mulmat seam ENGAGED' "$log")"
            echo "  compare/fail lines: $(printf '%s\n' "$body" | grep -acE 'compare failed|FAILED|Failing')"
            if grep -Eq "$FAULT_RE" "$log"; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
            echo "  log: $log"
        } | tee -a "$log"
        if grep -aqE "$FAULT_RE" "$log"; then exit 1; fi
        ;;
    battery)
        a="${2:?arm}"
        envs="$(arm_env "$a")" || exit 2
        log="$OUT/h1364b_battery_${a}.${REV}.log"
        {
            echo "=== h1364b battery $a @ rev=$REV $(date -u +%FT%TZ) ==="
            echo "binary: $(md5sum ./test-backend-ops ./libggml-gaudi.so 2>/dev/null | tr '\n' ' ')"
            echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_CLAIM_TRACE=1 $envs"
            echo "--- BEGIN battery $a ---"
        } >"$log" 2>&1
        timeout 2400 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_CLAIM_TRACE=1 $envs \
            ./test-backend-ops test -b GAUDI0 -o MUL_MAT </dev/null >>"$log" 2>&1
        rc=$?
        {
            echo "--- END battery $a rc=$rc ---"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            grep -aq 'MOCK launcher' "$log" && echo "  !! MOCK launcher -- nothing ran on the card"
            echo "  summary: $(grep -aE '[0-9]+/[0-9]+ (tests|backends) passed' "$log" | tr '\n' ' ')"
            echo "  copies built: $(grep -ac 'f16 copy .* built for' "$log")"
            echo "  copy ab lines: $(grep -ac 'f16 copy .* ab via TPC kernel' "$log"), abt lines: $(grep -ac 'f16 copy .* K-contiguous' "$log")"
            echo "  claims (ENGAGED): $(grep -ac 'mme-mulmat seam ENGAGED' "$log")"
            echo "  failing lines: $(grep -acE '^Failing tests:|FAILED' "$log")"
            if grep -Eq "$FAULT_RE" "$log"; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
            echo "  log: $log"
        } | tee -a "$log"
        if grep -aqE "$FAULT_RE" "$log"; then exit 1; fi
        ;;
    bench27)
        a="${2:?arm}"
        case "$a" in default) envs="" ;; tpc0) envs="GGML_GAUDI_Q4_F16_TPC=0" ;; *) echo "h1364b: bench27 arm default|tpc0" >&2; exit 2 ;; esac
        log="$OUT/h1364b_bench27_${a}.${REV}.log"
        {
            echo "=== h1364b bench27 $a @ rev=$REV $(date -u +%FT%TZ) ==="
            echo "binary: $(md5sum ./llama-bench ./libggml-gaudi.so 2>/dev/null | tr '\n' ' ')"
            echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels $envs"
            echo "--- BEGIN bench27 $a ---"
        } >"$log" 2>&1
        timeout 1800 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels $envs \
            ./llama-bench -m "$M27" -p 512 -n 16,64,256 -r 3 -ngl 99 -lm dio </dev/null >>"$log" 2>&1
        rc=$?
        {
            echo "--- END bench27 $a rc=$rc ---"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            echo "  copies built: $(grep -ac 'f16 copy .* built for' "$log") (ab: $(grep -ac 'f16 copy .* ab via TPC kernel' "$log"), abt: $(grep -ac 'f16 copy .* K-contiguous' "$log"))"
            grep -aE '^[[:space:]]*(pp512|tg16|tg64|tg256)|^\|.*\|.*\|' "$log" | tail -8 | sed 's/\x1b\[[0-9;]*m//g'
            if grep -Eq "$FAULT_RE" "$log"; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
            echo "  log: $log"
        } | tee -a "$log"
        if grep -aqE "$FAULT_RE" "$log"; then exit 1; fi
        ;;
    load27)
        a="${2:-default}"
        case "$a" in default) envs="" ;; tpc0) envs="GGML_GAUDI_Q4_F16_TPC=0" ;; *) echo "h1364b: load27 arm default|tpc0" >&2; exit 2 ;; esac
        log="$OUT/h1364b_load27_${a}.${REV}.log"
        {
            echo "=== h1364b load27 $a @ rev=$REV $(date -u +%FT%TZ) ==="
            echo "binary: $(md5sum ./llama-cli ./libggml-gaudi.so 2>/dev/null | tr '\n' ' ')"
            echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels $envs"
            echo "--- BEGIN load27 $a ---"
        } >"$log" 2>&1
        timeout 900 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels $envs \
            ./llama-cli -m "$M27" -c 512 -p France -n 4 --ignore-eos -ngl 99 --temp 0 -st -lm dio -v </dev/null >>"$log" 2>&1
        rc=$?
        {
            echo "--- END load27 $a rc=$rc ---"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            echo "  copies built: $(grep -ac 'f16 copy .* built for' "$log") (ab: $(grep -ac 'f16 copy .* ab via TPC kernel' "$log"), abt: $(grep -ac 'f16 copy .* K-contiguous' "$log"))"
            echo "  sample copy: $(grep -a 'f16 copy .* built for' "$log" | head -1 | sed 's/\x1b\[[0-9;]*m//g')"
            echo "  load time: $(grep -a 'load time =' "$log" | tail -1 | sed 's/\x1b\[[0-9;]*m//g')"
            grep -aE 'tokens per second|eval time' "$log" | tail -3 | sed 's/\x1b\[[0-9;]*m//g'
            if grep -Eq "$FAULT_RE" "$log"; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
            echo "  log: $log"
        } | tee -a "$log"
        if grep -aqE "$FAULT_RE" "$log"; then exit 1; fi
        ;;
    ppl27)
        a="${2:?arm}"
        case "$a" in default) envs="" ;; tpc0) envs="GGML_GAUDI_Q4_F16_TPC=0" ;; *) echo "h1364b: ppl27 arm default|tpc0" >&2; exit 2 ;; esac
        [ -f "$CORPUS" ] || { echo "h1364b: corpus missing: $CORPUS" >&2; exit 1; }
        # optional extra env assignments after the arm (diagnostic knobs)
        extra=""
        tag=""
        if [ "$#" -gt 2 ]; then
            shift 2
            for kv in "$@"; do extra="$extra $kv"; done
            tag="_$(printf '%s' "$*" | tr -c 'A-Za-z0-9_-' '_')"
        fi
        envs="$envs$extra"
        log="$OUT/h1364b_ppl27_${a}${tag}.${REV}.log"
        {
            echo "=== h1364b ppl27 $a @ rev=$REV $(date -u +%FT%TZ) ==="
            echo "binary: $(md5sum ./llama-perplexity ./libggml-gaudi.so 2>/dev/null | tr '\n' ' ')"
            echo "corpus: $(sha256sum "$CORPUS" | cut -d' ' -f1) $(stat -c %s "$CORPUS") B"
            echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels $envs"
            echo "--- BEGIN ppl27 $a ---"
        } >"$log" 2>&1
        timeout 3600 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels $envs \
            ./llama-perplexity -m "$M27" -f "$CORPUS" -c 512 -b 512 --chunks 100 -ngl 99 -lm dio -v </dev/null >>"$log" 2>&1
        rc=$?
        {
            echo "--- END ppl27 $a rc=$rc ---"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            echo "  copies built: $(grep -ac 'f16 copy .* built for' "$log") (ab: $(grep -ac 'f16 copy .* ab via TPC kernel' "$log"), abt: $(grep -ac 'f16 copy .* K-contiguous' "$log"))"
            echo "  load time: $(grep -a 'load time =' "$log" | tail -1 | sed 's/\x1b\[[0-9;]*m//g')"
            echo "  final: $(grep -a 'Final estimate: PPL' "$log" | tail -1 | sed 's/\x1b\[[0-9;]*m//g')"
            echo "  chunks logged: $(grep -ac 'calculate_ppl\|chunk' "$log")"
            if grep -Eq "$FAULT_RE" "$log"; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
            echo "  log: $log"
        } | tee -a "$log"
        if grep -aqE "$FAULT_RE" "$log"; then exit 1; fi
        ;;
    *)
        echo "usage: h1364b_probe.sh cell <rows> <k> <n> <default|tpc0|ncopy> | battery <default|tpc0|ncopy> | load27 <default|tpc0> | bench27 <default|tpc0> | ppl27 <default|tpc0>" >&2
        exit 2
        ;;
esac
