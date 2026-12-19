#!/bin/bash
# h1392 -- KxN on-the-fly strip route, part 2: dispatch seam, opt-in knob, 27B model arm.
# Plan: agent-plans/llama.cpp/gaudi/plans/h1392-kxn-strip-dispatch-model-handover.md
#
# Knob under test: GGML_GAUDI_Q4_KXN (tri-state; AUTO default: unset/empty/"auto"
# strips only at n_tok >= 512; exact "0" = OFF; any other non-empty value = FORCE).
# The `auto` arm is "default knobs": KXN passed empty (the knobs code treats
# empty as auto), COPY=1, TPC=1. Siblings: GGML_GAUDI_Q4_F16_COPY (ON default, "0"
# opt-out; the resident f16 copy) and GGML_GAUDI_Q4_F16_TPC (ON default: TPC
# blk128 dequant builder in the MME `ab` sense; "0" = host `abt` builder).
# The strip seam also needs the default MME_IN_PASS/scal-pass path (GGML_GAUDI_MME_IN_PASS
# default ON); do not set it to 0 for a strips arm.
#
# Run INSIDE the device container, ONE env arm per invocation (copy this file
# into the build tree first; run_device.sh does not ship scripts out of docker-gaudi/):
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi_h1391 -- ./h1392_probe.sh <arm> [...]
#
# ARMS
#   smoke                        first contact: binary/kernel md5 + seam/knob
#                                strings + one tiny 1024x5120 n=4 strip cell
#   cell <rows> <k> <n> <arm>    test-backend-ops perf, one Q4_0 MUL_MAT case
#                                arm = copy | strips | tpc | abt | auto
#                                  copy   KXN=0 COPY=1 TPC=1 (default copy, ab)
#                                  strips KXN=1 COPY=0 TPC=1 (KxN strips)
#                                  tpc    KXN=0 COPY=0 TPC=1 (TPC direct)
#                                  abt    KXN=0 COPY=1 TPC=0 (host abt copy)
#                                  auto   KXN= (empty = AUTO) COPY=1 TPC=1
#                                         (default knobs; strips at n>=512,
#                                         copy below)
#                                aliases: default->copy, ncopy->tpc, tpc0->abt,
#                                         kxn->strips
#   cellsweep <arm>              Item 2 grid: {17408x5120, 5120x17408} x
#                                n_tok {2,4,8,16,512}, one process per cell
#   cross <arm>                  3-point crossover grid: {17408x5120, 5120x17408}
#                                x n_tok {32,64,128,256}, one process per cell
#   battery <arm>                test-backend-ops test -b GAUDI0 -o MUL_MAT
#   bench27 <arm|all> [K=V ...]  llama-bench 27B Q4 -p 512 -n 128 -r 3
#                                -ngl 99 -lm dio -v; arm = copy|strips|tpc|abt|auto
#   ppl27 <arm> [K=V ...]        llama-perplexity 27B Q4, h1363 corpus,
#                                -c 512 -b 512 --chunks 100 -ngl 99 -lm dio -v
#                                arm = copy|strips|abt|tpc|auto
#                                (auto/strips: a 0-hit L10 pass-cache line prints
#                                a WARN instead of failing the gate; cache stays ON)
#   load27 <arm> [K=V ...]       llama-cli 27B Q4 short multi-token prompt, -v:
#                                memory breakdown + copy/strip/knob lines
#   regress                      default-knob regression set: 1B Q8_0/Q4_K_M
#                                rows, MUL_MAT battery, determinism 8/8 + 2/2,
#                                d4chk (27B pair, D4_Q4=1)
#
# Extra K=V tokens after bench27/ppl27/load27 are appended to the arm's env
# (later wins), e.g. GGML_GAUDI_CLAIM_TRACE=1 or GGML_GAUDI_PASS_CACHE=0; the
# log name gains the sanitized suffix. PASS_CACHE stays at its default (ON)
# unless an extra explicitly sets it. A trace-on model arm is the way to prove
# strip engagement in a model run (e.g. load27 strips GGML_GAUDI_CLAIM_TRACE=1).
#
# NEVER set GGML_GAUDI_MME_STREAM_SUBMIT, GGML_GAUDI_TPC_LAUNCH_FORM, or any
# GGML_GAUDI_TPC_CMD*.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1392: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1392"; mkdir -p "$OUT" || exit 1
CASES="$OUT/h1392_cases"; mkdir -p "$CASES" || exit 1
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault'
M27=models/Qwen3.8-27B-q4.gguf
M1BQ8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1BQ4=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
CORPUS=/mnt/build_gaudi/h1363_ppl_corpus.txt
PROMPT="Once upon a time there was a machine that could"
MD5_FILES="./test-backend-ops ./llama-bench ./llama-perplexity ./llama-cli ./libggml-gaudi.so ./kernels/dequant_q4_0_f16_blk128_gaudi2.o ./kernels/cast_f32_to_f16_gaudi2.o ./kernels/cast_f16_to_f32_gaudi2.o ./kernels/signal_gaudi2.o ./kernels/wait_idx_gaudi2.o ./kernels/closer_fused_gaudi2.o"
CELL_TIMEOUT=600

# Refuse before any device work: h1348 faulted the device twice without the
# LUT payload; h1391: a fresh tree needs libscal + libhl_logger staged too.
for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin libscal.so libhl_logger.so; do
    [ -f "$f" ] || { echo "h1392: missing $f in /mnt/build_gaudi -- refusing to run" >&2; exit 1; }
done
for b in ./test-backend-ops ./llama-bench ./llama-perplexity ./llama-cli; do
    [ -x "$b" ] || { echo "h1392: missing executable $b in /mnt/build_gaudi" >&2; exit 1; }
done

usage() {
    echo "usage: h1392_probe.sh smoke | cell <rows> <k> <n> <copy|strips|tpc|abt|auto> | cellsweep <arm> | cross <arm> | battery <arm> | bench27 <arm|all> [K=V ...] | ppl27 <arm> [K=V ...] | load27 <arm> [K=V ...] | regress" >&2
}

canon_arm() {
    case "$1" in
        copy|default) echo copy ;;
        strips|kxn)   echo strips ;;
        tpc|ncopy)    echo tpc ;;
        abt|tpc0)     echo abt ;;
        auto)         echo auto ;;
        *) return 1 ;;
    esac
}

# The five env arms, explicit so an inherited outer knob cannot change an arm.
# auto = default knobs: KXN empty (knobs code: unset/empty/"auto" = AUTO),
# COPY=1, TPC=1.
arm_env() {
    case "$1" in
        copy)   echo "GGML_GAUDI_Q4_KXN=0 GGML_GAUDI_Q4_F16_COPY=1 GGML_GAUDI_Q4_F16_TPC=1" ;;
        strips) echo "GGML_GAUDI_Q4_KXN=1 GGML_GAUDI_Q4_F16_COPY=0 GGML_GAUDI_Q4_F16_TPC=1" ;;
        tpc)    echo "GGML_GAUDI_Q4_KXN=0 GGML_GAUDI_Q4_F16_COPY=0 GGML_GAUDI_Q4_F16_TPC=1" ;;
        abt)    echo "GGML_GAUDI_Q4_KXN=0 GGML_GAUDI_Q4_F16_COPY=1 GGML_GAUDI_Q4_F16_TPC=0" ;;
        auto)   echo "GGML_GAUDI_Q4_KXN= GGML_GAUDI_Q4_F16_COPY=1 GGML_GAUDI_Q4_F16_TPC=1" ;;
    esac
}

# Selected knob resolution from the ONE `[gaudi-knobs]` line (always direct stderr).
knobs_of() {
    grep -am1 '\[gaudi-knobs\]' "$1" 2>/dev/null \
        | grep -aoE 'GGML_GAUDI_(Q4_KXN_STRIP_ROWS|Q4_KXN|Q4_F16_COPY|Q4_F16_TPC|MME_IN_PASS|CLAIM_TRACE|PASS_CACHE)=[^ ]*' \
        | tr '\n' ' '
}

strip_claims() { grep -acE 'strip claim .* strips [0-9]+ (strip_n|strip_width)' "$1" 2>/dev/null || true; }
strip_engaged() { grep -ac 'mme-mulmat seam: strip ENGAGED' "$1" 2>/dev/null || true; }
strip_refused() { grep -ac 'strip claim refused' "$1" 2>/dev/null || true; }
copy_claims() { grep -ac 'f16-copy claim' "$1" 2>/dev/null || true; }
seam_engaged() { grep -ac 'mme-mulmat seam ENGAGED' "$1" 2>/dev/null || true; }
copies_built() { grep -ac 'f16 copy .* built for' "$1" 2>/dev/null || true; }

# One --test-file line: op 28 MUL_MAT, out f32 [rows, n], weight Q4_0 [K, rows],
# activation f32 [K, n] (same format as h1363/h1364b probes).
case_line() {
    local rows=$1 k=$2 n=$3
    local b0=18
    local b1=$(( (k / 32) * 18 ))
    local b2=$(( rows * b1 ))
    local a1=$(( 4 * k ))
    local a2=$(( 4 * k * n ))
    echo "28 0 $rows $n 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 2 $k $rows 1 1 $b0 $b1 $b2 $b2 0 $k $n 1 1 4 $a1 $a2 $a2 -"
}

# run_cell <rows> <k> <n> <canonical arm>: one process, one log, sets RUN_US/CELL_PASS.
run_cell() {
    local rows=$1 k=$2 n=$3 a=$4 extra=${5:-} tag_sfx=${6:-}
    local tag="cell_${rows}x${k}_n${n}_${a}${tag_sfx}"
    local cf="$CASES/${tag}.cases" log="$OUT/h1392_${tag}.${REV}.log"
    local line envs
    line=$(case_line "$rows" "$k" "$n") || { CELL_PASS=0; return 1; }
    envs=$(arm_env "$a") || { CELL_PASS=0; return 1; }
    envs="$envs$extra"
    echo "$line" >"$cf" || { CELL_PASS=0; return 1; }
    {
        echo "=== h1392 $tag @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $(md5sum $MD5_FILES 2>/dev/null | tr '\n' ' ')"
        echo "case: $line"
        echo "cmd: ./test-backend-ops perf -b GAUDI0 --test-file $cf"
        echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_CLAIM_TRACE=1 $envs"
        echo "--- BEGIN $tag ---"
    } >"$log" 2>&1
    timeout "$CELL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_CLAIM_TRACE=1 $envs \
        ./test-backend-ops perf -b GAUDI0 --test-file "$cf" </dev/null >>"$log" 2>&1
    local rc=$?
    local body
    body=$(awk '/^Failing tests:/{exit} {print}' "$log" | sed 's/\x1b\[[0-9;]*m//g')
    RUN_US=$(printf '%s\n' "$body" | grep -aE 'runs - .* us/run' \
        | sed -E 's/.* - +([0-9.]+) us\/run.*/\1/' | head -1 | tr -d '\r')
    local sc se sr cc ce cb cab cabt bad nsupp fault mock eng_ok eng_msg pass
    sc=$(strip_claims "$log"); se=$(strip_engaged "$log"); sr=$(strip_refused "$log")
    cc=$(copy_claims "$log"); ce=$(seam_engaged "$log"); cb=$(copies_built "$log")
    cab=$(grep -ac 'f16 copy .* ab via TPC kernel' "$log" 2>/dev/null || true)
    cabt=$(grep -ac 'f16 copy .* K-contiguous' "$log" 2>/dev/null || true)
    bad=$(printf '%s\n' "$body" | grep -acE 'compare failed|FAILED|Failing|Backend GAUDI:.*FAIL' || true)
    nsupp=$(printf '%s\n' "$body" | grep -ac 'not supported' || true)
    fault=0; grep -aqE "$FAULT_RE" "$log" && fault=1
    mock=0; grep -aq 'MOCK launcher' "$log" && mock=1
    eng_ok=0; eng_msg=""
    case "$a" in
        strips)
            if [ "$sc" -gt 0 ] && [ "$se" -gt 0 ] && [ "$sr" -eq 0 ] && [ "$cc" -eq 0 ] && [ "$cb" -eq 0 ]; then
                eng_ok=1
            else
                eng_msg="strip route not exclusively engaged (strip_claim=$sc strip_eng=$se strip_refused=$sr copy_claim=$cc copies=$cb)"
            fi ;;
        copy|abt)
            if [ "$cc" -gt 0 ] && [ "$ce" -gt 0 ] && [ "$cb" -gt 0 ] && [ "$se" -eq 0 ]; then
                eng_ok=1
            else
                eng_msg="copy claim not engaged (copy_claim=$cc seam_eng=$ce copies=$cb ab=$cab abt=$cabt strip_eng=$se)"
            fi ;;
        tpc)
            if [ "$sc" -eq 0 ] && [ "$se" -eq 0 ] && [ "$cc" -eq 0 ] && [ "$cb" -eq 0 ]; then
                eng_ok=1
            else
                eng_msg="TPC arm took a claim/copy (strip_eng=$se copy_claim=$cc copies=$cb)"
            fi ;;
        auto)
            # Default knobs: AUTO strips at n_tok >= 256 (h1399), copy below it.
            # COPY=1 builds a resident f16 copy at load, so copies built > 0 is
            # expected in both branches; the n>=512 gate is on claims, not copies.
            if [ "$n" -ge 256 ]; then
                if [ "$sc" -gt 0 ] && [ "$se" -gt 0 ] && [ "$sr" -eq 0 ] && [ "$cc" -eq 0 ]; then
                    eng_ok=1
                else
                    eng_msg="auto arm (n>=256) strip route not exclusively engaged (strip_claim=$sc strip_eng=$se strip_refused=$sr copy_claim=$cc copies=$cb)"
                fi
            else
                if [ "$cc" -gt 0 ] && [ "$sc" -eq 0 ] && [ "$ce" -gt 0 ] && [ "$cb" -gt 0 ] && [ "$se" -eq 0 ]; then
                    eng_ok=1
                else
                    eng_msg="auto arm (n<256) copy claim not engaged (copy_claim=$cc strip_claim=$sc seam_eng=$ce copies=$cb ab=$cab abt=$cabt strip_eng=$se)"
                fi
            fi ;;
    esac
    pass=1
    [ "$rc" = 0 ] || pass=0
    [ "$fault" = 0 ] || pass=0
    [ "$mock" = 0 ] || pass=0
    [ "$bad" = 0 ] || pass=0
    [ "$nsupp" = 0 ] || pass=0
    [ -n "$RUN_US" ] || pass=0
    [ "$eng_ok" = 1 ] || pass=0
    {
        echo "--- END $tag rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after ${CELL_TIMEOUT}s"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
        echo "  perf line: $(printf '%s\n' "$body" | grep -aE 'runs - .* us/run' | head -1)"
        echo "  us/run: ${RUN_US:-"(none)"}"
        echo "  knobs: $(knobs_of "$log")"
        echo "  strip claim=$sc strip ENGAGED=$se strip refused=$sr"
        echo "  strip sample: $(grep -aE 'strip claim .* strips [0-9]+ (strip_n|strip_width)' "$log" | head -1 | sed 's/\x1b\[[0-9;]*m//g')"
        [ "$sr" -gt 0 ] && echo "  strip refusal: $(grep -a 'strip claim refused' "$log" | tail -1 | sed 's/\x1b\[[0-9;]*m//g')"
        echo "  copy claim=$cc seam ENGAGED=$ce copies built=$cb (ab=$cab abt=$cabt)"
        echo "  not supported: $nsupp  compare/fail lines: $bad"
        [ "$eng_ok" = 1 ] || echo "  !! $eng_msg"
        if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    CELL_PASS=$pass
    CELL_FAULT=$fault
    CELL_SC=$sc; CELL_SE=$se; CELL_SR=$sr; CELL_CC=$cc; CELL_CE=$ce; CELL_CB=$cb
    return 0
}

# run_battery_arm <canonical arm>: test-backend-ops test -b GAUDI0 -o MUL_MAT.
run_battery_arm() {
    local a=$1 extra=${2:-} tag_sfx=${3:-}
    local envs log rc summary_line fail_lines fault mock pass t1 t2 pair sc se sr cc eng_ok eng_msg
    envs=$(arm_env "$a") || { BATTERY_PASS=0; return 1; }
    envs="$envs$extra"
    log="$OUT/h1392_battery_${a}${tag_sfx}.${REV}.log"
    {
        echo "=== h1392 battery $a @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $(md5sum ./test-backend-ops ./libggml-gaudi.so 2>/dev/null | tr '\n' ' ')"
        echo "cmd: ./test-backend-ops test -b GAUDI0 -o MUL_MAT"
        echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_CLAIM_TRACE=1 $envs"
        echo "--- BEGIN battery $a ---"
    } >"$log" 2>&1
    timeout 2400 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_CLAIM_TRACE=1 $envs \
        ./test-backend-ops test -b GAUDI0 -o MUL_MAT </dev/null >>"$log" 2>&1
    rc=$?
    summary_line=$(grep -aE '[0-9]+/[0-9]+ tests passed' "$log" | tail -1 | sed 's/\x1b\[[0-9;]*m//g' | tr -d '\r')
    fail_lines=$(grep -acE '^Failing tests:|FAILED' "$log" 2>/dev/null || true)
    fault=0; grep -aqE "$FAULT_RE" "$log" && fault=1
    mock=0; grep -aq 'MOCK launcher' "$log" && mock=1
    pass=1
    [ "$rc" = 0 ] || pass=0
    [ "$fail_lines" = 0 ] || pass=0
    [ "$fault" = 0 ] || pass=0
    [ "$mock" = 0 ] || pass=0
    # Parse the last `N/N tests passed` non-greedily; a greedy `.*([0-9]+)/`
    # turned 772/772 into 2/772.
    pair=$(printf '%s\n' "$summary_line" | grep -aoE '[0-9]+/[0-9]+ tests passed' | tail -1)
    t1="${pair%%/*}"
    t2="${pair#*/}"; t2="${t2%% *}"
    if [ -z "$t1" ] || [ "$t1" != "$t2" ] || [ "${t1:-0}" -le 0 ] 2>/dev/null; then pass=0; fi
    sc=$(strip_claims "$log"); se=$(strip_engaged "$log"); sr=$(strip_refused "$log"); cc=$(copy_claims "$log")
    eng_ok=1; eng_msg=""
    if [ "$a" = strips ]; then
        # Battery runs non-Q4_0 MUL_MAT cases too, which the strip route
        # refuses (`weight is not Q4_0`); count them but do not fail on them.
        if [ "$sc" -gt 0 ] && [ "$se" -gt 0 ] && [ "$cc" -eq 0 ]; then
            eng_ok=1
        else
            eng_ok=0
            eng_msg="strip route not engaged (strip_claim=$sc strip_eng=$se copy_claim=$cc strip_refused=$sr)"
            pass=0
        fi
    fi
    {
        echo "--- END battery $a rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after 2400s"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
        echo "  summary: $summary_line (passed=$t1/$t2)"
        echo "  knobs: $(knobs_of "$log")"
        echo "  strip claim=$sc strip ENGAGED=$se strip refused=$sr"
        echo "  copy claim=$cc seam ENGAGED=$(seam_engaged "$log") copies built=$(copies_built "$log")"
        [ "$eng_ok" = 1 ] || echo "  !! $eng_msg"
        echo "  failing lines: $fail_lines"
        if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    BATTERY_PASS=$pass
    return 0
}

# run_bench_arm <canonical arm> [extra env] [log tag suffix].
run_bench_arm() {
    local a=$1 extra=${2:-} tag=${3:-}
    local envs log rc fault mock pass rows knobs l10 l10_hits
    [ -f "$M27" ] || { echo "h1392: model missing: $M27" >&2; BENCH_PASS=0; return 1; }
    envs="$(arm_env "$a")$extra"
    log="$OUT/h1392_bench27_${a}${tag}.${REV}.log"
    {
        echo "=== h1392 bench27 $a @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $(md5sum ./llama-bench ./libggml-gaudi.so 2>/dev/null | tr '\n' ' ')"
        echo "cmd: ./llama-bench -m $M27 -p 512 -n 128 -r 3 -ngl 99 -lm dio -v"
        echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels $envs"
        echo "--- BEGIN bench27 $a ---"
    } >"$log" 2>&1
    timeout 1800 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels $envs \
        ./llama-bench -m "$M27" -p 512 -n 128 -r 3 -ngl 99 -lm dio -v </dev/null >>"$log" 2>&1
    rc=$?
    fault=0; grep -aqE "$FAULT_RE" "$log" && fault=1
    mock=0; grep -aq 'MOCK launcher' "$log" && mock=1
    rows=$(grep -aE '^\|.*\|.*\|' "$log" | sed 's/\x1b\[[0-9;]*m//g' | tr -d '\r' | tail -8)
    l10=$(grep -a 'L10 pass cache FINAL' "$log" | tail -1 | sed 's/\x1b\[[0-9;]*m//g' | tr -d '\r')
    l10_hits=$(printf '%s\n' "$l10" | sed -nE 's/.*FINAL: ([0-9]+) hits.*/\1/p')
    pass=1
    [ "$rc" = 0 ] || pass=0
    [ "$fault" = 0 ] || pass=0
    [ "$mock" = 0 ] || pass=0
    printf '%s\n' "$rows" | grep -aq 'pp512' || pass=0
    printf '%s\n' "$rows" | grep -aq 'tg128' || pass=0
    knobs=$(knobs_of "$log")
    case "$a" in
        strips) printf '%s' "$knobs" | grep -q 'GGML_GAUDI_Q4_KXN=1' || pass=0 ;;
        auto)   printf '%s' "$knobs" | grep -qE 'GGML_GAUDI_Q4_KXN=(\(empty\)|auto)' || pass=0 ;;
        *)      printf '%s' "$knobs" | grep -q 'GGML_GAUDI_Q4_KXN=0' || pass=0 ;;
    esac
    if printf '%s' "$knobs" | grep -q 'GGML_GAUDI_PASS_CACHE=1'; then
        if [ -z "$l10_hits" ] || [ "$l10_hits" -le 0 ]; then pass=0; fi
    fi
    {
        echo "--- END bench27 $a rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after 1800s"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
        echo "  knobs: $knobs"
        echo "  copies built: $(copies_built "$log") (ab: $(grep -ac 'f16 copy .* ab via TPC kernel' "$log" 2>/dev/null || true), abt: $(grep -ac 'f16 copy .* K-contiguous' "$log" 2>/dev/null || true))"
        echo "  strip claim=$(strip_claims "$log") strip ENGAGED=$(strip_engaged "$log") strip refused=$(strip_refused "$log")"
        echo "  copy claim=$(copy_claims "$log") seam ENGAGED=$(seam_engaged "$log")"
        echo "  L10 pass cache: ${l10:-(none)}"
        local mem
        mem=$(grep -a 'common_memory_breakdown_print' "$log" | tail -2 | sed 's/\x1b\[[0-9;]*m//g' | tr -d '\r' | tr '\n' ' ')
        echo "  memory: ${mem:-(not printed by llama-bench)}"
        echo "  --- rows ---"
        printf '%s\n' "$rows" | sed 's/^/  /'
        if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    BENCH_PASS=$pass
    return 0
}

# run_ppl_arm <canonical arm> [extra env] [log tag suffix].
run_ppl_arm() {
    local a=$1 extra=${2:-} tag=${3:-}
    local envs log rc fault mock pass copies final chunkline chunk_md5 chunk_vals knobs l10 l10_hits l10_warn=0
    [ -f "$M27" ] || { echo "h1392: model missing: $M27" >&2; PPL_PASS=0; return 1; }
    if [ ! -f "$CORPUS" ]; then
        echo "h1392: corpus missing: $CORPUS" >&2
        echo "       copy build_gaudi_dqblk/h1363_ppl_corpus.txt (sha256 e06513a4d5384ba24b131297501d55308a289a18ebfd6e443bf40b2f4b86afad) into the build tree before syncing" >&2
        PPL_PASS=0; return 1
    fi
    envs="$(arm_env "$a")$extra"
    log="$OUT/h1392_ppl27_${a}${tag}.${REV}.log"
    {
        echo "=== h1392 ppl27 $a @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $(md5sum ./llama-perplexity ./libggml-gaudi.so 2>/dev/null | tr '\n' ' ')"
        echo "corpus: $(sha256sum "$CORPUS" | cut -d' ' -f1) $(stat -c %s "$CORPUS") B"
        echo "cmd: ./llama-perplexity -m $M27 -f $CORPUS -c 512 -b 512 --chunks 100 -ngl 99 -lm dio -v"
        echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels $envs"
        echo "--- BEGIN ppl27 $a ---"
    } >"$log" 2>&1
    timeout 3600 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels $envs \
        ./llama-perplexity -m "$M27" -f "$CORPUS" -c 512 -b 512 --chunks 100 -ngl 99 -lm dio -v </dev/null >>"$log" 2>&1
    rc=$?
    fault=0; grep -aqE "$FAULT_RE" "$log" && fault=1
    mock=0; grep -aq 'MOCK launcher' "$log" && mock=1
    copies=$(copies_built "$log")
    final=$(grep -a 'Final estimate: PPL' "$log" | tail -1 | sed 's/\x1b\[[0-9;]*m//g' | tr -d '\r')
    chunkline=$(grep -aE '\[1\][0-9]' "$log" | tail -1 | sed 's/\x1b\[[0-9;]*m//g' | tr -d '\r')
    chunk_md5=$(printf '%s' "$chunkline" | sha256sum | cut -d' ' -f1)
    chunk_vals=$(printf '%s\n' "$chunkline" | grep -aoE '\[[0-9]+\][0-9]' | wc -l | tr -d ' ')
    knobs=$(knobs_of "$log")
    l10=$(grep -a 'L10 pass cache FINAL' "$log" | tail -1 | sed 's/\x1b\[[0-9;]*m//g' | tr -d '\r')
    l10_hits=$(printf '%s\n' "$l10" | sed -nE 's/.*FINAL: ([0-9]+) hits.*/\1/p')
    pass=1
    [ "$rc" = 0 ] || pass=0
    [ "$fault" = 0 ] || pass=0
    [ "$mock" = 0 ] || pass=0
    [ -n "$final" ] || pass=0
    grep -aq "$ATTR" "$log" || pass=0
    case "$a" in
        strips)
            [ "$copies" = 0 ] || pass=0
            printf '%s' "$knobs" | grep -q 'GGML_GAUDI_Q4_KXN=1' || pass=0 ;;
        auto)
            printf '%s' "$knobs" | grep -qE 'GGML_GAUDI_Q4_KXN=(\(empty\)|auto)' || pass=0 ;;
        copy|abt)
            [ "$copies" -gt 0 ] || pass=0
            printf '%s' "$knobs" | grep -q 'GGML_GAUDI_Q4_KXN=0' || pass=0 ;;
        tpc)
            [ "$copies" = 0 ] || pass=0
            printf '%s' "$knobs" | grep -q 'GGML_GAUDI_Q4_KXN=0' || pass=0 ;;
    esac
    if printf '%s' "$knobs" | grep -q 'GGML_GAUDI_PASS_CACHE=1'; then
        if [ -z "$l10_hits" ] || [ "$l10_hits" -le 0 ]; then
            # strips/auto: the strip route's passes do not hit the L10 cache;
            # the run still has PASS_CACHE on, so WARN rather than fail.
            case "$a" in
                strips|auto) l10_warn=1 ;;
                *)           pass=0 ;;
            esac
        fi
    fi
    {
        echo "--- END ppl27 $a rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after 3600s"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
        echo "  knobs: $knobs"
        echo "  copies built: $copies (ab: $(grep -ac 'f16 copy .* ab via TPC kernel' "$log" 2>/dev/null || true), abt: $(grep -ac 'f16 copy .* K-contiguous' "$log" 2>/dev/null || true))"
        echo "  strip claim=$(strip_claims "$log") strip ENGAGED=$(strip_engaged "$log") strip refused=$(strip_refused "$log")"
        echo "  copy claim=$(copy_claims "$log") seam ENGAGED=$(seam_engaged "$log")"
        echo "  load time: $(grep -a 'load time =' "$log" | tail -1 | sed 's/\x1b\[[0-9;]*m//g' | tr -d '\r')"
        echo "  final: $final"
        echo "  chunk line md5: $chunk_md5 values=$chunk_vals"
        echo "  L10 pass cache: ${l10:-(none)}"
        [ "$l10_warn" = 1 ] && echo "  WARN: L10 pass cache hits=0 (gate relaxed for $a arm; PASS_CACHE stays ON)"
        if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    PPL_PASS=$pass
    return 0
}

# run_load_arm <canonical arm> [extra env] [log tag suffix].
run_load_arm() {
    local a=$1 extra=${2:-} tag=${3:-}
    local envs log rc fault mock pass knobs
    [ -f "$M27" ] || { echo "h1392: model missing: $M27" >&2; LOAD_PASS=0; return 1; }
    envs="$(arm_env "$a")$extra"
    log="$OUT/h1392_load27_${a}${tag}.${REV}.log"
    {
        echo "=== h1392 load27 $a @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $(md5sum ./llama-cli ./libggml-gaudi.so 2>/dev/null | tr '\n' ' ')"
        echo "cmd: ./llama-cli -m $M27 -c 512 -p \"$PROMPT\" -n 4 --ignore-eos -ngl 99 --temp 0 -st -lm dio -v"
        echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels $envs"
        echo "--- BEGIN load27 $a ---"
    } >"$log" 2>&1
    timeout 900 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels $envs \
        ./llama-cli -m "$M27" -c 512 -p "$PROMPT" -n 4 --ignore-eos -ngl 99 --temp 0 -st -lm dio -v </dev/null >>"$log" 2>&1
    rc=$?
    fault=0; grep -aqE "$FAULT_RE" "$log" && fault=1
    mock=0; grep -aq 'MOCK launcher' "$log" && mock=1
    knobs=$(knobs_of "$log")
    pass=1
    [ "$rc" = 0 ] || pass=0
    [ "$fault" = 0 ] || pass=0
    [ "$mock" = 0 ] || pass=0
    grep -aq "$ATTR" "$log" || pass=0
    {
        echo "--- END load27 $a rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after 900s"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
        echo "  knobs: $knobs"
        echo "  copies built: $(copies_built "$log") (ab: $(grep -ac 'f16 copy .* ab via TPC kernel' "$log" 2>/dev/null || true), abt: $(grep -ac 'f16 copy .* K-contiguous' "$log" 2>/dev/null || true))"
        echo "  strip claim=$(strip_claims "$log") strip ENGAGED=$(strip_engaged "$log") strip refused=$(strip_refused "$log")"
        echo "  copy claim=$(copy_claims "$log") seam ENGAGED=$(seam_engaged "$log")"
        echo "  load time: $(grep -a 'load time =' "$log" | tail -1 | sed 's/\x1b\[[0-9;]*m//g' | tr -d '\r')"
        grep -a 'common_memory_breakdown_print' "$log" | sed 's/\x1b\[[0-9;]*m//g' | tr -d '\r' | sed 's/^/  /'
        grep -aE 'tokens per second|eval time' "$log" | tail -3 | sed 's/\x1b\[[0-9;]*m//g' | tr -d '\r' | sed 's/^/  /'
        if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    LOAD_PASS=$pass
    return 0
}

# extra_env_args <all remaining args>: sets EXTRA (leading space) and TAG (_suffix).
extra_env_args() {
    EXTRA=""; TAG=""
    if [ "$#" -gt 0 ]; then
        for kv in "$@"; do EXTRA="$EXTRA $kv"; done
        TAG="_$(printf '%s' "$*" | tr -c 'A-Za-z0-9_-' '_')"
    fi
}

ARM="${1:-}"; shift || true
case "$ARM" in
    smoke)
        log="$OUT/h1392_smoke.${REV}.log"
        seam_ok=1
        for s in 'GGML_GAUDI_Q4_KXN' 'strip claim %s strips' 'strip ENGAGED' 'f16-copy claim'; do
            grep -aq "$s" ./libggml-gaudi.so 2>/dev/null || seam_ok=0
        done
        {
            echo "=== h1392 smoke @ rev=$REV $(date -u +%FT%TZ) ==="
            echo "binary: $(md5sum $MD5_FILES 2>/dev/null | tr '\n' ' ')"
            echo "LUT: kernels/tpc_func_lut.bin $(stat -c %s kernels/tpc_func_lut.bin 2>/dev/null) B, kernels/tpc_func_lut32.bin $(stat -c %s kernels/tpc_func_lut32.bin 2>/dev/null) B"
            for s in 'GGML_GAUDI_Q4_KXN' 'strip claim %s strips' 'strip ENGAGED' 'f16-copy claim'; do
                if grep -aq "$s" ./libggml-gaudi.so 2>/dev/null; then echo "  string present: $s"; else echo "  !! string MISSING: $s"; fi
            done
            echo "--- BEGIN smoke cell 1024x5120 n=4 strips ---"
        } >"$log" 2>&1
        run_cell 1024 5120 4 strips
        cp=$CELL_PASS
        {
            echo "--- END smoke ---"
            echo "  cell gate: $([ "$cp" = 1 ] && echo PASS || echo FAIL)  log: $OUT/h1392_cell_1024x5120_n4_strips.${REV}.log"
            echo "  seam strings: $([ "$seam_ok" = 1 ] && echo OK || echo MISSING)"
            echo "  gate: $([ "$cp" = 1 ] && [ "$seam_ok" = 1 ] && echo PASS || echo FAIL)"
            echo "  log: $log"
        } | tee -a "$log"
        [ "$cp" = 1 ] && [ "$seam_ok" = 1 ] || exit 1
        ;;
    cell)
        rows="${1:?rows}"; k="${2:?k}"; n="${3:?n}"; a_raw="${4:?arm (copy|strips|tpc|abt|auto)}"
        shift 4 || true
        a=$(canon_arm "$a_raw") || { echo "h1392: unknown arm '$a_raw' (copy|strips|tpc|abt|auto)" >&2; exit 2; }
        extra_env_args "$@"
        run_cell "$rows" "$k" "$n" "$a" "$EXTRA" "$TAG"
        [ "$CELL_PASS" = 1 ] || exit 1
        ;;
    cellsweep)
        a_raw="${1:?arm (copy|strips|tpc|abt|auto)}"
        a=$(canon_arm "$a_raw") || { echo "h1392: unknown arm '$a_raw' (copy|strips|tpc|abt|auto)" >&2; exit 2; }
        SUM="$OUT/h1392_cells_${a}.${REV}.txt"; : >"$SUM"
        allpass=1
        for pair in 17408:5120 5120:17408; do
            rows=${pair%%:*}; k=${pair##*:}
            for n in 2 4 8 16 512; do
                run_cell "$rows" "$k" "$n" "$a"
                printf '%s\t%s\t%s\t%s\t%s\n' "$rows:$k" "$n" "$a" "${RUN_US:-none}" "$([ "$CELL_PASS" = 1 ] && echo PASS || echo FAIL)" | tee -a "$SUM"
                if [ "$CELL_PASS" != 1 ]; then
                    allpass=0
                    echo "h1392: cell failed at shape $pair n=$n arm=$a -- stopping sweep"
                    break 2
                fi
            done
        done
        echo "table: $SUM"
        [ "$allpass" = 1 ] || exit 1
        ;;
    cross)
        a_raw="${1:?arm (copy|strips|tpc|abt|auto)}"
        a=$(canon_arm "$a_raw") || { echo "h1392: unknown arm '$a_raw' (copy|strips|tpc|abt|auto)" >&2; exit 2; }
        SUM="$OUT/h1392_cross_${a}.${REV}.txt"; : >"$SUM"
        printf 'shape\tn\tarm\tus/run\tgate\tstrip_claim\tstrip_eng\tstrip_refused\tcopy_claim\tseam_eng\tcopies\n' | tee -a "$SUM"
        allpass=1
        for pair in 17408:5120 5120:17408; do
            rows=${pair%%:*}; k=${pair##*:}
            for n in 32 64 128 256; do
                run_cell "$rows" "$k" "$n" "$a"
                printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
                    "$rows:$k" "$n" "$a" "${RUN_US:-none}" \
                    "$([ "$CELL_PASS" = 1 ] && echo PASS || echo FAIL)" \
                    "$CELL_SC" "$CELL_SE" "$CELL_SR" "$CELL_CC" "$CELL_CE" "$CELL_CB" | tee -a "$SUM"
                if [ "$CELL_PASS" != 1 ]; then allpass=0; fi
                if [ "$CELL_FAULT" = 1 ]; then
                    echo "h1392: device fault at shape $pair n=$n arm=$a -- stopping cross"
                    break 2
                fi
            done
        done
        echo "table: $SUM"
        [ "$allpass" = 1 ] || exit 1
        ;;
    battery)
        a_raw="${1:?arm (copy|strips|tpc|abt|auto)}"
        shift || true
        a=$(canon_arm "$a_raw") || { echo "h1392: unknown arm '$a_raw' (copy|strips|tpc|abt|auto)" >&2; exit 2; }
        extra_env_args "$@"
        run_battery_arm "$a" "$EXTRA" "$TAG"
        [ "$BATTERY_PASS" = 1 ] || exit 1
        ;;
    bench27)
        first="${1:-all}"; shift || true
        if [ "$first" = all ]; then
            [ "$#" -gt 0 ] && { echo "h1392: bench27 all takes no extra env" >&2; exit 2; }
            arms="copy strips tpc"; EXTRA=""; TAG=""
        else
            a=$(canon_arm "$first") || { echo "h1392: bench27 arm '$first' (copy|strips|tpc|abt|auto|all)" >&2; exit 2; }
            arms="$a"; extra_env_args "$@"
        fi
        allpass=1
        for arm_i in $arms; do
            run_bench_arm "$arm_i" "$EXTRA" "$TAG"
            [ "$BENCH_PASS" = 1 ] || allpass=0
        done
        [ "$allpass" = 1 ] || exit 1
        ;;
    ppl27)
        first="${1:-}"; [ -n "$first" ] || { usage; exit 2; }
        shift || true
        a=$(canon_arm "$first") || { echo "h1392: ppl27 arm '$first' (copy|strips|tpc|abt|auto)" >&2; exit 2; }
        extra_env_args "$@"
        run_ppl_arm "$a" "$EXTRA" "$TAG"
        [ "$PPL_PASS" = 1 ] || exit 1
        ;;
    load27)
        first="${1:-}"; [ -n "$first" ] || { usage; exit 2; }
        shift || true
        a=$(canon_arm "$first") || { echo "h1392: load27 arm '$first' (copy|strips|tpc|abt|auto)" >&2; exit 2; }
        extra_env_args "$@"
        run_load_arm "$a" "$EXTRA" "$TAG"
        [ "$LOAD_PASS" = 1 ] || exit 1
        ;;
    regress)
        SUM="$OUT/h1392_regress.${REV}.txt"; : >"$SUM"
        pass=1
        printf '=== h1392 regress @ rev=%s %s ===\n' "$REV" "$(date -u +%FT%TZ)" | tee -a "$SUM"
        printf 'binary: %s\n' "$(md5sum ./llama-bench ./llama-cli ./test-backend-ops ./libggml-gaudi.so 2>/dev/null | tr '\n' ' ')" | tee -a "$SUM"
        for m in "$M1BQ8" "$M1BQ4" "$M27"; do
            [ -f "$m" ] || { echo "h1392: regress model missing: $m" | tee -a "$SUM"; exit 1; }
        done
        [ -f ./p1_race.sh ] || { echo "h1392: regress missing ./p1_race.sh (run_device.sh syncs it)" | tee -a "$SUM"; exit 1; }
        # 1B Q8_0 / Q4_K_M rows, default knobs (Q4_KXN unset/off, copy default on)
        for m in "$M1BQ8" "$M1BQ4"; do
            tag="1b_$(basename "$m" .gguf)"
            log="$OUT/h1392_regress_${tag}.${REV}.log"
            {
                echo "=== h1392 regress $tag @ rev=$REV $(date -u +%FT%TZ) ==="
                echo "binary: $(md5sum ./llama-bench ./libggml-gaudi.so 2>/dev/null | tr '\n' ' ')"
                echo "cmd: ./llama-bench -m $m -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 -lm dio"
                echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels (defaults)"
                echo "--- BEGIN $tag ---"
            } >"$log" 2>&1
            timeout 900 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
                ./llama-bench -m "$m" -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 -lm dio </dev/null >>"$log" 2>&1
            rc=$?
            rows=$(grep -aE '^\|.*\|.*\|' "$log" | sed 's/\x1b\[[0-9;]*m//g' | tr -d '\r' | tail -4)
            {
                echo "--- END $tag rc=$rc ---"
                echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
                echo "  knobs: $(knobs_of "$log")"
                echo "  rows:"
                printf '%s\n' "$rows" | sed 's/^/    /'
                if grep -aqE "$FAULT_RE" "$log"; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
                echo "  log: $log"
            } | tee -a "$log"
            printf '1B %s: rc=%s %s\n' "$(basename "$m" .gguf)" "$rc" "$(printf '%s\n' "$rows" | grep -aE 'pp32|tg16' | tr '\n' ' ')" | tee -a "$SUM"
            [ "$rc" = 0 ] || pass=0
            grep -aqE "$FAULT_RE" "$log" && pass=0
            grep -aq 'MOCK launcher' "$log" && pass=0
            printf '%s\n' "$rows" | grep -aq 'pp32' || pass=0
            printf '%s\n' "$rows" | grep -aq 'tg16' || pass=0
        done
        # MUL_MAT battery (default copy arm; same log name as `battery copy`)
        run_battery_arm copy
        printf 'battery copy: %s log=%s\n' "$([ "$BATTERY_PASS" = 1 ] && echo PASS || echo FAIL)" "$OUT/h1392_battery_copy.${REV}.log" | tee -a "$SUM"
        [ "$BATTERY_PASS" = 1 ] || pass=0
        # determinism: 1B 8 runs, 27B 2 runs (p1_race refuses empty runs)
        for spec in "1b:$M1BQ8:8" "27b:$M27:2"; do
            dt="${spec%%:*}"; rest="${spec#*:}"; dm="${rest%:*}"; dn="${rest##*:}"
            log="$OUT/h1392_regress_det${dt}.${REV}.log"
            {
                echo "=== h1392 regress determinism $dt ($dn runs) @ rev=$REV $(date -u +%FT%TZ) ==="
                echo "cmd: P1_MODEL=$dm P1_RUNS=$dn ./p1_race.sh -c 512"
                echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels (defaults)"
                echo "--- BEGIN det${dt} ---"
            } >"$log" 2>&1
            timeout 1800 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels P1_MODEL="$dm" P1_RUNS="$dn" \
                bash ./p1_race.sh -c 512 </dev/null >>"$log" 2>&1
            rc=$?
            det=$(grep -a 'determinism:' "$log" | tail -1 | tr -d '\r')
            {
                echo "--- END det${dt} rc=$rc ---"
                grep -a '^run [0-9]*:' "$log" | sed 's/^/  /'
                echo "  result: ${det:-'(none)'}"
                if grep -aqE "$FAULT_RE" "$log"; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
                echo "  log: $log"
            } | tee -a "$log"
            printf 'determinism %s: rc=%s %s\n' "$dt" "$rc" "$det" | tee -a "$SUM"
            [ "$rc" = 0 ] || pass=0
            printf '%s' "$det" | grep -aq "determinism: OK ($dn/$dn" || pass=0
            grep -aqE "$FAULT_RE" "$log" && pass=0
        done
        # d4chk: 27B fused-vs-single in-run oracle (h1149/h1356 form)
        log="$OUT/h1392_regress_d4chk.${REV}.log"
        {
            echo "=== h1392 regress d4chk (27B pair, D4_Q4=1, -n 1) @ rev=$REV $(date -u +%FT%TZ) ==="
            echo "binary: $(md5sum ./llama-cli ./libggml-gaudi.so 2>/dev/null | tr '\n' ' ')"
            echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_D4_Q4=1 GGML_GAUDI_D4_Q4_CHECK=1"
            echo "--- BEGIN d4chk ---"
        } >"$log" 2>&1
        timeout 900 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_D4_Q4=1 GGML_GAUDI_D4_Q4_CHECK=1 \
            ./llama-cli -m "$M27" -c 512 -p France -n 1 -ngl 99 -nkvo -lm dio -st --temp 0 </dev/null >>"$log" 2>&1
        rc=$?
        nchk=$(grep -ac 'gaudi-d4chk' "$log" 2>/dev/null || true)
        bad=$(grep -a 'gaudi-d4chk' "$log" | grep -cE 'up bad [1-9]|gate bad [1-9]' || true)
        ctl=$(grep -a 'gaudi-d4chk' "$log" | grep -cE 'ctl bad [1-9]' || true)
        {
            echo "--- END d4chk rc=$rc ---"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            echo "  self-checks=$nchk fused!=single=$bad ctl-fail=$ctl"
            grep -aq 'MOCK launcher' "$log" && echo "  !! MOCK launcher -- nothing ran on the card"
            if grep -aqE "$FAULT_RE" "$log"; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
            echo "  log: $log"
        } | tee -a "$log"
        printf 'd4chk: rc=%s self-checks=%s fused!=single=%s ctl-fail=%s\n' "$rc" "$nchk" "$bad" "$ctl" | tee -a "$SUM"
        [ "$rc" = 0 ] || pass=0
        grep -aq 'MOCK launcher' "$log" && pass=0
        [ "$nchk" -ge 100 ] 2>/dev/null || { pass=0; printf '  !! d4chk self-checks %s < 100 (did not engage)\n' "$nchk" | tee -a "$SUM"; }
        [ "${bad:-1}" = 0 ] || pass=0
        [ "${ctl:-1}" = 0 ] || pass=0
        grep -aqE "$FAULT_RE" "$log" && pass=0
        if [ "$pass" = 1 ]; then
            printf 'REGRESS overall=PASS summary=%s\n' "$SUM" | tee -a "$SUM"
            exit 0
        fi
        printf 'REGRESS overall=FAIL summary=%s\n' "$SUM" | tee -a "$SUM"
        exit 1
        ;;
    *)
        usage
        exit 2
        ;;
esac
exit 0
