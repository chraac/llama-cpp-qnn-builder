#!/bin/bash
# h1250 item 2 -- the widened fused-residual gate's card A/B on fd17540b94.
# GGML_GAUDI_GEMV_BIAS_BLK128=all widens the fused residual shape allow-list
# from the 27B's n=5120/k in {6144,17408} to every Q4_0 model's residual pairs
# (n >= 512 and a 512 multiple, k a 32 multiple). Default path byte-identical.
#
# Parts (ONE container each; run_device.sh `-- ./h1250_ab.sh <rev> <part>`):
#   benchA1  order A container 1: 1B llama-bench default          (1 load)
#   benchA2  order A container 2: 1B llama-bench all              (1 load)
#   benchB1  order B container 1: 1B llama-bench all              (1 load)
#   benchB2  order B container 2: 1B llama-bench default          (1 load)
#   text     both arms x 3 greedy prompts, one container per arm  (6 loads)
#   census1b both arms traced (Q8_TRACE+OP_TRACE), -n 2, PASS_CACHE=0 (2 loads)
#   battery  full test-backend-ops, default then all              (0 loads)
#   kernels  .text md5 of the shipped Q4_0 bodies                 (0 loads)
#   m27      traced census `all` (PASS_CACHE=0, -n 8) then llama-bench `all`
#            (2 loads; the host has 14 GB and the 27B is 14.63 GiB)
#
# default arm = flagless: every inherited GGML_GAUDI_* is unset and the harness
# re-adds only the product env (KERNEL_PATH/REQUIRE_LUTS/LAUNCH/PASS_CACHE).
# all arm    = the literal "all" in-container (never through compose).
#
# Verdict (after the logs are fetched into run_logs/gaudi/device/; this driver
# only records, the gate decides):
#   D=run_logs/gaudi/device
#   bash docker-gaudi/ship_gate.sh --logs "$D" --prefix h1250 --baseline def \
#        --candidate all --rev <rev> --orders A:B --battery-prefix h1250_battery \
#        --bench-file "A=$D/h1250_bench_A1_def.<rev>.log,$D/h1250_bench_A2_all.<rev>.log" \
#        --bench-file "B=$D/h1250_bench_B2_def.<rev>.log,$D/h1250_bench_B1_all.<rev>.log" \
#        --cli-baseline "$D/h1250_text_def_p1.<rev>.log" \
#        --cli-candidate "$D/h1250_text_all_p1.<rev>.log"
#   Container pairing: each order is TWO one-arm containers (A1 def -> A2 all;
#   B1 all -> B2 def), so order A is the --bench-file pair (baseline log,
#   candidate log) and order B the reversed pair -- NOT the default per-container
#   A/B. Text: prompt 1 is the gate's pair (p2/p3 stay the driver's extra checks).
#   Recorded: SHIP at fd17540b94 (+4.23 / +4.41 % tg64, battery 1237/1237,
#   text identical).
set -u

WANT_REV="${1:-}"; PART="${2:-}"
[ -n "$WANT_REV" ] || { echo "usage: $0 <rev> benchA1|benchA2|benchB1|benchB2|text|census1b|battery|kernels|m27" >&2; exit 1; }
case "$PART" in benchA1|benchA2|benchB1|benchB2|text|census1b|battery|kernels|m27) ;; *) echo "bad part '$PART'" >&2; exit 2 ;; esac

[ -d /mnt/build_gaudi ] || { echo "h1250_ab: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null | tr -d '\r\n' || echo unknown)"
case "$REV" in "$WANT_REV"*) ;; *) echo "h1250_ab: build_rev.txt='$REV' != '$WANT_REV*' -- refusing (re-sync)" >&2; exit 1 ;; esac

OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1250_ab_${PART}.$REV.log"; : > "$LOG"
export LD_LIBRARY_PATH="/mnt/build_gaudi:${LD_LIBRARY_PATH:-}"

M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
M27=models/Qwen3.8-27B-q4.gguf
CLI_PROMPT="The capital of France is"
PROMPTS=("The capital of France is" "Once upon a time" "Write a haiku about the sea.")
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|completion STALLED|Device or resource busy|hlthunk_device_memory_alloc failed|spills to VLM|no usable device|segmentation|PAGE_FAULT|ggml_abort'

note() { echo "$@" | tee -a "$LOG"; }
load1() { awk '{print $1}' /proc/loadavg; }
stamp() { echo "host: load $(load1) (5m $(awk '{print $2}' /proc/loadavg) 15m $(awk '{print $3}' /proc/loadavg))  $(grep MemAvailable /proc/meminfo)"; }
wait_clean() { local i=0 max="${1:-24}" l; while [ "$i" -lt "$max" ]; do l=$(load1); awk "BEGIN{exit !($l < 1.0)}" && return 0; sleep 5; i=$((i+1)); done; return 1; }

lut_gate() {
    [ -f /mnt/build_gaudi/kernels/tpc_func_lut.bin ] && [ -f /mnt/build_gaudi/kernels/tpc_func_lut32.bin ] \
        || { echo "  !! LUT arena incomplete -- refusing a model load (h525)" >&2; exit 1; }
}
attest() {
    grep -aq '\[gaudi-device\] hlthunk launcher: card' "$1" || { echo "  !! NO ATTESTATION in $1" >&2; return 1; }
    grep -aq '\[gaudi-device\] MOCK launcher' "$1" && { echo "  !! MOCK in $1" >&2; return 1; }
    grep -am1 '\[gaudi-device\] hlthunk launcher: card' "$1" | sed 's/^/  /'
    return 0
}
fault_gate() {
    if grep -aqE "$FAULT_RE" "$1"; then echo "  !! FAULT in $1:" >&2; grep -aEm3 "$FAULT_RE" "$1" >&2; exit 1; fi
}

# unset every inherited GGML_GAUDI_* (the compose transport forwards them empty
# or not at all; an inherited non-empty value must not turn the default arm on)
UNSET_ARGS=()
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do UNSET_ARGS+=(-u "$_k"); done
UNSET_ARGS+=(-u GAUDI_SUBMIT)
BASE_ENV=(GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_REQUIRE_LUTS=1 \
          GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_REQUIRE_DEVICE=1)

RUN_ENV=()
arm_env() { # <def|all> [extra assignments...]
    RUN_ENV=("${UNSET_ARGS[@]}" "${BASE_ENV[@]}")
    [ "$1" = all ] && RUN_ENV+=(GGML_GAUDI_GEMV_BIAS_BLK128=all)
    shift; local e; for e in "$@"; do RUN_ENV+=("$e"); done
}
run_log() { local log=$1; shift; env "${RUN_ENV[@]}" "$@" > "$log" 2>&1; }

knob_view() {
    local v="${GGML_GAUDI_GEMV_BIAS_BLK128-<unset>}"
    note "  knob view at entry: GGML_GAUDI_GEMV_BIAS_BLK128=[$v] (default arm unsets all inherited GGML_GAUDI_*)"
    case "$v" in '<unset>'|'') ;; *) note "  note: transport delivered a non-empty value; the default arm still unsets it";; esac
}

bench_arm() { # <id> <def|all>
    local id=$1 mode=$2 log rc tg
    log="$OUT/h1250_bench_${id}_${mode}.$REV.log"
    arm_env "$mode"
    note "== bench $id $mode $(stamp)"
    run_log "$log" ./llama-bench -m "$M1" -n 64 -r 5 -ngl 99 -lm dio
    rc=$?
    note "  bench $id $mode rc=$rc log=$(basename "$log")"
    attest "$log" || exit 1; fault_gate "$log"
    tg=$(sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -a 'tg64' | grep -aoE '[0-9]+\.[0-9]+ ± [0-9]+\.[0-9]+' | tail -1)
    note "  tg64 = ${tg:-MISSING}"
    note "  $(sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -a '^build:' | head -1 | cut -c1-100)"
    [ -n "$tg" ] || { note "  !! no tg64 row"; exit 1; }
}

text_arm() { # <def|all>
    local mode=$1 i p log rc
    arm_env "$mode"
    for i in 1 2 3; do
        p="${PROMPTS[$((i-1))]}"
        log="$OUT/h1250_text_${mode}_p${i}.$REV.log"
        note "== text $mode p$i [$p] $(stamp)"
        run_log "$log" ./llama-cli -m "$M1" -c 512 -p "$p" -n 32 -ngl 99 --temp 0 -st
        rc=$?
        note "  text $mode p$i rc=$rc log=$(basename "$log")"
        attest "$log" || exit 1; fault_gate "$log"
        sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -aE '^\[ Prompt:' | tail -1 | sed 's/^/  /' | tee -a "$LOG"
    done
}

census1b_arm() { # <def|all>
    local mode=$1 log so se rc
    arm_env "$mode" GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1 GGML_GAUDI_PASS_CACHE=0
    log="$OUT/h1250_census1b_${mode}.$REV.log"
    so="$OUT/h1250_census1b_${mode}_stdout.$REV.log"
    se="$OUT/h1250_census1b_${mode}_stderr.$REV.log"
    note "== census1b $mode (-n 2, PASS_CACHE=0, Q8_TRACE+OP_TRACE) $(stamp)"
    env "${RUN_ENV[@]}" ./llama-cli -m "$M1" -c 512 -p "$CLI_PROMPT" -n 2 --ignore-eos \
        -ngl 99 --temp 0 -st -v > "$so" 2> "$se"
    rc=$?
    cat "$so" > "$log"; cat "$se" >> "$log"
    note "  census1b $mode rc=$rc stdout=$(stat -c %s "$so") B stderr=$(stat -c %s "$se") B"
    attest "$se" >/dev/null || exit 1; fault_gate "$se"; fault_gate "$so"
    for n in ggml_gemv_q4_0_blk128bias_xr ggml_gemv_q4_0_blk128shuf_xr ggml_gemv_q4_0_blk128shuf_xp \
             ggml_gemv_q4_0_blk128bias ggml_gemv_q4_0_blk128shuf ggml_gemv_q4_0_zp; do
        note "  trace $mode $n entry=$(grep -ac "launch trace: $n entry" "$se")"
    done
    note "  trace $mode [gaudi-op] lines=$(grep -ac '\[gaudi-op\]' "$se")"
}

battery_arm() { # <def|all>
    local mode=$1 log rc passed
    arm_env "$mode" GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1
    log="$OUT/h1250_battery_${mode}.$REV.log"
    note "== battery $mode (full, Q8_TRACE+OP_TRACE) $(stamp)"
    run_log "$log" ./test-backend-ops test -b GAUDI0
    rc=$?
    passed=$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$log" | tail -1)
    note "  battery $mode rc=$rc [$passed] backends=$(grep -aoE '[0-9]+/[0-9]+ backends passed' "$log" | tail -1)"
    attest "$log" || exit 1; fault_gate "$log"
    grep -aE 'tests passed|backends passed' "$log" | tail -2 | sed 's/^/  /' | tee -a "$LOG"
    if [ "$rc" -eq 0 ] && [ -n "$passed" ] && ! grep -aq 'Failing tests:' "$log"; then
        note "  battery $mode GREEN"
    else note "  !! battery $mode NOT green"; grep -aA12 'Failing tests:' "$log" | head -14 | sed 's/^/   /' | tee -a "$LOG"; exit 1; fi
}

kernels_part() {
    local n f out md5 vals
    note "== kernel .text md5 (objcopy -O binary --only-section=.text; rev=$REV)"
    for n in blk128bias_xr blk128shuf_xp blk128shuf_xr blk128shuf blk128shuf_rot blk128bias blk128half lanes_gu bias; do
        f="kernels/gemv_q4_0_${n}_gaudi2.o"
        if [ ! -f "$f" ]; then note "  $n MISSING ($f)"; continue; fi
        objcopy -O binary --only-section=.text "$f" /tmp/h1250_${n}.text 2>/dev/null || { note "  $n objcopy FAILED"; continue; }
        md5=$(md5sum /tmp/h1250_${n}.text | awk '{print $1}')
        note "  gemv_q4_0_${n} .text md5=$md5"
    done
}

m27_part() {
    local log so se rc tg bench
    # 1) traced census, `all`
    arm_env all GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1 GGML_GAUDI_PASS_CACHE=0
    log="$OUT/h1250_m27_census_all.$REV.log"
    so="$OUT/h1250_m27_census_all_stdout.$REV.log"; se="$OUT/h1250_m27_census_all_stderr.$REV.log"
    if wait_clean 24; then note "== m27 census all pre load=$(load1) $(stamp)"; else note "== m27 census all (host not quiet, load $(load1))"; fi
    env "${RUN_ENV[@]}" ./llama-cli -m "$M27" -c 512 -p "$CLI_PROMPT" -n 8 --ignore-eos \
        -ngl 99 --temp 0 -st -v > "$so" 2> "$se"
    rc=$?
    cat "$so" > "$log"; cat "$se" >> "$log"
    note "  m27 census all rc=$rc stdout=$(stat -c %s "$so") B stderr=$(stat -c %s "$se") B"
    attest "$se" >/dev/null || exit 1; fault_gate "$se"; fault_gate "$so"
    for n in ggml_gemv_q4_0_blk128shuf_xp ggml_gemv_q4_0_blk128bias_xr ggml_gemv_q4_0_blk128bias \
             ggml_gemv_q4_0_blk128shuf ggml_gemv_q4_0_zp; do
        note "  trace all $n entry=$(grep -ac "launch trace: $n entry" "$se")"
    done

    # 2) one 27B llama-bench, `all`
    arm_env all
    log="$OUT/h1250_bench_27B_all.$REV.log"
    if wait_clean 24; then note "== bench 27B all pre load=$(load1) $(stamp)"; else note "== bench 27B all (host not quiet, load $(load1))"; fi
    run_log "$log" ./llama-bench -m "$M27" -n 64 -r 5 -ngl 99 -lm dio
    rc=$?
    note "  bench 27B all rc=$rc log=$(basename "$log")"
    attest "$log" || exit 1; fault_gate "$log"
    tg=$(sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -a 'tg64' | grep -aoE '[0-9]+\.[0-9]+ ± [0-9]+\.[0-9]+' | tail -1)
    bench="$(sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -aE '^\| +[0-9]' | tail -2 | tr '\n' ' ')"
    note "  tg64 = ${tg:-MISSING}"
    note "  rows: $bench"
    [ -n "$tg" ] || { note "  !! no tg64 row"; exit 1; }
}

lut_gate
knob_view
case "$PART" in
    benchA1) bench_arm A1 def ;;
    benchA2) bench_arm A2 all ;;
    benchB1) bench_arm B1 all ;;
    benchB2) bench_arm B2 def ;;
    text)    text_arm def; text_arm all ;;
    census1b) census1b_arm def; census1b_arm all ;;
    battery) battery_arm def; battery_arm all ;;
    kernels) kernels_part ;;
    m27)     m27_part ;;
esac
note "[h1250_ab $PART] done"
