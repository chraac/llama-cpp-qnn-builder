#!/bin/bash
# h1273 -- the q8_0 C body's 1B Q8_0 token A/B + the 52 B SLM spill row.
# Binary of dev fa81c5bd9a (tree label d6895a1a22); NO build, NO sync.
# Candidate = GGML_GAUDI_Q8_KERNEL=ggml_gemv_q8_0_lanes_c; baseline = flagless.
#
# One part per container (one model load). Parts:
#   benchA1 benchA2 benchB1 benchB2   order A = def,c ; order B = c,def
#   textdef textc                     greedy text, 1 load each
#   censusdef censusc                 traced -n 2 (Q8_TRACE+OP_TRACE, PASS_CACHE=0)
#   battery                           test-backend-ops test -b GAUDI0, both arms (0 loads)
#   kernels                           .text md5 + VRF/VLM of both q8 objects (0 loads)
set -u
WANT_REV="${1:-}"; PART="${2:-}"
[ -n "$WANT_REV" ] || { echo "usage: $0 <rev> benchA1|benchA2|benchB1|benchB2|textdef|textc|censusdef|censusc|battery|kernels" >&2; exit 1; }
case "$PART" in benchA1|benchA2|benchB1|benchB2|textdef|textc|censusdef|censusc|battery|kernels) ;; *) echo "bad part '$PART'" >&2; exit 2 ;; esac

[ -d /mnt/build_gaudi ] || { echo "h1273_probe: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null | tr -d '\r\n' || echo unknown)"
case "$REV" in "$WANT_REV"*) ;; *) echo "h1273_probe: build_rev.txt='$REV' != '$WANT_REV*' -- refusing" >&2; exit 1 ;; esac

OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1273_probe_${PART}.$REV.log"; : > "$LOG"
export LD_LIBRARY_PATH="/mnt/build_gaudi:${LD_LIBRARY_PATH:-}"

M=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
PROMPT="The capital of France is"
CENSUS_PROMPT="France"
K_C=ggml_gemv_q8_0_lanes_c
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|completion STALLED|Device or resource busy|hlthunk_device_memory_alloc failed|spills to VLM|no usable device|segmentation|PAGE_FAULT|ggml_abort|kernel ELF not found'

note() { echo "$@" | tee -a "$LOG"; }
load1() { awk '{print $1}' /proc/loadavg; }
stamp() { echo "host: load $(load1) (5m $(awk '{print $2}' /proc/loadavg) 15m $(awk '{print $3}' /proc/loadavg))  $(grep MemAvailable /proc/meminfo)"; }
wait_clean() { local i=0 max="${1:-24}" l; while [ "$i" -lt "$max" ]; do l=$(load1); awk "BEGIN{exit !($l < 1.0)}" && return 0; sleep 5; i=$((i+1)); done; return 1; }
lut_gate() { [ -f /mnt/build_gaudi/kernels/tpc_func_lut.bin ] && [ -f /mnt/build_gaudi/kernels/tpc_func_lut32.bin ] || { echo "  !! LUT arena incomplete" >&2; exit 1; }; }
attest() { grep -aq '\[gaudi-device\] hlthunk launcher: card' "$1" || { echo "  !! NO ATTESTATION in $1" >&2; return 1; }; grep -aq '\[gaudi-device\] MOCK launcher' "$1" && { echo "  !! MOCK in $1" >&2; return 1; }; grep -am1 '\[gaudi-device\] hlthunk launcher: card' "$1" | sed 's/^/  /'; return 0; }
fault_gate() { if grep -aqE "$FAULT_RE" "$1"; then echo "  !! FAULT in $1:" >&2; grep -aEm3 "$FAULT_RE" "$1" >&2; exit 1; fi; }

# flagless: remove every inherited GGML_GAUDI_* (compose assigns some empty)
UNSET_ARGS=()
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do UNSET_ARGS+=(-u "$_k"); done
UNSET_ARGS+=(-u GAUDI_SUBMIT)
BASE_ENV=(GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_REQUIRE_LUTS=1 \
          GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_REQUIRE_DEVICE=1)
RUN_ENV=()
arm_env() { RUN_ENV=("${UNSET_ARGS[@]}" "${BASE_ENV[@]}"); [ "$1" = c ] && RUN_ENV+=("GGML_GAUDI_Q8_KERNEL=$K_C"); shift; local e; for e in "$@"; do RUN_ENV+=("$e"); done; }
run_log() { local log=$1; shift; env "${RUN_ENV[@]}" "$@" > "$log" 2>&1; }

knob_view() { note "  knob view at entry: GGML_GAUDI_Q8_KERNEL=[${GGML_GAUDI_Q8_KERNEL-<unset>}] (arms unset all inherited GGML_GAUDI_*)"; }

bench_arm() { # <id> <def|c>
    local id=$1 mode=$2 log rc tg pp
    log="$OUT/h1273_bench_${id}_${mode}.$REV.log"
    arm_env "$mode"
    if wait_clean 24; then note "== bench $id $mode pre load=$(load1) $(stamp)"; else note "== bench $id $mode (host not quiet, load $(load1))"; fi
    run_log "$log" ./llama-bench -m "$M" -p 512 -n 64 -r 5 -ngl 99 -lm dio
    rc=$?
    note "  bench $id $mode rc=$rc log=$(basename "$log")"
    attest "$log" || exit 1; fault_gate "$log"
    tg=$(sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -a 'tg64' | grep -aoE '[0-9]+\.[0-9]+ ± [0-9]+\.[0-9]+' | tail -1)
    pp=$(sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -a 'pp512' | grep -aoE '[0-9]+\.[0-9]+ ± [0-9]+\.[0-9]+' | tail -1)
    note "  tg64 = ${tg:-MISSING}   pp512 = ${pp:-MISSING}"
    note "  $(sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -a '^build:' | head -1 | cut -c1-100)"
    [ -n "$tg" ] || { note "  !! no tg64 row"; exit 1; }
}

text_arm() { # <def|c>
    local mode=$1 log so se rc
    log="$OUT/h1273_text_${mode}.$REV.log"
    so="$OUT/h1273_text_${mode}_stdout.$REV.log"; se="$OUT/h1273_text_${mode}_stderr.$REV.log"
    arm_env "$mode"
    note "== text $mode [$PROMPT] -n 64 --ignore-eos $(stamp)"
    env "${RUN_ENV[@]}" ./llama-cli -m "$M" -c 512 -p "$PROMPT" -n 64 --ignore-eos -ngl 99 --temp 0 -st -v > "$so" 2> "$se"
    rc=$?
    cat "$se" "$so" > "$log"
    note "  text $mode rc=$rc log=$(basename "$log") stdout=$(stat -c %s "$so") B stderr=$(stat -c %s "$se") B"
    attest "$se" >/dev/null || exit 1; fault_gate "$se"; fault_gate "$so"
    note "  text $mode sha/chars:"
    python3 -I h1273_tools/cli_text_diff.py "$log" "$log" --show 2>&1 | head -2 | sed 's/^/    /' | tee -a "$LOG"
}

census_arm() { # <def|c>
    local mode=$1 log so se rc
    arm_env "$mode" GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1 GGML_GAUDI_PASS_CACHE=0
    log="$OUT/h1273_census_${mode}.$REV.log"
    so="$OUT/h1273_census_${mode}_stdout.$REV.log"; se="$OUT/h1273_census_${mode}_stderr.$REV.log"
    note "== census $mode (-n 2, PASS_CACHE=0, Q8_TRACE+OP_TRACE) $(stamp)"
    env "${RUN_ENV[@]}" ./llama-cli -m "$M" -c 512 -p "$CENSUS_PROMPT" -n 2 --ignore-eos -ngl 99 --temp 0 -st -v > "$so" 2> "$se"
    rc=$?
    cat "$so" > "$log"; cat "$se" >> "$log"
    note "  census $mode rc=$rc stdout=$(stat -c %s "$so") B stderr=$(stat -c %s "$se") B"
    attest "$se" >/dev/null || exit 1; fault_gate "$se"; fault_gate "$so"
    local n
    for n in ggml_gemv_q8_0_lanes_c ggml_gemv_q8_0_lanes ggml_gemv_q8_0_lanes_bc \
             ggml_gemv_q8_0_lanes_gu ggml_gemv_q8_0_lanes_gu_hoist \
             ggml_gemv_q8_0_lanes_splitk4 ggml_gemv_q8_0_lanes_splitk4_tok2_adiet \
             ggml_gemv_q8_0_lanes_tok4; do
        note "  q8 launch trace $mode $n entry=$(grep -ac "launch trace: $n entry" "$se")"
    done
    # per-n_tok split for the two bodies that matter (n_tok = the MUL_MAT N)
    awk '
        /\[gaudi-op\] MUL_MAT / { if (match($0, / ne [0-9]+ [0-9]+/)) { sv=substr($0, RSTART+4, RLENGTH-4); split(sv,a," "); tok=a[2] } }
        /launch trace: ggml_gemv_q8_0_lanes_c entry/ { c[tok]++ }
        /launch trace: ggml_gemv_q8_0_lanes entry/   { s[tok]++ }
        /launch trace: ggml_gemv_q8_0_lanes_bc entry/ { bc[tok]++ }
        /launch trace: ggml_gemv_q8_0_lanes_gu entry/ { gu[tok]++ }
        /launch trace: ggml_gemv_q8_0_lanes_gu_hoist entry/ { gh[tok]++ }
        END {
            for (t in c)  printf "    q8 C body   at n_tok=%-4s : %d\n", t, c[t]
            for (t in s)  printf "    q8 _lanes   at n_tok=%-4s : %d\n", t, s[t]
            for (t in bc) printf "    q8 _bc      at n_tok=%-4s : %d\n", t, bc[t]
            for (t in gu) printf "    q8 _gu      at n_tok=%-4s : %d\n", t, gu[t]
            for (t in gh) printf "    q8 _gu_hoist at n_tok=%-4s : %d\n", t, gh[t]
        }
    ' "$se" | sort | sed 's/^/  /' | tee -a "$LOG"
}

battery_arm() { # <def|c>
    local mode=$1 log rc passed
    arm_env "$mode"
    log="$OUT/h1273_battery_${mode}.$REV.log"
    note "== battery $mode (full) $(stamp)"
    run_log "$log" ./test-backend-ops test -b GAUDI0
    rc=$?
    passed=$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$log" | tail -1)
    note "  battery $mode rc=$rc [$passed] backends=$(grep -aoE '[0-9]+/[0-9]+ backends passed' "$log" | tail -1)"
    attest "$log" || exit 1; fault_gate "$log"
    grep -aE 'tests passed|backends passed' "$log" | tail -2 | sed 's/^/  /' | tee -a "$LOG"
    if [ "$rc" -eq 0 ] && [ -n "$passed" ] && ! grep -aq 'Failing tests:' "$log"; then note "  battery $mode GREEN"
    else note "  !! battery $mode NOT green"; grep -aA12 'Failing tests:' "$log" | head -14 | sed 's/^/   /' | tee -a "$LOG"; exit 1; fi
}

kernels_part() {
    local n f out md5
    note "== kernel .text md5 (objcopy -O binary --only-section=.text; rev=$REV)"
    for n in gemv_q8_0_lanes_c gemv_q8_0_lanes; do
        f="kernels/${n}_gaudi2.o"
        [ -f "$f" ] || { note "  $n MISSING ($f)"; exit 1; }
        objcopy -O binary --only-section=.text "$f" /tmp/h1273_${n}.text 2>/dev/null || { note "  $n objcopy FAILED"; exit 1; }
        md5=$(md5sum /tmp/h1273_${n}.text | awk '{print $1}')
        note "  ${n} .text md5=$md5 object md5=$(md5sum "$f" | awk '{print $1}')"
        [ -f "kernels/${n}_gaudi2.spill.txt" ] && grep -aE 'VLM used|VRF registers|Spill SLM|spill' "kernels/${n}_gaudi2.spill.txt" | sed "s/^/    $n /" | tee -a "$LOG"
    done
}

lut_gate
knob_view
case "$PART" in
    benchA1) bench_arm A1 def ;;
    benchA2) bench_arm A2 c ;;
    benchB1) bench_arm B1 c ;;
    benchB2) bench_arm B2 def ;;
    textdef) text_arm def ;;
    textc)   text_arm c ;;
    censusdef) census_arm def ;;
    censusc)   census_arm c ;;
    battery) battery_arm def; battery_arm c ;;
    kernels) kernels_part ;;
esac
note "[h1273_probe $PART] done"
