#!/bin/bash
# h1452 item 5 card driver -- flagless gate for the cutless default
# (batch_cut_ops_default = 0).  One arm per invocation, one process at a time.
#
# ARMS (GGML_GAUDI_BATCH_CUT_OPS):
#   flagless  unset -> the new default (cutless, 0)
#   old       =7    -> the previous default explicit (parse + A/B arm)
#
# MODES:
#   f8 <arm> <round>     F8 bench: -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm mmap -v
#   text <arm>           F8 greedy 64-token llama-cli text (stdout captured)
#   sd <arm>             F8 scheduler dump + census: -p 0 -n 4 -r 1, GGML_SCHED_DEBUG=2
#   q4 <arm> <round>     Qwen4 Q4 guard: -p 512 -n 256 -r 3 -ngl 99 -nkvo 0 -lm dio -v
#   b27 <arm> <round>    27B Q4 guard:   -p 512 -n 256 -r 3 -ngl 99 -lm dio -v (+ mem/swap)
#   b27text <arm>        27B greedy 64-token text (+ mem/swap)
#   b1 <arm> <round>     1B Q8_0 guard:  -p 32 -n 16 -r 2 -ngl 99 -nkvo 1 -lm dio -v
#   smoke                one short F8 bench on the flagless arm
#
# Timing arms never set CLAIM_TRACE, OP_TRACE, BATCH_TRACE or SCAL_PASS_TRACE;
# inherited GGML_GAUDI_* / GAUDI_* / GGML_SCHED_DEBUG are unset first.
# Regime: hlthunk, KERNEL_PATH=<tree>/kernels, REQUIRE_DEVICE=1, REQUIRE_LUTS=1,
# PASS_CACHE=1, SET_ROWS_STRIDED=1, WEIGHT_ON_DEVICE=1.
#
# Outputs under ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1452/.
set -u

MODE="${1:-}"
ARG2="${2:-}"
ARG3="${3:-}"
case "$MODE" in
    f8|f8all|text|sd|q4|b27|b27text|b1|q4b1|smoke) ;;
    *) echo "usage: $0 f8 <arm> <round> | f8all | text <arm> | sd <arm> | q4 <arm> <round> | b27 <arm> <round> | b27text <arm> | b1 <arm> <round> | q4b1 | smoke" >&2; exit 2 ;;
esac

TREE="${H1452_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1452_item5: tree missing: $TREE" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="2494dc57c0_cutless"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1452"
mkdir -p "$OUT" || exit 1

MODEL_A="$TREE/../models/h1409_qwen4_lossless_l0_39_f8_aligned.gguf"
[ -f "$MODEL_A" ] || MODEL_A=/mnt/models/h1409_qwen4_lossless_l0_39_f8_aligned.gguf
MODEL_Q4="$TREE/models/Qwen4-35B-A3B-q4.gguf"
MODEL_27B="$TREE/models/Qwen3.8-27B-q4.gguf"
MODEL_1B="$TREE/models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf"
PROMPT="The industrial revolution began in Great Britain during the eighteenth century with several important textile inventions"

ATTR_RE='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort'
STOP_RE='MOCK launcher|no usable device|ctx_init failed|REQUIRE_DEVICE: .*refus|error loading model|failed to load model'
ERR_RE='Compute error|op not supported|host map failed|error loading model|failed to load model|failed to run|GGML_ASSERT|llama-bench: error|prepared pass submission failed'
TMO="${H1452_TIMEOUT:-5400}"

for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin libscal.so libhl_logger.so build_rev.txt; do
    [ -f "$f" ] || { echo "h1452_item5: missing $f in $TREE -- refusing to run" >&2; exit 1; }
done
[ -x ./llama-bench ] || { echo "h1452_item5: missing ./llama-bench in $TREE" >&2; exit 1; }
[ -x ./llama-cli ] || { echo "h1452_item5: missing ./llama-cli in $TREE" >&2; exit 1; }
perf_n=$(grep -ao 'PERF_LOGGER' ./libggml-gaudi.so 2>/dev/null | wc -l | tr -d ' \r\n')
perf_n="${perf_n:-0}"
if [ "$perf_n" -ne 0 ]; then
    echo "h1452_item5: $TREE is a profiling tree (libggml-gaudi.so has PERF_LOGGER); gate needs the release tree" >&2
    exit 1
fi

UNSET_ARGS=(-u GGML_SCHED_DEBUG)
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\|GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    UNSET_ARGS+=(-u "$_k")
    unset "$_k"
done
BASE_ENV=(
    "LD_LIBRARY_PATH=${TREE}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "GGML_GAUDI_LAUNCH=hlthunk"
    "GGML_GAUDI_KERNEL_PATH=${TREE}/kernels"
    "GGML_GAUDI_REQUIRE_DEVICE=1"
    "GGML_GAUDI_REQUIRE_LUTS=1"
    "GGML_GAUDI_PASS_CACHE=1"
    "GGML_GAUDI_SET_ROWS_STRIDED=1"
    "GGML_GAUDI_WEIGHT_ON_DEVICE=1"
)

arm_ok() { case "$1" in flagless|old) return 0 ;; *) return 1 ;; esac; }
arm_knob_env() { # fills KNOB_ENV
    KNOB_ENV=()
    case "$1" in
        flagless) ;;
        old)      KNOB_ENV+=("GGML_GAUDI_BATCH_CUT_OPS=7") ;;
        *) echo "h1452_item5: bad arm '$1'" >&2; exit 2 ;;
    esac
}
expect_cut() { # <arm>: the expected value of GGML_GAUDI_BATCH_CUT_OPS in [gaudi-knobs]
    case "$1" in
        flagless) echo "(unset)" ;;
        old)      echo "7" ;;
    esac
}

RUN_RC=0
run_to_log() { # <log> <timeout> <cmd...>
    local log=$1 tmo=$2; shift 2
    local out rc
    out=$(timeout "$tmo" env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${GENV[@]}" "$@" </dev/null 2>&1); rc=$?
    printf '%s\n' "$out" >>"$log"
    unset out
    RUN_RC=$rc
}

kv() { # <name>: raw value from KNOBS, or (unset)
    local v
    v=$(printf '%s\n' "${KNOBS:-}" | grep -ao "$1=[^ ]*" | head -1)
    echo "${v:+$(echo "$v" | cut -d= -f2)}"
}

collect() { # <log> [outfile]; sets ATT MOCK FAULT STOP ERRH ALINE L10_LINE HITS CENSUS MULTI CLOSER KNOBS C_EVAL C_* and K_*
    local log=$1 out="${2:-}"
    ATT=$(grep -ac "$ATTR_RE" "$log" 2>/dev/null || true); ATT=${ATT:-0}
    MOCK=$(grep -ac 'MOCK launcher' "$log" 2>/dev/null || true); MOCK=${MOCK:-0}
    FAULT=$(grep -acE "$FAULT_RE" "$log" 2>/dev/null || true); FAULT=${FAULT:-0}
    STOP=$(grep -acE "$STOP_RE" "$log" 2>/dev/null || true); STOP=${STOP:-0}
    ERRH=$(grep -acE "$ERR_RE" "$log" 2>/dev/null || true); ERRH=${ERRH:-0}
    ALINE=$(grep -am1 "$ATTR_RE" "$log" 2>/dev/null | cut -c1-180)
    L10_LINE=$(grep -a 'L10 pass cache FINAL' "$log" 2>/dev/null | tail -1 | cut -c1-200)
    HITS=$(printf '%s\n' "$L10_LINE" | sed -nE 's/.*FINAL: ([0-9]+) hits.*/\1/p'); [ -n "$HITS" ] || HITS=0
    CENSUS=$(grep -a 'L10 census:' "$log" 2>/dev/null | tail -1 | cut -c1-300)
    MULTI=$(grep -a 'L10 multicache:' "$log" 2>/dev/null | tail -1 | cut -c1-200)
    CLOSER=$(grep -a '\[gaudi-batch-closer\]' "$log" 2>/dev/null | tail -1 | cut -c1-200)
    KNOBS=$(awk '
        /\[gaudi-knobs\]/ { rec = $0; on = 1; next }
        on {
            if ($0 ~ /^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+ / || $0 !~ /GGML_GAUDI_/) { on = 0; next }
            rec = rec $0
        }
        END { print rec }
    ' "$log" 2>/dev/null)
    K_CUT=$(kv GGML_GAUDI_BATCH_CUT_OPS); K_CUT=${K_CUT:-(unset)}
    K_PC=$(kv GGML_GAUDI_PASS_CACHE); K_PC=${K_PC:-(unset)}
    K_RN=$(kv GGML_GAUDI_ROUTER_NORM_EXACT); K_RN=${K_RN:-(unset)}
    K_CT=$(kv GGML_GAUDI_CLAIM_TRACE); K_CT=${K_CT:-(unset)}
    K_OT=$(kv GGML_GAUDI_OP_TRACE); K_OT=${K_OT:-(unset)}
    K_BT=$(kv GGML_GAUDI_BATCH_TRACE); K_BT=${K_BT:-(unset)}
    K_ST=$(kv GGML_GAUDI_SCAL_PASS_TRACE); K_ST=${K_ST:-(unset)}
    C_GRAPHS=$(printf '%s\n' "$CENSUS" | sed -nE 's/.*L10 census: ([0-9]+) graphs.*/\1/p'); [ -n "$C_GRAPHS" ] || C_GRAPHS=0
    C_CHUNKS=$(printf '%s\n' "$CENSUS" | sed -nE 's/.*submitted ([0-9]+) chunks.*/\1/p'); [ -n "$C_CHUNKS" ] || C_CHUNKS=0
    C_OPS=$(printf '%s\n' "$CENSUS" | sed -nE 's/.* ([0-9]+) ops over .*/\1/p'); [ -n "$C_OPS" ] || C_OPS=0
    C_FLUSHES=$(printf '%s\n' "$CENSUS" | sed -nE 's/.*ops over ([0-9]+) flushes.*/\1/p'); [ -n "$C_FLUSHES" ] || C_FLUSHES=0
    C_FILLS=$(printf '%s\n' "$CENSUS" | sed -nE 's/.*flushes, ([0-9]+) host fills.*/\1/p'); [ -n "$C_FILLS" ] || C_FILLS=0
    C_EVAL=$(grep -a 'eval time =' "$log" 2>/dev/null | tail -1 | sed -nE 's/.*\/ *([0-9]+) runs.*/\1/p')
    if [ -z "$C_EVAL" ] && [ -n "$out" ] && [ -f "$out" ]; then
        C_EVAL=$(grep -a 'eval time =' "$out" 2>/dev/null | tail -1 | sed -nE 's/.*\/ *([0-9]+) runs.*/\1/p')
    fi
    [ -n "$C_EVAL" ] || C_EVAL=0
}

knob_line() {
    echo "knobs: BATCH_CUT_OPS=$K_CUT ROUTER_NORM_EXACT=$K_RN PASS_CACHE=$K_PC CLAIM_TRACE=$K_CT OP_TRACE=$K_OT BATCH_TRACE=$K_BT SCAL_PASS_TRACE=$K_ST"
}
traces_off() {
    [ "$K_CT" = "(unset)" ] && [ "$K_OT" = "(unset)" ] && [ "$K_BT" = "(unset)" ] && [ "$K_ST" = "(unset)" ]
}

write_header() { # <log> <label> <model> <cmdstr> <aenv...>
    local log=$1 label=$2 model=$3 cmdstr=$4; shift 4
    {
        echo "=== h1452 item5 $label @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
        echo "binary_md5: $(md5sum ./llama-bench ./llama-cli ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
        echo "luts_md5: $(md5sum kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
        echo "lib_perf_logger_strings: $perf_n"
        echo "model: $model"
        echo "cmd: $cmdstr"
        local e
        for e in "$@"; do echo "  env $e"; done
        echo "--- BEGIN $label ---"
    } >"$log" 2>&1
}

print_verdict() { # <log> <label> <rc> <pass> <extra...>
    local log=$1 label=$2 rc=$3 pass=$4; shift 4
    {
        echo "--- END $label rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT"
        echo "  attest: count=$ATT first=${ALINE:-(none)}"
        echo "  mock: count=$MOCK"
        echo "  faults: count=$FAULT"
        echo "  stop: count=$STOP"
        echo "  errors: count=$ERRH"
        echo "  $(knob_line)"
        echo "  L10: ${L10_LINE:-(missing)} (hits=$HITS)"
        echo "  L10CEN: ${CENSUS:-(none)}"
        echo "  L10MULTI: ${MULTI:-(none)}"
        echo "  closer: ${CLOSER:-(none)}"
        local x
        for x in "$@"; do echo "  $x" | cut -c1-600; done
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
}

common_pass() { # <arm>; sets pass=1/0
    pass=1
    [ "$RUN_RC" = 0 ] || pass=0
    [ "$ATT" -gt 0 ] || pass=0
    [ "$MOCK" -eq 0 ] || pass=0
    [ "$FAULT" -eq 0 ] || pass=0
    [ "$STOP" -eq 0 ] || pass=0
    [ "$ERRH" -eq 0 ] || pass=0
    [ "$HITS" -gt 0 ] || pass=0
    [ -n "$L10_LINE" ] || pass=0
    [ -n "$KNOBS" ] || pass=0
    [ "$K_CUT" = "$(expect_cut "$1")" ] || pass=0
    [ "$K_PC" = "1" ] || pass=0
    traces_off || pass=0
}

numval() { # <row>: leading numeric value of the bench cell
    printf '%s\n' "$1" | sed -nE 's/^[^|]*\|[^|]*\|[^|]*\|[^|]*\|[^|]*\|[^|]*\|[^|]*\|[^|]*\| *([0-9.]+).*/\1/p'
}
bench_row() { # <log> <test>
    sed -E 's/\x1b\[[0-9;]*m//g' "$1" 2>/dev/null | tr -d '\r' | grep -aE "^\|.*\| *$2 *\|" | tail -1 | cut -c1-200
}

mem_state() { # describe host memory and swap counters
    echo "free -g:"
    if command -v free >/dev/null 2>&1; then free -g 2>&1 || true; else grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo 2>&1 || true; fi
    echo "pswp: $(grep -E '^(pswpin|pswpout)' /proc/vmstat 2>/dev/null | tr '\n' ' ')"
}

# ---------------------------------------------------------------- F8 bench
run_f8() { # <arm> <round> <logpath>
    local arm=$1 rnd=$2 log=$3 model="$MODEL_A" lm=mmap
    [ -f "$model" ] || { echo "h1452_item5: model missing: $model" >&2; exit 1; }
    arm_knob_env "$arm"
    GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
    local -a aenv=("${GENV[@]}")
    [ ! -e "$log" ] || { echo "h1452_item5: log exists, refusing to overwrite: $log" >&2; exit 1; }
    local cmdstr="./llama-bench -m $model -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm $lm -v  (arm=$arm round=$rnd)"
    write_header "$log" "f8_${arm}r${rnd}" "$model" "$cmdstr" "${aenv[@]}"
    run_to_log "$log" "$TMO" ./llama-bench -m "$model" -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm "$lm" -v
    collect "$log"
    local pp_r tg_r pp tg
    pp_r=$(bench_row "$log" pp512)
    tg_r=$(bench_row "$log" tg128)
    pp=$(numval "$pp_r")
    tg=$(numval "$tg_r")
    [ -n "$pp" ] || pass=0
    [ -n "$tg" ] || pass=0
    common_pass "$arm"
    print_verdict "$log" "f8_${arm}r${rnd}" "$RUN_RC" "$pass" \
        "bench pp512: ${pp_r:-(none)}" \
        "bench tg128: ${tg_r:-(none)}" \
        "pp512=${pp:-(none)} tg128=${tg:-(none)} eval_runs=${C_EVAL}" \
        "census: graphs=$C_GRAPHS chunks=$C_CHUNKS ops=$C_OPS flushes=$C_FLUSHES host_fills=$C_FILLS"
    return $([ "$pass" = 1 ] && echo 0 || echo 1)
}

# ---------------------------------------------------------------- text / det
ids_of() { # <log>
    sed -E 's/\x1b\[[0-9;]*[A-Za-z]//g; s/\r$//' "$1" 2>/dev/null \
        | grep -aoE 'next token: +[0-9]+' | sed -E 's/.*: +//' | tr '\n' ' ' | sed 's/ $//'
}
run_cli_arm() { # <arm> <logpath> <ntok> <label> <model> <lm> [with_mem]
    local arm=$1 log=$2 ntok=$3 label=$4 model=$5 lm=$6 with_mem="${7:-0}"
    [ -f "$model" ] || { echo "h1452_item5: model missing: $model" >&2; exit 1; }
    arm_knob_env "$arm"
    GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
    local -a aenv=("${GENV[@]}")
    [ ! -e "$log" ] || { echo "h1452_item5: log exists, refusing to overwrite: $log" >&2; exit 1; }
    local stdoutf="${log%.log}.stdout.txt" errf="${log%.log}.stderr.tmp" memf="${log%.log}.mem.txt"
    local cmdstr="./llama-cli -m $model -c 512 -p \"$PROMPT\" -n $ntok --temp 0 -ngl 99 -lm $lm -st -v  (arm=$arm)"
    write_header "$log" "$label" "$model" "$cmdstr" "${aenv[@]}"
    if [ "$with_mem" = 1 ]; then
        { echo "--- mem before $(date -u +%FT%TZ) ---"; mem_state; } >>"$log"
        (
            while :; do
                printf '%s pswpin=%s pswpout=%s memavail_kb=%s\n' "$(date +%s)" \
                    "$(awk '/^pswpin/{print $2}' /proc/vmstat 2>/dev/null)" \
                    "$(awk '/^pswpout/{print $2}' /proc/vmstat 2>/dev/null)" \
                    "$(awk '/^MemAvailable:/{print $2}' /proc/meminfo 2>/dev/null)"
                sleep 1
            done
        ) >"$memf" 2>&1 &
        local _sp=$!
        timeout "$TMO" env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${GENV[@]}" ./llama-cli -m "$model" -c 512 -p "$PROMPT" -n "$ntok" --temp 0 -ngl 99 -lm "$lm" -st -v </dev/null >"$stdoutf" 2>"$errf"
        RUN_RC=$?
        kill "$_sp" 2>/dev/null; wait "$_sp" 2>/dev/null
        { echo "--- mem after $(date -u +%FT%TZ) ---"; mem_state; } >>"$log"
    else
        timeout "$TMO" env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${GENV[@]}" ./llama-cli -m "$model" -c 512 -p "$PROMPT" -n "$ntok" --temp 0 -ngl 99 -lm "$lm" -st -v </dev/null >"$stdoutf" 2>"$errf"
        RUN_RC=$?
    fi
    cat "$errf" >>"$log" 2>/dev/null || true
    rm -f "$errf"
    collect "$log" "$stdoutf"
    local perf_line ids n_ids ids_sha text_bytes text_sha
    perf_line=$(grep -aF "[ Prompt:" "$log" 2>/dev/null | tail -1 | cut -c1-160)
    ids=$(ids_of "$log"); n_ids=$(printf '%s\n' "$ids" | wc -w | tr -d ' ')
    ids_sha=$(printf '%s\n' "$ids" | sha256sum | cut -c1-16)
    text_bytes=$(wc -c <"$stdoutf" 2>/dev/null | tr -d ' '); text_bytes=${text_bytes:-0}
    text_sha=$(sha256sum "$stdoutf" 2>/dev/null | cut -c1-16)
    [ -n "$perf_line" ] || pass=0
    [ "$n_ids" = "$ntok" ] || pass=0
    [ "$text_bytes" -gt 0 ] || pass=0
    common_pass "$arm"
    print_verdict "$log" "$label" "$RUN_RC" "$pass" \
        "perf_line: ${perf_line:-(none)}" \
        "next_token_ids: n=$n_ids sha=$ids_sha ids=$ids" \
        "stdout_text: bytes=$text_bytes sha=$text_sha file=$stdoutf"
    return $([ "$pass" = 1 ] && echo 0 || echo 1)
}

# ---------------------------------------------------------------- scheduler dump
run_sd() { # <arm> <logpath>
    local arm=$1 log=$2 model="$MODEL_A" lm=mmap
    arm_knob_env "$arm"
    GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"} "GGML_SCHED_DEBUG=2")
    local -a aenv=("${GENV[@]}")
    [ ! -e "$log" ] || { echo "h1452_item5: log exists, refusing to overwrite: $log" >&2; exit 1; }
    local cmdstr="./llama-bench -m $model -p 0 -n 4 -r 1 -ngl 99 -nkvo 0 -lm $lm -v  (env GGML_SCHED_DEBUG=2, arm=$arm)"
    write_header "$log" "sd_${arm}" "$model" "$cmdstr" "${aenv[@]}"
    run_to_log "$log" "$TMO" ./llama-bench -m "$model" -p 0 -n 4 -r 1 -ngl 99 -nkvo 0 -lm "$lm" -v
    collect "$log"
    local sd blocks splits cpu gaudi
    sd=$(python3 -I - "$log" <<'PY'
import re, sys, collections
t = open(sys.argv[1], encoding="utf-8", errors="replace").read()
tok = re.compile(r'## SPLIT #(\d+): (\w+) # (\d+) inputs')
graphs = []; cur = None
for m in tok.finditer(t):
    if m.group(1) == '0':
        cur = []; graphs.append(cur)
    if cur is not None:
        cur.append(m.group(2))
if not graphs:
    print('blocks=0 splits=0 cpu=0 gaudi=0')
else:
    last = graphs[-1]; c = collections.Counter(last)
    print(f'blocks={len(graphs)} splits={len(last)} cpu={c.get("CPU",0)} gaudi={c.get("GAUDI",0)}')
PY
)
    blocks=$(printf '%s\n' "$sd" | sed -nE 's/.*blocks=([0-9]+).*/\1/p')
    splits=$(printf '%s\n' "$sd" | sed -nE 's/.*splits=([0-9]+).*/\1/p')
    cpu=$(printf '%s\n' "$sd" | sed -nE 's/.*cpu=([0-9]+).*/\1/p')
    gaudi=$(printf '%s\n' "$sd" | sed -nE 's/.*gaudi=([0-9]+).*/\1/p')
    [ -n "$blocks" ] || blocks=0; [ -n "$splits" ] || splits=0; [ -n "$cpu" ] || cpu=0; [ -n "$gaudi" ] || gaudi=0
    local pmatch=MISS
    if [ "$blocks" -gt 0 ] && [ "$splits" = 1054 ] && [ "$cpu" = 527 ] && [ "$gaudi" = 527 ]; then pmatch=MATCH; else pass=0; fi
    common_pass "$arm"
    print_verdict "$log" "sd_${arm}" "$RUN_RC" "$pass" \
        "sched_debug: blocks=$blocks last_splits=$splits cpu=$cpu gaudi=$gaudi prediction 1054=527/527: $pmatch" \
        "census: graphs=$C_GRAPHS chunks=$C_CHUNKS ops=$C_OPS flushes=$C_FLUSHES host_fills=$C_FILLS eval_runs=$C_EVAL" \
        "per_token_flush_sd: $(awk -v f="$C_FLUSHES" -v n="$C_EVAL" 'BEGIN{if(n>0)printf "%.2f", f/n; else print "NA"}')"
    return $([ "$pass" = 1 ] && echo 0 || echo 1)
}

# ---------------------------------------------------------------- guards
run_guard_bench() { # <kind q4|b1> <arm> <r> <logpath>
    local kind=$1 arm=$2 r=$3 log=$4 model lm ppname tgname extra
    if [ "$kind" = q4 ]; then
        model="$MODEL_Q4"; lm=dio; ppname=pp512; tgname=tg256; extra="-nkvo 0"
    else
        model="$MODEL_1B"; lm=dio; ppname=pp32; tgname=tg16; extra="-nkvo 1"
    fi
    [ -f "$model" ] || { echo "h1452_item5: model missing: $model" >&2; exit 1; }
    arm_knob_env "$arm"
    GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
    local -a aenv=("${GENV[@]}")
    [ ! -e "$log" ] || { echo "h1452_item5: log exists, refusing to overwrite: $log" >&2; exit 1; }
    local cmdstr
    if [ "$kind" = q4 ]; then
        cmdstr="./llama-bench -m $model -p 512 -n 256 -r 3 -ngl 99 -nkvo 0 -lm $lm -v  (arm=$arm round=$r)"
    else
        cmdstr="./llama-bench -m $model -p 32 -n 16 -r 2 -ngl 99 -nkvo 1 -lm $lm -v  (arm=$arm round=$r)"
    fi
    write_header "$log" "${kind}_${arm}r${r}" "$model" "$cmdstr" "${aenv[@]}"
    if [ "$kind" = q4 ]; then
        run_to_log "$log" "$TMO" ./llama-bench -m "$model" -p 512 -n 256 -r 3 -ngl 99 -nkvo 0 -lm "$lm" -v
    else
        run_to_log "$log" "$TMO" ./llama-bench -m "$model" -p 32 -n 16 -r 2 -ngl 99 -nkvo 1 -lm "$lm" -v
    fi
    collect "$log"
    local pp_r tg_r pp tg
    pp_r=$(bench_row "$log" "$ppname")
    tg_r=$(bench_row "$log" "$tgname")
    pp=$(numval "$pp_r")
    tg=$(numval "$tg_r")
    [ -n "$pp" ] || pass=0
    [ -n "$tg" ] || pass=0
    common_pass "$arm"
    print_verdict "$log" "${kind}_${arm}r${r}" "$RUN_RC" "$pass" \
        "bench $ppname: ${pp_r:-(none)}" \
        "bench $tgname: ${tg_r:-(none)}" \
        "$ppname=${pp:-(none)} $tgname=${tg:-(none)} eval_runs=${C_EVAL}" \
        "census: graphs=$C_GRAPHS chunks=$C_CHUNKS ops=$C_OPS flushes=$C_FLUSHES host_fills=$C_FILLS"
    return $([ "$pass" = 1 ] && echo 0 || echo 1)
}

run_b27() { # <arm> <r> <logpath>
    local arm=$1 r=$2 log=$3 model="$MODEL_27B" lm=dio
    [ -f "$model" ] || { echo "h1452_item5: model missing: $model" >&2; exit 1; }
    arm_knob_env "$arm"
    GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
    local -a aenv=("${GENV[@]}")
    [ ! -e "$log" ] || { echo "h1452_item5: log exists, refusing to overwrite: $log" >&2; exit 1; }
    local memf="${log%.log}.mem.txt"
    local cmdstr="./llama-bench -m $model -p 512 -n 256 -r 3 -ngl 99 -lm $lm -v  (arm=$arm round=$r)"
    write_header "$log" "b27_${arm}r${r}" "$model" "$cmdstr" "${aenv[@]}"
    { echo "--- mem before $(date -u +%FT%TZ) ---"; mem_state; } >>"$log"
    (
        while :; do
            printf '%s pswpin=%s pswpout=%s memavail_kb=%s\n' "$(date +%s)" \
                "$(awk '/^pswpin/{print $2}' /proc/vmstat 2>/dev/null)" \
                "$(awk '/^pswpout/{print $2}' /proc/vmstat 2>/dev/null)" \
                "$(awk '/^MemAvailable:/{print $2}' /proc/meminfo 2>/dev/null)"
            sleep 1
        done
    ) >"$memf" 2>&1 &
    local _sp=$!
    run_to_log "$log" "$TMO" ./llama-bench -m "$model" -p 512 -n 256 -r 3 -ngl 99 -lm "$lm" -v
    kill "$_sp" 2>/dev/null; wait "$_sp" 2>/dev/null
    { echo "--- mem after $(date -u +%FT%TZ) ---"; mem_state; } >>"$log"
    collect "$log"
    local pp_r tg_r pp tg
    pp_r=$(bench_row "$log" pp512)
    tg_r=$(bench_row "$log" tg256)
    pp=$(numval "$pp_r")
    tg=$(numval "$tg_r")
    [ -n "$pp" ] || pass=0
    [ -n "$tg" ] || pass=0
    common_pass "$arm"
    print_verdict "$log" "b27_${arm}r${r}" "$RUN_RC" "$pass" \
        "bench pp512: ${pp_r:-(none)}" \
        "bench tg256: ${tg_r:-(none)}" \
        "pp512=${pp:-(none)} tg256=${tg:-(none)} eval_runs=${C_EVAL}" \
        "mem_file: $memf" \
        "census: graphs=$C_GRAPHS chunks=$C_CHUNKS ops=$C_OPS flushes=$C_FLUSHES host_fills=$C_FILLS"
    return $([ "$pass" = 1 ] && echo 0 || echo 1)
}

run_smoke() {
    local arm=flagless log="$OUT/h1452_item5_smoke.${REV}.log" model="$MODEL_A" lm=mmap
    arm_knob_env "$arm"
    GENV=("${BASE_ENV[@]}")
    local -a aenv=("${GENV[@]}")
    [ ! -e "$log" ] || log="$OUT/h1452_item5_smoke.${REV}.$(date +%s).log"
    write_header "$log" "smoke" "$model" "./llama-bench -m $model -p 0 -n 4 -r 1 -ngl 99 -nkvo 0 -lm mmap -v" "${aenv[@]}"
    run_to_log "$log" "$TMO" ./llama-bench -m "$model" -p 0 -n 4 -r 1 -ngl 99 -nkvo 0 -lm "$lm" -v
    collect "$log"
    common_pass "$arm"
    print_verdict "$log" "smoke" "$RUN_RC" "$pass" \
        "census: graphs=$C_GRAPHS chunks=$C_CHUNKS ops=$C_OPS flushes=$C_FLUSHES host_fills=$C_FILLS eval_runs=$C_EVAL" \
        "per_token_flush_sd: $(awk -v f="$C_FLUSHES" -v n="$C_EVAL" 'BEGIN{if(n>0)printf "%.2f", f/n; else print "NA"}')"
    return $([ "$pass" = 1 ] && echo 0 || echo 1)
}

case "$MODE" in
    smoke)
        run_smoke || exit 1
        echo "h1452 item5 smoke: PASS"
        ;;
    f8)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        case "$ARG3" in 1|2|3|4|5|6|7|8) ;; *) echo "usage: $0 f8 <arm> <1..8>" >&2; exit 2 ;; esac
        run_f8 "$ARG2" "$ARG3" "$OUT/h1452_item5_f8_${ARG2}r${ARG3}.${REV}.log" || exit 1
        echo "f8 $ARG2 r$ARG3: PASS"
        ;;
    f8all)
        F8FAIL=0
        for R in 1 2 3 4 5 6 7 8; do
            if [ $((R % 2)) = 1 ]; then ARMS=(flagless old); else ARMS=(old flagless); fi
            echo "=== f8 round $R: ${ARMS[*]} $(date -u +%FT%TZ) ==="
            for A in "${ARMS[@]}"; do
                L="$OUT/h1452_item5_f8_${A}r${R}.${REV}.log"
                if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP f8 $A r$R (already PASS)"; continue; fi
                echo "--- f8 arm $A round $R $(date -u +%FT%TZ) ---"
                if ! run_f8 "$A" "$R" "$L"; then echo "F8 round $R arm $A FAIL"; F8FAIL=1; fi
            done
        done
        [ "$F8FAIL" = 0 ] && echo "f8all: PASS" || { echo "f8all: FAIL"; exit 1; }
        ;;
    text)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        run_cli_arm "$ARG2" "$OUT/h1452_item5_text_${ARG2}.${REV}.log" 64 "text_${ARG2}" "$MODEL_A" mmap || exit 1
        echo "text $ARG2: PASS"
        ;;
    sd)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        run_sd "$ARG2" "$OUT/h1452_item5_sd_${ARG2}.${REV}.log" || exit 1
        echo "sd $ARG2: PASS"
        ;;
    q4)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        case "$ARG3" in 1|2) ;; *) echo "usage: $0 q4 <arm> <1|2>" >&2; exit 2 ;; esac
        run_guard_bench q4 "$ARG2" "$ARG3" "$OUT/h1452_item5_q4_${ARG2}r${ARG3}.${REV}.log" || exit 1
        echo "q4 $ARG2 r$ARG3: PASS"
        ;;
    b27)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        case "$ARG3" in 1|2) ;; *) echo "usage: $0 b27 <arm> <1|2>" >&2; exit 2 ;; esac
        run_b27 "$ARG2" "$ARG3" "$OUT/h1452_item5_b27_${ARG2}r${ARG3}.${REV}.log" || exit 1
        echo "b27 $ARG2 r$ARG3: PASS"
        ;;
    b27text)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        run_cli_arm "$ARG2" "$OUT/h1452_item5_b27text_${ARG2}.${REV}.log" 64 "b27text_${ARG2}" "$MODEL_27B" dio 1 || exit 1
        echo "b27text $ARG2: PASS"
        ;;
    b1)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        case "$ARG3" in 1|2) ;; *) echo "usage: $0 b1 <arm> <1|2>" >&2; exit 2 ;; esac
        run_guard_bench b1 "$ARG2" "$ARG3" "$OUT/h1452_item5_b1_${ARG2}r${ARG3}.${REV}.log" || exit 1
        echo "b1 $ARG2 r$ARG3: PASS"
        ;;
    q4b1)
        QFAIL=0
        for KIND in q4 b1; do
            for R in 1 2; do
                if [ $((R % 2)) = 1 ]; then ARMS=(flagless old); else ARMS=(old flagless); fi
                echo "=== $KIND round $R: ${ARMS[*]} $(date -u +%FT%TZ) ==="
                for A in "${ARMS[@]}"; do
                    L="$OUT/h1452_item5_${KIND}_${A}r${R}.${REV}.log"
                    if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP $KIND $A r$R (already PASS)"; continue; fi
                    echo "--- $KIND arm $A round $R $(date -u +%FT%TZ) ---"
                    if ! run_guard_bench "$KIND" "$A" "$R" "$L"; then echo "$KIND round $R arm $A FAIL"; QFAIL=1; fi
                done
            done
        done
        [ "$QFAIL" = 0 ] && echo "q4b1: PASS" || { echo "q4b1: FAIL"; exit 1; }
        ;;
esac
