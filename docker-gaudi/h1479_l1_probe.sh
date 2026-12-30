#!/bin/bash
# h1479 L1 bar-3 opt-in A/B driver (runs INSIDE the device container, ONE arm
# per invocation, ONE process/arm, from /mnt/build_gaudi).
#
#   h1479_l1_probe.sh smoke
#   h1479_l1_probe.sh q4     <on|off> <round>   llama-bench 35B Q4   tg256
#   h1479_l1_probe.sh mixed  <on|off> <round>   llama-bench mixed F8/Q8 tg128
#   h1479_l1_probe.sh textq4 <on|off>           greedy text, 35B Q4
#   h1479_l1_probe.sh textmixed <on|off>        greedy text, mixed F8/Q8
#
# Arms (knob GGML_GAUDI_MOE_SLOT_XP is set HERE, inside the container, never on
# the run_device command line; every inherited GGML_GAUDI_*/GAUDI_* knob is
# cleared first):
#   on  : GGML_GAUDI_MOE_SLOT_XP=1
#   off : GGML_GAUDI_MOE_SLOT_XP unset (the shipped default before any flip)
#
# Recipes (same as the h1458 gates):
#   35B Q4   (Qwen4-35B-A3B-q4.gguf, -lm dio):
#     llama-bench -m MODEL -p 512 -n 256 -r 3 -ngl 99 -lm dio -v
#   mixed F8/Q8 (h1405_qwen4_lossless_l0_23_f8_l24_39_q8.gguf, -lm mmap,
#                GGML_GAUDI_WEIGHT_ON_DEVICE=1):
#     llama-bench -m MODEL -p 512 -n 128 -r 3 -ngl 99 -lm mmap -v
#   greedy text: llama-cli -m MODEL -c 512 -p "<fixed prompt>" -n 64
#                --temp 0 -ngl 99 -lm <dio|mmap> -st -v
#
# Base regime (identical both arms; cleared then set): LAUNCH=hlthunk,
# KERNEL_PATH=$TREE/kernels, REQUIRE_DEVICE=1, REQUIRE_LUTS=1, PASS_CACHE=1,
# WEIGHT_ON_DEVICE=1, SET_ROWS_STRIDED=1. Never CLAIM_TRACE / BATCH_TRACE /
# SCAL_PASS_TRACE / OP_TRACE / Q8_TRACE.
#
# Per-arm gate (printed as '  gate: PASS|FAIL'): rc 0, hlthunk attestation
# present, no fault / stop / error lines, the knob's [gaudi-knobs] state matches
# the arm, the expected slot ELF loaded (on: *_xp ELF; off: shipped ELF and no
# *_xp ELF), L10 pass cache FINAL hits > 0, and a bench row (bench arms) or a
# non-empty text/token summary (text arms).
#
# Outputs (fetched to run_logs/gaudi/device/h1479_l1/):
#   h1479_<mode>[_<arm>][_r<round>].<rev>.log
#   h1479_text{q4,mixed}_<arm>.stdout.txt / .stderr.txt
set -u

MODE="${1:-}"
ARM="${2:-}"
ROUND="${3:-}"
TREE="${H1479_L1_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1479 l1: tree missing: $TREE" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV=unknown
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1479_l1"
mkdir -p "$OUT" || exit 1

PROMPT="The industrial revolution began in Great Britain during the eighteenth century with several important textile inventions"

pick_model() {
    local c
    for c in "$@"; do
        if [ -f "$c" ]; then echo "$c"; return 0; fi
    done
    return 1
}
MODEL_Q4="$(pick_model "$TREE/models/Qwen4-35B-A3B-q4.gguf" "$TREE/../models/Qwen4-35B-A3B-q4.gguf" \
    /mnt/models/Qwen4-35B-A3B-q4.gguf)" || MODEL_Q4=""
MODEL_MIX="$(pick_model /mnt/fixtures_h1405/h1405_qwen4_lossless_l0_23_f8_l24_39_q8.gguf \
    "$TREE/../fixtures_h1405/h1405_qwen4_lossless_l0_23_f8_l24_39_q8.gguf" \
    "$TREE/fixtures_h1405/h1405_qwen4_lossless_l0_23_f8_l24_39_q8.gguf" \
    /mnt/models/h1405_qwen4_lossless_l0_23_f8_l24_39_q8.gguf)" || MODEL_MIX=""

ATTR_RE='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|slot arena failed|repack failed'
STOP_RE='MOCK launcher|no usable device|ctx_init failed|REQUIRE_DEVICE: .*refus|error loading model|failed to load model'
ERR_RE='Compute error|op not supported|host map failed|error loading model|failed to load model|failed to run|GGML_ASSERT|llama-bench: error|prepared pass submission failed|llama-cli: error'
TMO="${H1479_L1_TIMEOUT:-7200}"

# Clear every inherited backend knob; the arm's knob state is set explicitly.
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
    "GGML_GAUDI_WEIGHT_ON_DEVICE=1"
    "GGML_GAUDI_SET_ROWS_STRIDED=1"
)

collect_counts() { # <log>; sets ATT MOCK FAULT STOP ERRH L10_LINE HITS KNOBS
    local log=$1
    ATT=$(grep -ac "$ATTR_RE" "$log" 2>/dev/null || true); ATT=${ATT:-0}
    MOCK=$(grep -ac 'MOCK launcher' "$log" 2>/dev/null || true); MOCK=${MOCK:-0}
    FAULT=$(grep -acE "$FAULT_RE" "$log" 2>/dev/null || true); FAULT=${FAULT:-0}
    STOP=$(grep -acE "$STOP_RE" "$log" 2>/dev/null || true); STOP=${STOP:-0}
    ERRH=$(grep -acE "$ERR_RE" "$log" 2>/dev/null || true); ERRH=${ERRH:-0}
    L10_LINE=$(grep -a 'L10 pass cache FINAL' "$log" 2>/dev/null | tail -1 | cut -c1-200)
    HITS=$(printf '%s\n' "$L10_LINE" | sed -nE 's/.*FINAL: ([0-9]+) hits.*/\1/p'); HITS=${HITS:-0}
    KNOBS=$(awk '
        /\[gaudi-knobs\]/ { rec = $0; on = 1; next }
        on {
            if ($0 ~ /^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+ / || $0 !~ /GGML_GAUDI_/) { on = 0; next }
            rec = rec $0
        }
        END { print rec }
    ' "$log" 2>/dev/null)
}

bench_val() { # <log> <test>
    sed -E 's/\x1b\[[0-9;]*[A-Za-z]//g' "$1" 2>/dev/null | awk -F'|' -v t="$2" '
        { for (i = 1; i <= NF; i++) {
              v = $i; gsub(/^[ \t]+|[ \t]+$/, "", v)
              if (v == t) {
                  w = $(i + 1)
                  if (match(w, /[0-9]+\.[0-9]+/)) { print substr(w, RSTART, RLENGTH); exit }
              }
          } }'
}

kernel_state_ok() { # <log> <mode> <arm>; echoes "kernel_q4=.. kernel_q4xp=.. ..." and returns 0/1
    local log=$1 mode=$2 arm=$3
    local q4 q4xp q8 q8xp
    q4=$(grep -ac 'kernel ggml_moe_q4_0_slot_gemv_kc:' "$log" 2>/dev/null || true); q4=${q4:-0}
    q4xp=$(grep -ac 'kernel ggml_moe_q4_0_slot_gemv_kc_xp:' "$log" 2>/dev/null || true); q4xp=${q4xp:-0}
    q8=$(grep -ac 'kernel ggml_moe_q8_0_slot_gemv_kc:' "$log" 2>/dev/null || true); q8=${q8:-0}
    q8xp=$(grep -ac 'kernel ggml_moe_q8_0_slot_gemv_kc_xp:' "$log" 2>/dev/null || true); q8xp=${q8xp:-0}
    echo "kernel_q4=$q4 kernel_q4xp=$q4xp kernel_q8=$q8 kernel_q8xp=$q8xp"
    case "$mode" in
        q4|textq4)
            if [ "$arm" = on ]; then [ "$q4xp" -gt 0 ] && return 0 || return 1
            else [ "$q4" -gt 0 ] && [ "$q4xp" = 0 ] && return 0 || return 1; fi ;;
        mixed|textmixed)
            if [ "$arm" = on ]; then [ "$q8xp" -gt 0 ] && return 0 || return 1
            else [ "$q8" -gt 0 ] && [ "$q8xp" = 0 ] && return 0 || return 1; fi ;;
    esac
    return 1
}

knob_state_ok() { # <log> <arm>; reads the [gaudi-knobs] line (KNOBS from collect_counts)
    local log=$1 arm=$2 v
    v=$(printf '%s\n' "${KNOBS:-$(grep -a '^\[gaudi-knobs\]' "$log" 2>/dev/null | head -1)}" \
        | grep -ao 'GGML_GAUDI_MOE_SLOT_XP=[^ ]*' | head -1)
    if [ "$arm" = on ]; then [ "$v" = "GGML_GAUDI_MOE_SLOT_XP=1" ] && return 0 || return 1; fi
    [ "$v" = "GGML_GAUDI_MOE_SLOT_XP=(unset)" ] && return 0 || return 1
}

# ---------------------------------------------------------------- smoke
run_smoke() {
    local log="$OUT/h1479_smoke.${REV}.log"
    local fail=0 perf_n
    perf_n=$(grep -ao 'PERF_LOGGER' ./libggml-gaudi.so 2>/dev/null | wc -l | tr -d ' \r\n')
    local knob_n
    knob_n=$(grep -ao 'GGML_GAUDI_MOE_SLOT_XP' ./libggml-gaudi.so 2>/dev/null | wc -l | tr -d ' \r\n')
    {
        echo "=== h1479 L1 smoke @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
        echo "--- BEGIN smoke (no model load) ---"
        echo "build_rev.txt: $REV"
        md5sum ./llama-bench ./llama-cli ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null
        md5sum kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin 2>/dev/null
        local f
        for f in kernels/moe_q4_0_slot_gemv_kc_gaudi2.o kernels/moe_q4_0_slot_gemv_kc_xp_gaudi2.o \
                 kernels/moe_q8_0_slot_gemv_kc_gaudi2.o kernels/moe_q8_0_slot_gemv_kc_xp_gaudi2.o \
                 kernels/quantize_q8_1_gaudi2.o kernels/quantize_q8_1_pack_xp_gaudi2.o; do
            if [ -f "$f" ]; then echo "staged $f md5=$(md5sum "$f" | awk '{print $1}')";
            else echo "staged $f MISSING"; fail=1; fi
        done
        for f in ./llama-bench ./llama-cli ./libggml-gaudi.so ./libscal.so ./libhl_logger.so \
                 kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin; do
            if [ -f "$f" ]; then echo "present: $f"; else echo "MISSING: $f"; fail=1; fi
        done
        echo "libggml-gaudi.so PERF_LOGGER strings: $perf_n"
        echo "libggml-gaudi.so GGML_GAUDI_MOE_SLOT_XP strings: $knob_n"
        [ "$knob_n" -gt 0 ] || fail=1
        for m in "$MODEL_Q4" "$MODEL_MIX"; do
            if [ -n "$m" ] && [ -f "$m" ]; then echo "fixture: $m ($(stat -c %s "$m" 2>/dev/null || echo '?') B)"
            else echo "fixture MISSING (q4='$MODEL_Q4' mixed='$MODEL_MIX')"; fail=1; fi
        done
        echo "--- END smoke rc=n/a (no tool launched) ---"
        echo "  faults: count=0"
        echo "  gate: $([ "$fail" = 0 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } >"$log" 2>&1
    cat "$log"
    [ "$fail" = 0 ]
}

# ---------------------------------------------------------------- bench arms
run_bench() { # <mode> <arm> <round>
    local mode=$1 arm=$2 round=$3
    local model lm test label
    case "$mode" in
        q4)
            model="$MODEL_Q4"; lm=dio; test=tg256
            [ -n "$model" ] || { echo "h1479 l1: Q4 model missing" >&2; exit 1; }
            ;;
        mixed)
            model="$MODEL_MIX"; lm=mmap; test=tg128
            [ -n "$model" ] || { echo "h1479 l1: mixed fixture missing" >&2; exit 1; }
            ;;
        *) echo "h1479 l1: bad bench mode $mode" >&2; exit 2 ;;
    esac
    [ -n "$round" ] || { echo "h1479 l1: round required for $mode" >&2; exit 2; }
    lab="$(printf '%s%s' "${mode}${arm}r${round}" '')"
    label="${mode}_${arm}_r${round}"
    local log="$OUT/h1479_${label}.${REV}.log"
    local kenv=()
    [ "$arm" = on ] && kenv=("GGML_GAUDI_MOE_SLOT_XP=1")
    local -a allenv=("${BASE_ENV[@]}" ${kenv[@]+"${kenv[@]}"})
    local cmd="./llama-bench -m $model -p 512 -n 256 -r 3 -ngl 99 -lm $lm -v"
    [ "$mode" = mixed ] && cmd="./llama-bench -m $model -p 512 -n 128 -r 3 -ngl 99 -lm $lm -v"

    local -a barr=(-p 512 -n 256 -r 3 -ngl 99 -lm "$lm" -v)
    [ "$mode" = mixed ] && barr=(-p 512 -n 128 -r 3 -ngl 99 -lm "$lm" -v)

    local tmp="$OUT/.h1479_out_$$.tmp"
    {
        echo "=== h1479 L1 $label @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
        echo "binary_md5: $(md5sum ./llama-bench ./libggml-gaudi.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
        echo "slot_kernels_md5: $(md5sum kernels/moe_q4_0_slot_gemv_kc_gaudi2.o kernels/moe_q4_0_slot_gemv_kc_xp_gaudi2.o kernels/moe_q8_0_slot_gemv_kc_gaudi2.o kernels/moe_q8_0_slot_gemv_kc_xp_gaudi2.o 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
        echo "model: $model"
        echo "cmd: $cmd  (arm=$arm round=$round)"
        local e
        for e in "${allenv[@]}"; do echo "  env $e"; done
        echo "--- BEGIN $label ---"
    } >"$log" 2>&1
    : >"$tmp"
    timeout "$TMO" env "${UNSET_ARGS[@]}" "${allenv[@]}" ./llama-bench -m "$model" \
        "${barr[@]}" </dev/null >"$tmp" 2>&1
    local rc=$?
    cat "$tmp" >>"$log"
    rm -f "$tmp"

    collect_counts "$log"
    local tg pp kstate kline knob_ok=0 kern_ok=0 pass=1
    tg=$(bench_val "$log" "$test")
    pp=$(bench_val "$log" pp512)
    kstate=$(kernel_state_ok "$log" "$mode" "$arm"); kern_ok=$?
    kline=$(kernel_state_ok "$log" "$mode" "$arm")
    knob_state_ok "$log" "$arm" && knob_ok=1
    [ "$rc" = 0 ] || pass=0
    [ "$FAULT" = 0 ] || pass=0
    [ "$STOP" = 0 ] || pass=0
    [ "$MOCK" = 0 ] || pass=0
    [ "$ERRH" = 0 ] || pass=0
    [ "$ATT" -gt 0 ] || pass=0
    [ "$knob_ok" = 1 ] || pass=0
    [ "$kern_ok" = 0 ] || pass=0
    [ "$HITS" -gt 0 ] || pass=0
    [ -n "$L10_LINE" ] || pass=0
    [ -n "$tg" ] || pass=0
    {
        echo "--- END $label rc=$rc ---"
        echo "  attest: count=$ATT first=$(grep -am1 "$ATTR_RE" "$log" 2>/dev/null | cut -c1-200)"
        echo "  mock: count=$MOCK"
        echo "  faults: count=$FAULT first=$(grep -am1E "$FAULT_RE" "$log" 2>/dev/null | cut -c1-200)"
        echo "  stop: count=$STOP first=$(grep -am1E "$STOP_RE" "$log" 2>/dev/null | cut -c1-200)"
        echo "  errors: count=$ERRH first=$(grep -am1E "$ERR_RE" "$log" 2>/dev/null | cut -c1-200)"
        echo "  knob_xp: $(printf '%s\n' "${KNOBS:-}" | grep -ao 'GGML_GAUDI_MOE_SLOT_XP=[^ ]*' | head -1) expect=$([ "$arm" = on ] && echo 'GGML_GAUDI_MOE_SLOT_XP=1' || echo 'GGML_GAUDI_MOE_SLOT_XP=(unset)')"
        echo "  kernels: $kline (ok=$kern_ok)"
        echo "  bench: $test=${tg:-missing} pp512=${pp:-missing} (expected test $test)"
        echo "  L10: ${L10_LINE:-(missing)} hits=$HITS"
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } >>"$log" 2>&1
    cat "$log"
    [ "$pass" = 1 ]
}

# ---------------------------------------------------------------- text arms
text_summary() { # <stderr-file> <stdout-file>
    python3 -I - "$1" "$2" <<'PY'
import re, sys, hashlib
try:
    err = open(sys.argv[1], encoding="utf-8", errors="replace").read()
except OSError:
    err = ""
try:
    out = open(sys.argv[2], encoding="utf-8", errors="replace").read()
except OSError:
    out = ""
def strip(t):
    t = re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', t)
    return "\n".join(ln for ln in t.splitlines() if not ln.startswith("[gaudi-")) + "\n"
e = strip(err); o = strip(out)
ids = re.findall(r'next token: +([0-9]+)', e)
ids_s = ' '.join(ids)
ids_sha = hashlib.sha256((ids_s + '\n').encode()).hexdigest()[:16] if ids else '-'
i = o.find('\n> '); j = o.find('\n\n[ Prompt:')
if i >= 0 and j > i:
    resp = o[i + 3:j]
    resp_bytes = len(resp); resp_sha = hashlib.sha256(resp.encode()).hexdigest()[:16]
else:
    resp_bytes = 0; resp_sha = '-'; resp = ''
print("next_token_ids: n=%d sha=%s ids=%s" % (len(ids), ids_sha, ids_s))
print("stdout_response: bytes=%d sha=%s" % (resp_bytes, resp_sha))
print("response_text_begin")
print(resp[:400])
print("response_text_end")
PY
}

run_text() { # <mode textq4|textmixed> <arm>
    local mode=$1 arm=$2 model lm label
    case "$mode" in
        textq4)    model="$MODEL_Q4";  lm=dio;  label="textq4_${arm}";  kcheck=q4 ;;
        textmixed) model="$MODEL_MIX"; lm=mmap; label="textmixed_${arm}"; kcheck=mixed ;;
        *) echo "h1479 l1: bad text mode $mode" >&2; exit 2 ;;
    esac
    [ -n "$model" ] || { echo "h1479 l1: model missing for $mode" >&2; exit 1; }
    local log="$OUT/h1479_${label}.${REV}.log"
    local outf="$OUT/h1479_${label}.stdout.txt"
    local errf="$OUT/h1479_${label}.stderr.txt"
    local kenv=()
    [ "$arm" = on ] && kenv=("GGML_GAUDI_MOE_SLOT_XP=1")
    local -a allenv=("${BASE_ENV[@]}" ${kenv[@]+"${kenv[@]}"})
    local cmd="./llama-cli -m $model -c 512 -p \"$PROMPT\" -n 64 --temp 0 -ngl 99 -lm $lm -st -v"
    {
        echo "=== h1479 L1 $label @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
        echo "binary_md5: $(md5sum ./llama-cli ./libggml-gaudi.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
        echo "slot_kernels_md5: $(md5sum kernels/moe_q4_0_slot_gemv_kc_gaudi2.o kernels/moe_q4_0_slot_gemv_kc_xp_gaudi2.o kernels/moe_q8_0_slot_gemv_kc_gaudi2.o kernels/moe_q8_0_slot_gemv_kc_xp_gaudi2.o 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
        echo "model: $model"
        echo "cmd: $cmd  (arm=$arm)"
        local e
        for e in "${allenv[@]}"; do echo "  env $e"; done
        echo "--- BEGIN $label ---"
    } >"$log" 2>&1
    rm -f "$outf" "$errf"
    timeout "$TMO" env "${UNSET_ARGS[@]}" "${allenv[@]}" ./llama-cli -m "$model" -c 512 \
        -p "$PROMPT" -n 64 --temp 0 -ngl 99 -lm "$lm" -st -v </dev/null >"$outf" 2>"$errf"
    local rc=$?
    cat "$errf" >>"$log"
    cat "$outf" >>"$log"
    text_summary "$errf" "$outf" >>"$log"
    echo "TEXT_FILES arm=$arm stdout=$outf stderr=$errf" >>"$log"

    collect_counts "$log"
    local kline kern_ok=0 knob_ok=0 pass=1
    kline=$(kernel_state_ok "$log" "$kcheck" "$arm"); kern_ok=$?
    knob_state_ok "$log" "$arm" && knob_ok=1
    local ids_n resp_bytes
    ids_n=$(sed -nE 's/^next_token_ids: n=([0-9]+).*/\1/p' "$log" | tail -1); ids_n=${ids_n:-0}
    resp_bytes=$(sed -nE 's/^stdout_response: bytes=([0-9]+).*/\1/p' "$log" | tail -1); resp_bytes=${resp_bytes:-0}
    [ "$rc" = 0 ] || pass=0
    [ "$FAULT" = 0 ] || pass=0
    [ "$STOP" = 0 ] || pass=0
    [ "$MOCK" = 0 ] || pass=0
    [ "$ERRH" = 0 ] || pass=0
    [ "$ATT" -gt 0 ] || pass=0
    [ "$knob_ok" = 1 ] || pass=0
    [ "$kern_ok" = 0 ] || pass=0
    [ "$HITS" -gt 0 ] || pass=0
    [ -n "$L10_LINE" ] || pass=0
    [ "$ids_n" -gt 0 ] || pass=0
    [ "$resp_bytes" -gt 0 ] || pass=0
    {
        echo "--- END $label rc=$rc ---"
        echo "  attest: count=$ATT first=$(grep -am1 "$ATTR_RE" "$log" 2>/dev/null | cut -c1-200)"
        echo "  mock: count=$MOCK"
        echo "  faults: count=$FAULT first=$(grep -am1E "$FAULT_RE" "$log" 2>/dev/null | cut -c1-200)"
        echo "  stop: count=$STOP first=$(grep -am1E "$STOP_RE" "$log" 2>/dev/null | cut -c1-200)"
        echo "  errors: count=$ERRH first=$(grep -am1E "$ERR_RE" "$log" 2>/dev/null | cut -c1-200)"
        echo "  knob_xp: $(printf '%s\n' "${KNOBS:-}" | grep -ao 'GGML_GAUDI_MOE_SLOT_XP=[^ ]*' | head -1) expect=$([ "$arm" = on ] && echo 'GGML_GAUDI_MOE_SLOT_XP=1' || echo 'GGML_GAUDI_MOE_SLOT_XP=(unset)')"
        echo "  kernels: $kline (ok=$kern_ok)"
        echo "  text: ids_n=$ids_n response_bytes=$resp_bytes $(grep -a '^next_token_ids:' "$log" | tail -1) $(grep -a '^stdout_response:' "$log" | tail -1)"
        echo "  L10: ${L10_LINE:-(missing)} hits=$HITS"
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
        echo "  text_files: stdout=$outf stderr=$errf"
    } >>"$log" 2>&1
    cat "$log"
    [ "$pass" = 1 ]
}

if [ "$MODE" = smoke ]; then
    run_smoke
    exit $?
fi
case "$MODE" in
    q4|mixed)       [ -n "$ARM" ] || { echo "usage: $0 $MODE <on|off> <round>" >&2; exit 2; } ;;
    textq4|textmixed) [ -n "$ARM" ] || { echo "usage: $0 $MODE <on|off>" >&2; exit 2; } ;;
    *) echo "usage: h1479_l1_probe.sh smoke | q4|mixed <on|off> <round> | textq4|textmixed <on|off>" >&2; exit 2 ;;
esac
case "$ARM" in on|off) ;; *) echo "h1479 l1: bad arm '$ARM' (on|off)" >&2; exit 2 ;; esac
case "$MODE" in
    q4|mixed)     run_bench "$MODE" "$ARM" "$ROUND"; rc=$? ;;
    textq4|textmixed) run_text "$MODE" "$ARM"; rc=$? ;;
esac
echo "[h1479 L1 $MODE $ARM ${ROUND:+r$ROUND} done @ rev=$REV rc=$rc]"
exit $rc
