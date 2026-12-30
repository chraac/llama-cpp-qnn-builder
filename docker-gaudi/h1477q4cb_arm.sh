#!/bin/bash
# h1477q4cb_arm.sh -- Q4 strip CB-residency gate arms for the 27B Q4_0 fixture
# (run inside the device container from /mnt/build_gaudi, the card host's
# single build slot). One invocation = one process = one arm. All arms use the
# SAME product tree (build_gaudi_h1477_q4cb, lane h1477-q4-strip-cb-resident
# from 3455f8f9a2); only the knob differs:
#   off arms: GGML_GAUDI_MME_CB_RESIDENT=0 (legacy shared slot-3 path)
#   on arms : GGML_GAUDI_MME_CB_RESIDENT unset (default ON)
# GGML_GAUDI_Q8_KXN and GGML_GAUDI_Q4_KXN are unset in every arm (product
# default AUTO), GGML_GAUDI_BATCH=1 and GGML_GAUDI_LAUNCH_TIMING=1 explicit.
# The slot's libggml-gaudi.so and kernels/dequant_q4_0_f16_blk128_gaudi2.o
# md5s are gated against the lane's expected values before any run.
#
# stages:
#   pp512_off_r1|pp512_off_r2|pp512_on_r1|pp512_on_r2  27B Q4 pp512 bench
#   pp256_off|pp256_on                                 27B Q4 pp256 bench
#   pp128_off|pp128_on                                 27B Q4 pp128 bench (Q4 floor 128)
#   tg256_off|tg256_on                                 27B Q4 tg256 bench
#   text327_off|text327_on                             27B Q4 greedy text (~327-tok prompt)
#   ops_on                                             test-backend-ops MUL_MAT battery
#   ops_trace_on                                       same battery + GGML_GAUDI_CLAIM_TRACE=1
#   preflight                                          container-side file/md5 preflight
set -u
STAGE="${1:-}"
PREFLIGHT=0
KNOB=""
KIND=""
if [ "$STAGE" = preflight ]; then
    PREFLIGHT=1
else
    case "$STAGE" in
        pp512_off_r1|pp512_off_r2|pp512_on_r1|pp512_on_r2) KIND=pp512 ;;
        pp256_off|pp256_on)                                KIND=pp256 ;;
        pp128_off|pp128_on)                                KIND=pp128 ;;
        tg256_off|tg256_on)                                KIND=tg256 ;;
        text327_off|text327_on)                            KIND=text ;;
        ops_on)                                            KIND=ops ;;
        ops_trace_on)                                      KIND=ops_trace ;;
        rc_pp512_off_warm)                                 KIND=pp512 ;;
        rc_pp512_off_a|rc_pp512_off_b|rc_pp512_on_a|rc_pp512_on_b) KIND=pp512 ;;
        rc_pp256_off_a|rc_pp256_off_b|rc_pp256_on_a|rc_pp256_on_b) KIND=pp256 ;;
        rc2_pp512_off_a|rc2_pp512_off_b|rc2_pp512_on_a|rc2_pp512_on_b) KIND=pp512 ;;
        rc2_pp256_off_a|rc2_pp256_off_b|rc2_pp256_on_a|rc2_pp256_on_b) KIND=pp256 ;;
        *)
            echo "usage: $0 preflight|<pp512_{off,on}_r{1,2}|pp256_{off,on}|pp128_{off,on}|tg256_{off,on}|text327_{off,on}|ops_on|ops_trace_on|rc_pp{512,256}_{off,on}_{a,b}>" >&2
            exit 2 ;;
    esac
    case "$STAGE" in
        *_off|*_off_*) KNOB=off ;;
        *)             KNOB=on ;;
    esac
fi

TREE="${H1477Q4CB_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
SRC_TREE="${H1477Q4CB_SRC_TREE:-build_gaudi_h1477_q4cb}"
DEF_REV="$(head -n 1 h1477q4cb_rev.txt 2>/dev/null | tr -d '\r\n')"
REV="${H1477Q4CB_SRC_REV:-$DEF_REV}"
REV="$(printf '%s' "$REV" | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="h1477q4cb_unknown"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1477q4cb"
MODEL_REL="models/Qwen3.8-27B-q4.gguf"
MODEL="$TREE/$MODEL_REL"
[ -f "$MODEL" ] || MODEL="$TREE/../$MODEL_REL"

if [ "$PREFLIGHT" = 1 ]; then
    for f in "$MODEL_REL" llama-bench llama-cli test-backend-ops gaudi-bringup libggml-gaudi.so libscal.so libhl_logger.so kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin kernels/dequant_q4_0_f16_blk128_gaudi2.o h1477q4cb_rev.txt; do
        [ -f "$TREE/$f" ] || { echo "PREFLIGHT_FAIL missing $f"; exit 1; }
        m="$(md5sum "$TREE/$f" 2>/dev/null | awk '{print $1}' | tr -d '\r\n')"
        [ -n "$m" ] || { echo "PREFLIGHT_FAIL md5 $f"; exit 1; }
        echo "PREFLIGHT_MD5 $f $m"
    done
    rv="$(head -n 1 "$TREE/h1477q4cb_rev.txt" 2>/dev/null | tr -d '\r\n')"
    [ -n "$rv" ] || { echo "PREFLIGHT_FAIL h1477q4cb_rev.txt blank"; exit 1; }
    echo "PREFLIGHT_REV $rv"
    echo "PREFLIGHT_OK"
    exit 0
fi

mkdir -p "$OUT" || exit 1
KP="$TREE/kernels"
KOBJ="$KP/dequant_q4_0_f16_blk128_gaudi2.o"
EXP_OBJ="${H1477Q4CB_EXP_OBJ:-2ed50dcd3165f0bfd2b84d282cf87541}"
EXP_LIB="${H1477Q4CB_EXP_LIB:-c6cd1d62a472029ef75bb65d13ddf41a}"

for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\|GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    unset "$_k"
done
unset GGML_SCHED_DEBUG

BASE=(
    "LD_LIBRARY_PATH=$TREE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "GGML_GAUDI_LAUNCH=hlthunk"
    "GGML_GAUDI_KERNEL_PATH=$KP"
    "GGML_GAUDI_REQUIRE_DEVICE=1"
    "GGML_GAUDI_REQUIRE_LUTS=1"
    "GGML_GAUDI_LAUNCH_TIMING=1"
    "GGML_GAUDI_BATCH=1"
)
EXTRA_ENV=()
if [ "$KNOB" = off ]; then
    EXTRA_ENV+=("GGML_GAUDI_MME_CB_RESIDENT=0")
fi
if [ "$KIND" = ops_trace ]; then
    EXTRA_ENV+=("GGML_GAUDI_CLAIM_TRACE=1")
fi
allenv=("${BASE[@]}" ${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"})
case "$KIND" in
    pp512|pp256|pp128|tg256|text)
        [ -f "$MODEL" ] || { echo "model missing: $MODEL" >&2; exit 1; } ;;
esac

LOG="$OUT/${STAGE}.${REV}.log"
{
    echo "=== h1477q4cb $STAGE knob=$KNOB kind=$KIND src_tree=$SRC_TREE rev=$REV @ $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
    echo "arm: $STAGE knob=$KNOB kind=$KIND"
    echo "source_tree: $SRC_TREE"
    echo "source_rev: $REV"
    echo "knob: GGML_GAUDI_MME_CB_RESIDENT=$([ "$KNOB" = off ] && echo 0 || echo '(unset)')"
    echo "kernel_path: $KP"
    echo "kernel_obj: $KOBJ"
    echo "kernel_obj_md5: $(md5sum "$KOBJ" 2>/dev/null | tr -d '\r')"
    echo "kernel_obj_md5_expected: $EXP_OBJ $KOBJ"
    echo "binary_md5: $(md5sum ./llama-bench ./llama-cli ./test-backend-ops ./gaudi-bringup ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
    echo "luts_md5: $(md5sum "$KP/tpc_func_lut.bin" "$KP/tpc_func_lut32.bin" 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
    echo "model: ${MODEL:-(none)}"
    echo "q8_kxn_env: $(env | grep -c '^GGML_GAUDI_Q8_KXN=' || true)"
    echo "q4_kxn_env: $(env | grep -c '^GGML_GAUDI_Q4_KXN=' || true)"
    got_obj="$(md5sum "$KOBJ" 2>/dev/null | awk '{print $1}' | tr -d '\r')"
    got_lib="$(md5sum ./libggml-gaudi.so 2>/dev/null | awk '{print $1}' | tr -d '\r')"
    if [ "$got_obj" != "$EXP_OBJ" ] || [ "$got_lib" != "$EXP_LIB" ]; then
        echo "STOP: slot tree does not match lane obj=${got_obj:-missing} expected=$EXP_OBJ lib=${got_lib:-missing} expected=$EXP_LIB"
    fi
    for _e in "${allenv[@]}"; do echo "  env $_e"; done
} >"$LOG" 2>&1
got_obj="$(md5sum "$KOBJ" 2>/dev/null | awk '{print $1}' | tr -d '\r')"
got_lib="$(md5sum ./libggml-gaudi.so 2>/dev/null | awk '{print $1}' | tr -d '\r')"
if [ "$got_obj" != "$EXP_OBJ" ] || [ "$got_lib" != "$EXP_LIB" ]; then
    cat "$LOG" >&2
    exit 20
fi

if [ "$KIND" = text ]; then
    PROMPT="The history of computing stretches across centuries, from mechanical calculating machines and punched-card tabulators to vacuum-tube mainframes, integrated circuits, and modern data centers. Each transition changed not only how quickly numbers could be processed but also who could afford to organize information at scale. Early room-sized computers demanded careful scheduling, because a single operator error could waste hours of expensive machine time. Later, time-sharing systems let many users work interactively on the same processor, and microprocessors eventually placed a complete computer on a single desk. Networks then connected those desks, turning isolated programs into shared services and creating new questions about privacy, reliability, and energy use. Today, engineers designing new machines face familiar trade-offs: performance against cost, generality against specialization, and convenience against control. Explain what the next major shift in computing might look like and why it could matter. Consider hardware advances such as specialized accelerators, memory systems that move data less often, and packaging that brings chips closer together. Consider software trends as well, including open standards, reproducible builds, smaller models, and tools that help programmers understand complex systems. Finally, discuss how institutions should evaluate promises of dramatic improvement, so that careful measurements and transparent benchmarks remain central to engineering decisions. A useful answer should separate near-term improvements that can be tested on ordinary workloads from speculative ideas that require new manufacturing processes, new programming models, or new social arrangements. It should also name concrete examples and explain which trade-offs would be acceptable to users and which would not. Mention at least two recent examples, and keep the explanation concise enough for a general technical audience while still being specific about mechanisms."
    OUTF="$OUT/${STAGE}.stdout.txt"
    ERRF="$OUT/${STAGE}.stderr.txt"
    TEXTF="$OUT/${STAGE}.txt"
    echo "prompt_words: $(printf '%s\n' "$PROMPT" | wc -w | tr -d ' ')" >>"$LOG"
    echo "prompt_chars: $(printf '%s' "$PROMPT" | wc -c | tr -d ' ')" >>"$LOG"
    echo "cmd: ./llama-cli -m $MODEL -c 512 -p \"$PROMPT\" -n 64 --temp 0 -ngl 99 -lm dio -st" >>"$LOG"
    echo "--- BEGIN $STAGE ---" >>"$LOG"
    rm -f "$OUTF" "$ERRF" "$TEXTF"
    env "${allenv[@]}" ./llama-cli -m "$MODEL" -c 512 -p "$PROMPT" -n 64 --temp 0 \
        -ngl 99 -lm dio -st </dev/null >"$OUTF" 2>"$ERRF"
    rc=$?
    cat "$ERRF" >>"$LOG"
    echo "CLI_RUN tag=$STAGE rc=$rc" >>"$LOG"
    python3 -I - "$OUTF" "$TEXTF" <<'PY'
import sys
try:
    o = open(sys.argv[1], encoding="utf-8", errors="replace").read()
except OSError:
    o = ""
i = o.find("\n> ")
j = o.find("\n\n[ Prompt:")
resp = o[i + 3:j] if (i >= 0 and j > i) else o
open(sys.argv[2], "w", encoding="utf-8").write(resp)
PY
    if [ -f "$TEXTF" ]; then
        tbytes=$(wc -c < "$TEXTF" | tr -d ' ')
        tsha=$(sha256sum "$TEXTF" | awk '{print $1}')
    else
        tbytes=0; tsha=missing
    fi
    if [ "$tbytes" -eq 0 ]; then tempty=yes; else tempty=no; fi
    echo "TEXT_FILE tag=$STAGE path=$TEXTF sha256=$tsha bytes=$tbytes empty=$tempty" >>"$LOG"
    echo "TEXT_FILES tag=$STAGE stdout=$OUTF stderr=$ERRF" >>"$LOG"
    echo "--- END $STAGE rc=$rc ---" >>"$LOG"
    exit $rc
fi

if [ "$KIND" = ops ] || [ "$KIND" = ops_trace ]; then
    echo "cmd: /tmp/test-backend-ops test -b GAUDI0 -o MUL_MAT" >>"$LOG"
    echo "--- BEGIN $STAGE ---" >>"$LOG"
    cp ./test-backend-ops /tmp/test-backend-ops || exit 1
    chmod +x /tmp/test-backend-ops || exit 1
    env "${allenv[@]}" /tmp/test-backend-ops test -b GAUDI0 -o MUL_MAT </dev/null >>"$LOG" 2>&1
    rc=$?
    echo "--- END $STAGE rc=$rc ---" >>"$LOG"
    exit $rc
fi

case "$KIND" in
    pp512) ARGS=(-p 512 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v) ;;
    pp256) ARGS=(-p 256 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v) ;;
    pp128) ARGS=(-p 128 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v) ;;
    tg256) ARGS=(-p 0 -n 256 -r 5 -ngl 99 -nkvo 0 -lm dio -v) ;;
esac
echo "cmd: ./llama-bench -m $MODEL ${ARGS[*]}" >>"$LOG"
echo "--- BEGIN $STAGE ---" >>"$LOG"
env "${allenv[@]}" ./llama-bench -m "$MODEL" "${ARGS[@]}" </dev/null >>"$LOG" 2>&1
rc=$?
echo "--- END $STAGE rc=$rc ---" >>"$LOG"
exit $rc
