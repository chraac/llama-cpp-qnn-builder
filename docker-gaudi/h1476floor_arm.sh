#!/bin/bash
# h1476floor Q8_0 strip AUTO floor 257 -> 32 A/B arms (run inside the device
# container from /mnt/build_gaudi, the card host's single build slot). One
# invocation = one process = one arm.
#
# The launcher syncs the side's product tree into the slot and passes
#   H1476FLOOR_SRC_TREE=build_gaudi_h1472b (old, floor 257) |
#                        build_gaudi_h1476_floor (new, floor 32 + r4 dequant)
#   H1476FLOOR_SRC_REV=<rev>
# The slot's libggml-gaudi.so and kernels/dequant_q8_0_f16_gaudi2.o md5s are
# gated against the side's expected values before any run, so an unswapped or
# half-swapped slot aborts the arm instead of measuring the wrong tree.
#
# Flagless proof: GGML_GAUDI_Q8_KXN is unset in every arm (both sides run the
# product default). Every inherited GGML_GAUDI_*/GAUDI_* knob is cleared
# first; the base env carries GGML_GAUDI_BATCH=1 and
# GGML_GAUDI_LAUNCH_TIMING=1. GGML_GAUDI_CLAIM_TRACE=1 is added on the
# trace32 arms only.
#
# stages:
#   pp32_<old|new>_r1|_r2       27B Q8 pp32 bench (two runs per side)
#   pp64_<old|new>              27B Q8 pp64 bench
#   pp128_<old|new>             27B Q8 pp128 bench
#   pp256_<old|new>             27B Q8 pp256 bench
#   pp512_<old|new>             27B Q8 pp512 bench
#   pp1b32_<old|new>            1B Q8_0 pp32 bench
#   pp1b64_<old|new>            1B Q8_0 pp64 bench
#   trace32_<old|new>           27B Q8 pp32 claim trace (-r 1, CLAIM_TRACE=1)
#   text100_<old|new>           27B Q8 greedy text (~100-token prompt, -n 64)
#   ops_new                     test-backend-ops MUL_MAT battery (new tree)
set -u
STAGE="${1:-}"
SIDE=""
KIND=""
LENGTH=""
REP=""
case "$STAGE" in
    pp32_old_r1|pp32_old_r2|pp32_new_r1|pp32_new_r2)
        KIND=bench; LENGTH=32
        _s="${STAGE#pp32_}"; SIDE="${_s%%_*}"; REP="${STAGE##*_r}" ;;
    pp64_old|pp64_new|pp128_old|pp128_new|pp256_old|pp256_new|pp512_old|pp512_new)
        KIND=bench; _r="${STAGE#pp}"; LENGTH="${_r%%_*}"; SIDE="${STAGE##*_}"; REP=1 ;;
    pp1b32_old|pp1b32_new|pp1b64_old|pp1b64_new)
        KIND=bench1b; _r="${STAGE#pp1b}"; LENGTH="${_r%%_*}"; SIDE="${STAGE##*_}"; REP=1 ;;
    trace32_old|trace32_new)
        KIND=trace; LENGTH=32; SIDE="${STAGE##*_}"; REP=1 ;;
    text100_old|text100_new)
        KIND=text; LENGTH=100; SIDE="${STAGE##*_}"; REP=1 ;;
    ops_new)
        KIND=ops; SIDE=new; REP=1 ;;
    *)
        echo "usage: $0 <pp32_{old,new}_r{1,2}|pp{64,128,256,512}_{old,new}|pp1b{32,64}_{old,new}|trace32_{old,new}|text100_{old,new}|ops_new>" >&2
        exit 2 ;;
esac

TREE="${H1476FLOOR_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
if [ "$SIDE" = old ]; then
    SRC_TREE="${H1476FLOOR_SRC_TREE:-build_gaudi_h1472b}"
    DEF_REV="$(head -n 1 h1472b_rev.txt 2>/dev/null | tr -d '\r\n')"
    EXP_OBJ="3a83275929deff35d56899d5b996ca51"
    EXP_LIB="ed9e201b9de6c5b17f9d5af683e7b8d8"
else
    SRC_TREE="${H1476FLOOR_SRC_TREE:-build_gaudi_h1476_floor}"
    DEF_REV="$(head -n 1 h1476floor_rev.txt 2>/dev/null | tr -d '\r\n')"
    EXP_OBJ="1f629733e1fe41593e15009275700d77"
    EXP_LIB="e0ce56818e3a6a18d5dc96758bc3e2e2"
fi
REV="${H1476FLOOR_SRC_REV:-$DEF_REV}"
REV="$(printf '%s' "$REV" | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="h1476floor_unknown"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1476floor"
mkdir -p "$OUT" || exit 1

KP="$TREE/kernels"
KOBJ="$KP/dequant_q8_0_f16_gaudi2.o"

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
MODEL=""
case "$KIND" in
    bench|trace|text)
        MODEL="$TREE/models/Qwen3.8-27B-q8.gguf" ;;
    bench1b)
        MODEL="$TREE/models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf" ;;
    ops)
        MODEL="" ;;
esac
if [ "$KIND" = trace ]; then
    EXTRA_ENV+=("GGML_GAUDI_CLAIM_TRACE=1")
fi
if [ "$KIND" != ops ]; then
    [ -f "$MODEL" ] || { echo "model missing: $MODEL" >&2; exit 1; }
fi
allenv=("${BASE[@]}" ${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"})

# Greedy-text prompt (~100 tokens; ~88 words), identical in both text arms.
PROMPT="Explain in a few short paragraphs how a small coastal town could prepare its harbor for a modest rise in sea level over the next fifty years. Consider walls, dunes, drainage, and where new buildings should be allowed. Mention costs, maintenance, and the people who would need to agree before any work begins. The town has about twenty thousand residents and a fishing fleet that depends on the harbor every day, so the plan must avoid closing the docks for long periods. Keep the answer practical and specific."

TMP="$(mktemp "${TMPDIR:-/tmp}/h1476floor.XXXXXX")" || exit 1
trap 'rm -f "$TMP"' EXIT
emit() { printf '%s\n' "$*" >> "$TMP"; }

emit "=== h1476floor $STAGE side=$SIDE kind=$KIND src_tree=$SRC_TREE rev=$REV @ $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
emit "arm: $STAGE side=$SIDE kind=$KIND length=$LENGTH rep=$REP"
emit "source_tree: $SRC_TREE"
emit "source_rev: $REV"
emit "kernel_path: $KP"
emit "kernel_obj: $KOBJ"
emit "kernel_obj_md5: $(md5sum "$KOBJ" 2>/dev/null | tr -d '\r')"
emit "kernel_obj_md5_expected: $EXP_OBJ $KOBJ"
emit "binary_md5: $(md5sum ./llama-bench ./llama-cli ./test-backend-ops ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
emit "luts_md5: $(md5sum "$KP/tpc_func_lut.bin" "$KP/tpc_func_lut32.bin" 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
emit "model: ${MODEL:-(none)}"

got_obj="$(md5sum "$KOBJ" 2>/dev/null | awk '{print $1}' | tr -d '\r')"
got_lib="$(md5sum ./libggml-gaudi.so 2>/dev/null | awk '{print $1}' | tr -d '\r')"
if [ "$got_obj" != "$EXP_OBJ" ] || [ "$got_lib" != "$EXP_LIB" ]; then
    emit "STOP: slot tree does not match side=$SIDE obj=${got_obj:-missing} expected=$EXP_OBJ lib=${got_lib:-missing} expected=$EXP_LIB"
    cat "$TMP"
    exit 20
fi

rc=0
emit "--- BEGIN $STAGE ---"
if [ "$KIND" = text ]; then
    OUTF="$OUT/${STAGE}.stdout.txt"
    ERRF="$OUT/${STAGE}.stderr.txt"
    TEXTF="$OUT/${STAGE}.txt"
    emit "prompt_words: $(printf '%s\n' "$PROMPT" | wc -w | tr -d ' ')"
    emit "prompt_chars: $(printf '%s' "$PROMPT" | wc -c | tr -d ' ')"
    emit "cmd: ./llama-cli -m $MODEL -c 512 -p \"$PROMPT\" -n 64 --temp 0 -ngl 99 -lm dio -st"
    for _e in "${allenv[@]}"; do emit "  env $_e"; done
    rm -f "$OUTF" "$ERRF" "$TEXTF"
    env "${allenv[@]}" ./llama-cli -m "$MODEL" -c 512 -p "$PROMPT" -n 64 --temp 0 \
        -ngl 99 -lm dio -st </dev/null >"$OUTF" 2>"$ERRF" || rc=$?
    cat "$ERRF" >> "$TMP"
    emit "CLI_RUN tag=$STAGE rc=$rc"
    python3 -I - "$OUTF" "$TEXTF" <<'PY' >> "$TMP" 2>&1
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
        tbytes=0
        tsha=missing
    fi
    if [ "$tbytes" -eq 0 ]; then tempty=yes; else tempty=no; fi
    if [ "$tempty" = yes ] && [ "$rc" = 0 ]; then rc=9; fi
elif [ "$KIND" = ops ]; then
    emit "cmd: /tmp/test-backend-ops test -b GAUDI0 -o MUL_MAT"
    for _e in "${allenv[@]}"; do emit "  env $_e"; done
    cp ./test-backend-ops /tmp/test-backend-ops || exit 1
    chmod +x /tmp/test-backend-ops || exit 1
    env "${allenv[@]}" /tmp/test-backend-ops test -b GAUDI0 -o MUL_MAT </dev/null >> "$TMP" 2>&1 || rc=$?
else
    case "$KIND" in
        bench)
            if [ "$STAGE" = pp32_old_r1 ] || [ "$STAGE" = pp32_old_r2 ] || [ "$STAGE" = pp32_new_r1 ] || [ "$STAGE" = pp32_new_r2 ]; then
                ARGS=(-p 32 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v)
            else
                ARGS=(-p "$LENGTH" -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v)
            fi ;;
        bench1b)
            ARGS=(-p "$LENGTH" -n 0 -r 5 -ngl 99 -lm dio -v) ;;
        trace)
            ARGS=(-p "$LENGTH" -n 0 -r 1 -ngl 99 -nkvo 0 -lm dio -v) ;;
    esac
    emit "cmd: ./llama-bench -m $MODEL ${ARGS[*]}"
    for _e in "${allenv[@]}"; do emit "  env $_e"; done
    env "${allenv[@]}" ./llama-bench -m "$MODEL" "${ARGS[@]}" </dev/null >> "$TMP" 2>&1 || rc=$?
fi

kn_line=$(grep -a '\[gaudi-knobs\]' "$TMP" 2>/dev/null | head -1 | tr -d '\r')
[ -n "$kn_line" ] && kn_present=yes || kn_present=no
kn_tok=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_Q8_KXN=[^ ]*' | head -1)

emit "--- END $STAGE rc=$rc ---"
emit "SUMMARY arm=$STAGE side=$SIDE kind=$KIND length=$LENGTH rep=$REP rc=$rc"
emit "KNOBS_LINE_PRESENT=$kn_present"
emit "KNOB_TOKEN=$kn_tok"
emit "EXPECT_KNOB_TOKEN=GGML_GAUDI_Q8_KXN=(unset)"

case "$KIND" in
    bench|bench1b)
        row=$(grep -aE "\|[[:space:]]*pp${LENGTH}[[:space:]]*\|" "$TMP" 2>/dev/null | tail -1 | tr -d '\r')
        row_ts=""
        row_spr=""
        if [ -n "$row" ]; then
            field=$(printf '%s' "$row" | awk -F'|' '{print $(NF-1)}' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
            row_ts=$(printf '%s' "$field" | awk '{print $1}')
            row_spr=$(printf '%s' "$field" | awk '{print $3}')
        fi
        case "$row_ts" in
            ''|*[!0-9.]*|*.*.*) row_empty=yes; row_ts=""; row_spr="" ;;
            *) row_empty=no ;;
        esac
        if [ "$row_empty" = yes ] && [ "$rc" = 0 ]; then rc=9; fi
        emit "RESULT_ROW=$row"
        emit "RESULT_TS=$row_ts"
        emit "RESULT_SPREAD=$row_spr"
        emit "RESULT_EMPTY=$row_empty"
        ;;
    trace)
        eng=$(grep -ac 'mme-mulmat seam: Q8 strip ENGAGED' "$TMP" 2>/dev/null || true); eng=${eng:-0}
        ref=$(grep -ac 'mme-mulmat seam: Q8 strip claim refused' "$TMP" 2>/dev/null || true); ref=${ref:-0}
        tot=$(grep -ac 'mme-mulmat seam: Q8 strip' "$TMP" 2>/dev/null || true); tot=${tot:-0}
        reasons=$(grep -a 'mme-mulmat seam: Q8 strip claim refused' "$TMP" 2>/dev/null \
            | sed -E 's/.*refused [^ ]+ \(([^)]*)\).*/\1/' | sort | uniq -c \
            | sed 's/^ *//' | tr '\n' ';' | sed 's/;$//')
        [ -n "$reasons" ] || reasons="(none)"
        emit "TRACE engaged=$eng refused=$ref q8_strip_lines=$tot reasons=$reasons"
        ;;
    text)
        emit "TEXT_FILE tag=$STAGE path=$TEXTF sha256=$tsha bytes=$tbytes empty=$tempty"
        emit "TEXT_FILES tag=$STAGE stdout=$OUTF stderr=$ERRF"
        ;;
    ops)
        opp=$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$TMP" 2>/dev/null | tail -1 | cut -d' ' -f1 | cut -d/ -f1)
        opt=$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$TMP" 2>/dev/null | tail -1 | cut -d' ' -f1 | cut -d/ -f2)
        emit "OPS passed=${opp:-empty} total=${opt:-empty}"
        ;;
esac

cat "$TMP"
exit "$rc"
