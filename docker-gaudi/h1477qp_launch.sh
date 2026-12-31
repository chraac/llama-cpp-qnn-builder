#!/bin/bash
# h1477qp Q8 strip pair-pass / SRAM-B opt-in A/B launcher (dev box; one card
# owner).
#
# Compares the SAME lane binary with the opt-in knobs unset vs ON (so every
# host/launcher change is cancelled by construction):
#   off                          lane binary, GGML_GAUDI_Q8_KXN_PAIR and
#                                GGML_GAUDI_Q8_KXN_SRAM both unset (shipped path)
#   pair_hbm_<w>                 Q8_KXN_PAIR=1 + Q4_KXN_STRIP_ROWS=<w>
#   pair_sram_<w>                + Q8_KXN_SRAM=<MiB> (pair B in reserved SRAM)
#   ctrl_<kind>                  optional base-dev control tree, flagless
#                                default (proves the lane knob-OFF path did
#                                not regress the base dev default)
# H1477QP_VARIANTS selects the strip widths (comma/space list, default w1024,
# each of w512 w1024 w2048; the pair_sram MiB defaults to 40/24/40, override
# with H1477QP_SRAM_MIB). The 27B Q8 train runs pp32 pp64 pp128 pp256 pp512
# tg64; 1B Q8_0 guards pp1b32 pp1b512 tg1b16.
#
# Ordering: the correctness stage runs FIRST and stops the plan on any failure:
#   ops (MUL_MAT battery 808/808), text327 (greedy 64 tokens, 327-token prompt),
#   trace (llama-perplexity c512 1-chunk corpus, CLAIM_TRACE=1: strip / pair /
#   SRAM-B markers + PPL). `all` runs correctness then the interleaved perf
#   arms; `correctness`, `perf`, `list`, `<stage>`, `summary` are supported.
#
# Isolated remote dir ~/gaudi-device-q8psram-prod (never ~/gaudi-device) and
# compose project gaudi-q8psram-prod, so the slot, logs and containers cannot
# collide with another lane. The arm script + trace corpus are uploaded to the
# remote run_logs/ and invoked by absolute path; nothing is written into either
# local build tree.
#
# Logs: ${H1477QP_OUT:-run_logs/gaudi/device/h1477qp}/
#   <stage>.<rev>.log        canonical per-arm raw log
#   <stage>.run_device.log   ssh/compose console capture
#   record_<stage>.txt       per-arm record (knobs, result, resets, gates)
#   text327_*.{txt,stdout.txt,stderr.txt}
#   preflight_<side>.log, launch_<stage>.log, summary.txt
#
# Lock: /tmp/gaudi_card.lock on the card host, taken with mkdir and released
# with rmdir on every exit path; never removes a lock it did not create.
#
# Env: H1477QP_HOST (chraac@192.168.1.115), H1477QP_TIMEOUT_S (1800),
# H1477QP_LOCK_WAIT_S (120), H1477QP_LOCK_POLL_S (10), H1477QP_VARIANTS
# (w1024), H1477QP_SRAM_MIB (per-variant default), H1477QP_PROD_TREE
# (build_gaudi_q8psram_prod), H1477QP_CTRL_TREE (build_gaudi_q8psram_ctrl),
# H1477QP_RUNTIME_TREE (build_gaudi), H1477QP_OUT (run_logs/gaudi/device/h1477qp).
#
# Exit codes: 0 complete, 1 arm failed / gate FAIL, 2 usage, 3 card busy,
# 4 card reset, 5 lock not acquired, 6 hard fault, 7 raw log missing,
# 8 gate FAIL.
set -u
cd "$(dirname "$0")/.." || exit 1
_script_dir="$(cd docker-gaudi && pwd)"

HOST="${H1477QP_HOST:-chraac@192.168.1.115}"
OUT="${H1477QP_OUT:-run_logs/gaudi/device/h1477qp}"
LOG="$OUT/launch_${1:-none}.log"
ARM_LOCAL="$_script_dir/h1477qp_arm.sh"
CORPUS_LOCAL="$_script_dir/h1477u4_trace_corpus.txt"
TIMEOUT_S="${H1477QP_TIMEOUT_S:-1800}"
LOCK_WAIT_S="${H1477QP_LOCK_WAIT_S:-120}"
LOCK_POLL_S="${H1477QP_LOCK_POLL_S:-10}"
FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|Going to reset|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|kernel object md5 mismatch|slot tree does not match|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed|DEVICE FAULT'
TREE_PROD_NAME="${H1477QP_PROD_TREE:-build_gaudi_q8psram_prod}"
TREE_CTRL_NAME="${H1477QP_CTRL_TREE:-build_gaudi_q8psram_ctrl}"
TREE_RUNTIME_NAME="${H1477QP_RUNTIME_TREE:-build_gaudi}"
mkdir -p "$OUT" 2>/dev/null || true

say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }

# ------------------------------------------------------------ variants / stages
VARIANT_LIST="${H1477QP_VARIANTS:-w1024}"
VARIANTS=()
for _v in $(printf '%s' "$VARIANT_LIST" | tr ',' ' '); do
    case "$_v" in
        w512|w1024|w2048) VARIANTS+=("$_v") ;;
        *) echo "usage: unknown H1477QP_VARIANTS entry '$_v' (allowed: w512 w1024 w2048)" >&2; exit 2 ;;
    esac
done
[ "${#VARIANTS[@]}" -gt 0 ] || { echo "usage: H1477QP_VARIANTS is empty" >&2; exit 2; }

mib_for_variant() {
    if [ -n "${H1477QP_SRAM_MIB:-}" ]; then
        echo "$H1477QP_SRAM_MIB"
        return
    fi
    case "$1" in
        w512)  echo 40 ;;
        w1024) echo 24 ;;
        w2048) echo 40 ;;
    esac
}
rows_of_variant() { echo "${1#w}"; }

# The optional base-dev control tree only adds stages when it exists locally.
HAVE_CTRL=0
if [ -d "$TREE_CTRL_NAME" ] && [ -s "$TREE_CTRL_NAME/q8psram_ctrl_rev.txt" ]; then
    HAVE_CTRL=1
fi

CORR_STAGES=(ops_off)
for _v in "${VARIANTS[@]}"; do CORR_STAGES+=("ops_pair_hbm_$_v" "ops_pair_sram_$_v"); done
CORR_STAGES+=(text327_off)
for _v in "${VARIANTS[@]}"; do CORR_STAGES+=("text327_pair_hbm_$_v" "text327_pair_sram_$_v"); done
CORR_STAGES+=(trace_off)
for _v in "${VARIANTS[@]}"; do CORR_STAGES+=("trace_pair_hbm_$_v" "trace_pair_sram_$_v"); done
PERF_STAGES=()
for _kind in pp32 pp64 pp128 pp256 pp512 tg64 pp1b32 pp1b512 tg1b16; do
    if [ "$HAVE_CTRL" = 1 ]; then
        case "$_kind" in pp32|pp512|tg64) PERF_STAGES+=("ctrl_$_kind") ;; esac
    fi
    PERF_STAGES+=("${_kind}_off")
    for _v in "${VARIANTS[@]}"; do
        PERF_STAGES+=("${_kind}_pair_hbm_$_v" "${_kind}_pair_sram_$_v")
    done
done
ALL_STAGES=("${CORR_STAGES[@]}" "${PERF_STAGES[@]}")

STAGE="${1:-}"
case "$STAGE" in
    all|correctness|perf|summary) ;;
    list)
        printf '%s\n' "${ALL_STAGES[@]}"
        exit 0 ;;
    "")
        echo "usage: $0 all|correctness|perf|list|<stage>|summary" >&2
        echo "stages: ${ALL_STAGES[*]}" >&2
        exit 2 ;;
    *)
        _found=0
        for _s in "${ALL_STAGES[@]}"; do
            [ "$_s" = "$STAGE" ] && _found=1 && break
        done
        if [ "$_found" != 1 ]; then
            echo "usage: $0 all|correctness|perf|list|<stage>|summary" >&2
            echo "stages: ${ALL_STAGES[*]}" >&2
            exit 2
        fi ;;
esac

# ------------------------------------------------------------ stage helpers
stage_side() {
    case "$1" in
        ctrl_*) echo ctrl ;;
        *_off) echo off ;;
        *_pair_hbm_w*) echo pair_hbm ;;
        *_pair_sram_w*) echo pair_sram ;;
        *) echo unknown ;;
    esac
}
stage_kind() {
    case "$1" in
        ctrl_*) echo "${1#ctrl_}" ;;
        *_off) echo "${1%_off}" ;;
        *_pair_hbm_w*) echo "${1%_pair_hbm_w*}" ;;
        *_pair_sram_w*) echo "${1%_pair_sram_w*}" ;;
        *) echo "" ;;
    esac
}
stage_variant() {
    case "$1" in
        *_pair_hbm_w*) echo "w${1##*_pair_hbm_w}" ;;
        *_pair_sram_w*) echo "w${1##*_pair_sram_w}" ;;
        *) echo "" ;;
    esac
}
stage_rows() {
    local v
    v="$(stage_variant "$1")"
    [ -n "$v" ] && rows_of_variant "$v" || echo ""
}
stage_sram_mib() {
    local v
    v="$(stage_variant "$1")"
    [ -n "$v" ] && mib_for_variant "$v" || echo ""
}
stage_src_tree() {
    if [ "$(stage_side "$1")" = ctrl ]; then echo "$TREE_CTRL_NAME"; else echo "$TREE_PROD_NAME"; fi
}
stage_rev() {
    if [ "$(stage_side "$1")" = ctrl ]; then
        head -n 1 "$TREE_CTRL_NAME/q8psram_ctrl_rev.txt" 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g'
    else
        head -n 1 "$TREE_PROD_NAME/q8psram_prod_rev.txt" 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g'
    fi
}

# ------------------------------------------------------------ summary only
ts_num() { case "$1" in ''|*[!0-9.]*|*.*.*) return 1 ;; *) return 0 ;; esac; }
rec_val() {
    local rec="$OUT/record_$1.txt"
    if [ -f "$rec" ]; then sed -n "s/^$2=//p" "$rec" | head -1 | tr -d '\r'; fi
}
pair_line() { # <label> <old-arm> <new-arm>
    local label=$1 oa=$2 na=$3 o n od nd diff
    o=$(rec_val "$oa" result_ts); n=$(rec_val "$na" result_ts)
    od=$(rec_val "$oa" result_spread); nd=$(rec_val "$na" result_spread)
    if ! ts_num "$o" && ! ts_num "$n"; then
        echo "$label | old=$o new=$n | REFUSE: both results empty"; return
    fi
    if ! ts_num "$o" || ! ts_num "$n"; then
        echo "$label | old=${o:-empty} new=${n:-empty} | NOT COMPARABLE: missing/empty result"; return
    fi
    if ! awk -v a="$o" -v b="$n" 'BEGIN{exit !(a>0 && b>0)}'; then
        echo "$label | old=$o new=$n | REFUSE: non-positive result"; return
    fi
    diff=$(awk -v a="$o" -v b="$n" 'BEGIN{printf "%+.2f", (b/a-1)*100}')
    echo "$label | off=$o +- ${od:-?} | on=$n +- ${nd:-?} | on vs off $diff %"
}
summarize() {
    local sfile="$OUT/summary.txt"
    local emit
    emit() { printf '%s\n' "$*" | tee -a "$sfile"; }
    : > "$sfile"
    emit "=== h1477qp summary $(date -u +%FT%TZ) prod=$TREE_PROD_NAME@$(stage_rev pp32_off) ctrl=$TREE_CTRL_NAME@$(stage_rev ctrl_pp32) variants=${VARIANTS[*]} ==="
    emit "base env: GGML_GAUDI_BATCH=1, GGML_GAUDI_LAUNCH_TIMING=1 explicit; pass cache default ON; off = both Q8 knobs unset"
    for _v in "${VARIANTS[@]}"; do
        emit "variant $_v: strip_rows=$(rows_of_variant "$_v") pair_sram_mib=$(mib_for_variant "$_v")"
    done
    local _st _n
    for _st in "${ALL_STAGES[@]}"; do
        if [ -f "$OUT/record_${_st}.txt" ]; then
            emit "arm $_st side=$(stage_side "$_st") kind=$(stage_kind "$_st") variant=$(stage_variant "$_st")"
            emit "  knobs: pair=$(rec_val "$_st" knobs_pair_token) sram=$(rec_val "$_st" knobs_sram_token) rows=$(rec_val "$_st" knobs_rows_token) q8_kxn=$(rec_val "$_st" knobs_q8_token) batch=$(rec_val "$_st" knobs_batch_token) timing=$(rec_val "$_st" knobs_timing_token) claim_trace=$(rec_val "$_st" knobs_trace_token)"
            emit "  rc=$(rec_val "$_st" rc) resets=$(rec_val "$_st" resets_before)->$(rec_val "$_st" resets_after) obj_md5=$(rec_val "$_st" kernel_obj_md5) lib_md5=$(rec_val "$_st" lib_md5) fault_lines=$(rec_val "$_st" fault_lines)"
            case "$(stage_kind "$_st")" in
                ops)
                    emit "  ops: passed=$(rec_val "$_st" ops_passed) total=$(rec_val "$_st" ops_total)" ;;
                text327)
                    emit "  text: sha256=$(rec_val "$_st" text_sha256) bytes=$(rec_val "$_st" text_bytes) empty=$(rec_val "$_st" text_empty)" ;;
                trace)
                    emit "  trace: ppl=$(rec_val "$_st" ppl_final) strip_engaged=$(rec_val "$_st" ops_engaged) pair_engaged=$(rec_val "$_st" ops_pair_engaged) sram_b_lines=$(rec_val "$_st" sram_b_markers) sram_b_claim=$(rec_val "$_st" sram_b_claim_lines)" ;;
                *)
                    emit "  bench: t/s=$(rec_val "$_st" result_ts) spread=$(rec_val "$_st" result_spread) row=$(rec_val "$_st" result_row)" ;;
            esac
        else
            emit "arm $_st: NOT RUN"
        fi
    done
    emit ""
    emit "--- correctness comparisons ---"
    emit "ops off: passed=$(rec_val ops_off ops_passed)/$(rec_val ops_off ops_total) rc=$(rec_val ops_off rc)"
    for _v in "${VARIANTS[@]}"; do
        emit "ops pair_hbm_$_v: passed=$(rec_val "ops_pair_hbm_$_v" ops_passed)/$(rec_val "ops_pair_hbm_$_v" ops_total) rc=$(rec_val "ops_pair_hbm_$_v" rc)"
        emit "ops pair_sram_$_v: passed=$(rec_val "ops_pair_sram_$_v" ops_passed)/$(rec_val "ops_pair_sram_$_v" ops_total) rc=$(rec_val "ops_pair_sram_$_v" rc)"
    done
    local t0="$OUT/text327_off.txt" tsha0=""
    if [ -f "$t0" ] && [ -s "$t0" ]; then
        tsha0=$(sha256sum "$t0" | awk '{print $1}')
        emit "text327 reference off sha256=$tsha0 bytes=$(wc -c < "$t0" | tr -d ' ')"
        local _arm _tf _tsha _b
        for _v in "${VARIANTS[@]}"; do
            for _arm in "text327_pair_hbm_$_v" "text327_pair_sram_$_v"; do
                _tf="$OUT/${_arm}.txt"
                if [ -f "$_tf" ] && [ -s "$_tf" ]; then
                    _tsha=$(sha256sum "$_tf" | awk '{print $1}')
                    _b=$(wc -c < "$_tf" | tr -d ' ')
                    if [ "$_tsha" = "$tsha0" ]; then
                        emit "text327 $_arm vs off: TEXT_MATCH sha256=$_tsha bytes=$_b"
                    else
                        emit "text327 $_arm vs off: TEXT_MISMATCH off=$tsha0 on=$_tsha/$_b (see llama-perplexity trace PPL below; verify with llama-perplexity both arms per standing rule)"
                    fi
                else
                    emit "text327 $_arm: NOT COMPARABLE (missing/empty text file)"
                fi
            done
        done
        if [ "$HAVE_CTRL" = 1 ]; then
            if [ -f "$OUT/text327_ctrl.txt" ]; then
                emit "text327 ctrl: sha256=$(sha256sum "$OUT/text327_ctrl.txt" | awk '{print $1}') (optional)"
            fi
        fi
    else
        emit "text327 off | NOT COMPARABLE (missing/empty reference text)"
    fi
    emit "trace PPL / markers: off ppl=$(rec_val trace_off ppl_final) eng=$(rec_val trace_off ops_engaged) pair=$(rec_val trace_off ops_pair_engaged) sram=$(rec_val trace_off sram_b_markers)"
    for _v in "${VARIANTS[@]}"; do
        emit "trace pair_hbm_$_v: ppl=$(rec_val "trace_pair_hbm_$_v" ppl_final) eng=$(rec_val "trace_pair_hbm_$_v" ops_engaged) pair=$(rec_val "trace_pair_hbm_$_v" ops_pair_engaged) sram=$(rec_val "trace_pair_hbm_$_v" sram_b_markers)"
        emit "trace pair_sram_$_v: ppl=$(rec_val "trace_pair_sram_$_v" ppl_final) eng=$(rec_val "trace_pair_sram_$_v" ops_engaged) pair=$(rec_val "trace_pair_sram_$_v" ops_pair_engaged) sram=$(rec_val "trace_pair_sram_$_v" sram_b_markers) sram_b_claim=$(rec_val "trace_pair_sram_$_v" sram_b_claim_lines)"
    done
    emit ""
    emit "--- performance (opt-in vs lane off; t/s; ms/tok = 1000/t/s) ---"
    for _v in "${VARIANTS[@]}"; do
        for _kind in pp32 pp64 pp128 pp256 pp512 tg64 pp1b32 pp1b512 tg1b16; do
            emit "$(pair_line "${_kind}/$_v pair_hbm" "${_kind}_off" "${_kind}_pair_hbm_$_v")"
            emit "$(pair_line "${_kind}/$_v pair_sram" "${_kind}_off" "${_kind}_pair_sram_$_v")"
        done
    done
    if [ "$HAVE_CTRL" = 1 ]; then
        emit ""
        emit "--- flagless default check (lane off vs base-dev control tree) ---"
        for _kind in pp32 pp512 tg64; do
            emit "$(pair_line "flagless $_kind" "ctrl_$_kind" "${_kind}_off")"
        done
    fi
    emit ""
    emit "summary written: $sfile"
}
if [ "$STAGE" = summary ]; then
    summarize
    exit 0
fi

# ------------------------------------------------------------ local gates
[ -f "$ARM_LOCAL" ] || { echo "gate: missing arm script: $ARM_LOCAL" >&2; exit 1; }
[ -f "$CORPUS_LOCAL" ] || { echo "gate: missing trace corpus: $CORPUS_LOCAL" >&2; exit 1; }
TREE_PROD="$(cd "$TREE_PROD_NAME" 2>/dev/null && pwd)" || { echo "gate: prod build tree missing: $TREE_PROD_NAME" >&2; exit 1; }
TREE_RUNTIME="$(cd "$TREE_RUNTIME_NAME" 2>/dev/null && pwd)" || { echo "gate: runtime tree missing: $TREE_RUNTIME_NAME" >&2; exit 1; }
TREE_PROD="${TREE_PROD%/}"
TREE_RUNTIME="${TREE_RUNTIME%/}"
TREE_CTRL=""
if [ "$HAVE_CTRL" = 1 ]; then
    TREE_CTRL="$(cd "$TREE_CTRL_NAME" 2>/dev/null && pwd)" || { echo "gate: ctrl build tree missing: $TREE_CTRL_NAME" >&2; exit 1; }
    TREE_CTRL="${TREE_CTRL%/}"
fi
for f in llama-bench llama-cli test-backend-ops gaudi-bringup llama-perplexity libggml-gaudi.so kernels/dequant_q8_0_f16_gaudi2.o; do
    [ -f "$TREE_PROD/$f" ] || { echo "gate: prod tree lacks $f" >&2; exit 1; }
done
if [ "$HAVE_CTRL" = 1 ]; then
    for f in llama-bench llama-cli test-backend-ops gaudi-bringup llama-perplexity libggml-gaudi.so kernels/dequant_q8_0_f16_gaudi2.o; do
        [ -f "$TREE_CTRL/$f" ] || { echo "gate: ctrl tree lacks $f" >&2; exit 1; }
    done
fi
PROD_REV="$(stage_rev pp32_off)"
[ -n "$PROD_REV" ] || { echo "gate: prod rev file missing/empty ($TREE_PROD/q8psram_prod_rev.txt)" >&2; exit 1; }
PROD_OBJ_MD5="$(md5sum "$TREE_PROD/kernels/dequant_q8_0_f16_gaudi2.o" | awk '{print $1}')"
PROD_LIB_MD5="$(md5sum "$TREE_PROD/libggml-gaudi.so" | awk '{print $1}')"
CTRL_REV=""
CTRL_OBJ_MD5=""
CTRL_LIB_MD5=""
if [ "$HAVE_CTRL" = 1 ]; then
    CTRL_REV="$(stage_rev ctrl_pp32)"
    [ -n "$CTRL_REV" ] || { echo "gate: ctrl rev file missing/empty" >&2; exit 1; }
    CTRL_OBJ_MD5="$(md5sum "$TREE_CTRL/kernels/dequant_q8_0_f16_gaudi2.o" | awk '{print $1}')"
    CTRL_LIB_MD5="$(md5sum "$TREE_CTRL/libggml-gaudi.so" | awk '{print $1}')"
fi
while read -r rf rmd5; do
    [ "$(md5sum "$TREE_RUNTIME/$rf" 2>/dev/null | awk '{print $1}')" = "$rmd5" ] \
        || { echo "gate: runtime source file $rf missing or md5 != $rmd5 ($TREE_RUNTIME)" >&2; exit 1; }
done <<'EOF'
libscal.so c129c138ad9df07dd62014fc3d47c62b
libhl_logger.so 0afab21ba68226c71d8489da66a609a4
kernels/tpc_func_lut.bin f1af3039183cfc49dccd48fc14bea483
kernels/tpc_func_lut32.bin b5de768aa9e215d7f063d477a32e02a8
EOF

side_md5_var() { # <side> <obj|lib|rev>
    case "$1:$2" in
        ctrl:obj) echo "$CTRL_OBJ_MD5" ;;
        ctrl:lib) echo "$CTRL_LIB_MD5" ;;
        ctrl:rev) echo "$CTRL_REV" ;;
        *:obj) echo "$PROD_OBJ_MD5" ;;
        *:lib) echo "$PROD_LIB_MD5" ;;
        *:rev) echo "$PROD_REV" ;;
    esac
}
side_tree_var() { if [ "$1" = ctrl ]; then echo "$TREE_CTRL"; else echo "$TREE_PROD"; fi; }
side_name() { if [ "$1" = ctrl ]; then echo "$TREE_CTRL_NAME"; else echo "$TREE_PROD_NAME"; fi; }

# ------------------------------------------------------------ lock handling
OUR_LOCK=0
lock_acquire() {
    local waited=0 ans
    while :; do
        ans=$(sshqn 'if [ ! -e /tmp/gaudi_card.lock ]; then mkdir /tmp/gaudi_card.lock 2>/dev/null && echo GOT || echo RACE; else echo HELD; fi' 2>/dev/null | tr -d '\r' | tail -1)
        case "$ans" in
            GOT) OUR_LOCK=1; return 0 ;;
            RACE) sleep 2 ;;
            HELD) [ "$waited" -ge "$LOCK_WAIT_S" ] && { say "STOP: card lock held ${LOCK_WAIT_S}s; not stealing the card"; return 1; }; say "WAIT: /tmp/gaudi_card.lock held; polling (waited ${waited}s, limit ${LOCK_WAIT_S}s)"; sleep "$LOCK_POLL_S"; waited=$((waited + LOCK_POLL_S)) ;;
            *) [ "$waited" -ge "$LOCK_WAIT_S" ] && { say "STOP: ssh/lock probe failed after ${waited}s"; return 1; }; sleep "$LOCK_POLL_S"; waited=$((waited + LOCK_POLL_S)) ;;
        esac
    done
}
lock_release() { if [ "$OUR_LOCK" = 1 ]; then sshqn 'rmdir /tmp/gaudi_card.lock 2>/dev/null || true' >/dev/null 2>&1; OUR_LOCK=0; fi; }
trap 'lock_release' EXIT
trap 'lock_release; exit 130' INT TERM

# ------------------------------------------------------------ ssh / sync
sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }
sshqn() { ssh -n -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }
reset_count() { sshqn "journalctl -k | tr -d '\r' | grep 'Successfully finished resetting' | wc -l" 2>/dev/null | tr -d '\r' | tail -1 | tr -d ' '; }
card_busy() { sshqn 'c=$(docker ps -q | wc -l); p=$(ps -eo comm= 2>/dev/null | grep -xE "llama-bench|llama-cli|llama-perplexity|llama-server|test-backend-ops|gaudi-bringup|p1_race.sh|p1_race" | tr "\n" " "); if [ "$c" != 0 ] || [ -n "$p" ]; then echo "busy: containers=$c procs=$p"; exit 0; fi; exit 1' 2>/dev/null; }
drop_page_cache() {
    ssh -n -o ConnectTimeout=180 -o BatchMode=yes "$HOST" 'python3 -c "
import os
root = os.path.expanduser(\"~/gaudi-device\")
for base, dirs, files in os.walk(root):
    for f in files:
        p = os.path.join(base, f)
        try:
            fd = os.open(p, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except OSError:
            pass
"' 2>/dev/null
}
_sync_to() { # <local-path> <remote-path>
    local src="${1%/}" dst="${2%/}"
    if command -v rsync >/dev/null 2>&1; then
        if [ -d "$src" ]; then
            if rsync -avc -e "ssh -o ConnectTimeout=15 -o BatchMode=yes" --rsync-path='cd / && rsync' \
                    --exclude='.*.swp' --exclude='models' "$src/" "$HOST:$dst/"; then
                return 0
            fi
        else
            if rsync -avc -e "ssh -o ConnectTimeout=15 -o BatchMode=yes" --rsync-path='cd / && rsync' \
                    "$src" "$HOST:$dst"; then
                return 0
            fi
        fi
        echo "rsync push to $HOST:$dst failed; retrying over the tar pipe" >&2
    fi
    local dst_parent dst_name src_name
    dst_parent="$(dirname "$dst")"
    dst_name="$(basename "$dst")"
    src_name="$(basename "$src")"
    local _swap=''
    if [ "$src_name" != "$dst_name" ]; then
        local _d="$dst_parent/$dst_name" _o="$dst_parent/$dst_name.old" _s="$dst_parent/$src_name"
        _swap=" && { if [ -e $_o ]; then if [ -d $_d ]; then rm -rf $_o; else mv $_o $_d || exit 1; fi; fi; }"
        _swap="$_swap && if [ -d $_d ]; then mv $_d $_o || exit 1; fi"
        _swap="$_swap && { mv $_s $_d || { [ -d $_o ] && mv $_o $_d; exit 1; }; }"
        _swap="$_swap && if [ -d $_o/models ]; then [ -e $_d/models ] && rm -rf $_d/models; mv $_o/models $_d/models || exit 1; fi"
        _swap="$_swap && rm -rf $_o"
    fi
    tar -C "$(dirname "$src")" --exclude="$src_name/models" -cf - "$src_name" \
        | sshq "mkdir -p $dst_parent && tar -C $dst_parent -xf -$_swap && { chmod -R +x $dst_parent/$dst_name 2>/dev/null || true; }"
}

_remote_dir='~/gaudi-device-q8psram-prod'
_remote_logs=''
resolve_remote() {
    local abs
    abs=$(sshqn "mkdir -p $_remote_dir && cd $_remote_dir && pwd" 2>/dev/null | tr -d '\r' | tail -1)
    [ -n "$abs" ] || { say "STOP: cannot resolve remote dir '$_remote_dir'"; return 1; }
    _remote_dir="$abs"
    _remote_logs="$_remote_dir/run_logs"
    return 0
}

stage_models() {
    local parent src m
    parent=$(sshqn "cd $_remote_dir/.. && pwd" 2>/dev/null | tr -d '\r' | tail -1)
    [ -n "$parent" ] || { say "STOP: cannot resolve parent of $_remote_dir"; return 1; }
    src="${H1477QP_MODELS_SRC:-$parent/gaudi-device/build_gaudi/models}"
    sshqn "mkdir -p '$_remote_dir/build_gaudi/models' '$_remote_logs'" >/dev/null 2>&1 || return 1
    for m in Qwen3.8-27B-q8.gguf meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf; do
        if ! sshqn "test -e '$_remote_dir/build_gaudi/models/$m'" 2>/dev/null; then
            sshqn "ln '$src/$m' '$_remote_dir/build_gaudi/models/$m' 2>/dev/null || cp --reflink=auto '$src/$m' '$_remote_dir/build_gaudi/models/$m'" \
                || { say "STOP: model staging failed for $m (src=$src)"; return 1; }
        fi
        sshqn "test -e '$_remote_dir/build_gaudi/models/$m'" 2>/dev/null \
            || { say "STOP: model missing after staging: $m"; return 1; }
        say "MODEL $(sshqn "ls -la '$_remote_dir/build_gaudi/models/$m'" 2>/dev/null | tr -d '\r' | tail -1)"
    done
    return 0
}

upload_arm() {
    sshqn "mkdir -p $_remote_logs" >/dev/null 2>&1 || return 1
    sshq "cat > $_remote_logs/h1477qp_arm.sh" < "$ARM_LOCAL" || return 1
    local lm rm
    lm=$(md5sum "$ARM_LOCAL" | awk '{print $1}')
    rm=$(sshqn "md5sum $_remote_logs/h1477qp_arm.sh" 2>/dev/null | awk '{print $1}' | tr -d '\r' | tail -1)
    [ "$lm" = "$rm" ] || { say "STOP: arm upload md5 mismatch local=$lm remote=$rm"; return 1; }
}

upload_corpus() {
    [ -f "$CORPUS_LOCAL" ] || { say "STOP: trace corpus missing locally ($CORPUS_LOCAL)"; return 1; }
    sshq "cat > $_remote_logs/h1477qp_trace_corpus.txt" < "$CORPUS_LOCAL" || return 1
    local lm rm
    lm=$(md5sum "$CORPUS_LOCAL" | awk '{print $1}')
    rm=$(sshqn "md5sum $_remote_logs/h1477qp_trace_corpus.txt" 2>/dev/null | awk '{print $1}' | tr -d '\r' | tail -1)
    [ "$lm" = "$rm" ] || { say "STOP: corpus upload md5 mismatch local=$lm remote=$rm"; return 1; }
    say "upload corpus md5=$rm"
}

sync_compose() {
    sshqn "mkdir -p $_remote_dir/docker-gaudi $_remote_logs" || return 1
    local f
    for f in docker-compose-run.yml docker-compose-profiling.yml run_in_container.sh; do
        _sync_to "$_script_dir/$f" "$_remote_dir/docker-gaudi/$f" || return 1
    done
}

remote_slot_md5() { # <path relative to slot>; ssh -n: never consume a caller loop's stdin
    ssh -n -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "md5sum $_remote_dir/build_gaudi/$1 2>/dev/null" 2>/dev/null | tr -d '\r' | awk '{print $1}' | tail -1
}

SYNC_PUSHED=0
sync_side() { # <prod|ctrl> <side-label>
    local tside=$1 label=$2 src name exp_obj exp_lib f lmd rmd need=0
    src="$(side_tree_var "$tside")"
    name="$(side_name "$tside")"
    exp_obj="$(side_md5_var "$tside" obj)"
    exp_lib="$(side_md5_var "$tside" lib)"
    for f in llama-bench llama-cli test-backend-ops gaudi-bringup llama-perplexity libggml-gaudi.so kernels/dequant_q8_0_f16_gaudi2.o; do
        lmd=$(md5sum "$src/$f" 2>/dev/null | awk '{print $1}')
        rmd=$(remote_slot_md5 "$f")
        if [ -z "$rmd" ] || [ "$lmd" != "$rmd" ]; then need=1; fi
    done
    if [ "$need" = 0 ]; then
        say "SYNC skip side=$label (slot matches $name)"
        ensure_remote_runtime || return 1
        return 0
    fi
    say "SYNC push side=$label tree=$name -> slot build_gaudi"
    _sync_to "$src/" "$_remote_dir/build_gaudi/" || { say "STOP: sync push failed ($name)"; return 1; }
    SYNC_PUSHED=1
    local lm_lib lm_obj lm_ppl lm_lb lm_cli lm_tbo lm_bu rm
    lm_lb=$(md5sum "$src/llama-bench" | awk '{print $1}')
    lm_cli=$(md5sum "$src/llama-cli" | awk '{print $1}')
    lm_tbo=$(md5sum "$src/test-backend-ops" | awk '{print $1}')
    lm_bu=$(md5sum "$src/gaudi-bringup" | awk '{print $1}')
    lm_ppl=$(md5sum "$src/llama-perplexity" | awk '{print $1}')
    lm_lib=$(md5sum "$src/libggml-gaudi.so" | awk '{print $1}')
    lm_obj=$(md5sum "$src/kernels/dequant_q8_0_f16_gaudi2.o" | awk '{print $1}')
    rm=$(remote_slot_md5 llama-bench); [ "$rm" = "$lm_lb" ] || { say "STOP: slot llama-bench md5=$rm expected=$lm_lb"; return 1; }
    rm=$(remote_slot_md5 llama-cli); [ "$rm" = "$lm_cli" ] || { say "STOP: slot llama-cli md5=$rm expected=$lm_cli"; return 1; }
    rm=$(remote_slot_md5 test-backend-ops); [ "$rm" = "$lm_tbo" ] || { say "STOP: slot test-backend-ops md5=$rm expected=$lm_tbo"; return 1; }
    rm=$(remote_slot_md5 gaudi-bringup); [ "$rm" = "$lm_bu" ] || { say "STOP: slot gaudi-bringup md5=$rm expected=$lm_bu"; return 1; }
    rm=$(remote_slot_md5 llama-perplexity); [ "$rm" = "$lm_ppl" ] || { say "STOP: slot llama-perplexity md5=$rm expected=$lm_ppl"; return 1; }
    rm=$(remote_slot_md5 libggml-gaudi.so); [ "$rm" = "$exp_lib" ] || { say "STOP: slot libggml-gaudi.so md5=$rm expected=$exp_lib"; return 1; }
    rm=$(remote_slot_md5 kernels/dequant_q8_0_f16_gaudi2.o); [ "$rm" = "$exp_obj" ] || { say "STOP: slot dequant object md5=$rm expected=$exp_obj"; return 1; }
    say "SYNC verified side=$label name=$name lib=$lm_lib obj=$lm_obj ppl=$lm_ppl"
    ensure_remote_runtime || return 1
    return 0
}

ensure_remote_runtime() {
    local rel md5f rm
    while read -r rel md5f; do
        [ -n "$rel" ] || continue
        rm=$(remote_slot_md5 "$rel")
        if [ "$rm" != "$md5f" ]; then
            say "RUNTIME upload $rel (slot=${rm:-missing} expected=$md5f)"
            sshq "cat > $_remote_dir/build_gaudi/$rel" < "$TREE_RUNTIME/$rel" || return 1
            rm=$(remote_slot_md5 "$rel")
            [ "$rm" = "$md5f" ] || { say "STOP: runtime file $rel md5=${rm:-missing} expected=$md5f"; return 1; }
        fi
        say "RUNTIME ok $rel md5=$rm"
    done <<'EOF'
libscal.so c129c138ad9df07dd62014fc3d47c62b
libhl_logger.so 0afab21ba68226c71d8489da66a609a4
kernels/tpc_func_lut.bin f1af3039183cfc49dccd48fc14bea483
kernels/tpc_func_lut32.bin b5de768aa9e215d7f063d477a32e02a8
EOF
    return 0
}

preflight_container() { # <label>
    local label=$1 out
    out=$(timeout 180 ssh -n -o ConnectTimeout=30 -o BatchMode=yes "$HOST" \
        "cd $_remote_dir/docker-gaudi && env TEST_BACKEND=GAUDI0 'TEST_OPS=ADD' GGML_GAUDI_LAUNCH=hlthunk docker compose -p gaudi-q8psram-prod -f docker-compose-run.yml --profile device run --rm -T gaudi-device bash -c 'ls -la /mnt/build_gaudi/models/Qwen3.8-27B-q8.gguf /mnt/build_gaudi/models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf /mnt/run_logs/h1477qp_arm.sh /mnt/run_logs/h1477qp_trace_corpus.txt /mnt/build_gaudi/llama-bench /mnt/build_gaudi/llama-cli /mnt/build_gaudi/test-backend-ops /mnt/build_gaudi/gaudi-bringup /mnt/build_gaudi/llama-perplexity /mnt/build_gaudi/libggml-gaudi.so /mnt/build_gaudi/libscal.so /mnt/build_gaudi/libhl_logger.so /mnt/build_gaudi/kernels/tpc_func_lut.bin /mnt/build_gaudi/kernels/tpc_func_lut32.bin /mnt/build_gaudi/kernels/dequant_q8_0_f16_gaudi2.o && echo CONTAINER_H1477QP_OK'" 2>&1)
    printf '%s\n' "$out" > "$OUT/preflight_${label}.log"
    case "$out" in
        *CONTAINER_H1477QP_OK*) say "PREFLIGHT side=$label container models/arm/binaries/runtime OK ($OUT/preflight_${label}.log)"; return 0 ;;
        *) say "STOP: container preflight failed side=$label ($OUT/preflight_${label}.log)"; return 1 ;;
    esac
}

# ------------------------------------------------------------ record / gate
ANSI_RE='s/\x1b\[[0-9;]*m//g'
knob_line_of() { # <raw-log>
    awk '!f && /\[gaudi-knobs\]/ { f=1; print; next }
         f { if ($0 ~ /^[ ]*(GGML_GAUDI_|GAUDI_)[A-Za-z0-9_]+=/) { print; next } exit }' \
        "$1" 2>/dev/null | sed -E "$ANSI_RE" | tr -d '\r' | tr '\n' ' ' | sed 's/ *$//'
}
bench_sel() { # <stage> -> llama-bench row label
    case "$(stage_kind "$1")" in
        pp512)   echo pp512 ;;
        pp32)    echo pp32 ;;
        pp64)    echo pp64 ;;
        pp128)   echo pp128 ;;
        pp256)   echo pp256 ;;
        pp1024)  echo pp1024 ;;
        tg64)    echo tg64 ;;
        pp1b32)  echo pp32 ;;
        pp1b512) echo pp512 ;;
        tg1b16)  echo tg16 ;;
        *)       echo "" ;;
    esac
}
bench_row() { grep -aE "\|[[:space:]]*$2[[:space:]]*\|" "$1" 2>/dev/null | tail -1 | tr -d '\r'; }
row_field() { printf '%s' "$1" | awk -F'|' '{print $(NF-1)}'; }
row_ts() { printf '%s' "$(row_field "$1")" | awk '{print $1}'; }
row_spread() { printf '%s' "$(row_field "$1")" | awk '{print $3}'; }

local_md5_list() { # <tree> -> 6 binary md5s (bench, cli, tbo, bringup, ppl, libggml-gaudi.so)
    ( cd "$1" && md5sum llama-bench llama-cli test-backend-ops gaudi-bringup llama-perplexity libggml-gaudi.so 2>/dev/null \
        | awk '{print $1}' | tr '\n' ' ' | sed 's/ *$//' )
}
raw_md5_6() {
    grep -a '^binary_md5:' "$1" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -6 \
        | tr '\n' ' ' | sed 's/ *$//'
}
knob_tok_of() { # <text> <name>
    printf '%s' "$1" | grep -aoE "${2}=(\(unset\)|[0-9]+|[A-Za-z_]+)" | head -1
}

write_record() { # <stage> <side> <rc> <r0> <r1> <elapsed> <raw> <clog>
    local st=$1 side=$2 rc=$3 r0=$4 r1=$5 elapsed=$6 raw=$7 clog=$8
    local kind kn_line="" kn_q8="" kn_pair="" kn_sram="" kn_rows="" kn_batch="" kn_timing="" kn_trace=""
    local arm_env="" libmd5="" objmd5="" row="" sel="" ts="" spr="" empty=na
    local oeng=0 openg=0 osram=0 osram_on=0 opp=na opt=na
    local tf="" tbytes=na tsha=na tempty=na pfl="" pfval="" pcc=na fault_n=0 err_n=0
    kind="$(stage_kind "$st")"
    kn_line="$(knob_line_of "$raw")"
    arm_env="$(grep -a '^ARM_ENV_ECHO ' "$raw" 2>/dev/null | head -1 | tr -d '\r')"
    kn_q8="$(knob_tok_of "$kn_line" GGML_GAUDI_Q8_KXN)"
    [ -n "$kn_q8" ] || kn_q8="$(knob_tok_of "$(cat "$raw" 2>/dev/null)" GGML_GAUDI_Q8_KXN)"
    kn_pair="$(knob_tok_of "$kn_line" GGML_GAUDI_Q8_KXN_PAIR)"
    [ -n "$kn_pair" ] || kn_pair="$(knob_tok_of "$(cat "$raw" 2>/dev/null)" GGML_GAUDI_Q8_KXN_PAIR)"
    kn_sram="$(knob_tok_of "$kn_line" GGML_GAUDI_Q8_KXN_SRAM)"
    [ -n "$kn_sram" ] || kn_sram="$(knob_tok_of "$(cat "$raw" 2>/dev/null)" GGML_GAUDI_Q8_KXN_SRAM)"
    kn_rows="$(knob_tok_of "$kn_line" GGML_GAUDI_Q4_KXN_STRIP_ROWS)"
    [ -n "$kn_rows" ] || kn_rows="$(knob_tok_of "$(cat "$raw" 2>/dev/null)" GGML_GAUDI_Q4_KXN_STRIP_ROWS)"
    kn_batch="$(knob_tok_of "$kn_line" GGML_GAUDI_BATCH)"
    [ -n "$kn_batch" ] || kn_batch="$(knob_tok_of "$(cat "$raw" 2>/dev/null)" GGML_GAUDI_BATCH)"
    kn_timing="$(knob_tok_of "$kn_line" GGML_GAUDI_LAUNCH_TIMING)"
    [ -n "$kn_timing" ] || kn_timing="$(knob_tok_of "$(cat "$raw" 2>/dev/null)" GGML_GAUDI_LAUNCH_TIMING)"
    kn_trace="$(knob_tok_of "$kn_line" GGML_GAUDI_CLAIM_TRACE)"
    [ -n "$kn_trace" ] || kn_trace="$(knob_tok_of "$(cat "$raw" 2>/dev/null)" GGML_GAUDI_CLAIM_TRACE)"
    libmd5="$(grep -a '^binary_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | sed -n '6p')"
    objmd5="$(grep -a '^kernel_obj_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)"
    oeng=$(grep -ac 'mme-mulmat seam: Q8 strip ENGAGED' "$raw" 2>/dev/null || true); oeng=${oeng:-0}
    openg=$(grep -ac 'mme-mulmat seam: Q8 strip pair ENGAGED' "$raw" 2>/dev/null || true); openg=${openg:-0}
    osram=$(grep -ac 'SRAM B' "$raw" 2>/dev/null || true); osram=${osram:-0}
    osram_on=$(grep -ac 'sram_b ON' "$raw" 2>/dev/null || true); osram_on=${osram_on:-0}
    case "$kind" in
        text327)
            tf="$OUT/${st}.txt"
            if [ -f "$tf" ]; then
                tbytes=$(wc -c < "$tf" | tr -d ' ')
                tsha=$(sha256sum "$tf" | awk '{print $1}')
                if [ "${tbytes:-0}" -eq 0 ]; then tempty=yes; else tempty=no; fi
            else tbytes=0; tsha=missing; tempty=yes; fi ;;
        ops)
            opp=$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$raw" 2>/dev/null | tail -1 | cut -d' ' -f1 | cut -d/ -f1)
            opt=$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$raw" 2>/dev/null | tail -1 | cut -d' ' -f1 | cut -d/ -f2)
            [ -n "$opp" ] || opp=empty
            [ -n "$opt" ] || opt=empty ;;
        trace)
            local _pbody
            _pbody=$(awk '/^SUMMARY arm=/{exit} {print}' "$raw" 2>/dev/null)
            pfl=$(printf '%s\n' "$_pbody" | grep -a 'Final estimate: PPL' 2>/dev/null | sed -E "$ANSI_RE" | tr -d '\r' | tail -1)
            if [ -n "$pfl" ]; then pfval=$(printf '%s' "$pfl" | sed -nE 's/.*PPL = ([0-9.]+).*/\1/p'); fi
            pcc=$(printf '%s\n' "$_pbody" | grep -aoE '\[[0-9]+\][0-9]+\.[0-9]+,' 2>/dev/null | wc -l | tr -d ' ') ;;
        *)
            sel="$(bench_sel "$st")"
            if [ -n "$sel" ]; then
                row="$(bench_row "$raw" "$sel")"
                if [ -n "$row" ]; then ts="$(row_ts "$row")"; spr="$(row_spread "$row")"; fi
                if ts_num "$ts"; then empty=no; else empty=yes; ts=""; spr=""; fi
            fi ;;
    esac
    fault_n=0
    local f _n
    for f in "$raw" "$clog"; do
        if [ -f "$f" ]; then
            _n=$(grep -acE "$FAULT_RE" "$f" 2>/dev/null || true); _n=${_n:-0}
            fault_n=$(( fault_n + _n ))
        fi
    done
    err_n=$(grep -aE '(^|[^A-Za-z])(FAIL|ERROR)([^A-Za-z]|$)' "$raw" 2>/dev/null | grep -av '^ERROR_LINES=' | wc -l | tr -d ' ')
    err_n=${err_n:-0}
    {
        echo "arm=$st"
        echo "side=$side"
        echo "kind=$kind"
        echo "variant=$(stage_variant "$st")"
        echo "rc=$rc"
        echo "resets_before=$r0"
        echo "resets_after=$r1"
        echo "elapsed_s=$elapsed"
        echo "fault_lines=$fault_n"
        echo "error_lines=$err_n"
        echo "knobs_line_present=$([ -n "$kn_line" ] && echo yes || echo no)"
        echo "knobs_q8_token=$kn_q8"
        echo "knobs_pair_token=$kn_pair"
        echo "knobs_sram_token=$kn_sram"
        echo "knobs_rows_token=$kn_rows"
        echo "knobs_batch_token=$kn_batch"
        echo "knobs_timing_token=$kn_timing"
        echo "knobs_trace_token=$kn_trace"
        echo "knobs_line=$kn_line"
        echo "arm_env_echo=$arm_env"
        echo "kernel_obj_md5=$objmd5"
        echo "lib_md5=$libmd5"
        echo "result_row=$row"
        echo "result_ts=$ts"
        echo "result_spread=$spr"
        echo "result_empty=$empty"
        echo "ops_passed=$opp"
        echo "ops_total=$opt"
        echo "ops_engaged=$oeng"
        echo "ops_pair_engaged=$openg"
        echo "sram_b_markers=$osram"
        echo "sram_b_claim_lines=$osram_on"
        echo "ppl_final_line=$pfl"
        echo "ppl_final=$pfval"
        echo "ppl_chunk_count=$pcc"
        echo "text_path=$tf"
        echo "text_sha256=$tsha"
        echo "text_bytes=$tbytes"
        echo "text_empty=$tempty"
        echo "raw_log=$raw"
        echo "console_log=$clog"
    } > "$OUT/record_${st}.txt"
}

arm_gate() { # <stage> <raw> <clog>; prints reason on fail
    local st=$1 raw=$2 clog=$3
    local side kind var src rev exp_obj exp_lib lm rm
    side="$(stage_side "$st")"
    kind="$(stage_kind "$st")"
    var="$(stage_variant "$st")"
    [ -s "$raw" ] || { echo "raw log missing/empty: $raw"; return 1; }
    local endline endrc
    endline=$(grep -a "^--- END $st rc=" "$raw" 2>/dev/null | tail -1 | tr -d '\r')
    [ -n "$endline" ] || { echo "no '--- END $st rc=' line"; return 1; }
    endrc=${endline##*rc=}; endrc=${endrc%% *}
    [ "$endrc" = 0 ] || { echo "arm END rc=$endrc"; return 1; }
    src="$(stage_src_tree "$st")"
    rev="$(stage_rev "$st")"
    local got_src got_rev
    got_src=$(grep -a '^source_tree:' "$raw" 2>/dev/null | head -1 | sed 's/^source_tree:[[:space:]]*//' | tr -d '\r')
    [ "$got_src" = "$src" ] || { echo "source_tree '$got_src' != '$src'"; return 1; }
    got_rev=$(grep -a '^source_rev:' "$raw" 2>/dev/null | head -1 | sed 's/^source_rev:[[:space:]]*//' | tr -d '\r')
    [ "$got_rev" = "$rev" ] || { echo "source_rev '$got_rev' != '$rev'"; return 1; }
    exp_obj="$(side_md5_var "$side" obj)"
    exp_lib="$(side_md5_var "$side" lib)"
    local got_obj got_lib
    got_obj=$(grep -a '^kernel_obj_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
    [ "$got_obj" = "$exp_obj" ] || { echo "kernel object md5 '$got_obj' != $exp_obj"; return 1; }
    got_lib=$(grep -a '^binary_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | sed -n '6p')
    [ "$got_lib" = "$exp_lib" ] || { echo "libggml-gaudi.so md5 '$got_lib' != $exp_lib"; return 1; }
    lm="$(local_md5_list "$(side_tree_var "$side")")"
    rm="$(raw_md5_6 "$raw")"
    if [ -z "$lm" ] || [ "$lm" != "$rm" ]; then
        echo "binary md5 mismatch side=$side (local '$lm' raw '$rm')"; return 1
    fi
    local kn_line kn_q8 kn_pair kn_sram kn_rows kn_batch kn_tim kn_trace
    kn_line=$(knob_line_of "$raw")
    kn_q8=$(knob_tok_of "$kn_line" GGML_GAUDI_Q8_KXN)
    [ -n "$kn_q8" ] || kn_q8=$(knob_tok_of "$(cat "$raw" 2>/dev/null)" GGML_GAUDI_Q8_KXN)
    kn_pair=$(knob_tok_of "$kn_line" GGML_GAUDI_Q8_KXN_PAIR)
    [ -n "$kn_pair" ] || kn_pair=$(knob_tok_of "$(cat "$raw" 2>/dev/null)" GGML_GAUDI_Q8_KXN_PAIR)
    kn_sram=$(knob_tok_of "$kn_line" GGML_GAUDI_Q8_KXN_SRAM)
    [ -n "$kn_sram" ] || kn_sram=$(knob_tok_of "$(cat "$raw" 2>/dev/null)" GGML_GAUDI_Q8_KXN_SRAM)
    kn_rows=$(knob_tok_of "$kn_line" GGML_GAUDI_Q4_KXN_STRIP_ROWS)
    [ -n "$kn_rows" ] || kn_rows=$(knob_tok_of "$(cat "$raw" 2>/dev/null)" GGML_GAUDI_Q4_KXN_STRIP_ROWS)
    kn_batch=$(knob_tok_of "$kn_line" GGML_GAUDI_BATCH)
    [ -n "$kn_batch" ] || kn_batch=$(knob_tok_of "$(cat "$raw" 2>/dev/null)" GGML_GAUDI_BATCH)
    kn_tim=$(knob_tok_of "$kn_line" GGML_GAUDI_LAUNCH_TIMING)
    [ -n "$kn_tim" ] || kn_tim=$(knob_tok_of "$(cat "$raw" 2>/dev/null)" GGML_GAUDI_LAUNCH_TIMING)
    kn_trace=$(knob_tok_of "$kn_line" GGML_GAUDI_CLAIM_TRACE)
    [ -n "$kn_trace" ] || kn_trace=$(knob_tok_of "$(cat "$raw" 2>/dev/null)" GGML_GAUDI_CLAIM_TRACE)
    [ -n "$kn_line" ] || { echo "no [gaudi-knobs] line"; return 1; }
    [ "$kn_batch" = "GGML_GAUDI_BATCH=1" ] || { echo "knobs tokens lack GGML_GAUDI_BATCH=1 (got '$kn_batch')"; return 1; }
    [ "$kn_tim" = "GGML_GAUDI_LAUNCH_TIMING=1" ] || { echo "knobs tokens lack GGML_GAUDI_LAUNCH_TIMING=1 (got '$kn_tim')"; return 1; }
    local exp_pair exp_sram exp_rows
    case "$side" in
        ctrl) exp_pair=""; exp_sram=""; exp_rows="" ;;
        off)  exp_pair="(unset)"; exp_sram="(unset)"; exp_rows="(unset)" ;;
        pair_hbm)
            exp_pair="1"; exp_sram="(unset)"; exp_rows="$(rows_of_variant "$var")" ;;
        pair_sram)
            exp_pair="1"; exp_sram="$(mib_for_variant "$var")"; exp_rows="$(rows_of_variant "$var")" ;;
    esac
    if [ "$side" != ctrl ]; then
        [ "$kn_q8" = "GGML_GAUDI_Q8_KXN=(unset)" ] || { echo "Q8_KXN token '$kn_q8' != GGML_GAUDI_Q8_KXN=(unset)"; return 1; }
        [ "$kn_pair" = "GGML_GAUDI_Q8_KXN_PAIR=$exp_pair" ] || { echo "pair token '$kn_pair' != GGML_GAUDI_Q8_KXN_PAIR=$exp_pair"; return 1; }
        [ "$kn_sram" = "GGML_GAUDI_Q8_KXN_SRAM=$exp_sram" ] || { echo "sram token '$kn_sram' != GGML_GAUDI_Q8_KXN_SRAM=$exp_sram"; return 1; }
        [ "$kn_rows" = "GGML_GAUDI_Q4_KXN_STRIP_ROWS=$exp_rows" ] || { echo "rows token '$kn_rows' != GGML_GAUDI_Q4_KXN_STRIP_ROWS=$exp_rows"; return 1; }
    fi
    case "$kind" in
        text327)
            local tf="$OUT/${st}.txt" bytes
            [ -s "$tf" ] || { echo "text file missing/empty: $tf"; return 1; }
            bytes=$(wc -c < "$tf" | tr -d ' ')
            [ "${bytes:-0}" -gt 0 ] || { echo "text file empty: $tf"; return 1; }
            grep -aq '^TEXT_FILE ' "$raw" || { echo "no TEXT_FILE line in raw log"; return 1; } ;;
        trace)
            local eng peng sramn sram_on fl pval
            [ "$kn_trace" = "GGML_GAUDI_CLAIM_TRACE=1" ] || { echo "trace arm lacks GGML_GAUDI_CLAIM_TRACE=1 (got '$kn_trace')"; return 1; }
            eng=$(grep -ac 'mme-mulmat seam: Q8 strip ENGAGED' "$raw" 2>/dev/null || true); eng=${eng:-0}
            peng=$(grep -ac 'mme-mulmat seam: Q8 strip pair ENGAGED' "$raw" 2>/dev/null || true); peng=${peng:-0}
            sramn=$(grep -ac 'SRAM B' "$raw" 2>/dev/null || true); sramn=${sramn:-0}
            sram_on=$(grep -ac 'sram_b ON' "$raw" 2>/dev/null || true); sram_on=${sram_on:-0}
            [ "$eng" -gt 0 ] || { echo "Q8 strip not engaged (engaged=$eng)"; return 1; }
            case "$side" in
                off)
                    [ "$peng" = 0 ] || { echo "off arm printed pair markers ($peng)"; return 1; }
                    [ "$sramn" = 0 ] || { echo "off arm printed SRAM markers ($sramn)"; return 1; } ;;
                ctrl) ;;
                pair_hbm)
                    [ "$peng" -gt 0 ] || { echo "pair markers absent (pair=$peng)"; return 1; }
                    [ "$sramn" = 0 ] || { echo "pair_hbm arm printed SRAM markers ($sramn)"; return 1; } ;;
                pair_sram)
                    [ "$peng" -gt 0 ] || { echo "pair markers absent (pair=$peng)"; return 1; }
                    [ "$sramn" -gt 0 ] || { echo "SRAM B markers absent (sram=$sramn)"; return 1; }
                    [ "$sram_on" -gt 0 ] || { echo "pair SRAM fit refused (sram_b ON lines=$sram_on)"; return 1; } ;;
            esac
            fl=$(grep -a 'Final estimate: PPL' "$raw" 2>/dev/null | sed -E "$ANSI_RE" | tr -d '\r' | tail -1)
            [ -n "$fl" ] || { echo "no final perplexity line"; return 1; }
            pval=$(printf '%s' "$fl" | sed -nE 's/.*PPL = ([0-9.]+).*/\1/p')
            ts_num "$pval" || { echo "bad final PPL value '$pval'"; return 1; }
            awk -v t="$pval" 'BEGIN{exit !(t>0)}' || { echo "final PPL not positive: '$pval'"; return 1; } ;;
        ops)
            local passed total
            passed=$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$raw" 2>/dev/null | tail -1 | cut -d' ' -f1 | cut -d/ -f1)
            total=$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$raw" 2>/dev/null | tail -1 | cut -d' ' -f1 | cut -d/ -f2)
            [ -n "$passed" ] && [ -n "$total" ] || { echo "no 'N/M tests passed' line"; return 1; }
            [ "$passed" = "$total" ] && [ "$passed" -gt 0 ] || { echo "tests passed $passed/$total"; return 1; }
            [ "$passed" = 808 ] && [ "$total" = 808 ] || { echo "MUL_MAT battery count $passed/$total != expected 808/808"; return 1; }
            if grep -aqE ': FAIL|[0-9]+/[0-9]+ tests failed' "$raw" 2>/dev/null; then
                echo "failed test lines in ops log"; return 1
            fi ;;
        *)
            local sel row ts
            sel="$(bench_sel "$st")"
            [ -n "$sel" ] || { echo "no bench selector for stage"; return 1; }
            row=$(bench_row "$raw" "$sel")
            [ -n "$row" ] || { echo "no llama-bench row for $sel"; return 1; }
            ts=$(row_ts "$row")
            ts_num "$ts" || { echo "empty/non-numeric result ts '$ts'"; return 1; }
            awk -v t="$ts" 'BEGIN{exit !(t>0)}' || { echo "result ts not positive: '$ts'"; return 1; } ;;
    esac
    return 0
}

ensure_slot_side() { # <stage-side>
    local side=$1 tside=prod
    [ "$side" = ctrl ] && tside=ctrl
    sync_side "$tside" "$side" || return 1
    if [ "$SYNC_PUSHED" = 1 ]; then
        preflight_container "$side" || return 1
    fi
    return 0
}

run_cell() { # <stage>
    local st=$1 side kind var src_name rev rlog dst launchf cmdstr r0 r1 rc=0 t0 elapsed fault=0
    local exp_lib exp_obj mib mib_env=""
    side="$(stage_side "$st")"
    kind="$(stage_kind "$st")"
    var="$(stage_variant "$st")"
    src_name="$(stage_src_tree "$st")"
    rev="$(stage_rev "$st")"
    exp_lib="$(side_md5_var "$side" lib)"
    exp_obj="$(side_md5_var "$side" obj)"
    if [ "$side" = pair_sram ]; then
        mib="$(mib_for_variant "$var")"
        mib_env="H1477QP_SRAM_MIB=$mib"
    fi
    cmdstr="bash /mnt/run_logs/h1477qp_arm.sh $st"
    rlog="${st}.${rev}.log"
    dst="$OUT/${st}.${rev}.log"
    launchf="$OUT/${st}.run_device.log"
    if [ -f "$OUT/record_${st}.txt" ] && [ -s "$dst" ]; then
        local _prc _pr0 _pr1 _pwhy
        _prc=$(sed -n 's/^rc=//p' "$OUT/record_${st}.txt" | head -1 | tr -d '\r')
        _pr0=$(sed -n 's/^resets_before=//p' "$OUT/record_${st}.txt" | head -1 | tr -d '\r')
        _pr1=$(sed -n 's/^resets_after=//p' "$OUT/record_${st}.txt" | head -1 | tr -d '\r')
        if [ "$_prc" = 0 ] && [ -n "$_pr0" ] && [ "$_pr0" = "$_pr1" ]; then
            if _pwhy=$(arm_gate "$st" "$dst" "$launchf"); then
                say "SKIP $st side=$side (existing PASS record re-gated clean; raw=$dst resets=$_pr0)"
                return 0
            fi
            say "RERUN $st (existing record did not re-gate: $_pwhy)"
        fi
    fi
    ensure_slot_side "$side" || { say "STOP: slot sync/preflight failed for $st side=$side"; return 1; }
    drop_page_cache
    r0=$(reset_count)
    t0=$(date +%s)
    say "ARM_START $st side=$side src_tree=$src_name rev=$rev resets_before=${r0:-?} cmd=$cmdstr"
    timeout "$TIMEOUT_S" ssh -n -o ConnectTimeout=30 -o BatchMode=yes "$HOST" \
        "cd $_remote_dir/docker-gaudi && env TEST_BACKEND=GAUDI0 'TEST_OPS=ADD' GGML_GAUDI_LAUNCH=hlthunk docker compose -p gaudi-q8psram-prod -f docker-compose-run.yml --profile device run --rm -T gaudi-device bash -c 'cd /mnt/build_gaudi || exit 1; \
        mkdir -p \$RUN_LOG_PATH/gaudi/h1477qp; \
        _log=\$RUN_LOG_PATH/gaudi/h1477qp/${rlog}; echo log file: \$_log; \
        : > \$_log; \
        tail -n +1 -f \$_log & _t=\$!; \
        env H1477QP_SRC_TREE=${src_name} H1477QP_SRC_REV=${rev} H1477QP_EXP_LIB=${exp_lib} H1477QP_EXP_OBJ=${exp_obj} ${mib_env} LD_LIBRARY_PATH=/mnt/build_gaudi:\$LD_LIBRARY_PATH $cmdstr > \$_log 2>&1 & _p=\$!; \
        wait \$_p; _rc=\$?; \
        sleep 0.3; kill \$_t 2>/dev/null; wait \$_t 2>/dev/null; \
        exit \$_rc'" \
        > "$launchf" 2>&1 || rc=$?
    elapsed=$(( $(date +%s) - t0 ))
    if sshqn "test -f $_remote_logs/gaudi/h1477qp/${rlog}" 2>/dev/null; then
        sshqn "cat $_remote_logs/gaudi/h1477qp/${rlog}" > "$dst" 2>/dev/null || true
    fi
    if [ "$kind" = text327 ]; then
        local fn
        for fn in "${st}.txt" "${st}.stdout.txt" "${st}.stderr.txt"; do
            if sshqn "test -f $_remote_logs/gaudi/h1477qp/$fn" 2>/dev/null; then
                sshqn "cat $_remote_logs/gaudi/h1477qp/$fn" > "$OUT/$fn" 2>/dev/null || true
            fi
        done
    fi
    r1=$(reset_count)
    if [ -f "$dst" ]; then
        grep -aqE "$FAULT_RE" "$dst" && fault=1
    fi
    grep -aqE "$FAULT_RE" "$launchf" 2>/dev/null && fault=1
    write_record "$st" "$side" "$rc" "$r0" "$r1" "$elapsed" "$dst" "$launchf"
    say "ARM_END $st side=$side rc=$rc elapsed_s=$elapsed resets=${r0:-?}->${r1:-?} fault=$fault raw=$dst"
    if [ -z "$r0" ] || [ -z "$r1" ]; then
        say "STOP: reset count unavailable at $st"; return 4
    fi
    if [ "$r0" != "$r1" ]; then say "STOP: reset count changed at $st ($r0 -> $r1)"; return 4; fi
    if [ "$fault" != 0 ]; then say "STOP: hard fault at $st"; return 6; fi
    if [ "$rc" != 0 ]; then say "STOP: arm $st failed rc=$rc"; return 1; fi
    [ -s "$dst" ] || { say "STOP: raw log missing/empty at $st ($dst)"; return 7; }
    local why
    if why=$(arm_gate "$st" "$dst" "$launchf"); then
        say "GATE $st PASS"
        return 0
    fi
    say "GATE $st FAIL: $why"
    return 8
}

run_stages() { # <label> <stage>...
    local label=$1; shift
    local st rc
    for st in "$@"; do
        run_cell "$st" || { rc=$?; say "PLAN_STOP label=$label stage=$st code=$rc"; if [ "$label" = correctness ]; then say "CORRECTNESS_FAIL stage=$st code=$rc"; fi; lock_release; exit "$rc"; }
    done
    return 0
}

# ------------------------------------------------------------ main
lock_acquire || exit 5
why=$(card_busy)
if [ -n "$why" ]; then say "STOP: card not idle ($why)"; lock_release; exit 3; fi
resolve_remote || { lock_release; exit 1; }
stage_models || { lock_release; exit 1; }
upload_arm || { lock_release; exit 1; }
upload_corpus || { lock_release; exit 1; }
sync_compose || { say "STOP: compose sync failed"; lock_release; exit 1; }
say "START stage=$STAGE prod=$TREE_PROD_NAME@$PROD_REV ctrl=$TREE_CTRL_NAME@$CTRL_REV variants=${VARIANTS[*]} resets_before=$(reset_count)"

if [ "$STAGE" = correctness ]; then
    say "CORRECTNESS_BEGIN stages=${CORR_STAGES[*]} (stops on any failure)"
    run_stages correctness "${CORR_STAGES[@]}"
    say "CORRECTNESS_DONE stages=${CORR_STAGES[*]}"
elif [ "$STAGE" = all ]; then
    say "CORRECTNESS_BEGIN stages=${CORR_STAGES[*]} (stops on any failure)"
    run_stages correctness "${CORR_STAGES[@]}"
    say "CORRECTNESS_DONE stages=${CORR_STAGES[*]}"
    say "PERF_BEGIN stages=${PERF_STAGES[*]}"
    run_stages perf "${PERF_STAGES[@]}"
elif [ "$STAGE" = perf ]; then
    say "PERF_BEGIN stages=${PERF_STAGES[*]}"
    run_stages perf "${PERF_STAGES[@]}"
else
    run_stages "$(stage_side "$STAGE")" "$STAGE"
fi

say "STAGE_DONE stage=$STAGE resets_after=$(reset_count)"
lock_release
lock_state=$(sshqn 'if [ -e /tmp/gaudi_card.lock ]; then echo held; else echo free; fi' 2>/dev/null | tr -d '\r' | tail -1)
say "LOCK_STATE ${lock_state:-unknown}"
exit 0
