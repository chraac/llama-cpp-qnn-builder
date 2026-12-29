#!/bin/bash
# h1476ppl_launch.sh -- dev-box launcher for the h1476 llama-perplexity
# strip-vs-TPC correctness check (27B Q8_0, one binary, one corpus).
#
# Question: the Q8_0 prefill strip route (dequant to f16, then an MME f16 GEMM,
# GGML_GAUDI_Q8_KXN default AUTO above 256 tokens) is the shipped default; a
# greedy-text pair at ~190 tokens mismatched between the TPC path (=0) and the
# forced strip (=1). This run measures llama-perplexity on both routes at
# c512 (shipped default) and c192 (forced strip), same corpus, same binary.
#
# Arms (one process each, foreground, in this order):
#   c512_default  -c 512 -b 512, GGML_GAUDI_Q8_KXN UNSET (shipped default;
#                 strip engages at 512 tokens)
#   c512_tpc      -c 512 -b 512, GGML_GAUDI_Q8_KXN=0
#   c192_strip    -c 192 -b 192, GGML_GAUDI_Q8_KXN=1 (forced)
#   c192_tpc      -c 192 -b 192, GGML_GAUDI_Q8_KXN=0
# Every arm: -f <corpus> --chunks 60 -ngl 99 -lm dio -v, GGML_GAUDI_BATCH=1,
# GGML_GAUDI_CLAIM_TRACE=1 (correctness run, not a timing one).
#
# usage:
#   h1476ppl_launch.sh all
#   h1476ppl_launch.sh <arm>
#   h1476ppl_launch.sh summary
#
# The card host has one build slot (~/gaudi-device/build_gaudi, mounted
# /mnt/build_gaudi in the container). The launcher syncs build_gaudi_h1476_ppl
# into the slot, excluding models (the slot's models/ directory is carried
# over and never deleted), uploads the runtime staging files from
# build_gaudi_h1472b (libscal.so, libhl_logger.so, kernels/tpc_func_lut*.bin)
# when the slot's copies are missing or differ, md5-checks the slot's
# llama-perplexity / libggml-gaudi.so / kernels/dequant_q8_0_f16_gaudi2.o, and
# runs the arms one at a time in the foreground; the arm script itself gates
# the slot md5s before every run. The arm script is uploaded to the card
# host's run-logs directory and invoked by absolute path as
#   bash /mnt/run_logs/h1476ppl_arm.sh <arm>
# Nothing is written into the local build tree.
#
# Logs: run_logs/gaudi/device/h1476ppl/
#   <arm>.<rev>.log        canonical per-arm raw log (arm script)
#   <arm>.run_device.log   ssh/compose console capture
#   record_<arm>.txt       per-arm record (knobs, engaged count, ppl, resets)
#   preflight.log, launch_<stage>.log, summary.txt
#
# Lock: /tmp/gaudi_card.lock on the card host, taken with mkdir (polled every
# H1476PPL_LOCK_POLL_S seconds, up to H1476PPL_LOCK_WAIT_S) and released with
# rmdir on every exit path; never removes a lock it did not create. No
# `pgrep -f` over ssh.
#
# Env: H1476PPL_HOST (chraac@192.168.1.115), H1476PPL_TIMEOUT_S (3600),
# H1476PPL_LOCK_WAIT_S (7200), H1476PPL_LOCK_POLL_S (60),
# H1476PPL_FORCE (0).
#
# Exit codes: 0 complete, 1 arm failed / gate FAIL, 2 usage, 3 card busy,
# 4 card reset, 5 lock not acquired, 6 hard fault, 7 raw log missing,
# 8 gate FAIL.
set -u
cd "$(dirname "$0")/.." || exit 1
_script_dir="$(cd docker-gaudi && pwd)"

ARMS=(c512_default c512_tpc c192_strip c192_tpc)
STAGE="${1:-}"
case "$STAGE" in
    all|summary|"") ;;
    *)
        _ok=0
        for _a in "${ARMS[@]}"; do [ "$_a" = "$STAGE" ] && _ok=1 && break; done
        if [ "$_ok" != 1 ]; then
            echo "usage: $0 all|<arm>|summary" >&2
            echo "arms: ${ARMS[*]}" >&2
            exit 2
        fi ;;
esac
if [ -z "$STAGE" ]; then
    echo "usage: $0 all|<arm>|summary" >&2
    echo "arms: ${ARMS[*]}" >&2
    exit 2
fi

HOST="${H1476PPL_HOST:-chraac@192.168.1.115}"
OUT=run_logs/gaudi/device/h1476ppl
mkdir -p "$OUT" || exit 1
LOG="$OUT/launch_${STAGE}.log"
ARM_LOCAL="$_script_dir/h1476ppl_arm.sh"
TIMEOUT_S="${H1476PPL_TIMEOUT_S:-3600}"
LOCK_WAIT_S="${H1476PPL_LOCK_WAIT_S:-7200}"
LOCK_POLL_S="${H1476PPL_LOCK_POLL_S:-60}"
FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|Going to reset|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|kernel object md5 mismatch|slot tree does not match|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed|DEVICE FAULT'

TREE_NAME=build_gaudi_h1476_ppl
RT_TREE_NAME=build_gaudi_h1472b
CHUNKS_EXPECTED=60

say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }
reset_count() { sshq "journalctl -k 2>/dev/null | tr -d '\r' | grep -F 'Successfully finished resetting' | wc -l" 2>/dev/null | tr -d '\r' | tail -1 | tr -d ' '; }
card_busy() { sshq 'c=$(docker ps -q | wc -l); p=$(ps -eo comm= 2>/dev/null | grep -xE "llama-bench|llama-cli|llama-perplexity|llama-server|test-backend-ops|gaudi-bringup|p1_race.sh|p1_race" | tr "\n" " "); if [ "$c" != 0 ] || [ -n "$p" ]; then echo "busy: containers=$c procs=$p"; exit 0; fi; exit 1' 2>/dev/null; }
drop_page_cache() {
    ssh -o ConnectTimeout=180 -o BatchMode=yes "$HOST" 'python3 -c "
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

# ------------------------------------------------------------ arm metadata
arm_ctx() { case "$1" in c512_*) echo 512 ;; c192_*) echo 192 ;; esac; }
arm_knob_expected() {
    case "$1" in
        c512_default) echo "GGML_GAUDI_Q8_KXN=(unset)" ;;
        c512_tpc)     echo "GGML_GAUDI_Q8_KXN=0" ;;
        c192_strip)   echo "GGML_GAUDI_Q8_KXN=1" ;;
        c192_tpc)     echo "GGML_GAUDI_Q8_KXN=0" ;;
    esac
}
arm_expect_engaged() { case "$1" in c512_default|c192_strip) echo 1 ;; *) echo 0 ;; esac; }

# ------------------------------------------------------------ summary only
ts_num() { case "$1" in ''|*[!0-9.]*|*.*.*) return 1 ;; *) return 0 ;; esac; }
rec_val() {
    local rec="$OUT/record_$1.txt"
    if [ -f "$rec" ]; then sed -n "s/^$2=//p" "$rec" | head -1 | tr -d '\r'; fi
}
chunk_vals_of() { # <raw-log> -> one value per line
    local line
    line=$(grep -a '^PPL_CHUNK_LINE=' "$1" 2>/dev/null | tail -1 | sed 's/^PPL_CHUNK_LINE=//' | tr -d '\r')
    [ -n "$line" ] || return 1
    printf '%s\n' "$line" | grep -aoE '\[[0-9]+\][0-9]+\.[0-9]+' | sed -E 's/^\[[0-9]+\]//'
}
pair_report() { # <label> <strip-arm> <tpc-arm>
    local label=$1 sa=$2 ta=$3
    local rs rt fs ft
    rs=$(rec_val "$sa" raw_log); rt=$(rec_val "$ta" raw_log)
    fs=$(rec_val "$sa" ppl_final); ft=$(rec_val "$ta" ppl_final)
    emit "--- PAIR $label: strip=$sa vs tpc=$ta ---"
    if [ ! -f "$rs" ] || [ ! -f "$rt" ]; then
        emit "  NOT COMPARABLE: raw log missing (strip='${rs:-?}' tpc='${rt:-?}')"
        return
    fi
    if ! ts_num "$fs" || ! ts_num "$ft"; then
        emit "  NOT COMPARABLE: final perplexity missing/empty (strip='${fs:-empty}' tpc='${ft:-empty}')"
        return
    fi
    if ! awk -v a="$fs" -v b="$ft" 'BEGIN{exit !(a>0 && b>0)}'; then
        emit "  REFUSE: non-positive final perplexity (strip='$fs' tpc='$ft')"
        return
    fi
    local fdiff fpct
    fdiff=$(awk -v a="$fs" -v b="$ft" 'BEGIN{printf "%+.6f", a-b}')
    fpct=$(awk -v a="$fs" -v b="$ft" 'BEGIN{printf "%+.4f", (a/b-1)*100}')
    emit "  final_ppl: strip=$fs tpc=$ft diff(strip-tpc)=$fdiff pct=$fpct %"
    emit "  engaged: strip=$(rec_val "$sa" q8_strip_engaged) tpc=$(rec_val "$ta" q8_strip_engaged)"
    local tmp_s tmp_t
    tmp_s=$(mktemp "${TMPDIR:-/tmp}/h1476ppl_s.XXXXXX") || return
    tmp_t=$(mktemp "${TMPDIR:-/tmp}/h1476ppl_t.XXXXXX") || { rm -f "$tmp_s"; return; }
    if ! chunk_vals_of "$rs" > "$tmp_s" || ! chunk_vals_of "$rt" > "$tmp_t"; then
        emit "  NOT COMPARABLE: per-chunk line missing in a raw log"
        rm -f "$tmp_s" "$tmp_t"
        return
    fi
    local ns nt
    ns=$(wc -l < "$tmp_s" | tr -d ' ')
    nt=$(wc -l < "$tmp_t" | tr -d ' ')
    if [ "$ns" != "$CHUNKS_EXPECTED" ] || [ "$nt" != "$CHUNKS_EXPECTED" ]; then
        emit "  NOT COMPARABLE: chunk count strip=$ns tpc=$nt (want $CHUNKS_EXPECTED)"
        rm -f "$tmp_s" "$tmp_t"
        return
    fi
    paste "$tmp_s" "$tmp_t" | awk -v label="$label" '
        BEGIN { n=0; sum=0; abssum=0; worst_i=0; worst_abs=-1; worst_d=0; same=0 }
        {
            n++
            s=$1+0; t=$2+0; d=s-t; a=d; if (a<0) a=-a
            sum += d; abssum += a
            if (a == 0) same++
            if (a > worst_abs) { worst_abs=a; worst_i=n; worst_d=d }
            printf "  chunk %02d: strip=%s tpc=%s diff=%+.6f\n", n, $1, $2, d
        }
        END {
            if (n > 0) {
                printf "  chunks=%d identical=%d mean_diff=%+.6f mean_abs_diff=%.6f worst_chunk=%d worst_diff=%+.6f worst_abs=%.6f\n", n, same, sum/n, abssum/n, worst_i, worst_d, worst_abs
            }
        }' | while IFS= read -r _ln; do emit "$_ln"; done
    rm -f "$tmp_s" "$tmp_t"
}

summarize() {
    local sfile="$OUT/summary.txt"
    local emit
    emit() { printf '%s\n' "$*" | tee -a "$sfile"; }
    : > "$sfile"
    emit "=== h1476ppl summary $(date -u +%FT%TZ) tree=$TREE_NAME rev=${REV:-?} ==="
    emit "binary md5: llama-perplexity=${EXP_PPL:-?} libggml-gaudi.so=${EXP_LIB:-?} dequant_q8_0_f16_gaudi2.o=${EXP_OBJ:-?}"
    emit "arms: c512_default (Q8_KXN unset) vs c512_tpc (Q8_KXN=0); c192_strip (Q8_KXN=1) vs c192_tpc (Q8_KXN=0)"
    emit "every arm: --chunks $CHUNKS_EXPECTED -ngl 99 -lm dio -v, GGML_GAUDI_BATCH=1, GGML_GAUDI_CLAIM_TRACE=1"
    emit ""
    local a
    for a in "${ARMS[@]}"; do
        emit "== ARM $a =="
        if [ ! -f "$OUT/record_${a}.txt" ]; then
            emit "  NOT RUN"
            continue
        fi
        emit "  knobs: $(rec_val "$a" knobs_line)"
        emit "  engaged=$(rec_val "$a" q8_strip_engaged) refused=$(rec_val "$a" q8_strip_refused) knob_token=$(rec_val "$a" knob_token) rc=$(rec_val "$a" rc) resets=$(rec_val "$a" resets_before)->$(rec_val "$a" resets_after) elapsed_s=$(rec_val "$a" elapsed_s)"
        emit "  per-chunk (verbatim): $(rec_val "$a" ppl_chunk_line)"
        emit "  final (verbatim): $(rec_val "$a" ppl_final_line)"
        emit "  raw_log: $(rec_val "$a" raw_log)"
    done
    emit ""
    pair_report c512 c512_default c512_tpc
    emit ""
    pair_report c192 c192_strip c192_tpc
    emit ""
    emit "summary written: $sfile"
}
if [ "$STAGE" = summary ]; then
    TREE="$(cd "$TREE_NAME" 2>/dev/null && pwd)" || TREE=""
    REV="$(head -n 1 "$TREE/h1476ppl_rev.txt" 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
    [ -n "$REV" ] || REV="$(head -n 1 "$TREE/build_rev.txt" 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
    [ -n "$REV" ] || REV="h1476ppl_unknown"
    EXP_PPL=$(md5sum "$TREE/llama-perplexity" 2>/dev/null | awk '{print $1}')
    EXP_LIB=$(md5sum "$TREE/libggml-gaudi.so" 2>/dev/null | awk '{print $1}')
    EXP_OBJ=$(md5sum "$TREE/kernels/dequant_q8_0_f16_gaudi2.o" 2>/dev/null | awk '{print $1}')
    summarize
    exit 0
fi

# ------------------------------------------------------------ local gates
[ -f "$ARM_LOCAL" ] || { echo "gate: missing arm script: $ARM_LOCAL" >&2; exit 1; }
TREE="$(cd "$TREE_NAME" 2>/dev/null && pwd)" || { echo "gate: build tree missing: $TREE_NAME" >&2; exit 1; }
TREE="${TREE%/}"
RT_TREE="$(cd "$RT_TREE_NAME" 2>/dev/null && pwd)" || { echo "gate: runtime source tree missing: $RT_TREE_NAME" >&2; exit 1; }
RT_TREE="${RT_TREE%/}"
for f in llama-perplexity libggml-gaudi.so kernels/dequant_q8_0_f16_gaudi2.o; do
    [ -f "$TREE/$f" ] || { echo "gate: tree $TREE_NAME lacks $f" >&2; exit 1; }
done
REV_RAW="$(head -n 1 "$TREE/h1476ppl_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV_RAW" ] || REV_RAW="$(head -n 1 "$TREE/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV_RAW" ] || { echo "gate: $TREE_NAME rev file missing/blank (h1476ppl_rev.txt and build_rev.txt)" >&2; exit 1; }
REV="$(printf '%s' "$REV_RAW" | sed 's/[^A-Za-z0-9._-]/_/g')"
for s in 'GGML_GAUDI_Q8_KXN' 'Q8 strip ENGAGED' 'Q8 strip claim refused' 'GGML_GAUDI_CLAIM_TRACE' 'n_tok below the Q8 auto floor'; do
    c=$(grep -ao "$s" "$TREE/libggml-gaudi.so" 2>/dev/null | wc -l | tr -d ' \r\n')
    [ "${c:-0}" -gt 0 ] || { echo "gate: $TREE_NAME/libggml-gaudi.so lacks '$s' -- wrong binary" >&2; exit 1; }
done
EXP_PPL=$(md5sum "$TREE/llama-perplexity" | awk '{print $1}')
EXP_LIB=$(md5sum "$TREE/libggml-gaudi.so" | awk '{print $1}')
EXP_OBJ=$(md5sum "$TREE/kernels/dequant_q8_0_f16_gaudi2.o" | awk '{print $1}')
while read -r rf rmd5; do
    [ "$(md5sum "$RT_TREE/$rf" 2>/dev/null | awk '{print $1}')" = "$rmd5" ] \
        || { echo "gate: runtime source $RT_TREE/$rf missing or md5 != $rmd5" >&2; exit 1; }
done <<'EOF'
libscal.so c129c138ad9df07dd62014fc3d47c62b
libhl_logger.so 0afab21ba68226c71d8489da66a609a4
kernels/tpc_func_lut.bin f1af3039183cfc49dccd48fc14bea483
kernels/tpc_func_lut32.bin b5de768aa9e215d7f063d477a32e02a8
EOF

# ------------------------------------------------------------ lock handling
OUR_LOCK=0
lock_acquire() {
    local waited=0 ans
    while :; do
        ans=$(sshq 'if [ ! -e /tmp/gaudi_card.lock ]; then mkdir /tmp/gaudi_card.lock 2>/dev/null && echo GOT || echo RACE; else echo HELD; fi' 2>/dev/null | tr -d '\r' | tail -1)
        case "$ans" in
            GOT) OUR_LOCK=1; return 0 ;;
            RACE) sleep 2 ;;
            HELD) [ "$waited" -ge "$LOCK_WAIT_S" ] && { say "STOP: card lock held ${LOCK_WAIT_S}s; not stealing the card"; return 1; }; say "WAIT: /tmp/gaudi_card.lock held; polling (waited ${waited}s, limit ${LOCK_WAIT_S}s)"; sleep "$LOCK_POLL_S"; waited=$((waited + LOCK_POLL_S)) ;;
            *) [ "$waited" -ge "$LOCK_WAIT_S" ] && { say "STOP: ssh/lock probe failed after ${waited}s"; return 1; }; sleep "$LOCK_POLL_S"; waited=$((waited + LOCK_POLL_S)) ;;
        esac
    done
}
lock_release() { if [ "$OUR_LOCK" = 1 ]; then sshq 'rmdir /tmp/gaudi_card.lock 2>/dev/null || true' >/dev/null 2>&1; OUR_LOCK=0; fi; }
trap 'lock_release' EXIT
trap 'lock_release; exit 130' INT TERM

# ------------------------------------------------------------ sync / upload
_sync_to() { # <local-path> <remote-path>
    local src="${1%/}" dst="${2%/}"
    if command -v rsync >/dev/null 2>&1; then
        if [ -d "$src" ]; then
            if rsync -av -e "ssh -o ConnectTimeout=15 -o BatchMode=yes" --rsync-path='cd / && rsync' \
                    --exclude='.*.swp' --exclude='models' "$src/" "$HOST:$dst/"; then
                return 0
            fi
        else
            if rsync -av -e "ssh -o ConnectTimeout=15 -o BatchMode=yes" --rsync-path='cd / && rsync' \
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

_remote_dir='~/gaudi-device'
_remote_logs=''
resolve_remote() {
    local abs
    abs=$(sshq "mkdir -p $_remote_dir && cd $_remote_dir && pwd" 2>/dev/null | tr -d '\r' | tail -1)
    [ -n "$abs" ] || { say "STOP: cannot resolve remote dir '$_remote_dir'"; return 1; }
    _remote_dir="$abs"
    _remote_logs="$_remote_dir/run_logs"
    return 0
}

upload_arm() {
    sshq "mkdir -p $_remote_logs" >/dev/null 2>&1 || return 1
    sshq "cat > $_remote_logs/h1476ppl_arm.sh" < "$ARM_LOCAL" || return 1
    local lm rm
    lm=$(md5sum "$ARM_LOCAL" | awk '{print $1}')
    rm=$(sshq "md5sum $_remote_logs/h1476ppl_arm.sh" 2>/dev/null | awk '{print $1}' | tr -d '\r' | tail -1)
    [ "$lm" = "$rm" ] || { say "STOP: arm upload md5 mismatch local=$lm remote=$rm"; return 1; }
}

sync_compose() {
    sshq "mkdir -p $_remote_dir/docker-gaudi $_remote_logs" || return 1
    local f
    for f in docker-compose-run.yml docker-compose-profiling.yml run_in_container.sh; do
        _sync_to "$_script_dir/$f" "$_remote_dir/docker-gaudi/$f" || return 1
    done
}

remote_slot_md5() { # <path relative to slot>; -n: never consume a caller's stdin (while-read loops)
    ssh -n -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "md5sum $_remote_dir/build_gaudi/$1 2>/dev/null" 2>/dev/null | tr -d '\r' | awk '{print $1}' | tail -1
}

sync_slot() {
    local need=0 f lmd rmd
    for f in llama-perplexity libllama-perplexity-impl.so libllama.so libggml-gaudi.so kernels/dequant_q8_0_f16_gaudi2.o; do
        lmd=$(md5sum "$TREE/$f" 2>/dev/null | awk '{print $1}')
        rmd=$(remote_slot_md5 "$f")
        if [ "$lmd" != "$rmd" ]; then need=1; fi
    done
    if [ "$need" = 0 ]; then
        say "SYNC skip (slot matches $TREE_NAME)"
    else
        say "SYNC push tree=$TREE_NAME -> slot build_gaudi (models carried over)"
        _sync_to "$TREE/" "$_remote_dir/build_gaudi/" || { say "STOP: sync push failed ($TREE_NAME)"; return 1; }
    fi
    local lm rm
    for f in llama-perplexity libllama-perplexity-impl.so libllama.so libggml-gaudi.so kernels/dequant_q8_0_f16_gaudi2.o; do
        lm=$(md5sum "$TREE/$f" | awk '{print $1}')
        rm=$(remote_slot_md5 "$f")
        [ "$rm" = "$lm" ] || { say "STOP: slot $f md5=${rm:-missing} expected=$lm"; return 1; }
    done
    say "SYNC verified llama-perplexity=$EXP_PPL lib=$EXP_LIB obj=$EXP_OBJ"
    return 0
}

ensure_remote_runtime() {
    local rel md5f rm
    while read -r rel md5f; do
        [ -n "$rel" ] || continue
        rm=$(remote_slot_md5 "$rel")
        if [ "$rm" != "$md5f" ]; then
            say "RUNTIME upload $rel (slot=${rm:-missing} expected=$md5f)"
            sshq "mkdir -p $(dirname "$_remote_dir/build_gaudi/$rel") && cat > $_remote_dir/build_gaudi/$rel" < "$RT_TREE/$rel" || return 1
            rm=$(remote_slot_md5 "$rel")
            [ "$rm" = "$md5f" ] || { say "STOP: runtime file $rel md5=${rm:-missing} expected=$md5f"; return 1; }
        fi
    done <<'EOF'
libscal.so c129c138ad9df07dd62014fc3d47c62b
libhl_logger.so 0afab21ba68226c71d8489da66a609a4
kernels/tpc_func_lut.bin f1af3039183cfc49dccd48fc14bea483
kernels/tpc_func_lut32.bin b5de768aa9e215d7f063d477a32e02a8
EOF
    return 0
}

check_models_corpus() {
    if ! sshq "test -f $_remote_dir/build_gaudi/models/Qwen3.8-27B-q8.gguf" 2>/dev/null; then
        say "STOP: slot model missing: $_remote_dir/build_gaudi/models/Qwen3.8-27B-q8.gguf"; return 1
    fi
    if ! sshq "test -s $_remote_logs/_card2b_assets/h1363_ppl_corpus.txt" 2>/dev/null; then
        say "STOP: corpus missing/empty on card host: $_remote_logs/_card2b_assets/h1363_ppl_corpus.txt"; return 1
    fi
    say "ASSETS model present; corpus present ($(sshq "stat -c '%s bytes' $_remote_logs/_card2b_assets/h1363_ppl_corpus.txt" 2>/dev/null | tr -d '\r' | tail -1))"
    return 0
}

preflight_container() {
    local out
    out=$(timeout 180 ssh -o ConnectTimeout=30 -o BatchMode=yes "$HOST" \
        "cd $_remote_dir/docker-gaudi && env TEST_BACKEND=GAUDI0 'TEST_OPS=ADD' GGML_GAUDI_LAUNCH=hlthunk docker compose -f docker-compose-run.yml --profile device run --rm -T gaudi-device bash -c 'ls -la /mnt/build_gaudi/models/Qwen3.8-27B-q8.gguf /mnt/run_logs/_card2b_assets/h1363_ppl_corpus.txt /mnt/run_logs/h1476ppl_arm.sh /mnt/build_gaudi/llama-perplexity /mnt/build_gaudi/libggml-gaudi.so /mnt/build_gaudi/kernels/dequant_q8_0_f16_gaudi2.o /mnt/build_gaudi/libscal.so /mnt/build_gaudi/libhl_logger.so /mnt/build_gaudi/kernels/tpc_func_lut.bin /mnt/build_gaudi/kernels/tpc_func_lut32.bin && echo CONTAINER_H1476PPL_OK'" 2>&1)
    printf '%s\n' "$out" > "$OUT/preflight.log"
    case "$out" in
        *CONTAINER_H1476PPL_OK*) say "PREFLIGHT container model/corpus/arm/binaries/runtime OK ($OUT/preflight.log)"; return 0 ;;
        *) say "STOP: container preflight failed ($OUT/preflight.log)"; return 1 ;;
    esac
}

# ------------------------------------------------------------ record / gate
local_md5_list() { # llama-perplexity + libggml-gaudi.so
    ( cd "$TREE" && md5sum llama-perplexity libggml-gaudi.so 2>/dev/null \
        | awk '{print $1}' | tr '\n' ' ' | sed 's/ *$//' )
}
raw_md5_list() {
    grep -a '^binary_md5:' "$1" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -2 \
        | tr '\n' ' ' | sed 's/ *$//'
}

write_record() { # <arm> <rc> <r0> <r1> <elapsed> <raw> <clog>
    local arm=$1 rc=$2 r0=$3 r1=$4 elapsed=$5 raw=$6 clog=$7
    local rec="$OUT/record_${arm}.txt"
    local kn_line="" kn_tok="" batch_tok="" trace_tok=""
    local engaged=na refused=na ppl_final="" ppl_final_line="" ppl_chunks=na chunk_line="" chunk_md5=""
    local fault_n=0 err_n=0 f
    kn_line="$(grep -a '\[gaudi-knobs\]' "$raw" 2>/dev/null | head -1 | tr -d '\r')"
    if [ -n "$kn_line" ]; then
        kn_tok="$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_Q8_KXN=[^ ]*' | head -1)"
        batch_tok="$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_BATCH=[^ ]*' | head -1)"
        trace_tok="$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_CLAIM_TRACE=[^ ]*' | head -1)"
    fi
    engaged=$(grep -ac 'mme-mulmat seam: Q8 strip ENGAGED' "$raw" 2>/dev/null || true); engaged=${engaged:-0}
    refused=$(grep -ac 'mme-mulmat seam: Q8 strip claim refused' "$raw" 2>/dev/null || true); refused=${refused:-0}
    ppl_final=$(sed -n 's/^PPL_FINAL=//p' "$raw" 2>/dev/null | head -1 | tr -d '\r')
    ppl_final_line=$(sed -n 's/^PPL_FINAL_LINE=//p' "$raw" 2>/dev/null | head -1 | tr -d '\r')
    ppl_chunks=$(sed -n 's/^PPL_CHUNKS=//p' "$raw" 2>/dev/null | head -1 | tr -d '\r')
    chunk_line=$(sed -n 's/^PPL_CHUNK_LINE=//p' "$raw" 2>/dev/null | head -1 | tr -d '\r')
    chunk_md5=$(sed -n 's/^PPL_CHUNK_LINE_MD5=//p' "$raw" 2>/dev/null | head -1 | tr -d '\r')
    for f in "$raw" "$clog"; do
        if [ -f "$f" ]; then
            local _n
            _n=$(grep -acE "$FAULT_RE" "$f" 2>/dev/null || true); _n=${_n:-0}
            fault_n=$(( fault_n + _n ))
        fi
    done
    err_n=$(grep -aE '(^|[^A-Za-z])(FAIL|ERROR)([^A-Za-z]|$)' "$raw" 2>/dev/null | grep -av '^ERROR_LINES=' | wc -l | tr -d ' ')
    err_n=${err_n:-0}
    {
        echo "arm=$arm"
        echo "ctx=$(arm_ctx "$arm")"
        echo "rc=$rc"
        echo "resets_before=$r0"
        echo "resets_after=$r1"
        echo "elapsed_s=$elapsed"
        echo "fault_lines=$fault_n"
        echo "error_lines=$err_n"
        echo "knobs_line_present=$([ -n "$kn_line" ] && echo yes || echo no)"
        echo "knobs_line=$kn_line"
        echo "knob_token=$kn_tok"
        echo "knob_expected=$(arm_knob_expected "$arm")"
        echo "knobs_batch_token=$batch_tok"
        echo "knobs_trace_token=$trace_tok"
        echo "q8_strip_engaged=$engaged"
        echo "q8_strip_refused=$refused"
        echo "ppl_chunks=$ppl_chunks"
        echo "ppl_chunk_line=$chunk_line"
        echo "ppl_chunk_line_md5=$chunk_md5"
        echo "ppl_final_line=$ppl_final_line"
        echo "ppl_final=$ppl_final"
        echo "raw_log=$raw"
        echo "raw_log_basename=$(basename "$raw")"
        echo "console_log=$clog"
    } > "$rec"
}

arm_gate() { # <arm> <raw> <clog>; prints reason on fail
    local arm=$1 raw=$2 clog=$3
    [ -s "$raw" ] || { echo "raw log missing/empty: $raw"; return 1; }
    local endline endrc
    endline=$(grep -a "^--- END $arm rc=" "$raw" 2>/dev/null | tail -1 | tr -d '\r')
    [ -n "$endline" ] || { echo "no '--- END $arm rc=' line"; return 1; }
    endrc=${endline##*rc=}; endrc=${endrc%% *}
    [ "$endrc" = 0 ] || { echo "arm END rc=$endrc"; return 1; }
    local got_src got_rev
    got_src=$(grep -a '^source_tree:' "$raw" 2>/dev/null | head -1 | sed 's/^source_tree:[[:space:]]*//' | tr -d '\r')
    [ "$got_src" = "$TREE_NAME" ] || { echo "source_tree '$got_src' != '$TREE_NAME'"; return 1; }
    got_rev=$(grep -a '^source_rev:' "$raw" 2>/dev/null | head -1 | sed 's/^source_rev:[[:space:]]*//' | tr -d '\r')
    [ "$got_rev" = "$REV" ] || { echo "source_rev '$got_rev' != '$REV'"; return 1; }
    local got_obj got_sha
    got_obj=$(grep -a '^kernel_obj_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
    [ "$got_obj" = "$EXP_OBJ" ] || { echo "kernel object md5 '$got_obj' != $EXP_OBJ"; return 1; }
    got_sha=$(grep -a '^corpus_sha256:' "$raw" 2>/dev/null | head -1 | sed 's/^corpus_sha256:[[:space:]]*//' | tr -d '\r')
    [ -n "$got_sha" ] || { echo "no corpus_sha256 line"; return 1; }
    grep -aq '^model: .*Qwen3.8-27B-q8.gguf' "$raw" || { echo "no model line"; return 1; }
    local lm rm
    lm="$(local_md5_list)"
    rm="$(raw_md5_list "$raw")"
    if [ -z "$lm" ] || [ "$lm" != "$rm" ]; then
        echo "binary md5 mismatch (local '$lm' raw '$rm')"; return 1
    fi
    local kn_line kn_tok want_tok
    kn_line=$(grep -a '\[gaudi-knobs\]' "$raw" 2>/dev/null | head -1 | tr -d '\r')
    [ -n "$kn_line" ] || { echo "no [gaudi-knobs] line"; return 1; }
    want_tok="$(arm_knob_expected "$arm")"
    kn_tok=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_Q8_KXN=[^ ]*' | head -1)
    [ "$kn_tok" = "$want_tok" ] || { echo "knob token '$kn_tok' != $want_tok"; return 1; }
    case " $kn_line " in *" GGML_GAUDI_BATCH=1 "*) ;; *) echo "knobs line lacks GGML_GAUDI_BATCH=1"; return 1 ;; esac
    case " $kn_line " in *" GGML_GAUDI_CLAIM_TRACE=1 "*) ;; *) echo "knobs line lacks GGML_GAUDI_CLAIM_TRACE=1"; return 1 ;; esac
    local eng
    eng=$(grep -ac 'mme-mulmat seam: Q8 strip ENGAGED' "$raw" 2>/dev/null || true); eng=${eng:-0}
    if [ "$(arm_expect_engaged "$arm")" = 1 ]; then
        [ "$eng" -gt 0 ] || { echo "Q8 strip ENGAGED=$eng (expected > 0 for $arm)"; return 1; }
    else
        [ "$eng" -eq 0 ] || { echo "Q8 strip ENGAGED=$eng (expected 0 for $arm)"; return 1; }
    fi
    local pf pc
    pf=$(sed -n 's/^PPL_FINAL=//p' "$raw" 2>/dev/null | head -1 | tr -d '\r')
    ts_num "$pf" || { echo "final perplexity missing/non-numeric '$pf'"; return 1; }
    awk -v t="$pf" 'BEGIN{exit !(t>0)}' || { echo "final perplexity not positive: '$pf'"; return 1; }
    pc=$(sed -n 's/^PPL_CHUNKS=//p' "$raw" 2>/dev/null | head -1 | tr -d '\r')
    [ "$pc" = "$CHUNKS_EXPECTED" ] || { echo "per-chunk count '$pc' != $CHUNKS_EXPECTED"; return 1; }
    if grep -aqE "$FAULT_RE" "$raw" 2>/dev/null || grep -aqE "$FAULT_RE" "$clog" 2>/dev/null; then
        echo "hard fault line in raw/console log"; return 1
    fi
    return 0
}

run_cell() { # <arm>
    local st=$1 rlog dst launchf cmdstr r0 r1 rc=0 t0 elapsed fault=0
    cmdstr="bash /mnt/run_logs/h1476ppl_arm.sh $st"
    rlog="${st}.${REV}.log"
    dst="$OUT/${st}.${REV}.log"
    launchf="$OUT/${st}.run_device.log"
    drop_page_cache
    r0=$(reset_count)
    t0=$(date +%s)
    say "ARM_START $st ctx=$(arm_ctx "$st") src_tree=$TREE_NAME rev=$REV resets_before=${r0:-?} cmd=$cmdstr"
    timeout "$TIMEOUT_S" ssh -o ConnectTimeout=30 -o BatchMode=yes "$HOST" \
        "cd $_remote_dir/docker-gaudi && env TEST_BACKEND=GAUDI0 'TEST_OPS=ADD' GGML_GAUDI_LAUNCH=hlthunk docker compose -f docker-compose-run.yml --profile device run --rm -T gaudi-device bash -c 'cd /mnt/build_gaudi || exit 1; \
        mkdir -p \$RUN_LOG_PATH/gaudi/h1476ppl; \
        _log=\$RUN_LOG_PATH/gaudi/h1476ppl/${rlog}; echo log file: \$_log; \
        : > \$_log; \
        tail -n +1 -f \$_log & _t=\$!; \
        env H1476PPL_SRC_TREE=${TREE_NAME} H1476PPL_SRC_REV=${REV} H1476PPL_EXP_PPL=${EXP_PPL} H1476PPL_EXP_LIB=${EXP_LIB} H1476PPL_EXP_OBJ=${EXP_OBJ} LD_LIBRARY_PATH=/mnt/build_gaudi:\$LD_LIBRARY_PATH $cmdstr > \$_log 2>&1 & _p=\$!; \
        wait \$_p; _rc=\$?; \
        sleep 0.3; kill \$_t 2>/dev/null; wait \$_t 2>/dev/null; \
        exit \$_rc'" \
        > "$launchf" 2>&1 || rc=$?
    elapsed=$(( $(date +%s) - t0 ))
    if sshq "test -f $_remote_logs/gaudi/h1476ppl/${rlog}" 2>/dev/null; then
        sshq "cat $_remote_logs/gaudi/h1476ppl/${rlog}" > "$dst" 2>/dev/null || true
    fi
    r1=$(reset_count)
    if [ -f "$dst" ]; then
        grep -aqE "$FAULT_RE" "$dst" && fault=1
    fi
    grep -aqE "$FAULT_RE" "$launchf" 2>/dev/null && fault=1
    write_record "$st" "$rc" "$r0" "$r1" "$elapsed" "$dst" "$launchf"
    say "ARM_END $st rc=$rc elapsed_s=$elapsed resets=${r0:-?}->${r1:-?} fault=$fault engaged=$(rec_val "$st" q8_strip_engaged) ppl=$(rec_val "$st" ppl_final) raw=$dst"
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

# ------------------------------------------------------------ main
lock_acquire || exit 5
why=$(card_busy)
if [ -n "$why" ]; then say "STOP: card not idle ($why)"; lock_release; exit 3; fi
resolve_remote || { lock_release; exit 1; }
upload_arm || { lock_release; exit 1; }
sync_compose || { say "STOP: compose sync failed"; lock_release; exit 1; }
sync_slot || { lock_release; exit 1; }
ensure_remote_runtime || { lock_release; exit 1; }
check_models_corpus || { lock_release; exit 1; }
preflight_container || { lock_release; exit 1; }
say "START stage=$STAGE tree=$TREE_NAME rev=$REV resets_before=$(reset_count)"

PLAN=()
if [ "$STAGE" = all ]; then
    PLAN=("${ARMS[@]}")
else
    PLAN=("$STAGE")
fi
rc=0
for st in "${PLAN[@]}"; do
    run_cell "$st" || { rc=$?; say "PLAN_STOP stage=$STAGE arm=$st code=$rc"; lock_release; exit "$rc"; }
done
summarize || true
say "STAGE_DONE stage=$STAGE resets_after=$(reset_count)"
lock_release
lock_state=$(sshq 'if [ -e /tmp/gaudi_card.lock ]; then echo held; else echo free; fi' 2>/dev/null | tr -d '\r' | tail -1)
say "LOCK_STATE ${lock_state:-unknown}"
exit 0
