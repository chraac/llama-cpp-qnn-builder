#!/bin/bash
# h1477u4 Q8_0 dequant unroll_count(4) product landing A/B launcher (dev box;
# one card owner).
#
# Flagless landing proof: old = build_gaudi_u2ctrl (worktree at dev
# 3455f8f9a2, product dequant body unroll_count(2)), new =
# build_gaudi_h1477u4prod (lane h1477-q8-dequant-unroll4, product dequant body
# unroll_count(4)). Both sides run the product default: GGML_GAUDI_Q8_KXN is
# unset in every arm (GGML_GAUDI_BATCH=1 and GGML_GAUDI_LAUNCH_TIMING=1
# explicit; pass cache default ON).
#
# Ordering: the correctness stage runs FIRST and stops the plan on any failure,
# before any performance arm:
#   rung_new, ops_new, text327_old, text327_new, trace_old, trace_new
# `correctness` runs only those six arms. `all` runs the correctness stage,
# then the performance arms in the PERF_STAGES order (interleaved old/new
# pairs per point; the slot is synced per arm to the stage's side; a matching
# slot is reused and the sync is checksum-based so identical binaries are not
# re-sent).
#
# Isolated remote dir ~/gaudi-device-u4prod (never ~/gaudi-device) and compose
# project gaudi-u4prod (never the peer project), so the slot, logs and
# containers cannot collide with another lane. The arm script is uploaded to
# the remote run_logs/ and invoked by absolute path as
#   bash /mnt/run_logs/h1477u4_arm.sh <stage>
# Nothing is written into either local build tree.
#
# usage:
#   h1477u4_launch.sh all
#   h1477u4_launch.sh correctness
#   h1477u4_launch.sh list
#   h1477u4_launch.sh <stage>
#   h1477u4_launch.sh summary
#
# Logs: run_logs/gaudi/device/h1477u4/
#   <stage>.<rev>.log        canonical per-arm raw log
#   <stage>.run_device.log   ssh/compose console capture
#   record_<stage>.txt       per-arm record (knobs, result, resets, gates)
#   text327_{old,new}.{txt,stdout.txt,stderr.txt}
#   trace_{old,new}.txt      (arm summary lines)
#   preflight_{old,new}.log, launch_<stage>.log, summary.txt
#
# Lock: /tmp/gaudi_card.lock on the card host, taken with mkdir and released
# with rmdir on every exit path; never removes a lock it did not create.
#
# Env: H1477U4_HOST (chraac@192.168.1.115), H1477U4_TIMEOUT_S (1800),
# H1477U4_LOCK_WAIT_S (120), H1477U4_LOCK_POLL_S (10).
#
# Exit codes: 0 complete, 1 arm failed / gate FAIL, 2 usage, 3 card busy,
# 4 card reset, 5 lock not acquired, 6 hard fault, 7 raw log missing,
# 8 gate FAIL.
set -u
cd "$(dirname "$0")/.." || exit 1
_script_dir="$(cd docker-gaudi && pwd)"

STAGE="${1:-}"
CORR_STAGES=(rung_new ops_new text327_old text327_new trace_old trace_new)
PERF_STAGES=(pp32_old pp32_new pp64_old pp64_new pp128_old pp128_new \
    pp256_old pp256_new pp512_old_r1 pp512_new_r1 tg64_old tg64_new \
    pp1b32_old pp1b32_new pp1b512_old pp1b512_new tg1b16_old tg1b16_new)
ALL_STAGES=("${CORR_STAGES[@]}" "${PERF_STAGES[@]}")
case "$STAGE" in
    all) ;;
    correctness) ;;
    summary) ;;
    list)
        printf '%s\n' "${ALL_STAGES[@]}"
        exit 0 ;;
    "")
        echo "usage: $0 all|correctness|list|<stage>|summary" >&2
        echo "stages: ${ALL_STAGES[*]}" >&2
        exit 2 ;;
    *)
        for _s in "${ALL_STAGES[@]}"; do
            [ "$_s" = "$STAGE" ] && break
        done
        if [ "$_s" != "$STAGE" ]; then
            echo "usage: $0 all|correctness|list|<stage>|summary" >&2
            echo "stages: ${ALL_STAGES[*]}" >&2
            exit 2
        fi ;;
esac

HOST="${H1477U4_HOST:-chraac@192.168.1.115}"
OUT=run_logs/gaudi/device/h1477u4
mkdir -p "$OUT" || exit 1
LOG="$OUT/launch_${STAGE}.log"
ARM_LOCAL="$_script_dir/h1477u4_arm.sh"
CORPUS_LOCAL="$_script_dir/h1477u4_trace_corpus.txt"
TIMEOUT_S="${H1477U4_TIMEOUT_S:-1800}"
LOCK_WAIT_S="${H1477U4_LOCK_WAIT_S:-120}"
LOCK_POLL_S="${H1477U4_LOCK_POLL_S:-10}"
FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|Going to reset|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|kernel object md5 mismatch|slot tree does not match|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed|DEVICE FAULT'

TREE_OLD_NAME=build_gaudi_u2ctrl
TREE_NEW_NAME=build_gaudi_h1477u4prod
TREE_RUNTIME_NAME=build_gaudi
OLD_OBJ_MD5=095440575458ea232ac6e99d281cc49c
NEW_OBJ_MD5=1979e0662e4d86fdc3762a563d2028b6
OLD_LIB_MD5=3375f1c44a274cd346a64a438c04b6f3
NEW_LIB_MD5=3375f1c44a274cd346a64a438c04b6f3
OLD_PPL_MD5=350543ab112e6473520db7f4f7266275
NEW_PPL_MD5=350543ab112e6473520db7f4f7266275
OLD_REV_FULL=3455f8f9a28db01935970c1049fed197afad5b3b
NEW_REV_FULL=0f64c6f04147d182448a69ce5be9b99a4edd2ef2
OLD_REV_EXP=3455f8f9a28db01935970c1049fed197afad5b3b

say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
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
    echo "$label | old=$o +- ${od:-?} | new=$n +- ${nd:-?} | new vs old $diff %"
}
chunk_pairs() { # <reassembled "[1]v,[2]v,..."> -> "idx value" lines
    printf '%s' "$1" | grep -aoE '\[[0-9]+\][0-9]+\.[0-9]+,' | sed -E 's/^\[([0-9]+)\]([0-9.]+),$/\1 \2/'
}
ppl_pair() { # <label> <old-arm> <new-arm>
    local label=$1 oa=$2 na=$3
    local of nf ofl nfl ol nl oc nc olp nlp stats d
    of=$(rec_val "$oa" ppl_final); nf=$(rec_val "$na" ppl_final)
    ofl=$(rec_val "$oa" ppl_final_line); nfl=$(rec_val "$na" ppl_final_line)
    ol=$(rec_val "$oa" ppl_chunk_line); nl=$(rec_val "$na" ppl_chunk_line)
    oc=$(rec_val "$oa" ppl_chunk_count); nc=$(rec_val "$na" ppl_chunk_count)
    emit "$label old final: ${ofl:-empty}"
    emit "$label new final: ${nfl:-empty}"
    emit "$label strip_engaged: old=$(rec_val "$oa" ops_engaged) new=$(rec_val "$na" ops_engaged)"
    emit "$label arm_env_echo: old=$(rec_val "$oa" arm_env_echo) new=$(rec_val "$na" arm_env_echo)"
    if ! ts_num "$of" || ! ts_num "$nf"; then
        emit "$label | NOT COMPARABLE: missing final PPL (old=${of:-empty} new=${nf:-empty})"; return
    fi
    d=$(awk -v a="$of" -v b="$nf" 'BEGIN{printf "%+.6g", b-a}')
    if [ "$of" = "$nf" ]; then
        emit "$label final PPL: old=$of new=$nf (identical string, delta $d)"
    else
        emit "$label final PPL: old=$of new=$nf (delta $d)"
    fi
    if [ "${oc:-0}" != "60" ] || [ "${nc:-0}" != "60" ] || [ -z "$ol" ] || [ -z "$nl" ]; then
        emit "$label | NOT COMPARABLE: chunk counts old=${oc:-empty} new=${nc:-empty}"; return
    fi
    olp=$(chunk_pairs "$ol")
    nlp=$(chunk_pairs "$nl")
    stats=$(paste <(printf '%s\n' "$olp") <(printf '%s\n' "$nlp") | awk '
        NF==4 {
            if ($1 != $3) { seqbad=1 }
            d = $4 - $2;
            sum += d; ad = (d < 0 ? -d : d); sumabs += ad;
            if (maxset == 0 || ad > maxad) { maxad = ad; maxd = d; maxchunk = $1; maxset = 1 }
            if (d != 0) ndiff++;
            n++;
        }
        END {
            if (n == 0 || seqbad) { printf "REFUSE" }
            else { printf "chunks=%d mean_diff=%+.6g mean_abs_diff=%.6g worst_diff=%+.6g at_chunk=%d nonzero_chunks=%d", n, sum/n, sumabs/n, maxd, maxchunk, ndiff }
        }')
    emit "$label paired chunk diff (new-old): $stats"
}
summarize() {
    local sfile="$OUT/summary.txt"
    local emit
    emit() { printf '%s\n' "$*" | tee -a "$sfile"; }
    : > "$sfile"
    emit "=== h1477u4 summary $(date -u +%FT%TZ) old=$TREE_OLD_NAME@$OLD_REV new=$TREE_NEW_NAME@$NEW_REV_EXP ==="
    emit "flagless: GGML_GAUDI_Q8_KXN unset in every arm; GGML_GAUDI_BATCH=1; GGML_GAUDI_LAUNCH_TIMING=1; pass cache default ON"
    emit "dequant object md5: old $OLD_OBJ_MD5 new $NEW_OBJ_MD5"
    emit "libggml-gaudi.so md5: old $OLD_LIB_MD5 new $NEW_LIB_MD5"
    emit ""
    emit "--- correctness ---"
    emit "rung_new: pass_lines=$(rec_val rung_new rung_pass_lines) fail_lines=$(rec_val rung_new rung_fail_lines) nonzero_sign_mismatches=$(rec_val rung_new rung_nonzero_sign_mismatches) bucket_b=$(rec_val rung_new rung_bucket_b) bucket_c=$(rec_val rung_new rung_bucket_c) bucket_a_total=$(rec_val rung_new rung_bucket_a) bucket_a_full_plane=$(rec_val rung_new rung_bucket_a_full) ref_nan=$(rec_val rung_new rung_ref_nan) kernel_nan=$(rec_val rung_new rung_kernel_nan) ref_pinf=$(rec_val rung_new rung_ref_pinf) kernel_pinf=$(rec_val rung_new rung_kernel_pinf) ref_ninf=$(rec_val rung_new rung_ref_ninf) kernel_ninf=$(rec_val rung_new rung_kernel_ninf) rc=$(rec_val rung_new rc)"
    emit "rung_new perf full plane: $(rec_val rung_new rung_perf_full_plane)"
    emit "ops_new: passed=$(rec_val ops_new ops_passed) total=$(rec_val ops_new ops_total) rc=$(rec_val ops_new rc)"
    local t0="$OUT/text327_old.txt" t1="$OUT/text327_new.txt" b0=0 b1=0 s0="" s1=""
    [ -f "$t0" ] && b0=$(wc -c < "$t0" | tr -d ' ')
    [ -f "$t1" ] && b1=$(wc -c < "$t1" | tr -d ' ')
    if [ "${b0:-0}" -eq 0 ] || [ "${b1:-0}" -eq 0 ]; then
        emit "text327 | NOT COMPARABLE (empty text file: old bytes=${b0:-0}, new bytes=${b1:-0})"
    else
        s0=$(sha256sum "$t0" | awk '{print $1}')
        s1=$(sha256sum "$t1" | awk '{print $1}')
        emit "text327 old sha256=$s0 bytes=$b0"
        emit "text327 new sha256=$s1 bytes=$b1"
        if [ "$s0" = "$s1" ] && [ "$b0" = "$b1" ]; then
            emit "TEXT_MATCH sha256=$s0 bytes=$b0"
        else
            emit "TEXT_MISMATCH old=$s0/$b0 new=$s1/$b1 (reported with both hashes, neither pass nor fail)"
        fi
    fi
    emit "trace old: strip_engaged=$(rec_val trace_old ops_engaged) knobs_q8=$(rec_val trace_old knobs_token) rc=$(rec_val trace_old rc)"
    emit "trace new: strip_engaged=$(rec_val trace_new ops_engaged) knobs_q8=$(rec_val trace_new knobs_token) rc=$(rec_val trace_new rc)"
    emit ""
    emit "--- performance (new vs old, t/s; ms/tok = 1000/t/s) ---"
    emit "$(pair_line pp32 pp32_old pp32_new)"
    emit "$(pair_line pp64 pp64_old pp64_new)"
    emit "$(pair_line pp128 pp128_old pp128_new)"
    emit "$(pair_line pp256 pp256_old pp256_new)"
    emit "$(pair_line pp1024 pp1024_old pp1024_new)"
    emit "$(pair_line tg64 tg64_old tg64_new)"
    emit "$(pair_line pp1b32 pp1b32_old pp1b32_new)"
    emit "$(pair_line pp1b512 pp1b512_old pp1b512_new)"
    emit "$(pair_line tg1b16 tg1b16_old tg1b16_new)"
    local o1 o2 n1 n2
    o1=$(rec_val pp512_old_r1 result_ts); o2=$(rec_val pp512_old_r2 result_ts)
    n1=$(rec_val pp512_new_r1 result_ts); n2=$(rec_val pp512_new_r2 result_ts)
    if ts_num "$o1" && ts_num "$o2" && ts_num "$n1" && ts_num "$n2" \
       && awk -v a="$o1" -v b="$o2" -v c="$n1" -v d="$n2" 'BEGIN{exit !(a>0 && b>0 && c>0 && d>0)}'; then
        emit "pp512 t/s: old run1=$o1 (spread $(rec_val pp512_old_r1 result_spread)) run2=$o2 (spread $(rec_val pp512_old_r2 result_spread)); new run1=$n1 (spread $(rec_val pp512_new_r1 result_spread)) run2=$n2 (spread $(rec_val pp512_new_r2 result_spread))"
        emit "$(awk -v a="$o1" -v b="$o2" -v c="$n1" -v d="$n2" 'BEGIN{mo=(a+b)/2; mn=(c+d)/2; printf "pp512 mean: old=%.2f new=%.2f new vs old %+.2f %% (ms/tok old=%.4f new=%.4f)", mo, mn, (mn/mo-1)*100, 1000/mo, 1000/mn}')"
    elif ts_num "$o1" && ts_num "$n1"; then
        emit "$(pair_line pp512 pp512_old_r1 pp512_new_r1)"
    else
        emit "pp512 | NOT COMPARABLE/REFUSE: old=(${o1:-empty}, ${o2:-empty}) new=(${n1:-empty}, ${n2:-empty})"
    fi
    emit ""
    emit "Knobs line tokens (GGML_GAUDI_Q8_KXN must be (unset) on every arm; the standalone rung has no [gaudi-knobs] line):"
    local a
    for a in "${ALL_STAGES[@]}"; do
        [ -f "$OUT/record_${a}.txt" ] || { emit "  $a: NOT RUN"; continue; }
        emit "  $a: q8_kxn=$(rec_val "$a" knobs_token) batch=$(rec_val "$a" knobs_batch_token) timing=$(rec_val "$a" knobs_timing_token) knobs_line=$(rec_val "$a" knobs_line_present) obj_md5=$(rec_val "$a" kernel_obj_md5) strip_engaged=$(rec_val "$a" ops_engaged) resets=$(rec_val "$a" resets_before)->$(rec_val "$a" resets_after) rc=$(rec_val "$a" rc)"
    done
    emit ""
    emit "summary written: $sfile"
}
if [ "$STAGE" = summary ]; then
    TREE_OLD="$(cd "$TREE_OLD_NAME" 2>/dev/null && pwd)" || TREE_OLD=""
    TREE_NEW="$(cd "$TREE_NEW_NAME" 2>/dev/null && pwd)" || TREE_NEW=""
    OLD_REV="$(head -n 1 "$TREE_OLD/h1477u4_rev.txt" 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
    NEW_REV_EXP="$(head -n 1 "$TREE_NEW/h1477u4_rev.txt" 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
    summarize
    exit 0
fi

# ------------------------------------------------------------ local gates
[ -f "$ARM_LOCAL" ] || { echo "gate: missing arm script: $ARM_LOCAL" >&2; exit 1; }
TREE_OLD="$(cd "$TREE_OLD_NAME" 2>/dev/null && pwd)" || { echo "gate: build tree missing: $TREE_OLD_NAME" >&2; exit 1; }
TREE_NEW="$(cd "$TREE_NEW_NAME" 2>/dev/null && pwd)" || { echo "gate: build tree missing: $TREE_NEW_NAME" >&2; exit 1; }
TREE_RUNTIME="$(cd "$TREE_RUNTIME_NAME" 2>/dev/null && pwd)" || { echo "gate: runtime tree missing: $TREE_RUNTIME_NAME" >&2; exit 1; }
TREE_OLD="${TREE_OLD%/}"
TREE_NEW="${TREE_NEW%/}"
TREE_RUNTIME="${TREE_RUNTIME%/}"
for f in llama-bench llama-cli test-backend-ops gaudi-bringup llama-perplexity libggml-gaudi.so kernels/dequant_q8_0_f16_gaudi2.o; do
    [ -f "$TREE_OLD/$f" ] || { echo "gate: old tree lacks $f" >&2; exit 1; }
    [ -f "$TREE_NEW/$f" ] || { echo "gate: new tree lacks $f" >&2; exit 1; }
done
[ "$(md5sum "$TREE_OLD/kernels/dequant_q8_0_f16_gaudi2.o" | awk '{print $1}')" = "$OLD_OBJ_MD5" ] || { echo "gate: old dequant object md5 mismatch" >&2; exit 1; }
[ "$(md5sum "$TREE_NEW/kernels/dequant_q8_0_f16_gaudi2.o" | awk '{print $1}')" = "$NEW_OBJ_MD5" ] || { echo "gate: new dequant object md5 mismatch" >&2; exit 1; }
[ "$(md5sum "$TREE_OLD/libggml-gaudi.so" | awk '{print $1}')" = "$OLD_LIB_MD5" ] || { echo "gate: old libggml-gaudi.so md5 mismatch" >&2; exit 1; }
[ "$(md5sum "$TREE_NEW/libggml-gaudi.so" | awk '{print $1}')" = "$NEW_LIB_MD5" ] || { echo "gate: new libggml-gaudi.so md5 mismatch" >&2; exit 1; }
[ "$(md5sum "$TREE_OLD/llama-perplexity" | awk '{print $1}')" = "$OLD_PPL_MD5" ] || { echo "gate: old llama-perplexity md5 mismatch" >&2; exit 1; }
[ "$(md5sum "$TREE_NEW/llama-perplexity" | awk '{print $1}')" = "$NEW_PPL_MD5" ] || { echo "gate: new llama-perplexity md5 mismatch" >&2; exit 1; }
# The runtime staging files are not build outputs; they are carried over from
# build_gaudi_h1472b into the slot after every sync.
while read -r rf rmd5; do
    [ "$(md5sum "$TREE_RUNTIME/$rf" 2>/dev/null | awk '{print $1}')" = "$rmd5" ] \
        || { echo "gate: runtime source file $rf missing or md5 != $rmd5 ($TREE_RUNTIME)" >&2; exit 1; }
done <<'EOF'
libscal.so c129c138ad9df07dd62014fc3d47c62b
libhl_logger.so 0afab21ba68226c71d8489da66a609a4
kernels/tpc_func_lut.bin f1af3039183cfc49dccd48fc14bea483
kernels/tpc_func_lut32.bin b5de768aa9e215d7f063d477a32e02a8
EOF
OLD_REV="$(head -n 1 "$TREE_OLD/h1477u4_rev.txt" 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ "$OLD_REV" = "$OLD_REV_FULL" ] || { echo "gate: old tree rev '$OLD_REV' != $OLD_REV_FULL" >&2; exit 1; }
NEW_REV_EXP="$(head -n 1 "$TREE_NEW/h1477u4_rev.txt" 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ "$NEW_REV_EXP" = "$NEW_REV_FULL" ] || { echo "gate: new tree rev '$NEW_REV_EXP' != $NEW_REV_FULL" >&2; exit 1; }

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

# ------------------------------------------------------------ sync / upload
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

_remote_dir='~/gaudi-device-u4prod'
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
    src="${H1477U4_MODELS_SRC:-$parent/gaudi-device/build_gaudi/models}"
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
    sshq "cat > $_remote_logs/h1477u4_arm.sh" < "$ARM_LOCAL" || return 1
    local lm rm
    lm=$(md5sum "$ARM_LOCAL" | awk '{print $1}')
    rm=$(sshqn "md5sum $_remote_logs/h1477u4_arm.sh" 2>/dev/null | awk '{print $1}' | tr -d '\r' | tail -1)
    [ "$lm" = "$rm" ] || { say "STOP: arm upload md5 mismatch local=$lm remote=$rm"; return 1; }
}

upload_corpus() {
    [ -f "$CORPUS_LOCAL" ] || { say "STOP: trace corpus missing locally ($CORPUS_LOCAL)"; return 1; }
    sshq "cat > $_remote_logs/h1477u4_trace_corpus.txt" < "$CORPUS_LOCAL" || return 1
    local lm rm
    lm=$(md5sum "$CORPUS_LOCAL" | awk '{print $1}')
    rm=$(sshqn "md5sum $_remote_logs/h1477u4_trace_corpus.txt" 2>/dev/null | awk '{print $1}' | tr -d '\r' | tail -1)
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
sync_side() { # <old|new>
    local side=$1 src name exp_obj exp_lib exp_ppl f lmd rmd need=0
    SYNC_PUSHED=0
    if [ "$side" = old ]; then
        src="$TREE_OLD"; name="$TREE_OLD_NAME"; exp_obj="$OLD_OBJ_MD5"; exp_lib="$OLD_LIB_MD5"; exp_ppl="$OLD_PPL_MD5"
    else
        src="$TREE_NEW"; name="$TREE_NEW_NAME"; exp_obj="$NEW_OBJ_MD5"; exp_lib="$NEW_LIB_MD5"; exp_ppl="$NEW_PPL_MD5"
    fi
    for f in llama-bench llama-cli test-backend-ops gaudi-bringup llama-perplexity libggml-gaudi.so kernels/dequant_q8_0_f16_gaudi2.o; do
        lmd=$(md5sum "$src/$f" 2>/dev/null | awk '{print $1}')
        rmd=$(remote_slot_md5 "$f")
        if [ -z "$rmd" ] || [ "$lmd" != "$rmd" ]; then need=1; fi
    done
    if [ "$need" = 0 ]; then
        say "SYNC skip side=$side (slot matches $name)"
        ensure_remote_runtime || return 1
        return 0
    fi
    say "SYNC push side=$side tree=$name -> slot build_gaudi"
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
    say "SYNC verified side=$side name=$name lib=$lm_lib obj=$lm_obj ppl=$lm_ppl"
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

preflight_container() { # <old|new>
    local side=$1 out
    out=$(timeout 180 ssh -n -o ConnectTimeout=30 -o BatchMode=yes "$HOST" \
        "cd $_remote_dir/docker-gaudi && env TEST_BACKEND=GAUDI0 'TEST_OPS=ADD' GGML_GAUDI_LAUNCH=hlthunk docker compose -p gaudi-u4prod -f docker-compose-run.yml --profile device run --rm -T gaudi-device bash -c 'ls -la /mnt/build_gaudi/models/Qwen3.8-27B-q8.gguf /mnt/build_gaudi/models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf /mnt/run_logs/h1477u4_arm.sh /mnt/run_logs/h1477u4_trace_corpus.txt /mnt/build_gaudi/llama-bench /mnt/build_gaudi/llama-cli /mnt/build_gaudi/test-backend-ops /mnt/build_gaudi/gaudi-bringup /mnt/build_gaudi/llama-perplexity /mnt/build_gaudi/libggml-gaudi.so /mnt/build_gaudi/libscal.so /mnt/build_gaudi/libhl_logger.so /mnt/build_gaudi/kernels/tpc_func_lut.bin /mnt/build_gaudi/kernels/tpc_func_lut32.bin /mnt/build_gaudi/kernels/dequant_q8_0_f16_gaudi2.o && echo CONTAINER_H1477U4_OK'" 2>&1)
    printf '%s\n' "$out" > "$OUT/preflight_${side}.log"
    case "$out" in
        *CONTAINER_H1477U4_OK*) say "PREFLIGHT side=$side container models/arm/binaries/runtime OK ($OUT/preflight_${side}.log)"; return 0 ;;
        *) say "STOP: container preflight failed side=$side ($OUT/preflight_${side}.log)"; return 1 ;;
    esac
}

# ------------------------------------------------------------ record / gate
side_of() { # <stage>
    case "$1" in *_old|*_old_r1|*_old_r2) echo old ;; *) echo new ;; esac
}
stage_rev() { if [ "$(side_of "$1")" = old ]; then echo "$OLD_REV"; else echo "$NEW_REV_EXP"; fi; }
stage_src_tree() { if [ "$(side_of "$1")" = old ]; then echo "$TREE_OLD_NAME"; else echo "$TREE_NEW_NAME"; fi; }

ANSI_RE='s/\x1b\[[0-9;]*m//g'
# Reconstruct the [gaudi-knobs] census line even when concurrent logging splits
# it across physical lines (under -v + LAUNCH_TIMING/CLAIM_TRACE the 257-token
# print is frequently interleaved; continuation lines start with the next
# token list piece).
knob_line_of() { # <raw-log>
    awk '!f && /\[gaudi-knobs\]/ { f=1; print; next }
         f { if ($0 ~ /^[ ]*(GGML_GAUDI_|GAUDI_)[A-Za-z0-9_]+=/) { print; next } exit }' \
        "$1" 2>/dev/null | sed -E "$ANSI_RE" | tr -d '\r' | tr '\n' ' ' | sed 's/ *$//'
}
bench_sel() { # <stage> -> llama-bench row label
    case "$1" in
        pp512_*)   echo pp512 ;;
        pp32_*)    echo pp32 ;;
        pp64_*)    echo pp64 ;;
        pp128_*)   echo pp128 ;;
        pp256_*)   echo pp256 ;;
        pp1024_*)  echo pp1024 ;;
        tg64_*)    echo tg64 ;;
        pp1b32_*)  echo pp32 ;;
        pp1b512_*) echo pp512 ;;
        tg1b16_*)  echo tg16 ;;
        *)         echo "" ;;
    esac
}
bench_row() { grep -aE "\|[[:space:]]*$2[[:space:]]*\|" "$1" 2>/dev/null | tail -1 | tr -d '\r'; }
row_field() { printf '%s' "$1" | awk -F'|' '{print $(NF-1)}'; }
row_ts() { printf '%s' "$(row_field "$1")" | awk '{print $1}'; }
row_spread() { printf '%s' "$(row_field "$1")" | awk '{print $3}'; }

local_md5_list() { # <side> -> 6 binary md5s (bench, cli, tbo, bringup, ppl, libggml-gaudi.so)
    local t
    if [ "$1" = old ]; then t="$TREE_OLD"; else t="$TREE_NEW"; fi
    ( cd "$t" && md5sum llama-bench llama-cli test-backend-ops gaudi-bringup llama-perplexity libggml-gaudi.so 2>/dev/null \
        | awk '{print $1}' | tr '\n' ' ' | sed 's/ *$//' )
}
raw_md5_6() {
    grep -a '^binary_md5:' "$1" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -6 \
        | tr '\n' ' ' | sed 's/ *$//'
}

write_record() { # <stage> <side> <rc> <r0> <r1> <elapsed> <raw> <clog>
    local st=$1 side=$2 rc=$3 r0=$4 r1=$5 elapsed=$6 raw=$7 clog=$8
    local kind row="" sel ts="" spr="" empty=na kn_line="" kn_tok="" batch_tok="" timing_tok="" arm_env=""
    local tf="" tbytes=na tsha=na tempty=na opp=na opt=na oeng=na oengn="" f fault_n=0 err_n=0
    local objmd5="" rpass=na rfail=na rnonzero=na rba=na rbb=na rbc=na rbaf=na
    local rrnan=na rgnan=na rrpinf=na rgpinf=na rrninf=na rgninf=na rperf=""
    local pfl="" pfval="" pcl="" pcraw="" pcc=0 pcf=""
    case "$st" in
        pp512_*)       kind=pp512 ;;
        pp32_*)        kind=pp32 ;;
        pp64_*)        kind=pp64 ;;
        pp128_*)       kind=pp128 ;;
        pp256_*)       kind=pp256 ;;
        pp1024_*)      kind=pp1024 ;;
        tg64_*)        kind=tg64 ;;
        tg1b16_*)      kind=tg16 ;;
        pp1b32_*)      kind=pp1b32 ;;
        pp1b64_*)      kind=pp1b64 ;;
        pp1b512_*)     kind=pp1b512 ;;
        mixed_*)       kind=mixed ;;
        text327_*)     kind=text ;;
        ops_trace_*)   kind=ops_trace ;;
        ops_*)         kind=ops ;;
        ppl512_*)      kind=ppl512 ;;
        ppl192_*)      kind=ppl192 ;;
        trace_*)       kind=trace ;;
        rung_*)        kind=rung ;;
        *)             kind=unknown ;;
    esac
    kn_line="$(knob_line_of "$raw")"
    arm_env="$(grep -a '^ARM_ENV_ECHO ' "$raw" 2>/dev/null | head -1 | tr -d '\r')"
    if [ -n "$kn_line" ]; then
        kn_tok="$(printf '%s' "$kn_line" | grep -aoE 'GGML_GAUDI_Q8_KXN=(\(unset\)|[0-9]+|[A-Za-z_]+)' | head -1)"
        [ -n "$kn_tok" ] || kn_tok="$(grep -aoE 'GGML_GAUDI_Q8_KXN=(\(unset\)|[0-9]+|[A-Za-z_]+)' "$raw" 2>/dev/null | head -1)"
        batch_tok="$(printf '%s' "$kn_line" | grep -aoE 'GGML_GAUDI_BATCH=([0-9]+|[A-Za-z_]+|\(unset\))' | head -1)"
        [ -n "$batch_tok" ] || batch_tok="$(grep -aoE 'GGML_GAUDI_BATCH=([0-9]+|[A-Za-z_]+|\(unset\))' "$raw" 2>/dev/null | head -1)"
        timing_tok="$(printf '%s' "$kn_line" | grep -aoE 'GGML_GAUDI_LAUNCH_TIMING=([0-9]+|[A-Za-z_]+|\(unset\))' | head -1)"
        [ -n "$timing_tok" ] || timing_tok="$(grep -aoE 'GGML_GAUDI_LAUNCH_TIMING=([0-9]+|[A-Za-z_]+|\(unset\))' "$raw" 2>/dev/null | head -1)"
    fi
    oeng=$(grep -ac 'Q8 strip ENGAGED' "$raw" 2>/dev/null || true); oeng=${oeng:-0}
    oengn=$(grep -a 'Q8 strip ENGAGED' "$raw" 2>/dev/null | sed -E "$ANSI_RE" | sed 's/.*Q8 strip ENGAGED //' | awk '{print $1}' | sort -u | tr '\n' ' ' | sed 's/ *$//')
    objmd5=$(grep -a '^kernel_obj_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
    case "$kind" in
        text)
            tf="$OUT/${st}.txt"
            if [ -f "$tf" ]; then
                tbytes=$(wc -c < "$tf" | tr -d ' ')
                tsha=$(sha256sum "$tf" | awk '{print $1}')
                if [ "${tbytes:-0}" -eq 0 ]; then tempty=yes; else tempty=no; fi
            else tbytes=0; tsha=missing; tempty=yes; fi ;;
        ops|ops_trace)
            opp=$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$raw" 2>/dev/null | tail -1 | cut -d' ' -f1 | cut -d/ -f1)
            opt=$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$raw" 2>/dev/null | tail -1 | cut -d' ' -f1 | cut -d/ -f2)
            [ -n "$opp" ] || opp=empty
            [ -n "$opt" ] || opt=empty ;;
        ppl512|ppl192|trace)
            local _pbody
            _pbody=$(awk '/^SUMMARY arm=/{exit} {print}' "$raw" 2>/dev/null)
            pfl=$(printf '%s\n' "$_pbody" | grep -a 'Final estimate: PPL' 2>/dev/null | sed -E "$ANSI_RE" | tr -d '\r' | tail -1)
            if [ -n "$pfl" ]; then pfval=$(printf '%s' "$pfl" | sed -nE 's/.*PPL = ([0-9.]+).*/\1/p'); fi
            pcraw=$(printf '%s\n' "$_pbody" | grep -aE '\[[0-9]+\][0-9]+\.[0-9]+,' 2>/dev/null | sed -E "$ANSI_RE" | tr -d '\r')
            if [ -n "$pcraw" ]; then
                pcl=$(printf '%s\n' "$pcraw" | grep -aoE '\[[0-9]+\][0-9]+\.[0-9]+,' | tr -d '\r' | tr -d '\n')
            fi
            if [ -n "$pcl" ]; then
                pcc=$(printf '%s\n' "$pcl" | grep -aoE '\[[0-9]+\][0-9]+\.[0-9]+,' | wc -l | tr -d ' ')
            fi
            pcf="$OUT/${st}.ppl_chunks.txt"
            {
                echo "# $st final perplexity line (verbatim, ANSI stripped):"
                printf '%s\n' "$pfl"
                echo "# $st reassembled per-chunk values (verbatim):"
                printf '%s\n' "$pcl"
                echo "# $st raw physical lines containing per-chunk values (ANSI stripped):"
                printf '%s\n' "$pcraw"
            } > "$pcf" ;;
        rung)
            rpass=$(grep -ac '^\[DQ8B PASS\] shape' "$raw" 2>/dev/null || true); rpass=${rpass:-0}
            rfail=$(grep -ac '^\[DQ8B FAIL\]' "$raw" 2>/dev/null || true); rfail=${rfail:-0}
            rnonzero=$(grep -a '^\[DQ8B PASS\] shape' "$raw" 2>/dev/null | grep -aoE 'nonzero_sign_mismatches [0-9]+' | awk '{s+=$2} END{print s+0}')
            rba=$(grep -a '^\[DQ8B PASS\] shape' "$raw" 2>/dev/null | grep -aoE 'bucket_a_ref_neg0_got_pos0 [0-9]+' | awk '{s+=$2} END{print s+0}')
            rbb=$(grep -a '^\[DQ8B PASS\] shape' "$raw" 2>/dev/null | grep -aoE 'bucket_b_ref_pos0_got_neg0 [0-9]+' | awk '{s+=$2} END{print s+0}')
            rbc=$(grep -a '^\[DQ8B PASS\] shape' "$raw" 2>/dev/null | grep -aoE 'bucket_c_other [0-9]+' | awk '{s+=$2} END{print s+0}')
            rbaf=$(grep -a '^\[DQ8B PASS\] shape 17408x5120 (row0=0, rows=17408):' "$raw" 2>/dev/null | grep -aoE 'bucket_a_ref_neg0_got_pos0 [0-9]+' | awk '{print $2}' | head -1)
            rrnan=$(grep -a '^\[DQ8B\] shape' "$raw" 2>/dev/null | grep -aoE 'ref_nan [0-9]+' | awk '{s+=$2} END{print s+0}')
            rgnan=$(grep -a '^\[DQ8B\] shape' "$raw" 2>/dev/null | grep -aoE 'kernel_nan [0-9]+' | awk '{s+=$2} END{print s+0}')
            rrpinf=$(grep -a '^\[DQ8B\] shape' "$raw" 2>/dev/null | grep -aoE 'ref_pinf [0-9]+' | awk '{s+=$2} END{print s+0}')
            rgpinf=$(grep -a '^\[DQ8B\] shape' "$raw" 2>/dev/null | grep -aoE 'kernel_pinf [0-9]+' | awk '{s+=$2} END{print s+0}')
            rrninf=$(grep -a '^\[DQ8B\] shape' "$raw" 2>/dev/null | grep -aoE 'ref_ninf [0-9]+' | awk '{s+=$2} END{print s+0}')
            rgninf=$(grep -a '^\[DQ8B\] shape' "$raw" 2>/dev/null | grep -aoE 'kernel_ninf [0-9]+' | awk '{s+=$2} END{print s+0}')
            rperf=$(grep -a '^\[DQ8B PERF\] shape 17408x5120 (rows=17408):' "$raw" 2>/dev/null | head -1 | tr -d '\r') ;;
        *)
            sel="$(bench_sel "$st")"
            if [ -n "$sel" ]; then
                row="$(bench_row "$raw" "$sel")"
                if [ -n "$row" ]; then ts="$(row_ts "$row")"; spr="$(row_spread "$row")"; fi
                if ts_num "$ts"; then empty=no; else empty=yes; ts=""; spr=""; fi
            fi ;;
    esac
    fault_n=0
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
        echo "arm=$st"
        echo "side=$side"
        echo "kind=$kind"
        echo "rc=$rc"
        echo "resets_before=$r0"
        echo "resets_after=$r1"
        echo "elapsed_s=$elapsed"
        echo "fault_lines=$fault_n"
        echo "error_lines=$err_n"
        echo "knobs_line_present=$([ -n "$kn_line" ] && echo yes || echo no)"
        echo "knobs_token=$kn_tok"
        echo "knobs_batch_token=$batch_tok"
        echo "knobs_timing_token=$timing_tok"
        echo "knobs_line=$kn_line"
        echo "arm_env_echo=$arm_env"
        echo "kernel_obj_md5=$objmd5"
        echo "result_row=$row"
        echo "result_ts=$ts"
        echo "result_spread=$spr"
        echo "result_empty=$empty"
        echo "ops_passed=$opp"
        echo "ops_total=$opt"
        echo "ops_engaged=$oeng"
        echo "ops_engaged_names=$oengn"
        echo "rung_pass_lines=$rpass"
        echo "rung_fail_lines=$rfail"
        echo "rung_nonzero_sign_mismatches=$rnonzero"
        echo "rung_bucket_a=$rba"
        echo "rung_bucket_b=$rbb"
        echo "rung_bucket_c=$rbc"
        echo "rung_bucket_a_full=$rbaf"
        echo "rung_ref_nan=$rrnan"
        echo "rung_kernel_nan=$rgnan"
        echo "rung_ref_pinf=$rrpinf"
        echo "rung_kernel_pinf=$rgpinf"
        echo "rung_ref_ninf=$rrninf"
        echo "rung_kernel_ninf=$rgninf"
        echo "rung_perf_full_plane=$rperf"
        echo "ppl_final_line=$pfl"
        echo "ppl_final=$pfval"
        echo "ppl_chunk_count=$pcc"
        echo "ppl_chunk_line=$pcl"
        echo "ppl_chunks_file=$pcf"
        echo "text_path=$tf"
        echo "text_sha256=$tsha"
        echo "text_bytes=$tbytes"
        echo "text_empty=$tempty"
        echo "raw_log=$raw"
        echo "console_log=$clog"
    } > "$OUT/record_${st}.txt"
}

arm_gate() { # <stage> <raw> <clog>; prints reason on fail
    local st=$1 raw=$2 clog=$3 side src exp_obj lm rm
    side="$(side_of "$st")"
    [ -s "$raw" ] || { echo "raw log missing/empty: $raw"; return 1; }
    local endline endrc
    endline=$(grep -a "^--- END $st rc=" "$raw" 2>/dev/null | tail -1 | tr -d '\r')
    [ -n "$endline" ] || { echo "no '--- END $st rc=' line"; return 1; }
    endrc=${endline##*rc=}; endrc=${endrc%% *}
    [ "$endrc" = 0 ] || { echo "arm END rc=$endrc"; return 1; }
    src="$(stage_src_tree "$st")"
    local got_src got_rev
    got_src=$(grep -a '^source_tree:' "$raw" 2>/dev/null | head -1 | sed 's/^source_tree:[[:space:]]*//' | tr -d '\r')
    [ "$got_src" = "$src" ] || { echo "source_tree '$got_src' != '$src'"; return 1; }
    got_rev=$(grep -a '^source_rev:' "$raw" 2>/dev/null | head -1 | sed 's/^source_rev:[[:space:]]*//' | tr -d '\r')
    [ "$got_rev" = "$(stage_rev "$st")" ] || { echo "source_rev '$got_rev' != '$(stage_rev "$st")'"; return 1; }
    if [ "$side" = old ]; then exp_obj="$OLD_OBJ_MD5"; else exp_obj="$NEW_OBJ_MD5"; fi
    local got_obj
    got_obj=$(grep -a '^kernel_obj_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
    [ "$got_obj" = "$exp_obj" ] || { echo "kernel object md5 '$got_obj' != $exp_obj"; return 1; }
    lm="$(local_md5_list "$side")"
    rm="$(raw_md5_6 "$raw")"
    if [ -z "$lm" ] || [ "$lm" != "$rm" ]; then
        echo "binary md5 mismatch side=$side (local '$lm' raw '$rm')"; return 1
    fi
    case "$st" in
        rung_*)
            local rp rf rn rbad rb0 rc0 rslack rlines rnan_bad rfull
            rp=$(grep -ac '^\[DQ8B PASS\] shape' "$raw" 2>/dev/null || true); rp=${rp:-0}
            rf=$(grep -ac '^\[DQ8B FAIL\]' "$raw" 2>/dev/null || true); rf=${rf:-0}
            [ "$rp" = 4 ] || { echo "DQ8B PASS shape lines $rp != 4"; return 1; }
            [ "$rf" = 0 ] || { echo "DQ8B FAIL lines $rf"; return 1; }
            grep -aq '^\[DQ8B PASS\]$' "$raw" || { echo "no final [DQ8B PASS]"; return 1; }
            rn=$(grep -a '^\[DQ8B PASS\] shape' "$raw" 2>/dev/null | grep -ac 'nonzero_sign_mismatches 0 (b+c, must be 0)' || true); rn=${rn:-0}
            [ "$rn" = 4 ] || { echo "nonzero_sign_mismatches zero lines $rn != 4"; return 1; }
            rbad=$(grep -a '^\[DQ8B PASS\] shape' "$raw" 2>/dev/null | grep -acE 'nonzero_sign_mismatches [1-9]' || true); rbad=${rbad:-0}
            [ "$rbad" = 0 ] || { echo "nonzero_sign_mismatches > 0 lines $rbad"; return 1; }
            rb0=$(grep -a '^\[DQ8B PASS\] shape' "$raw" 2>/dev/null | grep -ac 'bucket_b_ref_pos0_got_neg0 0,' || true); rb0=${rb0:-0}
            [ "$rb0" = 4 ] || { echo "bucket_b zero lines $rb0 != 4"; return 1; }
            rc0=$(grep -a '^\[DQ8B PASS\] shape' "$raw" 2>/dev/null | grep -ac 'bucket_c_other 0,' || true); rc0=${rc0:-0}
            [ "$rc0" = 4 ] || { echo "bucket_c zero lines $rc0 != 4"; return 1; }
            rslack=$(grep -a '^\[DQ8B PASS\] shape' "$raw" 2>/dev/null | grep -ac 'slack_bad 0$' || true); rslack=${rslack:-0}
            [ "$rslack" = 4 ] || { echo "slack_bad non-zero or missing ($rslack/4 clean)"; return 1; }
            grep -aq 'bucket_a_ref_neg0_got_pos0 [0-9]' "$raw" || { echo "no bucket_a count"; return 1; }
            rfull=$(grep -a '^\[DQ8B PASS\] shape 17408x5120 (row0=0, rows=17408):' "$raw" 2>/dev/null | head -1)
            [ -n "$rfull" ] || { echo "no full-plane PASS line"; return 1; }
            printf '%s' "$rfull" | awk '{for(i=1;i<=NF;i++) if($i=="bucket_a_ref_neg0_got_pos0"){if($(i+1)+0<=0) exit 1}}' \
                || { echo "full-plane bucket_a count is 0 (fixture vacuous)"; return 1; }
            rlines=$(grep -ac '^\[DQ8B\] shape' "$raw" 2>/dev/null || true); rlines=${rlines:-0}
            [ "$rlines" = 4 ] || { echo "DQ8B NaN/Inf count lines $rlines != 4"; return 1; }
            rnan_bad=$(grep -a '^\[DQ8B\] shape' "$raw" 2>/dev/null | awk '
                {
                    rn=rp=rm=gn=gp=gm=-1;
                    for (i=1;i<=NF;i++) {
                        if ($i=="ref_nan") rn=$(i+1);
                        else if ($i=="ref_pinf") rp=$(i+1);
                        else if ($i=="ref_ninf") rm=$(i+1);
                        else if ($i=="kernel_nan") gn=$(i+1);
                        else if ($i=="kernel_pinf") gp=$(i+1);
                        else if ($i=="kernel_ninf") gm=$(i+1);
                    }
                    gsub(/,/, "", gm);
                    if (rn<0 || rp<0 || rm<0 || gn<0 || gp<0 || gm<0) { bad++; next }
                    if (rn!=gn || rp!=gp || rm!=gm) bad++;
                } END { print bad+0 }')
            [ "$rnan_bad" = 0 ] || { echo "NaN/Inf counts differ between reference and kernel ($rnan_bad shape lines)"; return 1; }
            grep -aq '^\[DQ8B PERF\] shape 17408x5120 (rows=17408):' "$raw" || { echo "no full-plane timing line"; return 1; } ;;
        *)
            local kn_line kn_tok kn_batch kn_tim kn_claim
            kn_line=$(knob_line_of "$raw")
            [ -n "$kn_line" ] || { echo "no [gaudi-knobs] line"; return 1; }
            kn_tok=$(printf '%s' "$kn_line" | grep -aoE 'GGML_GAUDI_Q8_KXN=(\(unset\)|[0-9]+|[A-Za-z_]+)' | head -1)
            [ -n "$kn_tok" ] || kn_tok=$(grep -aoE 'GGML_GAUDI_Q8_KXN=(\(unset\)|[0-9]+|[A-Za-z_]+)' "$raw" 2>/dev/null | head -1)
            [ "$kn_tok" = "GGML_GAUDI_Q8_KXN=(unset)" ] || { echo "knob token '$kn_tok' != GGML_GAUDI_Q8_KXN=(unset)"; return 1; }
            kn_batch=$(printf '%s' "$kn_line" | grep -aoE 'GGML_GAUDI_BATCH=([0-9]+|[A-Za-z_]+|\(unset\))' | head -1)
            [ -n "$kn_batch" ] || kn_batch=$(grep -aoE 'GGML_GAUDI_BATCH=([0-9]+|[A-Za-z_]+|\(unset\))' "$raw" 2>/dev/null | head -1)
            [ "$kn_batch" = "GGML_GAUDI_BATCH=1" ] || { echo "knobs tokens lack GGML_GAUDI_BATCH=1 (got '$kn_batch')"; return 1; }
            kn_tim=$(printf '%s' "$kn_line" | grep -aoE 'GGML_GAUDI_LAUNCH_TIMING=([0-9]+|[A-Za-z_]+|\(unset\))' | head -1)
            [ -n "$kn_tim" ] || kn_tim=$(grep -aoE 'GGML_GAUDI_LAUNCH_TIMING=([0-9]+|[A-Za-z_]+|\(unset\))' "$raw" 2>/dev/null | head -1)
            [ "$kn_tim" = "GGML_GAUDI_LAUNCH_TIMING=1" ] || { echo "knobs tokens lack GGML_GAUDI_LAUNCH_TIMING=1 (got '$kn_tim')"; return 1; }
            case "$st" in
                ppl*|ops_trace_*|trace_*)
                    kn_claim=$(printf '%s' "$kn_line" | grep -aoE 'GGML_GAUDI_CLAIM_TRACE=([0-9]+|[A-Za-z_]+|\(unset\))' | head -1)
                    [ -n "$kn_claim" ] || kn_claim=$(grep -aoE 'GGML_GAUDI_CLAIM_TRACE=([0-9]+|[A-Za-z_]+|\(unset\))' "$raw" 2>/dev/null | head -1)
                    [ "$kn_claim" = "GGML_GAUDI_CLAIM_TRACE=1" ] || { echo "knobs tokens lack GGML_GAUDI_CLAIM_TRACE=1 (got '$kn_claim')"; return 1; } ;;
            esac ;;
    esac
    case "$st" in
        rung_*) ;;
        text327_*)
            local tf="$OUT/${st}.txt" bytes
            [ -s "$tf" ] || { echo "text file missing/empty: $tf"; return 1; }
            bytes=$(wc -c < "$tf" | tr -d ' ')
            [ "${bytes:-0}" -gt 0 ] || { echo "text file empty: $tf"; return 1; }
            grep -aq '^TEXT_FILE ' "$raw" || { echo "no TEXT_FILE line in raw log"; return 1; } ;;
        ppl512_*|ppl192_*)
            local fl pval cl cc seqok eng eng_seam pbody
            pbody=$(awk '/^SUMMARY arm=/{exit} {print}' "$raw" 2>/dev/null)
            fl=$(printf '%s\n' "$pbody" | grep -a 'Final estimate: PPL' 2>/dev/null | sed -E "$ANSI_RE" | tr -d '\r' | tail -1)
            [ -n "$fl" ] || { echo "no final perplexity line"; return 1; }
            pval=$(printf '%s' "$fl" | sed -nE 's/.*PPL = ([0-9.]+).*/\1/p')
            ts_num "$pval" || { echo "bad final PPL value '$pval'"; return 1; }
            awk -v t="$pval" 'BEGIN{exit !(t>0)}' || { echo "final PPL not positive: '$pval'"; return 1; }
            cl=$(printf '%s\n' "$pbody" | grep -aE '\[[0-9]+\][0-9]+\.[0-9]+,' 2>/dev/null | sed -E "$ANSI_RE" | tr -d '\r' \
                 | grep -aoE '\[[0-9]+\][0-9]+\.[0-9]+,' | tr -d '\r' | tr -d '\n')
            [ -n "$cl" ] || { echo "no per-chunk values"; return 1; }
            cc=$(printf '%s\n' "$cl" | grep -aoE '\[[0-9]+\][0-9]+\.[0-9]+,' | wc -l | tr -d ' ')
            [ "$cc" = 60 ] || { echo "per-chunk count $cc != 60"; return 1; }
            seqok=yes
            printf '%s\n' "$cl" | grep -aoE '\[[0-9]+\][0-9]+\.[0-9]+,' \
                | sed -E 's/^\[([0-9]+)\].*/\1/' \
                | awk -v n=60 '{ if ($1 != NR) bad=1 } END { if (NR != n) bad=1; exit (bad ? 1 : 0) }' \
                || seqok=no
            [ "$seqok" = yes ] || { echo "per-chunk sequence bad"; return 1; }
            eng_seam=$(printf '%s\n' "$pbody" | grep -ac 'mme-mulmat seam: Q8 strip ENGAGED' 2>/dev/null || true); eng_seam=${eng_seam:-0}
            [ "$eng_seam" -gt 0 ] || { echo "Q8 strip not engaged (engaged=$eng_seam)"; return 1; }
            local aenv
            aenv=$(grep -a '^ARM_ENV_ECHO ' "$raw" 2>/dev/null | head -1 | tr -d '\r')
            if [ -n "$aenv" ]; then
                case "$aenv" in
                    *"q8_kxn_vars=0 batch=1 timing=1 trace=1"*) ;;
                    *) echo "ARM_ENV_ECHO mismatch: $aenv"; return 1 ;;
                esac
            fi ;;
        trace_*)
            local pbody2 eng_seam2 aenv2
            pbody2=$(awk '/^SUMMARY arm=/{exit} {print}' "$raw" 2>/dev/null)
            eng_seam2=$(printf '%s\n' "$pbody2" | grep -ac 'mme-mulmat seam: Q8 strip ENGAGED' 2>/dev/null || true); eng_seam2=${eng_seam2:-0}
            [ "$eng_seam2" -gt 0 ] || { echo "Q8 strip not engaged (engaged=$eng_seam2)"; return 1; }
            grep -aq '^PPL_FINAL=[0-9]' "$raw" || { echo "no positive PPL_FINAL in trace arm"; return 1; }
            aenv2=$(grep -a '^ARM_ENV_ECHO ' "$raw" 2>/dev/null | head -1 | tr -d '\r')
            case "$aenv2" in
                *"q8_kxn_vars=0 batch=1 timing=1 trace=1"*) ;;
                *) echo "ARM_ENV_ECHO mismatch: $aenv2"; return 1 ;;
            esac ;;
        ops_*|ops_trace_*)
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

ensure_slot_side() { # <old|new>
    local side=$1
    if [ "$side" = old ]; then
        sync_side old || return 1
    else
        sync_side new || return 1
    fi
    if [ "$SYNC_PUSHED" = 1 ]; then
        preflight_container "$side" || return 1
    fi
    return 0
}

run_cell() { # <stage>
    local st=$1 side src_name rev rlog dst launchf cmdstr r0 r1 rc=0 t0 elapsed fault=0
    side="$(side_of "$st")"
    src_name="$(stage_src_tree "$st")"
    rev="$(stage_rev "$st")"
    cmdstr="bash /mnt/run_logs/h1477u4_arm.sh $st"
    rlog="${st}.${rev}.log"
    dst="$OUT/${st}.${rev}.log"
    launchf="$OUT/${st}.run_device.log"
    # Resume: skip an arm whose existing record re-gates clean against the
    # current gate code (a recorded PASS from a prior run is re-proven here).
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
        "cd $_remote_dir/docker-gaudi && env TEST_BACKEND=GAUDI0 'TEST_OPS=ADD' GGML_GAUDI_LAUNCH=hlthunk docker compose -p gaudi-u4prod -f docker-compose-run.yml --profile device run --rm -T gaudi-device bash -c 'cd /mnt/build_gaudi || exit 1; \
        mkdir -p \$RUN_LOG_PATH/gaudi/h1477u4; \
        _log=\$RUN_LOG_PATH/gaudi/h1477u4/${rlog}; echo log file: \$_log; \
        : > \$_log; \
        tail -n +1 -f \$_log & _t=\$!; \
        env H1477U4_SRC_TREE=${src_name} H1477U4_SRC_REV=${rev} LD_LIBRARY_PATH=/mnt/build_gaudi:\$LD_LIBRARY_PATH $cmdstr > \$_log 2>&1 & _p=\$!; \
        wait \$_p; _rc=\$?; \
        sleep 0.3; kill \$_t 2>/dev/null; wait \$_t 2>/dev/null; \
        exit \$_rc'" \
        > "$launchf" 2>&1 || rc=$?
    elapsed=$(( $(date +%s) - t0 ))
    if sshqn "test -f $_remote_logs/gaudi/h1477u4/${rlog}" 2>/dev/null; then
        sshqn "cat $_remote_logs/gaudi/h1477u4/${rlog}" > "$dst" 2>/dev/null || true
    fi
    case "$st" in
        text327_old|text327_new)
            local fn
            for fn in "${st}.txt" "${st}.stdout.txt" "${st}.stderr.txt"; do
                if sshqn "test -f $_remote_logs/gaudi/h1477u4/$fn" 2>/dev/null; then
                    sshqn "cat $_remote_logs/gaudi/h1477u4/$fn" > "$OUT/$fn" 2>/dev/null || true
                fi
            done
            ;;
    esac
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
say "START stage=$STAGE old=$TREE_OLD_NAME@$OLD_REV new=$TREE_NEW_NAME@$NEW_REV_EXP resets_before=$(reset_count)"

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
else
    run_stages "$(side_of "$STAGE")" "$STAGE"
fi

say "STAGE_DONE stage=$STAGE resets_after=$(reset_count)"
lock_release
lock_state=$(sshqn 'if [ -e /tmp/gaudi_card.lock ]; then echo held; else echo free; fi' 2>/dev/null | tr -d '\r' | tail -1)
say "LOCK_STATE ${lock_state:-unknown}"
exit 0
