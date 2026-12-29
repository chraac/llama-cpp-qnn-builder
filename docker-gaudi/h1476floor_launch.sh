#!/bin/bash
# h1476floor Q8_0 strip AUTO floor 257 -> 32 A/B launcher (dev box; one card
# owner).
#
# Flagless landing proof: old = build_gaudi_h1472b (rev 6a96d952ca, shipped
# dequant floor 257), new = build_gaudi_h1476_floor (rev e68496b397, r4 dequant
# body + floor 32). Both sides run the product default: GGML_GAUDI_Q8_KXN is
# unset in every arm (GGML_GAUDI_BATCH=1 and GGML_GAUDI_LAUNCH_TIMING=1
# explicit).
#
# The card host has one build slot (~/gaudi-device/build_gaudi, mounted
# /mnt/build_gaudi in the container). The launcher syncs one side's tree into
# the slot before that side's arms (old first, then new), verifies the slot's
# llama-bench/llama-cli/test-backend-ops/libggml-gaudi.so and kernel object
# md5s, re-checks/uploads the runtime files (libscal.so, libhl_logger.so,
# kernels/tpc_func_lut.bin, kernels/tpc_func_lut32.bin) after every sync, and
# the arm script gates the slot's libggml-gaudi.so and
# kernels/dequant_q8_0_f16_gaudi2.o md5s before every run. The arm script is
# uploaded to the card host's run_logs/ and invoked by absolute path as
#   bash /mnt/run_logs/h1476floor_arm.sh <stage>
# Nothing is written into either local build tree.
#
# Stages (one process each, foreground):
#   old: pp32_old_r1 pp32_old_r2 pp64_old pp128_old pp256_old pp512_old
#        pp1b32_old pp1b64_old trace32_old text100_old
#   new: pp32_new_r1 pp32_new_r2 pp64_new pp128_new pp256_new pp512_new
#        pp1b32_new pp1b64_new trace32_new text100_new ops_new
#
# usage:
#   h1476floor_launch.sh all
#   h1476floor_launch.sh <stage>
#   h1476floor_launch.sh summary
#
# Logs: run_logs/gaudi/device/h1476floor/
#   <stage>.<rev>.log        canonical per-arm raw log
#   <stage>.run_device.log   ssh/compose console capture
#   record_<stage>.txt       per-arm record (knobs, result, resets, gates)
#   text100_{old,new}.{txt,stdout.txt,stderr.txt}
#   preflight_{old,new}.log, launch_<stage>.log, summary.txt
#
# Lock: /tmp/gaudi_card.lock on the card host, taken with mkdir and released
# with rmdir on every exit path; never removes a lock it did not create.
#
# Env: H1476FLOOR_HOST (chraac@192.168.1.115), H1476FLOOR_TIMEOUT_S (900),
# H1476FLOOR_LOCK_WAIT_S (10800), H1476FLOOR_LOCK_POLL_S (60).
#
# Exit codes: 0 complete, 1 arm failed / gate FAIL, 2 usage, 3 card busy,
# 4 card reset, 5 lock not acquired, 6 hard fault, 7 raw log missing, 8 gate FAIL.
set -u
cd "$(dirname "$0")/.." || exit 1
_script_dir="$(cd docker-gaudi && pwd)"

STAGE="${1:-}"
OLD_STAGES=(pp32_old_r1 pp32_old_r2 pp64_old pp128_old pp256_old pp512_old pp1b32_old pp1b64_old trace32_old text100_old)
NEW_STAGES=(pp32_new_r1 pp32_new_r2 pp64_new pp128_new pp256_new pp512_new pp1b32_new pp1b64_new trace32_new text100_new ops_new)
ALL_STAGES=("${OLD_STAGES[@]}" "${NEW_STAGES[@]}")
case "$STAGE" in
    all) ;;
    summary) ;;
    "")
        echo "usage: $0 all|<stage>|summary" >&2
        echo "stages: ${ALL_STAGES[*]}" >&2
        exit 2 ;;
    *)
        for _s in "${ALL_STAGES[@]}"; do
            [ "$_s" = "$STAGE" ] && break
        done
        if [ "$_s" != "$STAGE" ]; then
            echo "usage: $0 all|<stage>|summary" >&2
            echo "stages: ${ALL_STAGES[*]}" >&2
            exit 2
        fi ;;
esac

HOST="${H1476FLOOR_HOST:-chraac@192.168.1.115}"
OUT=run_logs/gaudi/device/h1476floor
mkdir -p "$OUT" || exit 1
LOG="$OUT/launch_${STAGE}.log"
ARM_LOCAL="$_script_dir/h1476floor_arm.sh"
TIMEOUT_S="${H1476FLOOR_TIMEOUT_S:-900}"
LOCK_WAIT_S="${H1476FLOOR_LOCK_WAIT_S:-10800}"
LOCK_POLL_S="${H1476FLOOR_LOCK_POLL_S:-60}"
FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|Going to reset|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|kernel object md5 mismatch|slot tree does not match|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed|DEVICE FAULT'

TREE_OLD_NAME=build_gaudi_h1472b
TREE_NEW_NAME=build_gaudi_h1476_floor
OLD_OBJ_MD5=3a83275929deff35d56899d5b996ca51
NEW_OBJ_MD5=1f629733e1fe41593e15009275700d77
OLD_LIB_MD5=ed9e201b9de6c5b17f9d5af683e7b8d8
NEW_LIB_MD5=e0ce56818e3a6a18d5dc96758bc3e2e2
OLD_REV_EXP=6a96d952ca

say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }
reset_count() { sshq "journalctl -k | tr -d '\r' | grep 'Successfully finished resetting' | wc -l" 2>/dev/null | tr -d '\r' | tail -1 | tr -d ' '; }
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
trace_counts() { # <arm> -> "engaged=<n> refused=<n> total=<n>"
    local rev="$NEW_REV_EXP" raw eng=na ref=na tot=na
    case "$1" in *_old*) rev="$OLD_REV_EXP" ;; esac
    raw="$OUT/$1.$rev.log"
    if [ -s "$raw" ]; then
        eng=$(grep -ac 'mme-mulmat seam: Q8 strip ENGAGED' "$raw" 2>/dev/null || true); eng=${eng:-0}
        ref=$(grep -ac 'mme-mulmat seam: Q8 strip claim refused' "$raw" 2>/dev/null || true); ref=${ref:-0}
        tot=$(grep -ac 'mme-mulmat seam: Q8 strip' "$raw" 2>/dev/null || true); tot=${tot:-0}
    fi
    echo "engaged=$eng refused=$ref total=$tot"
}
summarize() {
    local sfile="$OUT/summary.txt"
    local emit
    emit() { printf '%s\n' "$*" | tee -a "$sfile"; }
    : > "$sfile"
    emit "=== h1476floor summary $(date -u +%FT%TZ) old=$TREE_OLD_NAME@$OLD_REV_EXP new=$TREE_NEW_NAME@$NEW_REV_EXP ==="
    emit "flagless: GGML_GAUDI_Q8_KXN unset in every arm; GGML_GAUDI_BATCH=1; GGML_GAUDI_LAUNCH_TIMING=1"
    emit ""
    local o1 o2 n1 n2
    o1=$(rec_val pp32_old_r1 result_ts); o2=$(rec_val pp32_old_r2 result_ts)
    n1=$(rec_val pp32_new_r1 result_ts); n2=$(rec_val pp32_new_r2 result_ts)
    if ts_num "$o1" && ts_num "$o2" && ts_num "$n1" && ts_num "$n2" \
       && awk -v a="$o1" -v b="$o2" -v c="$n1" -v d="$n2" 'BEGIN{exit !(a>0 && b>0 && c>0 && d>0)}'; then
        emit "pp32 t/s: old run1=$o1 (spread $(rec_val pp32_old_r1 result_spread)) run2=$o2 (spread $(rec_val pp32_old_r2 result_spread)); new run1=$n1 (spread $(rec_val pp32_new_r1 result_spread)) run2=$n2 (spread $(rec_val pp32_new_r2 result_spread))"
        emit "$(awk -v a="$o1" -v b="$o2" -v c="$n1" -v d="$n2" 'BEGIN{mo=(a+b)/2; mn=(c+d)/2; printf "pp32 mean: old=%.2f new=%.2f new vs old %+.2f %%", mo, mn, (mn/mo-1)*100}')"
    else
        emit "pp32 | NOT COMPARABLE/REFUSE: old=(${o1:-empty}, ${o2:-empty}) new=(${n1:-empty}, ${n2:-empty})"
    fi
    emit ""
    emit "$(pair_line pp64 pp64_old pp64_new)"
    emit "$(pair_line pp128 pp128_old pp128_new)"
    emit "$(pair_line pp256 pp256_old pp256_new)"
    emit "$(pair_line pp512 pp512_old pp512_new)"
    emit "$(pair_line pp1b32 pp1b32_old pp1b32_new)"
    emit "$(pair_line pp1b64 pp1b64_old pp1b64_new)"
    emit ""
    emit "trace32 (GGML_GAUDI_CLAIM_TRACE=1, -r 1; expected: new engaged>0, old engaged=0):"
    emit "  trace32_old: $(trace_counts trace32_old) record=$(rec_val trace32_old trace_reasons)"
    emit "  trace32_new: $(trace_counts trace32_new) record=$(rec_val trace32_new trace_reasons)"
    emit ""
    local t0="$OUT/text100_old.txt" t1="$OUT/text100_new.txt" b0=0 b1=0 s0="" s1=""
    [ -f "$t0" ] && b0=$(wc -c < "$t0" | tr -d ' ')
    [ -f "$t1" ] && b1=$(wc -c < "$t1" | tr -d ' ')
    if [ "${b0:-0}" -eq 0 ] || [ "${b1:-0}" -eq 0 ]; then
        emit "text100 | NOT COMPARABLE (empty text file: old bytes=${b0:-0}, new bytes=${b1:-0})"
    else
        s0=$(sha256sum "$t0" | awk '{print $1}')
        s1=$(sha256sum "$t1" | awk '{print $1}')
        emit "text100 old sha256=$s0 bytes=$b0"
        emit "text100 new sha256=$s1 bytes=$b1"
        if [ "$s0" = "$s1" ] && [ "$b0" = "$b1" ]; then
            emit "TEXT_MATCH sha256=$s0 bytes=$b0 (informational, not a gate)"
        else
            emit "TEXT_MISMATCH old=$s0/$b0 new=$s1/$b1 (informational only, not a gate failure)"
        fi
    fi
    emit ""
    emit "ops_new: passed=$(rec_val ops_new ops_passed) total=$(rec_val ops_new ops_total) rc=$(rec_val ops_new rc)"
    emit ""
    emit "Knobs line tokens (GGML_GAUDI_Q8_KXN must be (unset) on every arm):"
    local a
    for a in "${ALL_STAGES[@]}"; do
        [ -f "$OUT/record_${a}.txt" ] || { emit "  $a: NOT RUN"; continue; }
        emit "  $a: q8_kxn=$(rec_val "$a" knobs_token) batch=$(rec_val "$a" knobs_batch_token) timing=$(rec_val "$a" knobs_timing_token) trace=$(rec_val "$a" knobs_trace_token) resets=$(rec_val "$a" resets_before)->$(rec_val "$a" resets_after) rc=$(rec_val "$a" rc)"
    done
    emit ""
    local first_b="" last_a="" anomalies="" rb ra
    for a in "${ALL_STAGES[@]}"; do
        [ -f "$OUT/record_${a}.txt" ] || continue
        rb=$(rec_val "$a" resets_before); ra=$(rec_val "$a" resets_after)
        [ -n "$first_b" ] || first_b="$rb"
        last_a="$ra"
        if [ -z "$rb" ] || [ -z "$ra" ] || [ "$rb" != "$ra" ]; then
            anomalies="$anomalies $a(${rb:-?}->${ra:-?})"
        fi
    done
    emit "RESETS: first_before=${first_b:-?} last_after=${last_a:-?} anomalies=${anomalies:-none}"
    emit "summary written: $sfile"
}
if [ "$STAGE" = summary ]; then
    TREE_OLD="$(cd "$TREE_OLD_NAME" 2>/dev/null && pwd)" || TREE_OLD=""
    TREE_NEW="$(cd "$TREE_NEW_NAME" 2>/dev/null && pwd)" || TREE_NEW=""
    NEW_REV_EXP="$(head -n 1 "$TREE_NEW/h1476floor_rev.txt" 2>/dev/null | tr -d '\r\n')"
    summarize
    exit 0
fi

# ------------------------------------------------------------ local gates
[ -f "$ARM_LOCAL" ] || { echo "gate: missing arm script: $ARM_LOCAL" >&2; exit 1; }
TREE_OLD="$(cd "$TREE_OLD_NAME" 2>/dev/null && pwd)" || { echo "gate: build tree missing: $TREE_OLD_NAME" >&2; exit 1; }
TREE_NEW="$(cd "$TREE_NEW_NAME" 2>/dev/null && pwd)" || { echo "gate: build tree missing: $TREE_NEW_NAME" >&2; exit 1; }
TREE_OLD="${TREE_OLD%/}"
TREE_NEW="${TREE_NEW%/}"
for f in llama-bench llama-cli test-backend-ops libggml-gaudi.so kernels/dequant_q8_0_f16_gaudi2.o; do
    [ -f "$TREE_OLD/$f" ] || { echo "gate: old tree lacks $f" >&2; exit 1; }
    [ -f "$TREE_NEW/$f" ] || { echo "gate: new tree lacks $f" >&2; exit 1; }
done
[ "$(md5sum "$TREE_OLD/kernels/dequant_q8_0_f16_gaudi2.o" | awk '{print $1}')" = "$OLD_OBJ_MD5" ] || { echo "gate: old dequant object md5 mismatch" >&2; exit 1; }
[ "$(md5sum "$TREE_NEW/kernels/dequant_q8_0_f16_gaudi2.o" | awk '{print $1}')" = "$NEW_OBJ_MD5" ] || { echo "gate: new dequant object md5 mismatch" >&2; exit 1; }
[ "$(md5sum "$TREE_OLD/libggml-gaudi.so" | awk '{print $1}')" = "$OLD_LIB_MD5" ] || { echo "gate: old libggml-gaudi.so md5 mismatch" >&2; exit 1; }
[ "$(md5sum "$TREE_NEW/libggml-gaudi.so" | awk '{print $1}')" = "$NEW_LIB_MD5" ] || { echo "gate: new libggml-gaudi.so md5 mismatch" >&2; exit 1; }
# The runtime staging files are not build outputs; the old tree carries them
# and the launcher uses it as the fallback source for the slot.
while read -r rf rmd5; do
    [ -n "$rf" ] || continue
    [ "$(md5sum "$TREE_OLD/$rf" 2>/dev/null | awk '{print $1}')" = "$rmd5" ] \
        || { echo "gate: old tree runtime file $rf missing or md5 != $rmd5" >&2; exit 1; }
done <<'EOF'
libscal.so c129c138ad9df07dd62014fc3d47c62b
libhl_logger.so 0afab21ba68226c71d8489da66a609a4
kernels/tpc_func_lut.bin f1af3039183cfc49dccd48fc14bea483
kernels/tpc_func_lut32.bin b5de768aa9e215d7f063d477a32e02a8
EOF
OLD_REV="$(head -n 1 "$TREE_OLD/h1472b_rev.txt" 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ "$OLD_REV" = "$OLD_REV_EXP" ] || { echo "gate: old tree rev '$OLD_REV' != $OLD_REV_EXP" >&2; exit 1; }
NEW_REV_EXP="$(head -n 1 "$TREE_NEW/h1476floor_rev.txt" 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$NEW_REV_EXP" ] || { echo "gate: new tree h1476floor_rev.txt missing/blank" >&2; exit 1; }

# ------------------------------------------------------------ lock handling
OUR_LOCK=0
lock_acquire() {
    local waited=0 ans
    while :; do
        ans=$(ssh -n -o ConnectTimeout=15 -o BatchMode=yes "$HOST" 'if [ ! -e /tmp/gaudi_card.lock ]; then mkdir /tmp/gaudi_card.lock 2>/dev/null && echo GOT || echo RACE; else echo HELD; fi' 2>/dev/null | tr -d '\r' | tail -1)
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
    sshq "cat > $_remote_logs/h1476floor_arm.sh" < "$ARM_LOCAL" || return 1
    local lm rm
    lm=$(md5sum "$ARM_LOCAL" | awk '{print $1}')
    rm=$(sshq "md5sum $_remote_logs/h1476floor_arm.sh" 2>/dev/null | awk '{print $1}' | tr -d '\r' | tail -1)
    [ "$lm" = "$rm" ] || { say "STOP: arm upload md5 mismatch local=$lm remote=$rm"; return 1; }
}

sync_compose() {
    sshq "mkdir -p $_remote_dir/docker-gaudi $_remote_logs" || return 1
    local f
    for f in docker-compose-run.yml docker-compose-profiling.yml run_in_container.sh; do
        _sync_to "$_script_dir/$f" "$_remote_dir/docker-gaudi/$f" || return 1
    done
}

remote_slot_md5() { # <path relative to slot>; ssh -n: never consume a caller loop's stdin
    ssh -n -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "md5sum $_remote_dir/build_gaudi/$1 2>/dev/null" 2>/dev/null | tr -d '\r' | awk '{print $1}' | tail -1
}

sync_side() { # <old|new>
    local side=$1 src name exp_obj exp_lib f lmd rmd need=0
    if [ "$side" = old ]; then
        src="$TREE_OLD"; name="$TREE_OLD_NAME"; exp_obj="$OLD_OBJ_MD5"; exp_lib="$OLD_LIB_MD5"
    else
        src="$TREE_NEW"; name="$TREE_NEW_NAME"; exp_obj="$NEW_OBJ_MD5"; exp_lib="$NEW_LIB_MD5"
    fi
    for f in llama-bench llama-cli test-backend-ops libggml-gaudi.so kernels/dequant_q8_0_f16_gaudi2.o kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin; do
        lmd=$(md5sum "$src/$f" 2>/dev/null | awk '{print $1}')
        if [ -z "$lmd" ]; then
            # Runtime/LUT files live only in the old tree; ensure_remote_runtime handles them.
            continue
        fi
        rmd=$(remote_slot_md5 "$f")
        if [ "$lmd" != "$rmd" ]; then need=1; fi
    done
    if [ "$need" = 0 ]; then
        say "SYNC skip side=$side (slot matches $name)"
        return 0
    fi
    say "SYNC push side=$side tree=$name -> slot build_gaudi"
    _sync_to "$src/" "$_remote_dir/build_gaudi/" || { say "STOP: sync push failed ($name)"; return 1; }
    local lm_lib lm_obj lm_lb lm_cli lm_tbo rm
    lm_lb=$(md5sum "$src/llama-bench" | awk '{print $1}')
    lm_cli=$(md5sum "$src/llama-cli" | awk '{print $1}')
    lm_tbo=$(md5sum "$src/test-backend-ops" | awk '{print $1}')
    lm_lib=$(md5sum "$src/libggml-gaudi.so" | awk '{print $1}')
    lm_obj=$(md5sum "$src/kernels/dequant_q8_0_f16_gaudi2.o" | awk '{print $1}')
    rm=$(remote_slot_md5 llama-bench); [ "$rm" = "$lm_lb" ] || { say "STOP: slot llama-bench md5=$rm expected=$lm_lb"; return 1; }
    rm=$(remote_slot_md5 llama-cli); [ "$rm" = "$lm_cli" ] || { say "STOP: slot llama-cli md5=$rm expected=$lm_cli"; return 1; }
    rm=$(remote_slot_md5 test-backend-ops); [ "$rm" = "$lm_tbo" ] || { say "STOP: slot test-backend-ops md5=$rm expected=$lm_tbo"; return 1; }
    rm=$(remote_slot_md5 libggml-gaudi.so); [ "$rm" = "$exp_lib" ] || { say "STOP: slot libggml-gaudi.so md5=$rm expected=$exp_lib"; return 1; }
    rm=$(remote_slot_md5 kernels/dequant_q8_0_f16_gaudi2.o); [ "$rm" = "$exp_obj" ] || { say "STOP: slot dequant object md5=$rm expected=$exp_obj"; return 1; }
    say "SYNC verified side=$side name=$name lib=$lm_lib obj=$lm_obj"
    return 0
}

ensure_remote_runtime() {
    local rel md5f rm
    while read -r rel md5f; do
        [ -n "$rel" ] || continue
        rm=$(remote_slot_md5 "$rel")
        if [ "$rm" != "$md5f" ]; then
            say "RUNTIME upload $rel (slot=${rm:-missing} expected=$md5f)"
            sshq "cat > $_remote_dir/build_gaudi/$rel" < "$TREE_OLD/$rel" || return 1
            rm=$(remote_slot_md5 "$rel")
            [ "$rm" = "$md5f" ] || { say "STOP: runtime file $rel md5=${rm:-missing} expected=$md5f"; return 1; }
        fi
    done <<'EOF'
libscal.so c129c138ad9df07dd62014fc3d47c62b
libhl_logger.so 0afab21ba68226c71d8489da66a609a4
kernels/tpc_func_lut.bin f1af3039183cfc49dccd48fc14bea483
kernels/tpc_func_lut32.bin b5de768aa9e215d7f063d477a32e02a8
EOF
    say "RUNTIME verified libscal.so libhl_logger.so kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin"
    return 0
}

preflight_container() { # <old|new>
    local side=$1 out
    out=$(timeout 180 ssh -o ConnectTimeout=30 -o BatchMode=yes "$HOST" \
        "cd $_remote_dir/docker-gaudi && env TEST_BACKEND=GAUDI0 'TEST_OPS=ADD' GGML_GAUDI_LAUNCH=hlthunk docker compose -f docker-compose-run.yml --profile device run --rm -T gaudi-device bash -c 'ls -la /mnt/build_gaudi/models/Qwen3.8-27B-q8.gguf /mnt/build_gaudi/models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf /mnt/run_logs/h1476floor_arm.sh /mnt/build_gaudi/llama-bench /mnt/build_gaudi/llama-cli /mnt/build_gaudi/test-backend-ops /mnt/build_gaudi/libggml-gaudi.so /mnt/build_gaudi/libscal.so /mnt/build_gaudi/libhl_logger.so /mnt/build_gaudi/kernels/tpc_func_lut.bin /mnt/build_gaudi/kernels/tpc_func_lut32.bin /mnt/build_gaudi/kernels/dequant_q8_0_f16_gaudi2.o && echo CONTAINER_H1476FLOOR_OK'" 2>&1)
    printf '%s\n' "$out" > "$OUT/preflight_${side}.log"
    case "$out" in
        *CONTAINER_H1476FLOOR_OK*) say "PREFLIGHT side=$side container models/arm/binaries/runtime OK ($OUT/preflight_${side}.log)"; return 0 ;;
        *) say "STOP: container preflight failed side=$side ($OUT/preflight_${side}.log)"; return 1 ;;
    esac
}

# ------------------------------------------------------------ record / gate
side_of() { # <stage>
    case "$1" in *_old|*_old_r1|*_old_r2) echo old ;; *) echo new ;; esac
}
stage_rev() { if [ "$(side_of "$1")" = old ]; then echo "$OLD_REV_EXP"; else echo "$NEW_REV_EXP"; fi; }
stage_src_tree() { if [ "$(side_of "$1")" = old ]; then echo "$TREE_OLD_NAME"; else echo "$TREE_NEW_NAME"; fi; }

bench_sel() { # <stage> -> llama-bench row label
    case "$1" in
        pp1b32_*) echo pp32 ;;
        pp1b64_*) echo pp64 ;;
        pp32_*)   echo pp32 ;;
        pp64_*)   echo pp64 ;;
        pp128_*)  echo pp128 ;;
        pp256_*)  echo pp256 ;;
        pp512_*)  echo pp512 ;;
    esac
}
bench_row() { grep -aE "\|[[:space:]]*$2[[:space:]]*\|" "$1" 2>/dev/null | tail -1 | tr -d '\r'; }
row_field() { printf '%s' "$1" | awk -F'|' '{print $(NF-1)}'; }
row_ts() { printf '%s' "$(row_field "$1")" | awk '{print $1}'; }
row_spread() { printf '%s' "$(row_field "$1")" | awk '{print $3}'; }

local_md5_list() { # <side> -> 4 binary md5s (bench, cli, test-backend-ops, libggml-gaudi.so)
    local t
    if [ "$1" = old ]; then t="$TREE_OLD"; else t="$TREE_NEW"; fi
    ( cd "$t" && md5sum llama-bench llama-cli test-backend-ops libggml-gaudi.so 2>/dev/null \
        | awk '{print $1}' | tr '\n' ' ' | sed 's/ *$//' )
}
raw_md5_4() {
    grep -a '^binary_md5:' "$1" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -4 \
        | tr '\n' ' ' | sed 's/ *$//'
}

write_record() { # <stage> <side> <rc> <r0> <r1> <elapsed> <raw> <clog>
    local st=$1 side=$2 rc=$3 r0=$4 r1=$5 elapsed=$6 raw=$7 clog=$8
    local kind row="" sel ts="" spr="" empty=na kn_line="" kn_tok="" batch_tok="" timing_tok="" trace_tok=""
    local tf="" tbytes=na tsha=na tempty=na opp=na opt=na eng=na ref=na tot=na reasons=na
    local f fault_n=0 err_n=0
    case "$st" in
        pp1b32_*|pp1b64_*) kind=pp1b ;;
        pp32_*|pp64_*|pp128_*|pp256_*|pp512_*) kind=bench ;;
        trace32_*) kind=trace ;;
        text100_*) kind=text ;;
        ops_*)     kind=ops ;;
        *)         kind=unknown ;;
    esac
    kn_line="$(grep -a '\[gaudi-knobs\]' "$raw" 2>/dev/null | head -1 | tr -d '\r')"
    if [ -n "$kn_line" ]; then
        kn_tok="$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_Q8_KXN=[^ ]*' | head -1)"
        batch_tok="$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_BATCH=[^ ]*' | head -1)"
        timing_tok="$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_LAUNCH_TIMING=[^ ]*' | head -1)"
        trace_tok="$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_CLAIM_TRACE=[^ ]*' | head -1)"
    fi
    case "$kind" in
        trace)
            eng=$(grep -ac 'mme-mulmat seam: Q8 strip ENGAGED' "$raw" 2>/dev/null || true); eng=${eng:-0}
            ref=$(grep -ac 'mme-mulmat seam: Q8 strip claim refused' "$raw" 2>/dev/null || true); ref=${ref:-0}
            tot=$(grep -ac 'mme-mulmat seam: Q8 strip' "$raw" 2>/dev/null || true); tot=${tot:-0}
            reasons=$(grep -a 'mme-mulmat seam: Q8 strip claim refused' "$raw" 2>/dev/null \
                | sed -E 's/.*refused [^ ]+ \(([^)]*)\).*/\1/' | sort | uniq -c \
                | sed 's/^ *//' | tr '\n' ';' | sed 's/;$//')
            [ -n "$reasons" ] || reasons="(none)" ;;
        text)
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
        bench|pp1b)
            sel="$(bench_sel "$st")"
            row="$(bench_row "$raw" "$sel")"
            if [ -n "$row" ]; then ts="$(row_ts "$row")"; spr="$(row_spread "$row")"; fi
            if ts_num "$ts"; then empty=no; else empty=yes; ts=""; spr=""; fi ;;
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
        echo "knobs_trace_token=$trace_tok"
        echo "knobs_line=$kn_line"
        echo "result_row=$row"
        echo "result_ts=$ts"
        echo "result_spread=$spr"
        echo "result_empty=$empty"
        echo "trace_engaged=$eng"
        echo "trace_refused=$ref"
        echo "trace_q8_strip_lines=$tot"
        echo "trace_reasons=$reasons"
        echo "ops_passed=$opp"
        echo "ops_total=$opt"
        echo "text_path=$tf"
        echo "text_sha256=$tsha"
        echo "text_bytes=$tbytes"
        echo "text_empty=$tempty"
        echo "raw_log=$raw"
        echo "console_log=$clog"
    } > "$OUT/record_${st}.txt"
}

arm_gate() { # <stage> <raw> <clog>; prints reason on fail
    local st=$1 raw=$2 clog=$3 side kind src exp_obj lm rm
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
    rm="$(raw_md5_4 "$raw")"
    if [ -z "$lm" ] || [ "$lm" != "$rm" ]; then
        echo "binary md5 mismatch side=$side (local '$lm' raw '$rm')"; return 1
    fi
    local kn_line kn_tok
    kn_line=$(grep -a '\[gaudi-knobs\]' "$raw" 2>/dev/null | head -1 | tr -d '\r')
    [ -n "$kn_line" ] || { echo "no [gaudi-knobs] line"; return 1; }
    kn_tok=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_Q8_KXN=[^ ]*' | head -1)
    [ "$kn_tok" = "GGML_GAUDI_Q8_KXN=(unset)" ] || { echo "knob token '$kn_tok' != GGML_GAUDI_Q8_KXN=(unset)"; return 1; }
    case " $kn_line " in *" GGML_GAUDI_BATCH=1 "*) ;; *) echo "knobs line lacks GGML_GAUDI_BATCH=1"; return 1 ;; esac
    case " $kn_line " in *" GGML_GAUDI_LAUNCH_TIMING=1 "*) ;; *) echo "knobs line lacks GGML_GAUDI_LAUNCH_TIMING=1"; return 1 ;; esac
    case "$st" in
        trace32_*)
            case " $kn_line " in *" GGML_GAUDI_CLAIM_TRACE=1 "*) ;; *) echo "trace arm lacks GGML_GAUDI_CLAIM_TRACE=1"; return 1 ;; esac
            local eng
            eng=$(grep -ac 'mme-mulmat seam: Q8 strip ENGAGED' "$raw" 2>/dev/null || true); eng=${eng:-0}
            if [ "$side" = new ]; then
                [ "$eng" -gt 0 ] || { echo "trace new engaged=0 (strip route not taken at 32)"; return 1; }
            else
                [ "$eng" -eq 0 ] || { echo "trace old engaged=$eng (strip route must not engage below old floor)"; return 1; }
            fi ;;
        *)
            case " $kn_line " in *" GGML_GAUDI_CLAIM_TRACE=(unset) "*) ;; *) echo "non-trace arm has GGML_GAUDI_CLAIM_TRACE set"; return 1 ;; esac ;;
    esac
    case "$st" in
        text100_*)
            local tf="$OUT/${st}.txt" bytes
            [ -s "$tf" ] || { echo "text file missing/empty: $tf"; return 1; }
            bytes=$(wc -c < "$tf" | tr -d ' ')
            [ "${bytes:-0}" -gt 0 ] || { echo "text file empty: $tf"; return 1; }
            grep -aq '^TEXT_FILE ' "$raw" || { echo "no TEXT_FILE line in raw log"; return 1; } ;;
        ops_*)
            local passed total
            passed=$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$raw" 2>/dev/null | tail -1 | cut -d' ' -f1 | cut -d/ -f1)
            total=$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$raw" 2>/dev/null | tail -1 | cut -d' ' -f1 | cut -d/ -f2)
            [ -n "$passed" ] && [ -n "$total" ] || { echo "no 'N/M tests passed' line"; return 1; }
            [ "$passed" = "$total" ] && [ "$passed" -gt 0 ] || { echo "tests passed $passed/$total"; return 1; }
            if grep -aqE ': FAIL|[0-9]+/[0-9]+ tests failed' "$raw" 2>/dev/null; then
                echo "failed test lines in ops log"; return 1
            fi ;;
        trace32_*)
            ;; # checked above
        *)
            local sel row ts
            sel="$(bench_sel "$st")"
            row=$(bench_row "$raw" "$sel")
            [ -n "$row" ] || { echo "no llama-bench row for $sel"; return 1; }
            ts=$(row_ts "$row")
            ts_num "$ts" || { echo "empty/non-numeric result ts '$ts'"; return 1; }
            awk -v t="$ts" 'BEGIN{exit !(t>0)}' || { echo "result ts not positive: '$ts'"; return 1; } ;;
    esac
    return 0
}

run_cell() { # <stage>
    local st=$1 side src_name rev rlog dst launchf cmdstr r0 r1 rc=0 t0 elapsed fault=0
    side="$(side_of "$st")"
    src_name="$(stage_src_tree "$st")"
    rev="$(stage_rev "$st")"
    cmdstr="bash /mnt/run_logs/h1476floor_arm.sh $st"
    rlog="${st}.${rev}.log"
    dst="$OUT/${st}.${rev}.log"
    launchf="$OUT/${st}.run_device.log"
    drop_page_cache
    r0=$(reset_count)
    t0=$(date +%s)
    say "ARM_START $st side=$side src_tree=$src_name rev=$rev resets_before=${r0:-?} cmd=$cmdstr"
    timeout "$TIMEOUT_S" ssh -o ConnectTimeout=30 -o BatchMode=yes "$HOST" \
        "cd $_remote_dir/docker-gaudi && env TEST_BACKEND=GAUDI0 'TEST_OPS=ADD' GGML_GAUDI_LAUNCH=hlthunk docker compose -f docker-compose-run.yml --profile device run --rm -T gaudi-device bash -c 'cd /mnt/build_gaudi || exit 1; \
        mkdir -p \$RUN_LOG_PATH/gaudi/h1476floor; \
        _log=\$RUN_LOG_PATH/gaudi/h1476floor/${rlog}; echo log file: \$_log; \
        : > \$_log; \
        tail -n +1 -f \$_log & _t=\$!; \
        env H1476FLOOR_SRC_TREE=${src_name} H1476FLOOR_SRC_REV=${rev} LD_LIBRARY_PATH=/mnt/build_gaudi:\$LD_LIBRARY_PATH $cmdstr > \$_log 2>&1 & _p=\$!; \
        wait \$_p; _rc=\$?; \
        sleep 0.3; kill \$_t 2>/dev/null; wait \$_t 2>/dev/null; \
        exit \$_rc'" \
        > "$launchf" 2>&1 || rc=$?
    elapsed=$(( $(date +%s) - t0 ))
    if sshq "test -f $_remote_logs/gaudi/h1476floor/${rlog}" 2>/dev/null; then
        sshq "cat $_remote_logs/gaudi/h1476floor/${rlog}" > "$dst" 2>/dev/null || true
    fi
    case "$st" in
        text100_old|text100_new)
            local fn
            for fn in "${st}.txt" "${st}.stdout.txt" "${st}.stderr.txt"; do
                if sshq "test -f $_remote_logs/gaudi/h1476floor/$fn" 2>/dev/null; then
                    sshq "cat $_remote_logs/gaudi/h1476floor/$fn" > "$OUT/$fn" 2>/dev/null || true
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

run_blocks() { # <old|new> <stage>...
    local side=$1; shift
    local st rc
    sync_side "$side" || { lock_release; exit 1; }
    ensure_remote_runtime || { lock_release; exit 1; }
    preflight_container "$side" || { lock_release; exit 1; }
    for st in "$@"; do
        run_cell "$st" || { rc=$?; say "PLAN_STOP side=$side stage=$st code=$rc"; lock_release; exit "$rc"; }
    done
    return 0
}

# ------------------------------------------------------------ main
lock_acquire || exit 5
why=$(card_busy)
if [ -n "$why" ]; then say "STOP: card not idle ($why)"; lock_release; exit 3; fi
resolve_remote || { lock_release; exit 1; }
upload_arm || { lock_release; exit 1; }
sync_compose || { say "STOP: compose sync failed"; lock_release; exit 1; }
say "START stage=$STAGE old=$TREE_OLD_NAME@$OLD_REV new=$TREE_NEW_NAME@$NEW_REV_EXP resets_before=$(reset_count)"

if [ "$STAGE" = all ]; then
    run_blocks old "${OLD_STAGES[@]}"
    say "SIDE_SWITCH old -> new (slot re-sync; measuring switch cost)"
    _sw0=$(date +%s)
    sync_side new || { lock_release; exit 1; }
    ensure_remote_runtime || { lock_release; exit 1; }
    preflight_container new || { lock_release; exit 1; }
    say "SIDE_SWITCH old -> new elapsed_s=$(( $(date +%s) - _sw0 ))"
    for st in "${NEW_STAGES[@]}"; do
        run_cell "$st" || { rc=$?; say "PLAN_STOP side=new stage=$st code=$rc"; lock_release; exit "$rc"; }
    done
else
    run_blocks "$(side_of "$STAGE")" "$STAGE"
fi

say "STAGE_DONE stage=$STAGE resets_after=$(reset_count)"
lock_release
lock_state=$(sshq 'if [ -e /tmp/gaudi_card.lock ]; then echo held; else echo free; fi' 2>/dev/null | tr -d '\r' | tail -1)
say "LOCK_STATE ${lock_state:-unknown}"
exit 0
