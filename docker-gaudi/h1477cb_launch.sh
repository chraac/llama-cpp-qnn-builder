#!/bin/bash
# h1477cb Q8 strip CB-residency gate launcher (dev box; one card owner).
#
# One product tree (build_gaudi_h1477_cb2, lane h1477-strip-cb-resident rebased
# on dev tip 3b1a84d80a) is synced into the card host's single build slot
# (~/gaudi-device/build_gaudi, mounted /mnt/build_gaudi in the container).
# All arms run on that same tree; only the knob differs:
#   off arms: GGML_GAUDI_MME_CB_RESIDENT=0 (legacy shared slot-3 path)
#   on arms : GGML_GAUDI_MME_CB_RESIDENT unset (default ON)
# GGML_GAUDI_Q8_KXN is unset in every arm (product default AUTO);
# GGML_GAUDI_BATCH=1 and GGML_GAUDI_LAUNCH_TIMING=1 are explicit.
#
# The launcher syncs the tree into the slot (models/ carried over), carries the
# runtime files (libscal.so, libhl_logger.so, tpc_func_lut*.bin) from
# build_gaudi_h1472b and verifies every md5 after the sync; the arm script
# gates the slot's libggml-gaudi.so and kernels/dequant_q8_0_f16_gaudi2.o
# md5s before every run. The arm script is uploaded to the card host's
# run_logs/ and invoked by absolute path as
#   bash /mnt/run_logs/h1477cb_arm.sh <stage>
# Nothing is written into the local build trees.
#
# Stages (one process each, foreground; off, on, on, off per length):
#   pp32_off_r1  pp32_on_r1  pp32_on_r2  pp32_off_r2
#   pp64_off     pp64_on
#   pp512_off_r1 pp512_on_r1 pp512_on_r2 pp512_off_r2
#   text327_off  text327_on
#   ops_on       ops_trace_on
#   rung_on
#
# usage:
#   h1477cb_launch.sh all
#   h1477cb_launch.sh <stage>
#   h1477cb_launch.sh summary
#
# Logs: run_logs/gaudi/device/h1477cb/
#   <stage>.<rev>.log        canonical per-arm raw log
#   <stage>.run_device.log   ssh/compose console capture
#   record_<stage>.txt       per-arm record (knobs, result, prepare/L10, rung, resets)
#   text327_{off,on}.{txt,stdout.txt,stderr.txt}
#   preflight.log, launch_<stage>.log, summary.txt
#
# Lock: /tmp/gaudi_card.lock on the card host, taken with mkdir and released
# with rmdir on every exit path; never removes a lock it did not create.
#
# Env: H1477CB_HOST (chraac@192.168.1.115), H1477CB_TIMEOUT_S (900),
# H1477CB_LOCK_WAIT_S (10800), H1477CB_LOCK_POLL_S (60).
#
# Exit codes: 0 complete, 1 arm failed / gate FAIL, 2 usage, 3 card busy,
# 4 card reset, 5 lock not acquired, 6 hard fault, 7 raw log missing, 8 gate FAIL.
set -u
cd "$(dirname "$0")/.." || exit 1
_script_dir="$(cd docker-gaudi && pwd)"

STAGE="${1:-}"
STAGES_PP32=(pp32_off_r1 pp32_on_r1 pp32_on_r2 pp32_off_r2)
STAGES_PP64=(pp64_off pp64_on)
STAGES_PP512=(pp512_off_r1 pp512_on_r1 pp512_on_r2 pp512_off_r2)
STAGES_TEXT=(text327_off text327_on)
STAGES_OPS=(ops_on ops_trace_on)
STAGES_RUNG=(rung_on)
ALL_STAGES=("${STAGES_PP32[@]}" "${STAGES_PP64[@]}" "${STAGES_PP512[@]}" "${STAGES_TEXT[@]}" "${STAGES_OPS[@]}" "${STAGES_RUNG[@]}")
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

HOST="${H1477CB_HOST:-chraac@192.168.1.115}"
OUT=run_logs/gaudi/device/h1477cb
mkdir -p "$OUT" || exit 1
LOG="$OUT/launch_${STAGE}.log"
ARM_LOCAL="$_script_dir/h1477cb_arm.sh"
TIMEOUT_S="${H1477CB_TIMEOUT_S:-900}"
LOCK_WAIT_S="${H1477CB_LOCK_WAIT_S:-10800}"
LOCK_POLL_S="${H1477CB_LOCK_POLL_S:-60}"
FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|Going to reset|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|kernel object md5 mismatch|slot tree does not match|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed|DEVICE FAULT'

TREE_NAME=build_gaudi_h1477_cb2
RUNTIME_TREE_NAME=build_gaudi_h1472b
OBJ_MD5=095440575458ea232ac6e99d281cc49c
LIB_MD5=3375f1c44a274cd346a64a438c04b6f3

say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }
sshq_n() { ssh -n -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }
reset_count() { sshq_n "journalctl -k | tr -d '\r' | grep 'Successfully finished resetting' | wc -l" 2>/dev/null | tr -d '\r' | tail -1 | tr -d ' '; }
card_busy() { sshq_n 'c=$(docker ps -q | wc -l); p=$(ps -eo comm= 2>/dev/null | grep -xE "llama-bench|llama-cli|llama-perplexity|llama-server|test-backend-ops|gaudi-bringup|p1_race.sh|p1_race" | tr "\n" " "); if [ "$c" != 0 ] || [ -n "$p" ]; then echo "busy: containers=$c procs=$p"; exit 0; fi; exit 1' 2>/dev/null; }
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

ANSI_RE='s/\x1b\[[0-9;]*m//g'
# Reconstruct the [gaudi-knobs] census line even when concurrent logging splits
# it across physical lines (continuation lines start with the next tokens).
knob_line_of() { # <raw-log>
    awk '!f && /\[gaudi-knobs\]/ { f=1; print; next }
         f { if ($0 ~ /^[ ]*(GGML_GAUDI_|GAUDI_)[A-Za-z0-9_]+=/) { print; next } exit }' \
        "$1" 2>/dev/null | sed -E "$ANSI_RE" | tr -d '\r' | tr '\n' ' ' | sed 's/ *$//'
}
# Whole-body token search (after `--- BEGIN <stage> ---`, which excludes the
# arm's own env echo lines); the [gaudi-knobs] print can be torn by concurrent
# logger output, so search the whole body rather than only its first line.
knob_body_tok() { # <raw> <stage> <name>
    local raw=$1 st=$2 name=$3 v
    v=$(sed -n "/^--- BEGIN ${st} ---/,\$p" "$raw" 2>/dev/null | sed -E "$ANSI_RE" \
        | grep -ao "${name}=[^ ]*" 2>/dev/null | head -1)
    printf '%s' "$v"
}

# ------------------------------------------------------------ summary only
ts_num() { case "$1" in ''|*[!0-9.]*|*.*.*) return 1 ;; *) return 0 ;; esac; }
rec_val() {
    local rec="$OUT/record_$1.txt"
    if [ -f "$rec" ]; then sed -n "s/^$2=//p" "$rec" | head -1 | tr -d '\r'; fi
}
ab_line() { # <label> <off_r1> <off_r2> <on_r1> <on_r2>
    local label=$1 or1=$2 or2=$3 on1=$4 on2=$5
    local o1 o2 n1 n2 os1 os2 ns1 ns2
    o1=$(rec_val "$or1" result_ts); o2=$(rec_val "$or2" result_ts)
    n1=$(rec_val "$on1" result_ts); n2=$(rec_val "$on2" result_ts)
    os1=$(rec_val "$or1" result_spread); os2=$(rec_val "$or2" result_spread)
    ns1=$(rec_val "$on1" result_spread); ns2=$(rec_val "$on2" result_spread)
    if ! ts_num "$o1" || ! ts_num "$o2" || ! ts_num "$n1" || ! ts_num "$n2"; then
        echo "$label | off=(${o1:-empty},${o2:-empty}) on=(${n1:-empty},${n2:-empty}) | REFUSE: missing/empty result"; return
    fi
    if ! awk -v a="$o1" -v b="$o2" -v c="$n1" -v d="$n2" 'BEGIN{exit !(a>0 && b>0 && c>0 && d>0)}'; then
        echo "$label | off=($o1,$o2) on=($n1,$n2) | REFUSE: non-positive result"; return
    fi
    local diff
    diff=$(awk -v a="$o1" -v b="$o2" -v c="$n1" -v d="$n2" 'BEGIN{mo=(a+b)/2; mn=(c+d)/2; printf "%+.2f", (mn/mo-1)*100}')
    awk -v l="$label" -v o1="$o1" -v o2="$o2" -v n1="$n1" -v n2="$n2" \
        -v os1="${os1:-?}" -v os2="${os2:-?}" -v ns1="${ns1:-?}" -v ns2="${ns2:-?}" -v d="$diff" \
        'BEGIN{mo=(o1+o2)/2; mn=(n1+n2)/2; printf "%s t/s: off run1=%.2f (+-%s) run2=%.2f (+-%s) mean=%.2f | on run1=%.2f (+-%s) run2=%.2f (+-%s) mean=%.2f | on vs off %s %%\n", l, o1, os1, o2, os2, mo, n1, ns1, n2, ns2, mn, d}'
}
ab_single() { # <label> <off_stage> <on_stage>
    local label=$1 oa=$2 na=$3 o n os ns diff
    o=$(rec_val "$oa" result_ts); n=$(rec_val "$na" result_ts)
    os=$(rec_val "$oa" result_spread); ns=$(rec_val "$na" result_spread)
    if ! ts_num "$o" || ! ts_num "$n"; then
        echo "$label | off=${o:-empty} on=${n:-empty} | REFUSE: missing/empty result"; return
    fi
    if ! awk -v a="$o" -v b="$n" 'BEGIN{exit !(a>0 && b>0)}'; then
        echo "$label | off=$o on=$n | REFUSE: non-positive result"; return
    fi
    diff=$(awk -v a="$o" -v b="$n" 'BEGIN{printf "%+.2f", (b/a-1)*100}')
    awk -v l="$label" -v o="$o" -v n="$n" -v os="${os:-?}" -v ns="${ns:-?}" -v d="$diff" \
        'BEGIN{printf "%s t/s: off=%.2f (+-%s) on=%.2f (+-%s) | on vs off %s %%\n", l, o, os, n, ns, d}'
}
summarize() {
    local sfile="$OUT/summary.txt"
    local emit
    emit() { printf '%s\n' "$*" | tee -a "$sfile"; }
    : > "$sfile"
    local rev_disp
    rev_disp="$(head -n 1 "$TREE_NAME/h1477cb_rev.txt" 2>/dev/null | tr -d '\r\n')"
    emit "=== h1477cb summary $(date -u +%FT%TZ) tree=$TREE_NAME@${rev_disp:-?} ==="
    emit "flagless: GGML_GAUDI_Q8_KXN unset in every arm; GGML_GAUDI_BATCH=1; GGML_GAUDI_LAUNCH_TIMING=1"
    emit "knob: off = GGML_GAUDI_MME_CB_RESIDENT=0, on = GGML_GAUDI_MME_CB_RESIDENT unset (default ON)"
    emit ""
    emit "$(ab_line pp32 pp32_off_r1 pp32_off_r2 pp32_on_r1 pp32_on_r2)"
    emit "$(ab_single pp64 pp64_off pp64_on)"
    emit "$(ab_line pp512 pp512_off_r1 pp512_off_r2 pp512_on_r1 pp512_on_r2)"
    emit ""
    local t0="$OUT/text327_off.txt" t1="$OUT/text327_on.txt" b0=0 b1=0 s0="" s1=""
    [ -f "$t0" ] && b0=$(wc -c < "$t0" | tr -d ' ')
    [ -f "$t1" ] && b1=$(wc -c < "$t1" | tr -d ' ')
    if [ "${b0:-0}" -eq 0 ] || [ "${b1:-0}" -eq 0 ]; then
        emit "text327 | NOT COMPARABLE (empty text file: off bytes=${b0:-0}, on bytes=${b1:-0})"
    else
        s0=$(sha256sum "$t0" | awk '{print $1}')
        s1=$(sha256sum "$t1" | awk '{print $1}')
        emit "text327 off sha256=$s0 bytes=$b0"
        emit "text327 on  sha256=$s1 bytes=$b1"
        if [ "$s0" = "$s1" ] && [ "$b0" = "$b1" ]; then emit "TEXT_MATCH sha256=$s0 bytes=$b0"
        else emit "TEXT_MISMATCH off=$s0/$b0 on=$s1/$b1"; fi
    fi
    emit ""
    emit "ops_on: passed=$(rec_val ops_on ops_passed) total=$(rec_val ops_on ops_total) strip_engaged=$(rec_val ops_on ops_engaged) rc=$(rec_val ops_on rc)"
    emit "ops_trace_on: passed=$(rec_val ops_trace_on ops_passed) total=$(rec_val ops_trace_on ops_total) strip_engaged=$(rec_val ops_trace_on ops_engaged) strip_engaged_names=$(rec_val ops_trace_on ops_engaged_names) rc=$(rec_val ops_trace_on rc)"
    emit "rung_on: pass_lines=$(rec_val rung_on rung_pass_lines) fail_lines=$(rec_val rung_on rung_fail_lines) nonzero_sign_mismatches=$(rec_val rung_on rung_nonzero_sign_mismatches) bucket_b=$(rec_val rung_on rung_bucket_b) bucket_c=$(rec_val rung_on rung_bucket_c) bucket_a=$(rec_val rung_on rung_bucket_a) bucket_a_full=$(rec_val rung_on rung_bucket_a_full) ref_nan=$(rec_val rung_on rung_ref_nan) kernel_nan=$(rec_val rung_on rung_kernel_nan) ref_pinf=$(rec_val rung_on rung_ref_pinf) kernel_pinf=$(rec_val rung_on rung_kernel_pinf) ref_ninf=$(rec_val rung_on rung_ref_ninf) kernel_ninf=$(rec_val rung_on rung_kernel_ninf) rc=$(rec_val rung_on rc)"
    emit "rung_on perf full plane: $(rec_val rung_on rung_perf_full_plane)"
    emit ""
    emit "Knobs line tokens (GGML_GAUDI_Q8_KXN must be (unset); off resident=0, on resident=(unset)):"
    local a
    for a in "${ALL_STAGES[@]}"; do
        [ -f "$OUT/record_${a}.txt" ] || { emit "  $a: NOT RUN"; continue; }
        emit "  $a: knobs_line=$(rec_val "$a" knobs_line_present) q8_kxn=$(rec_val "$a" knobs_token) resident=$(rec_val "$a" knobs_resident_token) batch=$(rec_val "$a" knobs_batch_token) timing=$(rec_val "$a" knobs_timing_token) claim_trace=$(rec_val "$a" knobs_claim_trace_token) resets=$(rec_val "$a" resets_before)->$(rec_val "$a" resets_after) rc=$(rec_val "$a" rc)"
    done
    emit ""
    emit "Per-arm prepare summary and L10 pass-cache lines:"
    for a in "${ALL_STAGES[@]}"; do
        [ -f "$OUT/record_${a}.txt" ] || { emit "  $a: NOT RUN"; continue; }
        emit "  $a: strip: $(rec_val "$a" strip_summary_line)"
        emit "  $a: l10:   $(rec_val "$a" l10_pass_cache_line)"
        emit "  $a: l10v2: $(rec_val "$a" l10_pass_cache_v2_line)"
        emit "  $a: graphs=$(rec_val "$a" l10_graphs) strip_calls=$(rec_val "$a" strip_calls) strip_us_total=$(rec_val "$a" strip_us_total) strip_engaged=$(rec_val "$a" ops_engaged)"
    done
    emit ""
    emit "summary written: $sfile"
}
if [ "$STAGE" = summary ]; then
    summarize
    exit 0
fi

# ------------------------------------------------------------ local gates
[ -f "$ARM_LOCAL" ] || { echo "gate: missing arm script: $ARM_LOCAL" >&2; exit 1; }
TREE="$(cd "$TREE_NAME" 2>/dev/null && pwd)" || { echo "gate: build tree missing: $TREE_NAME" >&2; exit 1; }
TREE="${TREE%/}"
RUNTIME_TREE="$(cd "$RUNTIME_TREE_NAME" 2>/dev/null && pwd)" || { echo "gate: runtime tree missing: $RUNTIME_TREE_NAME" >&2; exit 1; }
RUNTIME_TREE="${RUNTIME_TREE%/}"
for f in llama-bench llama-cli test-backend-ops gaudi-bringup libggml-gaudi.so kernels/dequant_q8_0_f16_gaudi2.o; do
    [ -f "$TREE/$f" ] || { echo "gate: tree lacks $f" >&2; exit 1; }
done
[ "$(md5sum "$TREE/kernels/dequant_q8_0_f16_gaudi2.o" | awk '{print $1}')" = "$OBJ_MD5" ] || { echo "gate: dequant object md5 mismatch" >&2; exit 1; }
[ "$(md5sum "$TREE/libggml-gaudi.so" | awk '{print $1}')" = "$LIB_MD5" ] || { echo "gate: libggml-gaudi.so md5 mismatch" >&2; exit 1; }
while read -r rf rmd5; do
    [ "$(md5sum "$RUNTIME_TREE/$rf" 2>/dev/null | awk '{print $1}')" = "$rmd5" ] \
        || { echo "gate: runtime file $rf missing or md5 != $rmd5 in $RUNTIME_TREE_NAME" >&2; exit 1; }
done <<'EOF'
libscal.so c129c138ad9df07dd62014fc3d47c62b
libhl_logger.so 0afab21ba68226c71d8489da66a609a4
kernels/tpc_func_lut.bin f1af3039183cfc49dccd48fc14bea483
kernels/tpc_func_lut32.bin b5de768aa9e215d7f063d477a32e02a8
EOF
REV_EXP="$(head -n 1 "$TREE/h1477cb_rev.txt" 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV_EXP" ] || { echo "gate: h1477cb_rev.txt missing/blank in $TREE_NAME" >&2; exit 1; }

# ------------------------------------------------------------ lock handling
OUR_LOCK=0
lock_acquire() {
    local waited=0 ans
    while :; do
        ans=$(printf '%s' "$(sshq_n 'if [ ! -e /tmp/gaudi_card.lock ]; then mkdir /tmp/gaudi_card.lock 2>/dev/null && echo GOT || echo RACE; else echo HELD; fi' 2>/dev/null)" | tr -d '\r' | tail -1)
        case "$ans" in
            GOT) OUR_LOCK=1; return 0 ;;
            RACE) sleep 2 ;;
            HELD) [ "$waited" -ge "$LOCK_WAIT_S" ] && { say "STOP: card lock held ${LOCK_WAIT_S}s; not stealing the card"; return 1; }; say "WAIT: /tmp/gaudi_card.lock held; polling (waited ${waited}s, limit ${LOCK_WAIT_S}s)"; sleep "$LOCK_POLL_S"; waited=$((waited + LOCK_POLL_S)) ;;
            *) [ "$waited" -ge "$LOCK_WAIT_S" ] && { say "STOP: ssh/lock probe failed after ${waited}s"; return 1; }; sleep "$LOCK_POLL_S"; waited=$((waited + LOCK_POLL_S)) ;;
        esac
    done
}
lock_release() { if [ "$OUR_LOCK" = 1 ]; then sshq_n 'rmdir /tmp/gaudi_card.lock 2>/dev/null || true' >/dev/null 2>&1; OUR_LOCK=0; fi; }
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
    abs=$(sshq_n "mkdir -p $_remote_dir && cd $_remote_dir && pwd" 2>/dev/null | tr -d '\r' | tail -1)
    [ -n "$abs" ] || { say "STOP: cannot resolve remote dir '$_remote_dir'"; return 1; }
    _remote_dir="$abs"
    _remote_logs="$_remote_dir/run_logs"
    return 0
}

upload_arm() {
    sshq_n "mkdir -p $_remote_logs" >/dev/null 2>&1 || return 1
    sshq "cat > $_remote_logs/h1477cb_arm.sh" < "$ARM_LOCAL" || return 1
    local lm rm
    lm=$(md5sum "$ARM_LOCAL" | awk '{print $1}')
    rm=$(sshq_n "md5sum $_remote_logs/h1477cb_arm.sh" 2>/dev/null | awk '{print $1}' | tr -d '\r' | tail -1)
    [ "$lm" = "$rm" ] || { say "STOP: arm upload md5 mismatch local=$lm remote=$rm"; return 1; }
}

sync_compose() {
    sshq_n "mkdir -p $_remote_dir/docker-gaudi $_remote_logs" || return 1
    local f
    for f in docker-compose-run.yml docker-compose-profiling.yml run_in_container.sh; do
        _sync_to "$_script_dir/$f" "$_remote_dir/docker-gaudi/$f" || return 1
    done
}

remote_slot_md5() { # <path relative to slot>; ssh -n: never consume a caller loop's stdin
    ssh -n -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "md5sum $_remote_dir/build_gaudi/$1 2>/dev/null" 2>/dev/null | tr -d '\r' | awk '{print $1}' | tail -1
}

sync_tree() {
    local src="$TREE" name="$TREE_NAME" f lmd rmd need=0
    for f in llama-bench llama-cli test-backend-ops gaudi-bringup libggml-gaudi.so kernels/dequant_q8_0_f16_gaudi2.o; do
        lmd=$(md5sum "$src/$f" 2>/dev/null | awk '{print $1}')
        rmd=$(remote_slot_md5 "$f")
        if [ "$lmd" != "$rmd" ]; then need=1; fi
    done
    if [ "$need" = 0 ]; then
        say "SYNC skip tree=$name (slot matches)"
        return 0
    fi
    say "SYNC push tree=$name -> slot build_gaudi"
    _sync_to "$src/" "$_remote_dir/build_gaudi/" || { say "STOP: sync push failed ($name)"; return 1; }
    local lm_lib lm_obj lm_lb lm_cli lm_tbo lm_bu rm
    lm_lb=$(md5sum "$src/llama-bench" | awk '{print $1}')
    lm_cli=$(md5sum "$src/llama-cli" | awk '{print $1}')
    lm_tbo=$(md5sum "$src/test-backend-ops" | awk '{print $1}')
    lm_bu=$(md5sum "$src/gaudi-bringup" | awk '{print $1}')
    lm_lib=$(md5sum "$src/libggml-gaudi.so" | awk '{print $1}')
    lm_obj=$(md5sum "$src/kernels/dequant_q8_0_f16_gaudi2.o" | awk '{print $1}')
    rm=$(remote_slot_md5 llama-bench); [ "$rm" = "$lm_lb" ] || { say "STOP: slot llama-bench md5=$rm expected=$lm_lb"; return 1; }
    rm=$(remote_slot_md5 llama-cli); [ "$rm" = "$lm_cli" ] || { say "STOP: slot llama-cli md5=$rm expected=$lm_cli"; return 1; }
    rm=$(remote_slot_md5 test-backend-ops); [ "$rm" = "$lm_tbo" ] || { say "STOP: slot test-backend-ops md5=$rm expected=$lm_tbo"; return 1; }
    rm=$(remote_slot_md5 gaudi-bringup); [ "$rm" = "$lm_bu" ] || { say "STOP: slot gaudi-bringup md5=$rm expected=$lm_bu"; return 1; }
    rm=$(remote_slot_md5 libggml-gaudi.so); [ "$rm" = "$LIB_MD5" ] || [ "$rm" = "$lm_lib" ] || { say "STOP: slot libggml-gaudi.so md5=$rm expected=$LIB_MD5"; return 1; }
    rm=$(remote_slot_md5 kernels/dequant_q8_0_f16_gaudi2.o); [ "$rm" = "$OBJ_MD5" ] || { say "STOP: slot dequant object md5=$rm expected=$OBJ_MD5"; return 1; }
    say "SYNC verified tree=$name lib=$lm_lib obj=$lm_obj bringup=$lm_bu"
    return 0
}

ensure_remote_runtime() {
    local rel md5f rm
    while read -r rel md5f; do
        [ -n "$rel" ] || continue
        rm=$(remote_slot_md5 "$rel")
        if [ "$rm" != "$md5f" ]; then
            say "RUNTIME upload $rel (slot=${rm:-missing} expected=$md5f)"
            sshq "cat > $_remote_dir/build_gaudi/$rel" < "$RUNTIME_TREE/$rel" || return 1
            rm=$(remote_slot_md5 "$rel")
            [ "$rm" = "$md5f" ] || { say "STOP: runtime file $rel md5=${rm:-missing} expected=$md5f"; return 1; }
        fi
        say "RUNTIME verified $rel md5=$rm"
    done <<'EOF'
libscal.so c129c138ad9df07dd62014fc3d47c62b
libhl_logger.so 0afab21ba68226c71d8489da66a609a4
kernels/tpc_func_lut.bin f1af3039183cfc49dccd48fc14bea483
kernels/tpc_func_lut32.bin b5de768aa9e215d7f063d477a32e02a8
EOF
    return 0
}

preflight_container() {
    local out
    out=$(timeout 180 ssh -n -o ConnectTimeout=30 -o BatchMode=yes "$HOST" \
        "cd $_remote_dir/docker-gaudi && env TEST_BACKEND=GAUDI0 'TEST_OPS=ADD' GGML_GAUDI_LAUNCH=hlthunk docker compose -f docker-compose-run.yml --profile device run --rm -T gaudi-device bash -c 'ls -la /mnt/build_gaudi/models/Qwen3.8-27B-q8.gguf /mnt/run_logs/h1477cb_arm.sh /mnt/build_gaudi/llama-bench /mnt/build_gaudi/llama-cli /mnt/build_gaudi/test-backend-ops /mnt/build_gaudi/gaudi-bringup /mnt/build_gaudi/libggml-gaudi.so /mnt/build_gaudi/libscal.so /mnt/build_gaudi/libhl_logger.so /mnt/build_gaudi/kernels/tpc_func_lut.bin /mnt/build_gaudi/kernels/tpc_func_lut32.bin /mnt/build_gaudi/kernels/dequant_q8_0_f16_gaudi2.o && echo CONTAINER_H1477CB_OK'" 2>&1)
    printf '%s\n' "$out" > "$OUT/preflight.log"
    case "$out" in
        *CONTAINER_H1477CB_OK*) say "PREFLIGHT container model/arm/binaries/runtime OK ($OUT/preflight.log)"; return 0 ;;
        *) say "STOP: container preflight failed ($OUT/preflight.log)"; return 1 ;;
    esac
}

# ------------------------------------------------------------ record / gate
stage_knob() {
    case "$1" in
        *_off|*_off_*) echo off ;;
        *) echo on ;;
    esac
}
bench_sel() { # <stage> -> llama-bench row label
    case "$1" in
        pp32_*)  echo pp32 ;;
        pp64_*)  echo pp64 ;;
        pp512_*) echo pp512 ;;
        *)       echo "" ;;
    esac
}
bench_row() { grep -aE "\|[[:space:]]*$2[[:space:]]*\|" "$1" 2>/dev/null | tail -1 | tr -d '\r'; }
row_field() { printf '%s' "$1" | awk -F'|' '{print $(NF-1)}'; }
row_ts() { printf '%s' "$(row_field "$1")" | awk '{print $1}'; }
row_spread() { printf '%s' "$(row_field "$1")" | awk '{print $3}'; }

local_md5_list() { # 5 binary md5s (bench, cli, tbo, bringup, libggml-gaudi.so)
    ( cd "$TREE" && md5sum llama-bench llama-cli test-backend-ops gaudi-bringup libggml-gaudi.so 2>/dev/null \
        | awk '{print $1}' | tr '\n' ' ' | sed 's/ *$//' )
}
raw_md5_5() {
    grep -a '^binary_md5:' "$1" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -5 \
        | tr '\n' ' ' | sed 's/ *$//'
}

write_record() { # <stage> <rc> <r0> <r1> <elapsed> <raw> <clog>
    local st=$1 rc=$2 r0=$3 r1=$4 elapsed=$5 raw=$6 clog=$7
    local knob kind row="" sel ts="" spr="" empty=na kn_line="" kn_tok="" kn_res="" batch_tok="" timing_tok="" trace_tok=""
    local strip_line="" strip_calls="" strip_us="" l10_line="" l10v2_line="" l10_graphs=""
    local tf="" tbytes=na tsha=na tempty=na opp=na opt=na oeng=0 oengn="" f fault_n=0 err_n=0
    local objmd5="" rpass=na rfail=na rnonzero=na rba=na rbb=na rbc=na rbaf=na
    local rrnan=na rgnan=na rrpinf=na rgpinf=na rrninf=na rgninf=na rperf=""
    knob="$(stage_knob "$st")"
    case "$st" in
        pp512_*)       kind=pp512 ;;
        pp32_*)        kind=pp32 ;;
        pp64_*)        kind=pp64 ;;
        text327_*)     kind=text ;;
        ops_trace_*)   kind=ops_trace ;;
        ops_*)         kind=ops ;;
        rung_*)        kind=rung ;;
        *)             kind=unknown ;;
    esac
    kn_line="$(knob_line_of "$raw")"
    kn_tok=$(knob_body_tok "$raw" "$st" GGML_GAUDI_Q8_KXN)
    [ -n "$kn_tok" ] || kn_tok=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_Q8_KXN=[^ ]*' | head -1)
    kn_res=$(knob_body_tok "$raw" "$st" GGML_GAUDI_MME_CB_RESIDENT)
    [ -n "$kn_res" ] || kn_res=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_MME_CB_RESIDENT=[^ ]*' | head -1)
    batch_tok=$(knob_body_tok "$raw" "$st" GGML_GAUDI_BATCH)
    [ -n "$batch_tok" ] || batch_tok=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_BATCH=[^ ]*' | head -1)
    timing_tok=$(knob_body_tok "$raw" "$st" GGML_GAUDI_LAUNCH_TIMING)
    [ -n "$timing_tok" ] || timing_tok=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_LAUNCH_TIMING=[^ ]*' | head -1)
    trace_tok=$(knob_body_tok "$raw" "$st" GGML_GAUDI_CLAIM_TRACE)
    [ -n "$trace_tok" ] || trace_tok=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_CLAIM_TRACE=[^ ]*' | head -1)
    objmd5=$(grep -a '^kernel_obj_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
    strip_line="$(grep -a '^strip mme prepare: ' "$raw" 2>/dev/null | tail -1 | tr -d '\r')"
    if [ -n "$strip_line" ]; then
        strip_calls="$(printf '%s' "$strip_line" | sed -n 's/^strip mme prepare: \([0-9][0-9]*\) calls,.*/\1/p')"
        strip_us="$(printf '%s' "$strip_line" | sed -n 's/^strip mme prepare: [0-9][0-9]* calls, \([0-9.]*\) us total,.*/\1/p')"
    fi
    l10_line="$(grep -a '\[gaudi-timing\] --- L10 pass cache: ' "$raw" 2>/dev/null | tail -1 | tr -d '\r')"
    l10v2_line="$(grep -a '\[gaudi-timing\] --- L10 pass cache v2: ' "$raw" 2>/dev/null | tail -1 | tr -d '\r')"
    if [ -n "$l10v2_line" ]; then
        l10_graphs="$(printf '%s' "$l10v2_line" | sed -n 's/.*L10 pass cache v2: \([0-9][0-9]*\) graphs.*/\1/p')"
    fi
    oeng=$(grep -ac 'Q8 strip ENGAGED' "$raw" 2>/dev/null || true); oeng=${oeng:-0}
    oengn=$(grep -a 'Q8 strip ENGAGED' "$raw" 2>/dev/null | sed -E "$ANSI_RE" | sed 's/.*Q8 strip ENGAGED //' | awk '{print $1}' | sort -u | tr '\n' ' ' | sed 's/ *$//')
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
        echo "knob=$knob"
        echo "kind=$kind"
        echo "rc=$rc"
        echo "resets_before=$r0"
        echo "resets_after=$r1"
        echo "elapsed_s=$elapsed"
        echo "fault_lines=$fault_n"
        echo "error_lines=$err_n"
        echo "knobs_line_present=$([ -n "$kn_line" ] && echo yes || echo no)"
        echo "knobs_token=$kn_tok"
        echo "knobs_resident_token=$kn_res"
        echo "knobs_batch_token=$batch_tok"
        echo "knobs_timing_token=$timing_tok"
        echo "knobs_claim_trace_token=$trace_tok"
        echo "knobs_line=$kn_line"
        echo "kernel_obj_md5=$objmd5"
        echo "strip_summary_present=$([ -n "$strip_line" ] && echo yes || echo no)"
        echo "strip_summary_line=$strip_line"
        echo "strip_calls=$strip_calls"
        echo "strip_us_total=$strip_us"
        echo "l10_pass_cache_line=$l10_line"
        echo "l10_pass_cache_v2_line=$l10v2_line"
        echo "l10_graphs=$l10_graphs"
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
        echo "text_path=$tf"
        echo "text_sha256=$tsha"
        echo "text_bytes=$tbytes"
        echo "text_empty=$tempty"
        echo "raw_log=$raw"
        echo "console_log=$clog"
    } > "$OUT/record_${st}.txt"
}

arm_gate() { # <stage> <raw> <clog>; prints reason on fail
    local st=$1 raw=$2 clog=$3 knob exp_res kn_line kn_tok kn_res kn_batch kn_tim kn_claim lm rm
    local got_src got_rev got_obj
    [ -s "$raw" ] || { echo "raw log missing/empty: $raw"; return 1; }
    local endline endrc
    endline=$(grep -a "^--- END $st rc=" "$raw" 2>/dev/null | tail -1 | tr -d '\r')
    [ -n "$endline" ] || { echo "no '--- END $st rc=' line"; return 1; }
    endrc=${endline##*rc=}; endrc=${endrc%% *}
    [ "$endrc" = 0 ] || { echo "arm END rc=$endrc"; return 1; }
    got_src=$(grep -a '^source_tree:' "$raw" 2>/dev/null | head -1 | sed 's/^source_tree:[[:space:]]*//' | tr -d '\r')
    [ "$got_src" = "$TREE_NAME" ] || { echo "source_tree '$got_src' != '$TREE_NAME'"; return 1; }
    got_rev=$(grep -a '^source_rev:' "$raw" 2>/dev/null | head -1 | sed 's/^source_rev:[[:space:]]*//' | tr -d '\r')
    [ "$got_rev" = "$REV_EXP" ] || { echo "source_rev '$got_rev' != '$REV_EXP'"; return 1; }
    got_obj=$(grep -a '^kernel_obj_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
    [ "$got_obj" = "$OBJ_MD5" ] || { echo "kernel object md5 '$got_obj' != $OBJ_MD5"; return 1; }
    lm="$(local_md5_list)"
    rm="$(raw_md5_5 "$raw")"
    if [ -z "$lm" ] || [ "$lm" != "$rm" ]; then
        echo "binary md5 mismatch (local '$lm' raw '$rm')"; return 1
    fi
    grep -aq '^strip mme prepare: ' "$raw" || { echo "no 'strip mme prepare:' teardown summary line"; return 1; }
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
            kn_line=$(knob_line_of "$raw")
            [ -n "$kn_line" ] || { echo "no [gaudi-knobs] line"; return 1; }
            kn_tok=$(knob_body_tok "$raw" "$st" GGML_GAUDI_Q8_KXN)
            [ -n "$kn_tok" ] || kn_tok=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_Q8_KXN=[^ ]*' | head -1)
            [ "$kn_tok" = "GGML_GAUDI_Q8_KXN=(unset)" ] || { echo "knob token '$kn_tok' != GGML_GAUDI_Q8_KXN=(unset)"; return 1; }
            kn_batch=$(knob_body_tok "$raw" "$st" GGML_GAUDI_BATCH)
            [ -n "$kn_batch" ] || kn_batch=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_BATCH=[^ ]*' | head -1)
            [ "$kn_batch" = "GGML_GAUDI_BATCH=1" ] || { echo "knobs tokens lack GGML_GAUDI_BATCH=1 (got '$kn_batch')"; return 1; }
            kn_tim=$(knob_body_tok "$raw" "$st" GGML_GAUDI_LAUNCH_TIMING)
            [ -n "$kn_tim" ] || kn_tim=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_LAUNCH_TIMING=[^ ]*' | head -1)
            [ "$kn_tim" = "GGML_GAUDI_LAUNCH_TIMING=1" ] || { echo "knobs tokens lack GGML_GAUDI_LAUNCH_TIMING=1 (got '$kn_tim')"; return 1; }
            knob="$(stage_knob "$st")"
            if [ "$knob" = off ]; then exp_res="GGML_GAUDI_MME_CB_RESIDENT=0"; else exp_res="GGML_GAUDI_MME_CB_RESIDENT=(unset)"; fi
            kn_res=$(knob_body_tok "$raw" "$st" GGML_GAUDI_MME_CB_RESIDENT)
            [ -n "$kn_res" ] || kn_res=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_MME_CB_RESIDENT=[^ ]*' | head -1)
            [ "$kn_res" = "$exp_res" ] || { echo "resident knob token '$kn_res' != $exp_res"; return 1; }
            case "$st" in
                ops_trace_*)
                    kn_claim=$(knob_body_tok "$raw" "$st" GGML_GAUDI_CLAIM_TRACE)
                    [ -n "$kn_claim" ] || kn_claim=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_CLAIM_TRACE=[^ ]*' | head -1)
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
        ops_*)
            local passed total eng
            passed=$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$raw" 2>/dev/null | tail -1 | cut -d' ' -f1 | cut -d/ -f1)
            total=$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$raw" 2>/dev/null | tail -1 | cut -d' ' -f1 | cut -d/ -f2)
            [ -n "$passed" ] && [ -n "$total" ] || { echo "no 'N/M tests passed' line"; return 1; }
            [ "$passed" = "$total" ] && [ "$passed" -gt 0 ] || { echo "tests passed $passed/$total"; return 1; }
            [ "$passed" = 808 ] && [ "$total" = 808 ] || { echo "MUL_MAT battery count $passed/$total != expected 808/808"; return 1; }
            if grep -aqE ': FAIL|[0-9]+/[0-9]+ tests failed' "$raw" 2>/dev/null; then
                echo "failed test lines in ops log"; return 1
            fi
            if [ "$st" = ops_trace_on ]; then
                eng=$(grep -ac 'Q8 strip ENGAGED' "$raw" 2>/dev/null || true); eng=${eng:-0}
                [ "$eng" -gt 0 ] || { echo "ops_trace_on: no Q8 strip ENGAGED lines"; return 1; }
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

run_cell() { # <stage>
    local st=$1 rlog dst launchf cmdstr r0 r1 rc=0 t0 elapsed fault=0
    cmdstr="bash /mnt/run_logs/h1477cb_arm.sh $st"
    rlog="${st}.${REV_EXP}.log"
    dst="$OUT/${st}.${REV_EXP}.log"
    launchf="$OUT/${st}.run_device.log"
    drop_page_cache
    r0=$(reset_count)
    t0=$(date +%s)
    say "ARM_START $st knob=$(stage_knob "$st") src_tree=$TREE_NAME rev=$REV_EXP resets_before=${r0:-?} cmd=$cmdstr"
    timeout "$TIMEOUT_S" ssh -o ConnectTimeout=30 -o BatchMode=yes "$HOST" \
        "cd $_remote_dir/docker-gaudi && env TEST_BACKEND=GAUDI0 'TEST_OPS=ADD' GGML_GAUDI_LAUNCH=hlthunk docker compose -f docker-compose-run.yml --profile device run --rm -T gaudi-device bash -c 'cd /mnt/build_gaudi || exit 1; \
        mkdir -p \$RUN_LOG_PATH/gaudi/h1477cb; \
        _log=\$RUN_LOG_PATH/gaudi/h1477cb/${rlog}; echo log file: \$_log; \
        : > \$_log; \
        tail -n +1 -f \$_log & _t=\$!; \
        env H1477CB_SRC_TREE=${TREE_NAME} H1477CB_SRC_REV=${REV_EXP} LD_LIBRARY_PATH=/mnt/build_gaudi:\$LD_LIBRARY_PATH $cmdstr > \$_log 2>&1 & _p=\$!; \
        wait \$_p; _rc=\$?; \
        sleep 0.3; kill \$_t 2>/dev/null; wait \$_t 2>/dev/null; \
        exit \$_rc'" \
        > "$launchf" 2>&1 || rc=$?
    elapsed=$(( $(date +%s) - t0 ))
    if sshq_n "test -f $_remote_logs/gaudi/h1477cb/${rlog}" 2>/dev/null; then
        sshq_n "cat $_remote_logs/gaudi/h1477cb/${rlog}" > "$dst" 2>/dev/null || true
    fi
    case "$st" in
        text327_*)
            local fn
            for fn in "${st}.txt" "${st}.stdout.txt" "${st}.stderr.txt"; do
                if sshq_n "test -f $_remote_logs/gaudi/h1477cb/$fn" 2>/dev/null; then
                    sshq_n "cat $_remote_logs/gaudi/h1477cb/$fn" > "$OUT/$fn" 2>/dev/null || true
                fi
            done
            ;;
    esac
    r1=$(reset_count)
    if [ -f "$dst" ]; then
        grep -aqE "$FAULT_RE" "$dst" && fault=1
    fi
    grep -aqE "$FAULT_RE" "$launchf" 2>/dev/null && fault=1
    write_record "$st" "$rc" "$r0" "$r1" "$elapsed" "$dst" "$launchf"
    say "ARM_END $st rc=$rc elapsed_s=$elapsed resets=${r0:-?}->${r1:-?} fault=$fault raw=$dst"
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

run_stage() { # <stage>
    local st=$1 rc=0
    run_cell "$st" || { rc=$?; say "PLAN_STOP stage=$st code=$rc"; lock_release; exit "$rc"; }
    return 0
}

# ------------------------------------------------------------ main
lock_acquire || exit 5
why=$(card_busy)
if [ -n "$why" ]; then say "STOP: card not idle ($why)"; lock_release; exit 3; fi
resolve_remote || { lock_release; exit 1; }
upload_arm || { lock_release; exit 1; }
sync_compose || { say "STOP: compose sync failed"; lock_release; exit 1; }
say "START stage=$STAGE tree=$TREE_NAME@$REV_EXP resets_before=$(reset_count)"

sync_tree || { lock_release; exit 1; }
ensure_remote_runtime || { lock_release; exit 1; }
preflight_container || { lock_release; exit 1; }

if [ "$STAGE" = all ]; then
    for st in "${ALL_STAGES[@]}"; do
        run_stage "$st"
    done
else
    run_stage "$STAGE"
fi

say "STAGE_DONE stage=$STAGE resets_after=$(reset_count)"
lock_release
lock_state=$(sshq_n 'if [ -e /tmp/gaudi_card.lock ]; then echo held; else echo free; fi' 2>/dev/null | tr -d '\r' | tail -1)
say "LOCK_STATE ${lock_state:-unknown}"
exit 0
