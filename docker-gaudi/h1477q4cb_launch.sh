#!/bin/bash
# h1477q4cb_launch.sh -- dev-box launcher for the h1477q4 Q4 strip-claim CB
# residency gate (27B Q4_0 fixture; tree build_gaudi_h1477_q4cb).
#
# One product tree is synced into the card host's single build slot
# (~/gaudi-device/build_gaudi, mounted /mnt/build_gaudi in the container).
# All arms run on that same tree; only the knob differs:
#   off arms: GGML_GAUDI_MME_CB_RESIDENT=0 (legacy shared slot-3 path)
#   on arms : GGML_GAUDI_MME_CB_RESIDENT unset (default ON)
# GGML_GAUDI_Q8_KXN and GGML_GAUDI_Q4_KXN are unset in every arm (product
# default AUTO); GGML_GAUDI_BATCH=1 and GGML_GAUDI_LAUNCH_TIMING=1 explicit.
#
# Stages (one process each, foreground; off, on, on, off per repeated length):
#   pp512_off_r1 pp512_off_r2 pp512_on_r1 pp512_on_r2  27B Q4 pp512 bench
#   pp256_off pp256_on
#   pp128_off pp128_on                                  (Q4 floor is 128)
#   tg256_off tg256_on
#   text327_off text327_on                              greedy text (~327-tok prompt)
#   ops_on                                              test-backend-ops MUL_MAT battery
#   ops_trace_on                                        same battery + GGML_GAUDI_CLAIM_TRACE=1
#
# Preflight: uploads the arm script, syncs the tree once through run_device.sh
# and runs `h1477q4cb_arm.sh preflight` inside the container; every binary,
# runtime file (libscal.so, libhl_logger.so, tpc_func_lut.bin, tpc_func_lut32.bin),
# kernel object and the rev file are md5-compared with the local tree, and the
# 27B Q4_0 model (models/Qwen3.8-27B-q4.gguf) must exist and be non-empty.
# Each arm's raw log header carries the same binary/luts md5s and the slot's
# kernel-object md5, which arm_gate compares against the local tree.
#
# Gate per arm: rc 0, no fault, knobs tokens flagless (Q8_KXN=(unset),
# Q4_KXN=(unset), BATCH=1, LAUNCH_TIMING=1, MME_CB_RESIDENT=0|(unset)),
# the `q4 strip mme prepare:` teardown line present, and its residency
# counters consistent with the knob: off -> skipped==calls, hits=inserted=0;
# on -> skipped=0, fallbacks=0, hits+inserted==calls; pp/text arms also
# require calls>0 (the Q4 strip claim ran) and on-arms inserted>=1, hits>=1.
# MUL_MAT battery: 808/808, no failed test lines.
#
# usage: bash docker-gaudi/h1477q4cb_launch.sh <list|all|<stage>|summary>
#
# Logs: run_logs/gaudi/device/h1477q4cb/
#   <stage>.<rev>.log        canonical per-arm raw log (written in container)
#   <stage>.run_device.log   ssh/compose console capture
#   text327_{off,on}.{txt,stdout.txt,stderr.txt}
#   record_<stage>.txt       per-arm record
#   preflight.log, launch.log, summary.txt
#
# Lock: /tmp/gaudi_card.lock on the card host, taken with mkdir and released
# with rmdir on every exit path; never removes a lock it did not create. All
# ssh calls inside loops use ssh -n.
#
# Exit codes: 0 complete, 1 arm failed / gate FAIL, 2 usage, 3 card busy,
# 4 card reset / reset count unreadable, 5 lock not acquired, 6 hard fault,
# 7 raw log missing, 8 gate FAIL.
set -u
cd "$(dirname "$0")/.." || exit 1

HOST="${H1477Q4CB_HOST:-chraac@192.168.1.115}"
TREE_ARG="${H1477Q4CB_TREE:-build_gaudi_h1477_q4cb}"
OUT=run_logs/gaudi/device/h1477q4cb
LOG="$OUT/launch.log"
ARM_LOCAL="docker-gaudi/h1477q4cb_arm.sh"
LOCK_WAIT_S="${H1477Q4CB_LOCK_WAIT_S:-10800}"
LOCK_POLL_S="${H1477Q4CB_LOCK_POLL_S:-60}"
TIMEOUT_S="${H1477Q4CB_TIMEOUT_S:-1800}"

ALL_STAGES=(pp512_off_r1 pp512_off_r2 pp512_on_r1 pp512_on_r2 pp256_off pp256_on pp128_off pp128_on tg256_off tg256_on text327_off text327_on ops_on ops_trace_on)
# h1477q4cb order-balanced wall recheck: first one discarded pp512_off warm-up arm (cold card after the peer's
# reset), then off, on, on, off per length (8 runs), same tree/binary/env.
RECHECK_WARM=(rc_pp512_off_warm)
RECHECK_STAGES=(rc_pp512_off_a rc_pp512_on_a rc_pp512_on_b rc_pp512_off_b rc_pp256_off_a rc_pp256_on_a rc_pp256_on_b rc_pp256_off_b)
# Repeat sequence (no warm-up; the first run's off arms differed more than the on arms and pp256 failed the rule).
RECHECK2_STAGES=(rc2_pp512_off_a rc2_pp512_on_a rc2_pp512_on_b rc2_pp512_off_b rc2_pp256_off_a rc2_pp256_on_a rc2_pp256_on_b rc2_pp256_off_b)
BIN_FILES="llama-bench llama-cli test-backend-ops gaudi-bringup libggml-gaudi.so libscal.so libhl_logger.so"
LUT_FILES="kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin"
MODEL_REL="models/Qwen3.8-27B-q4.gguf"
KOBJ_REL="kernels/dequant_q4_0_f16_blk128_gaudi2.o"
WANT_PREFLIGHT_N=12

FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|Going to reset|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|kernel object md5 mismatch|slot tree does not match|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed|DEVICE FAULT'
ANSI_RE='s/\x1b\[[0-9;]*m//g'

STAGE="${1:-}"
FORCE_ONE=0
case "$STAGE" in
    all|summary|recheck|recheck2) ;;
    list) ;;
    "")
        echo "usage: $0 list|all|recheck|recheck2|<stage>|summary" >&2
        echo "stages: ${ALL_STAGES[*]}" >&2
        echo "recheck: ${RECHECK_STAGES[*]}" >&2
        echo "recheck2: ${RECHECK2_STAGES[*]}" >&2
        exit 2 ;;
    *)
        _ok=0
        for _s in "${ALL_STAGES[@]}"; do [ "$_s" = "$STAGE" ] && _ok=1; done
        if [ "$_ok" != 1 ]; then
            echo "usage: $0 list|all|recheck|recheck2|<stage>|summary" >&2
            echo "stages: ${ALL_STAGES[*]}" >&2
            exit 2
        fi
        FORCE_ONE=1 ;;
esac

die() { echo "h1477q4cb_launch: $*" >&2; exit 1; }
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
md5_of() { md5sum "$1" 2>/dev/null | awk '{print $1}' | tr -d '\r\n'; }
sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }
sshqn() { ssh -n -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }
reset_count() {
    local n
    n=$(sshqn "journalctl -k 2>/dev/null | tr -d '\r' | grep -F 'Successfully finished resetting' | wc -l" 2>/dev/null | tr -d ' \r\n')
    printf '%s' "$n"
}
card_busy() {
    sshqn 'c=$(docker ps -q | wc -l); p=$(ps -eo comm= 2>/dev/null | grep -xE "llama-bench|llama-cli|llama-perplexity|llama-server|test-backend-ops|gaudi-bringup|p1_race.sh|p1_race" | tr "\n" " "); if [ "$c" != 0 ] || [ -n "$p" ]; then echo "busy: containers=$c procs=$p"; fi' 2>/dev/null | tr -d '\r' | tail -1
}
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

resolve_tree() {
    local a=$1 t
    case "$a" in
        /*|[A-Za-z]:[\\/]*) t="$a" ;;
        *) t="$(cd "$a" 2>/dev/null && pwd)" ;;
    esac
    [ -n "$t" ] && [ -d "$t" ] || return 1
    echo "${t%/}"
}
[ -f "$ARM_LOCAL" ] || die "missing arm script: $ARM_LOCAL"

print_list() {
    echo "h1477q4cb_launch.sh plan (${#ALL_STAGES[@]} arms; same tree build_gaudi_h1477_q4cb; off = MME_CB_RESIDENT=0, on = unset):"
    for _s in "${ALL_STAGES[@]}"; do
        case "$_s" in *_off|*_off_*) _k=off ;; *) _k=on ;; esac
        printf "  %-14s knob=%-3s\n" "$_s" "$_k"
    done
    echo "logs: run_logs/gaudi/device/h1477q4cb/"
}
[ "$STAGE" = list ] && { print_list; exit 0; }

TREE="$(resolve_tree "$TREE_ARG")" || die "build tree missing: $TREE_ARG"
for f in llama-bench llama-cli test-backend-ops gaudi-bringup libggml-gaudi.so libscal.so libhl_logger.so kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin $KOBJ_REL; do
    [ -f "$TREE/$f" ] || die "build tree $TREE lacks $f"
done
[ -f "$TREE/h1477q4cb_rev.txt" ] || [ -f "$TREE/build_rev.txt" ] || die "build tree $TREE lacks a rev file"
REV_RAW="$(head -n 1 "$TREE/h1477q4cb_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV_RAW" ] || REV_RAW="$(head -n 1 "$TREE/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV_RAW" ] || die "build tree $TREE rev file is blank"
REV="$(printf '%s' "$REV_RAW" | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV=unknown
EXP_OBJ="$(md5_of "$TREE/$KOBJ_REL")"
EXP_LIB="$(md5_of "$TREE/libggml-gaudi.so")"
[ -n "$EXP_OBJ" ] && [ -n "$EXP_LIB" ] || die "cannot md5 $KOBJ_REL / libggml-gaudi.so"
OE=$(grep -ao 'q4 strip mme prepare' "$TREE/libggml-gaudi.so" 2>/dev/null | wc -l | tr -d ' \r\n')
[ "${OE:-0}" -gt 0 ] || die "$TREE/libggml-gaudi.so lacks 'q4 strip mme prepare' -- wrong tree"
mkdir -p "$OUT" || die "cannot create $OUT"

OUR_LOCK=0
lock_release() {
    if [ "$OUR_LOCK" = 1 ]; then
        sshqn 'rmdir /tmp/gaudi_card.lock 2>/dev/null || true' >/dev/null 2>&1
        OUR_LOCK=0
    fi
}
lock_acquire() {
    local waited=0 ans
    while :; do
        ans=$(sshqn 'if [ ! -e /tmp/gaudi_card.lock ]; then mkdir /tmp/gaudi_card.lock 2>/dev/null && echo GOT || echo RACE; else echo HELD; fi' 2>/dev/null | tr -d '\r' | tail -1)
        case "$ans" in
            GOT) OUR_LOCK=1; return 0 ;;
            RACE) sleep 2; waited=$((waited + 2)) ;;
            HELD)
                if [ "$waited" -ge "$LOCK_WAIT_S" ]; then say "STOP: /tmp/gaudi_card.lock held ${LOCK_WAIT_S}s; not stealing the card"; return 1; fi
                say "WAIT: /tmp/gaudi_card.lock held; polling (waited ${waited}s, limit ${LOCK_WAIT_S}s, poll ${LOCK_POLL_S}s)"
                sleep "$LOCK_POLL_S"; waited=$((waited + LOCK_POLL_S)) ;;
            *)
                if [ "$waited" -ge "$LOCK_WAIT_S" ]; then say "STOP: ssh/lock probe failed after ${waited}s"; return 1; fi
                sleep "$LOCK_POLL_S"; waited=$((waited + LOCK_POLL_S)) ;;
        esac
    done
}

_remote_dir='~/gaudi-device'
_remote_logs=''
resolve_remote() {
    local abs
    abs=$(sshqn "mkdir -p $_remote_dir && cd $_remote_dir && pwd" 2>/dev/null | tr -d '\r' | tail -1)
    [ -n "$abs" ] || { say "STOP: cannot resolve remote dir '$_remote_dir'"; return 1; }
    _remote_dir="$abs"
    _remote_logs="$_remote_dir/run_logs"
    return 0
}
upload_arm() {
    sshqn "mkdir -p $_remote_logs" >/dev/null 2>&1 || return 1
    sshq "cat > $_remote_logs/h1477q4cb_arm.sh" < "$ARM_LOCAL" || return 1
    local lm rm
    lm=$(md5_of "$ARM_LOCAL")
    rm=$(sshqn "md5sum $_remote_logs/h1477q4cb_arm.sh" 2>/dev/null | awk '{print $1}' | tr -d '\r' | tail -1)
    [ "$lm" = "$rm" ] || { say "STOP: arm upload md5 mismatch local=$lm remote=$rm"; return 1; }
    return 0
}

local_md5_list() { ( cd "$TREE" && md5sum $BIN_FILES 2>/dev/null | awk '{print $1}' | tr '\n' ' ' | sed 's/ *$//' ); }
raw_md5_list() { grep -a '^binary_md5:' "$1" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -7 | tr '\n' ' ' | sed 's/ *$//'; }
local_luts_md5() { ( cd "$TREE" && md5sum $LUT_FILES 2>/dev/null | awk '{print $1}' | tr '\n' ' ' | sed 's/ *$//' ); }
raw_luts_md5() { grep -a '^luts_md5:' "$1" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -2 | tr '\n' ' ' | sed 's/ *$//'; }

preflight_sync() {
    say "PREFLIGHT sync+verify tree=$TREE via run_device (container preflight)"
    sshqn "rm -f $_remote_dir/.sync_hash" >/dev/null 2>&1 || true
    local out="$OUT/preflight.log" rc=0
    timeout 900 bash docker-gaudi/run_device.sh --host "$HOST" --sync-check --build-dir "$TREE" -- \
        env H1477Q4CB_PREFLIGHT=1 bash /mnt/run_logs/h1477q4cb_arm.sh preflight >"$out" 2>&1 || rc=$?
    if ! grep -aq 'PREFLIGHT_OK' "$out" || grep -aq 'PREFLIGHT_FAIL' "$out"; then
        say "STOP: preflight sync/verify failed rc=$rc ($out)"
        return 1
    fi
    local tag rel got want n=0 bad=0
    while read -r tag rel got; do
        [ "$tag" = PREFLIGHT_MD5 ] || continue
        [ -n "$rel" ] && [ -n "$got" ] || continue
        want="$(md5_of "$TREE/$rel")"
        if [ "$rel" = "$MODEL_REL" ]; then
            if [ -z "$got" ]; then say "PREFLIGHT_MD5 mismatch $rel remote=missing"; bad=$((bad + 1)); fi
        else
            if [ -z "$want" ] || [ "$want" != "$got" ]; then
                say "PREFLIGHT_MD5 mismatch $rel local=${want:-missing} remote=${got:-missing}"
                bad=$((bad + 1))
            fi
        fi
        n=$((n + 1))
    done < <(grep -a '^PREFLIGHT_MD5 ' "$out" | tr -d '\r')
    if [ "$bad" != 0 ] || [ "$n" -ne "$WANT_PREFLIGHT_N" ]; then
        say "STOP: preflight runtime/object md5 gate failed (checked=$n bad=$bad, want $WANT_PREFLIGHT_N files) ($out)"
        return 1
    fi
    say "PREFLIGHT OK: $n files verified after sync (binaries, 4 runtime files, kernel object, model, rev; md5 == local) ($out)"
    return 0
}

# ------------------------------------------------------------ record / gate
knob_line_of() {
    awk '!f && /\[gaudi-knobs\]/ { f=1; print; next }
         f { if ($0 ~ /^[ ]*(GGML_GAUDI_|GAUDI_)[A-Za-z0-9_]+=/) { print; next } exit }' "$1" 2>/dev/null | sed -E "$ANSI_RE" | tr -d '\r' | tr '\n' ' ' | sed 's/ *$//'
}
knob_body_tok() { # <raw> <stage> <name>
    local raw=$1 st=$2 name=$3 v
    v=$(sed -n "/^--- BEGIN ${st} ---/,\$p" "$raw" 2>/dev/null | sed -E "$ANSI_RE" | grep -ao "${name}=[^ ]*" 2>/dev/null | head -1)
    printf '%s' "$v"
}
stage_knob() { case "$1" in *_off|*_off_*) echo off ;; *) echo on ;; esac; }
bench_sel() { case "$1" in *pp512_*) echo pp512 ;; *pp256_*) echo pp256 ;; *pp128_*) echo pp128 ;; *tg256_*) echo tg256 ;; *) echo "" ;; esac; }
bench_row() { grep -aE "\|[[:space:]]*$2[[:space:]]*\|" "$1" 2>/dev/null | tail -1 | tr -d '\r'; }
row_field() { printf '%s' "$1" | awk -F'|' '{print $(NF-1)}'; }
row_ts() { printf '%s' "$(row_field "$1")" | awk '{print $1}'; }
row_spread() { printf '%s' "$(row_field "$1")" | awk '{print $3}'; }
ts_num() { case "$1" in ''|*[!0-9.]*|*.*.*) return 1 ;; *) return 0 ;; esac; }
rec_val() { local rec="$OUT/record_$1.txt"; [ -f "$rec" ] && sed -n "s/^$2=//p" "$rec" | head -1 | tr -d '\r'; }
strip_stat() { # <line> <field>
    printf '%s' "$1" | grep -aoE "$2=[0-9]+" | head -1 | cut -d= -f2
}
strip_calls_count() { # <teardown line>: the prose "<N> calls," count
    printf '%s' "$1" | sed -n 's/^[A-Za-z0-9 ]*mme prepare: \([0-9][0-9]*\) calls,.*/\1/p'
}
strip_total_us() {
    printf '%s' "$1" | sed -n 's/^[A-Za-z0-9 ]*mme prepare: [0-9][0-9]* calls, \([0-9.]*\) us total,.*/\1/p'
}
strip_mean_us() {
    printf '%s' "$1" | sed -n 's/^[A-Za-z0-9 ]*mme prepare: [0-9][0-9]* calls, [0-9.]* us total, \([0-9.]*\) us\/call mean,.*/\1/p'
}

write_record() { # <stage> <rc> <r0> <r1> <elapsed> <raw> <clog>
    local st=$1 rc=$2 r0=$3 r1=$4 elapsed=$5 raw=$6 clog=$7
    local knob kind kn_line="" kn_q8="" kn_q4="" kn_res="" kn_batch="" kn_tim="" kn_claim=""
    local strip_line="" q4c="" q4tot="" q4mean="" q4h="" q4i="" q4s="" q4f="" q4bf="" q8line="" q8c="" l10line=""
    local sel="" row="" ts="" spr="" tf="" tbytes=na tsha=na opp=na opt=na eng4=0 eng8=0 objmd5="" fault_n=0
    knob="$(stage_knob "$st")"
    case "$st" in
        pp512_*|rc_pp512_*|rc2_pp512_*) kind=pp512 ;; pp256_*|rc_pp256_*|rc2_pp256_*) kind=pp256 ;; pp128_*) kind=pp128 ;; tg256_*) kind=tg256 ;;
        text327_*) kind=text ;; ops_trace_*) kind=ops_trace ;; ops_*) kind=ops ;; *) kind=unknown ;;
    esac
    kn_line="$(knob_line_of "$raw")"
    kn_q8=$(knob_body_tok "$raw" "$st" GGML_GAUDI_Q8_KXN); [ -n "$kn_q8" ] || kn_q8=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_Q8_KXN=[^ ]*' | head -1)
    kn_q4=$(knob_body_tok "$raw" "$st" GGML_GAUDI_Q4_KXN); [ -n "$kn_q4" ] || kn_q4=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_Q4_KXN=[^ ]*' | head -1)
    kn_res=$(knob_body_tok "$raw" "$st" GGML_GAUDI_MME_CB_RESIDENT); [ -n "$kn_res" ] || kn_res=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_MME_CB_RESIDENT=[^ ]*' | head -1)
    kn_batch=$(knob_body_tok "$raw" "$st" GGML_GAUDI_BATCH); [ -n "$kn_batch" ] || kn_batch=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_BATCH=[^ ]*' | head -1)
    kn_tim=$(knob_body_tok "$raw" "$st" GGML_GAUDI_LAUNCH_TIMING); [ -n "$kn_tim" ] || kn_tim=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_LAUNCH_TIMING=[^ ]*' | head -1)
    kn_claim=$(knob_body_tok "$raw" "$st" GGML_GAUDI_CLAIM_TRACE); [ -n "$kn_claim" ] || kn_claim=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_CLAIM_TRACE=[^ ]*' | head -1)
    objmd5=$(grep -a '^kernel_obj_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
    strip_line="$(grep -a '^q4 strip mme prepare: ' "$raw" 2>/dev/null | tail -1 | tr -d '\r')"
    if [ -n "$strip_line" ]; then
        q4c=$(strip_calls_count "$strip_line"); q4tot=$(strip_total_us "$strip_line"); q4mean=$(strip_mean_us "$strip_line")
        q4h=$(strip_stat "$strip_line" hits); q4i=$(strip_stat "$strip_line" inserted)
        q4s=$(strip_stat "$strip_line" skipped); q4f=$(strip_stat "$strip_line" fallbacks); q4bf=$(strip_stat "$strip_line" build_failed)
    fi
    q8line="$(grep -a '^strip mme prepare: ' "$raw" 2>/dev/null | tail -1 | tr -d '\r')"
    if [ -n "$q8line" ]; then q8c=$(strip_calls_count "$q8line"); fi
    l10line="$(grep -a '\[gaudi-timing\] --- L10 pass cache: ' "$raw" 2>/dev/null | tail -1 | tr -d '\r')"
    eng4=$(grep -acE 'mme-mulmat seam: strip ENGAGED' "$raw" 2>/dev/null || true); eng4=${eng4:-0}
    eng8=$(grep -ac 'Q8 strip ENGAGED' "$raw" 2>/dev/null || true); eng8=${eng8:-0}
    case "$kind" in
        text)
            tf="$OUT/${st}.txt"
            if [ -f "$tf" ]; then
                tbytes=$(wc -c < "$tf" | tr -d ' ')
                tsha=$(sha256sum "$tf" | awk '{print $1}')
            else tbytes=0; tsha=missing; fi ;;
        ops|ops_trace)
            opp=$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$raw" 2>/dev/null | tail -1 | cut -d' ' -f1 | cut -d/ -f1)
            opt=$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$raw" 2>/dev/null | tail -1 | cut -d' ' -f1 | cut -d/ -f2)
            [ -n "$opp" ] || opp=empty; [ -n "$opt" ] || opt=empty ;;
        *)
            sel="$(bench_sel "$st")"
            if [ -n "$sel" ]; then row="$(bench_row "$raw" "$sel")"; if [ -n "$row" ]; then ts="$(row_ts "$row")"; spr="$(row_spread "$row")"; fi; fi ;;
    esac
    fault_n=0
    for f in "$raw" "$clog"; do
        if [ -f "$f" ]; then local _n; _n=$(grep -acE "$FAULT_RE" "$f" 2>/dev/null || true); _n=${_n:-0}; fault_n=$((fault_n + _n)); fi
    done
    {
        echo "arm=$st"
        echo "knob=$knob"
        echo "kind=$kind"
        echo "rc=$rc"
        echo "resets_before=$r0"
        echo "resets_after=$r1"
        echo "elapsed_s=$elapsed"
        echo "fault_lines=$fault_n"
        echo "knobs_line_present=$([ -n "$kn_line" ] && echo yes || echo no)"
        echo "knobs_q8_token=$kn_q8"
        echo "knobs_q4_token=$kn_q4"
        echo "knobs_resident_token=$kn_res"
        echo "knobs_batch_token=$kn_batch"
        echo "knobs_timing_token=$kn_tim"
        echo "knobs_claim_trace_token=$kn_claim"
        echo "kernel_obj_md5=$objmd5"
        echo "q4_strip_line=$strip_line"
        echo "q4_calls=$q4c"
        echo "q4_total_us=$q4tot"
        echo "q4_mean_us=$q4mean"
        echo "q4_hits=$q4h"
        echo "q4_inserted=$q4i"
        echo "q4_skipped=$q4s"
        echo "q4_fallbacks=$q4f"
        echo "q4_build_failed=$q4bf"
        echo "q8_strip_line=$q8line"
        echo "q8_calls=$q8c"
        echo "l10_pass_cache_line=$l10line"
        echo "q4_strip_engaged=$eng4"
        echo "q8_strip_engaged=$eng8"
        echo "result_row=$row"
        echo "result_ts=$ts"
        echo "result_spread=$spr"
        echo "ops_passed=$opp"
        echo "ops_total=$opt"
        echo "text_path=$tf"
        echo "text_sha256=$tsha"
        echo "text_bytes=$tbytes"
        echo "raw_log=$raw"
        echo "console_log=$clog"
    } > "$OUT/record_${st}.txt"
}

arm_gate() { # <stage> <raw> <clog>
    local st=$1 raw=$2 clog=$3 knob exp_res kn_line kn_q8 kn_q4 kn_batch kn_tim kn_claim lm rm got_obj got_src got_rev
    [ -s "$raw" ] || { echo "raw log missing/empty: $raw"; return 1; }
    local endline endrc
    endline=$(grep -a "^--- END $st rc=" "$raw" 2>/dev/null | tail -1 | tr -d '\r')
    [ -n "$endline" ] || { echo "no '--- END $st rc=' line"; return 1; }
    endrc=${endline##*rc=}; endrc=${endrc%% *}
    [ "$endrc" = 0 ] || { echo "arm END rc=$endrc"; return 1; }
    got_src=$(grep -a '^source_tree:' "$raw" 2>/dev/null | head -1 | sed 's/^source_tree:[[:space:]]*//' | tr -d '\r')
    [ "$got_src" = "build_gaudi_h1477_q4cb" ] || { echo "source_tree '$got_src' != build_gaudi_h1477_q4cb"; return 1; }
    got_rev=$(grep -a '^source_rev:' "$raw" 2>/dev/null | head -1 | sed 's/^source_rev:[[:space:]]*//' | tr -d '\r')
    [ "$got_rev" = "$REV" ] || { echo "source_rev '$got_rev' != '$REV'"; return 1; }
    got_obj=$(grep -a '^kernel_obj_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
    [ "$got_obj" = "$EXP_OBJ" ] || { echo "kernel object md5 '$got_obj' != $EXP_OBJ"; return 1; }
    lm="$(local_md5_list)"; rm="$(raw_md5_list "$raw")"
    [ -n "$lm" ] && [ "$lm" = "$rm" ] || { echo "binary md5 mismatch (local '$lm' raw '$rm')"; return 1; }
    lm="$(local_luts_md5)"; rm="$(raw_luts_md5 "$raw")"
    [ -n "$lm" ] && [ "$lm" = "$rm" ] || { echo "luts md5 mismatch (local '$lm' raw '$rm')"; return 1; }
    if grep -aqE "$FAULT_RE" "$raw" 2>/dev/null || { [ -f "$clog" ] && grep -aqE "$FAULT_RE" "$clog" 2>/dev/null; }; then
        echo "hard fault line in raw/console log"; return 1
    fi
    # knob tokens: whole-body search (the [gaudi-knobs] line can be torn)
    kn_line=$(knob_line_of "$raw")
    [ -n "$kn_line" ] || { echo "no [gaudi-knobs] line"; return 1; }
    knob="$(stage_knob "$st")"
    kn_q8=$(knob_body_tok "$raw" "$st" GGML_GAUDI_Q8_KXN); [ -n "$kn_q8" ] || kn_q8=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_Q8_KXN=[^ ]*' | head -1)
    kn_q4=$(knob_body_tok "$raw" "$st" GGML_GAUDI_Q4_KXN); [ -n "$kn_q4" ] || kn_q4=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_Q4_KXN=[^ ]*' | head -1)
    kn_batch=$(knob_body_tok "$raw" "$st" GGML_GAUDI_BATCH); [ -n "$kn_batch" ] || kn_batch=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_BATCH=[^ ]*' | head -1)
    kn_tim=$(knob_body_tok "$raw" "$st" GGML_GAUDI_LAUNCH_TIMING); [ -n "$kn_tim" ] || kn_tim=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_LAUNCH_TIMING=[^ ]*' | head -1)
    kn_res=$(knob_body_tok "$raw" "$st" GGML_GAUDI_MME_CB_RESIDENT); [ -n "$kn_res" ] || kn_res=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_MME_CB_RESIDENT=[^ ]*' | head -1)
    [ "$kn_q8" = "GGML_GAUDI_Q8_KXN=(unset)" ] || { echo "knob token '$kn_q8' != GGML_GAUDI_Q8_KXN=(unset)"; return 1; }
    [ "$kn_q4" = "GGML_GAUDI_Q4_KXN=(unset)" ] || { echo "knob token '$kn_q4' != GGML_GAUDI_Q4_KXN=(unset)"; return 1; }
    [ "$kn_batch" = "GGML_GAUDI_BATCH=1" ] || { echo "knob token '$kn_batch' != GGML_GAUDI_BATCH=1"; return 1; }
    [ "$kn_tim" = "GGML_GAUDI_LAUNCH_TIMING=1" ] || { echo "knob token '$kn_tim' != GGML_GAUDI_LAUNCH_TIMING=1"; return 1; }
    if [ "$knob" = off ]; then exp_res="GGML_GAUDI_MME_CB_RESIDENT=0"; else exp_res="GGML_GAUDI_MME_CB_RESIDENT=(unset)"; fi
    [ "$kn_res" = "$exp_res" ] || { echo "resident knob token '$kn_res' != $exp_res"; return 1; }
    if [ "$st" = ops_trace_on ]; then
        kn_claim=$(knob_body_tok "$raw" "$st" GGML_GAUDI_CLAIM_TRACE); [ -n "$kn_claim" ] || kn_claim=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_CLAIM_TRACE=[^ ]*' | head -1)
        [ "$kn_claim" = "GGML_GAUDI_CLAIM_TRACE=1" ] || { echo "knob token '$kn_claim' != GGML_GAUDI_CLAIM_TRACE=1"; return 1; }
    fi
    # Q4 strip prepare teardown line + residency counters consistent with knob
    local sline q4c q4h q4i q4s q4f q4bf
    sline=$(grep -a '^q4 strip mme prepare: ' "$raw" 2>/dev/null | tail -1 | tr -d '\r')
    [ -n "$sline" ] || { echo "no 'q4 strip mme prepare:' teardown line"; return 1; }
    q4c=$(strip_calls_count "$sline"); q4h=$(strip_stat "$sline" hits); q4i=$(strip_stat "$sline" inserted)
    q4s=$(strip_stat "$sline" skipped); q4f=$(strip_stat "$sline" fallbacks); q4bf=$(strip_stat "$sline" build_failed)
    for _v in "$q4c" "$q4h" "$q4i" "$q4s" "$q4f"; do
        case "$_v" in ''|*[!0-9]*) echo "bad q4 strip prepare counters: $sline"; return 1 ;; esac
    done
    if [ "$knob" = off ]; then
        [ "$q4h" = 0 ] && [ "$q4i" = 0 ] && [ "$q4s" = "$q4c" ] || { echo "off arm residency counters wrong: $sline"; return 1; }
    else
        [ "$q4s" = 0 ] && [ "$q4f" = 0 ] && [ "${q4bf:-0}" = 0 ] || { echo "on arm had skipped/fallback/build_failed: $sline"; return 1; }
        [ $((q4h + q4i)) -eq "$q4c" ] || { echo "on arm hits+inserted != calls: $sline"; return 1; }
    fi
    case "$st" in
        pp512_*|pp256_*|pp128_*|text327_*|rc_pp512_*|rc_pp256_*|rc2_pp512_*|rc2_pp256_*)
            [ "$q4c" -gt 0 ] || { echo "Q4 strip prepare did not run (calls=0)"; return 1; }
            if [ "$knob" = on ]; then
                [ "$q4i" -ge 1 ] || { echo "on arm inserted=0 (no resident page created)"; return 1; }
                [ "$q4h" -ge 1 ] || { echo "on arm hits=0 (no resident hit)"; return 1; }
            fi ;;
    esac
    case "$st" in
        text327_*)
            local tf="$OUT/${st}.txt" bytes
            [ -s "$tf" ] || { echo "text file missing/empty: $tf"; return 1; }
            bytes=$(wc -c < "$tf" | tr -d ' ')
            [ "${bytes:-0}" -gt 0 ] || { echo "text file empty: $tf"; return 1; }
            grep -aq '^TEXT_FILE ' "$raw" || { echo "no TEXT_FILE line"; return 1; } ;;
        ops_*)
            local passed total
            passed=$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$raw" 2>/dev/null | tail -1 | cut -d' ' -f1 | cut -d/ -f1)
            total=$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$raw" 2>/dev/null | tail -1 | cut -d' ' -f1 | cut -d/ -f2)
            [ -n "$passed" ] && [ -n "$total" ] || { echo "no 'N/M tests passed' line"; return 1; }
            [ "$passed" = "$total" ] && [ "$passed" -gt 0 ] || { echo "tests passed $passed/$total"; return 1; }
            [ "$passed" = 808 ] && [ "$total" = 808 ] || { echo "MUL_MAT battery count $passed/$total != expected 808/808"; return 1; }
            if grep -aqE ': FAIL|[0-9]+/[0-9]+ tests failed' "$raw" 2>/dev/null; then echo "failed test lines in ops log"; return 1; fi ;;
        *)
            local sel row ts
            sel="$(bench_sel "$st")"
            [ -n "$sel" ] || { echo "no bench selector for stage '$st'"; return 1; }
            row=$(bench_row "$raw" "$sel")
            [ -n "$row" ] || { echo "no llama-bench row for $sel"; return 1; }
            ts=$(row_ts "$row")
            ts_num "$ts" || { echo "empty/non-numeric result ts '$ts'"; return 1; }
            awk -v t="$ts" 'BEGIN{exit !(t>0)}' || { echo "result ts not positive: '$ts'"; return 1; } ;;
    esac
    return 0
}

run_one() {
    local st=$1 raw="$OUT/${1}.${REV}.log" clog="$OUT/${1}.run_device.log"
    if [ "$FORCE_ONE" != 1 ] && [ -f "$OUT/record_${st}.txt" ] && [ -f "$raw" ]; then
        if arm_gate "$st" "$raw" "$clog" >/dev/null 2>&1; then say "SKIP  $st (already PASS: $raw)"; return 0; fi
    fi
    drop_page_cache
    local r0 r1 rc=0 t0 elapsed fault=0
    r0=$(reset_count); t0=$(date +%s)
    say "ARM_START $st knob=$(stage_knob "$st") tree=$TREE rev=$REV obj=$EXP_OBJ resets_before=${r0:-?}"
    timeout "$TIMEOUT_S" bash docker-gaudi/run_device.sh --host "$HOST" --sync-check --build-dir "$TREE" -- \
        bash /mnt/run_logs/h1477q4cb_arm.sh "$st" >"$clog" 2>&1 || rc=$?
    elapsed=$(( $(date +%s) - t0 ))
    r1=$(reset_count)
    grep -aqE "$FAULT_RE" "$clog" 2>/dev/null && fault=1
    local gate_rc=0 why=""
    if [ -s "$raw" ]; then
        if ! why=$(arm_gate "$st" "$raw" "$clog"); then gate_rc=1; fi
    else
        gate_rc=7; why="raw log missing/empty: $raw"
    fi
    write_record "$st" "$rc" "$r0" "$r1" "$elapsed" "$raw" "$clog"
    grep -aqE "$FAULT_RE" "$raw" 2>/dev/null && fault=1
    say "ARM_END $st rc=$rc elapsed_s=$elapsed resets=${r0:-?}->${r1:-?} fault=$fault gate_rc=$gate_rc raw=$raw"
    if [ -z "$r0" ] || [ -z "$r1" ]; then say "STOP  $st: reset count unavailable"; return 4; fi
    if [ "$r0" != "$r1" ]; then say "STOP  $st: card reset count changed ${r0} -> ${r1}"; return 4; fi
    if [ "$fault" != 0 ]; then say "STOP  $st: hard fault"; return 6; fi
    if [ "$rc" != 0 ]; then say "STOP  $st: arm failed rc=$rc"; return 1; fi
    [ -s "$raw" ] || { say "STOP  $st: raw log missing/empty after fetch ($raw)"; return 7; }
    if [ "$gate_rc" = 0 ]; then
        say "PASS  $st knob=$(rec_val "$st" knob) ts=$(rec_val "$st" result_ts) q4c=$(rec_val "$st" q4_calls) hits=$(rec_val "$st" q4_hits) ins=$(rec_val "$st" q4_inserted) skip=$(rec_val "$st" q4_skipped)"
        return 0
    fi
    say "STOP  $st: gate FAIL: $why"
    return 8
}

delta_pct() { awk -v a="$1" -v b="$2" 'BEGIN{ if (a+0>0) printf "%+.2f", (b/a-1)*100; else printf "n/a" }'; }
pair_line() { # <label> <off_stage> <on_stage>
    local l=$1 o=$2 n=$3 ot nt os ns
    ot=$(rec_val "$o" result_ts); nt=$(rec_val "$n" result_ts)
    os=$(rec_val "$o" result_spread); ns=$(rec_val "$n" result_spread)
    [ -n "$ot" ] && [ -n "$nt" ] || { echo "$l | NOT COMPARABLE (off=${ot:-missing} on=${nt:-missing})"; return; }
    echo "$l t/s: off=$ot (±$os) on=$nt (±$ns) | on vs off $(delta_pct "$ot" "$nt") %"
}
quad_line() { # <label> <off1> <off2> <on1> <on2>
    local l=$1 o1=$2 o2=$3 n1=$4 n2=$5 om nm
    om=$(awk -v a="$(rec_val "$o1" result_ts)" -v b="$(rec_val "$o2" result_ts)" 'BEGIN{ if (a+0>0 && b+0>0) printf "%.2f", (a+b)/2; else printf "" }')
    nm=$(awk -v a="$(rec_val "$n1" result_ts)" -v b="$(rec_val "$n2" result_ts)" 'BEGIN{ if (a+0>0 && b+0>0) printf "%.2f", (a+b)/2; else printf "" }')
    if [ -n "$om" ] && [ -n "$nm" ]; then
        echo "$l t/s: off=${om} [$(rec_val "$o1" result_ts)/$(rec_val "$o2" result_ts)] on=${nm} [$(rec_val "$n1" result_ts)/$(rec_val "$n2" result_ts)] | on vs off $(delta_pct "$om" "$nm") %"
    else
        echo "$l | NOT COMPARABLE (off=${om:-missing} on=${nm:-missing})"
    fi
}

summarize() {
    local sfile="$OUT/summary.txt"
    : > "$sfile"
    emit() { printf '%s\n' "$*" | tee -a "$sfile"; }
    emit "=== h1477q4cb summary $(date -u +%FT%TZ) tree=build_gaudi_h1477_q4cb@$REV ==="
    emit "fixture: models/Qwen3.8-27B-q4.gguf (Q4_0, 27B); same binary; off = GGML_GAUDI_MME_CB_RESIDENT=0, on = unset (default ON)"
    emit "flagless: GGML_GAUDI_Q8_KXN=(unset) and GGML_GAUDI_Q4_KXN=(unset) in every arm; GGML_GAUDI_BATCH=1; GGML_GAUDI_LAUNCH_TIMING=1"
    emit ""
    emit "$(quad_line pp512 pp512_off_r1 pp512_off_r2 pp512_on_r1 pp512_on_r2)"
    emit "$(pair_line pp256 pp256_off pp256_on)"
    emit "$(pair_line pp128 pp128_off pp128_on)"
    emit "$(pair_line tg256 tg256_off tg256_on)"
    emit ""
    local t0="$OUT/text327_off.txt" t1="$OUT/text327_on.txt" b0=0 b1=0 s0="" s1="" text_ok=0
    [ -f "$t0" ] && b0=$(wc -c < "$t0" | tr -d ' ')
    [ -f "$t1" ] && b1=$(wc -c < "$t1" | tr -d ' ')
    if [ "${b0:-0}" -gt 0 ] && [ "${b1:-0}" -gt 0 ]; then
        s0=$(sha256sum "$t0" | awk '{print $1}'); s1=$(sha256sum "$t1" | awk '{print $1}')
        emit "text327 off sha256=$s0 bytes=$b0"
        emit "text327 on  sha256=$s1 bytes=$b1"
        if [ "$s0" = "$s1" ] && [ "$b0" = "$b1" ]; then emit "TEXT_MATCH sha256=$s0 bytes=$b0"; text_ok=1
        else emit "TEXT_MISMATCH off=$s0/$b0 on=$s1/$b1"; fi
    else
        emit "text327 | NOT COMPARABLE (empty text: off bytes=${b0:-0}, on bytes=${b1:-0})"
    fi
    emit ""
    emit "ops_on: passed=$(rec_val ops_on ops_passed) total=$(rec_val ops_on ops_total) q4_strip_engaged=$(rec_val ops_on q4_strip_engaged) q8_strip_engaged=$(rec_val ops_on q8_strip_engaged) rc=$(rec_val ops_on rc)"
    emit "ops_trace_on: passed=$(rec_val ops_trace_on ops_passed) total=$(rec_val ops_trace_on ops_total) q4_strip_engaged=$(rec_val ops_trace_on q4_strip_engaged) q8_strip_engaged=$(rec_val ops_trace_on q8_strip_engaged) rc=$(rec_val ops_trace_on rc)"
    emit ""
    emit "Per-arm Q4 strip prepare (q4 strip mme prepare: calls, total/mean host us, hits/inserted/skipped/fallbacks), L10 pass cache and knobs:"
    local a
    for a in "${ALL_STAGES[@]}"; do
        if [ -f "$OUT/record_${a}.txt" ]; then
            emit "  $a: knob=$(rec_val "$a" knob) calls=$(rec_val "$a" q4_calls) total_us=$(rec_val "$a" q4_total_us) mean_us=$(rec_val "$a" q4_mean_us) hits=$(rec_val "$a" q4_hits) ins=$(rec_val "$a" q4_inserted) skip=$(rec_val "$a" q4_skipped) fb=$(rec_val "$a" q4_fallbacks) q4kxn=$(rec_val "$a" knobs_q4_token) q8kxn=$(rec_val "$a" knobs_q8_token) res=$(rec_val "$a" knobs_resident_token) batch=$(rec_val "$a" knobs_batch_token) tim=$(rec_val "$a" knobs_timing_token) trace=$(rec_val "$a" knobs_claim_trace_token) resets=$(rec_val "$a" resets_before)->$(rec_val "$a" resets_after) rc=$(rec_val "$a" rc)"
            emit "    l10: $(rec_val "$a" l10_pass_cache_line)"
        else
            emit "  $a: NOT RUN"
        fi
    done
    emit ""
    emit "Kernel object md5: $EXP_OBJ (libggml-gaudi.so $EXP_LIB)"
    emit "summary written: $sfile"
    [ "$text_ok" = 1 ] || return 1
    return 0
}

recheck_summary() {
    local pre="${1:-rc}"
    case "$pre" in recheck) pre=rc ;; recheck2) pre=rc2 ;; esac
    local sfile="$OUT/recheck_summary.txt"
    [ "$pre" = rc2 ] && sfile="$OUT/recheck2_summary.txt"
    : > "$sfile"
    emit() { printf '%s\n' "$*" | tee -a "$sfile"; }
    emit "=== h1477q4cb order-balanced recheck ($pre) $(date -u +%FT%TZ) tree=build_gaudi_h1477_q4cb@$REV ==="
    emit "order per length: off, on, on, off; same tree/binary/env"
    emit "pre-registered rule: land only if on >= off at both lengths AND on-off > widest same-route spread at that length"
    if [ "$pre" = rc ]; then
        local w=rc_pp512_off_warm
        emit "warm-up (cold card after peer reset; discarded): $w knob=$(rec_val "$w" knob) ts=$(rec_val "$w" result_ts) spread=+-$(rec_val "$w" result_spread) q4: calls=$(rec_val "$w" q4_calls) total_us=$(rec_val "$w" q4_total_us) mean_us=$(rec_val "$w" q4_mean_us) hits=$(rec_val "$w" q4_hits) ins=$(rec_val "$w" q4_inserted) skip=$(rec_val "$w" q4_skipped) fb=$(rec_val "$w" q4_fallbacks) resets=$(rec_val "$w" resets_before)->$(rec_val "$w" resets_after) rc=$(rec_val "$w" rc)"
    fi
    local L st
    for L in pp512 pp256; do
        emit ""
        emit "-- $L --"
        local offa="${pre}_${L}_off_a" offb="${pre}_${L}_off_b" ona="${pre}_${L}_on_a" onb="${pre}_${L}_on_b"
        for st in "$offa" "$ona" "$onb" "$offb"; do
            emit "  $st: knob=$(rec_val "$st" knob) ts=$(rec_val "$st" result_ts) spread=+-$(rec_val "$st" result_spread) q4: calls=$(rec_val "$st" q4_calls) total_us=$(rec_val "$st" q4_total_us) mean_us=$(rec_val "$st" q4_mean_us) hits=$(rec_val "$st" q4_hits) ins=$(rec_val "$st" q4_inserted) skip=$(rec_val "$st" q4_skipped) fb=$(rec_val "$st" q4_fallbacks) resets=$(rec_val "$st" resets_before)->$(rec_val "$st" resets_after) rc=$(rec_val "$st" rc)"
        done
        awk -v L="$L" \
            -v oa="$(rec_val "$offa" result_ts)" -v ob="$(rec_val "$offb" result_ts)" \
            -v osa="$(rec_val "$offa" result_spread)" -v osb="$(rec_val "$offb" result_spread)" \
            -v na="$(rec_val "$ona" result_ts)" -v nb="$(rec_val "$onb" result_ts)" \
            -v nsa="$(rec_val "$ona" result_spread)" -v nsb="$(rec_val "$onb" result_spread)" '
            BEGIN {
                oa+=0; ob+=0; na+=0; nb+=0; osa+=0; osb+=0; nsa+=0; nsb+=0;
                om = (oa+ob)/2; nm = (na+nb)/2;
                pct = om>0 ? (nm/om-1)*100 : 0;
                widest = osa; if (osb>widest) widest=osb; if (nsa>widest) widest=nsa; if (nsb>widest) widest=nsb;
                odiff = (oa>ob?oa-ob:ob-oa); ndiff = (na>nb?na-nb:nb-na);
                diff = nm - om;
                verdict = (diff > widest) ? "PASS(rule)" : "FAIL(rule)";
                printf "  %s summary: off mean=%.2f [%.2f +-%s, %.2f +-%s] on mean=%.2f [%.2f +-%s, %.2f +-%s] on vs off %+.2f%% (%+.2f t/s); widest same-route spread=+-%.2f t/s; off-arm diff=%.2f on-arm diff=%.2f; rule: %s\n",
                    L, om, oa, osa, ob, osb, nm, na, nsa, nb, nsb, pct, diff, widest, odiff, ndiff, verdict;
            }' | tee -a "$sfile"
    done
    emit ""
    emit "written: $sfile"
    return 0
}

if [ "$STAGE" = summary ]; then
    summarize
    recheck_summary rc
    recheck_summary rc2
    exit $?
fi

on_exit() { lock_release; }
trap 'on_exit' EXIT
trap 'on_exit; exit 130' INT TERM

lock_acquire || exit 5
why=$(card_busy)
if [ -n "$why" ]; then say "STOP: card not idle ($why)"; lock_release; exit 3; fi
resolve_remote || { lock_release; exit 1; }
upload_arm || { lock_release; exit 1; }
preflight_sync || { lock_release; exit 1; }
say "START plan=$STAGE tree=$TREE rev=$REV arms=$([ "$STAGE" = all ] && echo "${#ALL_STAGES[@]}" || { [ "$STAGE" = recheck ] && echo "${#RECHECK_STAGES[@]}+1warm" || { [ "$STAGE" = recheck2 ] && echo "${#RECHECK2_STAGES[@]}" || echo 1; }; }) resets_before=$(reset_count)"

FAIL_CODE=0
SUMFILE="$OUT/summary.txt"
if [ "$STAGE" = all ]; then
    for st in "${ALL_STAGES[@]}"; do
        run_one "$st" || { FAIL_CODE=$?; break; }
    done
elif [ "$STAGE" = recheck ]; then
    SUMFILE="$OUT/recheck_summary.txt"
    for st in "${RECHECK_WARM[@]}" "${RECHECK_STAGES[@]}"; do
        run_one "$st" || { FAIL_CODE=$?; break; }
    done
elif [ "$STAGE" = recheck2 ]; then
    SUMFILE="$OUT/recheck2_summary.txt"
    for st in "${RECHECK2_STAGES[@]}"; do
        run_one "$st" || { FAIL_CODE=$?; break; }
    done
else
    run_one "$STAGE" || FAIL_CODE=$?
fi
if [ "$STAGE" = recheck ] || [ "$STAGE" = recheck2 ]; then
    recheck_summary "$STAGE" || true
else
    summarize || { [ "$FAIL_CODE" = 0 ] && FAIL_CODE=8; }
fi
if [ "$FAIL_CODE" != 0 ]; then
    say "PLAN_STOP plan=$STAGE code=$FAIL_CODE resets_after=$(reset_count) summary=$SUMFILE"
    lock_release
    exit "$FAIL_CODE"
fi
say "PLAN_DONE plan=$STAGE resets_after=$(reset_count) summary=$SUMFILE"
lock_release
lock_state=$(sshqn 'if [ -e /tmp/gaudi_card.lock ]; then echo held; else echo free; fi' 2>/dev/null | tr -d '\r' | tail -1)
say "LOCK_STATE ${lock_state:-unknown}"
exit 0
