#!/bin/bash
# h1472_q8floor_launch.sh -- dev-box launcher for the h1472 Q8_0 strip-floor
# sweep (27B Q8_0, prefill lengths 64..512, GGML_GAUDI_Q8_KXN 0 vs 1).
# One card owner; one fresh device process per arm (run_device.sh -- <cmd>);
# one run at a time, foreground; foreground timeout per arm.
#
# Stages / arms (44 total):
#   pp<L>_off_r1 pp<L>_on_r1 pp<L>_on_r2 pp<L>_off_r2
#     for L in 64 96 128 160 192 224 256 320 384 512 (ascending), 40 timed
#     runs; off = GGML_GAUDI_Q8_KXN=0, on = GGML_GAUDI_Q8_KXN=1; the second
#     pair reverses (on, off) so within-length drift cancels.
#   trace128_off trace128_on    two non-timed claim-trace proof runs at p128
#                               (GGML_GAUDI_CLAIM_TRACE=1, -r 1)
#   text190_off text190_on      two greedy-text runs, prompt ~190 tokens,
#                               llama-cli -n 32 --temp 0
# Order inside `all`: lengths ascending with the 4 arms per length, then
# trace128_off, trace128_on, text190_off, text190_on, then summary.
#
# Low-length extension (stage `low`, 20 arms, additive; the 44-arm plan and
# its stages are unchanged): lengths 2 4 8 16 get two pairs each
# (off_r1 on_r1 on_r2 off_r2), 32 and 48 get one pair each (off_r1 on_r1), in
# ascending order: pp2_*, pp4_*, pp8_*, pp16_*, pp32_off_r1 pp32_on_r1
# pp48_off_r1 pp48_on_r1.
#
#   bash docker-gaudi/h1472_q8floor_launch.sh list
#   bash docker-gaudi/h1472_q8floor_launch.sh all
#   bash docker-gaudi/h1472_q8floor_launch.sh l<64|96|128|160|192|224|256|320|384|512>
#   bash docker-gaudi/h1472_q8floor_launch.sh trace
#   bash docker-gaudi/h1472_q8floor_launch.sh text
#   bash docker-gaudi/h1472_q8floor_launch.sh low
#   bash docker-gaudi/h1472_q8floor_launch.sh one <arm>
#   bash docker-gaudi/h1472_q8floor_launch.sh summary
#
# Tree: build_gaudi_h1472b (rev 6a96d952ca; override H1472Q_TREE). The tree
# is never written to; the arm script is uploaded to the card host's
# run_logs/ (mounted /mnt/run_logs in the device container) and invoked as
#   bash /mnt/run_logs/h1472_q8floor_arm.sh <arm>
# through
#   bash docker-gaudi/run_device.sh --host <host> --sync-check \
#        --build-dir build_gaudi_h1472b -- bash /mnt/run_logs/h1472_q8floor_arm.sh <arm>
# run_device.sh ships the build tree + compose files and syncs with the
# cross-name swap; docker-compose-run.yml is NOT edited (it already forwards
# GGML_GAUDI_Q8_KXN and GGML_GAUDI_CLAIM_TRACE, and the arm script sets every
# knob inline on the command's env line anyway).
#
# Logs (run_logs/gaudi/device/h1472_q8floor/):
#   <arm>.<rev>.log             canonical per-arm raw log (arm script)
#   record_<arm>.txt            per-arm record: knobs line, result row,
#                               resets before/after, rc, FAIL/ERROR/fault
#                               lines, trace/text fields, log paths
#   console_<arm>.<rev>.log     run_device.sh console capture
#   text190_{off,on}.{txt,stdout.txt,stderr.txt}
#   summary.txt                 table + trace proof + text comparison
#   preflight_<stage>.log, launch.log
# run_device.sh also drops its own container-log copy under
# run_logs/gaudi/device/bash__mnt_run_logs_h1472_q8floor_arm.sh_<arm>..log.
#
# Lock: /tmp/gaudi_card.lock on the card host. Taken with mkdir before the
# first run of a plan and released with rmdir after the last; never removes
# a lock it did not create; released on every exit path (trap).
#
# Exit codes: 0 complete, 1 arm failed / gate FAIL, 2 usage, 3 card busy,
# 4 card reset / reset count unreadable, 5 lock not acquired,
# 6 hard fault, 7 raw log missing.
#
# Env: H1472Q_HOST (chraac@192.168.1.115), H1472Q_TREE (build_gaudi_h1472b),
# H1472Q_LOCK_WAIT_S (1800), H1472Q_LOCK_POLL_S (10), H1472Q_TIMEOUT_S (900),
# H1472Q_NO_SKIP (0), H1472Q_ALLOW_REV (0).
set -u
cd "$(dirname "$0")/.." || exit 1
_script_dir="$(cd docker-gaudi && pwd)"

HOST="${H1472Q_HOST:-chraac@192.168.1.115}"
TREE_ARG="${H1472Q_TREE:-build_gaudi_h1472b}"
WANT_REV="${H1472Q_WANT_REV:-6a96d952ca}"
WANT_OBJ_MD5="${H1472Q_WANT_OBJ_MD5:-}"
OUT_TAG="${H1472Q_OUT_TAG:-h1472_q8floor}"
OUT_TAG="$(printf '%s' "$OUT_TAG" | sed 's/[^A-Za-z0-9._-]/_/g')"
OUT="run_logs/gaudi/device/$OUT_TAG"
LOG="$OUT/launch.log"
ARM_LOCAL="docker-gaudi/h1472_q8floor_arm.sh"
LOCK_WAIT_S="${H1472Q_LOCK_WAIT_S:-1800}"
LOCK_POLL_S="${H1472Q_LOCK_POLL_S:-10}"
TIMEOUT_S="${H1472Q_TIMEOUT_S:-900}"

LENS=(64 96 128 160 192 224 256 320 384 512)
LOW_LENS=(2 4 8 16 32 48)
LOW_PAIR2_LENS=(2 4 8 16)
ARM_SUFFIXES=(off_r1 on_r1 on_r2 off_r2)
TRACE_ARMS=(trace128_off trace128_on)
TEXT_ARMS=(text190_off text190_on)
ALL_ARMS=()
for _n in "${LENS[@]}"; do
    for _a in "${ARM_SUFFIXES[@]}"; do
        ALL_ARMS+=("pp${_n}_${_a}")
    done
done
ALL_ARMS+=("${TRACE_ARMS[@]}" "${TEXT_ARMS[@]}")
LOW_ARMS=()
for _n in "${LOW_LENS[@]}"; do
    case " ${LOW_PAIR2_LENS[*]} " in
        *" $_n "*) for _a in off_r1 on_r1 on_r2 off_r2; do LOW_ARMS+=("pp${_n}_${_a}"); done ;;
        *)         for _a in off_r1 on_r1; do LOW_ARMS+=("pp${_n}_${_a}"); done ;;
    esac
done
LOW816_ARMS=(pp8_off_r1 pp8_on_r1 pp8_on_r2 pp8_off_r2 pp16_off_r1 pp16_on_r1 pp16_on_r2 pp16_off_r2)
LOW42_ARMS=(pp4_off_r1 pp4_on_r1 pp4_on_r2 pp4_off_r2 pp2_off_r1 pp2_on_r1 pp2_on_r2 pp2_off_r2)
ONE_ARMS=("${ALL_ARMS[@]}" "${LOW_ARMS[@]}")

FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|Going to reset|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed|DEVICE FAULT'
ERR_RE='(^|[^A-Za-z])(FAIL|ERROR)([^A-Za-z]|$)|tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|Going to reset|AXI HBW|RAZWI|PMMU page fault|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed|DEVICE FAULT'

STAGE="${1:-}"
FORCE_ONE=0
PLAN=()
usage() {
    cat >&2 <<'EOF'
usage: h1472_q8floor_launch.sh <list|all|l<L>|trace|text|low|low816|low42|one <arm>|summary>
  L in 64 96 128 160 192 224 256 320 384 512
  per L: pp<L>_off_r1 pp<L>_on_r1 pp<L>_on_r2 pp<L>_off_r2
  all = the 10 lengths in that order (40 timed arms), then
        trace128_off trace128_on text190_off text190_on (44 arms total)
  low = 2 4 8 16 with off_r1 on_r1 on_r2 off_r2, then 32 48 with off_r1 on_r1
        (20 arms total; additive, the 44-arm plan is unchanged)
  low816 = pp8_* (4 arms) then pp16_* (4 arms)
  low42  = pp4_* (4 arms) then pp2_* (4 arms)
EOF
    exit 2
}

print_list() {
    cat <<'EOF'
h1472_q8floor_launch.sh plan (one fresh process per arm; product tree build_gaudi_h1472b rev 6a96d952ca):
  model: Qwen3.8-27B-q8.gguf (/mnt/build_gaudi/models/Qwen3.8-27B-q8.gguf)
  timed launch line per arm:
    ./llama-bench -m <model> -p L -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v
  env (every arm): h1472 q8kxn gate BASE env, incl. GGML_GAUDI_BATCH=1 and
    GGML_GAUDI_LAUNCH_TIMING=1; off = GGML_GAUDI_Q8_KXN=0, on = GGML_GAUDI_Q8_KXN=1
  per length L (ascending 64 96 128 160 192 224 256 320 384 512), order:
EOF
    for n in "${LENS[@]}"; do
        printf '    pp%s_off_r1  pp%s_on_r1  pp%s_on_r2  pp%s_off_r2   (Q8_KXN 0, 1, 1, 0)\n' "$n" "$n" "$n" "$n"
    done
    cat <<'EOF'
  traced proof runs (non-timed; -p 128 -n 0 -r 1, + GGML_GAUDI_CLAIM_TRACE=1):
    trace128_off  (Q8_KXN=0)   trace128_on  (Q8_KXN=1)
  greedy-text runs (non-timed; llama-cli -c 512 -p <190-token prompt> -n 32 --temp 0 -ngl 99 -lm dio -st):
    text190_off   (Q8_KXN=0)   text190_on   (Q8_KXN=1)
  low stage (20 arms; lengths 2 4 8 16 two pairs off,on,on,off; 32 48 one pair off,on):
    pp2_off_r1 pp2_on_r1 pp2_on_r2 pp2_off_r2
    pp4_off_r1 pp4_on_r1 pp4_on_r2 pp4_off_r2
    pp8_off_r1 pp8_on_r1 pp8_on_r2 pp8_off_r2
    pp16_off_r1 pp16_on_r1 pp16_on_r2 pp16_off_r2
    pp32_off_r1 pp32_on_r1
    pp48_off_r1 pp48_on_r1
  stages: all (44 arms), l<L>, trace, text, low (20 arms), low816 (8 arms: 8,16), low42 (8 arms: 4,2), one <arm>, summary, list
  host launch line per arm:
    bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 --sync-check --build-dir build_gaudi_h1472b -- bash /mnt/run_logs/h1472_q8floor_arm.sh <arm>
  logs: run_logs/gaudi/device/h1472_q8floor/{<arm>.6a96d952ca.log,record_<arm>.txt,console_<arm>.<rev>.log,summary.txt}
EOF
}

case "$STAGE" in
    list) print_list; exit 0 ;;
    all) PLAN=("${ALL_ARMS[@]}") ;;
    trace) PLAN=("${TRACE_ARMS[@]}") ;;
    text) PLAN=("${TEXT_ARMS[@]}") ;;
    low) PLAN=("${LOW_ARMS[@]}") ;;
    low816) PLAN=("${LOW816_ARMS[@]}") ;;
    low42) PLAN=("${LOW42_ARMS[@]}") ;;
    l*)
        _L="${STAGE#l}"
        case " ${LENS[*]} " in *" $_L "*) ;; *) usage ;; esac
        for _a in "${ARM_SUFFIXES[@]}"; do PLAN+=("pp${_L}_${_a}"); done ;;
    one)
        [ -n "${2:-}" ] || usage
        case " ${ONE_ARMS[*]} " in *" $2 "*) PLAN=("$2"); FORCE_ONE=1 ;; *) usage ;; esac ;;
    summary) ;;
    *) usage ;;
esac
if [ "${H1472Q_NO_SKIP:-0}" = 1 ]; then FORCE_ONE=1; fi

# ------------------------------------------------------------ local gates
die() { echo "h1472_q8floor_launch: $*" >&2; exit 1; }
[ -f "$ARM_LOCAL" ] || die "missing arm script: $ARM_LOCAL"

resolve_tree() {
    local a=$1 t
    case "$a" in
        /*|[A-Za-z]:[\\/]*) t="$a" ;;
        *) t="$(cd "$a" 2>/dev/null && pwd)" ;;
    esac
    [ -n "$t" ] && [ -d "$t" ] || return 1
    echo "${t%/}"
}
TREE="$(resolve_tree "$TREE_ARG")" || die "build tree missing: $TREE_ARG"
TREE_RUNTIME="$(cd build_gaudi_h1472b 2>/dev/null && pwd)" || die "runtime tree missing: build_gaudi_h1472b"
TREE_RUNTIME="${TREE_RUNTIME%/}"
for f in llama-bench llama-cli test-backend-ops libggml-gaudi.so kernels/dequant_q8_0_f16_gaudi2.o; do
    [ -f "$TREE/$f" ] || die "build tree $TREE lacks $f"
done
while read -r rf rmd5; do
    [ "$(md5sum "$TREE_RUNTIME/$rf" 2>/dev/null | awk '{print $1}')" = "$rmd5" ] \
        || die "runtime source $rf missing or md5 != $rmd5 ($TREE_RUNTIME)"
done <<'RTE'
libscal.so c129c138ad9df07dd62014fc3d47c62b
libhl_logger.so 0afab21ba68226c71d8489da66a609a4
kernels/tpc_func_lut.bin f1af3039183cfc49dccd48fc14bea483
kernels/tpc_func_lut32.bin b5de768aa9e215d7f063d477a32e02a8
RTE
if [ -n "$WANT_OBJ_MD5" ]; then
    [ "$(md5sum "$TREE/kernels/dequant_q8_0_f16_gaudi2.o" 2>/dev/null | awk '{print $1}')" = "$WANT_OBJ_MD5" ] \
        || die "$TREE dequant object md5 mismatch (want $WANT_OBJ_MD5)"
fi
REV_RAW="$(head -n 1 "$TREE/h1472b_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV_RAW" ] || REV_RAW="$(head -n 1 "$TREE/h1477r2_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV_RAW" ] || REV_RAW="$(head -n 1 "$TREE/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
if [ "${H1472Q_ALLOW_REV:-0}" != 1 ]; then
    case "$REV_RAW" in
        "$WANT_REV"*) ;;
        *) die "build tree $TREE rev='${REV_RAW:-blank}' is not $WANT_REV (set H1472Q_ALLOW_REV=1 to override)" ;;
    esac
fi
REV="$(printf '%s' "${REV_RAW:-unknown}" | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV=unknown
for s in 'GGML_GAUDI_Q8_KXN' 'n_tok below the Q8 auto floor' 'Q8 strip ENGAGED' 'GGML_GAUDI_CLAIM_TRACE'; do
    c=$(grep -ao "$s" "$TREE/libggml-gaudi.so" 2>/dev/null | wc -l | tr -d ' \r\n')
    [ "${c:-0}" -gt 0 ] || die "$TREE/libggml-gaudi.so lacks '$s' -- wrong binary (need rev $WANT_REV)"
done

mkdir -p "$OUT" || die "cannot create $OUT"
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }

# ------------------------------------------------------------ ssh / card probes
sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }
sshqn() { ssh -n -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }
reset_count() {
    local n
    n=$(sshq "journalctl -k 2>/dev/null | tr -d '\r' | grep -F 'Successfully finished resetting' | wc -l" 2>/dev/null | tr -d ' \r\n')
    printf '%s' "$n"
}
card_busy() {
    sshq 'c=$(docker ps -q | wc -l); p=$(ps -eo comm= 2>/dev/null | grep -xE "llama-bench|llama-cli|llama-perplexity|llama-server|test-backend-ops|gaudi-bringup|p1_race.sh|p1_race" | tr "\n" " "); if [ "$c" != 0 ] || [ -n "$p" ]; then echo "busy: containers=$c procs=$p"; fi' 2>/dev/null | tr -d '\r' | tail -1
}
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

# ------------------------------------------------------------ card lock
OUR_LOCK=0
lock_release() {
    if [ "$OUR_LOCK" = 1 ]; then
        sshq 'rmdir /tmp/gaudi_card.lock 2>/dev/null || true' >/dev/null 2>&1
        OUR_LOCK=0
    fi
}
lock_acquire() {
    local waited=0 ans
    while :; do
        ans=$(sshq 'if [ ! -e /tmp/gaudi_card.lock ]; then mkdir /tmp/gaudi_card.lock 2>/dev/null && echo GOT || echo RACE; else echo HELD; fi' 2>/dev/null | tr -d '\r' | tail -1)
        case "$ans" in
            GOT) OUR_LOCK=1; return 0 ;;
            RACE) sleep 2; waited=$((waited + 2)) ;;
            HELD) [ "$waited" -ge "$LOCK_WAIT_S" ] && { say "STOP: /tmp/gaudi_card.lock held ${LOCK_WAIT_S}s; not stealing the card"; return 1; }; say "WAIT: /tmp/gaudi_card.lock held; polling (waited ${waited}s, limit ${LOCK_WAIT_S}s)"; sleep "$LOCK_POLL_S"; waited=$((waited + LOCK_POLL_S)) ;;
            *) [ "$waited" -ge "$LOCK_WAIT_S" ] && { say "STOP: ssh/lock probe failed after ${waited}s"; return 1; }; sleep "$LOCK_POLL_S"; waited=$((waited + LOCK_POLL_S)) ;;
        esac
    done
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
    sshq "cat > $_remote_logs/h1472_q8floor_arm.sh" < "$ARM_LOCAL" || return 1
    local lm rm
    lm=$(md5sum "$ARM_LOCAL" | awk '{print $1}')
    rm=$(sshq "md5sum $_remote_logs/h1472_q8floor_arm.sh" 2>/dev/null | awk '{print $1}' | tr -d '\r' | tail -1)
    [ "$lm" = "$rm" ] || { say "STOP: arm upload md5 mismatch local=$lm remote=$rm"; return 1; }
    return 0
}

_sync_to() { # <local-path> <remote-path> (cross-name swap; models/ carried)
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

compute_tree_hash() {
    { ( cd "$TREE" && find . -type f -printf '%P %s %T@\n' )
      md5sum "$_script_dir/docker-compose-run.yml" \
             "$_script_dir/docker-compose-profiling.yml" \
             "$_script_dir/run_in_container.sh" \
             "$_script_dir/p1_race.sh" 2>/dev/null
    } 2>/dev/null | LC_ALL=C sort | md5sum 2>/dev/null | awk '{print $1}'
}

remote_slot_md5() { # <path relative to slot>
    sshqn "md5sum $_remote_dir/build_gaudi/$1 2>/dev/null" 2>/dev/null | tr -d '\r' | awk '{print $1}' | tail -1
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
    done <<'RTE'
libscal.so c129c138ad9df07dd62014fc3d47c62b
libhl_logger.so 0afab21ba68226c71d8489da66a609a4
kernels/tpc_func_lut.bin f1af3039183cfc49dccd48fc14bea483
kernels/tpc_func_lut32.bin b5de768aa9e215d7f063d477a32e02a8
RTE
    return 0
}

sync_slot_tree() {
    # The card host has one build slot (~/gaudi-device/build_gaudi, mounted
    # /mnt/build_gaudi). Sync the local tree into it when its binaries differ
    # (cross-name swap carries models/), verify the md5s, re-carry the four
    # runtime files the tree build does not contain from build_gaudi_h1472b,
    # sync the compose files and write the run_device.sh .sync_hash so that
    # run_device.sh --sync-check skips its own sync (which would drop the
    # runtime files).
    local f lmd rmd need=0 th
    for f in llama-bench llama-cli test-backend-ops libggml-gaudi.so kernels/dequant_q8_0_f16_gaudi2.o; do
        lmd=$(md5sum "$TREE/$f" 2>/dev/null | awk '{print $1}')
        rmd=$(remote_slot_md5 "$f")
        if [ -z "$rmd" ] || [ "$lmd" != "$rmd" ]; then need=1; fi
    done
    if [ "$need" = 0 ]; then
        say "SLOT skip (slot binaries match local tree)"
    else
        say "SLOT push $TREE -> $_remote_dir/build_gaudi"
        _sync_to "$TREE/" "$_remote_dir/build_gaudi/" || { say "STOP: slot sync failed"; return 1; }
        for f in llama-bench llama-cli test-backend-ops libggml-gaudi.so kernels/dequant_q8_0_f16_gaudi2.o; do
            lmd=$(md5sum "$TREE/$f" 2>/dev/null | awk '{print $1}')
            rmd=$(remote_slot_md5 "$f")
            [ "$lmd" = "$rmd" ] || { say "STOP: slot $f md5=${rmd:-missing} expected=$lmd"; return 1; }
        done
        say "SLOT verified binaries match local tree"
    fi
    ensure_remote_runtime || return 1
    for f in docker-compose-run.yml docker-compose-profiling.yml run_in_container.sh; do
        _sync_to "$_script_dir/$f" "$_remote_dir/docker-gaudi/$f" || { say "STOP: compose sync failed"; return 1; }
    done
    _sync_to "$_script_dir/p1_race.sh" "$_remote_dir/build_gaudi/p1_race.sh" || { say "STOP: p1_race sync failed"; return 1; }
    th="$(compute_tree_hash)"
    if [ -n "$th" ]; then
        sshqn "printf %s $th > $_remote_dir/.sync_hash" >/dev/null 2>&1 || true
    fi
    say "SLOT ready tree_hash=${th:-?} obj_md5=${WANT_OBJ_MD5:-any}"
    return 0
}

preflight_container() { # <tag>
    local tag=$1 out
    out=$(timeout 180 ssh -o ConnectTimeout=30 -o BatchMode=yes "$HOST" \
        "cd $_remote_dir/docker-gaudi && env TEST_BACKEND=GAUDI0 'TEST_OPS=ADD' GGML_GAUDI_LAUNCH=hlthunk docker compose -f docker-compose-run.yml --profile device run --rm -T gaudi-device bash -c 'ls -la /mnt/build_gaudi/models/Qwen3.8-27B-q8.gguf /mnt/run_logs/h1472_q8floor_arm.sh /mnt/build_gaudi/llama-bench /mnt/build_gaudi/llama-cli /mnt/build_gaudi/libscal.so /mnt/build_gaudi/libhl_logger.so /mnt/build_gaudi/kernels/tpc_func_lut.bin /mnt/build_gaudi/kernels/tpc_func_lut32.bin /mnt/build_gaudi/kernels/dequant_q8_0_f16_gaudi2.o && echo CONTAINER_Q8FLOOR_OK'" 2>&1)
    printf '%s\n' "$out" > "$OUT/preflight_${tag}.log"
    case "$out" in
        *CONTAINER_Q8FLOOR_OK*) say "PREFLIGHT container model/arm/binaries OK ($OUT/preflight_${tag}.log)"; return 0 ;;
        *) say "STOP: container preflight failed ($OUT/preflight_${tag}.log)"; return 1 ;;
    esac
}

# ------------------------------------------------------------ parse helpers
parse_arm() {
    local arm=$1 r suf
    A_KIND=""; A_LEN=""; A_KNOB=""; A_REP=""; A_KNOB_VAL=""
    case "$arm" in
        pp*)
            r="${arm#pp}"; A_LEN="${r%%_*}"; suf="${r#*_}"
            A_KNOB="${suf%%_*}"; A_REP="${suf##*_}"
            A_KIND=bench ;;
        trace128_off) A_KIND=trace; A_LEN=128; A_KNOB=off; A_REP=1 ;;
        trace128_on)  A_KIND=trace; A_LEN=128; A_KNOB=on;  A_REP=1 ;;
        text190_off)  A_KIND=text;  A_LEN=190; A_KNOB=off; A_REP=1 ;;
        text190_on)   A_KIND=text;  A_LEN=190; A_KNOB=on;  A_REP=1 ;;
    esac
    case "$A_KNOB" in off) A_KNOB_VAL=0 ;; on) A_KNOB_VAL=1 ;; esac
}

is_num() {
    case "$1" in ''|*[!0-9.]*|*.*.*) return 1 ;; *) return 0 ;; esac
}
bench_row() { # <file> <L>
    grep -aE "\|[[:space:]]*pp$2[[:space:]]*\|" "$1" 2>/dev/null | tail -1 | tr -d '\r'
}
row_field() {
    printf '%s' "$1" | awk -F'|' '{print $(NF-1)}' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//'
}
row_ts() { printf '%s' "$(row_field "$1")" | awk '{print $1}'; }
row_spread() { printf '%s' "$(row_field "$1")" | awk '{print $3}'; }

local_md5_list() {
    local a b
    a="$( cd "$TREE" && md5sum llama-bench llama-cli test-backend-ops libggml-gaudi.so 2>/dev/null \
        | awk '{print $1}' | tr '\n' ' ' )"
    if [ -f "$TREE/libscal.so" ] && [ -f "$TREE/libhl_logger.so" ]; then
        b="$( cd "$TREE" && md5sum libscal.so libhl_logger.so 2>/dev/null \
            | awk '{print $1}' | tr '\n' ' ' )"
    else
        b="$( cd "$TREE_RUNTIME" && md5sum libscal.so libhl_logger.so 2>/dev/null \
            | awk '{print $1}' | tr '\n' ' ' )"
    fi
    printf '%s%s' "$a" "$b" | sed 's/ *$//'
}
raw_md5_list() {
    grep -a '^binary_md5:' "$1" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -6 \
        | tr '\n' ' ' | sed 's/ *$//'
}

rec_val() { # <arm> <field>
    local rec="$OUT/record_$1.txt"
    if [ -f "$rec" ]; then
        sed -n "s/^$2=//p" "$rec" | head -1 | tr -d '\r'
    fi
}
rec_ts() { rec_val "$1" result_ts | tr -d ' '; }

# ------------------------------------------------------------ record / gate
write_record() { # <arm> <rc> <r0> <r1> <elapsed> <raw> <clog>
    local arm=$1 rc=$2 r0=$3 r1=$4 elapsed=$5 raw=$6 clog=$7
    parse_arm "$arm"
    local rec="$OUT/record_${arm}.txt"
    local kn_line="" kn_tok="" batch_tok="" timing_tok="" trace_tok="" dq8_md5=""
    local row="" ts="" spr="" empty=na
    local eng=na ref=na tot=na reasons=na
    local tf="" tsha=na tbytes=na tempty=na
    local err_n=0 err_sample="" fault_n=0 fault_sample="" f
    kn_line="$(grep -a '\[gaudi-knobs\]' "$raw" 2>/dev/null | head -1 | tr -d '\r')"
    dq8_md5="$(grep -a '^dq8_obj_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)"
    if [ -n "$kn_line" ]; then
        kn_tok="$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_Q8_KXN=[^ ]*' | head -1)"
        batch_tok="$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_BATCH=[^ ]*' | head -1)"
        timing_tok="$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_LAUNCH_TIMING=[^ ]*' | head -1)"
        trace_tok="$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_CLAIM_TRACE=[^ ]*' | head -1)"
    fi
    case "$A_KIND" in
        bench)
            row="$(bench_row "$raw" "$A_LEN")"
            if [ -n "$row" ]; then ts="$(row_ts "$row")"; spr="$(row_spread "$row")"; fi
            if is_num "$ts"; then empty=no; else empty=yes; ts=""; spr=""; fi ;;
        trace)
            eng=$(grep -ac 'mme-mulmat seam: Q8 strip ENGAGED' "$raw" 2>/dev/null || true); eng=${eng:-0}
            ref=$(grep -ac 'mme-mulmat seam: Q8 strip claim refused' "$raw" 2>/dev/null || true); ref=${ref:-0}
            tot=$(grep -ac 'mme-mulmat seam: Q8 strip' "$raw" 2>/dev/null || true); tot=${tot:-0}
            reasons=$(grep -a 'mme-mulmat seam: Q8 strip claim refused' "$raw" 2>/dev/null \
                | sed -E 's/.*refused [^ ]+ \(([^)]*)\).*/\1/' | sort | uniq -c \
                | sed 's/^ *//' | tr '\n' ';' | sed 's/;$//')
            [ -n "$reasons" ] || reasons="(none)" ;;
        text)
            tf="$OUT/${arm}.txt"
            if [ -f "$tf" ]; then
                tbytes=$(wc -c < "$tf" | tr -d ' ')
                tsha=$(sha256sum "$tf" | awk '{print $1}')
                [ "${tbytes:-0}" -eq 0 ] && tempty=yes || tempty=no
            else
                tbytes=0; tsha=missing; tempty=yes
            fi ;;
    esac
    err_n=$(grep -aE "$ERR_RE" "$raw" 2>/dev/null | grep -av '^ERROR_LINES=' | wc -l | tr -d ' ')
    err_n=${err_n:-0}
    err_sample=$(grep -aE "$ERR_RE" "$raw" 2>/dev/null | grep -av '^ERROR_LINES=' | head -3 | cut -c1-240 | tr '\n' '|' | sed 's/|$//')
    for f in "$raw" "$clog"; do
        if [ -f "$f" ]; then
            local _fn
            _fn=$(grep -acE "$FAULT_RE" "$f" 2>/dev/null || true); _fn=${_fn:-0}
            fault_n=$(( fault_n + _fn ))
        fi
    done
    for f in "$raw" "$clog"; do
        if [ -f "$f" ]; then
            fault_sample="$fault_sample$(grep -aE "$FAULT_RE" "$f" 2>/dev/null | head -2 | cut -c1-240 | tr '\n' '|')"
        fi
    done
    fault_sample="${fault_sample%|}"
    {
        echo "arm=$arm"
        echo "kind=$A_KIND"
        echo "length=$A_LEN"
        echo "knob=$A_KNOB"
        echo "knob_val=$A_KNOB_VAL"
        echo "rep=$A_REP"
        echo "rc=$rc"
        echo "resets_before=$r0"
        echo "resets_after=$r1"
        echo "elapsed_s=$elapsed"
        echo "fault_lines=$fault_n"
        echo "fault_sample=$fault_sample"
        echo "error_lines=$err_n"
        echo "error_sample=$err_sample"
        echo "knobs_line_present=$([ -n "$kn_line" ] && echo yes || echo no)"
        echo "knobs_token=$kn_tok"
        echo "knobs_batch_token=$batch_tok"
        echo "knobs_timing_token=$timing_tok"
        echo "knobs_trace_token=$trace_tok"
        echo "knobs_line=$kn_line"
        echo "dq8_obj_md5=$dq8_md5"
        echo "result_row=$row"
        echo "result_ts=$ts"
        echo "result_spread=$spr"
        echo "result_empty=$empty"
        echo "trace_engaged=$eng"
        echo "trace_refused=$ref"
        echo "trace_q8_strip_lines=$tot"
        echo "trace_reasons=$reasons"
        echo "text_path=$tf"
        echo "text_sha256=$tsha"
        echo "text_bytes=$tbytes"
        echo "text_empty=$tempty"
        echo "raw_log=$raw"
        echo "console_log=$clog"
    } > "$rec"
}

ts_disp() { # <arm> -> result_ts or EMPTY
    local v
    v=$(rec_ts "$1")
    [ -n "$v" ] || v=EMPTY
    printf '%s' "$v"
}

record_brief() { # <arm> -> compact one-line summary from the record
    local arm=$1 rec="$OUT/record_$1.txt"
    [ -f "$rec" ] || { printf ''; return; }
    parse_arm "$arm"
    local out="knob=${A_KNOB_VAL}"
    case "$A_KIND" in
        bench)
            local spr
            spr=$(rec_val "$arm" result_spread); [ -n "$spr" ] || spr=NA
            out="$out ts=$(ts_disp "$arm") spread=$spr" ;;
        trace) out="$out engaged=$(rec_val "$arm" trace_engaged) refused=$(rec_val "$arm" trace_refused)" ;;
        text)  out="$out text_bytes=$(rec_val "$arm" text_bytes) sha256=$(rec_val "$arm" text_sha256)" ;;
    esac
    printf '%s' "$out"
}

arm_gate() { # <arm> <raw> <clog>; prints reason on fail; 0 pass / 1 fail
    local arm=$1 raw=$2 clog=$3
    parse_arm "$arm"
    [ -s "$raw" ] || { echo "raw log missing/empty: $raw"; return 1; }
    local endline endrc
    endline=$(grep -a "^--- END $arm rc=" "$raw" 2>/dev/null | tail -1 | tr -d '\r')
    [ -n "$endline" ] || { echo "no '--- END $arm rc=' line"; return 1; }
    endrc=${endline##*rc=}; endrc=${endrc%% *}
    [ "$endrc" = 0 ] || { echo "arm END rc=$endrc"; return 1; }
    local kn_line kn_tok
    kn_line=$(grep -a '\[gaudi-knobs\]' "$raw" 2>/dev/null | head -1 | tr -d '\r')
    [ -n "$kn_line" ] || { echo "no [gaudi-knobs] line"; return 1; }
    case " $kn_line " in *" GGML_GAUDI_BATCH=1 "*) ;; *) echo "knobs line lacks GGML_GAUDI_BATCH=1"; return 1 ;; esac
    case " $kn_line " in *" GGML_GAUDI_LAUNCH_TIMING=1 "*) ;; *) echo "knobs line lacks GGML_GAUDI_LAUNCH_TIMING=1"; return 1 ;; esac
    kn_tok=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_Q8_KXN=[^ ]*' | head -1)
    [ "$kn_tok" = "GGML_GAUDI_Q8_KXN=$A_KNOB_VAL" ] || { echo "knob token '$kn_tok' != GGML_GAUDI_Q8_KXN=$A_KNOB_VAL"; return 1; }
    if [ "$A_KIND" = trace ]; then
        case " $kn_line " in *" GGML_GAUDI_CLAIM_TRACE=1 "*) ;; *) echo "trace arm lacks GGML_GAUDI_CLAIM_TRACE=1"; return 1 ;; esac
    else
        case " $kn_line " in *" GGML_GAUDI_CLAIM_TRACE=(unset) "*) ;; *) echo "non-trace arm has GGML_GAUDI_CLAIM_TRACE set"; return 1 ;; esac
    fi
    local lm rm
    lm="$(local_md5_list)"
    rm="$(raw_md5_list "$raw")"
    if [ -z "$lm" ] || [ "$lm" != "$rm" ]; then echo "binary md5 mismatch (local '$lm' remote '$rm')"; return 1; fi
    if [ -n "$WANT_OBJ_MD5" ]; then
        local om
        om=$(grep -a '^dq8_obj_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
        [ "$om" = "$WANT_OBJ_MD5" ] || { echo "dequant object md5 '${om:-missing}' != expected $WANT_OBJ_MD5"; return 1; }
    fi
    if grep -aqE "$FAULT_RE" "$raw" 2>/dev/null || grep -aqE "$FAULT_RE" "$clog" 2>/dev/null; then
        echo "hard fault line in raw/console log"; return 1
    fi
    case "$A_KIND" in
        bench)
            local row ts
            row=$(bench_row "$raw" "$A_LEN")
            [ -n "$row" ] || { echo "no llama-bench row for pp$A_LEN"; return 1; }
            ts=$(row_ts "$row")
            is_num "$ts" || { echo "empty/non-numeric result ts '$ts'"; return 1; }
            awk -v t="$ts" 'BEGIN{exit !(t>0)}' || { echo "result ts not positive: '$ts'"; return 1; }
            ;;
        trace)
            local eng ref tot
            eng=$(grep -ac 'mme-mulmat seam: Q8 strip ENGAGED' "$raw" 2>/dev/null || true); eng=${eng:-0}
            ref=$(grep -ac 'mme-mulmat seam: Q8 strip claim refused' "$raw" 2>/dev/null || true); ref=${ref:-0}
            tot=$(grep -ac 'mme-mulmat seam: Q8 strip' "$raw" 2>/dev/null || true); tot=${tot:-0}
            if [ "$A_KNOB_VAL" = 1 ]; then
                [ "$eng" -gt 0 ] || { echo "trace knob=1 engaged=0 (strip route not taken at 128)"; return 1; }
            else
                [ "$eng" -eq 0 ] || { echo "trace knob=0 engaged=$eng (strip route taken with knob off)"; return 1; }
                [ "$tot" -eq 0 ] || { echo "trace knob=0 has $tot Q8 strip trace lines (expected 0: off short-circuits)"; return 1; }
            fi
            ;;
        text)
            local tf bytes
            tf="$OUT/${arm}.txt"
            [ -s "$tf" ] || { echo "text file missing/empty: $tf"; return 1; }
            bytes=$(wc -c < "$tf" | tr -d ' ')
            [ "${bytes:-0}" -gt 0 ] || { echo "text file empty: $tf"; return 1; }
            grep -aq '^TEXT_FILE ' "$raw" || { echo "no TEXT_FILE line in raw log"; return 1; }
            ;;
    esac
    return 0
}

# ------------------------------------------------------------ one arm
run_one() { # <arm>
    local arm=$1
    parse_arm "$arm"
    local raw="$OUT/${arm}.${REV}.log"
    local clog="$OUT/console_${arm}.${REV}.log"
    if [ "$FORCE_ONE" != 1 ] && [ -f "$OUT/record_${arm}.txt" ] && [ -f "$raw" ]; then
        if arm_gate "$arm" "$raw" "$clog" >/dev/null 2>&1; then
            say "SKIP  $arm (already PASS: $raw)"
            return 0
        fi
    fi
    drop_page_cache
    local r0 r1 rc=0 t0 elapsed fault=0
    r0=$(reset_count)
    t0=$(date +%s)
    say "ARM_START $arm kind=$A_KIND length=$A_LEN knob=$A_KNOB rep=$A_REP resets_before=${r0:-?}"
    timeout "$TIMEOUT_S" bash docker-gaudi/run_device.sh --host "$HOST" --sync-check --build-dir "$TREE" -- \
        bash /mnt/run_logs/h1472_q8floor_arm.sh "$arm" "$OUT_TAG" >"$clog" 2>&1 || rc=$?
    elapsed=$(( $(date +%s) - t0 ))
    r1=$(reset_count)
    # run_device.sh fetches remote run_logs/gaudi/ into run_logs/gaudi/device/
    # before returning, so $raw is now the freshly fetched canonical log.
    write_record "$arm" "$rc" "$r0" "$r1" "$elapsed" "$raw" "$clog"
    grep -aqE "$FAULT_RE" "$raw" 2>/dev/null && fault=1
    grep -aqE "$FAULT_RE" "$clog" 2>/dev/null && fault=1
    say "ARM_END $arm rc=$rc elapsed_s=$elapsed resets=${r0:-?}->${r1:-?} fault=$fault $(record_brief "$arm") raw=$raw"
    if [ -z "$r0" ] || [ -z "$r1" ]; then
        say "STOP  $arm: reset count unavailable (before=${r0:-?} after=${r1:-?}); nothing further is launched"
        return 4
    fi
    if [ "$r0" != "$r1" ]; then
        say "STOP  $arm: card reset count changed ${r0} -> ${r1}; nothing further is launched"
        return 4
    fi
    if [ "$fault" != 0 ]; then
        say "STOP  $arm: hard fault line in raw/console log"
        return 6
    fi
    if [ "$rc" != 0 ]; then
        say "STOP  $arm: arm failed rc=$rc"
        return 1
    fi
    [ -s "$raw" ] || { say "STOP  $arm: raw log missing/empty after fetch ($raw)"; return 7; }
    local why
    if why=$(arm_gate "$arm" "$raw" "$clog"); then
        say "PASS  $arm $(record_brief "$arm")"
        return 0
    fi
    say "STOP  $arm: gate FAIL: $why"
    return 1
}

# ------------------------------------------------------------ summary
summarize() {
    local sfile="$OUT/summary.txt"
    : > "$sfile"
    emit_s() { printf '%s\n' "$*" >> "$sfile"; printf '%s\n' "$*"; }

    emit_s "=== h1472 q8floor summary $(date -u +%FT%TZ) rev=$REV tree_obj_md5=${WANT_OBJ_MD5:-any} ==="
    emit_s "length | off t/s (run 1, run 2) | forced t/s (run 1, run 2) | forced vs off % | off same-route spread (d t/s, %) | forced same-route spread (d t/s, %)"
    local L o1 o2 n1 n2 a missing
    for L in "${LENS[@]}"; do
        missing=""
        for a in "pp${L}_off_r1" "pp${L}_off_r2" "pp${L}_on_r1" "pp${L}_on_r2"; do
            [ -f "$OUT/record_${a}.txt" ] || missing="$missing $a"
        done
        if [ -n "$missing" ]; then
            emit_s "$L | - | - | NOT RUN: missing record(s):$missing | - | -"
            continue
        fi
        o1=$(rec_ts "pp${L}_off_r1"); o2=$(rec_ts "pp${L}_off_r2")
        n1=$(rec_ts "pp${L}_on_r1");  n2=$(rec_ts "pp${L}_on_r2")
        # refuse to compare two empty results
        if ! is_num "$o1" && ! is_num "$o2"; then
            emit_s "$L | (${o1:-empty}, ${o2:-empty}) | (${n1:-empty}, ${n2:-empty}) | REFUSE: both off results empty | - | -"
            continue
        fi
        if ! is_num "$n1" && ! is_num "$n2"; then
            emit_s "$L | (${o1:-empty}, ${o2:-empty}) | (${n1:-empty}, ${n2:-empty}) | REFUSE: both forced results empty | - | -"
            continue
        fi
        if ! is_num "$o1" || ! is_num "$o2" || ! is_num "$n1" || ! is_num "$n2"; then
            emit_s "$L | (${o1:-empty}, ${o2:-empty}) | (${n1:-empty}, ${n2:-empty}) | NOT COMPARABLE: missing/empty result | - | -"
            continue
        fi
        if ! awk -v a="$o1" -v b="$o2" -v c="$n1" -v d="$n2" 'BEGIN{exit !(a>0 && b>0 && c>0 && d>0)}'; then
            emit_s "$L | ($o1, $o2) | ($n1, $n2) | REFUSE: non-positive result | - | -"
            continue
        fi
        local diff ospr nspr od nd
        diff=$(awk -v a="$o1" -v b="$o2" -v c="$n1" -v d="$n2" 'BEGIN{mo=(a+b)/2; mn=(c+d)/2; printf "%+.2f", (mn/mo-1)*100}')
        read -r ospr od <<EOF
$(awk -v a="$o1" -v b="$o2" 'BEGIN{mo=(a+b)/2; x=a-b; if(x<0)x=-x; printf "%.2f %.2f", x/mo*100, x}')
EOF
        read -r nspr nd <<EOF
$(awk -v a="$n1" -v b="$n2" 'BEGIN{mn=(a+b)/2; x=a-b; if(x<0)x=-x; printf "%.2f %.2f", x/mn*100, x}')
EOF
        emit_s "$L | ($o1, $o2) | ($n1, $n2) | $diff | $ospr % ($od) | $nspr % ($nd)"
    done

    emit_s ""
    emit_s "Low lengths (stage low: 2 4 8 16 two pairs off_r1/on_r1/on_r2/off_r2; 32 48 one pair off_r1/on_r1):"
    emit_s "length | off t/s (run 1, run 2) | forced t/s (run 1, run 2) | forced vs off % | off same-route spread (d t/s, %) | forced same-route spread (d t/s, %)"
    for L in "${LOW_LENS[@]}"; do
        case " ${LOW_PAIR2_LENS[*]} " in
            *" $L "*)
                missing=""
                for a in "pp${L}_off_r1" "pp${L}_off_r2" "pp${L}_on_r1" "pp${L}_on_r2"; do
                    [ -f "$OUT/record_${a}.txt" ] || missing="$missing $a"
                done
                if [ -n "$missing" ]; then
                    emit_s "$L | - | - | NOT RUN: missing record(s):$missing | - | -"
                    continue
                fi
                o1=$(rec_ts "pp${L}_off_r1"); o2=$(rec_ts "pp${L}_off_r2")
                n1=$(rec_ts "pp${L}_on_r1");  n2=$(rec_ts "pp${L}_on_r2")
                if ! is_num "$o1" && ! is_num "$o2"; then
                    emit_s "$L | (${o1:-empty}, ${o2:-empty}) | (${n1:-empty}, ${n2:-empty}) | REFUSE: both off results empty | - | -"
                    continue
                fi
                if ! is_num "$n1" && ! is_num "$n2"; then
                    emit_s "$L | (${o1:-empty}, ${o2:-empty}) | (${n1:-empty}, ${n2:-empty}) | REFUSE: both forced results empty | - | -"
                    continue
                fi
                if ! is_num "$o1" || ! is_num "$o2" || ! is_num "$n1" || ! is_num "$n2"; then
                    emit_s "$L | (${o1:-empty}, ${o2:-empty}) | (${n1:-empty}, ${n2:-empty}) | NOT COMPARABLE: missing/empty result | - | -"
                    continue
                fi
                if ! awk -v a="$o1" -v b="$o2" -v c="$n1" -v d="$n2" 'BEGIN{exit !(a>0 && b>0 && c>0 && d>0)}'; then
                    emit_s "$L | ($o1, $o2) | ($n1, $n2) | REFUSE: non-positive result | - | -"
                    continue
                fi
                diff=$(awk -v a="$o1" -v b="$o2" -v c="$n1" -v d="$n2" 'BEGIN{mo=(a+b)/2; mn=(c+d)/2; printf "%+.2f", (mn/mo-1)*100}')
                read -r ospr od <<EOF
$(awk -v a="$o1" -v b="$o2" 'BEGIN{mo=(a+b)/2; x=a-b; if(x<0)x=-x; printf "%.2f %.2f", x/mo*100, x}')
EOF
                read -r nspr nd <<EOF
$(awk -v a="$n1" -v b="$n2" 'BEGIN{mn=(a+b)/2; x=a-b; if(x<0)x=-x; printf "%.2f %.2f", x/mn*100, x}')
EOF
                emit_s "$L | ($o1, $o2) | ($n1, $n2) | $diff | $ospr % ($od) | $nspr % ($nd)"
                ;;
            *)
                missing=""
                for a in "pp${L}_off_r1" "pp${L}_on_r1"; do
                    [ -f "$OUT/record_${a}.txt" ] || missing="$missing $a"
                done
                if [ -n "$missing" ]; then
                    emit_s "$L | - | - | NOT RUN: missing record(s):$missing | - | -"
                    continue
                fi
                o1=$(rec_ts "pp${L}_off_r1"); n1=$(rec_ts "pp${L}_on_r1")
                if ! is_num "$o1" && ! is_num "$n1"; then
                    emit_s "$L | (${o1:-empty}) | (${n1:-empty}) | REFUSE: both results empty | - | -"
                    continue
                fi
                if ! is_num "$o1" || ! is_num "$n1"; then
                    emit_s "$L | (${o1:-empty}) | (${n1:-empty}) | NOT COMPARABLE: missing/empty result | - | -"
                    continue
                fi
                if ! awk -v a="$o1" -v c="$n1" 'BEGIN{exit !(a>0 && c>0)}'; then
                    emit_s "$L | ($o1) | ($n1) | REFUSE: non-positive result | - | -"
                    continue
                fi
                diff=$(awk -v a="$o1" -v c="$n1" 'BEGIN{printf "%+.2f", (c/a-1)*100}')
                emit_s "$L | ($o1) | ($n1) | $diff | single run (n/a) | single run (n/a)"
                ;;
        esac
    done

    emit_s ""
    emit_s "Per-run llama-bench +- (r=5):"
    for a in "${ONE_ARMS[@]}"; do
        parse_arm "$a"
        if [ "$A_KIND" = bench ] && [ -f "$OUT/record_${a}.txt" ]; then
            emit_s "  $a: ts=$(ts_disp "$a") +- $(rec_val "$a" result_spread) resets=$(rec_val "$a" resets_before)->$(rec_val "$a" resets_after) raw=$(rec_val "$a" raw_log)"
        fi
    done

    emit_s ""
    emit_s "512 control (AUTO already engages above 256; expect forced ~220 t/s, off ~93 t/s):"
    if [ -f "$OUT/record_pp512_off_r1.txt" ] && [ -f "$OUT/record_pp512_off_r2.txt" ] \
       && [ -f "$OUT/record_pp512_on_r1.txt" ] && [ -f "$OUT/record_pp512_on_r2.txt" ]; then
        o1=$(rec_ts pp512_off_r1); o2=$(rec_ts pp512_off_r2); n1=$(rec_ts pp512_on_r1); n2=$(rec_ts pp512_on_r2)
        if is_num "$o1" && is_num "$o2" && is_num "$n1" && is_num "$n2"; then
            local co cn cr cflag
            co=$(awk -v a="$o1" -v b="$o2" 'BEGIN{printf "%.2f",(a+b)/2}')
            cn=$(awk -v a="$n1" -v b="$n2" 'BEGIN{printf "%.2f",(a+b)/2}')
            cr=$(awk -v a="$co" -v b="$cn" 'BEGIN{printf "%.2f", b/a}')
            cflag=$(awk -v o="$co" -v f="$cn" 'BEGIN{print (o>=60 && o<=140 && f>=170 && f<=300 && f/o>=1.5) ? "REPRODUCED" : "WARN_NOT_REPRODUCED"}')
            emit_s "  512_CONTROL off_mean=$co forced_mean=$cn ratio=$cr EXPECTED off~93 forced~220 -> $cflag"
        else
            emit_s "  512_CONTROL NOT COMPARABLE (off='$o1','$o2' forced='$n1','$n2')"
        fi
    else
        emit_s "  512_CONTROL NOT RUN / incomplete"
    fi

    emit_s ""
    emit_s "Trace proof at 128 (GGML_GAUDI_CLAIM_TRACE=1; independent recount from raw log):"
    for a in "${TRACE_ARMS[@]}"; do
        parse_arm "$a"
        local raw="$OUT/${a}.${REV}.log"
        if [ ! -s "$raw" ]; then
            emit_s "  TRACE_PROOF arm=$a NOT RUN (no raw log $raw)"
            continue
        fi
        local tok eng ref tot reasons verdict
        tok=$(grep -a '\[gaudi-knobs\]' "$raw" 2>/dev/null | head -1 | tr -d '\r' | grep -ao 'GGML_GAUDI_Q8_KXN=[^ ]*' | head -1)
        eng=$(grep -ac 'mme-mulmat seam: Q8 strip ENGAGED' "$raw" 2>/dev/null || true); eng=${eng:-0}
        ref=$(grep -ac 'mme-mulmat seam: Q8 strip claim refused' "$raw" 2>/dev/null || true); ref=${ref:-0}
        tot=$(grep -ac 'mme-mulmat seam: Q8 strip' "$raw" 2>/dev/null || true); tot=${tot:-0}
        reasons=$(grep -a 'mme-mulmat seam: Q8 strip claim refused' "$raw" 2>/dev/null \
            | sed -E 's/.*refused [^ ]+ \(([^)]*)\).*/\1/' | sort | uniq -c | sed 's/^ *//' | tr '\n' ';' | sed 's/;$//')
        [ -n "$reasons" ] || reasons="(none)"
        if [ "$A_KNOB_VAL" = 1 ]; then
            if [ "$eng" -gt 0 ]; then verdict="STRIP_ROUTE_PROVEN"; else verdict="FAIL_STRIP_NOT_TAKEN"; fi
        else
            if [ "$eng" -eq 0 ] && [ "$tot" -eq 0 ]; then
                verdict="NOT_STRIP_ROUTE (0 Q8 strip lines: knob off short-circuits the claim before the trace)"
            else
                verdict="FAIL_STRIP_LINES_PRESENT"
            fi
        fi
        emit_s "  TRACE_PROOF arm=$a knob=$A_KNOB knob_token=${tok:-missing} engaged=$eng refused=$ref q8_strip_lines=$tot reasons=$reasons -> $verdict"
    done

    emit_s ""
    emit_s "Greedy text comparison (text190_off vs text190_on):"
    local t0="$OUT/text190_off.txt" t1="$OUT/text190_on.txt" b0=0 b1=0 s0="" s1=""
    [ -f "$t0" ] && b0=$(wc -c < "$t0" | tr -d ' ')
    [ -f "$t1" ] && b1=$(wc -c < "$t1" | tr -d ' ')
    if [ "${b0:-0}" -eq 0 ] || [ "${b1:-0}" -eq 0 ]; then
        emit_s "  TEXT NOT COMPARABLE (empty text file: off bytes=${b0:-0}, on bytes=${b1:-0})"
    else
        s0=$(sha256sum "$t0" | awk '{print $1}')
        s1=$(sha256sum "$t1" | awk '{print $1}')
        emit_s "  TEXT arm=text190_off path=$t0 sha256=$s0 bytes=$b0"
        emit_s "  TEXT arm=text190_on  path=$t1 sha256=$s1 bytes=$b1"
        if [ "$s0" = "$s1" ] && [ "$b0" = "$b1" ]; then
            emit_s "  TEXT_MATCH sha256=$s0 bytes=$b0"
        else
            emit_s "  TEXT_MISMATCH off=$s0/$b0 on=$s1/$b1"
        fi
    fi

    emit_s ""
    local first_b="" last_a="" anomalies="" rb ra
    for a in "${ONE_ARMS[@]}"; do
        [ -f "$OUT/record_${a}.txt" ] || continue
        rb=$(rec_val "$a" resets_before); ra=$(rec_val "$a" resets_after)
        [ -n "$first_b" ] || first_b="$rb"
        last_a="$ra"
        if [ -z "$rb" ] || [ -z "$ra" ] || [ "$rb" != "$ra" ]; then
            anomalies="$anomalies $a(${rb:-?}->${ra:-?})"
        fi
    done
    emit_s "RESETS: first_before=${first_b:-?} last_after=${last_a:-?} anomalies=${anomalies:-none}"
    emit_s "summary written: $sfile"
}

# ------------------------------------------------------------ main
if [ "$STAGE" = summary ]; then
    summarize
    exit 0
fi

trap 'lock_release' EXIT
trap 'lock_release; exit 130' INT TERM

lock_acquire || exit 5
why=$(card_busy)
if [ -n "$why" ]; then say "STOP: card not idle ($why)"; lock_release; exit 3; fi
resolve_remote || { lock_release; exit 1; }
upload_arm || { lock_release; exit 1; }
sync_slot_tree || { lock_release; exit 1; }
preflight_container "$STAGE" || { lock_release; exit 1; }
say "START plan=$STAGE tree=$TREE rev=$REV arms=${#PLAN[@]} resets_before=$(reset_count)"
say "PLAN ${PLAN[*]}"

FAIL_CODE=0
for arm in "${PLAN[@]}"; do
    run_one "$arm" || { FAIL_CODE=$?; break; }
done
summarize || true
if [ "$FAIL_CODE" != 0 ]; then
    say "PLAN_STOP plan=$STAGE code=$FAIL_CODE resets_after=$(reset_count) summary=$OUT/summary.txt"
    lock_release
    exit "$FAIL_CODE"
fi
say "PLAN_DONE plan=$STAGE resets_after=$(reset_count) summary=$OUT/summary.txt"
lock_release
lock_state=$(sshq 'if [ -e /tmp/gaudi_card.lock ]; then echo held; else echo free; fi' 2>/dev/null | tr -d '\r' | tail -1)
say "LOCK_STATE ${lock_state:-unknown}"
exit 0
