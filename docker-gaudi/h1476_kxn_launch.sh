#!/bin/bash
# h1476 Q8 dequant r4 in-product A/B launcher (dev box; one card owner).
#
# Product tree build_gaudi_h1472b (rev 6a96d952ca) synced to the card host's
# build_gaudi/ slot (cross-name swap, models/ carried over). The r4 kernel
# directory is a copy of the product's own kernels/ under the run-log mount:
#   card host: ~gaudi-device/run_logs/gaudi/h1476_kxn/kernels_r4
#   container: /mnt/run_logs/gaudi/h1476_kxn/kernels_r4
# with dequant_q8_0_f16_gaudi2.o replaced by the h1476 r4 object
# (md5 e9e2b4090e6d167fae8a2c8d79ec2e57). The product tree's own kernels/
# keeps the shipped object (md5 3a83275929deff35d56899d5b996ca51).
#
# usage:
#   h1476_kxn_launch.sh all
#   h1476_kxn_launch.sh <pp27_ship_1|pp27_r4_1|pp27_r4_2|pp27_ship_2|
#                        text27_ship|text27_r4|pp1b_ship|pp1b_r4|ops_mulmat_r4>
#
# Logs: run_logs/gaudi/device/h1476_kxn/
set -u
cd "$(dirname "$0")/.." || exit 1
_script_dir="$(cd docker-gaudi && pwd)"
STAGE="${1:-}"
ALL_STAGES=(pp27_ship_1 pp27_r4_1 pp27_r4_2 pp27_ship_2 text27_ship text27_r4 pp1b_ship pp1b_r4 ops_mulmat_r4)
case "$STAGE" in
    all|pp27_ship_1|pp27_r4_1|pp27_r4_2|pp27_ship_2|text27_ship|text27_r4|pp1b_ship|pp1b_r4|ops_mulmat_r4) ;;
    *) echo "usage: $0 all|<stage>" >&2; exit 2 ;;
esac
HOST="${H1476_KXN_HOST:-chraac@192.168.1.115}"
TREE="$(cd build_gaudi_h1472b 2>/dev/null && pwd)" || { echo "gate: build tree missing: build_gaudi_h1472b" >&2; exit 1; }
TREE="${TREE%/}"
OUT=run_logs/gaudi/device/h1476_kxn
mkdir -p "$OUT" || exit 1
LOG="$OUT/launch_${STAGE}.log"
ARM_LOCAL="$_script_dir/h1476_kxn_arm.sh"
R4_LOCAL="$(dirname "$TREE")/build_gaudi_h1476/kernels/dequant_q8_0_f16_h1476_r4_gaudi2.o"
R4_MD5="e9e2b4090e6d167fae8a2c8d79ec2e57"
SHIP_MD5="3a83275929deff35d56899d5b996ca51"
TIMEOUT_S=900
LOCK_WAIT_S=600
FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|Going to reset|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|kernel object md5 mismatch|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed'

[ -f "$ARM_LOCAL" ] || { echo "gate: missing arm script: $ARM_LOCAL" >&2; exit 1; }
[ -f "$R4_LOCAL" ] || { echo "gate: missing r4 object: $R4_LOCAL" >&2; exit 1; }
[ "$(md5sum "$R4_LOCAL" | awk '{print $1}')" = "$R4_MD5" ] || { echo "gate: r4 object md5 mismatch: $R4_LOCAL" >&2; exit 1; }
for f in "$TREE/llama-bench" "$TREE/llama-cli" "$TREE/test-backend-ops" \
         "$TREE/libggml-gaudi.so" "$TREE/libscal.so" "$TREE/libhl_logger.so" \
         "$TREE/kernels/tpc_func_lut.bin" "$TREE/kernels/tpc_func_lut32.bin" \
         "$TREE/kernels/dequant_q8_0_f16_gaudi2.o" "$TREE/h1472b_rev.txt"; do
    [ -f "$f" ] || { echo "gate: missing staged file: $f" >&2; exit 1; }
done
[ "$(md5sum "$TREE/kernels/dequant_q8_0_f16_gaudi2.o" | awk '{print $1}')" = "$SHIP_MD5" ] || {
    echo "gate: local shipped dequant object md5 mismatch" >&2; exit 1; }
REV="$(head -n 1 "$TREE/h1472b_rev.txt" 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || { echo "gate: no rev in h1472b_rev.txt" >&2; exit 1; }

say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }
reset_count() { sshq "journalctl -k | tr -d '\r' | grep 'Successfully finished resetting' | wc -l" 2>/dev/null | tr -d '\r' | tail -1 | tr -d ' '; }
card_busy() { sshq 'c=$(docker ps -q | wc -l); p=$(ps -eo comm= 2>/dev/null | grep -xE "llama-bench|llama-cli|llama-perplexity|test-backend-ops|gaudi-bringup" | tr "\n" " "); if [ "$c" != 0 ] || [ -n "$p" ]; then echo "busy: containers=$c procs=$p"; exit 0; fi; exit 1' 2>/dev/null; }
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

OUR_LOCK=0
lock_acquire() {
    local waited=0 ans
    while :; do
        ans=$(sshq 'if [ ! -e /tmp/gaudi_card.lock ]; then mkdir /tmp/gaudi_card.lock 2>/dev/null && echo GOT || echo RACE; else echo HELD; fi' 2>/dev/null | tr -d '\r' | tail -1)
        case "$ans" in
            GOT) OUR_LOCK=1; return 0 ;;
            RACE) sleep 2 ;;
            HELD) [ "$waited" -ge "$LOCK_WAIT_S" ] && { say "STOP: card lock held ${LOCK_WAIT_S}s; not running"; return 1; }; sleep 10; waited=$((waited+10)) ;;
            *) [ "$waited" -ge "$LOCK_WAIT_S" ] && { say "STOP: ssh/lock probe failed"; return 1; }; sleep 10; waited=$((waited+10)) ;;
        esac
    done
}
lock_release() { if [ "$OUR_LOCK" = 1 ]; then sshq 'rmdir /tmp/gaudi_card.lock 2>/dev/null || true' >/dev/null 2>&1; OUR_LOCK=0; fi; }
trap 'lock_release' EXIT INT TERM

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
compute_tree_hash() {
    { ( cd "$TREE" && find . -type f -printf '%P %s %T@\n' )
      md5sum "$_script_dir/docker-compose-run.yml" \
             "$_script_dir/docker-compose-profiling.yml" \
             "$_script_dir/run_in_container.sh" \
             "$_script_dir/p1_race.sh" 2>/dev/null
    } 2>/dev/null | LC_ALL=C sort | md5sum 2>/dev/null | awk '{print $1}'
}

resolve_remote() {
    local abs
    abs=$(sshq "mkdir -p $_remote_dir && cd $_remote_dir && pwd" 2>/dev/null | tr -d '\r' | tail -1)
    [ -n "$abs" ] || { say "STOP: cannot resolve remote dir '$_remote_dir'"; return 1; }
    _remote_dir="$abs"
    _remote_logs="$_remote_dir/run_logs"
    return 0
}

sync_tree_and_compose() {
    local tree_hash got_hash lbench_md5 rbench_md5
    tree_hash="$(compute_tree_hash)"
    got_hash=$(sshq "cat $_remote_dir/.sync_hash 2>/dev/null || true" 2>/dev/null | tr -d '\r' | tail -1)
    lbench_md5=$(md5sum "$TREE/llama-bench" | awk '{print $1}')
    rbench_md5=$(sshq "md5sum $_remote_dir/build_gaudi/llama-bench 2>/dev/null || true" 2>/dev/null | awk '{print $1}' | tr -d '\r' | tail -1)
    if [ -n "$tree_hash" ] && [ "$tree_hash" = "$got_hash" ] && [ "$rbench_md5" = "$lbench_md5" ]; then
        say "SYNC skip (build tree unchanged $tree_hash, remote llama-bench md5 $rbench_md5)"
        return 0
    fi
    say "SYNC push build_gaudi_h1472b + docker-gaudi (local=${tree_hash:-?} remote=${got_hash:-none})"
    sshq "mkdir -p $_remote_dir/docker-gaudi $_remote_logs" || return 1
    _sync_to "$TREE/" "$_remote_dir/build_gaudi/" || return 1
    local f
    for f in docker-compose-run.yml docker-compose-profiling.yml run_in_container.sh; do
        _sync_to "$_script_dir/$f" "$_remote_dir/docker-gaudi/$f" || return 1
    done
    _sync_to "$_script_dir/p1_race.sh" "$_remote_dir/build_gaudi/p1_race.sh" || return 1
    if [ -n "$tree_hash" ]; then
        sshq "printf %s $tree_hash > $_remote_dir/.sync_hash" >/dev/null 2>&1 || true
    fi
    return 0
}

upload_arm() {
    sshq "mkdir -p $_remote_logs" >/dev/null 2>&1 || return 1
    sshq "cat > $_remote_logs/h1476_kxn_arm.sh" < "$ARM_LOCAL" || return 1
    local lm rm
    lm=$(md5sum "$ARM_LOCAL" | awk '{print $1}')
    rm=$(sshq "md5sum $_remote_logs/h1476_kxn_arm.sh" 2>/dev/null | awk '{print $1}' | tr -d '\r' | tail -1)
    [ "$lm" = "$rm" ] || { say "STOP: arm upload md5 mismatch local=$lm remote=$rm"; return 1; }
}

setup_r4_kernels() {
    local rmd5 smd5 copyok
    sshq "rm -rf $_remote_logs/gaudi/h1476_kxn/kernels_r4 && mkdir -p $_remote_logs/gaudi/h1476_kxn && cp -a $_remote_dir/build_gaudi/kernels $_remote_logs/gaudi/h1476_kxn/kernels_r4" || return 1
    cat "$R4_LOCAL" | sshq "cat > $_remote_logs/gaudi/h1476_kxn/kernels_r4/dequant_q8_0_f16_gaudi2.o" || return 1
    sshq "chmod -R a+rX $_remote_logs/gaudi/h1476_kxn/kernels_r4" >/dev/null 2>&1 || true
    rmd5=$(sshq "md5sum $_remote_logs/gaudi/h1476_kxn/kernels_r4/dequant_q8_0_f16_gaudi2.o" 2>/dev/null | awk '{print $1}' | tr -d '\r' | tail -1)
    smd5=$(sshq "md5sum $_remote_dir/build_gaudi/kernels/dequant_q8_0_f16_gaudi2.o" 2>/dev/null | awk '{print $1}' | tr -d '\r' | tail -1)
    copyok=$(sshq "cd $_remote_dir/build_gaudi/kernels && find . -type f ! -name dequant_q8_0_f16_gaudi2.o -exec md5sum {} + | sort -k2 > /tmp/kxn_prod.md5 && cd $_remote_logs/gaudi/h1476_kxn/kernels_r4 && find . -type f ! -name dequant_q8_0_f16_gaudi2.o -exec md5sum {} + | sort -k2 > /tmp/kxn_r4.md5 && if cmp -s /tmp/kxn_prod.md5 /tmp/kxn_r4.md5; then echo COPY_OK; else echo COPY_DIFF; fi; rm -f /tmp/kxn_prod.md5 /tmp/kxn_r4.md5" 2>/dev/null | tr -d '\r' | tail -1)
    say "KERNELS r4_dir=$_remote_logs/gaudi/h1476_kxn/kernels_r4 (container /mnt/run_logs/gaudi/h1476_kxn/kernels_r4) r4_obj_md5=${rmd5:-?} shipped_obj_md5=${smd5:-?} other_files=${copyok:-?}"
    [ "$rmd5" = "$R4_MD5" ] || { say "STOP: remote r4 object md5 mismatch: ${rmd5:-missing}"; return 1; }
    [ "$smd5" = "$SHIP_MD5" ] || { say "STOP: remote shipped object md5 mismatch: ${smd5:-missing}"; return 1; }
    [ "$copyok" = "COPY_OK" ] || { say "STOP: kernels_r4 copy differs outside dequant object: ${copyok:-missing}"; return 1; }
    return 0
}

preflight_models() {
    local out
    out=$(timeout 180 ssh -o ConnectTimeout=30 -o BatchMode=yes "$HOST" \
        "cd $_remote_dir/docker-gaudi && env TEST_BACKEND=GAUDI0 'TEST_OPS=ADD' GGML_GAUDI_LAUNCH=hlthunk docker compose -f docker-compose-run.yml --profile device run --rm -T gaudi-device bash -c 'ls -la /mnt/build_gaudi/models/Qwen3.8-27B-q8.gguf /mnt/build_gaudi/models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf && echo CONTAINER_MODELS_OK'" 2>&1)
    printf '%s\n' "$out" > "$OUT/preflight_${STAGE}.log"
    case "$out" in
        *CONTAINER_MODELS_OK*) say "PREFLIGHT container models OK"; return 0 ;;
        *) say "STOP: container models missing"; return 1 ;;
    esac
}

run_cell() { # <stage>
    local st=$1
    local cmdstr="bash /mnt/run_logs/h1476_kxn_arm.sh $st"
    local rlog="${st}.${REV}.log"
    local dst="$OUT/${st}.${REV}.log"
    local launchf="$OUT/${st}.run_device.log"
    local r0 r1 rc=0 t0 elapsed fault=0
    drop_page_cache
    r0=$(reset_count)
    t0=$(date +%s)
    say "ARM_START $st resets_before=${r0:-?} cmd=$cmdstr"
    timeout "$TIMEOUT_S" ssh -o ConnectTimeout=30 -o BatchMode=yes "$HOST" \
        "cd $_remote_dir/docker-gaudi && env TEST_BACKEND=GAUDI0 'TEST_OPS=ADD' GGML_GAUDI_LAUNCH=hlthunk docker compose -f docker-compose-run.yml --profile device run --rm -T gaudi-device bash -c 'cd /mnt/build_gaudi || exit 1; \
        mkdir -p \$RUN_LOG_PATH/gaudi/h1476_kxn; \
        _log=\$RUN_LOG_PATH/gaudi/h1476_kxn/${rlog}; echo log file: \$_log; \
        : > \$_log; \
        tail -n +1 -f \$_log & _t=\$!; \
        LD_LIBRARY_PATH=/mnt/build_gaudi:\$LD_LIBRARY_PATH $cmdstr > \$_log 2>&1 & _p=\$!; \
        wait \$_p; _rc=\$?; \
        sleep 0.3; kill \$_t 2>/dev/null; wait \$_t 2>/dev/null; \
        exit \$_rc'" \
        > "$launchf" 2>&1 || rc=$?
    elapsed=$(( $(date +%s) - t0 ))
    if sshq "test -f $_remote_logs/gaudi/h1476_kxn/${rlog}" 2>/dev/null; then
        sshq "cat $_remote_logs/gaudi/h1476_kxn/${rlog}" > "$dst" 2>/dev/null || true
    fi
    case "$st" in
        text27_ship|text27_r4)
            local fn
            for fn in "${st}.txt" "${st}.stdout.txt" "${st}.stderr.txt"; do
                if sshq "test -f $_remote_logs/gaudi/h1476_kxn/$fn" 2>/dev/null; then
                    sshq "cat $_remote_logs/gaudi/h1476_kxn/$fn" > "$OUT/$fn" 2>/dev/null || true
                fi
            done
            ;;
    esac
    r1=$(reset_count)
    if [ -f "$dst" ]; then
        grep -aqE "$FAULT_RE" "$dst" && fault=1
    fi
    grep -aqE "$FAULT_RE" "$launchf" 2>/dev/null && fault=1
    say "ARM_END $st rc=$rc elapsed_s=$elapsed resets=${r0:-?}->${r1:-?} fault=$fault raw=$dst"
    if [ "${r0:-x}" != "${r1:-y}" ]; then say "STOP: reset count changed at $st"; lock_release; exit 4; fi
    if [ "$fault" != 0 ]; then say "STOP: hard fault at $st"; lock_release; exit 6; fi
    if [ "$rc" != 0 ]; then say "STOP: arm $st failed rc=$rc"; lock_release; exit 1; fi
    [ -s "$dst" ] || { say "STOP: raw log missing/empty at $st ($dst)"; lock_release; exit 7; }
    return 0
}

lock_acquire || exit 5
why=$(card_busy)
if [ -n "$why" ]; then say "STOP: card not idle ($why)"; lock_release; exit 3; fi
resolve_remote || { lock_release; exit 1; }
say "START stage=$STAGE tree=$TREE rev=$REV resets_before=$(reset_count)"
sync_tree_and_compose || { say "STOP: sync failed"; lock_release; exit 1; }
upload_arm || { lock_release; exit 1; }
setup_r4_kernels || { say "STOP: r4 kernel directory setup failed"; lock_release; exit 1; }
preflight_models || { lock_release; exit 1; }

if [ "$STAGE" = all ]; then
    for st in "${ALL_STAGES[@]}"; do
        run_cell "$st" || exit $?
    done
else
    run_cell "$STAGE" || exit $?
fi

say "STAGE_DONE stage=$STAGE resets_after=$(reset_count)"
lock_release
lock_state=$(sshq 'if [ -e /tmp/gaudi_card.lock ]; then echo held; else echo free; fi' 2>/dev/null | tr -d '\r' | tail -1)
say "LOCK_STATE ${lock_state:-unknown}"
exit 0
