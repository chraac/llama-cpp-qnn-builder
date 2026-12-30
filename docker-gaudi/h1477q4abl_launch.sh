#!/bin/bash
# h1477q4abl_launch.sh -- dev-box launcher for the h1477q4 Q4_0 blk128-plane
# dequant instruction-removal ablation (gaudi-bringup
# dequant_q4_0_f16_blk128; tree build_gaudi_h1477_q4abl).
#
# Plan (27 device processes; one fresh gaudi-bringup process per cell = one
# (body, shape) arm):
#   bodies full nostore nodecode noconvert nomath nomul nosign loadonly storeonly
#   x N = 2048, 4096, 17408 at K = 5120, dequant alone into HBM, 20 runs /
#   5 warmup (rung mode GAUDI_DQ4B_N/K, GAUDI_DQ4B_NOREF=1 for every body
#   except full). Each arm selects its ELF with
#   GAUDI_DQ4B_KERNEL=dequant_q4_0_f16_blk128_abl_<body>.
#   Only body=full runs the host-reference verification block; every other
#   body is timing-only (wrong output by design).
#
# Lock: /tmp/gaudi_card.lock on the card host, taken with mkdir before the
# first run and released with rmdir in a trap on every exit path; never removes
# a lock it did not create. Polls every H1477Q4ABL_LOCK_POLL_S (60 s) up to
# H1477Q4ABL_LOCK_WAIT_S (10800 s = 3 h); all ssh calls inside loops use ssh -n.
#
# Preflight: after uploading the probe, the tree is synced once through
# run_device.sh (docker-gaudi/h1477q4abl_probe.sh preflight inside the
# container); the probe lists md5s of the runtime files (libscal.so,
# libhl_logger.so, the two LUT bins, gaudi-bringup, libggml-gaudi.so, the
# product Q4 dequant object and all nine ablation objects) and the launcher
# requires every one to equal the local tree's md5 before any arm runs. The
# probe is re-run only at preflight; every arm's raw log also carries the
# binary/luts md5 header, which arm_gate compares with the local tree, so a
# sync that dropped a runtime file cannot pass silently.
#
# Object md5 gate: every arm's expected md5 is the local tree's
# kernels/dequant_q4_0_f16_blk128_abl_<body>_gaudi2.o; it is passed to the
# probe as H1477Q4ABL_EXPECT_MD5 and checked in the raw log header (before),
# the post-run summary line (after), the local tree, and the binary_md5 /
# luts_md5 header.
#
# Exit codes: 0 complete, 1 arm failed / gate FAIL, 2 usage, 3 card busy,
# 4 card reset / reset count unreadable, 5 lock not acquired, 6 hard fault,
# 7 raw log missing.
#
# Env: H1477Q4ABL_HOST (chraac@192.168.1.115), H1477Q4ABL_TREE
# (build_gaudi_h1477_q4abl), H1477Q4ABL_WANT_REV (optional prefix check),
# H1477Q4ABL_LOCK_WAIT_S (10800), H1477Q4ABL_LOCK_POLL_S (60),
# H1477Q4ABL_TIMEOUT_S (1800), H1477Q4ABL_NO_SKIP (0),
# H1477Q4ABL_RUNS / H1477Q4ABL_WARMUP (forwarded to the probe; defaults 20 / 5).
#
# usage: bash docker-gaudi/h1477q4abl_launch.sh <list|all|one <arm>|summary>
set -u
cd "$(dirname "$0")/.." || exit 1

HOST="${H1477Q4ABL_HOST:-chraac@192.168.1.115}"
TREE_ARG="${H1477Q4ABL_TREE:-build_gaudi_h1477_q4abl}"
OUT=run_logs/gaudi/device/h1477q4abl
LOG="$OUT/launch.log"
PROBE_LOCAL="docker-gaudi/h1477q4abl_probe.sh"
LOCK_WAIT_S="${H1477Q4ABL_LOCK_WAIT_S:-10800}"
LOCK_POLL_S="${H1477Q4ABL_LOCK_POLL_S:-60}"
TIMEOUT_S="${H1477Q4ABL_TIMEOUT_S:-1800}"

K=5120
BODIES=(full nostore nodecode noconvert nomath nomul nosign loadonly storeonly)
NS=(2048 4096 17408)
MD5_FILES="gaudi-bringup libggml-gaudi.so libscal.so libhl_logger.so kernels/dequant_q4_0_f16_blk128_gaudi2.o kernels/dequant_q4_0_f16_blk128_abl_full_gaudi2.o kernels/dequant_q4_0_f16_blk128_abl_loadonly_gaudi2.o kernels/dequant_q4_0_f16_blk128_abl_noconvert_gaudi2.o kernels/dequant_q4_0_f16_blk128_abl_nodecode_gaudi2.o kernels/dequant_q4_0_f16_blk128_abl_nomath_gaudi2.o kernels/dequant_q4_0_f16_blk128_abl_nomul_gaudi2.o kernels/dequant_q4_0_f16_blk128_abl_nosign_gaudi2.o kernels/dequant_q4_0_f16_blk128_abl_nostore_gaudi2.o kernels/dequant_q4_0_f16_blk128_abl_storeonly_gaudi2.o"
WANT_PREFLIGHT_N=16

arm_of() { echo "${1}_${2}x${3}"; }
build_plan() {
    PLAN=()
    local b n
    for b in "${BODIES[@]}"; do
        for n in "${NS[@]}"; do PLAN+=("${b}:${n}:${K}"); done
    done
}
build_plan

FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|Going to reset|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed|DEVICE FAULT'

STAGE="${1:-}"
FORCE_ONE=0
usage() {
    cat >&2 <<'EOF'
usage: h1477q4abl_launch.sh <list|all|one <arm>|summary>
  list      print the 27-arm plan (body x shape)
  all       run the full plan (27 fresh device processes)
  one <arm> run one arm, e.g. full_2048x5120 or storeonly_17408x5120
  summary   rebuild run_logs/gaudi/device/h1477q4abl/summary.txt from raw logs
EOF
    exit 2
}
print_list() {
    local pe b n k a
    echo "h1477q4abl_launch.sh plan (27 arms; one fresh process per arm; tree build_gaudi_h1477_q4abl):"
    for pe in "${PLAN[@]}"; do
        IFS=':' read -r b n k <<<"$pe"
        a="$(arm_of "$b" "$n" "$k")"
        printf "  %-24s body=%-10s N=%-5s K=%s arm=%s verify=%s\n" \
            "$a" "$b" "$n" "$k" "dequant_q4" "$([ "$b" = full ] && echo run || echo skip)"
    done
    echo "logs: run_logs/gaudi/device/h1477q4abl/{<arm>.<rev>.log,record_<arm>.txt,summary.txt}"
    echo "host line per arm: bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 --sync-check --build-dir <tree> -- env H1477Q4ABL_EXPECT_MD5=<md5> bash /mnt/run_logs/h1477q4abl_probe.sh <body> <N> 5120"
}
case "$STAGE" in
    list) print_list; exit 0 ;;
    all) ;;
    one)
        [ -n "${2:-}" ] || usage
        found=0
        for pe in "${PLAN[@]}"; do
            IFS=':' read -r b n k <<<"$pe"
            if [ "$(arm_of "$b" "$n" "$k")" = "$2" ]; then found=1; fi
        done
        [ "$found" = 1 ] || usage
        ONE_ARM="$2"; FORCE_ONE=1 ;;
    summary) ;;
    *) usage ;;
esac
if [ "${H1477Q4ABL_NO_SKIP:-0}" = 1 ]; then FORCE_ONE=1; fi

die() { echo "h1477q4abl_launch: $*" >&2; exit 1; }
[ -f "$PROBE_LOCAL" ] || die "missing probe script: $PROBE_LOCAL"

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
REQ_FILES="gaudi-bringup test-backend-ops libggml-gaudi.so libscal.so libhl_logger.so kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin kernels/dequant_q4_0_f16_blk128_gaudi2.o kernels/dequant_q4_0_f16_blk128_abl_full_gaudi2.o kernels/dequant_q4_0_f16_blk128_abl_loadonly_gaudi2.o kernels/dequant_q4_0_f16_blk128_abl_noconvert_gaudi2.o kernels/dequant_q4_0_f16_blk128_abl_nodecode_gaudi2.o kernels/dequant_q4_0_f16_blk128_abl_nomath_gaudi2.o kernels/dequant_q4_0_f16_blk128_abl_nomul_gaudi2.o kernels/dequant_q4_0_f16_blk128_abl_nosign_gaudi2.o kernels/dequant_q4_0_f16_blk128_abl_nostore_gaudi2.o kernels/dequant_q4_0_f16_blk128_abl_storeonly_gaudi2.o"
for f in $REQ_FILES; do
    [ -f "$TREE/$f" ] || die "build tree $TREE lacks $f"
done
[ -f "$TREE/h1477q4abl_rev.txt" ] || [ -f "$TREE/build_rev.txt" ] || die "build tree $TREE lacks a rev file"
REV_RAW="$(head -n 1 "$TREE/h1477q4abl_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV_RAW" ] || REV_RAW="$(head -n 1 "$TREE/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV_RAW" ] || die "build tree $TREE rev file is blank"
if [ -n "${H1477Q4ABL_WANT_REV:-}" ]; then
    case "$REV_RAW" in
        "$H1477Q4ABL_WANT_REV"*) ;;
        *) die "build tree $TREE rev='$REV_RAW' is not $H1477Q4ABL_WANT_REV" ;;
    esac
fi
REV="$(printf '%s' "$REV_RAW" | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV=unknown
for _s in dequant_q4_0_f16_blk128 GAUDI_DQ4B_KERNEL GAUDI_DQ4B_NOREF GAUDI_DQ4B_N "DQ4B REGIME" "DQ4B TIME"; do
    c=$(grep -ao "$_s" "$TREE/gaudi-bringup" 2>/dev/null | wc -l | tr -d ' \r\n')
    [ "${c:-0}" -gt 0 ] || die "$TREE/gaudi-bringup lacks '$_s' -- wrong binary"
done

mkdir -p "$OUT" || die "cannot create $OUT"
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
                if [ "$waited" -ge "$LOCK_WAIT_S" ]; then
                    say "STOP: /tmp/gaudi_card.lock held ${LOCK_WAIT_S}s; not stealing the card"
                    return 1
                fi
                say "WAIT: /tmp/gaudi_card.lock held; polling (waited ${waited}s, limit ${LOCK_WAIT_S}s, poll ${LOCK_POLL_S}s)"
                sleep "$LOCK_POLL_S"; waited=$((waited + LOCK_POLL_S)) ;;
            *)
                if [ "$waited" -ge "$LOCK_WAIT_S" ]; then
                    say "STOP: ssh/lock probe failed after ${waited}s"
                    return 1
                fi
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
upload_probe() {
    sshqn "mkdir -p $_remote_logs" >/dev/null 2>&1 || return 1
    sshq "cat > $_remote_logs/h1477q4abl_probe.sh" < "$PROBE_LOCAL" || return 1
    local lm rm
    lm=$(md5sum "$PROBE_LOCAL" | awk '{print $1}')
    rm=$(sshqn "md5sum $_remote_logs/h1477q4abl_probe.sh" 2>/dev/null | awk '{print $1}' | tr -d '\r' | tail -1)
    [ "$lm" = "$rm" ] || { say "STOP: probe upload md5 mismatch local=$lm remote=$rm"; return 1; }
    return 0
}

local_md5_list() {
    ( cd "$TREE" && md5sum $MD5_FILES 2>/dev/null \
        | awk '{print $1}' | tr '\n' ' ' | sed 's/ *$//' )
}
raw_md5_list() {
    grep -a '^binary_md5:' "$1" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -15 \
        | tr '\n' ' ' | sed 's/ *$//'
}
local_luts_md5() {
    ( cd "$TREE" && md5sum kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin 2>/dev/null \
        | awk '{print $1}' | tr '\n' ' ' | sed 's/ *$//' )
}
raw_luts_md5() {
    grep -a '^luts_md5:' "$1" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -2 \
        | tr '\n' ' ' | sed 's/ *$//'
}
prof_grep() {
    awk '/^--- SUMMARY /{exit} {print}' "$1" 2>/dev/null | grep -aE "$2" 2>/dev/null || true
}
prof_count() {
    awk -v pat="$2" '/^--- SUMMARY /{exit} substr($0,1,length(pat))==pat {n++} END{print n+0}' "$1" 2>/dev/null
}

# Sync the new tree once and verify runtime files + object md5s inside the
# container after the sync (the probe's preflight mode prints PREFLIGHT_MD5).
preflight_sync() {
    say "PREFLIGHT sync+verify tree=$TREE via run_device (container preflight)"
    sshqn "rm -f $_remote_dir/.sync_hash" >/dev/null 2>&1 || true
    local out="$OUT/preflight.log" rc=0
    timeout 900 bash docker-gaudi/run_device.sh --host "$HOST" --sync-check --build-dir "$TREE" -- \
        env H1477Q4ABL_PREFLIGHT=1 bash /mnt/run_logs/h1477q4abl_probe.sh preflight >"$out" 2>&1 || rc=$?
    if ! grep -aq 'PREFLIGHT_OK' "$out" || grep -aq 'PREFLIGHT_FAIL' "$out"; then
        say "STOP: preflight sync/verify failed rc=$rc ($out)"
        return 1
    fi
    local tag rel got want n=0 bad=0
    while read -r tag rel got; do
        [ "$tag" = PREFLIGHT_MD5 ] || continue
        [ -n "$rel" ] && [ -n "$got" ] || continue
        want="$(md5_of "$TREE/$rel")"
        n=$((n + 1))
        if [ -z "$want" ] || [ "$want" != "$got" ]; then
            say "PREFLIGHT_MD5 mismatch $rel local=${want:-missing} remote=${got:-missing}"
            bad=$((bad + 1))
        fi
    done < <(grep -a '^PREFLIGHT_MD5 ' "$out" | tr -d '\r')
    if [ "$bad" != 0 ] || [ "$n" -ne "$WANT_PREFLIGHT_N" ]; then
        say "STOP: preflight runtime/object md5 gate failed (checked=$n bad=$bad, want $WANT_PREFLIGHT_N files) ($out)"
        return 1
    fi
    say "PREFLIGHT OK: $n runtime/object files verified after sync, md5 == local ($out)"
    return 0
}

arm_parse() {
    local arm="$1" body n k shape
    ABODY=""; AN=""; AK=""; ASHAPE=""
    case "$arm" in *x*) ;; *) return 1 ;; esac
    body="${arm%%_*}"
    shape="${arm#*_}"
    n="${shape%x*}"
    k="${shape#*x}"
    case "$n" in ''|*[!0-9]*) return 1 ;; esac
    case "$k" in ''|*[!0-9]*) return 1 ;; esac
    case "$body" in full|nostore|nodecode|noconvert|nomath|nomul|nosign|loadonly|storeonly) ;; *) return 1 ;; esac
    ABODY="$body"; AN="$n"; AK="$k"; ASHAPE="${n}x${k}"
    return 0
}

log_name() { echo "$1.${REV}.log"; }
clog_name() { echo "console_$1.${REV}.log"; }
rec_path() { echo "$OUT/record_$1.txt"; }

arm_gate() { # <arm> <raw> <clog>; prints reason on fail; 0 pass / 1 fail
    local arm=$1 raw=$2 clog=$3
    arm_parse "$arm" || { echo "bad arm name '$arm'"; return 1; }
    [ -s "$raw" ] || { echo "raw log missing/empty: $raw"; return 1; }
    local endline
    endline=$(grep -a "^--- END $arm rc=" "$raw" 2>/dev/null | tail -1 | tr -d '\r')
    [ -n "$endline" ] || { echo "no '--- END $arm rc=' line"; return 1; }
    case "$endline" in *rc=0*) ;; *) echo "arm END nonzero: $endline"; return 1 ;; esac
    if grep -aq '^\[DQ4B FAIL\]' "$raw"; then echo "[DQ4B FAIL] present"; return 1; fi
    if grep -aq 'MOCK launcher' "$raw"; then echo "MOCK launcher in raw log"; return 1; fi
    if [ -f "$clog" ] && grep -aq 'MOCK launcher' "$clog"; then echo "MOCK launcher in console log"; return 1; fi
    if grep -aqE "$FAULT_RE" "$raw" 2>/dev/null || { [ -f "$clog" ] && grep -aqE "$FAULT_RE" "$clog" 2>/dev/null; }; then
        echo "hard fault line in raw/console log"; return 1
    fi
    grep -aq '^  gate: PASS' "$raw" || { echo "probe gate line is not PASS"; return 1; }
    local kernel="dequant_q4_0_f16_blk128_abl_${ABODY}"
    local want_md5 local_md5
    want_md5="$(md5_of "$TREE/kernels/${kernel}_gaudi2.o")"
    [ -n "$want_md5" ] || { echo "local object missing for $kernel"; return 1; }
    grep -aq "^kernel_dequant: ${kernel}$" "$raw" || { echo "kernel_dequant header != '$kernel'"; return 1; }
    grep -aq "^\[DQ4B KERNEL\] ${kernel}$" "$raw" || { echo "[DQ4B KERNEL] != '$kernel'"; return 1; }
    local nover exp_verify
    if [ "$ABODY" = full ]; then nover=0; exp_verify=1; else nover=1; exp_verify=0; fi
    grep -aqE "^\[DQ4B REGIME\].*kernel_dequant=${kernel}( |$)" "$raw" || { echo "[DQ4B REGIME] kernel_dequant != '$kernel'"; return 1; }
    grep -aqE "^\[DQ4B REGIME\].*noverify=${nover}( |$)" "$raw" || { echo "[DQ4B REGIME] noverify != '$nover'"; return 1; }
    grep -aqE "^\[DQ4B REGIME\].*batch_forced=1 batch_wait=words submit=legacy parts_hint=24" "$raw" || { echo "[DQ4B REGIME] batch/parts != forced batch=1 parts=24"; return 1; }
    local md5log exp_log dq_sum dq_local
    md5log=$(grep -a '^kernel_object_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
    [ "$md5log" = "$want_md5" ] || { echo "header kernel_object_md5 '$md5log' != local '$want_md5'"; return 1; }
    exp_log=$(grep -a '^expect_kernel_object_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
    [ "$exp_log" = "$want_md5" ] || { echo "header expect_kernel_object_md5 '$exp_log' != local '$want_md5'"; return 1; }
    dq_sum=$(grep -a 'dequant_md5 actual=' "$raw" 2>/dev/null | head -1 | sed -n 's/.*actual=\([0-9a-f]*\) expect=\([0-9a-f]*\) match=\([01]\).*/\1 \2 \3/p')
    [ "$dq_sum" = "$want_md5 $want_md5 1" ] || { echo "probe dequant_md5 line '$dq_sum' != '$want_md5 $want_md5 1'"; return 1; }
    dq_local="$(md5_of "$TREE/kernels/${kernel}_gaudi2.o")"
    [ "$dq_local" = "$want_md5" ] || { echo "local tree object md5 '$dq_local' != '$want_md5'"; return 1; }
    local lm rm ll rl
    lm="$(local_md5_list)"; rm="$(raw_md5_list "$raw")"
    [ -n "$lm" ] && [ "$lm" = "$rm" ] || { echo "binary md5 mismatch (local '$lm' remote '$rm')"; return 1; }
    ll="$(local_luts_md5)"; rl="$(raw_luts_md5 "$raw")"
    [ -n "$ll" ] && [ "$ll" = "$rl" ] || { echo "luts md5 mismatch (local '$ll' remote '$rl')"; return 1; }
    local ntime nperf nreg npass ntimonly nverpass nverfail nverskip nverall ndq shapok
    ntime=$(prof_count "$raw" '[DQ4B TIME]')
    nperf=$(prof_count "$raw" '[DQ4B PERF]')
    nreg=$(prof_count "$raw" '[DQ4B REGIME]')
    npass=$(grep -ac '^\[DQ4B PASS\]$' "$raw" 2>/dev/null || true); npass=${npass:-0}
    ntimonly=$(grep -ac '^\[DQ4B TIMING-ONLY\]$' "$raw" 2>/dev/null || true); ntimonly=${ntimonly:-0}
    nverpass=$(prof_grep "$raw" '^\[DQ4B VERIFY\].*result=PASS' | wc -l | tr -d ' ')
    nverfail=$(prof_grep "$raw" '^\[DQ4B VERIFY\].*result=FAIL' | wc -l | tr -d ' ')
    nverskip=$(prof_grep "$raw" '^\[DQ4B VERIFY\].*result=SKIP' | wc -l | tr -d ' ')
    nverall=$(prof_grep "$raw" '^\[DQ4B VERIFY\]' | wc -l | tr -d ' ')
    ndq=0
    if [ "$ABODY" = full ]; then
        ndq=$(prof_grep "$raw" '^\[DQ4B VERIFY\].*check=dequant result=PASS.*mismatches=0 slack_bad=0' | wc -l | tr -d ' ')
    else
        ndq=$(prof_grep "$raw" '^\[DQ4B VERIFY\].*check=dequant result=SKIP noverify=1' | wc -l | tr -d ' ')
    fi
    shapok=0
    if [ "$ABODY" = full ]; then
        grep -aqE "^\[DQ4B TIME\] shape=${ASHAPE} N=${AN} K=${AK} rows=${AN} .*verify=run ok=1$" "$raw" && shapok=1
    else
        grep -aqE "^\[DQ4B TIME\] shape=${ASHAPE} N=${AN} K=${AK} rows=${AN} .*verify=skip ok=1$" "$raw" && shapok=1
    fi
    [ "$ntime" -eq 1 ] || { echo "timing lines=$ntime (want 1)"; return 1; }
    [ "$nperf" -eq 1 ] || { echo "PERF lines=$nperf (want 1)"; return 1; }
    [ "$nreg" -eq 1 ] || { echo "REGIME lines=$nreg (want 1)"; return 1; }
    [ "$shapok" -eq 1 ] || { echo "no [DQ4B TIME] line for ${ASHAPE} with the expected verify mode"; return 1; }
    if [ "$ABODY" = full ]; then
        [ "$npass" -eq 1 ] || { echo "[DQ4B PASS] lines=$npass (want 1)"; return 1; }
        [ "$ntimonly" -eq 0 ] || { echo "[DQ4B TIMING-ONLY] lines=$ntimonly (want 0)"; return 1; }
        [ "$nverpass" -eq 1 ] || { echo "verify PASS=$nverpass (want 1)"; return 1; }
        [ "$nverskip" -eq 0 ] || { echo "verify SKIP=$nverskip (want 0)"; return 1; }
    else
        [ "$npass" -eq 0 ] || { echo "[DQ4B PASS] lines=$npass (want 0)"; return 1; }
        [ "$ntimonly" -eq 1 ] || { echo "[DQ4B TIMING-ONLY] lines=$ntimonly (want 1)"; return 1; }
        [ "$nverpass" -eq 0 ] || { echo "verify PASS=$nverpass (want 0)"; return 1; }
        [ "$nverskip" -eq 1 ] || { echo "verify SKIP=$nverskip (want 1)"; return 1; }
    fi
    [ "$nverfail" -eq 0 ] || { echo "verify FAIL=$nverfail"; return 1; }
    [ "$nverall" -eq 1 ] || { echo "verify lines=$nverall (want 1)"; return 1; }
    [ "$ndq" -eq 1 ] || { echo "check=dequant gate lines=$ndq (want 1)"; return 1; }
    return 0
}

write_record() { # <arm> <rc> <r0> <r1> <elapsed> <raw> <clog> <gate_rc>
    local arm=$1 rc=$2 r0=$3 r1=$4 elapsed=$5 raw=$6 clog=$7 gate_rc=$8
    arm_parse "$arm"
    local rec kernel want_md5 ntime nperf nreg npass ntimonly nverpass nverfail nverskip ndq lm rm ll rl md5log dq_act fl=0 fs=""
    rec="$(rec_path "$arm")"
    kernel="dequant_q4_0_f16_blk128_abl_${ABODY}"
    want_md5="$(md5_of "$TREE/kernels/${kernel}_gaudi2.o")"
    ntime=$(prof_count "$raw" '[DQ4B TIME]')
    nperf=$(prof_count "$raw" '[DQ4B PERF]')
    nreg=$(prof_count "$raw" '[DQ4B REGIME]')
    npass=$(grep -ac '^\[DQ4B PASS\]$' "$raw" 2>/dev/null || true); npass=${npass:-0}
    ntimonly=$(grep -ac '^\[DQ4B TIMING-ONLY\]$' "$raw" 2>/dev/null || true); ntimonly=${ntimonly:-0}
    nverpass=$(prof_grep "$raw" '^\[DQ4B VERIFY\].*result=PASS' | wc -l | tr -d ' ')
    nverfail=$(prof_grep "$raw" '^\[DQ4B VERIFY\].*result=FAIL' | wc -l | tr -d ' ')
    nverskip=$(prof_grep "$raw" '^\[DQ4B VERIFY\].*result=SKIP' | wc -l | tr -d ' ')
    ndq=$(prof_grep "$raw" '^\[DQ4B VERIFY\].*check=dequant.*result=PASS' | wc -l | tr -d ' ')
    lm="$(local_md5_list)"; rm="$(raw_md5_list "$raw")"
    ll="$(local_luts_md5)"; rl="$(raw_luts_md5 "$raw")"
    md5log=$(grep -a '^kernel_object_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
    dq_act=$(grep -a 'dequant_md5 actual=' "$raw" 2>/dev/null | head -1 | sed -n 's/.*actual=\([0-9a-f]*\).*/\1/p')
    if [ -f "$raw" ]; then
        fl=$(grep -acE "$FAULT_RE" "$raw" 2>/dev/null || true); fl=${fl:-0}
        fs=$(grep -aE "$FAULT_RE" "$raw" 2>/dev/null | head -2 | cut -c1-240 | tr '\n' '|')
    fi
    if [ -f "$clog" ]; then
        local _f2
        _f2=$(grep -acE "$FAULT_RE" "$clog" 2>/dev/null || true); fl=$((fl + ${_f2:-0}))
        fs="$fs$(grep -aE "$FAULT_RE" "$clog" 2>/dev/null | head -2 | cut -c1-240 | tr '\n' '|')"
    fi
    fs="${fs%|}"
    {
        echo "arm=$arm"
        echo "body=$ABODY"
        echo "shape=$ASHAPE"
        echo "kernel=$kernel"
        echo "rc=$rc"
        echo "gate_rc=$gate_rc"
        echo "resets_before=$r0"
        echo "resets_after=$r1"
        echo "elapsed_s=$elapsed"
        echo "fault_lines=$fl"
        echo "fault_sample=$fs"
        echo "binary_md5_local=$lm"
        echo "binary_md5_log=$rm"
        echo "luts_md5_local=$ll"
        echo "luts_md5_log=$rl"
        echo "kernel_object_md5_log=$md5log"
        echo "kernel_object_md5_expected=$want_md5"
        echo "dequant_md5_probe=$dq_act"
        echo "prof_time_lines=$ntime"
        echo "prof_perf_lines=$nperf"
        echo "prof_regime_lines=$nreg"
        echo "pass_marker_lines=$npass"
        echo "timing_only_marker_lines=$ntimonly"
        echo "verify_pass_lines=$nverpass"
        echo "verify_fail_lines=$nverfail"
        echo "verify_skip_lines=$nverskip"
        echo "check_dequant_ok_lines=$ndq"
        echo "raw_log=$raw"
        echo "console_log=$clog"
    } > "$rec"
}
rec_val() {
    local rec
    rec="$(rec_path "$1")"
    if [ -f "$rec" ]; then
        sed -n "s/^$2=//p" "$rec" | head -1 | tr -d '\r'
    fi
}

run_one() {
    local arm=$1
    arm_parse "$arm" || { say "STOP: bad arm '$arm'"; return 2; }
    local body=$ABODY n=$AN k=$AK kernel="dequant_q4_0_f16_blk128_abl_${ABODY}"
    local raw="$OUT/$(log_name "$arm")"
    local clog="$OUT/$(clog_name "$arm")"
    local rec
    rec="$(rec_path "$arm")"
    if [ "$FORCE_ONE" != 1 ] && [ -f "$rec" ] && [ -f "$raw" ] && [ -f "$clog" ]; then
        if arm_gate "$arm" "$raw" "$clog" >/dev/null 2>&1; then
            say "SKIP  $arm (already PASS: $raw)"
            return 0
        fi
    fi
    local cur_md5
    cur_md5="$(md5_of "$TREE/kernels/${kernel}_gaudi2.o")"
    if [ -z "$cur_md5" ]; then
        say "STOP  $arm: local object missing kernels/${kernel}_gaudi2.o"
        return 8
    fi
    drop_page_cache
    local r0 r1 rc=0 t0 elapsed fault=0
    r0=$(reset_count)
    t0=$(date +%s)
    say "ARM_START $arm body=$body N=$n K=$k kernel=$kernel object_md5=$cur_md5 resets_before=${r0:-?}"
    local env_args=("H1477Q4ABL_EXPECT_MD5=$cur_md5")
    [ -n "${H1477Q4ABL_RUNS:-}" ] && env_args+=("H1477Q4ABL_RUNS=$H1477Q4ABL_RUNS")
    [ -n "${H1477Q4ABL_WARMUP:-}" ] && env_args+=("H1477Q4ABL_WARMUP=$H1477Q4ABL_WARMUP")
    timeout "$TIMEOUT_S" bash docker-gaudi/run_device.sh --host "$HOST" --sync-check --build-dir "$TREE" -- \
        env "${env_args[@]}" bash /mnt/run_logs/h1477q4abl_probe.sh "$body" "$n" "$k" >"$clog" 2>&1 || rc=$?
    elapsed=$(( $(date +%s) - t0 ))
    r1=$(reset_count)
    grep -aqE "$FAULT_RE" "$clog" 2>/dev/null && fault=1
    local gate_rc=0 why=""
    if [ -s "$raw" ]; then
        if ! why=$(arm_gate "$arm" "$raw" "$clog"); then gate_rc=1; fi
    else
        gate_rc=7; why="raw log missing/empty: $raw"
    fi
    write_record "$arm" "$rc" "$r0" "$r1" "$elapsed" "$raw" "$clog" "$gate_rc"
    grep -aqE "$FAULT_RE" "$raw" 2>/dev/null && fault=1
    say "ARM_END $arm rc=$rc elapsed_s=$elapsed resets=${r0:-?}->${r1:-?} fault=$fault gate_rc=$gate_rc raw=$raw"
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
    if [ "$gate_rc" = 0 ]; then
        say "PASS  $arm kernel=$kernel md5=$(rec_val "$arm" kernel_object_md5_log) verify_pass=$(rec_val "$arm" verify_pass_lines) skip=$(rec_val "$arm" verify_skip_lines) time_lines=$(rec_val "$arm" prof_time_lines)"
        return 0
    fi
    say "STOP  $arm: gate FAIL: $why"
    return 1
}

summarize() {
    local sfile="$OUT/summary.txt"
    : > "$sfile"
    emit_s() { printf '%s\n' "$*" >> "$sfile"; printf '%s\n' "$*"; }
    emit_s "=== h1477q4abl summary $(date -u +%FT%TZ) rev=$REV tree=$TREE ==="
    emit_s "plan: 9 bodies x (2048,4096,17408) at K=5120, HBM dequant alone, 20 runs / 5 warmup (batch-on rung, launch+flush+synchronize)"
    emit_s "verify: only body=full runs the host-reference checks; other bodies use GAUDI_DQ4B_NOREF=1 (timing-only)"
    emit_s "bytes: read = N*K*(8*reads_q + reads_d)/16 (q = N*K/2, d = N*K/16) when the body reads; storeonly reads nothing, nomath's w_d scale loads are DCE'd, nostore/loadonly write nothing (sink store unreachable); write = 2*N*K if the body stores"

    local tsv="$OUT/.abl_rows.$$"
    : > "$tsv"
    local pe b n k a raw rq rd wrf vexp
    for pe in "${PLAN[@]}"; do
        IFS=':' read -r b n k <<<"$pe"
        a="$(arm_of "$b" "$n" "$k")"
        raw="$OUT/$(log_name "$a")"
        [ -s "$raw" ] || continue
        case "$b" in
            storeonly) rq=0; rd=0; wrf=1 ;;
            nomath)    rq=1; rd=0; wrf=1 ;;
            nostore)   rq=1; rd=1; wrf=0 ;;
            loadonly)  rq=1; rd=1; wrf=0 ;;
            *)         rq=1; rd=1; wrf=1 ;;
        esac
        if [ "$b" = full ]; then vexp=run; else vexp=skip; fi
        awk -v body="$b" -v rq="$rq" -v rd="$rd" -v wrf="$wrf" -v arm="$a" -v vexp="$vexp" '
            /^--- SUMMARY /{exit}
            /^\[DQ4B TIME\]/ {
                delete v
                for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
                N = v["N"] + 0; K = v["K"] + 0; med = v["median"] + 0
                rdb = rq * N * K * 8.0 / 16.0 + rd * N * K / 16.0; wrb = wrf * 2.0 * N * K
                rg = med > 0 ? rdb / med / 1000.0 : 0
                wg = med > 0 ? wrb / med / 1000.0 : 0
                ag = med > 0 ? (rdb + wrb) / med / 1000.0 : 0
                printf "%s|%s|%s|%s|%s|%s|%.0f|%.0f|%.2f|%.2f|%.2f|%s\n",
                    body, v["shape"], arm, v["median"], v["min"], v["max"], rdb, wrb, rg, wg, ag, vexp
            }' "$raw" >> "$tsv"
    done

    emit_s ""
    emit_s "table 1 -- body x shape (median/min/max us per run; effective bytes the body moves; rates over median):"
    emit_s "  body | shape | arm | median_us | min_us | max_us | read_bytes | write_bytes | read_gbs | write_gbs | agg_gbs | verify"
    awk -F'|' '{printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s\n",$1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12}' "$tsv" | tee -a "$sfile" >/dev/null
    awk -F'|' '{printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s\n",$1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12}' "$tsv"

    emit_s ""
    emit_s "table 2 -- full minus each ablation (median us; removals are NOT additive: every body is a separate recompile and some removals change the compiler's layout/addressing; e.g. nostore/loadonly drop the output address setup, nomath drops the w_d loads):"
    emit_s "  shape | ablation | full_us | ablation_us | full_minus_ablation_us | ablation_gbs | full_gbs | pct_of_full_us"
    awk -F'|' '
        {
            k = $2 "|" $1
            med[k] = $4 + 0; ag[k] = $11 + 0
            if (!(($2) in seen)) { seen[$2] = 1; ord[++n] = $2 }
        }
        END {
            nb = split("nostore nodecode noconvert nomath nomul nosign loadonly storeonly", bl, " ")
            for (i = 1; i <= n; i++) {
                sh = ord[i]; fullk = sh "|full"
                if (!(fullk in med)) continue
                for (j = 1; j <= nb; j++) {
                    b = bl[j]; k = sh "|" b
                    if (!(k in med)) continue
                    d = med[fullk] - med[k]
                    p = med[fullk] > 0 ? d / med[fullk] * 100.0 : 0.0
                    printf "  %s | %s | %.3f | %.3f | %+.3f | %.2f | %.2f | %+.2f%%\n",
                        sh, b, med[fullk], med[k], d, ag[k], ag[fullk], p
                }
            }
        }' "$tsv" | tee -a "$sfile" >/dev/null
    awk -F'|' '
        {
            k = $2 "|" $1
            med[k] = $4 + 0; ag[k] = $11 + 0
            if (!(($2) in seen)) { seen[$2] = 1; ord[++n] = $2 }
        }
        END {
            nb = split("nostore nodecode noconvert nomath nomul nosign loadonly storeonly", bl, " ")
            for (i = 1; i <= n; i++) {
                sh = ord[i]; fullk = sh "|full"
                if (!(fullk in med)) continue
                for (j = 1; j <= nb; j++) {
                    b = bl[j]; k = sh "|" b
                    if (!(k in med)) continue
                    d = med[fullk] - med[k]
                    p = med[fullk] > 0 ? d / med[fullk] * 100.0 : 0.0
                    printf "  %s | %s | %.3f | %.3f | %+.3f | %.2f | %.2f | %+.2f%%\n",
                        sh, b, med[fullk], med[k], d, ag[k], ag[fullk], p
                }
            }
        }' "$tsv"

    emit_s ""
    emit_s "table 3 -- read/write rooflines (median us; rates over the bytes each body moves):"
    emit_s "  body | shape | arm | median_us | read_bytes | write_bytes | read_gbs | write_gbs | agg_gbs"
    for pe in "${PLAN[@]}"; do
        IFS=':' read -r b n k <<<"$pe"
        case "$b" in loadonly|storeonly|full) ;; *) continue ;; esac
        a="$(arm_of "$b" "$n" "$k")"
        awk -F'|' -v body="$b" -v sh="${n}x${k}" -v arm="$a" '
            $1==body && $2==sh && $3==arm {
                printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s\n", $1,$2,$3,$4,$7,$8,$9,$10,$11
            }' "$tsv" | tee -a "$sfile" >/dev/null
        awk -F'|' -v body="$b" -v sh="${n}x${k}" -v arm="$a" '
            $1==body && $2==sh && $3==arm {
                printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s\n", $1,$2,$3,$4,$7,$8,$9,$10,$11
            }' "$tsv"
    done

    emit_s ""
    emit_s "object md5 per arm (header line from the raw log; expected = local tree object):"
    emit_s "  arm | body | kernel | md5_log | md5_expected | match | verify"
    for pe in "${PLAN[@]}"; do
        IFS=':' read -r b n k <<<"$pe"
        a="$(arm_of "$b" "$n" "$k")"
        raw="$OUT/$(log_name "$a")"
        if [ -s "$raw" ]; then
            local kmd kexp vexp2 match_k
            kmd=$(grep -a '^kernel_object_md5:' "$raw" | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
            kexp=$(md5_of "$TREE/kernels/dequant_q4_0_f16_blk128_abl_${b}_gaudi2.o")
            if [ "$b" = full ]; then vexp2=run; else vexp2=skip; fi
            if [ -n "$kmd" ] && [ "$kmd" = "$kexp" ]; then match_k=1; else match_k=0; fi
            emit_s "  $a | $b | dequant_q4_0_f16_blk128_abl_${b} | ${kmd:-missing} | ${kexp:-missing} | $match_k | $vexp2"
        else
            emit_s "  $a | $b | dequant_q4_0_f16_blk128_abl_${b} | NOT RUN | - | - | $([ "$b" = full ] && echo run || echo skip)"
        fi
    done

    emit_s ""
    emit_s "Per-arm counts and resets (gate_rc=0 PASS):"
    local first_b="" last_a="" anomalies="" rb ra rec
    for pe in "${PLAN[@]}"; do
        IFS=':' read -r b n k <<<"$pe"
        a="$(arm_of "$b" "$n" "$k")"
        rec="$(rec_path "$a")"
        if [ -f "$rec" ]; then
            rb=$(rec_val "$a" resets_before); ra=$(rec_val "$a" resets_after)
            [ -n "$first_b" ] || first_b="$rb"
            last_a="$ra"
            emit_s "  $a: gate_rc=$(rec_val "$a" gate_rc) rc=$(rec_val "$a" rc) resets=${rb:-?}->${ra:-?} elapsed_s=$(rec_val "$a" elapsed_s) time$(rec_val "$a" prof_time_lines) verify_pass$(rec_val "$a" verify_pass_lines) skip$(rec_val "$a" verify_skip_lines) kernel_md5=$(rec_val "$a" kernel_object_md5_log) raw=$OUT/$(log_name "$a")"
            if [ -z "$rb" ] || [ -z "$ra" ] || [ "$rb" != "$ra" ]; then
                anomalies="$anomalies $a(${rb:-?}->${ra:-?})"
            fi
        else
            emit_s "  $a: NOT RUN (no record)"
        fi
    done
    emit_s "RESETS: first_before=${first_b:-?} last_after=${last_a:-?} anomalies=${anomalies:-none}"
    emit_s "summary written: $sfile"
    rm -f "$tsv"
}

if [ "$STAGE" = summary ]; then
    summarize
    exit 0
fi

# The lane does not swap kernel objects: the nine ablation ELFs live in the
# tree beside the shipped product object; every arm is selected by name.
on_exit() { lock_release; }
trap 'on_exit' EXIT
trap 'on_exit; exit 130' INT TERM

lock_acquire || exit 5
why=$(card_busy)
if [ -n "$why" ]; then say "STOP: card not idle ($why)"; lock_release; exit 3; fi
resolve_remote || { lock_release; exit 1; }
upload_probe || { lock_release; exit 1; }
preflight_sync || { lock_release; exit 1; }
say "START plan=$STAGE tree=$TREE rev=$REV arms=$([ "$STAGE" = one ] && echo 1 || echo "${#PLAN[@]}") resets_before=$(reset_count)"
say "PLAN ${PLAN[*]}"

FAIL_CODE=0
if [ "$STAGE" = one ]; then
    run_one "$ONE_ARM" || FAIL_CODE=$?
else
    for pe in "${PLAN[@]}"; do
        IFS=':' read -r b n k <<<"$pe"
        a="$(arm_of "$b" "$n" "$k")"
        run_one "$a" || { FAIL_CODE=$?; break; }
    done
fi
summarize || true
if [ "$FAIL_CODE" != 0 ]; then
    say "PLAN_STOP plan=$STAGE code=$FAIL_CODE resets_after=$(reset_count) summary=$OUT/summary.txt"
    lock_release
    exit "$FAIL_CODE"
fi
say "PLAN_DONE plan=$STAGE resets_after=$(reset_count) summary=$OUT/summary.txt"
lock_release
lock_state=$(sshqn 'if [ -e /tmp/gaudi_card.lock ]; then echo held; else echo free; fi' 2>/dev/null | tr -d '\r' | tail -1)
say "LOCK_STATE ${lock_state:-unknown}"
exit 0
