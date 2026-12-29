#!/bin/bash
# h1477mac_launch.sh -- dev-box launcher for the h1477 Q8_0 dequant
# MAC-permutation prototype (gaudi-bringup q8_strip_profile; tree
# build_gaudi_h1477_mac).
#
# Plan (12 device processes; one fresh gaudi-bringup process per arm):
#   HBM dequant arm (GAUDI_PROF_ARMS=dequant, K=5120, n_tok=2):
#     body full  = dequant_q8_0_f16_abl_full (product control), verify ON
#     body r1    = dequant_q8_0_f16_macperm_r1 (bit-exact),      verify ON
#     body r2v   = dequant_q8_0_f16_macperm_r2, verify ON: the rung's
#                  bit-exact dequant check is expected to FAIL with the
#                  sign-of-zero mismatches and abort before timing
#     body r2t   = dequant_q8_0_f16_macperm_r2, GAUDI_PROF_NOVERIFY=1 timing
#                  companion (r2 verify fails before the timing block)
#     x N = 2048, 4096, 17408  -> 4 x 3 = 12 arms.
#   Each arm selects its ELF with GAUDI_PROF_DQ_KERNEL=<kernel>.
#
# Lock: /tmp/gaudi_card.lock on the card host, taken with mkdir before the
# first run and released with rmdir in a trap on every exit path; never removes
# a lock it did not create. Polls every H1477MAC_LOCK_POLL_S (60 s) up to
# H1477MAC_LOCK_WAIT_S (10800 s = 3 h); all ssh calls inside loops use ssh -n.
#
# Preflight: after uploading the probe, the tree is synced once through
# run_device.sh (docker-gaudi/h1477mac_probe.sh preflight inside the container);
# the probe lists md5s of the runtime files (libscal.so, libhl_logger.so, the
# two LUT bins, gaudi-bringup, libggml-gaudi.so, the product/control/MAC ELFs
# and cast_f32_to_f16) and the launcher requires every one to equal the local
# tree's md5 before any arm runs.
#
# Object md5 gate: every arm's expected md5 is the local tree's
# kernels/<kernel>_gaudi2.o; it is passed to the probe as
# H1477MAC_EXPECT_MD5 and checked in the raw log header (before), the post-run
# summary line (after), the local tree, and the binary_md5/luts_md5 header.
#
# Exit codes: 0 complete, 1 arm failed / gate FAIL, 2 usage, 3 card busy,
# 4 card reset / reset count unreadable, 5 lock not acquired, 6 hard fault,
# 7 raw log missing.
#
# Env: H1477MAC_HOST (chraac@192.168.1.115), H1477MAC_TREE
# (build_gaudi_h1477_mac), H1477MAC_WANT_REV (optional prefix check),
# H1477MAC_LOCK_WAIT_S (10800), H1477MAC_LOCK_POLL_S (60),
# H1477MAC_TIMEOUT_S (1800), H1477MAC_NO_SKIP (0),
# H1477MAC_RUNS / H1477MAC_WARMUP (forwarded to the probe; defaults 20 / 5).
#
# usage: bash docker-gaudi/h1477mac_launch.sh <list|all|one <arm>|summary>
#        bash docker-gaudi/h1477mac_launch.sh <sram|sram-one <arm>|sram-summary>
set -u
cd "$(dirname "$0")/.." || exit 1

HOST="${H1477MAC_HOST:-chraac@192.168.1.115}"
TREE_ARG="${H1477MAC_TREE:-build_gaudi_h1477_mac}"
OUT_ROOT=run_logs/gaudi/device
STAGE_ARG="${1:-}"
STAGE=""
MODE=hbm
case "$STAGE_ARG" in
    list|all|one|summary) STAGE="$STAGE_ARG" ;;
    sram) STAGE=all; MODE=sram ;;
    sram-one) STAGE=one; MODE=sram ;;
    sram-summary) STAGE=summary; MODE=sram ;;
    *) STAGE="$STAGE_ARG" ;;
esac
if [ "$MODE" = sram ]; then
    OUT="$OUT_ROOT/h1477mac_sram"
    REMOTE_OUT="/mnt/run_logs/gaudi/h1477mac_sram"
else
    OUT="$OUT_ROOT/h1477mac"
    REMOTE_OUT=""
fi
LOG="$OUT/launch.log"
PROBE_LOCAL="docker-gaudi/h1477mac_probe.sh"
LOCK_WAIT_S="${H1477MAC_LOCK_WAIT_S:-10800}"
LOCK_POLL_S="${H1477MAC_LOCK_POLL_S:-60}"
TIMEOUT_S="${H1477MAC_TIMEOUT_S:-1800}"

K=5120
BODIES=(full r1 r2v r2t)
NS=(2048 4096 17408)
SRAM_BODIES=(full r1 r2t)
SRAM_NS=(2048 4096)
MD5_FILES="gaudi-bringup libggml-gaudi.so libscal.so libhl_logger.so kernels/dequant_q8_0_f16_gaudi2.o kernels/cast_f32_to_f16_gaudi2.o kernels/dequant_q8_0_f16_abl_full_gaudi2.o kernels/dequant_q8_0_f16_macperm_r1_gaudi2.o kernels/dequant_q8_0_f16_macperm_r2_gaudi2.o"
PREFLIGHT_WANT=11

arm_of() { echo "${1}_${2}x${3}_${4}"; }
build_plan() {
    PLAN=()
    local b n
    if [ "$MODE" = sram ]; then
        for b in "${SRAM_BODIES[@]}"; do
            for n in "${SRAM_NS[@]}"; do PLAN+=("${b}:${n}:${K}:sram"); done
        done
        for b in "${SRAM_BODIES[@]}"; do
            for n in "${SRAM_NS[@]}"; do PLAN+=("${b}:${n}:${K}:hbm"); done
        done
    else
        for b in "${BODIES[@]}"; do
            for n in "${NS[@]}"; do PLAN+=("${b}:${n}:${K}:hbm"); done
        done
    fi
}
build_plan

kernel_for() {
    case "$1" in
        full) echo "dequant_q8_0_f16_abl_full" ;;
        r1)   echo "dequant_q8_0_f16_macperm_r1" ;;
        r2v|r2t) echo "dequant_q8_0_f16_macperm_r2" ;;
        *) return 1 ;;
    esac
}

FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|Going to reset|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed|DEVICE FAULT'

STAGE="${STAGE}"
FORCE_ONE=0
usage() {
    cat >&2 <<'EOF'
usage: h1477mac_launch.sh <list|all|one <arm>|summary>
       h1477mac_launch.sh <sram|sram-one <arm>|sram-summary>
  list          print the 12-arm HBM plan (body x shape)
  all           run the full 12-arm HBM plan (one fresh process per arm)
  one <arm>     run one HBM arm, e.g. full_2048x5120_hbm or r2v_4096x5120_hbm
  summary       rebuild run_logs/gaudi/device/h1477mac/summary.txt from raw logs
  sram          run the 12-arm SRAM-vs-HBM stage into run_logs/gaudi/device/h1477mac_sram
                (full/r1/r2t at N=2048,4096 on dequant_sram + paired same-run dequant HBM)
  sram-one <arm> run one SRAM-stage arm, e.g. r1_2048x5120_sram
  sram-summary  rebuild run_logs/gaudi/device/h1477mac_sram/summary.txt
EOF
    exit 2
}
print_list() {
    local pe b n k t a
    if [ "$MODE" = sram ]; then
        echo "h1477mac_launch.sh SRAM stage plan (12 arms; one fresh process per arm; tree build_gaudi_h1477_mac):"
    else
        echo "h1477mac_launch.sh plan (12 arms; one fresh process per arm; tree build_gaudi_h1477_mac):"
    fi
    for pe in "${PLAN[@]}"; do
        IFS=':' read -r b n k t <<<"$pe"
        a="$(arm_of "$b" "$n" "$k" "$t")"
        printf "  %-26s body=%-4s N=%-5s K=%s arm=%s verify=%s\n" \
            "$a" "$b" "$n" "$k" "$([ "$t" = sram ] && echo dequant_sram || echo dequant)" \
            "$([ "$b" = r2t ] && echo skip || echo run)"
    done
    echo "logs: $OUT/{<arm>.<rev>.log,record_<arm>.txt,summary.txt}"
    echo "host line per arm: bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 --sync-check --build-dir <tree> -- env H1477MAC_EXPECT_MD5=<md5> bash /mnt/run_logs/h1477mac_probe.sh <body> <N> 5120 <hbm|sram>"
}
case "$STAGE" in
    list) print_list; exit 0 ;;
    all) ;;
    one)
        [ -n "${2:-}" ] || usage
        found=0
        for pe in "${PLAN[@]}"; do
            IFS=':' read -r b n k t <<<"$pe"
            if [ "$(arm_of "$b" "$n" "$k" "$t")" = "$2" ]; then found=1; fi
        done
        [ "$found" = 1 ] || usage
        ONE_ARM="$2"; FORCE_ONE=1 ;;
    summary) ;;
    *) usage ;;
esac
if [ "${H1477MAC_NO_SKIP:-0}" = 1 ]; then FORCE_ONE=1; fi

die() { echo "h1477mac_launch: $*" >&2; exit 1; }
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
REQ_FILES="gaudi-bringup test-backend-ops libggml-gaudi.so libscal.so libhl_logger.so kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin kernels/dequant_q8_0_f16_gaudi2.o kernels/cast_f32_to_f16_gaudi2.o kernels/dequant_q8_0_f16_abl_full_gaudi2.o kernels/dequant_q8_0_f16_macperm_r1_gaudi2.o kernels/dequant_q8_0_f16_macperm_r2_gaudi2.o"
for f in $REQ_FILES; do
    [ -f "$TREE/$f" ] || die "build tree $TREE lacks $f"
done
[ -f "$TREE/h1477mac_rev.txt" ] || [ -f "$TREE/build_rev.txt" ] || die "build tree $TREE lacks a rev file"
REV_RAW="$(head -n 1 "$TREE/h1477mac_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV_RAW" ] || REV_RAW="$(head -n 1 "$TREE/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV_RAW" ] || die "build tree $TREE rev file is blank"
if [ -n "${H1477MAC_WANT_REV:-}" ]; then
    case "$REV_RAW" in
        "$H1477MAC_WANT_REV"*) ;;
        *) die "build tree $TREE rev='$REV_RAW' is not $H1477MAC_WANT_REV" ;;
    esac
fi
REV="$(printf '%s' "$REV_RAW" | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV=unknown
for _s in q8_strip_profile mme_sram GAUDI_PROF_DQ_KERNEL GAUDI_PROF_NOVERIFY; do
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
    sshq "cat > $_remote_logs/h1477mac_probe.sh" < "$PROBE_LOCAL" || return 1
    local lm rm
    lm=$(md5sum "$PROBE_LOCAL" | awk '{print $1}')
    rm=$(sshqn "md5sum $_remote_logs/h1477mac_probe.sh" 2>/dev/null | awk '{print $1}' | tr -d '\r' | tail -1)
    [ "$lm" = "$rm" ] || { say "STOP: probe upload md5 mismatch local=$lm remote=$rm"; return 1; }
    return 0
}

local_md5_list() {
    ( cd "$TREE" && md5sum $MD5_FILES 2>/dev/null \
        | awk '{print $1}' | tr '\n' ' ' | sed 's/ *$//' )
}
raw_md5_list() {
    grep -a '^binary_md5:' "$1" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -9 \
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
prof_grep() { # <raw> <egrep-pattern>
    awk '/^--- SUMMARY /{exit} {print}' "$1" 2>/dev/null | grep -aE "$2" 2>/dev/null || true
}
prof_count() { # <raw> <literal-prefix>
    awk -v pat="$2" '/^--- SUMMARY /{exit} substr($0,1,length(pat))==pat {n++} END{print n+0}' "$1" 2>/dev/null
}

# Sync the new tree once and verify runtime files + object md5s inside the
# container after the sync (the probe's preflight mode prints PREFLIGHT_MD5).
preflight_sync() {
    say "PREFLIGHT sync+verify tree=$TREE via run_device (container preflight)"
    sshqn "rm -f $_remote_dir/.sync_hash" >/dev/null 2>&1 || true
    local out="$OUT/preflight.log" rc=0
    timeout 900 bash docker-gaudi/run_device.sh --host "$HOST" --sync-check --build-dir "$TREE" -- \
        env H1477MAC_PREFLIGHT=1 bash /mnt/run_logs/h1477mac_probe.sh preflight >"$out" 2>&1 || rc=$?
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
    if [ "$bad" != 0 ] || [ "$n" -ne "$PREFLIGHT_WANT" ]; then
        say "STOP: preflight runtime/object md5 gate failed (checked=$n bad=$bad, want $PREFLIGHT_WANT files) ($out)"
        return 1
    fi
    say "PREFLIGHT OK: $n runtime/object files verified after sync, md5 == local ($out)"
    return 0
}

arm_parse() {
    local arm="$1" rest tgt body shape n k
    ABODY=""; AN=""; AK=""; ATGT=""; ASHAPE=""
    case "$arm" in
        *_hbm) tgt=hbm; rest="${arm%_hbm}" ;;
        *_sram) tgt=sram; rest="${arm%_sram}" ;;
        *) return 1 ;;
    esac
    body="${rest%%_*}"
    shape="${rest#*_}"
    case "$shape" in *x*) ;; *) return 1 ;; esac
    n="${shape%x*}"
    k="${shape#*x}"
    case "$n" in ''|*[!0-9]*) return 1 ;; esac
    case "$k" in ''|*[!0-9]*) return 1 ;; esac
    case "$body" in
        full|r1|r2t) ;;
        r2v) [ "$tgt" = hbm ] || return 1 ;;
        *) return 1 ;;
    esac
    ABODY="$body"; AN="$n"; AK="$k"; ATGT="$tgt"; ASHAPE="${n}x${k}"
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
    if grep -aq 'MOCK launcher' "$raw"; then echo "MOCK launcher in raw log"; return 1; fi
    if [ -f "$clog" ] && grep -aq 'MOCK launcher' "$clog"; then echo "MOCK launcher in console log"; return 1; fi
    if grep -aqE "$FAULT_RE" "$raw" 2>/dev/null || { [ -f "$clog" ] && grep -aqE "$FAULT_RE" "$clog" 2>/dev/null; }; then
        echo "hard fault line in raw/console log"; return 1
    fi
    grep -aq '^  gate: PASS' "$raw" || { echo "probe gate line is not PASS"; return 1; }
    local kernel
    kernel="$(kernel_for "$ABODY")" || { echo "bad body '$ABODY'"; return 1; }
    local want_md5 local_md5
    want_md5="$(md5_of "$TREE/kernels/${kernel}_gaudi2.o")"
    [ -n "$want_md5" ] || { echo "local object missing for $kernel"; return 1; }
    grep -aq "^kernel_dequant: ${kernel}$" "$raw" || { echo "kernel_dequant header != '$kernel'"; return 1; }
    grep -aqE "^\[PROF REGIME\].*kernel_dequant=${kernel}( |$)" "$raw" || { echo "[PROF REGIME] kernel_dequant != '$kernel'"; return 1; }
    local vexp exp_ver exp_pass exp_fail exp_time exp_sram
    exp_sram=0
    case "$ABODY:$ATGT" in
        full:hbm|r1:hbm)   vexp=run;  exp_ver=4; exp_pass=4; exp_fail=0; exp_time=1 ;;
        r2v:hbm)           vexp=run;  exp_ver=4; exp_pass=3; exp_fail=1; exp_time=0 ;;
        r2t:hbm)           vexp=skip; exp_ver=0; exp_pass=0; exp_fail=0; exp_time=1 ;;
        full:sram|r1:sram) vexp=run;  exp_ver=7; exp_pass=7; exp_fail=0; exp_time=1; exp_sram=1 ;;
        r2t:sram)          vexp=skip; exp_ver=0; exp_pass=0; exp_fail=0; exp_time=1; exp_sram=1 ;;
        *) echo "unsupported body/target '$ABODY/$ATGT'"; return 1 ;;
    esac
    grep -aqE "^\[PROF DQ\] kernel_dequant=${kernel} verify=${vexp}( |$)" "$raw" || { echo "[PROF DQ] kernel/verify != '$kernel'/'$vexp'"; return 1; }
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

    local ntime nmme nsum nref nsram nverpass nverfail nverall ndqpass ndqfail ndspass nmodefail
    ntime=$(prof_count "$raw" '[PROF TIME]')
    nmme=$(prof_count "$raw" '[PROF MME]')
    nsum=$(prof_count "$raw" '[PROF SUM]')
    nref=$(prof_count "$raw" '[PROF REFUSE]')
    nsram=$(awk '/^--- SUMMARY /{exit} /^\[PROF SRAM\] base=0x[1-9a-fA-F]/{n++} END{print n+0}' "$raw" 2>/dev/null)
    nverpass=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=PASS' | wc -l | tr -d ' ')
    nverfail=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=FAIL' | wc -l | tr -d ' ')
    nverall=$(prof_grep "$raw" '^\[PROF VERIFY\]' | wc -l | tr -d ' ')
    ndqpass=$(prof_grep "$raw" '^\[PROF VERIFY\].*check=dequant result=PASS.*mismatches=0 ' | wc -l | tr -d ' ')
    ndqfail=$(prof_grep "$raw" '^\[PROF VERIFY\].*check=dequant result=FAIL.*mismatches=[1-9]' | wc -l | tr -d ' ')
    ndspass=$(prof_grep "$raw" '^\[PROF VERIFY\].*check=dequant_sram result=PASS.*mismatches=0 hbm_mismatches=0' | wc -l | tr -d ' ')
    nmodefail=$(prof_grep "$raw" '^\[PROF FAIL\].*verify dequant bit-exact mismatch' | wc -l | tr -d ' ')

    [ "$ntime" -eq "$exp_time" ] || { echo "timing lines=$ntime (want $exp_time)"; return 1; }
    [ "$nmme" -eq 0 ] || { echo "MME lines=$nmme (want 0)"; return 1; }
    [ "$nsum" -eq 0 ] || { echo "SUM lines=$nsum (want 0)"; return 1; }
    [ "$nref" -eq 0 ] || { echo "refusals=$nref"; return 1; }
    [ "$nsram" -eq "$exp_sram" ] || { echo "[PROF SRAM] lines=$nsram (want $exp_sram)"; return 1; }
    [ "$nverpass" -eq "$exp_pass" ] || { echo "verify PASS=$nverpass (want $exp_pass)"; return 1; }
    [ "$nverfail" -eq "$exp_fail" ] || { echo "verify FAIL=$nverfail (want $exp_fail)"; return 1; }
    [ "$nverall" -eq "$exp_ver" ] || { echo "verify lines=$nverall (want $exp_ver)"; return 1; }
    case "$ABODY" in
        full|r1)
            case "$endline" in *rc=0*) ;; *) echo "arm END nonzero: $endline"; return 1 ;; esac
            grep -aq '^\[PROF PASS\]' "$raw" || { echo "no [PROF PASS] line"; return 1; }
            if grep -aq '^\[PROF FAIL\]' "$raw"; then echo "[PROF FAIL] present"; return 1; fi
            [ "$ndqpass" -eq 1 ] || { echo "check=dequant bit-exact PASS lines=$ndqpass (want 1)"; return 1; }
            if [ "$ATGT" = sram ]; then
                [ "$ndspass" -eq 1 ] || { echo "check=dequant_sram bit-exact PASS hbm_mismatches=0 lines=$ndspass (want 1)"; return 1; }
            fi ;;
        r2v)
            # Expected result: the bit-exact dequant verify FAILs with the
            # sign-of-zero mismatches and the rung aborts before timing.
            [ "$ndqfail" -eq 1 ] || { echo "check=dequant FAIL mismatches>0 lines=$ndqfail (want 1)"; return 1; }
            [ "$nmodefail" -eq 1 ] || { echo "verify dequant mismatch [PROF FAIL] lines=$nmodefail (want 1)"; return 1; }
            ;;
        r2t)
            case "$endline" in *rc=0*) ;; *) echo "arm END nonzero: $endline"; return 1 ;; esac
            grep -aq '^\[PROF PASS\]' "$raw" || { echo "no [PROF PASS] line"; return 1; }
            if grep -aq '^\[PROF FAIL\]' "$raw"; then echo "[PROF FAIL] present"; return 1; fi ;;
    esac
    return 0
}

write_record() { # <arm> <rc> <r0> <r1> <elapsed> <raw> <clog> <gate_rc>
    local arm=$1 rc=$2 r0=$3 r1=$4 elapsed=$5 raw=$6 clog=$7 gate_rc=$8
    arm_parse "$arm"
    local rec kernel want_md5 ntime nmme nsum nref nsram nverpass nverfail nverall ndqpass ndqfail lm rm ll rl kn md5log dq_act fl=0 fs="" vres dres dmis dcomp dsres dsmis dshbm dscomp
    rec="$(rec_path "$arm")"
    kernel="$(kernel_for "$ABODY")"
    want_md5="$(md5_of "$TREE/kernels/${kernel}_gaudi2.o")"
    ntime=$(prof_count "$raw" '[PROF TIME]')
    nmme=$(prof_count "$raw" '[PROF MME]')
    nsum=$(prof_count "$raw" '[PROF SUM]')
    nref=$(prof_count "$raw" '[PROF REFUSE]')
    nsram=$(awk '/^--- SUMMARY /{exit} /^\[PROF SRAM\]/{n++} END{print n+0}' "$raw" 2>/dev/null)
    nverpass=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=PASS' | wc -l | tr -d ' ')
    nverfail=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=FAIL' | wc -l | tr -d ' ')
    nverall=$(prof_grep "$raw" '^\[PROF VERIFY\]' | wc -l | tr -d ' ')
    ndqpass=$(prof_grep "$raw" '^\[PROF VERIFY\].*check=dequant result=PASS.*mismatches=0 ' | wc -l | tr -d ' ')
    ndqfail=$(prof_grep "$raw" '^\[PROF VERIFY\].*check=dequant result=FAIL.*mismatches=[1-9]' | wc -l | tr -d ' ')
    lm="$(local_md5_list)"; rm="$(raw_md5_list "$raw")"
    ll="$(local_luts_md5)"; rl="$(raw_luts_md5 "$raw")"
    kmd=$(grep -a '^kernel_object_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
    dq_act=$(grep -a 'dequant_md5 actual=' "$raw" 2>/dev/null | head -1 | sed -n 's/.*actual=\([0-9a-f]*\).*/\1/p')
    vres=$(grep -a '^verify_result:' "$raw" 2>/dev/null | head -1 | sed -n 's/^verify_result: \([^ ]*\).*/\1/p')
    dres=$(grep -a '^verify_result:' "$raw" 2>/dev/null | head -1 | sed -n 's/.*deq_result=\([^ ]*\).*/\1/p')
    dmis=$(grep -a '^verify_result:' "$raw" 2>/dev/null | head -1 | sed -n 's/.*deq_mismatches=\([^ ]*\).*/\1/p')
    dcomp=$(grep -a '^verify_result:' "$raw" 2>/dev/null | head -1 | sed -n 's/.*deq_compared=\([^ ]*\).*/\1/p')
    dsres=$(grep -a '^dequant_sram:' "$raw" 2>/dev/null | head -1 | sed -n 's/.*result=\([^ ]*\).*/\1/p')
    dsmis=$(grep -a '^dequant_sram:' "$raw" 2>/dev/null | head -1 | sed -n 's/.*mismatches=\([^ ]*\).*/\1/p')
    dshbm=$(grep -a '^dequant_sram:' "$raw" 2>/dev/null | head -1 | sed -n 's/.*hbm_mismatches=\([^ ]*\).*/\1/p')
    dscomp=$(grep -a '^dequant_sram:' "$raw" 2>/dev/null | head -1 | sed -n 's/.*compared=\([^ ]*\).*/\1/p')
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
        echo "target=$ATGT"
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
        echo "kernel_object_md5_log=$kmd"
        echo "kernel_object_md5_expected=$want_md5"
        echo "dequant_md5_probe=$dq_act"
        echo "prof_time_lines=$ntime"
        echo "prof_mme_lines=$nmme"
        echo "prof_sum_lines=$nsum"
        echo "prof_refuse_lines=$nref"
        echo "sram_lines=$nsram"
        echo "verify_result=$vres"
        echo "dequant_verify_result=$dres"
        echo "dequant_verify_mismatches=$dmis"
        echo "dequant_verify_compared=$dcomp"
        echo "dequant_sram_result=$dsres"
        echo "dequant_sram_mismatches=$dsmis"
        echo "dequant_sram_hbm_mismatches=$dshbm"
        echo "dequant_sram_compared=$dscomp"
        echo "verify_pass_lines=$nverpass"
        echo "verify_fail_lines=$nverfail"
        echo "verify_all_lines=$nverall"
        echo "check_dequant_pass_lines=$ndqpass"
        echo "check_dequant_fail_lines=$ndqfail"
        echo "raw_log=$raw"
        echo "console_log=$clog"
    } > "$rec"
}
rec_val() { # <arm> <field>
    local rec
    rec="$(rec_path "$1")"
    if [ -f "$rec" ]; then
        sed -n "s/^$2=//p" "$rec" | head -1 | tr -d '\r'
    fi
}

run_one() { # <arm>
    local arm=$1
    arm_parse "$arm" || { say "STOP: bad arm '$arm'"; return 2; }
    local body=$ABODY n=$AN k=$AK tgt=$ATGT kernel
    kernel="$(kernel_for "$body")"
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
    local attempt=0 r0 r1 rc t0 elapsed fault gate_rc why
    while :; do
        drop_page_cache
        rc=0; elapsed=0; fault=0; gate_rc=0; why=""
        r0=$(reset_count)
        t0=$(date +%s)
        say "ARM_START $arm body=$body N=$n K=$k target=$tgt kernel=$kernel object_md5=$cur_md5 resets_before=${r0:-?} attempt=$attempt"
        local env_args=("H1477MAC_EXPECT_MD5=$cur_md5")
        [ -n "$REMOTE_OUT" ] && env_args+=("H1477MAC_OUT=$REMOTE_OUT")
        [ -n "${H1477MAC_RUNS:-}" ] && env_args+=("H1477MAC_RUNS=$H1477MAC_RUNS")
        [ -n "${H1477MAC_WARMUP:-}" ] && env_args+=("H1477MAC_WARMUP=$H1477MAC_WARMUP")
        timeout "$TIMEOUT_S" bash docker-gaudi/run_device.sh --host "$HOST" --sync-check --build-dir "$TREE" -- \
            env "${env_args[@]}" bash /mnt/run_logs/h1477mac_probe.sh "$body" "$n" "$k" "$tgt" >"$clog" 2>&1 || rc=$?
        elapsed=$(( $(date +%s) - t0 ))
        r1=$(reset_count)
        grep -aqE "$FAULT_RE" "$clog" 2>/dev/null && fault=1
        if [ -s "$raw" ]; then
            if ! why=$(arm_gate "$arm" "$raw" "$clog"); then gate_rc=1; fi
        else
            gate_rc=7; why="raw log missing/empty: $raw"
        fi
        grep -aqE "$FAULT_RE" "$raw" 2>/dev/null && fault=1
        # retry an arm once only for the transient 'host map failed' fault
        if [ "$attempt" = 0 ] && [ "$fault" = 1 ] && \
           { grep -aq 'host map failed' "$raw" 2>/dev/null || grep -aq 'host map failed' "$clog" 2>/dev/null; }; then
            say "RETRY $arm: host map failed (attempt 1 of 2)"
            attempt=1
            continue
        fi
        break
    done
    write_record "$arm" "$rc" "$r0" "$r1" "$elapsed" "$raw" "$clog" "$gate_rc"
    say "ARM_END $arm body=$body rc=$rc elapsed_s=$elapsed resets=${r0:-?}->${r1:-?} fault=$fault gate_rc=$gate_rc verify=$(rec_val "$arm" verify_result) deq_mismatches=$(rec_val "$arm" dequant_verify_mismatches) raw=$raw"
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
        say "PASS  $arm kernel=$kernel md5=$(rec_val "$arm" kernel_object_md5_log) verify=$(rec_val "$arm" verify_result) deq_mismatches=$(rec_val "$arm" dequant_verify_mismatches) time_lines=$(rec_val "$arm" prof_time_lines)"
        return 0
    fi
    say "STOP  $arm: gate FAIL: $why"
    return 1
}

summarize() {
    local sfile="$OUT/summary.txt"
    : > "$sfile"
    emit_s() { printf '%s\n' "$*" >> "$sfile"; printf '%s\n' "$*"; }
    emit_s "=== h1477mac summary $(date -u +%FT%TZ) rev=$REV tree=$TREE mode=$MODE ==="
    if [ "$MODE" = sram ]; then
        emit_s "plan: SRAM stage -- bodies full(control) r1(bit-exact) r2t(r2 NOVERIFY timing) x N=(2048,4096) K=5120 n_tok=2, dequant_sram arm + paired same-run dequant HBM arm"
        emit_s "verify: full/r1 verify ON (expect 7 PASS incl. check=dequant_sram mismatches=0 hbm_mismatches=0); r2t NOVERIFY timing only"
    else
        emit_s "plan: bodies full(control) r1(bit-exact) r2v(r2 verify result) r2t(r2 NOVERIFY timing) x N=(2048,4096,17408) K=5120 n_tok=2, dequant arm into HBM"
        emit_s "verify: full/r1 verify ON (expect 4 PASS); r2v verify ON (expect dequant bit-exact FAIL with sign-of-zero mismatches, aborts before timing); r2t NOVERIFY timing companion"
    fi
    emit_s "bytes: read = N*K*17/16 (q plane + f16 scales), write = 2*N*K (HBM or SRAM target, same bytes)"

    local tsv="$OUT/.mac_rows.$$"
    : > "$tsv"
    local pe b n k t a raw vexp
    for pe in "${PLAN[@]}"; do
        IFS=':' read -r b n k t <<<"$pe"
        a="$(arm_of "$b" "$n" "$k" "$t")"
        raw="$OUT/$(log_name "$a")"
        [ -s "$raw" ] || continue
        if [ "$b" = r2t ]; then vexp=skip; elif [ "$b" = r2v ]; then vexp=run_fail; else vexp=run; fi
        awk -v body="$b" -v tgt="$t" -v arm="$a" -v vexp="$vexp" '
            /^--- SUMMARY /{exit}
            /^\[PROF TIME\]/ {
                delete v
                for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
                N = v["N"] + 0; K = v["K"] + 0; med = v["median"] + 0
                rdb = N * K * 17.0 / 16.0; wrb = 2.0 * N * K
                rg = med > 0 ? rdb / med / 1000.0 : 0
                wg = med > 0 ? wrb / med / 1000.0 : 0
                ag = med > 0 ? (rdb + wrb) / med / 1000.0 : 0
                printf "%s|%s|%s|%s|%s|%s|%s|%.0f|%.0f|%.2f|%.2f|%.2f|%s\n",
                    body, v["shape"], tgt, arm, v["median"], v["min"], v["max"], rdb, wrb, rg, wg, ag, vexp
            }' "$raw" >> "$tsv"
    done

    emit_s ""
    emit_s "table 1 -- body x shape x target (median/min/max us per run; effective bytes; rates over median):"
    emit_s "  body | shape | target | arm | median_us | min_us | max_us | read_bytes | write_bytes | read_gbs | write_gbs | agg_gbs | verify"
    awk -F'|' '{printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s\n",$1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13}' "$tsv" | tee -a "$sfile" >/dev/null
    awk -F'|' '{printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s\n",$1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13}' "$tsv"
    if [ "$MODE" != sram ]; then
        emit_s "  note: body r2v has no timing row -- its verify-ON process stops at the expected dequant bit-exact verify FAIL before the timing block; r2t is r2 timing."
    fi

    emit_s ""
    emit_s "table 2 -- r1 / r2t timing against full control per target and shape (median us):"
    emit_s "  shape | target | body | median_us | full_us | delta_us | delta_pct | agg_gbs | full_gbs"
    awk -F'|' '
        {
            k = $3 "|" $2 "|" $1
            med[k] = $5 + 0; ag[k] = $12 + 0
            g = $3 "|" $2
            if (!(g in seen)) { seen[g] = 1; ord[++n] = g }
        }
        END {
            nb = split("r1 r2t", bl, " ")
            for (i = 1; i <= n; i++) {
                g = ord[i]; split(g, gp, "|"); tgt = gp[1]; sh = gp[2]
                fullk = g "|full"
                if (!(fullk in med)) continue
                for (j = 1; j <= nb; j++) {
                    b = bl[j]; k = g "|" b
                    if (!(k in med)) continue
                    d = med[k] - med[fullk]
                    p = med[fullk] > 0 ? d / med[fullk] * 100.0 : 0.0
                    printf "  %s | %s | %s | %.3f | %.3f | %+.3f | %+.2f%% | %.2f | %.2f\n",
                        sh, tgt, b, med[k], med[fullk], d, p, ag[k], ag[fullk]
                }
            }
        }' "$tsv" | tee -a "$sfile" >/dev/null
    awk -F'|' '
        {
            k = $3 "|" $2 "|" $1
            med[k] = $5 + 0; ag[k] = $12 + 0
            g = $3 "|" $2
            if (!(g in seen)) { seen[g] = 1; ord[++n] = g }
        }
        END {
            nb = split("r1 r2t", bl, " ")
            for (i = 1; i <= n; i++) {
                g = ord[i]; split(g, gp, "|"); tgt = gp[1]; sh = gp[2]
                fullk = g "|full"
                if (!(fullk in med)) continue
                for (j = 1; j <= nb; j++) {
                    b = bl[j]; k = g "|" b
                    if (!(k in med)) continue
                    d = med[k] - med[fullk]
                    p = med[fullk] > 0 ? d / med[fullk] * 100.0 : 0.0
                    printf "  %s | %s | %s | %.3f | %.3f | %+.3f | %+.2f%% | %.2f | %.2f\n",
                        sh, tgt, b, med[k], med[fullk], d, p, ag[k], ag[fullk]
                }
            }
        }' "$tsv"

    emit_s ""
    emit_s "table 2s -- SRAM vs paired same-run HBM (median us; sram_pct=(sram-hbm)/hbm; write-only and aggregate GB/s per target):"
    emit_s "  shape | body | sram_us | hbm_us | sram_minus_hbm_us | sram_pct_vs_hbm | sram_write_gbs | sram_agg_gbs | hbm_write_gbs | hbm_agg_gbs"
    awk -F'|' '
        $3 == "sram" {
            key = $2 "|" $1
            smed[key] = $5 + 0; sw[key] = $11 + 0; sa[key] = $12 + 0
            if (!(key in seen)) { seen[key] = 1; ord[++n] = key }
        }
        $3 == "hbm" {
            key = $2 "|" $1
            hmed[key] = $5 + 0; hw[key] = $11 + 0; ha[key] = $12 + 0
        }
        END {
            for (i = 1; i <= n; i++) {
                key = ord[i]
                if (!(key in hmed)) continue
                split(key, kp, "|")
                d = smed[key] - hmed[key]
                p = hmed[key] > 0 ? d / hmed[key] * 100.0 : 0.0
                printf "  %s | %s | %.3f | %.3f | %+.3f | %+.2f%% | %.2f | %.2f | %.2f | %.2f\n",
                    kp[1], kp[2], smed[key], hmed[key], d, p, sw[key], sa[key], hw[key], ha[key]
            }
        }' "$tsv" | tee -a "$sfile" >/dev/null
    awk -F'|' '
        $3 == "sram" {
            key = $2 "|" $1
            smed[key] = $5 + 0; sw[key] = $11 + 0; sa[key] = $12 + 0
            if (!(key in seen)) { seen[key] = 1; ord[++n] = key }
        }
        $3 == "hbm" {
            key = $2 "|" $1
            hmed[key] = $5 + 0; hw[key] = $11 + 0; ha[key] = $12 + 0
        }
        END {
            for (i = 1; i <= n; i++) {
                key = ord[i]
                if (!(key in hmed)) continue
                split(key, kp, "|")
                d = smed[key] - hmed[key]
                p = hmed[key] > 0 ? d / hmed[key] * 100.0 : 0.0
                printf "  %s | %s | %.3f | %.3f | %+.3f | %+.2f%% | %.2f | %.2f | %.2f | %.2f\n",
                    kp[1], kp[2], smed[key], hmed[key], d, p, sw[key], sa[key], hw[key], ha[key]
            }
        }' "$tsv"

    emit_s ""
    emit_s "table 2r -- r1 vs r2t gap per target and shape (median us):"
    emit_s "  shape | target | r1_us | r2t_us | r2t_minus_r1_us | r2t_pct_of_r1"
    awk -F'|' '
        {
            k = $3 "|" $2 "|" $1
            med[k] = $5 + 0
            g = $3 "|" $2
            if (!(g in seen)) { seen[g] = 1; ord[++n] = g }
        }
        END {
            for (i = 1; i <= n; i++) {
                g = ord[i]; split(g, gp, "|"); tgt = gp[1]; sh = gp[2]
                k1 = g "|r1"; k2 = g "|r2t"
                if (!(k1 in med) || !(k2 in med)) continue
                d = med[k2] - med[k1]
                p = med[k1] > 0 ? d / med[k1] * 100.0 : 0.0
                printf "  %s | %s | %.3f | %.3f | %+.3f | %+.2f%%\n",
                    sh, tgt, med[k1], med[k2], d, p
            }
        }' "$tsv" | tee -a "$sfile" >/dev/null
    awk -F'|' '
        {
            k = $3 "|" $2 "|" $1
            med[k] = $5 + 0
            g = $3 "|" $2
            if (!(g in seen)) { seen[g] = 1; ord[++n] = g }
        }
        END {
            for (i = 1; i <= n; i++) {
                g = ord[i]; split(g, gp, "|"); tgt = gp[1]; sh = gp[2]
                k1 = g "|r1"; k2 = g "|r2t"
                if (!(k1 in med) || !(k2 in med)) continue
                d = med[k2] - med[k1]
                p = med[k1] > 0 ? d / med[k1] * 100.0 : 0.0
                printf "  %s | %s | %.3f | %.3f | %+.3f | %+.2f%%\n",
                    sh, tgt, med[k1], med[k2], d, p
            }
        }' "$tsv"

    emit_s ""
    emit_s "table 3 -- verify result per arm:"
    emit_s "  arm | body | target | kernel | verify_result | dequant_verify | deq_mismatches | deq_compared | dsram_verify | dsram_mismatches | dsram_hbm_mismatches | pass_lines | fail_lines | time_lines"
    for pe in "${PLAN[@]}"; do
        IFS=':' read -r b n k t <<<"$pe"
        a="$(arm_of "$b" "$n" "$k" "$t")"
        if [ -f "$(rec_path "$a")" ]; then
            emit_s "  $a | $b | $t | $(rec_val "$a" kernel) | $(rec_val "$a" verify_result) | $(rec_val "$a" dequant_verify_result) | $(rec_val "$a" dequant_verify_mismatches) | $(rec_val "$a" dequant_verify_compared) | $(rec_val "$a" dequant_sram_result) | $(rec_val "$a" dequant_sram_mismatches) | $(rec_val "$a" dequant_sram_hbm_mismatches) | $(rec_val "$a" verify_pass_lines) | $(rec_val "$a" verify_fail_lines) | $(rec_val "$a" prof_time_lines)"
        else
            emit_s "  $a | $b | $t | $(kernel_for "$b") | NOT RUN | - | - | - | - | - | - | - | - | -"
        fi
    done

    emit_s ""
    emit_s "table 4 -- object md5 per arm (header line from the raw log; expected = local tree object):"
    emit_s "  arm | body | target | kernel | md5_log | md5_expected | match"
    for pe in "${PLAN[@]}"; do
        IFS=':' read -r b n k t <<<"$pe"
        a="$(arm_of "$b" "$n" "$k" "$t")"
        raw="$OUT/$(log_name "$a")"
        if [ -s "$raw" ]; then
            local kmd kexp match_k
            kmd=$(grep -a '^kernel_object_md5:' "$raw" | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
            kexp=$(md5_of "$TREE/kernels/$(kernel_for "$b")_gaudi2.o")
            if [ -n "$kmd" ] && [ "$kmd" = "$kexp" ]; then match_k=1; else match_k=0; fi
            emit_s "  $a | $b | $t | $(kernel_for "$b") | ${kmd:-missing} | ${kexp:-missing} | $match_k"
        else
            emit_s "  $a | $b | $t | $(kernel_for "$b") | NOT RUN | - | -"
        fi
    done

    emit_s ""
    emit_s "Per-arm counts and resets (gate_rc=0 PASS):"
    local first_b="" last_a="" anomalies="" rb ra rec
    for pe in "${PLAN[@]}"; do
        IFS=':' read -r b n k t <<<"$pe"
        a="$(arm_of "$b" "$n" "$k" "$t")"
        rec="$(rec_path "$a")"
        if [ -f "$rec" ]; then
            rb=$(rec_val "$a" resets_before); ra=$(rec_val "$a" resets_after)
            [ -n "$first_b" ] || first_b="$rb"
            last_a="$ra"
            emit_s "  $a: gate_rc=$(rec_val "$a" gate_rc) rc=$(rec_val "$a" rc) resets=${rb:-?}->${ra:-?} elapsed_s=$(rec_val "$a" elapsed_s) time$(rec_val "$a" prof_time_lines) verify=$(rec_val "$a" verify_result) deq_mismatches=$(rec_val "$a" dequant_verify_mismatches) dsram=$(rec_val "$a" dequant_sram_result)/$(rec_val "$a" dequant_sram_mismatches)/hbm$(rec_val "$a" dequant_sram_hbm_mismatches) kernel_md5=$(rec_val "$a" kernel_object_md5_log) raw=$OUT/$(log_name "$a")"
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

# The lane does not swap kernel objects: every ELF lives in the tree beside
# the product object; each arm selects its kernel by name.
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
        IFS=':' read -r b n k t <<<"$pe"
        a="$(arm_of "$b" "$n" "$k" "$t")"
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
