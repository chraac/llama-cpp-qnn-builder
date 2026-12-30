#!/bin/bash
# h1477ablsram2_launch.sh -- dev-box launcher for the h1477 additive/removal
# ladder on the macperm r2 Q8_0 dequant body into SRAM (gaudi-bringup
# q8_strip_profile; tree build_gaudi_h1477_abl2). Adapted from
# h1477abl2_launch.sh: isolated remote dir (~/gaudi-device-abl-sram), OUT
# overridable (H1477ABLSRAM2_OUT), 2 h lock wait, busy re-check before/after
# lock acquisition, SRAM target (GAUDI_PROF_ARMS=dequant_sram).
#
# Plan (18 device processes; one fresh gaudi-bringup process per cell = one
# (body, shape, target) arm), K = 5120, n_tok = 2:
#   paired in-session controls first (verify ON):
#     add_full x N = 2048, 4096, SRAM then HBM at each N   4 arms
#   bodies add_load add_mac add_conv add_mul add_narrow
#          rem_nozero rem_nomul
#   x N = 2048, 4096, SRAM (arm=dequant_sram), NOVERIFY=1  14 arms
#   Only body=add_full (verbatim product r2 control) runs the host-reference
#   verification block (7 PASS lines on sram, 4 on hbm, r2 -0->+0 rule); all
#   other bodies use GAUDI_PROF_NOVERIFY=1. Each arm selects its ELF with
#   GAUDI_PROF_DQ_KERNEL=dequant_q8_0_f16_abl_<body>.
#
# Lock: /tmp/gaudi_card.lock on the card host (the shared lock), taken with
# mkdir before the first run and released with rmdir in a trap on every exit
# path; never removes a lock it did not create. Polls every 60 s up to 7200 s
# (2 h); the card must be idle (no containers, no peer model/test processes)
# before the lock is taken and right after it is acquired (if busy after
# acquiring, the lock is released and the wait continues); all ssh calls
# inside loops use ssh -n.
#
# Remote dir: ~/gaudi-device-abl-sram (isolated; nothing written into the
# peer's shared ~/gaudi-device). run_device.sh mounts <remote>/run_logs at
# /mnt/run_logs and fetches it back to run_logs/gaudi/device/.
#
# Preflight: after uploading the probe, the tree is synced once through
# run_device.sh (probe 'preflight' inside the container); the probe lists md5s
# of the runtime files (libscal.so, libhl_logger.so, the two LUT bins,
# gaudi-bringup, libggml-gaudi.so, the product dequant/cast objects and all
# eight additive-ladder objects) and the launcher requires every one to equal
# the local tree's md5 before any arm runs.
#
# Object md5 gate: every arm's expected md5 is the local tree's
# kernels/dequant_q8_0_f16_abl_<body>_gaudi2.o; it is passed to the probe as
# H1477ABL2_EXPECT_MD5 and checked in the raw log header (before), the post-run
# summary line (after), the local tree, and the binary_md5/luts_md5 header.
#
# Exit codes: 0 complete, 1 arm failed / gate FAIL, 2 usage, 3 card busy,
# 4 card reset / reset count unreadable, 5 lock not acquired, 6 hard fault,
# 7 raw log missing.
#
# Env: H1477ABL2_HOST (chraac@192.168.1.115), H1477ABL2_TREE
# (build_gaudi_h1477_abl2), H1477ABL2_WANT_REV (optional prefix check),
# H1477ABLSRAM2_OUT (run_logs/gaudi/device/h1477ablsram2),
# H1477ABLSRAM2_REMOTE_DIR (~/gaudi-device-abl-sram),
# H1477ABL2_LOCK_WAIT_S (7200), H1477ABL2_LOCK_POLL_S (60),
# H1477ABL2_TIMEOUT_S (1800), H1477ABL2_NO_SKIP (0),
# H1477ABL2_RUNS / H1477ABL2_WARMUP (forwarded to the probe; defaults 20 / 5).
#
# usage: bash docker-gaudi/h1477ablsram2_launch.sh <list|all|one <arm>|summary>
set -u
cd "$(dirname "$0")/.." || exit 1

HOST="${H1477ABL2_HOST:-chraac@192.168.1.115}"
TREE_ARG="${H1477ABL2_TREE:-build_gaudi_h1477_abl2}"
OUT="${H1477ABLSRAM2_OUT:-run_logs/gaudi/device/h1477ablsram2}"
REMOTE_DIR="${H1477ABLSRAM2_REMOTE_DIR:-~/gaudi-device-abl-sram}"
LOG="$OUT/launch.log"
PROBE_LOCAL="docker-gaudi/h1477ablsram2_probe.sh"
LOCK_WAIT_S="${H1477ABL2_LOCK_WAIT_S:-7200}"
LOCK_POLL_S="${H1477ABL2_LOCK_POLL_S:-60}"
TIMEOUT_S="${H1477ABL2_TIMEOUT_S:-1800}"

K=5120
BODIES=(add_load add_mac add_conv add_mul add_narrow add_full rem_nozero rem_nomul)
NS=(2048 4096)
MD5_FILES="gaudi-bringup libggml-gaudi.so libscal.so libhl_logger.so kernels/dequant_q8_0_f16_gaudi2.o kernels/cast_f32_to_f16_gaudi2.o kernels/cast_f16_to_f32_gaudi2.o kernels/dequant_q8_0_f16_abl_add_load_gaudi2.o kernels/dequant_q8_0_f16_abl_add_mac_gaudi2.o kernels/dequant_q8_0_f16_abl_add_conv_gaudi2.o kernels/dequant_q8_0_f16_abl_add_mul_gaudi2.o kernels/dequant_q8_0_f16_abl_add_narrow_gaudi2.o kernels/dequant_q8_0_f16_abl_add_full_gaudi2.o kernels/dequant_q8_0_f16_abl_rem_nozero_gaudi2.o kernels/dequant_q8_0_f16_abl_rem_nomul_gaudi2.o"

arm_of() { echo "${1}_${2}x${3}_${4}"; }
build_plan() {
    PLAN=()
    local b n
    # paired in-session controls first: add_full SRAM+HBM at each N (verify ON)
    for n in "${NS[@]}"; do
        PLAN+=("add_full:${n}:${K}:sram")
        PLAN+=("add_full:${n}:${K}:hbm")
    done
    for b in add_load add_mac add_conv add_mul add_narrow rem_nozero rem_nomul; do
        for n in "${NS[@]}"; do PLAN+=("${b}:${n}:${K}:sram"); done
    done
}
build_plan

FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|Going to reset|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed|DEVICE FAULT'

STAGE="${1:-}"
FORCE_ONE=0
usage() {
    cat >&2 <<'EOF'
usage: h1477ablsram2_launch.sh <list|all|one <arm>|summary>
  list      print the 18-arm plan (body x shape x target, SRAM dequant_sram + add_full HBM control)
  all       run the full plan (18 fresh device processes)
  one <arm> run one arm, e.g. add_mul_4096x5120_sram or add_full_2048x5120_hbm
  summary   rebuild run_logs/gaudi/device/h1477ablsram2/summary.txt from raw logs
EOF
    exit 2
}
print_list() {
    local pe b n k t a
    echo "h1477ablsram2_launch.sh plan ($((${#PLAN[@]})) arms; one fresh process per arm; tree build_gaudi_h1477_abl2; remote_dir $REMOTE_DIR):"
    for pe in "${PLAN[@]}"; do
        IFS=':' read -r b n k t <<<"$pe"
        a="$(arm_of "$b" "$n" "$k" "$t")"
        printf "  %-30s body=%-11s N=%-5s K=%s target=%s verify=%s\n" \
            "$a" "$b" "$n" "$k" "$t" "$([ "$b" = add_full ] && echo run || echo skip)"
    done
    echo "logs: $OUT/{<arm>.<rev>.log,record_<arm>.txt,summary.txt}"
    echo "host line per arm: bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 --remote-dir $REMOTE_DIR --sync-check --build-dir <tree> -- env H1477ABL2_EXPECT_MD5=<md5> bash /mnt/run_logs/h1477ablsram2_probe.sh <body> <N> 5120 <hbm|sram>"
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
if [ "${H1477ABL2_NO_SKIP:-0}" = 1 ]; then FORCE_ONE=1; fi

die() { echo "h1477abl2_launch: $*" >&2; exit 1; }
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
REQ_FILES="gaudi-bringup test-backend-ops libggml-gaudi.so libscal.so libhl_logger.so kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin kernels/dequant_q8_0_f16_gaudi2.o kernels/cast_f32_to_f16_gaudi2.o kernels/cast_f16_to_f32_gaudi2.o kernels/dequant_q8_0_f16_abl_add_load_gaudi2.o kernels/dequant_q8_0_f16_abl_add_mac_gaudi2.o kernels/dequant_q8_0_f16_abl_add_conv_gaudi2.o kernels/dequant_q8_0_f16_abl_add_mul_gaudi2.o kernels/dequant_q8_0_f16_abl_add_narrow_gaudi2.o kernels/dequant_q8_0_f16_abl_add_full_gaudi2.o kernels/dequant_q8_0_f16_abl_rem_nozero_gaudi2.o kernels/dequant_q8_0_f16_abl_rem_nomul_gaudi2.o"
for f in $REQ_FILES; do
    [ -f "$TREE/$f" ] || die "build tree $TREE lacks $f"
done
[ -f "$TREE/h1477abl2_rev.txt" ] || [ -f "$TREE/build_rev.txt" ] || die "build tree $TREE lacks a rev file"
REV_RAW="$(head -n 1 "$TREE/h1477abl2_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV_RAW" ] || REV_RAW="$(head -n 1 "$TREE/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV_RAW" ] || die "build tree $TREE rev file is blank"
if [ -n "${H1477ABL2_WANT_REV:-}" ]; then
    case "$REV_RAW" in
        "$H1477ABL2_WANT_REV"*) ;;
        *) die "build tree $TREE rev='$REV_RAW' is not $H1477ABL2_WANT_REV" ;;
    esac
fi
REV="$(printf '%s' "$REV_RAW" | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV=unknown
for _s in q8_strip_profile dequant_sram GAUDI_PROF_DQ_KERNEL GAUDI_PROF_NOVERIFY; do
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
root = os.path.expanduser(\"~/gaudi-device-abl-sram\")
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
    local waited=0 ans why
    while :; do
        why=$(card_busy)
        if [ -n "$why" ]; then
            if [ "$waited" -ge "$LOCK_WAIT_S" ]; then
                say "STOP: card still busy after ${LOCK_WAIT_S}s ($why); not taking the card"
                return 1
            fi
            say "WAIT: card busy before lock ($why); polling (waited ${waited}s, limit ${LOCK_WAIT_S}s, poll ${LOCK_POLL_S}s)"
            sleep "$LOCK_POLL_S"; waited=$((waited + LOCK_POLL_S))
            continue
        fi
        ans=$(sshqn 'if [ ! -e /tmp/gaudi_card.lock ]; then mkdir /tmp/gaudi_card.lock 2>/dev/null && echo GOT || echo RACE; else echo HELD; fi' 2>/dev/null | tr -d '\r' | tail -1)
        case "$ans" in
            GOT)
                OUR_LOCK=1
                why=$(card_busy)
                if [ -n "$why" ]; then
                    say "WAIT: card busy right after acquiring lock ($why); releasing and waiting"
                    lock_release
                    if [ "$waited" -ge "$LOCK_WAIT_S" ]; then
                        say "STOP: card still busy after ${LOCK_WAIT_S}s ($why)"
                        return 1
                    fi
                    sleep "$LOCK_POLL_S"; waited=$((waited + LOCK_POLL_S))
                    continue
                fi
                return 0 ;;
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

_remote_dir="$REMOTE_DIR"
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
    sshq "cat > $_remote_logs/h1477ablsram2_probe.sh" < "$PROBE_LOCAL" || return 1
    local lm rm
    lm=$(md5sum "$PROBE_LOCAL" | awk '{print $1}')
    rm=$(sshqn "md5sum $_remote_logs/h1477ablsram2_probe.sh" 2>/dev/null | awk '{print $1}' | tr -d '\r' | tail -1)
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
prof_grep() { # <raw> <egrep-pattern>
    awk '/^--- SUMMARY /{exit} {print}' "$1" 2>/dev/null | grep -aE "$2" 2>/dev/null || true
}
prof_count() { # <raw> <literal-prefix>
    awk -v pat="$2" '/^--- SUMMARY /{exit} substr($0,1,length(pat))==pat {n++} END{print n+0}' "$1" 2>/dev/null
}

preflight_sync() {
    say "PREFLIGHT sync+verify tree=$TREE via run_device (container preflight)"
    sshqn "rm -f $_remote_dir/.sync_hash" >/dev/null 2>&1 || true
    local out="$OUT/preflight.log" rc=0
    timeout 900 bash docker-gaudi/run_device.sh --host "$HOST" --remote-dir "$_remote_dir" --sync-check --build-dir "$TREE" -- \
        env H1477ABL2_PREFLIGHT=1 bash /mnt/run_logs/h1477ablsram2_probe.sh preflight >"$out" 2>&1 || rc=$?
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
    if [ "$bad" != 0 ] || [ "$n" -ne 17 ]; then
        say "STOP: preflight runtime/object md5 gate failed (checked=$n bad=$bad, want 17 files) ($out)"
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
    body="${rest%_*}"
    shape="${rest##*_}"
    case "$shape" in *x*) ;; *) return 1 ;; esac
    n="${shape%x*}"
    k="${shape#*x}"
    case "$n" in ''|*[!0-9]*) return 1 ;; esac
    case "$k" in ''|*[!0-9]*) return 1 ;; esac
    case "$body" in add_load|add_mac|add_conv|add_mul|add_narrow|add_full|rem_nozero|rem_nomul) ;; *) return 1 ;; esac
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
    case "$endline" in *rc=0*) ;; *) echo "arm END nonzero: $endline"; return 1 ;; esac
    grep -aq '^\[PROF PASS\]' "$raw" || { echo "no [PROF PASS] line"; return 1; }
    if grep -aq '^\[PROF FAIL\]' "$raw"; then echo "[PROF FAIL] present"; return 1; fi
    if grep -aq '\[PROF REFUSE\]' "$raw"; then echo "[PROF REFUSE] present"; return 1; fi
    if grep -aq 'MOCK launcher' "$raw"; then echo "MOCK launcher in raw log"; return 1; fi
    if [ -f "$clog" ] && grep -aq 'MOCK launcher' "$clog"; then echo "MOCK launcher in console log"; return 1; fi
    if grep -aqE "$FAULT_RE" "$raw" 2>/dev/null || { [ -f "$clog" ] && grep -aqE "$FAULT_RE" "$clog" 2>/dev/null; }; then
        echo "hard fault line in raw/console log"; return 1
    fi
    grep -aq '^  gate: PASS' "$raw" || { echo "probe gate line is not PASS"; return 1; }
    local kernel="dequant_q8_0_f16_abl_${ABODY}"
    local want_md5 dq_local
    want_md5="$(md5_of "$TREE/kernels/${kernel}_gaudi2.o")"
    [ -n "$want_md5" ] || { echo "local object missing for $kernel"; return 1; }
    grep -aq "^kernel_dequant: ${kernel}$" "$raw" || { echo "kernel_dequant header != '$kernel'"; return 1; }
    grep -aqE "^\[PROF REGIME\].*kernel_dequant=${kernel}( |$)" "$raw" || { echo "[PROF REGIME] kernel_dequant != '$kernel'"; return 1; }
    local vexp exp_ver exp_sram
    if [ "$ABODY" = add_full ]; then
        vexp=run
        if [ "$ATGT" = sram ]; then exp_ver=7; else exp_ver=4; fi
    else
        vexp=skip; exp_ver=0
    fi
    if [ "$ATGT" = sram ]; then exp_sram=1; else exp_sram=0; fi
    grep -aqE "^\[PROF DQ\] kernel_dequant=${kernel} verify=${vexp}( |$)" "$raw" || { echo "[PROF DQ] kernel/verify != '$kernel'/'$vexp'"; return 1; }
    local md5log exp_log dq_sum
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
    local ntime nmme nsum nref nsram nverpass nverfail nverall ndq
    ntime=$(prof_count "$raw" '[PROF TIME]')
    nmme=$(prof_count "$raw" '[PROF MME]')
    nsum=$(prof_count "$raw" '[PROF SUM]')
    nref=$(prof_count "$raw" '[PROF REFUSE]')
    nsram=$(awk '/^--- SUMMARY /{exit} /^\[PROF SRAM\] base=0x[1-9a-fA-F]/{n++} END{print n+0}' "$raw" 2>/dev/null)
    nverpass=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=PASS' | wc -l | tr -d ' ')
    nverfail=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=FAIL' | wc -l | tr -d ' ')
    nverall=$(prof_grep "$raw" '^\[PROF VERIFY\]' | wc -l | tr -d ' ')
    ndq=0
    if [ "$ABODY" = add_full ]; then
        if [ "$ATGT" = sram ]; then
            ndq=$(prof_grep "$raw" '^\[PROF VERIFY\].*check=dequant_sram result=PASS.*hbm_mismatches=0' | wc -l | tr -d ' ')
        else
            ndq=$(prof_grep "$raw" '^\[PROF VERIFY\].*check=dequant result=PASS.*mismatches=0 ' | wc -l | tr -d ' ')
        fi
    fi
    [ "$ntime" -eq 1 ] || { echo "timing lines=$ntime (want 1)"; return 1; }
    [ "$nmme" -eq 0 ] || { echo "MME lines=$nmme (want 0)"; return 1; }
    [ "$nsum" -eq 0 ] || { echo "SUM lines=$nsum (want 0)"; return 1; }
    [ "$nref" -eq 0 ] || { echo "refusals=$nref"; return 1; }
    [ "$nsram" -eq "$exp_sram" ] || { echo "SRAM lines=$nsram (want $exp_sram)"; return 1; }
    [ "$nverpass" -eq "$exp_ver" ] || { echo "verify PASS=$nverpass (want $exp_ver)"; return 1; }
    [ "$nverfail" -eq 0 ] || { echo "verify FAIL=$nverfail"; return 1; }
    [ "$nverall" -eq "$exp_ver" ] || { echo "verify lines=$nverall (want $exp_ver)"; return 1; }
    if [ "$ABODY" = add_full ]; then
        [ "$ndq" -eq 1 ] || { echo "check=dequant bit-exact-r2 PASS lines=$ndq (want 1)"; return 1; }
    fi
    return 0
}

write_record() { # <arm> <rc> <r0> <r1> <elapsed> <raw> <clog> <gate_rc>
    local arm=$1 rc=$2 r0=$3 r1=$4 elapsed=$5 raw=$6 clog=$7 gate_rc=$8
    arm_parse "$arm"
    local rec kernel want_md5 ntime nmme nsum nref nsram nverpass nverfail ndq lm rm ll rl kmd dq_act fl=0 fs=""
    rec="$(rec_path "$arm")"
    kernel="dequant_q8_0_f16_abl_${ABODY}"
    want_md5="$(md5_of "$TREE/kernels/${kernel}_gaudi2.o")"
    ntime=$(prof_count "$raw" '[PROF TIME]')
    nmme=$(prof_count "$raw" '[PROF MME]')
    nsum=$(prof_count "$raw" '[PROF SUM]')
    nref=$(prof_count "$raw" '[PROF REFUSE]')
    nsram=$(awk '/^--- SUMMARY /{exit} /^\[PROF SRAM\] base=0x[1-9a-fA-F]/{n++} END{print n+0}' "$raw" 2>/dev/null)
    nverpass=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=PASS' | wc -l | tr -d ' ')
    nverfail=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=FAIL' | wc -l | tr -d ' ')
    ndq=$(prof_grep "$raw" '^\[PROF VERIFY\].*check=dequant.*result=PASS' | wc -l | tr -d ' ')
    lm="$(local_md5_list)"; rm="$(raw_md5_list "$raw")"
    ll="$(local_luts_md5)"; rl="$(raw_luts_md5 "$raw")"
    kmd=$(grep -a '^kernel_object_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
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
        echo "verify_pass_lines=$nverpass"
        echo "verify_fail_lines=$nverfail"
        echo "check_dequant_ok_lines=$ndq"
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
    local body=$ABODY n=$AN k=$AK tgt=$ATGT kernel="dequant_q8_0_f16_abl_${ABODY}"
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
    say "ARM_START $arm body=$body N=$n K=$k target=$tgt kernel=$kernel object_md5=$cur_md5 resets_before=${r0:-?}"
    local env_args=("H1477ABL2_EXPECT_MD5=$cur_md5")
    [ -n "${H1477ABL2_RUNS:-}" ] && env_args+=("H1477ABL2_RUNS=$H1477ABL2_RUNS")
    [ -n "${H1477ABL2_WARMUP:-}" ] && env_args+=("H1477ABL2_WARMUP=$H1477ABL2_WARMUP")
    timeout "$TIMEOUT_S" bash docker-gaudi/run_device.sh --host "$HOST" --remote-dir "$_remote_dir" --sync-check --build-dir "$TREE" -- \
        env "${env_args[@]}" bash /mnt/run_logs/h1477ablsram2_probe.sh "$body" "$n" "$k" "$tgt" >"$clog" 2>&1 || rc=$?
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
        say "PASS  $arm kernel=$kernel md5=$(rec_val "$arm" kernel_object_md5_log) verify_pass=$(rec_val "$arm" verify_pass_lines) time_lines=$(rec_val "$arm" prof_time_lines)"
        return 0
    fi
    say "STOP  $arm: gate FAIL: $why"
    return 1
}

summarize() {
    local sfile="$OUT/summary.txt"
    : > "$sfile"
    emit_s() { printf '%s\n' "$*" >> "$sfile"; printf '%s\n' "$*"; }
    emit_s "=== h1477ablsram2 summary $(date -u +%FT%TZ) rev=$REV tree=$TREE ==="
    emit_s "plan: additive/removal ladder into SRAM (dequant_sram) add_load add_mac add_conv add_mul add_narrow add_full rem_nozero rem_nomul x N=2048,4096; paired control add_full x N=2048,4096 hbm (dequant); K=5120 n_tok=2"
    emit_s "verify: only add_full runs host-reference checks (r2 -0->+0 rule; 7 PASS lines sram, 4 hbm); other bodies use GAUDI_PROF_NOVERIFY=1"
    emit_s "bytes: add_load..add_narrow read q+d=N*K*17/16 and write 0 (sink store unreachable); add_full/rem_nozero read q+d and write 2*N*K; rem_nomul's scale loads are DCE'd so it reads q only (N*K) and writes 2*N*K"

    local tsv="$OUT/.abl2_rows.$$"
    : > "$tsv"
    local pe b n k t a raw rq rd wrf vexp
    for pe in "${PLAN[@]}"; do
        IFS=':' read -r b n k t <<<"$pe"
        a="$(arm_of "$b" "$n" "$k" "$t")"
        raw="$OUT/$(log_name "$a")"
        [ -s "$raw" ] || continue
        case "$b" in
            add_load|add_mac|add_conv|add_mul|add_narrow) rq=1; rd=1; wrf=0 ;;
            add_full|rem_nozero)                          rq=1; rd=1; wrf=1 ;;
            rem_nomul)                                    rq=1; rd=0; wrf=1 ;;
        esac
        if [ "$b" = add_full ]; then vexp=run; else vexp=skip; fi
        awk -v body="$b" -v tgt="$t" -v rq="$rq" -v rd="$rd" -v wrf="$wrf" -v arm="$a" -v vexp="$vexp" '
            /^--- SUMMARY /{exit}
            /^\[PROF TIME\]/ {
                delete v
                for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
                N = v["N"] + 0; K = v["K"] + 0; med = v["median"] + 0
                rdb = rq * N * K * (16.0 + rd) / 16.0; wrb = wrf * 2.0 * N * K
                rg = med > 0 ? rdb / med / 1000.0 : 0
                wg = med > 0 ? wrb / med / 1000.0 : 0
                ag = med > 0 ? (rdb + wrb) / med / 1000.0 : 0
                printf "%s|%s|%s|%s|%s|%s|%s|%.0f|%.0f|%.2f|%.2f|%.2f|%s\n",
                    body, v["shape"], tgt, arm, v["median"], v["min"], v["max"], rdb, wrb, rg, wg, ag, vexp
            }' "$raw" >> "$tsv"
    done

    emit_s ""
    emit_s "table 1 -- body x shape x target (median/min/max us per run; effective bytes the body moves; rates over median):"
    emit_s "  body | shape | target | arm | median_us | min_us | max_us | read_bytes | write_bytes | read_gbs | write_gbs | agg_gbs | verify"
    awk -F'|' '{printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s\n",$1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13}' "$tsv" | tee -a "$sfile" >/dev/null
    awk -F'|' '{printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s\n",$1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13}' "$tsv"

    emit_s ""
    emit_s "table 2 -- additive ladder marginal cost per shape (SRAM target; this stage = rung - previous rung; positive = stage costs time):"
    emit_s "  shape | stage | prev_us | this_us | delta_us | pct_of_full | this_gbs"
    awk -F'|' '
        $3=="sram" {
            k = $2 "|" $1
            med[k] = $5 + 0; ag[k] = $12 + 0
            if (!(($2) in seen)) { seen[$2] = 1; ord[++n] = $2 }
        }
        END {
            nr = split("add_load add_mac add_conv add_mul add_narrow add_full", rg, " ")
            for (i = 1; i <= n; i++) {
                sh = ord[i]; full = med[sh "|add_full"]
                for (j = 1; j <= nr; j++) {
                    b = rg[j]; k = sh "|" b
                    if (!(k in med)) continue
                    if (j == 1) {
                        printf "  %s | %s (from 0) | 0.000 | %.3f | %+.3f | %s | %.2f\n", sh, b, med[k], med[k], (full > 0 ? sprintf("%+.2f%%", med[k] / full * 100.0) : "-"), ag[k]
                    } else {
                        p = rg[j-1]; pk = sh "|" p
                        d = med[k] - med[pk]
                        printf "  %s | %s | %.3f | %.3f | %+.3f | %s | %.2f\n", sh, b, med[pk], med[k], d, (full > 0 ? sprintf("%+.2f%%", d / full * 100.0) : "-"), ag[k]
                    }
                }
            }
        }' "$tsv" | tee -a "$sfile" >/dev/null
    awk -F'|' '
        $3=="sram" {
            k = $2 "|" $1
            med[k] = $5 + 0; ag[k] = $12 + 0
            if (!(($2) in seen)) { seen[$2] = 1; ord[++n] = $2 }
        }
        END {
            nr = split("add_load add_mac add_conv add_mul add_narrow add_full", rg, " ")
            for (i = 1; i <= n; i++) {
                sh = ord[i]; full = med[sh "|add_full"]
                for (j = 1; j <= nr; j++) {
                    b = rg[j]; k = sh "|" b
                    if (!(k in med)) continue
                    if (j == 1) {
                        printf "  %s | %s (from 0) | 0.000 | %.3f | %+.3f | %s | %.2f\n", sh, b, med[k], med[k], (full > 0 ? sprintf("%+.2f%%", med[k] / full * 100.0) : "-"), ag[k]
                    } else {
                        p = rg[j-1]; pk = sh "|" p; d = med[k] - med[pk]
                        printf "  %s | %s | %.3f | %.3f | %+.3f | %s | %.2f\n", sh, b, med[pk], med[k], d, (full > 0 ? sprintf("%+.2f%%", d / full * 100.0) : "-"), ag[k]
                    }
                }
            }
        }' "$tsv"

    emit_s ""
    emit_s "table 3 -- removal companions vs add_full control per target (full - body; positive = removal saved time):"
    emit_s "  shape | target | body | full_us | body_us | full_minus_body_us | pct_of_full | body_gbs | full_gbs | note"
    local tt
    for tt in sram hbm; do
        awk -F'|' -v tgt="$tt" '
            $3==tgt {
                k = $2 "|" $1
                med[k] = $5 + 0; ag[k] = $12 + 0
                if (!(($2) in seen)) { seen[$2] = 1; ord[++n] = $2 }
            }
            END {
                nb = split("rem_nozero rem_nomul", bl, " ")
                for (i = 1; i <= n; i++) {
                    sh = ord[i]; fullk = sh "|add_full"
                    if (!(fullk in med)) continue
                    for (j = 1; j <= nb; j++) {
                        b = bl[j]; k = sh "|" b
                        if (!(k in med)) continue
                        d = med[fullk] - med[k]
                        p = med[fullk] > 0 ? d / med[fullk] * 100.0 : 0.0
                        note = (b == "rem_nomul") ? "scale loads DCEd with mul" : "uninitialised accumulator (no zeroing moves)"
                        printf "  %s | %s | %s | %.3f | %.3f | %+.3f | %+.2f%% | %.2f | %.2f | %s\n",
                            sh, tgt, b, med[fullk], med[k], d, p, ag[k], ag[fullk], note
                    }
                }
            }' "$tsv" | tee -a "$sfile" >/dev/null
        awk -F'|' -v tgt="$tt" '
            $3==tgt {
                k = $2 "|" $1
                med[k] = $5 + 0; ag[k] = $12 + 0
                if (!(($2) in seen)) { seen[$2] = 1; ord[++n] = $2 }
            }
            END {
                nb = split("rem_nozero rem_nomul", bl, " ")
                for (i = 1; i <= n; i++) {
                    sh = ord[i]; fullk = sh "|add_full"
                    if (!(fullk in med)) continue
                    for (j = 1; j <= nb; j++) {
                        b = bl[j]; k = sh "|" b
                        if (!(k in med)) continue
                        d = med[fullk] - med[k]
                        p = med[fullk] > 0 ? d / med[fullk] * 100.0 : 0.0
                        note = (b == "rem_nomul") ? "scale loads DCEd with mul" : "uninitialised accumulator (no zeroing moves)"
                        printf "  %s | %s | %s | %.3f | %.3f | %+.3f | %+.2f%% | %.2f | %.2f | %s\n",
                            sh, tgt, b, med[fullk], med[k], d, p, ag[k], ag[fullk], note
                    }
                }
            }' "$tsv"
    done

    emit_s ""
    emit_s "object md5 per arm (header line from the raw log; expected = local tree object):"
    emit_s "  arm | body | kernel | md5_log | md5_expected | match | verify"
    local kmd kexp vexp2 match_k
    for pe in "${PLAN[@]}"; do
        IFS=':' read -r b n k t <<<"$pe"
        a="$(arm_of "$b" "$n" "$k" "$t")"
        raw="$OUT/$(log_name "$a")"
        if [ -s "$raw" ]; then
            kmd=$(grep -a '^kernel_object_md5:' "$raw" | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
            kexp=$(md5_of "$TREE/kernels/dequant_q8_0_f16_abl_${b}_gaudi2.o")
            if [ "$b" = add_full ]; then vexp2=run; else vexp2=skip; fi
            if [ -n "$kmd" ] && [ "$kmd" = "$kexp" ]; then match_k=1; else match_k=0; fi
            emit_s "  $a | $b | dequant_q8_0_f16_abl_${b} | ${kmd:-missing} | ${kexp:-missing} | $match_k | $vexp2"
        else
            emit_s "  $a | $b | dequant_q8_0_f16_abl_${b} | NOT RUN | - | - | $([ "$b" = add_full ] && echo run || echo skip)"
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
            emit_s "  $a: gate_rc=$(rec_val "$a" gate_rc) rc=$(rec_val "$a" rc) resets=${rb:-?}->${ra:-?} elapsed_s=$(rec_val "$a" elapsed_s) time$(rec_val "$a" prof_time_lines) verify_pass$(rec_val "$a" verify_pass_lines) kernel_md5=$(rec_val "$a" kernel_object_md5_log) raw=$OUT/$(log_name "$a")"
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
