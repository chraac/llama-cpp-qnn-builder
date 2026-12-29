#!/bin/bash
# h1476prof_launch.sh -- dev-box launcher for the h1476 Q8_0 prefill strip
# pass profile (27B Q8 shapes, n_tok 2..512, MME-only sweeps).
#
# One card owner; one fresh device process per arm (run_device.sh -- <cmd>);
# one run at a time, foreground, timeout per arm.
#
# Arms (8 total; one process each):
#   grid_17408x5120 grid_5120x17408 grid_6144x5120 grid_5120x12288
#   grid_5120x10240 grid_5120x6144 grid_5120x1024
#       one gaudi-bringup q8_strip_profile process per shape: n_tok =
#       2,8,32,64,128,256,512, all six timing arms (null, cast, dequant,
#       mme, store, chain); grid_5120x1024 also runs the verify cells at
#       n_tok = 2 and 128.
#   sweeps
#       one process with the addendum MME-only decomposition: rows sweep
#       (1024..17408 at K=5120, n=8 & 128), ntok sweep (2..512 at
#       17408x5120), k sweep (256..5120 at 17408, n=8), tiny (128x256, n=2).
#
# Stages:
#   bash docker-gaudi/h1476prof_launch.sh list
#   bash docker-gaudi/h1476prof_launch.sh all
#   bash docker-gaudi/h1476prof_launch.sh grid
#   bash docker-gaudi/h1476prof_launch.sh sweeps
#   bash docker-gaudi/h1476prof_launch.sh one <arm>
#   bash docker-gaudi/h1476prof_launch.sh summary
#
# Tree: build_gaudi_h1476_prof (rev from h1476prof_rev.txt or build_rev.txt;
# override H1476P_TREE). The tree is never written to; the probe script
# docker-gaudi/h1476prof_probe.sh is uploaded to the card host's
# run_logs/h1476prof_probe.sh and invoked by absolute path inside the device
# container:
#   bash docker-gaudi/run_device.sh --host <host> --sync-check \
#        --build-dir <tree> -- bash /mnt/run_logs/h1476prof_probe.sh <arm>
# run_device.sh ships the build tree with the cross-name swap and fetches the
# remote run_logs/gaudi/ tree back into run_logs/gaudi/device/.
#
# Logs (run_logs/gaudi/device/h1476prof/):
#   <arm>.<rev>.log             canonical per-arm raw log (probe script:
#                               header, verbatim rung output, summary table)
#   console_<arm>.<rev>.log     run_device.sh console capture
#   record_<arm>.txt            per-arm record: gate, md5, counts, resets, rc
#   preflight_<stage>.log, launch.log
#   summary.txt                 combined tables, fits, verify, resets
#
# Lock: /tmp/gaudi_card.lock on the card host. Taken with mkdir before the
# first run of a plan and released with rmdir after the last; never removes a
# lock it did not create; released on every exit path (trap). Polls every
# H1476P_LOCK_POLL_S (60 s) up to H1476P_LOCK_WAIT_S (10800 s = 3 h).
#
# Exit codes: 0 complete, 1 arm failed / gate FAIL, 2 usage, 3 card busy,
# 4 card reset / reset count unreadable, 5 lock not acquired,
# 6 hard fault, 7 raw log missing.
#
# Env: H1476P_HOST (chraac@192.168.1.115), H1476P_TREE (build_gaudi_h1476_prof),
# H1476P_WANT_REV (optional prefix check), H1476P_LOCK_WAIT_S (10800),
# H1476P_LOCK_POLL_S (60), H1476P_TIMEOUT_S (1800), H1476P_NO_SKIP (0),
# H1476P_RUNS / H1476P_WARMUP (forwarded to the probe as H1476PROF_RUNS/WARMUP).
set -u
cd "$(dirname "$0")/.." || exit 1

HOST="${H1476P_HOST:-chraac@192.168.1.115}"
TREE_ARG="${H1476P_TREE:-build_gaudi_h1476_prof}"
OUT=run_logs/gaudi/device/h1476prof
LOG="$OUT/launch.log"
PROBE_LOCAL="docker-gaudi/h1476prof_probe.sh"
LOCK_WAIT_S="${H1476P_LOCK_WAIT_S:-10800}"
LOCK_POLL_S="${H1476P_LOCK_POLL_S:-60}"
TIMEOUT_S="${H1476P_TIMEOUT_S:-1800}"

GRID_SHAPES=(17408x5120 5120x17408 6144x5120 5120x12288 5120x10240 5120x6144 5120x1024)
GRID_ARMS=()
for _s in "${GRID_SHAPES[@]}"; do GRID_ARMS+=("grid_${_s}"); done
ALL_ARMS=("${GRID_ARMS[@]}" sweeps)

FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|Going to reset|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed|DEVICE FAULT'
ERR_RE='(^|[^A-Za-z])(FAIL|ERROR)([^A-Za-z]|$)|tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|Going to reset|AXI HBW|RAZWI|PMMU page fault|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed|DEVICE FAULT'

STAGE="${1:-}"
PLAN=()
FORCE_ONE=0
usage() {
    cat >&2 <<'EOF'
usage: h1476prof_launch.sh <list|all|grid|sweeps|one <arm>|summary>
  grid arms: grid_17408x5120 grid_5120x17408 grid_6144x5120 grid_5120x12288
             grid_5120x10240 grid_5120x6144 grid_5120x1024
  sweeps:    the addendum MME-only rows/ntok/k/tiny sweep (one process)
  all = the 7 grid arms in that order, then sweeps (8 processes)
EOF
    exit 2
}
print_list() {
    cat <<'EOF'
h1476prof_launch.sh plan (one fresh process per arm; tree build_gaudi_h1476_prof):
  7 grid arms (gaudi-bringup q8_strip_profile, sweep=grid, arms=all,
    n_tok=2,8,32,64,128,256,512): grid_17408x5120 grid_5120x17408
    grid_6144x5120 grid_5120x12288 grid_5120x10240 grid_5120x6144
    grid_5120x1024
    grid_5120x1024 also verifies cast/dequant bit-exact and MME/chain vs
    host f32 reference at n_tok=2 and 128.
  1 sweeps arm (sweep=sweeps, arms=mme): rows 1024,2048,4096,8192,17408
    at K=5120, n=8 and 128; ntok 2,8,32,64,128,256,512 at 17408x5120;
    k 256,512,1024,2048,5120 at 17408,n=8; tiny 128x256 n=2.
  host launch line per arm:
    bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 --sync-check --build-dir <tree> -- bash /mnt/run_logs/h1476prof_probe.sh <arm>
  logs: run_logs/gaudi/device/h1476prof/{<arm>.<rev>.log,record_<arm>.txt,summary.txt}
EOF
}
case "$STAGE" in
    list) print_list; exit 0 ;;
    all) PLAN=("${ALL_ARMS[@]}") ;;
    grid) PLAN=("${GRID_ARMS[@]}") ;;
    sweeps) PLAN=(sweeps) ;;
    one)
        [ -n "${2:-}" ] || usage
        case " ${ALL_ARMS[*]} sweep_rows sweep_ntok sweep_k sweep_tiny " in
            *" $2 "*) PLAN=("$2"); FORCE_ONE=1 ;;
            *) usage ;;
        esac ;;
    summary) ;;
    *) usage ;;
esac
if [ "${H1476P_NO_SKIP:-0}" = 1 ]; then FORCE_ONE=1; fi

die() { echo "h1476prof_launch: $*" >&2; exit 1; }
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
for f in gaudi-bringup test-backend-ops libggml-gaudi.so libscal.so libhl_logger.so \
         kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin \
         kernels/dequant_q8_0_f16_gaudi2.o kernels/cast_f32_to_f16_gaudi2.o \
         kernels/cast_f16_to_f32_gaudi2.o kernel_glue_dummy; do
    [ -f "$TREE/$f" ] || [ "$f" = kernel_glue_dummy ] || die "build tree $TREE lacks $f"
done
[ -f "$TREE/h1476prof_rev.txt" ] || [ -f "$TREE/build_rev.txt" ] || die "build tree $TREE lacks a rev file"
REV_RAW="$(head -n 1 "$TREE/h1476prof_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV_RAW" ] || REV_RAW="$(head -n 1 "$TREE/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV_RAW" ] || die "build tree $TREE rev file is blank"
if [ -n "${H1476P_WANT_REV:-}" ]; then
    case "$REV_RAW" in
        "$H1476P_WANT_REV"*) ;;
        *) die "build tree $TREE rev='$REV_RAW' is not $H1476P_WANT_REV" ;;
    esac
fi
REV="$(printf '%s' "$REV_RAW" | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV=unknown
c=$(grep -ao 'q8_strip_profile' "$TREE/gaudi-bringup" 2>/dev/null | wc -l | tr -d ' \r\n')
[ "${c:-0}" -gt 0 ] || die "$TREE/gaudi-bringup lacks 'q8_strip_profile' -- wrong binary"

mkdir -p "$OUT" || die "cannot create $OUT"
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }

sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }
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
    abs=$(sshq "mkdir -p $_remote_dir && cd $_remote_dir && pwd" 2>/dev/null | tr -d '\r' | tail -1)
    [ -n "$abs" ] || { say "STOP: cannot resolve remote dir '$_remote_dir'"; return 1; }
    _remote_dir="$abs"
    _remote_logs="$_remote_dir/run_logs"
    return 0
}
upload_probe() {
    sshq "mkdir -p $_remote_logs" >/dev/null 2>&1 || return 1
    sshq "cat > $_remote_logs/h1476prof_probe.sh" < "$PROBE_LOCAL" || return 1
    local lm rm
    lm=$(md5sum "$PROBE_LOCAL" | awk '{print $1}')
    rm=$(sshq "md5sum $_remote_logs/h1476prof_probe.sh" 2>/dev/null | awk '{print $1}' | tr -d '\r' | tail -1)
    [ "$lm" = "$rm" ] || { say "STOP: probe upload md5 mismatch local=$lm remote=$rm"; return 1; }
    return 0
}

local_md5_list() {
    ( cd "$TREE" && md5sum gaudi-bringup libggml-gaudi.so kernels/dequant_q8_0_f16_gaudi2.o \
        kernels/cast_f32_to_f16_gaudi2.o kernels/cast_f16_to_f32_gaudi2.o libscal.so libhl_logger.so 2>/dev/null \
        | awk '{print $1}' | tr '\n' ' ' | sed 's/ *$//' )
}
raw_md5_list() {
    grep -a '^binary_md5:' "$1" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -7 \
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
# The probe appends a summary table and gate lines after "--- SUMMARY <arm> ---";
# every rung output line (and the per-arm counts) is read from the section before it.
prof_grep() { # <raw> <egrep-pattern>
    awk '/^--- SUMMARY /{exit} {print}' "$1" 2>/dev/null | grep -aE "$2" 2>/dev/null || true
}
prof_count() { # <raw> <literal-prefix>
    awk -v pat="$2" '/^--- SUMMARY /{exit} substr($0,1,length(pat))==pat {n++} END{print n+0}' "$1" 2>/dev/null
}
ensure_remote_tree_matches() {
    local lm rm
    lm="$(local_md5_list)"
    rm="$(sshq "cd $_remote_dir/build_gaudi 2>/dev/null && md5sum gaudi-bringup libggml-gaudi.so kernels/dequant_q8_0_f16_gaudi2.o kernels/cast_f32_to_f16_gaudi2.o kernels/cast_f16_to_f32_gaudi2.o libscal.so libhl_logger.so 2>/dev/null | awk '{print \$1}' | tr '\n' ' ' | sed 's/ *\$//'" 2>/dev/null | tr -d '\r' | tail -1)"
    local ll rl
    ll="$(local_luts_md5)"
    rl="$(sshq "cd $_remote_dir/build_gaudi 2>/dev/null && md5sum kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin 2>/dev/null | awk '{print \$1}' | tr '\n' ' ' | sed 's/ *\$//'" 2>/dev/null | tr -d '\r' | tail -1)"
    if [ -n "$lm" ] && [ "$lm" = "$rm" ] && [ -n "$ll" ] && [ "$ll" = "$rl" ]; then
        say "REMOTE tree binaries+luts match local ($lm | $ll)"
        return 0
    fi
    say "WARN remote tree binaries/luts differ from local (binaries remote='${rm:-missing}' local='$lm'; luts remote='${rl:-missing}' local='$ll'); dropping $_remote_dir/.sync_hash so run_device.sh re-syncs on the first arm"
    sshq "rm -f $_remote_dir/.sync_hash" >/dev/null 2>&1 || true
    return 0
}
preflight_container() { # <tag>
    local tag=$1 out
    out=$(timeout 180 ssh -o ConnectTimeout=30 -o BatchMode=yes "$HOST" \
        "cd $_remote_dir/docker-gaudi && env TEST_BACKEND=GAUDI0 'TEST_OPS=ADD' GGML_GAUDI_LAUNCH=hlthunk docker compose -f docker-compose-run.yml --profile device run --rm -T gaudi-device bash -c 'ls -la /mnt/run_logs/h1476prof_probe.sh /mnt/build_gaudi/gaudi-bringup /mnt/build_gaudi/libscal.so /mnt/build_gaudi/libhl_logger.so /mnt/build_gaudi/kernels/tpc_func_lut.bin /mnt/build_gaudi/kernels/tpc_func_lut32.bin /mnt/build_gaudi/kernels/dequant_q8_0_f16_gaudi2.o && echo CONTAINER_H1476PROF_OK'" 2>&1)
    printf '%s\n' "$out" > "$OUT/preflight_${tag}.log"
    case "$out" in
        *CONTAINER_H1476PROF_OK*) say "PREFLIGHT container probe/build tree OK ($OUT/preflight_${tag}.log)"; return 0 ;;
        *) say "STOP: container preflight failed ($OUT/preflight_${tag}.log)"; return 1 ;;
    esac
}

arm_kind() {
    case "$1" in
        grid_*) echo grid ;;
        sweeps|sweep_rows|sweep_ntok|sweep_k|sweep_tiny) echo sweeps ;;
        *) echo unknown ;;
    esac
}
arm_shape() {
    case "$1" in grid_*) echo "${1#grid_}" ;; *) echo "" ;; esac
}
arm_gate() { # <arm> <raw> <clog>; prints reason on fail; 0 pass / 1 fail
    local arm=$1 raw=$2 clog=$3 kind shape f
    kind=$(arm_kind "$arm"); shape=$(arm_shape "$arm")
    [ -s "$raw" ] || { echo "raw log missing/empty: $raw"; return 1; }
    local endline
    endline=$(grep -a "^--- END $arm rc=" "$raw" 2>/dev/null | tail -1 | tr -d '\r')
    [ -n "$endline" ] || { echo "no '--- END $arm rc=' line"; return 1; }
    case "$endline" in *rc=0*) ;; *) echo "arm END nonzero: $endline"; return 1 ;; esac
    grep -aq '^\[PROF PASS\]' "$raw" || { echo "no [PROF PASS] line"; return 1; }
    if grep -aq '^\[PROF FAIL\]' "$raw"; then echo "[PROF FAIL] present"; return 1; fi
    if grep -aq '\[PROF REFUSE\] GGML_GAUDI_Q4_KXN_STRIP_ROWS' "$raw"; then echo "rung refused split strip width"; return 1; fi
    if grep -aq 'MOCK launcher' "$raw" "$clog" 2>/dev/null; then echo "MOCK launcher -- nothing ran on the card"; return 1; fi
    if grep -aqE "$FAULT_RE" "$raw" 2>/dev/null || grep -aqE "$FAULT_RE" "$clog" 2>/dev/null; then
        echo "hard fault line in raw/console log"; return 1
    fi
    grep -aq '^  gate: PASS' "$raw" || { echo "probe gate line is not PASS"; return 1; }
    local lm rm ll rl
    lm="$(local_md5_list)"
    rm="$(raw_md5_list "$raw")"
    [ -n "$lm" ] && [ "$lm" = "$rm" ] || { echo "binary md5 mismatch (local '$lm' remote '$rm')"; return 1; }
    ll="$(local_luts_md5)"
    rl="$(raw_luts_md5 "$raw")"
    [ -n "$ll" ] && [ "$ll" = "$rl" ] || { echo "luts md5 mismatch (local '$ll' remote '$rl')"; return 1; }
    local ntime nsum nref nsw nverpass nverfail
    ntime=$(prof_count "$raw" '[PROF TIME]')
    nsum=$(prof_count "$raw" '[PROF SUM]')
    nref=$(prof_count "$raw" '[PROF REFUSE]')
    nsw=$(prof_count "$raw" '[PROF SWEEP]')
    nverpass=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=PASS' | wc -l | tr -d ' ')
    nverfail=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=FAIL' | wc -l | tr -d ' ')
    if [ "$kind" = grid ]; then
        [ "$ntime" -gt 0 ] || { echo "empty result: no [PROF TIME] lines"; return 1; }
        [ "$nsum" -gt 0 ] || { echo "empty result: no [PROF SUM] lines"; return 1; }
        [ $((nsum + nref)) -eq 7 ] || { echo "incomplete grid result: sum=$nsum refuse=$nref (want 7 cells)"; return 1; }
        [ "$ntime" -ge $((6 * nsum)) ] || { echo "short timing set: time=$ntime sum=$nsum (want >=6 per cell)"; return 1; }
        if [ "$shape" = "5120x1024" ]; then
            [ "$nverpass" -ge 8 ] || { echo "verify lines: PASS=$nverpass (want >=8)"; return 1; }
            [ "$nverfail" -eq 0 ] || { echo "verify lines: FAIL=$nverfail"; return 1; }
        fi
    else
        [ "$nsw" -gt 0 ] || { echo "empty result: no [PROF SWEEP] lines"; return 1; }
        local exp=23
        case "$arm" in sweep_rows) exp=10 ;; sweep_ntok) exp=7 ;; sweep_k) exp=5 ;; sweep_tiny) exp=1 ;; esac
        [ $((nsw + nref)) -eq "$exp" ] || { echo "incomplete sweep result: sweep=$nsw refuse=$nref (want $exp points)"; return 1; }
    fi
    return 0
}

write_record() { # <arm> <rc> <r0> <r1> <elapsed> <raw> <clog> <gate_rc>
    local arm=$1 rc=$2 r0=$3 r1=$4 elapsed=$5 raw=$6 clog=$7 gate_rc=$8
    local rec="$OUT/record_${arm}.txt"
    local kind shape ntime nsum nref nsw nverpass nverfail lm rm kn="" fl=0 fs=""
    kind=$(arm_kind "$arm"); shape=$(arm_shape "$arm")
    ntime=$(prof_count "$raw" '[PROF TIME]')
    nsum=$(prof_count "$raw" '[PROF SUM]')
    nref=$(prof_count "$raw" '[PROF REFUSE]')
    nsw=$(prof_count "$raw" '[PROF SWEEP]')
    nverpass=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=PASS' | wc -l | tr -d ' ')
    nverfail=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=FAIL' | wc -l | tr -d ' ')
    lm="$(local_md5_list)"
    rm="$(raw_md5_list "$raw")"
    kn=$(prof_grep "$raw" '^\[PROF REGIME\]' | head -1 | tr -d '\r')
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
        echo "kind=$kind"
        echo "shape=$shape"
        echo "rc=$rc"
        echo "gate_rc=$gate_rc"
        echo "resets_before=$r0"
        echo "resets_after=$r1"
        echo "elapsed_s=$elapsed"
        echo "fault_lines=$fl"
        echo "fault_sample=$fs"
        echo "binary_md5_local=$lm"
        echo "binary_md5_log=$rm"
        echo "regime_line=$kn"
        echo "prof_time_lines=$ntime"
        echo "prof_sum_lines=$nsum"
        echo "prof_refuse_lines=$nref"
        echo "prof_sweep_lines=$nsw"
        echo "verify_pass_lines=$nverpass"
        echo "verify_fail_lines=$nverfail"
        echo "raw_log=$raw"
        echo "console_log=$clog"
    } > "$rec"
}

run_one() { # <arm>
    local arm=$1
    local raw="$OUT/${arm}.${REV}.log"
    local clog="$OUT/console_${arm}.${REV}.log"
    if [ "$FORCE_ONE" != 1 ] && [ -f "$OUT/record_${arm}.txt" ] && [ -f "$raw" ] && [ -f "$clog" ]; then
        if arm_gate "$arm" "$raw" "$clog" >/dev/null 2>&1; then
            say "SKIP  $arm (already PASS: $raw)"
            return 0
        fi
    fi
    drop_page_cache
    local r0 r1 rc=0 t0 elapsed fault=0
    r0=$(reset_count)
    t0=$(date +%s)
    say "ARM_START $arm kind=$(arm_kind "$arm") resets_before=${r0:-?}"
    local env_args=()
    [ -n "${H1476P_RUNS:-}" ] && env_args+=("H1476PROF_RUNS=$H1476P_RUNS")
    [ -n "${H1476P_WARMUP:-}" ] && env_args+=("H1476PROF_WARMUP=$H1476P_WARMUP")
    if [ "${#env_args[@]}" -gt 0 ]; then
        timeout "$TIMEOUT_S" bash docker-gaudi/run_device.sh --host "$HOST" --sync-check --build-dir "$TREE" -- \
            env "${env_args[@]}" bash /mnt/run_logs/h1476prof_probe.sh "$arm" >"$clog" 2>&1 || rc=$?
    else
        timeout "$TIMEOUT_S" bash docker-gaudi/run_device.sh --host "$HOST" --sync-check --build-dir "$TREE" -- \
            bash /mnt/run_logs/h1476prof_probe.sh "$arm" >"$clog" 2>&1 || rc=$?
    fi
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
        say "PASS  $arm time_lines=$(rec_val "$arm" prof_time_lines) sum_lines=$(rec_val "$arm" prof_sum_lines) refuse=$(rec_val "$arm" prof_refuse_lines) sweep_lines=$(rec_val "$arm" prof_sweep_lines)"
        return 0
    fi
    say "STOP  $arm: gate FAIL: $why"
    return 1
}
rec_val() { # <arm> <field>
    local rec="$OUT/record_$1.txt"
    if [ -f "$rec" ]; then
        sed -n "s/^$2=//p" "$rec" | head -1 | tr -d '\r'
    fi
}

summarize() {
    local sfile="$OUT/summary.txt"
    : > "$sfile"
    emit_s() { printf '%s\n' "$*" >> "$sfile"; printf '%s\n' "$*"; }
    emit_s "=== h1476prof summary $(date -u +%FT%TZ) rev=$REV tree=$TREE ==="

    local a raw
    emit_s ""
    emit_s "Regime (one line per arm):"
    for a in "${ALL_ARMS[@]}"; do
        raw="$OUT/${a}.${REV}.log"
        if [ -s "$raw" ]; then
            emit_s "  $a: $(prof_grep "$raw" '^\[PROF REGIME\]' | head -1 | tr -d '\r')"
        else
            emit_s "  $a: NOT RUN (no raw log $raw)"
        fi
    done

    emit_s ""
    emit_s "Correctness verify lines (grid_5120x1024 n_tok=2 and 128):"
    raw="$OUT/grid_5120x1024.${REV}.log"
    if [ -s "$raw" ]; then
        prof_grep "$raw" '^\[PROF VERIFY\]' | tr -d '\r' | sed 's/^/  /' >> "$sfile"
        prof_grep "$raw" '^\[PROF VERIFY\]' | tr -d '\r' | sed 's/^/  /'
        local vf vp
        vf=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=FAIL' | wc -l | tr -d ' ')
        vp=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=PASS' | wc -l | tr -d ' ')
        emit_s "  VERIFY_SUMMARY pass=$vp fail=$vf"
    else
        emit_s "  NOT RUN (missing $raw)"
    fi

    emit_s ""
    emit_s "Claim guard verdicts over the grid (all [PROF GUARD] lines):"
    local guard_lines=""
    for a in "${GRID_ARMS[@]}"; do
        raw="$OUT/${a}.${REV}.log"
        if [ -s "$raw" ]; then
            guard_lines="$guard_lines$(prof_grep "$raw" '^\[PROF GUARD\]' | tr -d '\r')"$'\n'
        fi
    done
    printf '%s\n' "$guard_lines" | grep -v '^$' | sed 's/^/  /' >> "$sfile"
    printf '%s\n' "$guard_lines" | grep -v '^$' | sed 's/^/  /'

    emit_s ""
    emit_s "Grid table (medians, us/run): shape | n_tok | null | cast | dequant | mme | store | sum | chain | chain-sum | chain vs sum %"
    local grid_sum_lines=""
    for a in "${GRID_ARMS[@]}"; do
        raw="$OUT/${a}.${REV}.log"
        if [ -s "$raw" ]; then
            grid_sum_lines="$grid_sum_lines$(prof_grep "$raw" '^\[PROF SUM\]' | tr -d '\r')\n"
        else
            grid_sum_lines="$grid_sum_lines[PROF MISSING] $a (no raw log)\n"
        fi
    done
    grid_sum_lines="$(printf '%b' "$grid_sum_lines")" 
    printf '%s\n' "$grid_sum_lines" | awk '
        /^\[PROF SUM\]/ {
            delete v
            for (i = 1; i <= NF; i++) if ($i ~ /=/) { split($i, a, "="); v[a[1]] = a[2] }
            printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s\n",
                v["shape"], v["n_tok"], v["null"], v["cast"], v["dequant"], v["mme"], v["store"], v["sum"], v["chain"], v["diff"], v["pct"]
        }
        /^\[PROF MISSING\]/ { print "  " $0 }
    ' >> "$sfile"
    printf '%s\n' "$grid_sum_lines" | awk '
        /^\[PROF SUM\]/ {
            delete v
            for (i = 1; i <= NF; i++) if ($i ~ /=/) { split($i, a, "="); v[a[1]] = a[2] }
            printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s\n",
                v["shape"], v["n_tok"], v["null"], v["cast"], v["dequant"], v["mme"], v["store"], v["sum"], v["chain"], v["diff"], v["pct"]
        }
        /^\[PROF MISSING\]/ { print "  " $0 }
    '
    local ngrid
    ngrid=$(printf '%s\n' "$grid_sum_lines" | grep -ac '^\[PROF SUM\]' || true); ngrid=${ngrid:-0}
    if [ "$ngrid" -eq 0 ]; then
        emit_s "  GRID_EMPTY: no [PROF SUM] rows found (empty-result guard)"
    fi
    emit_s ""
    emit_s "Grid refusals ([PROF REFUSE]):"
    local have_ref=0
    for a in "${GRID_ARMS[@]}"; do
        raw="$OUT/${a}.${REV}.log"
        if [ -s "$raw" ] && prof_grep "$raw" '^\[PROF REFUSE\]' | grep -aq .; then
            prof_grep "$raw" '^\[PROF REFUSE\]' | tr -d '\r' | sed 's/^/  /' | tee -a "$sfile" >/dev/null
            prof_grep "$raw" '^\[PROF REFUSE\]' | tr -d '\r' | sed 's/^/  /'
            have_ref=1
        fi
    done
    [ "$have_ref" = 1 ] || emit_s "  (none)"

    emit_s ""
    emit_s "Per-shape MME linear fit over n_tok (fixed_us, per_tok_us; model = 31 + 3.43*GFLOP):"
    for a in "${GRID_ARMS[@]}"; do
        raw="$OUT/${a}.${REV}.log"
        if [ -s "$raw" ]; then
            prof_grep "$raw" '^\[PROF FIT\] shape=' | tr -d '\r' | sed 's/^/  /' >> "$sfile"
            prof_grep "$raw" '^\[PROF FIT\] shape=' | tr -d '\r' | sed 's/^/  /'
        fi
    done
    emit_s ""
    emit_s "Grid MME performance per cell ([PROF MME]): shape | n_tok | median_us | bytes | flops | GB/s | TFLOPS"
    for a in "${GRID_ARMS[@]}"; do
        raw="$OUT/${a}.${REV}.log"
        if [ -s "$raw" ]; then
            prof_grep "$raw" '^\[PROF MME\]' | tr -d '\r' | sed 's/^/  /' >> "$sfile"
            prof_grep "$raw" '^\[PROF MME\]' | tr -d '\r' | sed 's/^/  /'
        fi
    done

    emit_s ""
    emit_s "Addendum MME-only sweeps (sweeps arm):"
    raw="$OUT/sweeps.${REV}.log"
    if [ -s "$raw" ]; then
        emit_s "sweep | N | K | n_tok | median_us | min_us | max_us | bytes | flops | GB/s | TFLOPS"
        awk '
            /^--- SUMMARY /{exit}
            /^\[PROF SWEEP\]/ {
                delete v
                for (i = 1; i <= NF; i++) { split($i, a, "="); v[a[1]] = a[2] }
                printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s\n",
                    v["sweep"], v["N"], v["K"], v["n_tok"], v["median"], v["min"], v["max"], v["bytes"], v["flops"], v["gbs"], v["tflops"]
            }' "$raw" | tee -a "$sfile" >/dev/null
        awk '
            /^--- SUMMARY /{exit}
            /^\[PROF SWEEP\]/ {
                delete v
                for (i = 1; i <= NF; i++) { split($i, a, "="); v[a[1]] = a[2] }
                printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s\n",
                    v["sweep"], v["N"], v["K"], v["n_tok"], v["median"], v["min"], v["max"], v["bytes"], v["flops"], v["gbs"], v["tflops"]
            }' "$raw"
        emit_s "Sweep fits:"
        prof_grep "$raw" '^\[PROF FIT\] sweep=' | tr -d '\r' | sed 's/^/  /' | tee -a "$sfile" >/dev/null
        prof_grep "$raw" '^\[PROF FIT\] sweep=' | tr -d '\r' | sed 's/^/  /'
        emit_s "Dominant terms at 17408x5120:"
        prof_grep "$raw" '^\[PROF DOMINANT\]' | tr -d '\r' | sed 's/^/  /' | tee -a "$sfile" >/dev/null
        prof_grep "$raw" '^\[PROF DOMINANT\]' | tr -d '\r' | sed 's/^/  /'
        emit_s "Sweep refusals:"
        prof_grep "$raw" '^\[PROF REFUSE\]' | tr -d '\r' | sed 's/^/  /' | tee -a "$sfile" >/dev/null
        prof_grep "$raw" '^\[PROF REFUSE\]' | tr -d '\r' | sed 's/^/  /' || true
    else
        emit_s "  NOT RUN (missing $raw)"
    fi

    emit_s ""
    emit_s "Descriptor decode ([PROF DESC]):"
    for a in "${ALL_ARMS[@]}"; do
        raw="$OUT/${a}.${REV}.log"
        if [ -s "$raw" ]; then
            prof_grep "$raw" '^\[PROF DESC\]' | tr -d '\r' | sed 's/^/  /' >> "$sfile"
            prof_grep "$raw" '^\[PROF DESC\]' | tr -d '\r' | sed 's/^/  /'
        fi
    done

    emit_s ""
    emit_s "Resets and arms:"
    local first_b="" last_a="" anomalies="" rb ra
    for a in "${ALL_ARMS[@]}"; do
        if [ -f "$OUT/record_${a}.txt" ]; then
            rb=$(rec_val "$a" resets_before); ra=$(rec_val "$a" resets_after)
            [ -n "$first_b" ] || first_b="$rb"
            last_a="$ra"
            emit_s "  $a: gate_rc=$(rec_val "$a" gate_rc) rc=$(rec_val "$a" rc) resets=${rb:-?}->${ra:-?} elapsed_s=$(rec_val "$a" elapsed_s) time$(rec_val "$a" prof_time_lines) sum$(rec_val "$a" prof_sum_lines) refuse$(rec_val "$a" prof_refuse_lines) sweep$(rec_val "$a" prof_sweep_lines) raw=$OUT/${a}.${REV}.log"
            if [ -z "$rb" ] || [ -z "$ra" ] || [ "$rb" != "$ra" ]; then
                anomalies="$anomalies $a(${rb:-?}->${ra:-?})"
            fi
        else
            emit_s "  $a: NOT RUN (no record)"
        fi
    done
    emit_s "RESETS: first_before=${first_b:-?} last_after=${last_a:-?} anomalies=${anomalies:-none}"
    emit_s "summary written: $sfile"
}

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
upload_probe || { lock_release; exit 1; }
ensure_remote_tree_matches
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
