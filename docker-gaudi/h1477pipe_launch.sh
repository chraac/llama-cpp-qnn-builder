#!/bin/bash
# h1477pipe_launch.sh -- dev-box launcher for the h1477 Q8_0 prefill strip
# pipeline experiment (tree build_gaudi_h1477_pipe).
#
# One card owner; one fresh device process per arm (run_device.sh -- <cmd>);
# one run at a time, foreground, timeout per arm; /tmp/gaudi_card.lock on the
# card host taken with mkdir, released with rmdir in a trap on every exit path
# (never removes a lock it did not create).
#
# Arms (5 per stage; one process each):
#   grid_17408x5120         N=17408 K=5120, strip_rows=4096 (5 strips)
#   grid_17408x5120_s2048   N=17408 K=5120, strip_rows=2048 (9 strips)
#   grid_5120x17408         N=5120 K=17408, strip_rows=4096 (2 strips)
#   grid_6144x5120          N=6144 K=5120, strip_rows=4096 (2 strips)
#   grid_5120x1024          N=5120 K=1024, strip_rows=4096 (2 strips; verify)
# Each arm runs n_tok = 2,8,32,128,512 (2,128 on the verify arm) with
# GAUDI_PROF_ARMS=all,serialK,pipeL,pipepair and GAUDI_PROF_LANES=1,2,3,K.
#
# Stages:
#   bash docker-gaudi/h1477pipe_launch.sh list
#   bash docker-gaudi/h1477pipe_launch.sh all      # grid (shipped) then r4
#   bash docker-gaudi/h1477pipe_launch.sh grid     # shipped dequant body
#   bash docker-gaudi/h1477pipe_launch.sh r4       # r4 dequant object swapped in
#   bash docker-gaudi/h1477pipe_launch.sh one <arm> [shipped|r4]
#   bash docker-gaudi/h1477pipe_launch.sh summary
#
# r4 stage: the local tree's kernels/dequant_q8_0_f16_gaudi2.o is backed up,
# replaced by the r4 object (default build_gaudi_h1476_land/kernels/
# dequant_q8_0_f16_gaudi2.o, md5 1f629733e1fe41593e15009275700d77; override
# H1477P_R4_OBJ), md5-checked before and after the copy, and restored to the
# shipped object (md5 17825cf425bc909a1a1e6ba6a6e7a847) after the stage and on
# every exit path (EXIT/INT/TERM trap). The probe re-checks the md5 inside the
# container tree and the gate compares it with the stage's expected md5, so a
# stale sync fails the gate instead of measuring the wrong body.
#
# Tree: build_gaudi_h1477_pipe (rev from h1477pipe_rev.txt or build_rev.txt;
# override H1477P_TREE). The probe script docker-gaudi/h1477pipe_probe.sh is
# uploaded to the card host's run_logs/h1477pipe_probe.sh and invoked by
# absolute path inside the device container:
#   bash docker-gaudi/run_device.sh --host <host> --sync-check \
#        --build-dir <tree> -- env H1477P_STAGE=.. H1477P_EXPECT_DQ_MD5=.. \
#        bash /mnt/run_logs/h1477pipe_probe.sh <arm>
#
# Logs (run_logs/gaudi/device/h1477pipe/):
#   <arm>.<stage>.<rev>.log             canonical per-arm raw log (probe script:
#                                       header, verbatim rung output, summary)
#   console_<arm>.<stage>.<rev>.log     run_device.sh console capture
#   record_<arm>.<stage>.txt            per-arm record: stage, gate, md5s, counts, resets
#   dequant_shipped_backup.<rev>.o      shipped object backup during r4
#   preflight_<stage>.log, launch.log
#   summary.txt                         combined tables, verify, refusals, resets
#
# Lock: /tmp/gaudi_card.lock on the card host; polls every H1477P_LOCK_POLL_S
# (60 s) up to H1477P_LOCK_WAIT_S (10800 s = 3 h).
#
# Exit codes: 0 complete, 1 arm failed / gate FAIL, 2 usage, 3 card busy,
# 4 card reset / reset count unreadable, 5 lock not acquired,
# 6 hard fault, 7 raw log missing, 8 dequant swap/restore failure.
#
# Env: H1477P_HOST (chraac@192.168.1.115), H1477P_TREE (build_gaudi_h1477_pipe),
# H1477P_WANT_REV (optional prefix check), H1477P_LOCK_WAIT_S (10800),
# H1477P_LOCK_POLL_S (60), H1477P_TIMEOUT_S (1800), H1477P_NO_SKIP (0),
# H1477P_RUNS / H1477P_WARMUP (forwarded as H1477P_RUNS/WARMUP),
# H1477P_R4_OBJ (r4 dequant object path).
set -u
cd "$(dirname "$0")/.." || exit 1

HOST="${H1477P_HOST:-chraac@192.168.1.115}"
TREE_ARG="${H1477P_TREE:-build_gaudi_h1477_pipe}"
OUT=run_logs/gaudi/device/h1477pipe
LOG="$OUT/launch.log"
PROBE_LOCAL="docker-gaudi/h1477pipe_probe.sh"
LOCK_WAIT_S="${H1477P_LOCK_WAIT_S:-10800}"
LOCK_POLL_S="${H1477P_LOCK_POLL_S:-60}"
TIMEOUT_S="${H1477P_TIMEOUT_S:-1800}"

DQ_REL="kernels/dequant_q8_0_f16_gaudi2.o"
DQ_SHIPPED_MD5="17825cf425bc909a1a1e6ba6a6e7a847"
DQ_R4_MD5="1f629733e1fe41593e15009275700d77"
R4_OBJ="${H1477P_R4_OBJ:-build_gaudi_h1476_land/kernels/dequant_q8_0_f16_gaudi2.o}"

GRID_ARMS=(grid_17408x5120 grid_17408x5120_s2048 grid_5120x17408 grid_6144x5120 grid_5120x1024)
PLAN_GRID=(); PLAN_R4=()
for _a in "${GRID_ARMS[@]}"; do
    PLAN_GRID+=("shipped:${_a}")
    PLAN_R4+=("r4:${_a}")
done
PLAN_ALL=("${PLAN_GRID[@]}" "${PLAN_R4[@]}")

FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|Going to reset|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed|DEVICE FAULT'

STAGE="${1:-}"
PLAN=()
FORCE_ONE=0
usage() {
    cat >&2 <<'EOF'
usage: h1477pipe_launch.sh <list|all|grid|r4|one <arm> [shipped|r4]|summary>
  grid arms: grid_17408x5120 grid_17408x5120_s2048 grid_5120x17408
             grid_6144x5120 grid_5120x1024
  grid = the 5 arms with the shipped dequant body (5 processes)
  r4   = the 5 arms with the r4 dequant object swapped in (5 processes)
  all  = grid then r4 (10 processes)
EOF
    exit 2
}
print_list() {
    cat <<'EOF'
h1477pipe_launch.sh plan (one fresh process per arm; tree build_gaudi_h1477_pipe):
  5 arms per stage x 2 stages = 10 processes:
    stage shipped (dequant md5 17825cf425bc909a1a1e6ba6a6e7a847):
      grid_17408x5120        N=17408 K=5120 strip_rows=4096 (5 strips)
      grid_17408x5120_s2048  N=17408 K=5120 strip_rows=2048 (9 strips)
      grid_5120x17408        N=5120  K=17408 strip_rows=4096 (2 strips)
      grid_6144x5120         N=6144  K=5120  strip_rows=4096 (2 strips)
      grid_5120x1024         N=5120  K=1024  strip_rows=4096 (2 strips, verify)
    stage r4 (dequant md5 1f629733e1fe41593e15009275700d77): the same 5 arms
  n_tok: 2,8,32,128,512 (2,128 on grid_5120x1024)
  arms:  all (null,cast,dequant,mme,store,chain), serialK, pipeL (L=1,2,3,K),
         pipepair; strip_rows via GAUDI_PROF_STRIP_ROWS
  host launch line per arm:
    bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 --sync-check --build-dir <tree> -- env H1477P_STAGE=<stage> H1477P_EXPECT_DQ_MD5=<md5> bash /mnt/run_logs/h1477pipe_probe.sh <arm>
  logs: run_logs/gaudi/device/h1477pipe/{<arm>.<stage>.<rev>.log,record_<arm>.<stage>.txt,summary.txt}
EOF
}
case "$STAGE" in
    list) print_list; exit 0 ;;
    all) PLAN=("${PLAN_ALL[@]}") ;;
    grid) PLAN=("${PLAN_GRID[@]}") ;;
    r4) PLAN=("${PLAN_R4[@]}") ;;
    one)
        [ -n "${2:-}" ] || usage
        case " ${GRID_ARMS[*]} " in
            *" $2 "*) ;;
            *) usage ;;
        esac
        ost="${3:-shipped}"
        case "$ost" in shipped|r4) ;; *) usage ;; esac
        PLAN=("${ost}:$2"); FORCE_ONE=1 ;;
    summary) ;;
    *) usage ;;
esac
if [ "${H1477P_NO_SKIP:-0}" = 1 ]; then FORCE_ONE=1; fi

die() { echo "h1477pipe_launch: $*" >&2; exit 1; }
[ -f "$PROBE_LOCAL" ] || die "missing probe script: $PROBE_LOCAL"

md5_of() { md5sum "$1" 2>/dev/null | awk '{print $1}' | tr -d '\r\n'; }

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
         kernels/cast_f16_to_f32_gaudi2.o; do
    [ -f "$TREE/$f" ] || die "build tree $TREE lacks $f"
done
[ -f "$TREE/h1477pipe_rev.txt" ] || [ -f "$TREE/build_rev.txt" ] || die "build tree $TREE lacks a rev file"
REV_RAW="$(head -n 1 "$TREE/h1477pipe_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV_RAW" ] || REV_RAW="$(head -n 1 "$TREE/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV_RAW" ] || die "build tree $TREE rev file is blank"
if [ -n "${H1477P_WANT_REV:-}" ]; then
    case "$REV_RAW" in
        "$H1477P_WANT_REV"*) ;;
        *) die "build tree $TREE rev='$REV_RAW' is not $H1477P_WANT_REV" ;;
    esac
fi
REV="$(printf '%s' "$REV_RAW" | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV=unknown
c=$(grep -ao 'q8_strip_profile' "$TREE/gaudi-bringup" 2>/dev/null | wc -l | tr -d ' \r\n')
[ "${c:-0}" -gt 0 ] || die "$TREE/gaudi-bringup lacks 'q8_strip_profile' -- wrong binary"
c=$(grep -ao '\[PROF PIPE\]' "$TREE/gaudi-bringup" 2>/dev/null | wc -l | tr -d ' \r\n')
[ "${c:-0}" -gt 0 ] || die "$TREE/gaudi-bringup lacks '[PROF PIPE]' -- pre-h1477 binary"

mkdir -p "$OUT" || die "cannot create $OUT"
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }

sshq() { ssh -n -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }
sshq_stdin() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }
reset_count() {
    local n
    n=$(sshq "journalctl -k 2>/dev/null | tr -d '\r' | grep -F 'Successfully finished resetting' | wc -l" 2>/dev/null | tr -d ' \r\n')
    printf '%s' "$n"
}
card_busy() {
    sshq 'c=$(docker ps -q | wc -l); p=$(ps -eo comm= 2>/dev/null | grep -xE "llama-bench|llama-cli|llama-perplexity|llama-server|test-backend-ops|gaudi-bringup|p1_race.sh|p1_race" | tr "\n" " "); if [ "$c" != 0 ] || [ -n "$p" ]; then echo "busy: containers=$c procs=$p"; fi' 2>/dev/null | tr -d '\r' | tail -1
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
DQ_SWAPPED=0
DQ_BACKUP="$OUT/dequant_shipped_backup.${REV}.o"
lock_release() {
    if [ "$OUR_LOCK" = 1 ]; then
        sshq 'rmdir /tmp/gaudi_card.lock 2>/dev/null || true' >/dev/null 2>&1
        OUR_LOCK=0
    fi
}
restore_dequant() {
    if [ "$DQ_SWAPPED" != 1 ]; then
        return 0
    fi
    local cur
    cur="$(md5_of "$TREE/$DQ_REL")"
    if [ -f "$DQ_BACKUP" ] && [ "$(md5_of "$DQ_BACKUP")" = "$DQ_SHIPPED_MD5" ]; then
        cp "$DQ_BACKUP" "$TREE/$DQ_REL" || true
        cur="$(md5_of "$TREE/$DQ_REL")"
        if [ "$cur" = "$DQ_SHIPPED_MD5" ]; then
            DQ_SWAPPED=0
            return 0
        fi
    fi
    echo "[$(date -u +%FT%TZ)] RESTORE_FAIL: $TREE/$DQ_REL md5=${cur:-missing} want=$DQ_SHIPPED_MD5 backup=$DQ_BACKUP" | tee -a "$LOG" >&2
    return 1
}
on_exit() {
    restore_dequant || RESTORE_FAILED=1
    lock_release
}
RESTORE_FAILED=0
trap 'on_exit' EXIT
trap 'on_exit; exit 130' INT TERM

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
    sshq_stdin "cat > $_remote_logs/h1477pipe_probe.sh" < "$PROBE_LOCAL" || return 1
    local lm rm
    lm=$(md5_of "$PROBE_LOCAL")
    rm=$(sshq "md5sum $_remote_logs/h1477pipe_probe.sh" 2>/dev/null | awk '{print $1}' | tr -d '\r' | tail -1)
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
ensure_remote_tree_matches() {
    local lm rm
    lm="$(local_md5_list)"
    rm="$(sshq "cd $_remote_dir/build_gaudi 2>/dev/null && md5sum gaudi-bringup libggml-gaudi.so kernels/dequant_q8_0_f16_gaudi2.o kernels/cast_f32_to_f16_gaudi2.o kernels/cast_f16_to_f32_gaudi2.o libscal.so libhl_logger.so 2>/dev/null | awk '{print \$1}' | tr '\n' ' ' | sed 's/ *\$//'" 2>/dev/null | tr -d '\r' | tail -1)"
    if [ -n "$lm" ] && [ "$lm" = "$rm" ]; then
        say "REMOTE tree binaries match local ($lm)"
        return 0
    fi
    say "WARN remote tree binaries differ from local (remote='${rm:-missing}'); dropping $_remote_dir/.sync_hash so run_device.sh re-syncs on the first arm"
    sshq "rm -f $_remote_dir/.sync_hash" >/dev/null 2>&1 || true
    return 0
}
preflight_container() { # <tag>
    local tag=$1 out
    out=$(timeout 180 ssh -n -o ConnectTimeout=30 -o BatchMode=yes "$HOST" \
        "cd $_remote_dir/docker-gaudi && env TEST_BACKEND=GAUDI0 'TEST_OPS=ADD' GGML_GAUDI_LAUNCH=hlthunk docker compose -f docker-compose-run.yml --profile device run --rm -T gaudi-device bash -c 'ls -la /mnt/run_logs/h1477pipe_probe.sh && ls -d /mnt/build_gaudi && ls -la /mnt/build_gaudi/kernels/dequant_q8_0_f16_gaudi2.o && echo CONTAINER_H1477PIPE_OK'" 2>&1)
    printf '%s\n' "$out" > "$OUT/preflight_${tag}.log"
    case "$out" in
        *CONTAINER_H1477PIPE_OK*) say "PREFLIGHT container probe/build tree OK ($OUT/preflight_${tag}.log)"; return 0 ;;
        *) say "STOP: container preflight failed ($OUT/preflight_${tag}.log)"; return 1 ;;
    esac
}

expect_dq_for_stage() {
    case "$1" in
        shipped) echo "$DQ_SHIPPED_MD5" ;;
        r4) echo "$DQ_R4_MD5" ;;
        *) echo "" ;;
    esac
}

stage_setup() { # <stage>
    local stage=$1 want cur r4md
    want="$(expect_dq_for_stage "$stage")"
    [ -n "$want" ] || { say "STOP: unknown stage '$stage'"; return 1; }
    cur="$(md5_of "$TREE/$DQ_REL")"
    case "$stage" in
        shipped)
            if [ "$cur" != "$DQ_SHIPPED_MD5" ]; then
                say "STOP: stage shipped expects $DQ_REL md5 $DQ_SHIPPED_MD5 but tree has ${cur:-missing} (restore first; not overwriting)"
                return 1
            fi
            say "STAGE shipped dequant verified ($DQ_REL $cur)"
            return 0 ;;
        r4)
            if [ "$DQ_SWAPPED" = 1 ]; then
                return 0
            fi
            if [ "$cur" != "$DQ_SHIPPED_MD5" ]; then
                say "STOP: stage r4 needs the tree on the shipped object $DQ_SHIPPED_MD5 before swapping (tree has ${cur:-missing})"
                return 1
            fi
            [ -f "$R4_OBJ" ] || { say "STOP: r4 dequant object missing: $R4_OBJ"; return 1; }
            r4md="$(md5_of "$R4_OBJ")"
            if [ "$r4md" != "$DQ_R4_MD5" ]; then
                say "STOP: r4 dequant object $R4_OBJ md5=$r4md, want $DQ_R4_MD5"
                return 1
            fi
            cp "$TREE/$DQ_REL" "$DQ_BACKUP" || { say "STOP: cannot back up $TREE/$DQ_REL"; return 1; }
            if [ "$(md5_of "$DQ_BACKUP")" != "$DQ_SHIPPED_MD5" ]; then
                say "STOP: backup md5 mismatch ($DQ_BACKUP)"
                return 1
            fi
            cp "$R4_OBJ" "$TREE/$DQ_REL" || { say "STOP: cannot install r4 object"; return 1; }
            cur="$(md5_of "$TREE/$DQ_REL")"
            if [ "$cur" != "$DQ_R4_MD5" ]; then
                say "STOP: after swap tree $DQ_REL md5=$cur want $DQ_R4_MD5"
                restore_dequant || true
                return 1
            fi
            DQ_SWAPPED=1
            say "STAGE r4 dequant swapped in ($DQ_REL $cur, backup $DQ_BACKUP)"
            return 0 ;;
    esac
    return 1
}

arm_expect() { # <arm>; sets E_CELLS E_TIME E_PIPE_OK E_PIPE_REF E_VERIFY
    case "$1" in
        grid_17408x5120|grid_17408x5120_s2048)
            E_CELLS=5; E_TIME=8; E_PIPE_OK=2; E_PIPE_REF=4; E_VERIFY=0 ;;
        grid_5120x17408|grid_6144x5120)
            E_CELLS=5; E_TIME=11; E_PIPE_OK=5; E_PIPE_REF=1; E_VERIFY=0 ;;
        grid_5120x1024)
            E_CELLS=2; E_TIME=11; E_PIPE_OK=5; E_PIPE_REF=1; E_VERIFY=18 ;;
        *) E_CELLS=0; E_TIME=0; E_PIPE_OK=0; E_PIPE_REF=0; E_VERIFY=0 ;;
    esac
}

arm_gate() { # <stage> <arm> <raw> <clog>; prints reason on fail; 0 pass / 1 fail
    local stage=$1 arm=$2 raw=$3 clog=$4 want_dq
    [ -s "$raw" ] || { echo "raw log missing/empty: $raw"; return 1; }
    local endline
    endline=$(grep -a "^--- END $arm rc=" "$raw" 2>/dev/null | tail -1 | tr -d '\r')
    [ -n "$endline" ] || { echo "no '--- END $arm rc=' line"; return 1; }
    case "$endline" in *"rc=0 ---"*) ;; *) echo "arm END nonzero: $endline"; return 1 ;; esac
    grep -aq '^\[PROF PASS\]' "$raw" || { echo "no [PROF PASS] line"; return 1; }
    if grep -aq '^\[PROF FAIL\]' "$raw"; then echo "[PROF FAIL] present"; return 1; fi
    if grep -aq '\[PROF REFUSE\] GGML_GAUDI_Q4_KXN_STRIP_ROWS' "$raw"; then echo "rung refused split strip width"; return 1; fi
    if grep -aq 'MOCK launcher' "$raw" "$clog" 2>/dev/null; then echo "MOCK launcher -- nothing ran on the card"; return 1; fi
    if grep -aqE "$FAULT_RE" "$raw" 2>/dev/null || grep -aqE "$FAULT_RE" "$clog" 2>/dev/null; then
        echo "hard fault line in raw/console log"; return 1
    fi
    grep -aq '^  gate: PASS' "$raw" || { echo "probe gate line is not PASS"; return 1; }
    want_dq="$(expect_dq_for_stage "$stage")"
    local dq_log dq_sum
    dq_log=$(grep -a '^kernel_dequant_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
    [ "$dq_log" = "$want_dq" ] || { echo "kernel_dequant_md5 in log '$dq_log' != stage expected '$want_dq'"; return 1; }
    dq_sum=$(grep -a 'dequant_md5 actual=' "$raw" 2>/dev/null | head -1 | sed -n 's/.*actual=\([0-9a-f]*\).*expect=\([0-9a-f]*\).*/\1 \2/p')
    [ "$dq_sum" = "$want_dq $want_dq" ] || { echo "probe dequant_md5 line '$dq_sum' != '$want_dq $want_dq'"; return 1; }
    local lm rm
    lm="$(local_md5_list)"
    rm="$(raw_md5_list "$raw")"
    [ -n "$lm" ] && [ "$lm" = "$rm" ] || { echo "binary md5 mismatch (local '$lm' remote '$rm')"; return 1; }
    local ntime nsum nref npipe npipok npipref nstripok nlanesok nverpass nverfail
    ntime=$(grep -ac '^\[PROF TIME\]' "$raw" 2>/dev/null || true); ntime=${ntime:-0}
    nsum=$(grep -ac '^\[PROF SUM\]' "$raw" 2>/dev/null || true); nsum=${nsum:-0}
    nref=$(grep -ac '^\[PROF REFUSE\]' "$raw" 2>/dev/null || true); nref=${nref:-0}
    npipe=$(grep -ac '^\[PROF PIPE\]' "$raw" 2>/dev/null || true); npipe=${npipe:-0}
    npipok=$(grep -ac '^\[PROF PIPE\].* ok=1' "$raw" 2>/dev/null || true); npipok=${npipok:-0}
    npipref=$(grep -ac '^\[PROF PIPE\].* ok=0' "$raw" 2>/dev/null || true); npipref=${npipref:-0}
    nstripok=$(grep -ac '^\[PROF STRIPS\].* K=[1-9]' "$raw" 2>/dev/null || true); nstripok=${nstripok:-0}
    nlanesok=$(grep -ac '^\[PROF LANES\].* ok=1' "$raw" 2>/dev/null || true); nlanesok=${nlanesok:-0}
    nverpass=$(grep -ac '^\[PROF VERIFY\].*result=PASS' "$raw" 2>/dev/null || true); nverpass=${nverpass:-0}
    nverfail=$(grep -ac '^\[PROF VERIFY\].*result=FAIL' "$raw" 2>/dev/null || true); nverfail=${nverfail:-0}
    arm_expect "$arm"
    [ "$E_CELLS" -gt 0 ] || { echo "unknown arm '$arm'"; return 1; }
    [ "$ntime" -gt 0 ] || { echo "empty result: no [PROF TIME] lines"; return 1; }
    [ "$nsum" -gt 0 ] || { echo "empty result: no [PROF SUM] lines"; return 1; }
    [ "$nsum" -eq "$E_CELLS" ] || { echo "incomplete grid result: sum=$nsum (want $E_CELLS cells)"; return 1; }
    [ "$nref" -eq 0 ] || { echo "unexpected cell refusals: $nref"; return 1; }
    [ "$ntime" -eq $((E_CELLS * E_TIME)) ] || { echo "short/odd timing set: time=$ntime want $((E_CELLS * E_TIME))"; return 1; }
    [ "$npipe" -eq $((E_CELLS * 6)) ] || { echo "pipe lines: $npipe want $((E_CELLS * 6))"; return 1; }
    [ "$npipok" -eq $((E_CELLS * E_PIPE_OK)) ] || { echo "pipe ok lines: $npipok want $((E_CELLS * E_PIPE_OK))"; return 1; }
    [ "$npipref" -eq $((E_CELLS * E_PIPE_REF)) ] || { echo "pipe refused lines: $npipref want $((E_CELLS * E_PIPE_REF))"; return 1; }
    [ "$nstripok" -ge 1 ] || { echo "no valid [PROF STRIPS] line"; return 1; }
    [ "$nlanesok" -eq 1 ] || { echo "[PROF LANES] ok=1 lines: $nlanesok (want 1)"; return 1; }
    if [ "$E_VERIFY" -gt 0 ]; then
        [ "$nverpass" -eq "$E_VERIFY" ] || { echo "verify lines: PASS=$nverpass (want $E_VERIFY)"; return 1; }
    else
        [ "$nverpass" -eq 0 ] || { echo "unexpected verify PASS lines: $nverpass"; return 1; }
    fi
    [ "$nverfail" -eq 0 ] || { echo "verify lines: FAIL=$nverfail"; return 1; }
    return 0
}

write_record() { # <stage> <arm> <rc> <r0> <r1> <elapsed> <raw> <clog> <gate_rc>
    local stage=$1 arm=$2 rc=$3 r0=$4 r1=$5 elapsed=$6 raw=$7 clog=$8 gate_rc=$9
    local rec="$OUT/record_${arm}.${stage}.txt"
    local ntime nsum nref npipe npipok npipref nstripok nlanesok nverpass nverfail lm rm kn="" fl=0 fs="" dq_log
    ntime=$(grep -ac '^\[PROF TIME\]' "$raw" 2>/dev/null || true); ntime=${ntime:-0}
    nsum=$(grep -ac '^\[PROF SUM\]' "$raw" 2>/dev/null || true); nsum=${nsum:-0}
    nref=$(grep -ac '^\[PROF REFUSE\]' "$raw" 2>/dev/null || true); nref=${nref:-0}
    npipe=$(grep -ac '^\[PROF PIPE\]' "$raw" 2>/dev/null || true); npipe=${npipe:-0}
    npipok=$(grep -ac '^\[PROF PIPE\].* ok=1' "$raw" 2>/dev/null || true); npipok=${npipok:-0}
    npipref=$(grep -ac '^\[PROF PIPE\].* ok=0' "$raw" 2>/dev/null || true); npipref=${npipref:-0}
    nstripok=$(grep -ac '^\[PROF STRIPS\].* K=[1-9]' "$raw" 2>/dev/null || true); nstripok=${nstripok:-0}
    nlanesok=$(grep -ac '^\[PROF LANES\].* ok=1' "$raw" 2>/dev/null || true); nlanesok=${nlanesok:-0}
    nverpass=$(grep -ac '^\[PROF VERIFY\].*result=PASS' "$raw" 2>/dev/null || true); nverpass=${nverpass:-0}
    nverfail=$(grep -ac '^\[PROF VERIFY\].*result=FAIL' "$raw" 2>/dev/null || true); nverfail=${nverfail:-0}
    lm="$(local_md5_list)"
    rm="$(raw_md5_list "$raw")"
    dq_log=$(grep -a '^kernel_dequant_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
    kn=$(grep -am1 '^\[PROF REGIME\]' "$raw" 2>/dev/null | tr -d '\r')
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
        echo "stage=$stage"
        echo "rc=$rc"
        echo "gate_rc=$gate_rc"
        echo "resets_before=$r0"
        echo "resets_after=$r1"
        echo "elapsed_s=$elapsed"
        echo "fault_lines=$fl"
        echo "fault_sample=$fs"
        echo "dequant_md5_expected=$(expect_dq_for_stage "$stage")"
        echo "dequant_md5_log=$dq_log"
        echo "binary_md5_local=$lm"
        echo "binary_md5_log=$rm"
        echo "regime_line=$kn"
        echo "prof_time_lines=$ntime"
        echo "prof_sum_lines=$nsum"
        echo "prof_refuse_lines=$nref"
        echo "prof_pipe_lines=$npipe"
        echo "prof_pipe_ok_lines=$npipok"
        echo "prof_pipe_refused_lines=$npipref"
        echo "strip_ok_lines=$nstripok"
        echo "lanes_ok_lines=$nlanesok"
        echo "verify_pass_lines=$nverpass"
        echo "verify_fail_lines=$nverfail"
        echo "raw_log=$raw"
        echo "console_log=$clog"
    } > "$rec"
}

rec_val() { # <arm> <stage> <field>
    local rec="$OUT/record_$1.$2.txt"
    if [ -f "$rec" ]; then
        sed -n "s/^$3=//p" "$rec" | head -1 | tr -d '\r'
    fi
}

run_one() { # <stage> <arm>
    local stage=$1 arm=$2
    local raw="$OUT/${arm}.${stage}.${REV}.log"
    local clog="$OUT/console_${arm}.${stage}.${REV}.log"
    if [ "$FORCE_ONE" != 1 ] && [ -f "$OUT/record_${arm}.${stage}.txt" ] && [ -f "$raw" ] && [ -f "$clog" ]; then
        if arm_gate "$stage" "$arm" "$raw" "$clog" >/dev/null 2>&1; then
            say "SKIP  $arm stage=$stage (already PASS: $raw)"
            return 0
        fi
    fi
    # md5 check of the local tree before launching this arm (catches a stale swap/restore)
    local cur_dq want_dq
    cur_dq="$(md5_of "$TREE/$DQ_REL")"
    want_dq="$(expect_dq_for_stage "$stage")"
    if [ "$cur_dq" != "$want_dq" ]; then
        say "STOP  $arm stage=$stage: tree $DQ_REL md5=$cur_dq != stage expected $want_dq"
        return 8
    fi
    drop_page_cache
    local r0 r1 rc=0 t0 elapsed fault=0
    r0=$(reset_count)
    t0=$(date +%s)
    say "ARM_START $arm stage=$stage resets_before=${r0:-?} dequant_md5=$cur_dq"
    local env_args=("H1477P_STAGE=$stage" "H1477P_EXPECT_DQ_MD5=$want_dq")
    [ -n "${H1477P_RUNS:-}" ] && env_args+=("H1477P_RUNS=$H1477P_RUNS")
    [ -n "${H1477P_WARMUP:-}" ] && env_args+=("H1477P_WARMUP=$H1477P_WARMUP")
    timeout "$TIMEOUT_S" bash docker-gaudi/run_device.sh --host "$HOST" --sync-check --build-dir "$TREE" -- \
        env "${env_args[@]}" bash /mnt/run_logs/h1477pipe_probe.sh "$arm" >"$clog" 2>&1 || rc=$?
    elapsed=$(( $(date +%s) - t0 ))
    r1=$(reset_count)
    grep -aqE "$FAULT_RE" "$clog" 2>/dev/null && fault=1
    local gate_rc=0 why=""
    if [ -s "$raw" ]; then
        if ! why=$(arm_gate "$stage" "$arm" "$raw" "$clog"); then gate_rc=1; fi
    else
        gate_rc=7; why="raw log missing/empty: $raw"
    fi
    write_record "$stage" "$arm" "$rc" "$r0" "$r1" "$elapsed" "$raw" "$clog" "$gate_rc"
    grep -aqE "$FAULT_RE" "$raw" 2>/dev/null && fault=1
    say "ARM_END $arm stage=$stage rc=$rc elapsed_s=$elapsed resets=${r0:-?}->${r1:-?} fault=$fault gate_rc=$gate_rc raw=$raw"
    if [ -z "$r0" ] || [ -z "$r1" ]; then
        say "STOP  $arm stage=$stage: reset count unavailable (before=${r0:-?} after=${r1:-?}); nothing further is launched"
        return 4
    fi
    if [ "$r0" != "$r1" ]; then
        say "STOP  $arm stage=$stage: card reset count changed ${r0} -> ${r1}; nothing further is launched"
        return 4
    fi
    if [ "$fault" != 0 ]; then
        say "STOP  $arm stage=$stage: hard fault line in raw/console log"
        return 6
    fi
    if [ "$rc" != 0 ]; then
        say "STOP  $arm stage=$stage: arm failed rc=$rc"
        return 1
    fi
    [ -s "$raw" ] || { say "STOP  $arm stage=$stage: raw log missing/empty after fetch ($raw)"; return 7; }
    if [ "$gate_rc" = 0 ]; then
        say "PASS  $arm stage=$stage time_lines=$(rec_val "$arm" "$stage" prof_time_lines) sum_lines=$(rec_val "$arm" "$stage" prof_sum_lines) pipe_lines=$(rec_val "$arm" "$stage" prof_pipe_lines) verify_pass=$(rec_val "$arm" "$stage" verify_pass_lines)"
        return 0
    fi
    say "STOP  $arm stage=$stage: gate FAIL: $why"
    return 1
}

summarize() {
    local sfile="$OUT/summary.txt"
    : > "$sfile"
    emit_s() { printf '%s\n' "$*" >> "$sfile"; printf '%s\n' "$*"; }
    emit_s "=== h1477pipe summary $(date -u +%FT%TZ) rev=$REV tree=$TREE ==="
    emit_s "dequant shipped md5=$DQ_SHIPPED_MD5 r4 md5=$DQ_R4_MD5"

    local a st raw
    emit_s ""
    emit_s "Regime (one line per arm/stage):"
    for st in shipped r4; do
        for a in "${GRID_ARMS[@]}"; do
            raw="$OUT/${a}.${st}.${REV}.log"
            if [ -s "$raw" ]; then
                emit_s "  $st/$a: $(grep -am1 '^\[PROF REGIME\]' "$raw" | tr -d '\r')"
            else
                emit_s "  $st/$a: NOT RUN (no raw log $raw)"
            fi
        done
    done

    emit_s ""
    emit_s "Strips and lanes ([PROF STRIPS]/[PROF LANES]):"
    for st in shipped r4; do
        for a in "${GRID_ARMS[@]}"; do
            raw="$OUT/${a}.${st}.${REV}.log"
            if [ -s "$raw" ]; then
                grep -aE '^\[PROF (STRIPS|LANES)\]' "$raw" | tr -d '\r' | sed "s/^/  $st\/$a: /"
            fi
        done
    done >> "$sfile"
    for st in shipped r4; do
        for a in "${GRID_ARMS[@]}"; do
            raw="$OUT/${a}.${st}.${REV}.log"
            if [ -s "$raw" ]; then
                grep -aE '^\[PROF (STRIPS|LANES)\]' "$raw" | tr -d '\r' | sed "s/^/  $st\/$a: /"
            fi
        done
    done

    emit_s ""
    emit_s "Correctness verify lines:"
    local have_ver=0
    for st in shipped r4; do
        raw="$OUT/grid_5120x1024.${st}.${REV}.log"
        if [ -s "$raw" ]; then
            grep -a '^\[PROF VERIFY\]' "$raw" | tr -d '\r' | sed "s/^/  $st: /" | tee -a "$sfile" >/dev/null
            grep -a '^\[PROF VERIFY\]' "$raw" | tr -d '\r' | sed "s/^/  $st: /"
            have_ver=1
            local vf vp
            vf=$(grep -ac '^\[PROF VERIFY\].*result=FAIL' "$raw" 2>/dev/null || true); vf=${vf:-0}
            vp=$(grep -ac '^\[PROF VERIFY\].*result=PASS' "$raw" 2>/dev/null || true); vp=${vp:-0}
            emit_s "  VERIFY_SUMMARY stage=$st pass=$vp fail=$vf"
        else
            emit_s "  stage=$st: NOT RUN (missing $raw)"
        fi
    done
    [ "$have_ver" = 1 ] || emit_s "  (no verify logs)"

    emit_s ""
    emit_s "Step table (us/run medians): stage | shape | n_tok | null | cast | dequant | mme | store | sum | chain | chain-sum | pct"
    local sum_lines=""
    for st in shipped r4; do
        for a in "${GRID_ARMS[@]}"; do
            raw="$OUT/${a}.${st}.${REV}.log"
            if [ -s "$raw" ]; then
                sum_lines="$sum_lines$(grep -a '^\[PROF SUM\]' "$raw" | tr -d '\r' | sed "s/^/[PROF SUM] stage=$st /"; echo)\n"
            else
                sum_lines="$sum_lines[PROF MISSING] stage=$st arm=$a (no raw log)\n"
            fi
        done
    done
    sum_lines="$(printf '%b' "$sum_lines")"
    printf '%s\n' "$sum_lines" | awk '
        /^\[PROF SUM\]/ {
            delete v
            for (i = 1; i <= NF; i++) if ($i ~ /=/) { split($i, a, "="); v[a[1]] = a[2] }
            printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s\n",
                v["stage"], v["shape"], v["n_tok"], v["null"], v["cast"], v["dequant"], v["mme"], v["store"], v["sum"], v["chain"], v["pct"]
        }
        /^\[PROF MISSING\]/ { print "  " $0 }
    ' | tee -a "$sfile" >/dev/null
    printf '%s\n' "$sum_lines" | awk '
        /^\[PROF SUM\]/ {
            delete v
            for (i = 1; i <= NF; i++) if ($i ~ /=/) { split($i, a, "="); v[a[1]] = a[2] }
            printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s\n",
                v["stage"], v["shape"], v["n_tok"], v["null"], v["cast"], v["dequant"], v["mme"], v["store"], v["sum"], v["chain"], v["pct"]
        }
        /^\[PROF MISSING\]/ { print "  " $0 }
    '

    emit_s ""
    emit_s "Pipeline table (us/run medians; vs chain and vs serialK in us and %):"
    emit_s "stage | process_arm | shape | n_tok | strip_rows | strips | arm | median_us | vs_chain_us | vs_chain_pct | vs_serialK_us | vs_serialK_pct | L_req | L_eff | mechanism"
    local pipe_all=""
    for st in shipped r4; do
        for a in "${GRID_ARMS[@]}"; do
            raw="$OUT/${a}.${st}.${REV}.log"
            if [ -s "$raw" ]; then
                pipe_all="$pipe_all$(printf '[PROF STAGE] stage=%s arm=%s\n' "$st" "$a"; grep -aE '^\[PROF (STRIPS|TIME|PIPE)\]' "$raw" | tr -d '\r'; echo)\n"
            fi
        done
    done
    pipe_all="$(printf '%b' "$pipe_all")"
    local pipe_tbl
    pipe_tbl="$(printf '%s\n' "$pipe_all" | awk '
        /^\[PROF STAGE\]/ {
            delete v
            for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
            curstage = v["stage"]; curarm = v["arm"]; srows = "-"; nstrips = "-"
        }
        /^\[PROF STRIPS\]/ {
            for (i = 1; i <= NF; i++) {
                if ($i ~ /^strip_rows=/) { split($i, a, "="); srows = a[2] }
                if ($i ~ /^K=/) { split($i, a, "="); nstrips = a[2] }
            }
        }
        /^\[PROF TIME\]/ {
            delete v
            for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
            k = curstage "|" curarm "|" v["shape"] "|" v["n_tok"];
            med[k "," v["arm"]] = v["median"];
            if (!(k in seen)) { seen[k] = 1; order[++nk] = k }
            stg[k] = curstage; proca[k] = curarm; shp[k] = v["shape"]; nt[k] = v["n_tok"];
            srows_map[k] = srows; nstrips_map[k] = nstrips;
        }
        /^\[PROF PIPE\]/ {
            if (index($0, " ok=1") > 0) {
                delete v
                for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
                k = curstage "|" curarm "|" v["shape"] "|" v["n_tok"];
                mech[k "," v["arm"]] = v["mechanism"];
                lreq[k "," v["arm"]] = v["L_req"];
                leff[k "," v["arm"]] = v["L_eff"];
            }
        }
        END {
            split("chain serialK pipeL1 pipeL2 pipeL3 pipeLK pipepair", arms, " ");
            for (i = 1; i <= nk; i++) {
                k = order[i];
                chain = med[k ",chain"] + 0;
                serial = med[k ",serialK"] + 0;
                for (j = 1; j <= 7; j++) {
                    arm = arms[j];
                    ka = k "," arm;
                    if (!(ka in med)) continue;
                    m = med[ka] + 0;
                    vc = "-"; pvc = "-"; vs = "-"; pvs = "-";
                    if (chain > 0) { vc = sprintf("%+.2f", m - chain); pvc = sprintf("%+.2f", (m - chain) / chain * 100.0); }
                    if (serial > 0) { vs = sprintf("%+.2f", m - serial); pvs = sprintf("%+.2f", (m - serial) / serial * 100.0); }
                    mch = (ka in mech) ? mech[ka] : "-";
                    lr = (ka in lreq) ? lreq[ka] : "-";
                    le = (ka in leff) ? leff[ka] : "-";
                    printf "  %s | %s | %s | %s | %s | %s | %s | %.2f | %s | %s | %s | %s | %s | %s | %s\n",
                        stg[k], proca[k], shp[k], nt[k], srows_map[k], nstrips_map[k], arm, m, vc, pvc, vs, pvs, lr, le, mch
                }
            }
        }')"
    if [ -n "$pipe_tbl" ]; then
        printf '%s\n' "$pipe_tbl" | tee -a "$sfile" >/dev/null
        printf '%s\n' "$pipe_tbl"
    else
        emit_s "  GRID_EMPTY: no pipeline rows found (empty-result guard)"
    fi

    emit_s ""
    emit_s "Pipe refusals ([PROF PIPE] ok=0): stage | shape | n_tok | arm | L_req | L_eff | reason"
    local ref_tbl=""
    for st in shipped r4; do
        for a in "${GRID_ARMS[@]}"; do
            raw="$OUT/${a}.${st}.${REV}.log"
            if [ -s "$raw" ]; then
                ref_tbl="$ref_tbl$(grep -a '^\[PROF PIPE\].* ok=0' "$raw" | tr -d '\r' | sed "s/^/[PROF PIPE] stage=$st /"; echo)\n"
            fi
        done
    done
    ref_tbl="$(printf '%b' "$ref_tbl")"
    if [ -n "$ref_tbl" ]; then
        printf '%s\n' "$ref_tbl" | awk '
            /^\[PROF PIPE\]/ {
                delete v
                for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
                printf "  %s | %s | %s | %s | %s | %s | %s\n", v["stage"], v["shape"], v["n_tok"], v["arm"], v["L_req"], v["L_eff"], v["reason"]
            }' | tee -a "$sfile" >/dev/null
        printf '%s\n' "$ref_tbl" | awk '
            /^\[PROF PIPE\]/ {
                delete v
                for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
                printf "  %s | %s | %s | %s | %s | %s | %s\n", v["stage"], v["shape"], v["n_tok"], v["arm"], v["L_req"], v["L_eff"], v["reason"]
            }'
    else
        emit_s "  (none)"
    fi

    emit_s ""
    emit_s "Resets and arms:"
    local first_b="" last_a="" anomalies="" rb ra
    for st in shipped r4; do
        for a in "${GRID_ARMS[@]}"; do
            if [ -f "$OUT/record_${a}.${st}.txt" ]; then
                rb=$(rec_val "$a" "$st" resets_before); ra=$(rec_val "$a" "$st" resets_after)
                [ -n "$first_b" ] || first_b="$rb"
                last_a="$ra"
                emit_s "  $st/$a: gate_rc=$(rec_val "$a" "$st" gate_rc) rc=$(rec_val "$a" "$st" rc) resets=${rb:-?}->${ra:-?} elapsed_s=$(rec_val "$a" "$st" elapsed_s) dq_md5=$(rec_val "$a" "$st" dequant_md5_log) time$(rec_val "$a" "$st" prof_time_lines) sum$(rec_val "$a" "$st" prof_sum_lines) pipe$(rec_val "$a" "$st" prof_pipe_lines)/ok$(rec_val "$a" "$st" prof_pipe_ok_lines)/ref$(rec_val "$a" "$st" prof_pipe_refused_lines) verify$(rec_val "$a" "$st" verify_pass_lines) raw=$OUT/${a}.${st}.${REV}.log"
                if [ -z "$rb" ] || [ -z "$ra" ] || [ "$rb" != "$ra" ]; then
                    anomalies="$anomalies $st/$a(${rb:-?}->${ra:-?})"
                fi
            else
                emit_s "  $st/$a: NOT RUN (no record)"
            fi
        done
    done
    emit_s "RESETS: first_before=${first_b:-?} last_after=${last_a:-?} anomalies=${anomalies:-none}"
    emit_s "summary written: $sfile"
}

if [ "$STAGE" = summary ]; then
    summarize
    exit 0
fi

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
CUR_STAGE=""
for entry in "${PLAN[@]}"; do
    st="${entry%%:*}"
    arm="${entry#*:}"
    if [ "$st" != "$CUR_STAGE" ]; then
        restore_dequant || { FAIL_CODE=8; break; }
        stage_setup "$st" || { FAIL_CODE=8; break; }
        CUR_STAGE="$st"
    fi
    run_one "$st" "$arm" || { FAIL_CODE=$?; break; }
done
if ! restore_dequant; then
    FAIL_CODE=8
    say "STOP: dequant restore failed after the plan"
fi
summarize || true
if [ "$RESTORE_FAILED" != 0 ]; then
    FAIL_CODE=8
fi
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
