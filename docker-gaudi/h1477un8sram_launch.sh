#!/bin/bash
# h1477un8sram_launch.sh -- dev-box launcher for the Q8_0 dequant un8 probe
# body (dequant_q8_0_f16_un8, manual 8-window) vs r2 product control
# (dequant_q8_0_f16) into SRAM (dequant_sram) vs HBM (dequant), via
# gaudi-bringup q8_strip_profile.
#
# COMPOSITE TREE build_gaudi_h1477_un8sram (NOT a git-rev build): cloned from
# build_gaudi_h1477_abl2 (rung b47226900b: gaudi-bringup
# 833faebf01293547a953a7f895480656, libggml-gaudi.so
# dc6e692cad14c486761f591f6fda6469) with two kernel objects dropped in from
# build_gaudi_h1477un (source worktree llama.cpp-h1477un @ 677763801b):
#   control: kernels/dequant_q8_0_f16_gaudi2.o     md5 095440575458ea232ac6e99d281cc49c (r2)
#   un8:     kernels/dequant_q8_0_f16_un8_gaudi2.o md5 55ebe41742c5d32639c85b0b2c86064a
# (+ matching .spill.txt; the un8 object is 34 VRF, 0 spill VLM/SLM). Runtime
# libs/LUTs copied from build_gaudi (md5s pinned below). Never overwrites the
# original build_gaudi_h1477_abl2 / build_gaudi_h1477_mac trees.
#
# Plan: 20 device processes (one fresh gaudi-bringup process per cell), K=5120,
# n_tok=2, shape-major with 2 interleaved passes per shape:
#   for N in 2048 4096:
#     verify cells (verification block ON, runs=1 warmup=0, tag v0):
#       control N sram verify v0        un8 N sram verify v0
#       -> the sram verify line `check=dequant_sram result=PASS
#          mismatches=0 hbm_mismatches=0` proves un8/control SRAM output is
#          bit-identical to the same kernel's HBM output (refreshed in the
#          same process); `mismatches=0` is the host-reference check under the
#          r2 tolerance (reference -0.0 -> +0.0 allowed, counted separately)
#     timed pass 1 (GAUDI_PROF_NOVERIFY=1, tag p1):
#       control sram, control hbm, un8 sram, un8 hbm
#     timed pass 2 (GAUDI_PROF_NOVERIFY=1, tag p2): same order
#   Timed runs: N=4096 runs=50, N=2048 runs=30, warmup=5 (overridable below).
#   The rung's timing loop is independent of the verify block (verify runs
#   before timing); timed cells use NOVERIFY=1 for clean uniform arms.
#
#   GAUDI_PROF_DQ_KERNEL names the ELF the rung launches for BOTH the dequant
#   arm (HBM) and the dequant_sram arm (SRAM), and for the check=dequant HBM
#   refresh inside the dequant_sram verify block.
#
# Lock: /tmp/gaudi_card.lock on the card host (the shared lock), taken with
# mkdir before the first run and released with rmdir in a trap on every exit
# path; never removes a lock it did not create. Polls every 30 s up to 3600 s
# (60 min); the lock must be absent AND the card idle (no containers, no peer
# model/test processes) for 10 consecutive seconds before mkdir, and the card
# is re-checked right after it is acquired (if busy, we rmdir OUR lock and
# resume waiting). Nothing is synced or uploaded before the lock is ours. All
# ssh calls inside loops use ssh -n. The reset count is measured fresh under
# the lock (baseline currently 1) and every arm fails-stop on any change vs
# baseline or within the arm.
#
# Remote dir: ~/gaudi-device-un8sram (isolated; never ~/gaudi-device).
# Compose project: gaudi-un8sram, passed to run_device.sh as
# --env COMPOSE_PROJECT_NAME=gaudi-un8sram (docker compose v2 honours the env
# var; docker-compose-run.yml has no top-level name), so peers' compose
# projects/containers do not collide. run_device.sh mounts
# <remote>/build_gaudi at /mnt/build_gaudi and <remote>/run_logs at
# /mnt/run_logs; the probe writes run_logs/gaudi/h1477un8sram/ and the fetch
# lands it in run_logs/gaudi/device/h1477un8sram/.
#
# Preflight: uploads the probe, syncs the tree once through run_device.sh with
# --sync-check and runs `probe preflight` inside the container; all 10 runtime
# files (libs, LUTs, gaudi-bringup, libggml-gaudi.so, product/un8/cast
# objects) must match the local tree AND the pinned composite md5s before any
# arm runs.
#
# Exit codes: 0 complete, 1 arm failed / gate FAIL, 2 usage, 3 card busy,
# 4 card reset / reset count unreadable, 5 lock not acquired, 6 hard fault,
# 7 raw log missing.
#
# Env: H1477UN8SRAM_HOST (chraac@192.168.1.115), H1477UN8SRAM_TREE
# (build_gaudi_h1477_un8sram), H1477UN8SRAM_OUT
# (run_logs/gaudi/device/h1477un8sram), H1477UN8SRAM_REMOTE_DIR
# (~/gaudi-device-un8sram), H1477UN8SRAM_COMPOSE_PROJECT (gaudi-un8sram),
# H1477UN8SRAM_LOCK_WAIT_S (3600), H1477UN8SRAM_LOCK_POLL_S (30),
# H1477UN8SRAM_TIMEOUT_S (1800), H1477UN8SRAM_NO_SKIP (0),
# H1477UN8SRAM_RUNS_N2048 (30), H1477UN8SRAM_RUNS_N4096 (50),
# H1477UN8SRAM_WARMUP (5).
#
# usage: bash docker-gaudi/h1477un8sram_launch.sh <list|preflight|all|one <arm>|summary>
set -u
cd "$(dirname "$0")/.." || exit 1

HOST="${H1477UN8SRAM_HOST:-chraac@192.168.1.115}"
TREE_ARG="${H1477UN8SRAM_TREE:-build_gaudi_h1477_un8sram}"
OUT="${H1477UN8SRAM_OUT:-run_logs/gaudi/device/h1477un8sram}"
REMOTE_DIR="${H1477UN8SRAM_REMOTE_DIR:-~/gaudi-device-un8sram}"
COMPOSE_PROJECT="${H1477UN8SRAM_COMPOSE_PROJECT:-gaudi-un8sram}"
LOG="$OUT/launch.log"
PROBE_LOCAL="docker-gaudi/h1477un8sram_probe.sh"
LOCK_WAIT_S="${H1477UN8SRAM_LOCK_WAIT_S:-3600}"
LOCK_POLL_S="${H1477UN8SRAM_LOCK_POLL_S:-30}"
TIMEOUT_S="${H1477UN8SRAM_TIMEOUT_S:-1800}"
RUNS_N2048="${H1477UN8SRAM_RUNS_N2048:-30}"
RUNS_N4096="${H1477UN8SRAM_RUNS_N4096:-50}"
WARMUP="${H1477UN8SRAM_WARMUP:-5}"
# shared /tmp lock on the card host; per-invocation note: the lock name is the
# shared contract with the other gaudi sessions.
LOCK_PATH="/tmp/gaudi_card.lock"

K=5120
BODIES=(control un8)
NS=(2048 4096)

# Pinned composite tree md5s (see h1477un8sram_rev.txt in the tree).
PIN_BRINGUP="833faebf01293547a953a7f895480656"
PIN_LIBGAUDI="dc6e692cad14c486761f591f6fda6469"
PIN_LIBSCAL="c129c138ad9df07dd62014fc3d47c62b"
PIN_LIBHL="0afab21ba68226c71d8489da66a609a4"
PIN_LUT="f1af3039183cfc49dccd48fc14bea483"
PIN_LUT32="b5de768aa9e215d7f063d477a32e02a8"
PIN_PROD="095440575458ea232ac6e99d281cc49c"
PIN_UN8="55ebe41742c5d32639c85b0b2c86064a"
PIN_CAST_OUT="0a8361745efad2c1e955625d05d2064c"
PIN_CAST_IN="0f055898b6b785c71fd49c6b937c19d2"
MD5_FILES="gaudi-bringup libggml-gaudi.so libscal.so libhl_logger.so kernels/dequant_q8_0_f16_gaudi2.o kernels/cast_f32_to_f16_gaudi2.o kernels/cast_f16_to_f32_gaudi2.o kernels/dequant_q8_0_f16_un8_gaudi2.o"

arm_of() { echo "${1}_${2}x${3}_${4}_${5}_${6}"; }
build_plan() {
    PLAN=()
    local b n p
    for n in "${NS[@]}"; do
        # verification cells: one SRAM arm per body per N with verify ON
        for b in control un8; do PLAN+=("${b}:${n}:${K}:sram:verify:v0"); done
        # two interleaved timed passes = shape-major; controls first, then un8
        for p in p1 p2; do
            for b in control un8; do
                PLAN+=("${b}:${n}:${K}:sram:timed:${p}")
                PLAN+=("${b}:${n}:${K}:hbm:timed:${p}")
            done
        done
    done
}
build_plan

runs_for_n() { # <N> -> runs for timed cells
    case "$1" in
        2048) echo "$RUNS_N2048" ;;
        4096) echo "$RUNS_N4096" ;;
        *) echo 20 ;;
    esac
}
kernel_for_body() { case "$1" in control) echo dequant_q8_0_f16 ;; un8) echo dequant_q8_0_f16_un8 ;; esac; }
pin_for_body() { case "$1" in control) echo "$PIN_PROD" ;; un8) echo "$PIN_UN8" ;; esac; }

FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|Going to reset|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed|DEVICE FAULT'

STAGE="${1:-}"
FORCE_ONE=0
usage() {
    cat >&2 <<'EOF'
usage: h1477un8sram_launch.sh <list|preflight|all|one <arm>|summary>
  list       print the 20-arm plan (shape-major: verify cells + 2 timed passes; SRAM vs HBM)
  preflight  lock the card, upload the probe, sync the composite tree and check all md5s (no arm runs)
  all        run the full plan (20 fresh device processes)
  one <arm>  run one arm, e.g. un8_4096x5120_sram_timed_p1 or un8_2048x5120_sram_verify_v0
  summary    rebuild run_logs/gaudi/device/h1477un8sram/summary.txt from raw logs
EOF
    exit 2
}
print_list() {
    local pe b n k t m g a r w vexp
    echo "h1477un8sram_launch.sh plan ($((${#PLAN[@]})) arms; one fresh process per arm; COMPOSITE tree build_gaudi_h1477_un8sram (rung b47226900b + un8 55ebe417 / prod 09544057 objects); remote_dir $REMOTE_DIR; compose project $COMPOSE_PROJECT):"
    for pe in "${PLAN[@]}"; do
        IFS=':' read -r b n k t m g <<<"$pe"
        a="$(arm_of "$b" "$n" "$k" "$t" "$m" "$g")"
        if [ "$m" = verify ]; then r=1; w=0; vexp=run; else r="$(runs_for_n "$n")"; w="$WARMUP"; vexp=skip; fi
        printf "  %-32s body=%-7s kernel=%-22s N=%-5s K=%s target=%-4s mode=%-6s tag=%s verify=%s runs=%s warmup=%s\n" \
            "$a" "$b" "$(kernel_for_body "$b")" "$n" "$k" "$t" "$m" "$g" "$vexp" "$r" "$w"
    done
    echo "logs: $OUT/{<arm>.<rev>.log,record_<arm>.txt,summary.txt}"
    echo "run_device line per arm: bash docker-gaudi/run_device.sh --host <host> --remote-dir $REMOTE_DIR --sync-check --build-dir <tree> --env COMPOSE_PROJECT_NAME=$COMPOSE_PROJECT -- env H1477UN8SRAM_EXPECT_MD5=<pinned md5> bash /mnt/run_logs/h1477un8sram_probe.sh <body> <N> 5120 <hbm|sram> <verify|timed> <runs> <warmup> <tag>"
    echo "SRAM window N*K*2: N=2048 20 MiB, N=4096 40 MiB (fits the 48 MiB aperture; N=17408 178 MB NEVER fits and is not in the plan)"
}
case "$STAGE" in
    list) print_list; exit 0 ;;
    preflight|all) ;;
    one)
        [ -n "${2:-}" ] || usage
        found=0
        for pe in "${PLAN[@]}"; do
            IFS=':' read -r b n k t m g <<<"$pe"
            if [ "$(arm_of "$b" "$n" "$k" "$t" "$m" "$g")" = "$2" ]; then found=1; fi
        done
        [ "$found" = 1 ] || usage
        ONE_ARM="$2"; FORCE_ONE=1 ;;
    summary) ;;
    *) usage ;;
esac
if [ "${H1477UN8SRAM_NO_SKIP:-0}" = 1 ]; then FORCE_ONE=1; fi

die() { echo "h1477un8sram_launch: $*" >&2; exit 1; }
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
REQ_FILES="gaudi-bringup test-backend-ops libggml-gaudi.so libscal.so libhl_logger.so kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin kernels/dequant_q8_0_f16_gaudi2.o kernels/dequant_q8_0_f16_un8_gaudi2.o kernels/dequant_q8_0_f16_un8_gaudi2.spill.txt kernels/cast_f32_to_f16_gaudi2.o kernels/cast_f16_to_f32_gaudi2.o"
for f in $REQ_FILES; do
    [ -f "$TREE/$f" ] || die "build tree $TREE lacks $f"
done
[ -f "$TREE/h1477un8sram_rev.txt" ] || die "build tree $TREE lacks h1477un8sram_rev.txt"
REV_RAW="$(head -n 1 "$TREE/h1477un8sram_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV_RAW" ] || die "build tree $TREE rev file is blank"
REV="$(printf '%s' "$REV_RAW" | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV=unknown
for _s in q8_strip_profile dequant_sram GAUDI_PROF_DQ_KERNEL GAUDI_PROF_NOVERIFY hbm_mismatches; do
    c=$(grep -ao "$_s" "$TREE/gaudi-bringup" 2>/dev/null | wc -l | tr -d ' \r\n')
    [ "${c:-0}" -gt 0 ] || die "$TREE/gaudi-bringup lacks '$_s' -- wrong binary"
done

mkdir -p "$OUT" || die "cannot create $OUT"
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
md5_of() { md5sum "$1" 2>/dev/null | awk '{print $1}' | tr -d '\r\n'; }

# Pin every composite-tree file locally so a drifted or wrong tree stops here.
check_local_pins() {
    local bad=0 rel got want
    for rel in gaudi-bringup:${PIN_BRINGUP} libggml-gaudi.so:${PIN_LIBGAUDI} libscal.so:${PIN_LIBSCAL} libhl_logger.so:${PIN_LIBHL} kernels/tpc_func_lut.bin:${PIN_LUT} kernels/tpc_func_lut32.bin:${PIN_LUT32} kernels/dequant_q8_0_f16_gaudi2.o:${PIN_PROD} kernels/dequant_q8_0_f16_un8_gaudi2.o:${PIN_UN8} kernels/cast_f32_to_f16_gaudi2.o:${PIN_CAST_OUT} kernels/cast_f16_to_f32_gaudi2.o:${PIN_CAST_IN}; do
        got="$(md5_of "$TREE/${rel%:*}")"
        want="${rel##*:}"
        if [ "$got" != "$want" ]; then
            say "LOCAL PIN MISMATCH ${rel%:*}: actual=${got:-missing} pinned=${want}"
            bad=$((bad + 1))
        fi
    done
    if [ "$bad" != 0 ]; then
        say "STOP: local tree $TREE is not the pinned composite tree ($bad files differ)"
        return 1
    fi
    return 0
}
if [ "$STAGE" != summary ]; then
    check_local_pins || exit 1
else
    check_local_pins || true
fi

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
    ssh -n -o ConnectTimeout=180 -o BatchMode=yes "$HOST" "REMOTE_ROOT='$_remote_dir' python3 -c '
import os
root = os.environ[\"REMOTE_ROOT\"]
for base, dirs, files in os.walk(root):
    for f in files:
        p = os.path.join(base, f)
        try:
            fd = os.open(p, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except OSError:
            pass
'" 2>/dev/null
}

OUR_LOCK=0
lock_release() {
    if [ "$OUR_LOCK" = 1 ]; then
        sshqn "rmdir $LOCK_PATH 2>/dev/null || true" >/dev/null 2>&1
        OUR_LOCK=0
    fi
}
lock_acquire() {
    # Coordinator rule: only take the card once /tmp/gaudi_card.lock is absent
    # AND docker ps -q == 0 AND no card processes for 10 consecutive seconds;
    # poll every 30 s, bounded to LOCK_WAIT_S (default 3600 s). Nothing is
    # synced or uploaded before the lock is ours.
    local waited=0 ans why why2
    while :; do
        if [ "$waited" -ge "$LOCK_WAIT_S" ]; then
            say "STOP: lock/card not free after ${LOCK_WAIT_S}s; not taking the card"
            return 1
        fi
        why=$(card_busy)
        if [ -n "$why" ]; then
            say "WAIT: card busy before lock ($why); polling (waited ${waited}s, limit ${LOCK_WAIT_S}s, poll ${LOCK_POLL_S}s)"
            sleep "$LOCK_POLL_S"; waited=$((waited + LOCK_POLL_S))
            continue
        fi
        ans=$(sshqn "if [ ! -e $LOCK_PATH ]; then echo FREE; else echo HELD; fi" 2>/dev/null | tr -d '\r' | tail -1)
        if [ "$ans" != FREE ]; then
            say "WAIT: lock probe says '${ans:-unknown}'; polling (waited ${waited}s, limit ${LOCK_WAIT_S}s, poll ${LOCK_POLL_S}s)"
            sleep "$LOCK_POLL_S"; waited=$((waited + LOCK_POLL_S))
            continue
        fi
        say "IDLE: lock absent and card idle; confirming 10 s stability before mkdir (waited ${waited}s)"
        sleep 10; waited=$((waited + 10))
        why2=$(card_busy)
        ans=$(sshqn "if [ ! -e $LOCK_PATH ]; then echo FREE; else echo HELD; fi" 2>/dev/null | tr -d '\r' | tail -1)
        if [ -n "$why2" ] || [ "$ans" != FREE ]; then
            say "WAIT: idle check broke after 10 s (busy='${why2:-none}' lock=${ans:-unknown}); re-polling"
            sleep "$LOCK_POLL_S"; waited=$((waited + LOCK_POLL_S))
            continue
        fi
        ans=$(sshqn "if [ ! -e $LOCK_PATH ]; then mkdir $LOCK_PATH 2>/dev/null && echo GOT || echo RACE; else echo HELD; fi" 2>/dev/null | tr -d '\r' | tail -1)
        case "$ans" in
            GOT)
                OUR_LOCK=1
                why=$(card_busy)
                if [ -n "$why" ]; then
                    say "WAIT: card busy right after acquiring lock ($why); releasing own lock and waiting"
                    lock_release
                    sleep "$LOCK_POLL_S"; waited=$((waited + LOCK_POLL_S))
                    continue
                fi
                return 0 ;;
            RACE|HELD|*)
                say "WAIT: lock attempt result '${ans:-unknown}'; polling (waited ${waited}s)"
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
    case "$abs" in */run_logs|*/build_gaudi) say "STOP: refusing remote dir '$abs' (must be the isolated ~/gaudi-device-un8sram root)"; return 1 ;; esac
    case "$abs" in */gaudi-device-un8sram) ;; *) say "STOP: remote dir '$abs' is not the isolated ~/gaudi-device-un8sram"; return 1 ;; esac
    _remote_dir="$abs"
    _remote_logs="$_remote_dir/run_logs"
    return 0
}
upload_probe() {
    sshqn "mkdir -p $_remote_logs" >/dev/null 2>&1 || return 1
    sshq "cat > $_remote_logs/h1477un8sram_probe.sh" < "$PROBE_LOCAL" || return 1
    local lm rm
    lm=$(md5sum "$PROBE_LOCAL" | awk '{print $1}')
    rm=$(sshqn "md5sum $_remote_logs/h1477un8sram_probe.sh" 2>/dev/null | awk '{print $1}' | tr -d '\r' | tail -1)
    [ "$lm" = "$rm" ] || { say "STOP: probe upload md5 mismatch local=$lm remote=$rm"; return 1; }
    return 0
}

local_md5_list() {
    ( cd "$TREE" && md5sum $MD5_FILES 2>/dev/null \
        | awk '{print $1}' | tr '\n' ' ' | sed 's/ *$//' )
}
raw_md5_list() {
    grep -a '^binary_md5:' "$1" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -8 \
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
    say "PREFLIGHT sync+verify tree=$TREE via run_device (container preflight, compose project=$COMPOSE_PROJECT)"
    sshqn "rm -f $_remote_dir/.sync_hash" >/dev/null 2>&1 || true
    local out="$OUT/preflight.log" rc=0
    timeout 900 bash docker-gaudi/run_device.sh --host "$HOST" --remote-dir "$_remote_dir" --sync-check --build-dir "$TREE" \
        --env "COMPOSE_PROJECT_NAME=$COMPOSE_PROJECT" -- \
        env H1477UN8SRAM_TREE=/mnt/build_gaudi bash /mnt/run_logs/h1477un8sram_probe.sh preflight >"$out" 2>&1 || rc=$?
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
    if [ "$bad" != 0 ] || [ "$n" -ne 10 ]; then
        say "STOP: preflight runtime/object md5 gate failed (checked=$n bad=$bad, want 10 files) ($out)"
        return 1
    fi
    say "PREFLIGHT OK: $n runtime/object files verified after sync, md5 == local and pinned ($out)"
    return 0
}

arm_parse() {
    local arm="$1" rest tgt body shape n k
    ABODY=""; AN=""; AK=""; ATGT=""; AMODE=""; ATAG=""; ASHAPE=""
    ATAG="${arm##*_}"; rest="${arm%_*}"
    AMODE="${rest##*_}"; rest="${rest%_*}"
    ATGT="${rest##*_}"; rest="${rest%_*}"
    ASHAPE="${rest##*_}"; body="${rest%_*}"
    case "$ASHAPE" in *x*) ;; *) return 1 ;; esac
    n="${ASHAPE%x*}"; k="${ASHAPE#*x}"
    case "$n" in ''|*[!0-9]*) return 1 ;; esac
    case "$k" in ''|*[!0-9]*) return 1 ;; esac
    case "$body" in control|un8) ;; *) return 1 ;; esac
    case "$ATGT" in hbm|sram) ;; *) return 1 ;; esac
    case "$AMODE" in verify|timed) ;; *) return 1 ;; esac
    case "$ATAG" in ''|*[!A-Za-z0-9._-]*) return 1 ;; esac
    ABODY="$body"; AN="$n"; AK="$k"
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
    local kernel want_md5 dq_local
    kernel="$(kernel_for_body "$ABODY")"
    want_md5="$(pin_for_body "$ABODY")"
    dq_local="$(md5_of "$TREE/kernels/${kernel}_gaudi2.o")"
    [ "$dq_local" = "$want_md5" ] || { echo "local object md5 '$dq_local' != pinned '$want_md5' for $kernel"; return 1; }
    grep -aq "^kernel_dequant: ${kernel}$" "$raw" || { echo "kernel_dequant header != '$kernel'"; return 1; }
    grep -aqE "^\[PROF REGIME\].*kernel_dequant=${kernel}( |$)" "$raw" || { echo "[PROF REGIME] kernel_dequant != '$kernel'"; return 1; }
    local vexp exp_ver exp_sram
    if [ "$AMODE" = verify ]; then
        vexp=run
        if [ "$ATGT" = sram ]; then exp_ver=7; else exp_ver=4; fi
    else
        vexp=skip; exp_ver=0
    fi
    if [ "$ATGT" = sram ]; then exp_sram=1; else exp_sram=0; fi
    grep -aqE "^\[PROF DQ\] kernel_dequant=${kernel} verify=${vexp}( |$)" "$raw" || { echo "[PROF DQ] kernel/verify != '$kernel'/'$vexp'"; return 1; }
    local md5log exp_log dq_sum
    md5log=$(grep -a '^kernel_object_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
    [ "$md5log" = "$want_md5" ] || { echo "header kernel_object_md5 '$md5log' != pinned '$want_md5'"; return 1; }
    exp_log=$(grep -a '^pinned_kernel_object_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
    [ "$exp_log" = "$want_md5" ] || { echo "header pinned_kernel_object_md5 '$exp_log' != pinned '$want_md5'"; return 1; }
    dq_sum=$(grep -a 'dequant_md5 actual=' "$raw" 2>/dev/null | head -1 | sed -n 's/.*actual=\([0-9a-f]*\) expect=\([0-9a-f]*\) match=\([01]\).*/\1 \2 \3/p')
    [ "$dq_sum" = "$want_md5 $want_md5 1" ] || { echo "probe dequant_md5 line '$dq_sum' != '$want_md5 $want_md5 1'"; return 1; }
    local lm rm ll rl
    lm="$(local_md5_list)"; rm="$(raw_md5_list "$raw")"
    [ -n "$lm" ] && [ "$lm" = "$rm" ] || { echo "binary md5 mismatch (local '$lm' remote '$rm')"; return 1; }
    ll="$(local_luts_md5)"; rl="$(raw_luts_md5 "$raw")"
    [ -n "$ll" ] && [ "$ll" = "$rl" ] || { echo "luts md5 mismatch (local '$ll' remote '$rl')"; return 1; }
    local ntime nmme nsum nref nsram nverpass nverfail nverall ndq nrefc
    ntime=$(prof_count "$raw" '[PROF TIME]')
    nmme=$(prof_count "$raw" '[PROF MME]')
    nsum=$(prof_count "$raw" '[PROF SUM]')
    nref=$(prof_count "$raw" '[PROF REFUSE]')
    nsram=$(awk '/^--- SUMMARY /{exit} /^\[PROF SRAM\] base=0x[1-9a-fA-F]/{n++} END{print n+0}' "$raw" 2>/dev/null)
    nverpass=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=PASS' | wc -l | tr -d ' ')
    nverfail=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=FAIL' | wc -l | tr -d ' ')
    nverall=$(prof_grep "$raw" '^\[PROF VERIFY\]' | wc -l | tr -d ' ')
    ndq=0; nrefc=0
    if [ "$AMODE" = verify ]; then
        ndq=$(prof_grep "$raw" '^\[PROF VERIFY\].*check=dequant result=PASS.*mismatches=0 ' | wc -l | tr -d ' ')
        if [ "$ATGT" = sram ]; then
            nrefc=$(prof_grep "$raw" '^\[PROF VERIFY\].*check=dequant_sram result=PASS.*mismatches=0 hbm_mismatches=0' | wc -l | tr -d ' ')
        else
            nrefc=1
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
    if [ "$AMODE" = verify ]; then
        [ "$ndq" -eq 1 ] || { echo "check=dequant PASS mismatches=0 lines=$ndq (want 1)"; return 1; }
        [ "$nrefc" -eq 1 ] || { echo "check=dequant_sram PASS mismatches=0 hbm_mismatches=0 lines=$nrefc (want 1)"; return 1; }
    fi
    return 0
}

write_record() { # <arm> <rc> <r0> <r1> <elapsed> <raw> <clog> <gate_rc>
    local arm=$1 rc=$2 r0=$3 r1=$4 elapsed=$5 raw=$6 clog=$7 gate_rc=$8
    arm_parse "$arm"
    local rec kernel want_md5 ntime nmme nsum nref nsram nverpass nverfail ndq nrefc lm rm ll rl kmd dq_act fl=0 fs=""
    rec="$(rec_path "$arm")"
    kernel="$(kernel_for_body "$ABODY")"
    want_md5="$(pin_for_body "$ABODY")"
    ntime=$(prof_count "$raw" '[PROF TIME]')
    nmme=$(prof_count "$raw" '[PROF MME]')
    nsum=$(prof_count "$raw" '[PROF SUM]')
    nref=$(prof_count "$raw" '[PROF REFUSE]')
    nsram=$(awk '/^--- SUMMARY /{exit} /^\[PROF SRAM\] base=0x[1-9a-fA-F]/{n++} END{print n+0}' "$raw" 2>/dev/null)
    nverpass=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=PASS' | wc -l | tr -d ' ')
    nverfail=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=FAIL' | wc -l | tr -d ' ')
    ndq=$(prof_grep "$raw" '^\[PROF VERIFY\].*check=dequant result=PASS' | wc -l | tr -d ' ')
    nrefc=$(prof_grep "$raw" '^\[PROF VERIFY\].*check=dequant_sram result=PASS.*hbm_mismatches=0' | wc -l | tr -d ' ')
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
        echo "mode=$AMODE"
        echo "tag=$ATAG"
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
        echo "kernel_object_md5_pinned=$want_md5"
        echo "dequant_md5_probe=$dq_act"
        echo "prof_time_lines=$ntime"
        echo "prof_mme_lines=$nmme"
        echo "prof_sum_lines=$nsum"
        echo "prof_refuse_lines=$nref"
        echo "sram_lines=$nsram"
        echo "verify_pass_lines=$nverpass"
        echo "verify_fail_lines=$nverfail"
        echo "check_dequant_ok_lines=$ndq"
        echo "check_dequant_sram_ok_lines=$nrefc"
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

BASE_RESETS=""
run_one() { # <arm>
    local arm=$1
    arm_parse "$arm" || { say "STOP: bad arm '$arm'"; return 2; }
    local body=$ABODY n=$AN k=$AK tgt=$ATGT mode=$AMODE tag=$ATAG
    local kernel want_md5 runs warm
    kernel="$(kernel_for_body "$body")"
    want_md5="$(pin_for_body "$body")"
    if [ "$mode" = verify ]; then runs=1; warm=0; else runs="$(runs_for_n "$n")"; warm="$WARMUP"; fi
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
    [ "$cur_md5" = "$want_md5" ] || { say "STOP  $arm: local object md5 '$cur_md5' != pinned '$want_md5' kernels/${kernel}_gaudi2.o"; return 8; }
    drop_page_cache
    local r0 r1 rc=0 t0 elapsed fault=0
    r0=$(reset_count)
    if [ -z "$r0" ]; then say "STOP  $arm: reset count unavailable before arm"; return 4; fi
    if [ -z "$BASE_RESETS" ]; then
        BASE_RESETS="$r0"
        say "RESET_BASELINE $BASE_RESETS (measured fresh under lock)"
    fi
    if [ "$r0" != "$BASE_RESETS" ]; then
        say "STOP  $arm: reset count changed from plan baseline ${BASE_RESETS} to ${r0}; nothing further is launched"
        return 4
    fi
    t0=$(date +%s)
    say "ARM_START $arm body=$body N=$n K=$k target=$tgt mode=$mode tag=$tag kernel=$kernel object_md5=$cur_md5 runs=$runs warmup=$warm resets_before=$r0"
    local env_args=("H1477UN8SRAM_EXPECT_MD5=$cur_md5")
    timeout "$TIMEOUT_S" bash docker-gaudi/run_device.sh --host "$HOST" --remote-dir "$_remote_dir" --sync-check --build-dir "$TREE" \
        --env "COMPOSE_PROJECT_NAME=$COMPOSE_PROJECT" -- \
        env "${env_args[@]}" bash /mnt/run_logs/h1477un8sram_probe.sh "$body" "$n" "$k" "$tgt" "$mode" "$runs" "$warm" "$tag" >"$clog" 2>&1 || rc=$?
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
    if [ -z "$r1" ]; then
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
        say "PASS  $arm kernel=$kernel md5=$(rec_val "$arm" kernel_object_md5_log) verify_pass=$(rec_val "$arm" verify_pass_lines) time_lines=$(rec_val "$arm" prof_time_lines) check_dequant=$(rec_val "$arm" check_dequant_ok_lines) check_dequant_sram=$(rec_val "$arm" check_dequant_sram_ok_lines)"
        return 0
    fi
    say "STOP  $arm: gate FAIL: $why"
    return 1
}

summarize() {
    local sfile="$OUT/summary.txt"
    : > "$sfile"
    emit_s() { printf '%s\n' "$*" >> "$sfile"; printf '%s\n' "$*"; }
    emit_s "=== h1477un8sram summary $(date -u +%FT%TZ) rev=$REV tree=$TREE ==="
    emit_s "COMPOSITE tree: rung b47226900b gaudi-bringup/libggml-gaudi.so + un8 object 55ebe41742c5d32639c85b0b2c86064a and r2 product object 095440575458ea232ac6e99d281cc49c from build_gaudi_h1477un; not a single git-rev build"
    emit_s "plan: shape-major; N=2048,4096 K=5120 n_tok=2; per N: verify cells control/un8 sram (verify ON, tag v0), then timed passes p1,p2 each [control sram, control hbm, un8 sram, un8 hbm] with GAUDI_PROF_NOVERIFY=1"
    emit_s "timed runs: N=2048 runs=$RUNS_N2048, N=4096 runs=$RUNS_N4096, warmup=$WARMUP; verify cells runs=1 warmup=0 (timing ignored)"
    emit_s "verify: check=dequant_sram result=PASS mismatches=0 hbm_mismatches=0 proves SRAM output == HBM output bit-for-bit (same kernel, HBM refreshed in-process); mismatches=0 is the host ref under r2 tolerance (-0 -> +0 counted in negzero_to_poszero); check=dequant result=PASS mismatches=0 is the HBM host-ref line"
    emit_s "bytes: read q+d = N*K*17/16, write f16 = 2*N*K; rates over median"

    local tsv="$OUT/.un8_rows.$$"
    : > "$tsv"
    local pe b n k t m g a raw runs warm
    for pe in "${PLAN[@]}"; do
        IFS=':' read -r b n k t m g <<<"$pe"
        a="$(arm_of "$b" "$n" "$k" "$t" "$m" "$g")"
        raw="$OUT/$(log_name "$a")"
        [ -s "$raw" ] || continue
        if [ "$m" = verify ]; then runs=1; warm=0; else runs="$(runs_for_n "$n")"; warm="$WARMUP"; fi
        awk -v body="$b" -v tgt="$t" -v mode="$m" -v tag="$g" -v arm="$a" -v runs="$runs" -v warm="$warm" '
            /^--- SUMMARY /{exit}
            /^\[PROF TIME\]/ {
                delete v
                for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
                N = v["N"] + 0; K = v["K"] + 0; med = v["median"] + 0
                rdb = N * K * 17.0 / 16.0; wrb = 2.0 * N * K
                rg = med > 0 ? rdb / med / 1000.0 : 0
                wg = med > 0 ? wrb / med / 1000.0 : 0
                ag = med > 0 ? (rdb + wrb) / med / 1000.0 : 0
                printf "%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%.0f|%.0f|%.2f|%.2f|%.2f\n",
                    body, v["shape"], tgt, mode, tag, arm, v["median"], v["min"], v["max"], runs, warm, rdb, wrb, rg, wg, ag
            }' "$raw" >> "$tsv"
    done

    emit_s ""
    emit_s "table 1 -- timed cells (median/min/max us per run; bytes q+d read, 2*N*K f16 write; rates over median):"
    emit_s "  body | shape | target | pass | arm | median_us | min_us | max_us | runs | warmup | read_bytes | write_bytes | read_gbs | write_gbs | agg_gbs"
    awk -F'|' '$4=="timed" {printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s\n",$1,$2,$3,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16}' "$tsv" | tee -a "$sfile" >/dev/null
    awk -F'|' '$4=="timed" {printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s\n",$1,$2,$3,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16}' "$tsv"

    emit_s ""
    emit_s "table 2 -- un8 vs control per shape/target/pass (median us; negative delta = un8 faster):"
    emit_s "  shape | target | pass | control_us | un8_us | delta_us | pct | control_gbs | un8_gbs"
    awk -F'|' '
        $4=="timed" {
            key = $2 "|" $3 "|" $5
            med[key "|" $1] = $7 + 0
            agg[key "|" $1] = $16 + 0
            if (!(key in seen)) { seen[key] = 1; ord[++n] = key }
        }
        END {
            for (i = 1; i <= n; i++) {
                kk = ord[i]; split(kk, p, "|")
                c = med[kk "|control"]; u = med[kk "|un8"]
                if (c <= 0 || u <= 0) continue
                d = u - c; pct = d / c * 100.0
                printf "  %s | %s | %s | %.3f | %.3f | %+.3f | %+.2f%% | %.2f | %.2f\n", p[1], p[2], p[3], c, u, d, pct, agg[kk "|control"], agg[kk "|un8"]
            }
        }' "$tsv" | tee -a "$sfile" >/dev/null
    awk -F'|' '
        $4=="timed" {
            key = $2 "|" $3 "|" $5
            med[key "|" $1] = $7 + 0
            agg[key "|" $1] = $16 + 0
            if (!(key in seen)) { seen[key] = 1; ord[++n] = key }
        }
        END {
            for (i = 1; i <= n; i++) {
                kk = ord[i]; split(kk, p, "|")
                c = med[kk "|control"]; u = med[kk "|un8"]
                if (c <= 0 || u <= 0) continue
                d = u - c; pct = d / c * 100.0
                printf "  %s | %s | %s | %.3f | %.3f | %+.3f | %+.2f%% | %.2f | %.2f\n", p[1], p[2], p[3], c, u, d, pct, agg[kk "|control"], agg[kk "|un8"]
            }
        }' "$tsv"

    emit_s ""
    emit_s "table 3 -- SRAM vs HBM per shape/body/pass (median us; negative delta = SRAM faster):"
    emit_s "  shape | body | pass | sram_us | hbm_us | delta_us | pct | sram_gbs | hbm_gbs"
    awk -F'|' '
        $4=="timed" {
            key = $2 "|" $1 "|" $5
            med[key "|" $3] = $7 + 0
            agg[key "|" $3] = $16 + 0
            if (!(key in seen)) { seen[key] = 1; ord[++n] = key }
        }
        END {
            for (i = 1; i <= n; i++) {
                kk = ord[i]; split(kk, p, "|")
                s = med[kk "|sram"]; h = med[kk "|hbm"]
                if (s <= 0 || h <= 0) continue
                d = s - h; pct = d / h * 100.0
                printf "  %s | %s | %s | %.3f | %.3f | %+.3f | %+.2f%% | %.2f | %.2f\n", p[1], p[2], p[3], s, h, d, pct, agg[kk "|sram"], agg[kk "|hbm"]
            }
        }' "$tsv" | tee -a "$sfile" >/dev/null
    awk -F'|' '
        $4=="timed" {
            key = $2 "|" $1 "|" $5
            med[key "|" $3] = $7 + 0
            agg[key "|" $3] = $16 + 0
            if (!(key in seen)) { seen[key] = 1; ord[++n] = key }
        }
        END {
            for (i = 1; i <= n; i++) {
                kk = ord[i]; split(kk, p, "|")
                s = med[kk "|sram"]; h = med[kk "|hbm"]
                if (s <= 0 || h <= 0) continue
                d = s - h; pct = d / h * 100.0
                printf "  %s | %s | %s | %.3f | %.3f | %+.3f | %+.2f%% | %.2f | %.2f\n", p[1], p[2], p[3], s, h, d, pct, agg[kk "|sram"], agg[kk "|hbm"]
            }
        }' "$tsv"

    emit_s ""
    emit_s "table 4 -- verify cells (SRAM output == HBM output bit-for-bit via hbm_mismatches=0; host ref under r2 -0->+0 tolerance):"
    emit_s "  arm | kernel | mode | check_dequant_sram_line | check_dequant_line"
    local line_s line_d
    for pe in "${PLAN[@]}"; do
        IFS=':' read -r b n k t m g <<<"$pe"
        [ "$m" = verify ] || continue
        a="$(arm_of "$b" "$n" "$k" "$t" "$m" "$g")"
        raw="$OUT/$(log_name "$a")"
        if [ -s "$raw" ]; then
            line_s=$(prof_grep "$raw" '^\[PROF VERIFY\].*check=dequant_sram ' | head -1 | tr -d '\r')
            line_d=$(prof_grep "$raw" '^\[PROF VERIFY\].*check=dequant result=' | head -1 | tr -d '\r')
            emit_s "  $a | $(kernel_for_body "$b") | $m | ${line_s:-MISSING} | ${line_d:-MISSING}"
        else
            emit_s "  $a | $(kernel_for_body "$b") | $m | NOT RUN | NOT RUN"
        fi
    done
    emit_s "  (verify cells that ran but did not PASS are caught by their gate; this table is evidence, not the gate)"

    emit_s ""
    emit_s "object md5 per arm (header line from the raw log; pinned = composite tree object):"
    emit_s "  arm | body | kernel | md5_log | md5_pinned | match | verify"
    local kmd kexp vexp2 match_k
    for pe in "${PLAN[@]}"; do
        IFS=':' read -r b n k t m g <<<"$pe"
        a="$(arm_of "$b" "$n" "$k" "$t" "$m" "$g")"
        raw="$OUT/$(log_name "$a")"
        if [ -s "$raw" ]; then
            kmd=$(grep -a '^kernel_object_md5:' "$raw" | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
            kexp="$(pin_for_body "$b")"
            if [ "$m" = verify ]; then vexp2=run; else vexp2=skip; fi
            if [ -n "$kmd" ] && [ "$kmd" = "$kexp" ]; then match_k=1; else match_k=0; fi
            emit_s "  $a | $b | $(kernel_for_body "$b") | ${kmd:-missing} | ${kexp:-missing} | $match_k | $vexp2"
        else
            emit_s "  $a | $b | $(kernel_for_body "$b") | NOT RUN | - | - | $([ "$m" = verify ] && echo run || echo skip)"
        fi
    done

    emit_s ""
    emit_s "Per-arm counts and resets (gate_rc=0 PASS):"
    local first_b="" last_a="" anomalies="" rb ra rec
    for pe in "${PLAN[@]}"; do
        IFS=':' read -r b n k t m g <<<"$pe"
        a="$(arm_of "$b" "$n" "$k" "$t" "$m" "$g")"
        rec="$(rec_path "$a")"
        if [ -f "$rec" ]; then
            rb=$(rec_val "$a" resets_before); ra=$(rec_val "$a" resets_after)
            [ -n "$first_b" ] || first_b="$rb"
            last_a="$ra"
            emit_s "  $a: gate_rc=$(rec_val "$a" gate_rc) rc=$(rec_val "$a" rc) resets=${rb:-?}->${ra:-?} elapsed_s=$(rec_val "$a" elapsed_s) time$(rec_val "$a" prof_time_lines) verify_pass$(rec_val "$a" verify_pass_lines) check_dequant=$(rec_val "$a" check_dequant_ok_lines) check_dequant_sram=$(rec_val "$a" check_dequant_sram_ok_lines) kernel_md5=$(rec_val "$a" kernel_object_md5_log) raw=$OUT/$(log_name "$a")"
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
if [ "$STAGE" = preflight ]; then
    say "PREFLIGHT_DONE tree=$TREE rev=$REV remote_dir=$_remote_dir compose_project=$COMPOSE_PROJECT resets_now=$(reset_count) (no arms launched)"
    lock_release
    lock_state=$(sshqn 'if [ -e /tmp/gaudi_card.lock ]; then echo held; else echo free; fi' 2>/dev/null | tr -d '\r' | tail -1)
    say "LOCK_STATE ${lock_state:-unknown}"
    exit 0
fi
say "START plan=$STAGE tree=$TREE rev=$REV arms=$([ "$STAGE" = one ] && echo 1 || echo "${#PLAN[@]}") resets_before=$(reset_count) remote_dir=$_remote_dir compose_project=$COMPOSE_PROJECT"
say "PLAN ${PLAN[*]}"

FAIL_CODE=0
if [ "$STAGE" = one ]; then
    run_one "$ONE_ARM" || FAIL_CODE=$?
else
    for pe in "${PLAN[@]}"; do
        IFS=':' read -r b n k t m g <<<"$pe"
        a="$(arm_of "$b" "$n" "$k" "$t" "$m" "$g")"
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
