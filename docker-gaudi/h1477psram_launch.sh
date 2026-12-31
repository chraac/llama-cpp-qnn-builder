#!/bin/bash
# h1477psram_launch.sh -- dev-box launcher for the h1477 Q8_0 pair/SRAM
# falsifier rung on the Gaudi2 card: two-strip cumulative-SOB pair passes
# (pair_hbm: B in HBM; pair_sram: 2 reserved SRAM B slots) vs the single full-M
# HBM chain after the one shared A cast (chain_hbm), plus the existing
# cast-inside chain control, through gaudi-bringup q8_strip_profile.
#
# One local tree: build_gaudi_q8psram (worktree llama.cpp-q8psram, branch
# h1477-q8-pair-sram-rung off b47226900b, product kernel source replaced by the
# shipped un4 dequant_q8_0_f16_gaudi2.c so its .text is byte-identical to the
# verified un4 product kernel 6c2b078a76a3fe1e2d157f9bc3ddd907). All arms load the tree-local
# kernels/dequant_q8_0_f16_gaudi2.o (GAUDI_PROF_DQ_KERNEL unset).
#
# Matrix (K=5120 / N=17408 and K=17408 / N=5120; strip widths guarded by
# 2*w*K*2 <= 40 MiB so the 2-slot SRAM window fits below the 48 MiB aperture):
#   (17408x5120): w=2048 primary (pair 40 MiB) and w=512 (pair 10 MiB)
#   (5120x17408): w=512 primary (pair 34 MiB); w=1024 is skipped by the guard
#   (pair 71.3 MB > 40 MiB)
# Per (shape, w): verify runs at n_tok=2 and n_tok=512 (tag v2/v512, arms
# chain_hbm,pair_hbm,pair_sram; runs=1 warmup=0), then 2 interleaved timed
# passes (P1/P2, runs=20 warmup=5, NOVERIFY=1) over n_tok=2,32,128,512:
#   primary w:   P1 chain_hbm,pair_hbm,pair_sram; P2 pair_sram,pair_hbm,chain_hbm
#   secondary w: P1 pair_hbm,pair_sram;           P2 pair_sram,pair_hbm
#   plus one cast-inside chain control per (shape, n_tok), tag c1.
# One fresh gaudi-bringup process per arm; every arm sets GGML_GAUDI_BATCH=1.
#
# Lock: /tmp/gaudi_card.lock on the card host, taken with mkdir before any
# sync/upload/run and released with rmdir in a trap on every exit path; never
# removes a lock it did not create. Polls every LOCK_POLL_S (30 s) up to
# LOCK_WAIT_S (7200 s); the lock must be absent AND the card idle (docker ps -q
# == 0 and no model/test processes) for 10 consecutive seconds before mkdir,
# and the card is re-checked right after mkdir. All ssh calls in loops use
# ssh -n. Resets are measured fresh under the lock (baseline expected 1) and
# every arm fails-stop on any change.
#
# Isolation: remote dir ~/gaudi-device-q8psram with compose project
# gaudi-q8psram passed to run_device.sh as --env COMPOSE_PROJECT_NAME=...,
# never shared ~/gaudi-device, never editing docker-compose-run.yml. Logs land
# in run_logs/gaudi/device/h1477psram/.
#
# usage: bash docker-gaudi/h1477psram_launch.sh <list|preflight|all|one <arm>|summary>
#   list       print the plan
#   preflight  lock, upload probe, sync+preflight the tree, release lock
#   all        full plan (fresh device process per arm)
#   one <arm>  one arm, e.g. 17408x5120_w2048_nt32_p1_pair_sram
#   summary    rebuild run_logs/gaudi/device/h1477psram/summary.txt (offline)
#
# Env overrides: H1477PSRAM_HOST, H1477PSRAM_TREE, H1477PSRAM_REMOTE_DIR,
# H1477PSRAM_COMPOSE, H1477PSRAM_OUT_ROOT, H1477PSRAM_LOCK_WAIT_S,
# H1477PSRAM_LOCK_POLL_S, H1477PSRAM_TIMEOUT_S, H1477PSRAM_RUNS (20),
# H1477PSRAM_WARMUP (5), H1477PSRAM_NO_SKIP (0).
#
# Exit codes: 0 complete, 1 arm failed / gate FAIL, 2 usage, 3 card busy,
# 4 card reset / reset count unreadable, 5 lock not acquired, 6 hard fault,
# 7 raw log missing, 8 local object md5 mismatch.
set -u
cd "$(dirname "$0")/.." || exit 1

HOST="${H1477PSRAM_HOST:-chraac@192.168.1.115}"
TREE_ARG="${H1477PSRAM_TREE:-build_gaudi_q8psram}"
REMOTE_DIR="${H1477PSRAM_REMOTE_DIR:-~/gaudi-device-q8psram}"
COMPOSE="${H1477PSRAM_COMPOSE:-gaudi-q8psram}"
OUT_ROOT="${H1477PSRAM_OUT_ROOT:-run_logs/gaudi/device/h1477psram}"
LOG="$OUT_ROOT/launch.log"
PROBE_LOCAL="docker-gaudi/h1477psram_probe.sh"
SUMMARY_PY="docker-gaudi/h1477psram_summary.py"
LOCK_WAIT_S="${H1477PSRAM_LOCK_WAIT_S:-7200}"
LOCK_POLL_S="${H1477PSRAM_LOCK_POLL_S:-30}"
TIMEOUT_S="${H1477PSRAM_TIMEOUT_S:-2400}"
RUNS="${H1477PSRAM_RUNS:-20}"
WARMUP="${H1477PSRAM_WARMUP:-5}"
LOCK_PATH="/tmp/gaudi_card.lock"

PIN_BRINGUP="5b40c7ab68f3135db151bda94b5e08aa"
PIN_LIBGAUDI="dc6e692cad14c486761f591f6fda6469"
PIN_LIBSCAL="c129c138ad9df07dd62014fc3d47c62b"
PIN_LIBHL="0afab21ba68226c71d8489da66a609a4"
PIN_LUT="f1af3039183cfc49dccd48fc14bea483"
PIN_LUT32="b5de768aa9e215d7f063d477a32e02a8"
PIN_OBJ="5999af9cccb7761cbbbab68884490ec0"
PIN_TEXT="6c2b078a76a3fe1e2d157f9bc3ddd907"
PIN_CAST_OUT="0a8361745efad2c1e955625d05d2064c"
PIN_CAST_IN="0f055898b6b785c71fd49c6b937c19d2"
MD5_FILES="gaudi-bringup libggml-gaudi.so libscal.so libhl_logger.so kernels/dequant_q8_0_f16_gaudi2.o kernels/cast_f32_to_f16_gaudi2.o kernels/cast_f16_to_f32_gaudi2.o"
LUT_FILES="kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin"
PREFLIGHT_FILES="$MD5_FILES $LUT_FILES test-backend-ops"
REQ_FILES="gaudi-bringup test-backend-ops libggml-gaudi.so libscal.so libhl_logger.so kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin kernels/dequant_q8_0_f16_gaudi2.o kernels/cast_f32_to_f16_gaudi2.o kernels/cast_f16_to_f32_gaudi2.o"

NTOKS=(2 32 128 512)
# shape spec: "N K primary_w candidate_ws"
SHAPES=("17408 5120 2048 2048,512" "5120 17408 512 1024,512")
SKIPPED=()

arm_of() { echo "${1}x${2}_w${6}_nt${3}_${7}_${5}"; }

build_plan() {
    PLAN=()
    local spec n k pw ws w nt lab p pseg
    for spec in "${SHAPES[@]}"; do
        read -r n k pw ws <<<"$spec"
        local IFS=','
        for w in $ws; do
            unset IFS
            if [ $(( w % 512 )) -ne 0 ] || [ $(( 2 * w * k * 2 )) -gt $(( 40 * 1024 * 1024 )) ]; then
                SKIPPED+=("${n}x${k}_w${w} (pair_bytes=$(( 2 * w * k * 2 )) > 40 MiB guard)")
                continue
            fi
            # verify before the group's first timed pass
            PLAN+=("$n:$k:2:verify:verify:$w:v2")
            PLAN+=("$n:$k:512:verify:verify:$w:v512")
            for p in p1 p2; do
                if [ "$w" = "$pw" ]; then
                    if [ "$p" = p1 ]; then labs=(chain_hbm pair_hbm pair_sram); else labs=(pair_sram pair_hbm chain_hbm); fi
                else
                    if [ "$p" = p1 ]; then labs=(pair_hbm pair_sram); else labs=(pair_sram pair_hbm); fi
                fi
                for nt in "${NTOKS[@]}"; do
                    for lab in "${labs[@]}"; do
                        PLAN+=("$n:$k:$nt:timed:$lab:$w:$p")
                    done
                done
            done
            if [ "$w" = "$pw" ]; then
                for nt in "${NTOKS[@]}"; do
                    PLAN+=("$n:$k:$nt:timed:chain:$w:c1")
                done
            fi
        done
    done
}
build_plan

STAGE="${1:-}"
FORCE_ONE=0
ONE_ARM=""
usage() {
    cat >&2 <<'EOF'
usage: h1477psram_launch.sh <list|preflight|all|one <arm>|summary>
  list       print the plan (including skipped widths)
  preflight  lock the card, upload probe, sync+preflight the tree (no arms)
  all        run the full plan (verify v2/v512 + 2 interleaved timed passes + chain control)
  one <arm>  run one arm, e.g. 17408x5120_w2048_nt32_p1_pair_sram
  summary    rebuild run_logs/gaudi/device/h1477psram/summary.txt from raw logs (offline)
EOF
    exit 2
}
case "$STAGE" in
    list|preflight|all|summary) ;;
    one)
        [ -n "${2:-}" ] || usage
        found=0
        for pe in "${PLAN[@]}"; do
            IFS=':' read -r n k t m l w g <<<"$pe"
            if [ "$(arm_of "$n" "$k" "$t" "$m" "$l" "$w" "$g")" = "$2" ]; then found=1; fi
        done
        [ "$found" = 1 ] || usage
        ONE_ARM="$2"; FORCE_ONE=1 ;;
    *) usage ;;
esac
if [ "${H1477PSRAM_NO_SKIP:-0}" = 1 ]; then FORCE_ONE=1; fi

print_plan_rows() {
    local pe n k nt mode lab w tag a runs warm vexp
    for pe in "${PLAN[@]}"; do
        IFS=':' read -r n k nt mode lab w tag <<<"$pe"
        a="$(arm_of "$n" "$k" "$nt" "$mode" "$lab" "$w" "$tag")"
        if [ "$mode" = verify ]; then runs=1; warm=0; vexp=run; else runs="$RUNS"; warm="$WARMUP"; vexp=skip; fi
        printf "  %-40s N=%-5s K=%-5s w=%-4s n_tok=%-4s mode=%-6s tag=%-4s verify=%s runs=%s warmup=%s\n" \
            "$a" "$n" "$k" "$w" "$nt" "$mode" "$tag" "$vexp" "$runs" "$warm"
    done
}
if [ "$STAGE" = list ]; then
    echo "h1477psram_launch.sh plan ($((${#PLAN[@]})) arms; one fresh process per arm):"
    echo "  tree: $TREE_ARG (worktree llama.cpp-q8psram, branch h1477-q8-pair-sram-rung off b47226900b, un4 dequant source)"
    echo "  kernel object md5 $PIN_OBJ (.text $PIN_TEXT, 25 VRF 0 spill)"
    echo "  remote dir: $REMOTE_DIR (project $COMPOSE); logs under $OUT_ROOT/"
    for s in "${SKIPPED[@]:-}"; do [ -n "$s" ] && echo "  SKIP invalid combo: $s"; done
    print_plan_rows
    echo "  timed arms per process: chain_hbm | pair_hbm | pair_sram | chain (cast-inside control); verify arms: chain_hbm,pair_hbm,pair_sram"
    echo "  pair_bytes guard: 2*w*K*2 <= 40 MiB (2 SRAM slots below the 48 MiB aperture; 2 KiB scal NOP + 256 KiB ring reserved)"
    echo "  locked sequence: per (shape, w) verify v2/v512 -> P1/P2 timed passes for n_tok 2,32,128,512 -> primary-w chain control c1"
    echo "  lock: $LOCK_PATH on $HOST, wait ${LOCK_WAIT_S}s, poll ${LOCK_POLL_S}s, 10s idle stability before mkdir"
    exit 0
fi

die() { echo "h1477psram_launch: $*" >&2; exit 1; }
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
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
REV="$(head -n 1 "$TREE/q8psram_rev.txt" 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"

mkdir -p "$OUT_ROOT" || die "cannot create $OUT_ROOT"

summarize() {
    local sfile="$OUT_ROOT/summary.txt" rc=0
    [ -f "$SUMMARY_PY" ] || die "missing summary script: $SUMMARY_PY"
    python -I "$SUMMARY_PY" \
        --out-root "$OUT_ROOT" \
        --rev "$REV" \
        --runs "$RUNS" --warmup "$WARMUP" >"$sfile" 2>&1 || rc=$?
    cat "$sfile"
    return "$rc"
}

check_local_pins() {
    local bad=0 rel got want
    [ -n "$REV" ] || { say "LOCAL PIN MISMATCH rev file blank (q8psram_rev.txt)"; bad=$((bad + 1)); }
    for rel in $REQ_FILES; do
        [ -f "$TREE/$rel" ] || { say "LOCAL MISSING $rel ($TREE)"; bad=$((bad + 1)); }
    done
    for rel in gaudi-bringup:${PIN_BRINGUP} libggml-gaudi.so:${PIN_LIBGAUDI} libscal.so:${PIN_LIBSCAL} libhl_logger.so:${PIN_LIBHL} kernels/tpc_func_lut.bin:${PIN_LUT} kernels/tpc_func_lut32.bin:${PIN_LUT32} kernels/dequant_q8_0_f16_gaudi2.o:${PIN_OBJ} kernels/cast_f32_to_f16_gaudi2.o:${PIN_CAST_OUT} kernels/cast_f16_to_f32_gaudi2.o:${PIN_CAST_IN}; do
        got="$(md5_of "$TREE/${rel%:*}")"
        want="${rel##*:}"
        if [ "$got" != "$want" ]; then
            say "LOCAL PIN MISMATCH ${rel%:*}: actual=${got:-missing} pinned=${want}"
            bad=$((bad + 1))
        fi
    done
    for _s in q8_strip_profile pair_hbm pair_sram chain_hbm hbm_bitdiff hbm_mismatches; do
        local c
        c=$(grep -ao "$_s" "$TREE/gaudi-bringup" 2>/dev/null | wc -l | tr -d ' \r\n')
        [ "${c:-0}" -gt 0 ] || { say "LOCAL MISSING token '$_s' in gaudi-bringup"; bad=$((bad + 1)); }
    done
    if [ "$bad" != 0 ]; then
        say "STOP: local tree ($TREE) failed pin checks ($bad problems)"
        return 1
    fi
    return 0
}

if [ "$STAGE" = summary ]; then
    check_local_pins || true
    summarize || true
    exit 0
fi

[ -f "$PROBE_LOCAL" ] || die "missing probe script: $PROBE_LOCAL"
check_local_pins || exit 1
say "LOCAL_TREE_OK tree=$TREE rev=$REV obj=$(md5_of "$TREE/kernels/dequant_q8_0_f16_gaudi2.o")"

FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|Going to reset|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed|DEVICE FAULT'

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
    ssh -n -o ConnectTimeout=180 -o BatchMode=yes "$HOST" "REMOTE_ROOT='$1' python3 -c '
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
release_lock_logged() {
    local ls
    lock_release
    ls=$(sshqn 'if [ -e /tmp/gaudi_card.lock ]; then echo held; else echo free; fi' 2>/dev/null | tr -d '\r' | tail -1)
    say "LOCK_STATE ${ls:-unknown}"
}
lock_acquire() {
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

REMOTE_ABS=""
REMOTE_LOGS=""
resolve_remote() {
    local abs
    abs=$(sshqn "mkdir -p $REMOTE_DIR && cd $REMOTE_DIR && pwd" 2>/dev/null | tr -d '\r' | tail -1)
    [ -n "$abs" ] || { say "STOP: cannot resolve remote dir '$REMOTE_DIR'"; return 1; }
    case "$abs" in */run_logs|*/build_gaudi) say "STOP: refusing remote dir '$abs'"; return 1 ;; esac
    case "$abs" in */gaudi-device-q8psram) ;; *) say "STOP: remote dir '$abs' is not the isolated ~/gaudi-device-q8psram"; return 1 ;; esac
    REMOTE_ABS="$abs"; REMOTE_LOGS="$abs/run_logs"
    return 0
}

upload_probe() {
    sshqn "mkdir -p $REMOTE_LOGS" >/dev/null 2>&1 || return 1
    sshq "cat > $REMOTE_LOGS/h1477psram_probe.sh" < "$PROBE_LOCAL" || return 1
    lm=$(md5sum "$PROBE_LOCAL" | awk '{print $1}')
    rm=$(sshqn "md5sum $REMOTE_LOGS/h1477psram_probe.sh" 2>/dev/null | awk '{print $1}' | tr -d '\r' | tail -1)
    [ "$lm" = "$rm" ] || { say "STOP: probe upload md5 mismatch local=$lm remote=$rm"; return 1; }
    say "PROBE_UPLOADED remote=$REMOTE_LOGS/h1477psram_probe.sh md5=$rm"
    return 0
}

local_md5_list() { ( cd "$1" && md5sum $MD5_FILES 2>/dev/null | awk '{print $1}' | tr '\n' ' ' | sed 's/ *$//' ); }
raw_md5_list() {
    grep -a '^binary_md5:' "$1" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' \
        | tr '\n' ' ' | sed 's/ *$//'
}
local_luts_md5() { ( cd "$1" && md5sum $LUT_FILES 2>/dev/null | awk '{print $1}' | tr '\n' ' ' | sed 's/ *$//' ); }
raw_luts_md5() {
    grep -a '^luts_md5:' "$1" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -2 \
        | tr '\n' ' ' | sed 's/ *$//'
}
prof_grep() { awk '/^--- SUMMARY /{exit} {print}' "$1" 2>/dev/null | grep -aE "$2" 2>/dev/null || true; }
prof_cnt_re() { prof_grep "$1" "$2" | wc -l | tr -d ' '; }

preflight_sync() {
    local abs="$REMOTE_ABS" logs="$REMOTE_LOGS" rev="$REV" rc=0 rel got want n=0 bad=0 seen=" " tag
    say "PREFLIGHT sync+verify tree=$TREE remote_dir=$abs compose_project=$COMPOSE"
    sshqn "rm -f $abs/.sync_hash" >/dev/null 2>&1 || true
    local out="$OUT_ROOT/preflight.log"
    timeout 900 bash docker-gaudi/run_device.sh --host "$HOST" --remote-dir "$abs" --sync-check --build-dir "$TREE" \
        --env "COMPOSE_PROJECT_NAME=$COMPOSE" -- \
        env H1477PSRAM_TREE=/mnt/build_gaudi H1477PSRAM_EXPECT_MD5="$PIN_OBJ" \
        bash /mnt/run_logs/h1477psram_probe.sh preflight >"$out" 2>&1 || rc=$?
    if ! grep -aq 'PREFLIGHT_OK' "$out" || grep -aq 'PREFLIGHT_FAIL' "$out"; then
        say "STOP: preflight failed rc=$rc ($out)"
        return 1
    fi
    while read -r tag rel got; do
        [ "$tag" = PREFLIGHT_MD5 ] || continue
        [ -n "$rel" ] && [ -n "$got" ] || continue
        want="$(md5_of "$TREE/$rel")"
        n=$((n + 1))
        seen="${seen}${rel} "
        if [ -z "$want" ] || [ "$want" != "$got" ]; then
            say "PREFLIGHT_MD5 MISMATCH $rel local=${want:-missing} remote=${got:-missing}"
            bad=$((bad + 1))
        else
            say "PREFLIGHT_MD5 OK $rel $got"
        fi
    done < <(grep -a '^PREFLIGHT_MD5 ' "$out" | tr -d '\r')
    for rel in $PREFLIGHT_FILES; do
        case "$seen" in *" $rel "*) ;; *) say "PREFLIGHT_MD5 MISSING $rel"; bad=$((bad + 1)) ;; esac
    done
    local rrev
    rrev="$(grep -a '^PREFLIGHT_REV ' "$out" | head -1 | sed 's/^PREFLIGHT_REV //' | tr -d '\r')"
    if [ "$rrev" != "$rev" ]; then
        say "PREFLIGHT_REV MISMATCH remote='$rrev' local='$rev'"
        bad=$((bad + 1))
    fi
    if [ "$bad" != 0 ] || [ "$n" -ne 10 ]; then
        say "STOP: preflight md5/rev gate failed (checked=$n bad=$bad, want 10 files) ($out)"
        return 1
    fi
    say "PREFLIGHT OK: $n runtime/object files verified after sync, md5 == local and pinned; rev=$rrev object=$(md5_of "$TREE/kernels/dequant_q8_0_f16_gaudi2.o") ($out)"
    return 0
}

arm_parse() {
    # <N>x<K>_w<W>_nt<NT>_<tag>_<label> (label may contain '_', so it is the last
    # read variable and takes the remainder)
    local arm="$1" nx ww nt tag lab
    A_N=""; A_K=""; A_NTOK=""; A_MODE=""; A_LABEL=""; A_W=""; A_TAG=""; A_SHAPE=""
    IFS='_' read -r nx ww nt tag lab <<<"$arm"
    case "$nx" in *x*) ;; *) return 1 ;; esac
    local nn="${nx%x*}" kk="${nx#*x}"
    case "$nn" in ''|*[!0-9]*) return 1 ;; esac
    case "$kk" in ''|*[!0-9]*) return 1 ;; esac
    case "$ww" in w*) ;; *) return 1 ;; esac
    local w="${ww#w}"
    case "$w" in ''|*[!0-9]*) return 1 ;; esac
    case "$nt" in nt*) ;; *) return 1 ;; esac
    local nnt="${nt#nt}"
    case "$nnt" in ''|*[!0-9]*|0) return 1 ;; esac
    case "$tag" in ''|*[!A-Za-z0-9.-]*) return 1 ;; esac
    case "$lab" in verify|chain_hbm|chain|pair_hbm|pair_sram) ;; *) return 1 ;; esac
    A_SHAPE="$nx"; A_N="$nn"; A_K="$kk"; A_NTOK="$nnt"; A_LABEL="$lab"; A_W="$w"; A_TAG="$tag"
    case "$lab" in verify) A_MODE=verify ;; *) A_MODE=timed ;; esac
    return 0
}

log_name() { echo "$1.${2}.log"; }
clog_name() { echo "console_$1.${2}.log"; }
rec_path() { echo "$OUT_ROOT/record_$1.txt"; }

arm_gate() {
    local arm=$1 raw=$2 clog=$3
    arm_parse "$arm" || { echo "bad arm name '$arm'"; return 1; }
    local n=$A_N k=$A_K nt=$A_NTOK mode=$A_MODE lab=$A_LABEL w=$A_W
    local exp_runs exp_warm exp_ver exp_pass_ver vexp nover
    if [ "$mode" = verify ]; then exp_runs=1; exp_warm=0; exp_ver=7; exp_pass_ver=6; vexp=run; nover=0; else exp_runs="$RUNS"; exp_warm="$WARMUP"; exp_ver=0; exp_pass_ver=0; vexp=skip; nover=1; fi
    [ -s "$raw" ] || { echo "raw log missing/empty: $raw"; return 1; }
    local endline
    endline=$(grep -a "^--- END $arm rc=" "$raw" 2>/dev/null | tail -1 | tr -d '\r')
    [ -n "$endline" ] || { echo "no '--- END $arm rc=' line"; return 1; }
    case "$endline" in *rc=0*) ;; *) echo "arm END nonzero: $endline"; return 1 ;; esac
    grep -aq "^\[PROF PASS\] cells=1 refused=0 verified=${exp_pass_ver}$" "$raw" || { echo "missing/incorrect [PROF PASS] (want cells=1 refused=0 verified=$exp_pass_ver)"; return 1; }
    if grep -aq '^\[PROF FAIL\]' "$raw"; then echo "[PROF FAIL] present"; return 1; fi
    if grep -aq '\[PROF REFUSE\]' "$raw"; then echo "[PROF REFUSE] present"; return 1; fi
    if grep -aq 'MOCK launcher' "$raw"; then echo "MOCK launcher in raw log"; return 1; fi
    if [ -f "$clog" ] && grep -aq 'MOCK launcher' "$clog"; then echo "MOCK launcher in console log"; return 1; fi
    if grep -aqE "$FAULT_RE" "$raw" 2>/dev/null || { [ -f "$clog" ] && grep -aqE "$FAULT_RE" "$clog" 2>/dev/null; }; then
        echo "hard fault line in raw/console log"; return 1
    fi
    grep -aq '^  gate: PASS' "$raw" || { echo "probe gate line is not PASS"; return 1; }
    local dq_local
    dq_local="$(md5_of "$TREE/kernels/dequant_q8_0_f16_gaudi2.o")"
    [ "$dq_local" = "$PIN_OBJ" ] || { echo "local object md5 '$dq_local' != pinned '$PIN_OBJ'"; return 1; }
    grep -aq "^kernel_dequant: dequant_q8_0_f16$" "$raw" || { echo "kernel_dequant header != dequant_q8_0_f16"; return 1; }
    prof_grep "$raw" "^\[PROF REGIME\] carrier=scal-pass-in-pass-mme .*mme_in_pass_ready=1 mme_buffers_fenced=1 .*kernel_dequant=dequant_q8_0_f16 .*runs=${exp_runs} warmup=${exp_warm} sweep=grid noverify=${nover}$" | grep -qa . \
        || { echo "[PROF REGIME] mismatch (want kernel dequant_q8_0_f16 runs=$exp_runs warmup=$exp_warm grid noverify=$nover)"; return 1; }
    prof_grep "$raw" "^\[PROF DQ\] kernel_dequant=dequant_q8_0_f16 verify=${vexp} noverify=${nover} shape_match=1 verify_ntoks=1$" | grep -qa . \
        || { echo "[PROF DQ] mismatch (want verify=$vexp noverify=$nover shape_match=1 verify_ntoks=1)"; return 1; }
    local md5log exp_log dq_sum
    md5log=$(grep -a '^kernel_object_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
    [ "$md5log" = "$PIN_OBJ" ] || { echo "header kernel_object_md5 '$md5log' != pinned '$PIN_OBJ'"; return 1; }
    exp_log=$(grep -a '^expect_kernel_object_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
    [ "$exp_log" = "$PIN_OBJ" ] || { echo "header expect_kernel_object_md5 '$exp_log' != pinned '$PIN_OBJ'"; return 1; }
    exp_log=$(grep -a '^pinned_kernel_object_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
    [ "$exp_log" = "$PIN_OBJ" ] || { echo "header pinned_kernel_object_md5 '$exp_log' != pinned '$PIN_OBJ'"; return 1; }
    dq_sum=$(grep -a 'kernel_object_md5 before=' "$raw" 2>/dev/null | head -1 | sed -n 's/.*match=\([01]\).*/\1/p')
    [ "$dq_sum" = 1 ] || { echo "probe kernel_object_md5 match != 1 ('$dq_sum')"; return 1; }
    local lm rm ll rl
    lm="$(local_md5_list "$TREE")"; rm="$(raw_md5_list "$raw")"
    [ -n "$lm" ] && [ "$lm" = "$rm" ] || { echo "binary md5 mismatch (local '$lm' remote '$rm')"; return 1; }
    ll="$(local_luts_md5 "$TREE")"; rl="$(raw_luts_md5 "$raw")"
    [ -n "$ll" ] && [ "$ll" = "$rl" ] || { echo "luts md5 mismatch (local '$ll' remote '$rl')"; return 1; }
    local ntime nmme nsum nref nverpass nverfail nverall tcount ta tc
    ntime=$(prof_cnt_re "$raw" '^\[PROF TIME\]')
    nmme=$(prof_cnt_re "$raw" '^\[PROF MME\]')
    nsum=$(prof_cnt_re "$raw" '^\[PROF SUM\]')
    nref=$(prof_cnt_re "$raw" '^\[PROF REFUSE\]')
    nverpass=$(prof_cnt_re "$raw" '^\[PROF VERIFY\].*result=PASS')
    nverfail=$(prof_cnt_re "$raw" '^\[PROF VERIFY\].*result=FAIL')
    nverall=$(prof_cnt_re "$raw" '^\[PROF VERIFY\]')
    [ "$nmme" -eq 0 ] || { echo "MME lines=$nmme (want 0)"; return 1; }
    [ "$nsum" -eq 0 ] || { echo "SUM lines=$nsum (want 0)"; return 1; }
    [ "$nref" -eq 0 ] || { echo "refusals=$nref"; return 1; }
    if [ "$mode" = timed ]; then
        [ "$ntime" -eq 1 ] || { echo "timing lines=$ntime (want 1)"; return 1; }
        tc=$(prof_cnt_re "$raw" "^\[PROF TIME\] shape=${n}x${k} N=${n} K=${k} n_tok=${nt} arm=${lab} median=[0-9.]+ min=[0-9.]+ max=[0-9.]+ runs=${exp_runs} warmup=${exp_warm} ok=1$")
        [ "$tc" -eq 1 ] || { echo "missing/incorrect [PROF TIME] arm=$lab"; return 1; }
        case "$lab" in
            pair_hbm)
                tc=$(prof_cnt_re "$raw" "^\[PROF PAIR\] shape=${n}x${k} N=${n} K=${k} strip_rows=${w} nstrips=[0-9]+ pairs=[0-9]+ tail=[0-9] passes=[0-9]+ pair_bytes=[0-9]+ sram_reserved_bytes=0 sram_slot_bytes=0 sram0=0x0 sram1=0x0 cb_arena_kib=0 ok=1$")
                [ "$tc" -eq 1 ] || { echo "missing/incorrect [PROF PAIR] for pair_hbm"; return 1; } ;;
            pair_sram)
                tc=$(prof_cnt_re "$raw" "^\[PROF SRAM\] base=0x[1-9a-fA-F][0-9a-fA-F]* reserved_bytes=$(( 2 * w * k * 2 )) ")
                [ "$tc" -eq 1 ] || { echo "missing [PROF SRAM] reserved_bytes=$(( 2 * w * k * 2 ))"; return 1; }
                tc=$(prof_cnt_re "$raw" "^\[PROF SRAM\] .*slot_bytes=$(( w * k * 2 )) sram1=0x[1-9a-fA-F][0-9a-fA-F]")
                [ "$tc" -eq 1 ] || { echo "missing [PROF SRAM] slot_bytes/sram1"; return 1; }
                tc=$(prof_cnt_re "$raw" "^\[PROF PAIR\] shape=${n}x${k} N=${n} K=${k} strip_rows=${w} nstrips=[0-9]+ pairs=[0-9]+ tail=[0-9] passes=[0-9]+ pair_bytes=$(( 2 * w * k * 2 )) sram_reserved_bytes=$(( 2 * w * k * 2 )) sram_slot_bytes=$(( w * k * 2 )) sram0=0x[1-9a-fA-F][0-9a-fA-F]* sram1=0x[1-9a-fA-F][0-9a-fA-F]* cb_arena_kib=[0-9]+ ok=1$")
                [ "$tc" -eq 1 ] || { echo "missing/incorrect [PROF PAIR] for pair_sram"; return 1; } ;;
            chain_hbm|chain)
                tc=$(prof_cnt_re "$raw" '^\[PROF PAIR\]')
                [ "$tc" -eq 0 ] || { echo "[PROF PAIR] present for $lab"; return 1; } ;;
        esac
    else
        [ "$ntime" -eq 3 ] || { echo "verify timing lines=$ntime (want 3)"; return 1; }
        for ta in chain_hbm pair_hbm pair_sram; do
            tc=$(prof_cnt_re "$raw" "^\[PROF TIME\] shape=${n}x${k} N=${n} K=${k} n_tok=${nt} arm=${ta} median=[0-9.]+ min=[0-9.]+ max=[0-9.]+ runs=${exp_runs} warmup=${exp_warm} ok=1$")
            [ "$tc" -eq 1 ] || { echo "missing verify [PROF TIME] arm=$ta"; return 1; }
        done
        tc=$(prof_cnt_re "$raw" "^\[PROF PAIR\] shape=${n}x${k} N=${n} K=${k} strip_rows=${w} nstrips=[0-9]+ pairs=[0-9]+ tail=[0-9] passes=[0-9]+ pair_bytes=$(( 2 * w * k * 2 )) sram_reserved_bytes=$(( 2 * w * k * 2 )) sram_slot_bytes=$(( w * k * 2 )) sram0=0x[1-9a-fA-F][0-9a-fA-F]* sram1=0x[1-9a-fA-F][0-9a-fA-F]* cb_arena_kib=[0-9]+ ok=1$")
        [ "$tc" -eq 1 ] || { echo "missing/incorrect verify [PROF PAIR]"; return 1; }
        tc=$(prof_cnt_re "$raw" "^\[PROF SRAM\] base=0x[1-9a-fA-F][0-9a-fA-F]* reserved_bytes=$(( 2 * w * k * 2 )) ")
        [ "$tc" -eq 1 ] || { echo "missing verify [PROF SRAM] reserved_bytes=$(( 2 * w * k * 2 ))"; return 1; }
    fi
    [ "$nverpass" -eq "$exp_ver" ] || { echo "verify PASS=$nverpass (want $exp_ver)"; return 1; }
    [ "$nverfail" -eq 0 ] || { echo "verify FAIL=$nverfail"; return 1; }
    [ "$nverall" -eq "$exp_ver" ] || { echo "verify lines=$nverall (want $exp_ver)"; return 1; }
    if [ "$mode" = verify ]; then
        local cmp_toks=$nt cmp_cast=$((nt * k)) cmp_dq=$((n * k)) cmp_mc
        [ "$nt" -gt 128 ] && cmp_toks=4
        cmp_mc=$((cmp_toks * n))
        for _c in \
            "cast:^\[PROF VERIFY\] shape=${n}x${k} n_tok=${nt} check=cast result=PASS compared=${cmp_cast} mismatches=0 tol=bit-exact$" \
            "mme:^\[PROF VERIFY\] shape=${n}x${k} n_tok=${nt} check=mme result=PASS tokens=${cmp_toks}/${nt} compared=${cmp_mc} mismatches=0 bitdiff=[0-9]+ nans=0 sentinel_left=0 " \
            "chain:^\[PROF VERIFY\] shape=${n}x${k} n_tok=${nt} check=chain result=PASS tokens=${cmp_toks}/${nt} compared=${cmp_mc} mismatches=0 outside_bad=0 nans=0 " \
            "dequant:^\[PROF VERIFY\] shape=${n}x${k} n_tok=${nt} check=dequant result=PASS compared=${cmp_dq} mismatches=0 negzero_ref=[0-9]+ negzero_to_poszero=[0-9]+ " \
            "chain_hbm:^\[PROF VERIFY\] shape=${n}x${k} n_tok=${nt} check=chain_hbm result=PASS tokens=${cmp_toks}/${nt} compared=${cmp_mc} mismatches=0 outside_bad=0 nans=0 " \
            "pair_hbm:^\[PROF VERIFY\] shape=${n}x${k} n_tok=${nt} check=pair_hbm result=PASS tokens=${cmp_toks}/${nt} compared=${cmp_mc} mismatches=0 outside_bad=0 nans=0 " \
            "pair_sram:^\[PROF VERIFY\] shape=${n}x${k} n_tok=${nt} check=pair_sram result=PASS tokens=${cmp_toks}/${nt} compared=${cmp_mc} mismatches=0 outside_bad=0 hbm_bitdiff=0 hbm_mismatches=0 nans=0 "; do
            local cname="${_c%%:*}" cpat="${_c#*:}" cc
            cc=$(prof_cnt_re "$raw" "$cpat")
            [ "$cc" -eq 1 ] || { echo "verify check $cname lines=$cc (want 1 matching PASS/zero fields)"; return 1; }
        done
    fi
    return 0
}

write_record() {
    local arm=$1 rc=$2 r0=$3 r1=$4 elapsed=$5 raw=$6 clog=$7 gate_rc=$8
    arm_parse "$arm"
    local n=$A_N k=$A_K nt=$A_NTOK mode=$A_MODE lab=$A_LABEL w=$A_W tag=$A_TAG
    local rec fl=0 fs="" _f2
    rec="$(rec_path "$arm")"
    local ntime nmme nsum nref npair nsram nverpass nverfail lm rm ll rl kmd dq_act
    ntime=$(prof_cnt_re "$raw" '^\[PROF TIME\]')
    nmme=$(prof_cnt_re "$raw" '^\[PROF MME\]')
    nsum=$(prof_cnt_re "$raw" '^\[PROF SUM\]')
    nref=$(prof_cnt_re "$raw" '^\[PROF REFUSE\]')
    npair=$(prof_cnt_re "$raw" '^\[PROF PAIR\]')
    nsram=$(prof_cnt_re "$raw" "^\[PROF SRAM\] base=0x[1-9a-fA-F][0-9a-fA-F]* reserved_bytes=$(( 2 * w * k * 2 )) ")
    nverpass=$(prof_cnt_re "$raw" '^\[PROF VERIFY\].*result=PASS')
    nverfail=$(prof_cnt_re "$raw" '^\[PROF VERIFY\].*result=FAIL')
    lm="$(local_md5_list "$TREE")"; rm="$(raw_md5_list "$raw")"
    ll="$(local_luts_md5 "$TREE")"; rl="$(raw_luts_md5 "$raw")"
    kmd=$(grep -a '^kernel_object_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
    dq_act=$(grep -a 'kernel_object_md5 before=' "$raw" 2>/dev/null | head -1 | sed -n 's/.*after=\([0-9a-f]*\) .*/\1/p')
    if [ -f "$raw" ]; then
        fl=$(grep -acE "$FAULT_RE" "$raw" 2>/dev/null || true); fl=${fl:-0}
        fs=$(grep -aE "$FAULT_RE" "$raw" 2>/dev/null | head -2 | cut -c1-240 | tr '\n' '|')
    fi
    if [ -f "$clog" ]; then
        _f2=$(grep -acE "$FAULT_RE" "$clog" 2>/dev/null || true); fl=$((fl + ${_f2:-0}))
        fs="$fs$(grep -aE "$FAULT_RE" "$clog" 2>/dev/null | head -2 | cut -c1-240 | tr '\n' '|')"
    fi
    fs="${fs%|}"
    {
        echo "arm=$arm"
        echo "shape=$A_SHAPE"
        echo "N=$n"
        echo "K=$k"
        echo "w=$w"
        echo "n_tok=$nt"
        echo "mode=$mode"
        echo "label=$lab"
        echo "tag=$tag"
        echo "kernel=dequant_q8_0_f16"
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
        echo "kernel_object_md5_pinned=$PIN_OBJ"
        echo "kernel_object_md5_after=$dq_act"
        echo "prof_time_lines=$ntime"
        echo "prof_mme_lines=$nmme"
        echo "prof_sum_lines=$nsum"
        echo "prof_refuse_lines=$nref"
        echo "prof_pair_lines=$npair"
        echo "sram_lines=$nsram"
        echo "verify_pass_lines=$nverpass"
        echo "verify_fail_lines=$nverfail"
        echo "raw_log=$raw"
        echo "console_log=$clog"
    } > "$rec"
}
rec_val() {
    local rec="$1" fld=$2
    if [ -f "$rec" ]; then sed -n "s/^$fld=//p" "$rec" | head -1 | tr -d '\r'; fi
}

BASE_RESETS=""
run_one() {
    local arm=$1
    arm_parse "$arm" || { say "STOP: bad arm '$arm'"; return 2; }
    local n=$A_N k=$A_K nt=$A_NTOK mode=$A_MODE lab=$A_LABEL w=$A_W tag=$A_TAG
    local rev="$REV" raw clog rec runs warm
    if [ "$mode" = verify ]; then runs=1; warm=0; else runs="$RUNS"; warm="$WARMUP"; fi
    raw="$OUT_ROOT/$(log_name "$arm" "$rev")"
    clog="$OUT_ROOT/$(clog_name "$arm" "$rev")"
    rec="$(rec_path "$arm")"
    if [ "$FORCE_ONE" != 1 ] && [ -f "$rec" ] && [ -f "$raw" ] && [ -f "$clog" ]; then
        if arm_gate "$arm" "$raw" "$clog" >/dev/null 2>&1; then
            say "SKIP  $arm (already PASS: $raw)"
            return 0
        fi
    fi
    local cur_md5
    cur_md5="$(md5_of "$TREE/kernels/dequant_q8_0_f16_gaudi2.o")"
    [ "$cur_md5" = "$PIN_OBJ" ] || { say "STOP  $arm: local object md5 '$cur_md5' != pinned '$PIN_OBJ'"; return 8; }
    drop_page_cache "$REMOTE_ABS"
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
    say "ARM_START $arm N=$n K=$k w=$w n_tok=$nt mode=$mode label=$lab tag=$tag kernel=dequant_q8_0_f16 object_md5=$cur_md5 runs=$runs warmup=$warm resets_before=$r0 remote_dir=$REMOTE_ABS compose=$COMPOSE"
    timeout "$TIMEOUT_S" bash docker-gaudi/run_device.sh --host "$HOST" --remote-dir "$REMOTE_ABS" --sync-check --build-dir "$TREE" \
        --env "COMPOSE_PROJECT_NAME=$COMPOSE" -- \
        env H1477PSRAM_TREE=/mnt/build_gaudi "H1477PSRAM_EXPECT_MD5=$cur_md5" \
        bash /mnt/run_logs/h1477psram_probe.sh "$n" "$k" "$nt" "$mode" "$lab" "$w" "$runs" "$warm" "$tag" >"$clog" 2>&1 || rc=$?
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
        say "PASS  $arm kernel=dequant_q8_0_f16 md5=$(rec_val "$rec" kernel_object_md5_log) verify_pass=$(rec_val "$rec" verify_pass_lines) time_lines=$(rec_val "$rec" prof_time_lines) pair_lines=$(rec_val "$rec" prof_pair_lines) sram_lines=$(rec_val "$rec" sram_lines)"
        return 0
    fi
    say "STOP  $arm: gate FAIL: $why"
    return 1
}

on_exit() { if [ "$OUR_LOCK" = 1 ]; then release_lock_logged; fi; }
trap 'on_exit' EXIT
trap 'on_exit; exit 130' INT TERM

lock_acquire || exit 5
why=$(card_busy)
if [ -n "$why" ]; then say "STOP: card not idle ($why)"; release_lock_logged; exit 3; fi

resolve_remote || { release_lock_logged; exit 1; }
upload_probe || { release_lock_logged; exit 1; }
preflight_sync || { release_lock_logged; exit 1; }

if [ "$STAGE" = preflight ]; then
    say "PREFLIGHT_DONE tree=$TREE remote=$REMOTE_ABS compose=$COMPOSE resets_now=$(reset_count) (no arms launched)"
    release_lock_logged
    exit 0
fi

BASE_RESETS=$(reset_count)
if [ -z "$BASE_RESETS" ]; then say "STOP: reset count unavailable under lock"; release_lock_logged; exit 4; fi
say "START plan=$STAGE arms=$([ "$STAGE" = one ] && echo 1 || echo "${#PLAN[@]}") resets_baseline=$BASE_RESETS tree=$TREE rev=$REV obj=$(md5_of "$TREE/kernels/dequant_q8_0_f16_gaudi2.o") remote=$REMOTE_ABS"
say "PLAN ${PLAN[*]}"

FAIL_CODE=0
if [ "$STAGE" = one ]; then
    run_one "$ONE_ARM" || FAIL_CODE=$?
else
    for pe in "${PLAN[@]}"; do
        IFS=':' read -r n k t m l w g <<<"$pe"
        a="$(arm_of "$n" "$k" "$t" "$m" "$l" "$w" "$g")"
        run_one "$a" || { FAIL_CODE=$?; break; }
    done
fi
summarize || true
if [ "$FAIL_CODE" != 0 ]; then
    say "PLAN_STOP plan=$STAGE code=$FAIL_CODE resets_after=$(reset_count) summary=$OUT_ROOT/summary.txt"
    release_lock_logged
    exit "$FAIL_CODE"
fi
say "PLAN_DONE plan=$STAGE resets_after=$(reset_count) summary=$OUT_ROOT/summary.txt"
release_lock_logged
exit 0
