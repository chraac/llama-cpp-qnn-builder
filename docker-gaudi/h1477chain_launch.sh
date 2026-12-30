#!/bin/bash
# h1477chain_launch.sh -- dev-box launcher for the h1477 Q8_0 dequant chain
# A/B on the Gaudi2 card: shipped r2 product kernel (tree u2,
# build_gaudi_chain_u2, product object md5 095440575458ea232ac6e99d281cc49c)
# vs h1477un un8 manual 8-window kernel (tree un8, build_gaudi_chain_un8,
# product object md5 c370b062ca28e87079406dd01097f940), through
# gaudi-bringup q8_strip_profile arms dequant,dequant_sram,chain,chain_sram.
#
# Both trees are built locally from b47226900b host code (q8_strip_profile with
# chain / chain_sram / SRAM window reservation and r2 -0->+0 verify rules) and
# differ only in kernels/dequant_q8_0_f16_gaudi2.c: u2 carries the shipped
# h1477 macperm r2 body source (677763801b, 16 VRF), un8 carries the h1477un
# un8 manual 8-window body (677763801b source + product-name header comment,
# 34 VRF, 0 spills). gaudi-bringup (833faebf01293547a953a7f895480656) and
# libggml-gaudi.so (dc6e692cad14c486761f591f6fda6469) are byte-identical
# between the trees.
#
# The rung's chain and chain_sram arms call product_dq_kernel ("dequant_q8_0_f16")
# literally; GAUDI_PROF_DQ_KERNEL is left unset, so all four arms load the
# tree-local kernels/dequant_q8_0_f16_gaudi2.o. The probe header records its
# md5 (kernel_object_md5 + binary_md5) and the launcher gates each arm on it.
#
# Plan (one fresh gaudi-bringup process per arm, K=5120, single n_tok each):
#   initial verify, one process per (tree, N=2048|4096), n_tok=2, tag v0
#     (verify mode: runs=1 warmup=0; 7 [PROF VERIFY] PASS lines)
#   3 interleaved timed passes (tree order P1 u2,un8; P2 un8,u2; P3 u2,un8):
#     for each tree, N in 2048,4096, n_tok in 2,32,128,512:
#       dequant,dequant_sram,chain,chain_sram in ONE process, NOVERIFY=1,
#       runs=20 warmup=5
#   final verify, one process per (tree, N), n_tok=512, tag v512
#   N=2048 SRAM strip 20 MiB, N=4096 40 MiB (fits 48 MiB); N=17408 NEVER used.
#
# Lock: /tmp/gaudi_card.lock on the card host, taken with mkdir before any
# sync/upload/run and released with rmdir in a trap on every exit path; never
# removes a lock it did not create. Polls every LOCK_POLL_S (30 s) up to
# LOCK_WAIT_S (7200 s >= 3600 s); the lock must be absent AND the card idle
# (docker ps -q == 0 and no llama-bench/llama-cli/llama-perplexity/
# llama-server/test-backend-ops/gaudi-bringup processes) for 10 consecutive
# seconds before mkdir, and the card is re-checked right after mkdir (if busy,
# rmdir OUR lock and resume waiting). Nothing is synced or uploaded before the
# lock is ours. All ssh calls in loops use ssh -n. Resets are measured fresh
# under the lock (baseline expected 1) and every arm fails-stop on any change.
#
# Isolation: two remote dirs ~/gaudi-device-chain-u2 and
# ~/gaudi-device-chain-un8 with compose projects gaudi-chain-u2 and
# gaudi-chain-un8 passed to run_device.sh as --env COMPOSE_PROJECT_NAME=..., so
# neither tree overwrites the other and peer containers never collide. Remote
# logs land in run_logs/gaudi/device/h1477chain/<u2|un8>/ locally; nothing
# touches ~/gaudi-device or docker-gaudi/docker-compose-run.yml.
#
# usage: bash docker-gaudi/h1477chain_launch.sh <list|preflight|all|one <arm>|summary>
#   list       print the 56-arm plan
#   preflight  lock, upload probe, sync+preflight BOTH trees, release lock
#   all        full plan (56 fresh device processes)
#   one <arm>  one arm, e.g. u2_2048x5120_nt2_timed_p1
#   summary    rebuild run_logs/gaudi/device/h1477chain/summary.txt (offline)
#
# Env overrides: H1477CHAIN_HOST, H1477CHAIN_TREE_U2, H1477CHAIN_TREE_UN8,
# H1477CHAIN_REMOTE_DIR_U2, H1477CHAIN_REMOTE_DIR_UN8,
# H1477CHAIN_COMPOSE_U2, H1477CHAIN_COMPOSE_UN8, H1477CHAIN_OUT_ROOT,
# H1477CHAIN_LOCK_WAIT_S, H1477CHAIN_LOCK_POLL_S, H1477CHAIN_TIMEOUT_S,
# H1477CHAIN_RUNS (20), H1477CHAIN_WARMUP (5), H1477CHAIN_NO_SKIP (0).
#
# Exit codes: 0 complete, 1 arm failed / gate FAIL, 2 usage, 3 card busy,
# 4 card reset / reset count unreadable, 5 lock not acquired, 6 hard fault,
# 7 raw log missing, 8 local object md5 mismatch.
set -u
cd "$(dirname "$0")/.." || exit 1

HOST="${H1477CHAIN_HOST:-chraac@192.168.1.115}"
TREE_ARG_U2="${H1477CHAIN_TREE_U2:-build_gaudi_chain_u2}"
TREE_ARG_UN8="${H1477CHAIN_TREE_UN8:-build_gaudi_chain_un8}"
REMOTE_DIR_U2="${H1477CHAIN_REMOTE_DIR_U2:-~/gaudi-device-chain-u2}"
REMOTE_DIR_UN8="${H1477CHAIN_REMOTE_DIR_UN8:-~/gaudi-device-chain-un8}"
COMPOSE_U2="${H1477CHAIN_COMPOSE_U2:-gaudi-chain-u2}"
COMPOSE_UN8="${H1477CHAIN_COMPOSE_UN8:-gaudi-chain-un8}"
OUT_ROOT="${H1477CHAIN_OUT_ROOT:-run_logs/gaudi/device/h1477chain}"
LOG="$OUT_ROOT/launch.log"
PROBE_LOCAL="docker-gaudi/h1477chain_probe.sh"
SUMMARY_PY="docker-gaudi/h1477chain_summary.py"
LOCK_WAIT_S="${H1477CHAIN_LOCK_WAIT_S:-7200}"
LOCK_POLL_S="${H1477CHAIN_LOCK_POLL_S:-30}"
TIMEOUT_S="${H1477CHAIN_TIMEOUT_S:-1800}"
RUNS="${H1477CHAIN_RUNS:-20}"
WARMUP="${H1477CHAIN_WARMUP:-5}"
LOCK_PATH="/tmp/gaudi_card.lock"

K=5120
NS=(2048 4096)
NTOKS=(2 32 128 512)
LABELS_ALL=(u2 un8)

PIN_BRINGUP="833faebf01293547a953a7f895480656"
PIN_LIBGAUDI="dc6e692cad14c486761f591f6fda6469"
PIN_LIBSCAL="c129c138ad9df07dd62014fc3d47c62b"
PIN_LIBHL="0afab21ba68226c71d8489da66a609a4"
PIN_LUT="f1af3039183cfc49dccd48fc14bea483"
PIN_LUT32="b5de768aa9e215d7f063d477a32e02a8"
PIN_U2_OBJ="095440575458ea232ac6e99d281cc49c"
PIN_UN8_OBJ="c370b062ca28e87079406dd01097f940"
PIN_U2_TEXT="699229df6a5db93c2e99d9b20d029bf5"
PIN_UN8_TEXT="1e504a69c004ba803fc21cf831b80d05"
PIN_CAST_OUT="0a8361745efad2c1e955625d05d2064c"
PIN_CAST_IN="0f055898b6b785c71fd49c6b937c19d2"
MD5_FILES="gaudi-bringup libggml-gaudi.so libscal.so libhl_logger.so kernels/dequant_q8_0_f16_gaudi2.o kernels/cast_f32_to_f16_gaudi2.o kernels/cast_f16_to_f32_gaudi2.o"
LUT_FILES="kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin"
PREFLIGHT_FILES="$MD5_FILES $LUT_FILES test-backend-ops"
REQ_FILES="gaudi-bringup test-backend-ops libggml-gaudi.so libscal.so libhl_logger.so kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin kernels/dequant_q8_0_f16_gaudi2.o kernels/cast_f32_to_f16_gaudi2.o kernels/cast_f16_to_f32_gaudi2.o"

arm_of() { echo "${1}_${2}x${3}_nt${4}_${5}_${6}"; }

build_plan() {
    PLAN=()
    local lab n nt p
    # initial verify at n_tok=2 (n_tok 2 is the proven r2/SRAM verify point)
    for lab in "${LABELS_ALL[@]}"; do
        for n in "${NS[@]}"; do
            PLAN+=("${lab}:${n}:${K}:2:verify:v0")
        done
    done
    # 3 interleaved timed passes: P1 u2,un8; P2 un8,u2; P3 u2,un8
    local labs
    for p in p1 p2 p3; do
        if [ "$p" = p2 ]; then labs=(un8 u2); else labs=(u2 un8); fi
        for lab in "${labs[@]}"; do
            for n in "${NS[@]}"; do
                for nt in "${NTOKS[@]}"; do
                    PLAN+=("${lab}:${n}:${K}:${nt}:timed:${p}")
                done
            done
        done
    done
    # final verify at n_tok=512 (after timed passes so a 512 refusal cannot
    # hide any timing data; 4 sampled tokens, host ref format already known)
    for lab in "${LABELS_ALL[@]}"; do
        for n in "${NS[@]}"; do
            PLAN+=("${lab}:${n}:${K}:512:verify:v512")
        done
    done
}
build_plan

STAGE="${1:-}"
FORCE_ONE=0
ONE_ARM=""
usage() {
    cat >&2 <<'EOF'
usage: h1477chain_launch.sh <list|preflight|all|one <arm>|summary>
  list       print the 56-arm plan
  preflight  lock the card, upload probe, sync+preflight BOTH trees (no arms)
  all        run the full plan (initial verify v0, 3 interleaved timed passes, final verify v512)
  one <arm>  run one arm, e.g. u2_2048x5120_nt2_timed_p1
  summary    rebuild run_logs/gaudi/device/h1477chain/summary.txt from raw logs (offline)
EOF
    exit 2
}
case "$STAGE" in
    list|preflight|all|summary) ;;
    one)
        [ -n "${2:-}" ] || usage
        found=0
        for pe in "${PLAN[@]}"; do
            IFS=':' read -r b n k t m g <<<"$pe"
            if [ "$(arm_of "$b" "$n" "$k" "$t" "$m" "$g")" = "$2" ]; then found=1; fi
        done
        [ "$found" = 1 ] || usage
        ONE_ARM="$2"; FORCE_ONE=1 ;;
    *) usage ;;
esac
if [ "${H1477CHAIN_NO_SKIP:-0}" = 1 ]; then FORCE_ONE=1; fi

print_plan_rows() {
    local pe lab n k nt mode tag a runs warm vexp
    for pe in "${PLAN[@]}"; do
        IFS=':' read -r lab n k nt mode tag <<<"$pe"
        a="$(arm_of "$lab" "$n" "$k" "$nt" "$mode" "$tag")"
        if [ "$mode" = verify ]; then runs=1; warm=0; vexp=run; else runs="$RUNS"; warm="$WARMUP"; vexp=skip; fi
        printf "  %-32s label=%-3s tree=%-19s N=%-5s K=%s n_tok=%-4s mode=%-6s tag=%-4s verify=%s runs=%s warmup=%s\n" \
            "$a" "$lab" "$( [ "$lab" = u2 ] && echo build_gaudi_chain_u2 || echo build_gaudi_chain_un8 )" \
            "$n" "$k" "$nt" "$mode" "$tag" "$vexp" "$runs" "$warm"
    done
}
if [ "$STAGE" = list ]; then
    echo "h1477chain_launch.sh plan ($((${#PLAN[@]})) arms; one fresh process per arm; K=5120):"
    echo "  u2  = build_gaudi_chain_u2  product kernel dequant_q8_0_f16 = shipped r2 (object md5 $PIN_U2_OBJ, .text $PIN_U2_TEXT)"
    echo "  un8 = build_gaudi_chain_un8 product kernel dequant_q8_0_f16 = h1477un un8 manual 8-window (object md5 $PIN_UN8_OBJ, .text $PIN_UN8_TEXT)"
    echo "  both trees: b47226900b host code; gaudi-bringup $PIN_BRINGUP, libggml-gaudi.so $PIN_LIBGAUDI (byte-identical)"
    echo "  remote dirs: $REMOTE_DIR_U2 (project $COMPOSE_U2), $REMOTE_DIR_UN8 (project $COMPOSE_UN8); logs under $OUT_ROOT/{u2,un8}/"
    print_plan_rows
    echo "  arms per process: dequant,dequant_sram,chain,chain_sram (SRAM window N*K*2: N=2048 20 MiB, N=4096 40 MiB; N=17408 NEVER)"
    echo "  locked sequence (all stage): initial verify v0 (n_tok=2) -> 3 interleaved timed passes P1 u2,un8 / P2 un8,u2 / P3 u2,un8 (n_tok 2,32,128,512) -> final verify v512 (n_tok=512)"
    echo "  lock: $LOCK_PATH on $HOST, wait ${LOCK_WAIT_S}s, poll ${LOCK_POLL_S}s, 10s idle stability before mkdir"
    exit 0
fi

die() { echo "h1477chain_launch: $*" >&2; exit 1; }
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
TREE_U2="$(resolve_tree "$TREE_ARG_U2")" || die "build tree missing: $TREE_ARG_U2"
TREE_UN8="$(resolve_tree "$TREE_ARG_UN8")" || die "build tree missing: $TREE_ARG_UN8"

tree_for() { if [ "$1" = u2 ]; then printf '%s\n' "$TREE_U2"; else printf '%s\n' "$TREE_UN8"; fi; }
pin_for() { if [ "$1" = u2 ]; then printf '%s\n' "$PIN_U2_OBJ"; else printf '%s\n' "$PIN_UN8_OBJ"; fi; }
compose_for() { if [ "$1" = u2 ]; then printf '%s\n' "$COMPOSE_U2"; else printf '%s\n' "$COMPOSE_UN8"; fi; }
out_for() { printf '%s/%s\n' "$OUT_ROOT" "$1"; }
rev_file_for() { if [ "$1" = u2 ]; then printf '%s\n' "chainu2_rev.txt"; else printf '%s\n' "chainun8_rev.txt"; fi; }
remote_arg_for() { if [ "$1" = u2 ]; then printf '%s\n' "$REMOTE_DIR_U2"; else printf '%s\n' "$REMOTE_DIR_UN8"; fi; }
remote_name_for() { if [ "$1" = u2 ]; then printf '%s\n' "gaudi-device-chain-u2"; else printf '%s\n' "gaudi-device-chain-un8"; fi; }

REV_U2="$(head -n 1 "$TREE_U2/chainu2_rev.txt" 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
REV_UN8="$(head -n 1 "$TREE_UN8/chainun8_rev.txt" 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
rev_for() { if [ "$1" = u2 ]; then printf '%s\n' "$REV_U2"; else printf '%s\n' "$REV_UN8"; fi; }

mkdir -p "$OUT_ROOT" "$OUT_ROOT/u2" "$OUT_ROOT/un8" || die "cannot create $OUT_ROOT"

summarize() {
    local sfile="$OUT_ROOT/summary.txt" rc=0
    [ -f "$SUMMARY_PY" ] || die "missing summary script: $SUMMARY_PY"
    python -I "$SUMMARY_PY" \
        --out-root "$OUT_ROOT" \
        --rev-u2 "$REV_U2" --rev-un8 "$REV_UN8" \
        --tree-u2 "$TREE_U2" --tree-un8 "$TREE_UN8" \
        --pin-u2 "$PIN_U2_OBJ" --pin-un8 "$PIN_UN8_OBJ" \
        --runs "$RUNS" --warmup "$WARMUP" \
        --md5-files "$MD5_FILES" --lut-files "$LUT_FILES" \
        --plan "${PLAN[@]}" >"$sfile" 2>&1 || rc=$?
    cat "$sfile"
    return "$rc"
}

check_local_pins() { # <label>
    local label=$1 tree bad=0 rel got want
    tree="$(tree_for "$label")"
    [ -n "$REV_U2" ] || { say "LOCAL PIN MISMATCH $label rev file blank (chainu2_rev.txt)"; bad=$((bad + 1)); }
    [ -n "$REV_UN8" ] || { say "LOCAL PIN MISMATCH $label rev file blank (chainun8_rev.txt)"; bad=$((bad + 1)); }
    for rel in $REQ_FILES; do
        [ -f "$tree/$rel" ] || { say "LOCAL MISSING $label/$rel ($tree)"; bad=$((bad + 1)); }
    done
    local rf
    rf="$(rev_file_for "$label")"
    [ -f "$tree/$rf" ] || { say "LOCAL MISSING $label/$rf"; bad=$((bad + 1)); }
    for rel in gaudi-bringup:${PIN_BRINGUP} libggml-gaudi.so:${PIN_LIBGAUDI} libscal.so:${PIN_LIBSCAL} libhl_logger.so:${PIN_LIBHL} kernels/tpc_func_lut.bin:${PIN_LUT} kernels/tpc_func_lut32.bin:${PIN_LUT32} kernels/dequant_q8_0_f16_gaudi2.o:$(pin_for "$label") kernels/cast_f32_to_f16_gaudi2.o:${PIN_CAST_OUT} kernels/cast_f16_to_f32_gaudi2.o:${PIN_CAST_IN}; do
        got="$(md5_of "$tree/${rel%:*}")"
        want="${rel##*:}"
        if [ "$got" != "$want" ]; then
            say "LOCAL PIN MISMATCH $label/${rel%:*}: actual=${got:-missing} pinned=${want}"
            bad=$((bad + 1))
        fi
    done
    for _s in q8_strip_profile dequant_sram chain_sram hbm_mismatches; do
        local c
        c=$(grep -ao "$_s" "$tree/gaudi-bringup" 2>/dev/null | wc -l | tr -d ' \r\n')
        [ "${c:-0}" -gt 0 ] || { say "LOCAL MISSING token '$_s' in $label/gaudi-bringup"; bad=$((bad + 1)); }
    done
    if [ "$label" = u2 ]; then
        [ "$(md5_of "$TREE_U2/kernels/dequant_q8_0_f16_gaudi2.o")" = "$PIN_U2_OBJ" ] || bad=$((bad + 1))
    else
        [ "$(md5_of "$TREE_UN8/kernels/dequant_q8_0_f16_gaudi2.o")" = "$PIN_UN8_OBJ" ] || bad=$((bad + 1))
    fi
    if [ "$bad" != 0 ]; then
        say "STOP: local tree $label ($tree) failed pin checks ($bad problems)"
        return 1
    fi
    return 0
}

if [ "$STAGE" = summary ]; then
    check_local_pins u2 || true
    check_local_pins un8 || true
    summarize || true
    exit 0
fi

[ -f "$PROBE_LOCAL" ] || die "missing probe script: $PROBE_LOCAL"
check_local_pins u2 || exit 1
check_local_pins un8 || exit 1
if [ "$PIN_U2_OBJ" = "$PIN_UN8_OBJ" ]; then
    die "u2 and un8 object pins are equal -- the trees must differ only in dequant_q8_0_f16_gaudi2.o"
fi
say "LOCAL_TREES_OK u2=$TREE_U2 rev=$REV_U2 obj=$(md5_of "$TREE_U2/kernels/dequant_q8_0_f16_gaudi2.o") un8=$TREE_UN8 rev=$REV_UN8 obj=$(md5_of "$TREE_UN8/kernels/dequant_q8_0_f16_gaudi2.o")"
say "LOCAL_HOST_MD5 $PIN_BRINGUP gaudi-bringup $PIN_LIBGAUDI libggml-gaudi.so (byte-identical both trees)"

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
drop_page_cache() { # <remote-abs>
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
    # Coordinator rule: only take the card once /tmp/gaudi_card.lock is absent
    # AND docker ps -q == 0 AND no card processes for 10 consecutive seconds;
    # poll every LOCK_POLL_S, bounded to LOCK_WAIT_S. Nothing is synced or
    # uploaded before the lock is ours.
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

REMOTE_ABS_U2=""; REMOTE_LOGS_U2=""
REMOTE_ABS_UN8=""; REMOTE_LOGS_UN8=""
set_remote_abs() { # <label> <abs>
    if [ "$1" = u2 ]; then REMOTE_ABS_U2="$2"; REMOTE_LOGS_U2="$2/run_logs"; else REMOTE_ABS_UN8="$2"; REMOTE_LOGS_UN8="$2/run_logs"; fi
}
remote_abs_for() { if [ "$1" = u2 ]; then printf '%s\n' "$REMOTE_ABS_U2"; else printf '%s\n' "$REMOTE_ABS_UN8"; fi; }
remote_logs_for() { if [ "$1" = u2 ]; then printf '%s\n' "$REMOTE_LOGS_U2"; else printf '%s\n' "$REMOTE_LOGS_UN8"; fi; }

resolve_remote() { # <label>
    local label=$1 raw_arg rname abs
    raw_arg="$(remote_arg_for "$label")"
    rname="$(remote_name_for "$label")"
    abs=$(sshqn "mkdir -p $raw_arg && cd $raw_arg && pwd" 2>/dev/null | tr -d '\r' | tail -1)
    [ -n "$abs" ] || { say "STOP: cannot resolve remote dir '$raw_arg' ($label)"; return 1; }
    case "$abs" in */run_logs|*/build_gaudi) say "STOP: refusing remote dir '$abs' ($label)"; return 1 ;; esac
    case "$abs" in */${rname}) ;; *) say "STOP: remote dir '$abs' is not the isolated ~/$rname ($label)"; return 1 ;; esac
    set_remote_abs "$label" "$abs"
    return 0
}

upload_probe() { # <label>
    local label=$1 logs lm rm
    logs="$(remote_logs_for "$label")"
    sshqn "mkdir -p $logs" >/dev/null 2>&1 || return 1
    sshq "cat > $logs/h1477chain_probe.sh" < "$PROBE_LOCAL" || return 1
    lm=$(md5sum "$PROBE_LOCAL" | awk '{print $1}')
    rm=$(sshqn "md5sum $logs/h1477chain_probe.sh" 2>/dev/null | awk '{print $1}' | tr -d '\r' | tail -1)
    [ "$lm" = "$rm" ] || { say "STOP: probe upload md5 mismatch $label local=$lm remote=$rm"; return 1; }
    say "PROBE_UPLOADED $label remote=$logs/h1477chain_probe.sh md5=$rm"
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

preflight_sync() { # <label>
    local label=$1 tree abs logs compose pin rev out rc=0 rel got want n=0 bad=0 seen=" " tag
    tree="$(tree_for "$label")"; abs="$(remote_abs_for "$label")"; logs="$(remote_logs_for "$label")"
    compose="$(compose_for "$label")"; pin="$(pin_for "$label")"; rev="$(rev_for "$label")"
    say "PREFLIGHT $label sync+verify tree=$tree remote_dir=$abs compose_project=$compose"
    sshqn "rm -f $abs/.sync_hash" >/dev/null 2>&1 || true
    out="$OUT_ROOT/preflight_$label.log"
    timeout 900 bash docker-gaudi/run_device.sh --host "$HOST" --remote-dir "$abs" --sync-check --build-dir "$tree" \
        --env "COMPOSE_PROJECT_NAME=$compose" -- \
        env H1477CHAIN_TREE=/mnt/build_gaudi H1477CHAIN_LABEL="$label" H1477CHAIN_EXPECT_MD5="$pin" \
        bash /mnt/run_logs/h1477chain_probe.sh preflight >"$out" 2>&1 || rc=$?
    if ! grep -aq 'PREFLIGHT_OK' "$out" || grep -aq 'PREFLIGHT_FAIL' "$out"; then
        say "STOP: preflight $label failed rc=$rc ($out)"
        return 1
    fi
    while read -r tag rel got; do
        [ "$tag" = PREFLIGHT_MD5 ] || continue
        [ -n "$rel" ] && [ -n "$got" ] || continue
        want="$(md5_of "$tree/$rel")"
        n=$((n + 1))
        seen="${seen}${rel} "
        if [ -z "$want" ] || [ "$want" != "$got" ]; then
            say "PREFLIGHT_MD5 MISMATCH $label $rel local=${want:-missing} remote=${got:-missing}"
            bad=$((bad + 1))
        else
            say "PREFLIGHT_MD5 OK $label $rel $got"
        fi
    done < <(grep -a '^PREFLIGHT_MD5 ' "$out" | tr -d '\r')
    for rel in $PREFLIGHT_FILES; do
        case "$seen" in *" $rel "*) ;; *) say "PREFLIGHT_MD5 MISSING $label $rel"; bad=$((bad + 1)) ;; esac
    done
    local rrev
    rrev="$(grep -a '^PREFLIGHT_REV ' "$out" | head -1 | sed 's/^PREFLIGHT_REV //' | tr -d '\r')"
    if [ "$rrev" != "$rev" ]; then
        say "PREFLIGHT_REV MISMATCH $label remote='$rrev' local='$rev'"
        bad=$((bad + 1))
    fi
    if [ "$bad" != 0 ] || [ "$n" -ne 10 ]; then
        say "STOP: preflight $label md5/rev gate failed (checked=$n bad=$bad, want 10 files) ($out)"
        return 1
    fi
    say "PREFLIGHT OK $label: $n runtime/object files verified after sync, md5 == local and pinned; rev=$rrev object=$(md5_of "$tree/kernels/dequant_q8_0_f16_gaudi2.o") ($out)"
    return 0
}

arm_parse() {
    local arm="$1" f1 f2 f3 f4 f5 extra
    A_LABEL=""; A_N=""; A_K=""; A_NTOK=""; A_MODE=""; A_TAG=""; A_SHAPE=""
    IFS='_' read -r f1 f2 f3 f4 f5 extra <<<"$arm"
    [ -z "${extra:-}" ] || return 1
    case "$f1" in u2|un8) ;; *) return 1 ;; esac
    case "$f2" in *x*) ;; *) return 1 ;; esac
    local n="${f2%x*}" k="${f2#*x}"
    case "$n" in ''|*[!0-9]*) return 1 ;; esac
    case "$k" in ''|*[!0-9]*) return 1 ;; esac
    case "$f3" in nt*) ;; *) return 1 ;; esac
    local nt="${f3#nt}"
    case "$nt" in ''|*[!0-9]*|0) return 1 ;; esac
    case "$f4" in verify|timed) ;; *) return 1 ;; esac
    case "$f5" in ''|*[!A-Za-z0-9.-]*) return 1 ;; esac
    A_LABEL="$f1"; A_SHAPE="$f2"; A_N="$n"; A_K="$k"; A_NTOK="$nt"; A_MODE="$f4"; A_TAG="$f5"
    return 0
}

log_name() { echo "$1.${2}.log"; }
clog_name() { echo "console_$1.${2}.log"; }
rec_path() { echo "$(out_for "$1")/record_$2.txt"; }

arm_gate() { # <arm> <raw> <clog>; prints reason on fail; 0 pass / 1 fail
    local arm=$1 raw=$2 clog=$3
    arm_parse "$arm" || { echo "bad arm name '$arm'"; return 1; }
    local label=$A_LABEL n=$A_N k=$A_K nt=$A_NTOK mode=$A_MODE tag=$A_TAG
    local tree pin rev exp_runs exp_warm exp_ver exp_pass_ver vexp nover
    tree="$(tree_for "$label")"; pin="$(pin_for "$label")"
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
    dq_local="$(md5_of "$tree/kernels/dequant_q8_0_f16_gaudi2.o")"
    [ "$dq_local" = "$pin" ] || { echo "local object md5 '$dq_local' != pinned '$pin' for $label"; return 1; }
    grep -aq "^kernel_dequant: dequant_q8_0_f16$" "$raw" || { echo "kernel_dequant header != dequant_q8_0_f16"; return 1; }
    prof_grep "$raw" "^\[PROF REGIME\] carrier=scal-pass-in-pass-mme .*mme_in_pass_ready=1 mme_buffers_fenced=1 .*kernel_dequant=dequant_q8_0_f16 .*runs=${exp_runs} warmup=${exp_warm} sweep=grid noverify=${nover}$" | grep -qa . \
        || { echo "[PROF REGIME] mismatch (want kernel dequant_q8_0_f16 runs=$exp_runs warmup=$exp_warm grid noverify=$nover)"; return 1; }
    prof_grep "$raw" "^\[PROF DQ\] kernel_dequant=dequant_q8_0_f16 verify=${vexp} noverify=${nover} shape_match=1 verify_ntoks=1$" | grep -qa . \
        || { echo "[PROF DQ] mismatch (want verify=$vexp noverify=$nover shape_match=1 verify_ntoks=1)"; return 1; }
    local md5log exp_log dq_sum
    md5log=$(grep -a '^kernel_object_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
    [ "$md5log" = "$pin" ] || { echo "header kernel_object_md5 '$md5log' != pinned '$pin'"; return 1; }
    exp_log=$(grep -a '^expect_kernel_object_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
    [ "$exp_log" = "$pin" ] || { echo "header expect_kernel_object_md5 '$exp_log' != pinned '$pin'"; return 1; }
    exp_log=$(grep -a '^pinned_kernel_object_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
    [ "$exp_log" = "$pin" ] || { echo "header pinned_kernel_object_md5 '$exp_log' != pinned '$pin'"; return 1; }
    dq_sum=$(grep -a 'dequant_md5 actual=' "$raw" 2>/dev/null | head -1 | sed -n 's/.*actual=\([0-9a-f]*\) expect=\([0-9a-f]*\) match=\([01]\).*/\1 \2 \3/p')
    [ "$dq_sum" = "$pin $pin 1" ] || { echo "probe dequant_md5 line '$dq_sum' != '$pin $pin 1'"; return 1; }
    local lm rm ll rl
    lm="$(local_md5_list "$tree")"; rm="$(raw_md5_list "$raw")"
    [ -n "$lm" ] && [ "$lm" = "$rm" ] || { echo "binary md5 mismatch (local '$lm' remote '$rm')"; return 1; }
    ll="$(local_luts_md5 "$tree")"; rl="$(raw_luts_md5 "$raw")"
    [ -n "$ll" ] && [ "$ll" = "$rl" ] || { echo "luts md5 mismatch (local '$ll' remote '$rl')"; return 1; }
    local ntime nmme nsum nref nsram nverpass nverfail nverall tcount ta tc
    ntime=$(prof_cnt_re "$raw" '^\[PROF TIME\]')
    nmme=$(prof_cnt_re "$raw" '^\[PROF MME\]')
    nsum=$(prof_cnt_re "$raw" '^\[PROF SUM\]')
    nref=$(prof_cnt_re "$raw" '^\[PROF REFUSE\]')
    local res_bytes=$((n * k * 2))
    nsram=$(prof_cnt_re "$raw" "^\[PROF SRAM\] base=0x[1-9a-fA-F][0-9a-fA-F]* reserved_bytes=${res_bytes} ")
    nverpass=$(prof_cnt_re "$raw" '^\[PROF VERIFY\].*result=PASS')
    nverfail=$(prof_cnt_re "$raw" '^\[PROF VERIFY\].*result=FAIL')
    nverall=$(prof_cnt_re "$raw" '^\[PROF VERIFY\]')
    [ "$ntime" -eq 4 ] || { echo "timing lines=$ntime (want 4)"; return 1; }
    [ "$nmme" -eq 0 ] || { echo "MME lines=$nmme (want 0)"; return 1; }
    [ "$nsum" -eq 0 ] || { echo "SUM lines=$nsum (want 0)"; return 1; }
    [ "$nref" -eq 0 ] || { echo "refusals=$nref"; return 1; }
    [ "$nsram" -eq 1 ] || { echo "SRAM lines=$nsram (want 1 with reserved_bytes=$res_bytes)"; return 1; }
    tcount=0
    for ta in dequant dequant_sram chain chain_sram; do
        tc=$(prof_cnt_re "$raw" "^\[PROF TIME\] shape=${n}x${k} N=${n} K=${k} n_tok=${nt} arm=${ta} median=[0-9.]+ min=[0-9.]+ max=[0-9.]+ runs=${exp_runs} warmup=${exp_warm} ok=1$")
        [ "$tc" -eq 1 ] && tcount=$((tcount + 1))
    done
    [ "$tcount" -eq 4 ] || { echo "expected 4 [PROF TIME] arms (dequant,dequant_sram,chain,chain_sram) with runs=$exp_runs warmup=$exp_warm ok=1; matched $tcount"; return 1; }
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
            "dequant_sram:^\[PROF VERIFY\] shape=${n}x${k} n_tok=${nt} check=dequant_sram result=PASS compared=${cmp_dq} mismatches=0 hbm_mismatches=0 negzero_to_poszero=[0-9]+ sram_base=0x[0-9a-f]+ " \
            "mme_sram:^\[PROF VERIFY\] shape=${n}x${k} n_tok=${nt} check=mme_sram result=PASS tokens=${cmp_toks}/${nt} compared=${cmp_mc} mismatches=0 ref_bitdiff=[0-9]+ hbm_bitdiff=0 nans=0 sentinel_left=0 " \
            "chain_sram:^\[PROF VERIFY\] shape=${n}x${k} n_tok=${nt} check=chain_sram result=PASS tokens=${cmp_toks}/${nt} compared=${cmp_mc} mismatches=0 outside_bad=0 hbm_bitdiff=0 nans=0 "; do
            local cname="${_c%%:*}" cpat="${_c#*:}" cc
            cc=$(prof_cnt_re "$raw" "$cpat")
            [ "$cc" -eq 1 ] || { echo "verify check $cname lines=$cc (want 1 matching PASS/zero fields)"; return 1; }
        done
    fi
    return 0
}

write_record() { # <arm> <rc> <r0> <r1> <elapsed> <raw> <clog> <gate_rc>
    local arm=$1 rc=$2 r0=$3 r1=$4 elapsed=$5 raw=$6 clog=$7 gate_rc=$8
    arm_parse "$arm"
    local label=$A_LABEL n=$A_N k=$A_K nt=$A_NTOK mode=$A_MODE tag=$A_TAG
    local tree pin rec fl=0 fs="" _f2
    tree="$(tree_for "$label")"; pin="$(pin_for "$label")"
    rec="$(rec_path "$label" "$arm")"
    local ntime nmme nsum nref nsram nverpass nverfail ndq ndqs lm rm ll rl kmd dq_act
    ntime=$(prof_cnt_re "$raw" '^\[PROF TIME\]')
    nmme=$(prof_cnt_re "$raw" '^\[PROF MME\]')
    nsum=$(prof_cnt_re "$raw" '^\[PROF SUM\]')
    nref=$(prof_cnt_re "$raw" '^\[PROF REFUSE\]')
    nsram=$(prof_cnt_re "$raw" "^\[PROF SRAM\] base=0x[1-9a-fA-F][0-9a-fA-F]* reserved_bytes=$((n * k * 2)) ")
    nverpass=$(prof_cnt_re "$raw" '^\[PROF VERIFY\].*result=PASS')
    nverfail=$(prof_cnt_re "$raw" '^\[PROF VERIFY\].*result=FAIL')
    ndq=$(prof_cnt_re "$raw" '^\[PROF VERIFY\].*check=dequant result=PASS')
    ndqs=$(prof_cnt_re "$raw" '^\[PROF VERIFY\].*check=dequant_sram result=PASS.*hbm_mismatches=0')
    lm="$(local_md5_list "$tree")"; rm="$(raw_md5_list "$raw")"
    ll="$(local_luts_md5 "$tree")"; rl="$(raw_luts_md5 "$raw")"
    kmd=$(grep -a '^kernel_object_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
    dq_act=$(grep -a 'dequant_md5 actual=' "$raw" 2>/dev/null | head -1 | sed -n 's/.*actual=\([0-9a-f]*\).*/\1/p')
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
        echo "label=$label"
        echo "shape=$A_SHAPE"
        echo "N=$n"
        echo "K=$k"
        echo "n_tok=$nt"
        echo "mode=$mode"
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
        echo "kernel_object_md5_pinned=$pin"
        echo "dequant_md5_probe=$dq_act"
        echo "prof_time_lines=$ntime"
        echo "prof_mme_lines=$nmme"
        echo "prof_sum_lines=$nsum"
        echo "prof_refuse_lines=$nref"
        echo "sram_lines=$nsram"
        echo "verify_pass_lines=$nverpass"
        echo "verify_fail_lines=$nverfail"
        echo "check_dequant_ok_lines=$ndq"
        echo "check_dequant_sram_ok_lines=$ndqs"
        echo "raw_log=$raw"
        echo "console_log=$clog"
    } > "$rec"
}
rec_val() {
    local rec="$1" fld=$2
    if [ -f "$rec" ]; then sed -n "s/^$fld=//p" "$rec" | head -1 | tr -d '\r'; fi
}

BASE_RESETS=""
run_one() { # <arm>
    local arm=$1
    arm_parse "$arm" || { say "STOP: bad arm '$arm'"; return 2; }
    local label=$A_LABEL n=$A_N k=$A_K nt=$A_NTOK mode=$A_MODE tag=$A_TAG
    local tree pin rev out compose remote_abs
    tree="$(tree_for "$label")"; pin="$(pin_for "$label")"; rev="$(rev_for "$label")"; out="$(out_for "$label")"
    compose="$(compose_for "$label")"; remote_abs="$(remote_abs_for "$label")"
    local runs warm
    if [ "$mode" = verify ]; then runs=1; warm=0; else runs="$RUNS"; warm="$WARMUP"; fi
    local raw="$out/$(log_name "$arm" "$rev")"
    local clog="$out/$(clog_name "$arm" "$rev")"
    local rec
    rec="$(rec_path "$label" "$arm")"
    if [ "$FORCE_ONE" != 1 ] && [ -f "$rec" ] && [ -f "$raw" ] && [ -f "$clog" ]; then
        if arm_gate "$arm" "$raw" "$clog" >/dev/null 2>&1; then
            say "SKIP  $arm (already PASS: $raw)"
            return 0
        fi
    fi
    local cur_md5
    cur_md5="$(md5_of "$tree/kernels/dequant_q8_0_f16_gaudi2.o")"
    [ "$cur_md5" = "$pin" ] || { say "STOP  $arm: local object md5 '$cur_md5' != pinned '$pin'"; return 8; }
    drop_page_cache "$remote_abs"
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
    say "ARM_START $arm label=$label N=$n K=$k n_tok=$nt mode=$mode tag=$tag kernel=dequant_q8_0_f16 object_md5=$cur_md5 runs=$runs warmup=$warm resets_before=$r0 remote_dir=$remote_abs compose=$compose"
    timeout "$TIMEOUT_S" bash docker-gaudi/run_device.sh --host "$HOST" --remote-dir "$remote_abs" --sync-check --build-dir "$tree" \
        --env "COMPOSE_PROJECT_NAME=$compose" -- \
        env H1477CHAIN_TREE=/mnt/build_gaudi H1477CHAIN_LABEL="$label" "H1477CHAIN_EXPECT_MD5=$cur_md5" \
        bash /mnt/run_logs/h1477chain_probe.sh "$label" "$n" "$k" "$nt" "$mode" "$runs" "$warm" "$tag" >"$clog" 2>&1 || rc=$?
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
        say "PASS  $arm kernel=dequant_q8_0_f16 md5=$(rec_val "$rec" kernel_object_md5_log) verify_pass=$(rec_val "$rec" verify_pass_lines) time_lines=$(rec_val "$rec" prof_time_lines) check_dequant=$(rec_val "$rec" check_dequant_ok_lines) check_dequant_sram=$(rec_val "$rec" check_dequant_sram_ok_lines)"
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

# labels to prepare: both for preflight/all, only the arm's label for one
if [ "$STAGE" = one ]; then
    arm_parse "$ONE_ARM" || { release_lock_logged; exit 2; }
    LABELS_NEEDED=("$A_LABEL")
else
    LABELS_NEEDED=("${LABELS_ALL[@]}")
fi
for lab in "${LABELS_NEEDED[@]}"; do
    resolve_remote "$lab" || { release_lock_logged; exit 1; }
done
for lab in "${LABELS_NEEDED[@]}"; do
    upload_probe "$lab" || { release_lock_logged; exit 1; }
done
for lab in "${LABELS_NEEDED[@]}"; do
    preflight_sync "$lab" || { release_lock_logged; exit 1; }
done

if [ "$STAGE" = preflight ]; then
    say "PREFLIGHT_DONE trees u2=$TREE_U2 un8=$TREE_UN8 remotes u2=$(remote_abs_for u2) un8=$(remote_abs_for un8) compose u2=$COMPOSE_U2 un8=$COMPOSE_UN8 resets_now=$(reset_count) (no arms launched)"
    release_lock_logged
    exit 0
fi

BASE_RESETS=$(reset_count)
if [ -z "$BASE_RESETS" ]; then say "STOP: reset count unavailable under lock"; release_lock_logged; exit 4; fi
say "START plan=$STAGE arms=$([ "$STAGE" = one ] && echo 1 || echo "${#PLAN[@]}") resets_baseline=$BASE_RESETS u2_tree=$TREE_U2 u2_rev=$REV_U2 u2_obj=$(md5_of "$TREE_U2/kernels/dequant_q8_0_f16_gaudi2.o") u2_remote=$(remote_abs_for u2) un8_tree=$TREE_UN8 un8_rev=$REV_UN8 un8_obj=$(md5_of "$TREE_UN8/kernels/dequant_q8_0_f16_gaudi2.o") un8_remote=$(remote_abs_for un8)"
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
    say "PLAN_STOP plan=$STAGE code=$FAIL_CODE resets_after=$(reset_count) summary=$OUT_ROOT/summary.txt"
    release_lock_logged
    exit "$FAIL_CODE"
fi
say "PLAN_DONE plan=$STAGE resets_after=$(reset_count) summary=$OUT_ROOT/summary.txt"
release_lock_logged
exit 0
