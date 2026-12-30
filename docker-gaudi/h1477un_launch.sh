#!/bin/bash
# h1477un_launch.sh -- dev-box launcher for the Q8_0 dequant unroll test on
# the ggml-gaudi backend (gaudi-bringup q8_strip_profile; tree
# build_gaudi_h1477un, worktree llama.cpp-h1477un, branch
# h1477-q8-dequant-unroll).
#
# Plan (24 device processes; one fresh gaudi-bringup process per arm):
#   bodies product (dequant_q8_0_f16, control), un4 (dequant_q8_0_f16_un4,
#          unroll_count(4) on both k loops), un8 (dequant_q8_0_f16_un8,
#          manual 8-window paired body); K = 5120, n_tok = 2, HBM dequant.
#   check_{product,un4,un8}_2048x5120
#          verification ON: host-reference r2 (-0 -> +0) rule AND cross-kernel
#          bit-exact check against the PRODUCT ELF (check=dequant_xkernel,
#          mismatches must be 0); 1 run.
#   timed_<body>_<N>x5120_p{1,2} for N = 2048, 4096, 17408, two interleaved
#          passes (product, un4, un8 per shape per pass); GAUDI_PROF_NOVERIFY=1;
#          runs = 50 at 4096, 20 at 2048/17408, warmup = 5.
#   check_{product,un4,un8}_4224x5120
#          odd row-block shape (nrb = 33) verifying the UNPAIRED k loop
#          (un4's unroll_count(4) there); run last so a shape refusal cannot
#          lose the timed data.
#
# Lock: /tmp/gaudi_card.lock on the card host, mkdir/rmdir taken in a trap on
# every exit path; never removes a lock it did not create. Polls every
# H1477UN_LOCK_POLL_S (60 s) up to H1477UN_LOCK_WAIT_S (10800 s = 3 h); every
# ssh call inside a loop uses ssh -n.
#
# Remote isolation: every run_device.sh call passes
# --remote-dir ~/gaudi-device-unroll; the shared ~/gaudi-device tree is never
# touched.
#
# Build (explicit 'build' stage, runs on the LOCAL Docker daemon, no card):
#   bash docker-gaudi/h1477un_launch.sh build
# runs, from the builder root:
#   bash docker-gaudi/docker_compose_compile.sh \
#       --repo-dir ../llama.cpp-h1477un \
#       --output ../build_gaudi_h1477un \
#       --targets "gaudi-bringup test-backend-ops dequant_q8_0_f16_un4-elf dequant_q8_0_f16_un8-elf" \
#       --skip-gates
# (--repo-dir resolves relative to the builder cwd; --output resolves relative
# to docker-gaudi/, i.e. the tree is <builder>/build_gaudi_h1477un; --skip-gates
# mirrors the h1477 ablation lanes: the two lane ELFs are manifest rows with
# BUILD_TARGET=1 passed explicitly on --targets, not builder tokens.)
# Then stages libscal.so, libhl_logger.so, kernels/tpc_func_lut*.bin from
# <builder>/build_gaudi, writes h1477un_rev.txt, and gates the three spill
# reports (16 / 25 / 34 VRF, 0 VLM spill, 0 SLM spill).
#
# Preflight: after uploading the probe, the tree is synced through run_device
# (probe 'preflight' inside the container); the probe lists md5s of the runtime
# files (gaudi-bringup, libggml-gaudi.so, libscal.so, libhl_logger.so, the two
# LUT bins, the product/un4/un8 dequant objects, the two cast objects) and the
# launcher requires every one to equal the local tree's md5 before any arm.
#
# Object md5 gate: every arm's expected md5 is the local tree's selected
# kernels/<kernel>_gaudi2.o; checked in the raw log header (before), post-run
# summary (after), local tree, binary_md5/luts_md5 header.
#
# Exit codes: 0 complete, 1 arm failed / gate FAIL, 2 usage, 3 card busy,
# 4 card reset / reset count unreadable, 5 lock not acquired, 6 hard fault,
# 7 raw log missing.
#
# Env: H1477UN_HOST (chraac@192.168.1.115), H1477UN_TREE
# (build_gaudi_h1477un), H1477UN_WANT_REV (optional prefix check),
# H1477UN_LOCK_WAIT_S (10800), H1477UN_LOCK_POLL_S (60),
# H1477UN_TIMEOUT_S (1800), H1477UN_NO_SKIP (0),
# H1477UN_RUNS / H1477UN_WARMUP (override the per-arm defaults).
#
# usage: bash docker-gaudi/h1477un_launch.sh <list|preflight|build|all|one <arm>|summary>
set -u
cd "$(dirname "$0")/.." || exit 1

HOST="${H1477UN_HOST:-chraac@192.168.1.115}"
TREE_ARG="${H1477UN_TREE:-build_gaudi_h1477un}"
OUT=run_logs/gaudi/device/h1477un
LOG="$OUT/launch.log"
PROBE_LOCAL="docker-gaudi/h1477un_probe.sh"
REMOTE_DIR_ARG='~/gaudi-device-unroll'
LOCK_WAIT_S="${H1477UN_LOCK_WAIT_S:-10800}"
LOCK_POLL_S="${H1477UN_LOCK_POLL_S:-60}"
TIMEOUT_S="${H1477UN_TIMEOUT_S:-1800}"
REPO_ARG="../llama.cpp-h1477un"
OUT_ARG="../build_gaudi_h1477un"
BUILD_LOG="build_gaudi_h1477un.build.log"

K=5120
BODIES=(product un4 un8)
TIMED_NS=(2048 4096 17408)
CHECK_NS=(2048 4224)
MD5_FILES="gaudi-bringup libggml-gaudi.so libscal.so libhl_logger.so kernels/dequant_q8_0_f16_gaudi2.o kernels/dequant_q8_0_f16_un4_gaudi2.o kernels/dequant_q8_0_f16_un8_gaudi2.o kernels/cast_f32_to_f16_gaudi2.o kernels/cast_f16_to_f32_gaudi2.o"
REQ_FILES="gaudi-bringup test-backend-ops libggml-gaudi.so libscal.so libhl_logger.so kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin kernels/dequant_q8_0_f16_gaudi2.o kernels/dequant_q8_0_f16_un4_gaudi2.o kernels/dequant_q8_0_f16_un8_gaudi2.o kernels/cast_f32_to_f16_gaudi2.o kernels/cast_f16_to_f32_gaudi2.o"

kernel_of() {
    case "$1" in
        product) echo "dequant_q8_0_f16" ;;
        un4)     echo "dequant_q8_0_f16_un4" ;;
        un8)     echo "dequant_q8_0_f16_un8" ;;
        *) return 1 ;;
    esac
}

runs_of() {
    if [ "$1" = check ]; then
        echo 1
    elif [ -n "${H1477UN_RUNS:-}" ]; then
        echo "$H1477UN_RUNS"
    elif [ "$2" = 4096 ]; then
        echo 50
    else
        echo 20
    fi
}
warm_of() {
    if [ "$1" = check ]; then
        echo 0
    elif [ -n "${H1477UN_WARMUP:-}" ]; then
        echo "$H1477UN_WARMUP"
    else
        echo 5
    fi
}

build_plan() {
    PLAN=()
    local b n rep
    for n in 2048; do
        for b in "${BODIES[@]}"; do
            PLAN+=("check_${b}_${n}x${K}:${b}:${n}:${K}:check:0")
        done
    done
    # shape-major interleaved pairs: 4096, 17408, 2048; two passes per shape
    for n in 4096 17408 2048; do
        for rep in 1 2; do
            for b in "${BODIES[@]}"; do
                PLAN+=("timed_${b}_${n}x${K}_p${rep}:${b}:${n}:${K}:timed:${rep}")
            done
        done
    done
    for n in 4224; do
        for b in "${BODIES[@]}"; do
            PLAN+=("check_${b}_${n}x${K}:${b}:${n}:${K}:check:0")
        done
    done
}
build_plan

FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|Going to reset|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed|DEVICE FAULT'

STAGE="${1:-}"
FORCE_ONE=0
usage() {
    cat >&2 <<'USAGE_EOF'
usage: h1477un_launch.sh <list|preflight|build|all|one <arm>|summary>
  list       print the 24-arm plan (check + timed product/un4/un8 cells)
  preflight  upload the probe, sync the tree, verify remote md5s (ssh only)
  build      local Docker build of ../llama.cpp-h1477un -> build_gaudi_h1477un
  all        run the full plan (24 fresh device processes)
  one <arm>  run one arm, e.g. timed_un4_4096x5120_p1 or check_un8_2048x5120
  summary    rebuild run_logs/gaudi/device/h1477un/summary.txt from raw logs
USAGE_EOF
    exit 2
}
print_list() {
    local pe a b n k m rep
    echo "h1477un_launch.sh plan (${#PLAN[@]} arms; one fresh process per arm; tree build_gaudi_h1477un):"
    for pe in "${PLAN[@]}"; do
        IFS=':' read -r a b n k m rep <<<"$pe"
        printf "  %-34s body=%-7s N=%-5s K=%s mode=%-5s rep=%s kernel=%s verify=%s runs=%s\n" \
            "$a" "$b" "$n" "$k" "$m" "$rep" "$(kernel_of "$b")" \
            "$([ "$m" = check ] && echo run || echo skip)" "$(runs_of "$m" "$n")"
    done
    echo "logs: run_logs/gaudi/device/h1477un/{<arm>.<rev>.log,record_<arm>.txt,summary.txt}"
    echo "remote isolation: every run_device call uses --remote-dir ~/gaudi-device-unroll"
    echo "check arms verify host r2 (-0->+0) AND cross-kernel bit-exact vs product r2 (check=dequant_xkernel mismatches=0)"
    echo "host line per arm: bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 --remote-dir ~/gaudi-device-unroll --sync-check --build-dir <tree> -- env H1477UN_EXPECT_MD5=<md5> bash /mnt/run_logs/h1477un_probe.sh <body> <N> 5120 <check|timed> <rep> <runs> <warmup>"
    echo "expected duration: ~40-50 min for all (24 arms, ~2 min/arm including container start)"
}
case "$STAGE" in
    list) print_list; exit 0 ;;
    build|preflight|all|summary) ;;
    one)
        [ -n "${2:-}" ] || usage
        found=0
        for pe in "${PLAN[@]}"; do
            IFS=':' read -r a b n k m rep <<<"$pe"
            if [ "$a" = "$2" ]; then found=1; fi
        done
        [ "$found" = 1 ] || usage
        ONE_ARM="$2"; FORCE_ONE=1 ;;
    *) usage ;;
esac
if [ "${H1477UN_NO_SKIP:-0}" = 1 ]; then FORCE_ONE=1; fi

die() { echo "h1477un_launch: $*" >&2; exit 1; }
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

md5_of() { md5sum "$1" 2>/dev/null | awk '{print $1}' | tr -d '\r\n'; }
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }

# ---- build stage: local Docker, no card, no lock ----------------------------
cmd_build() {
    local repo_abs out_abs rev rc k want got
    repo_abs="$(cd "$REPO_ARG" 2>/dev/null && pwd)" || die "repo dir missing from $(pwd): $REPO_ARG"
    [ -d "$repo_abs/ggml/src/ggml-gaudi" ] || die "$repo_abs is not a ggml-gaudi tree"
    [ -f "$repo_abs/ggml/src/ggml-gaudi/kernels/dequant_q8_0_f16_un4_gaudi2.c" ] || die "$repo_abs lacks dequant_q8_0_f16_un4_gaudi2.c"
    [ -f "$repo_abs/ggml/src/ggml-gaudi/kernels/dequant_q8_0_f16_un8_gaudi2.c" ] || die "$repo_abs lacks dequant_q8_0_f16_un8_gaudi2.c"
    out_abs="$(cd docker-gaudi && pwd)/$OUT_ARG"
    echo "h1477un build: repo=$repo_abs"
    echo "h1477un build: output=$out_abs (--output $OUT_ARG resolves relative to docker-gaudi/)"
    echo "h1477un build: bash docker-gaudi/docker_compose_compile.sh --repo-dir $REPO_ARG --output $OUT_ARG --targets \"gaudi-bringup test-backend-ops dequant_q8_0_f16_un4-elf dequant_q8_0_f16_un8-elf\" --skip-gates"
    rc=0
    bash docker-gaudi/docker_compose_compile.sh --repo-dir "$REPO_ARG" --output "$OUT_ARG" \
        --targets "gaudi-bringup test-backend-ops dequant_q8_0_f16_un4-elf dequant_q8_0_f16_un8-elf" \
        --skip-gates > "$BUILD_LOG" 2>&1 || rc=$?
    tail -n 8 "$BUILD_LOG"
    [ "$rc" = 0 ] || die "build failed rc=$rc (log $BUILD_LOG)"
    TREE="$(resolve_tree "$TREE_ARG")" || die "build tree missing after build: $TREE_ARG"
    for f in libscal.so libhl_logger.so kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin; do
        [ -f "build_gaudi/$f" ] || die "build_gaudi/$f missing; cannot stage runtime asset"
        cp -f "build_gaudi/$f" "$TREE/$f" || die "stage $f failed"
    done
    rev="$(git -C "$repo_abs" rev-parse --short=10 HEAD)" || die "git rev-parse failed in $repo_abs"
    echo "$rev" > "$TREE/h1477un_rev.txt" || die "write h1477un_rev.txt failed"
    for f in $REQ_FILES; do
        [ -f "$TREE/$f" ] || die "built tree $TREE lacks $f"
    done
    for k in dequant_q8_0_f16 dequant_q8_0_f16_un4 dequant_q8_0_f16_un8; do
        sp="$TREE/kernels/${k}_gaudi2.spill.txt"
        [ -f "$sp" ] || die "missing spill report $sp"
        grep -q 'Spill VLM used: .*: 0 bytes' "$sp" || die "VLM spill in $k ($sp)"
        grep -q 'Spill SLM used: 0 bytes' "$sp" || die "SLM spill in $k ($sp)"
        grep -q 'VLM used: 0 bytes' "$sp" || die "VLM used in $k ($sp)"
    done
    for pair in "dequant_q8_0_f16:16" "dequant_q8_0_f16_un4:25" "dequant_q8_0_f16_un8:34"; do
        k="${pair%:*}"; want="${pair#*:}"
        got="$(sed -n 's/^\([0-9][0-9]*\) VRF registers used.*/\1/p' "$TREE/kernels/${k}_gaudi2.spill.txt" | head -1 | tr -d '\r')"
        [ "$got" = "$want" ] || die "VRF gate $k: got '${got:-?}' want '$want'"
        echo "  spill gate OK: $k VRF=$got spill_vlm=0 spill_slm=0"
    done
    echo "h1477un build OK: tree=$TREE rev=$rev"
    for f in $MD5_FILES kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin; do
        echo "  md5 $(md5_of "$TREE/$f")  $f"
    done
    exit 0
}

if [ "$STAGE" = build ]; then
    cmd_build
fi

TREE="$(resolve_tree "$TREE_ARG")" || {
    if [ "$STAGE" = summary ]; then TREE="$TREE_ARG"; else die "build tree missing: $TREE_ARG (run: bash docker-gaudi/h1477un_launch.sh build)"; fi
}
if [ -d "$TREE" ]; then
    for f in $REQ_FILES; do
        [ -f "$TREE/$f" ] || die "build tree $TREE lacks $f"
    done
    [ -f "$TREE/h1477un_rev.txt" ] || [ -f "$TREE/build_rev.txt" ] || die "build tree $TREE lacks a rev file"
    REV_RAW="$(head -n 1 "$TREE/h1477un_rev.txt" 2>/dev/null | tr -d '\r\n')"
    [ -n "$REV_RAW" ] || REV_RAW="$(head -n 1 "$TREE/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
    [ -n "$REV_RAW" ] || die "build tree $TREE rev file is blank"
    if [ -n "${H1477UN_WANT_REV:-}" ]; then
        case "$REV_RAW" in
            "$H1477UN_WANT_REV"*) ;;
            *) die "build tree $TREE rev='$REV_RAW' is not $H1477UN_WANT_REV" ;;
        esac
    fi
    REV="$(printf '%s' "$REV_RAW" | sed 's/[^A-Za-z0-9._-]/_/g')"
    [ -n "$REV" ] || REV=unknown
    for _s in q8_strip_profile GAUDI_PROF_DQ_KERNEL GAUDI_PROF_NOVERIFY dequant_xkernel; do
        c=$(grep -ao "$_s" "$TREE/gaudi-bringup" 2>/dev/null | wc -l | tr -d ' \r\n')
        [ "${c:-0}" -gt 0 ] || die "$TREE/gaudi-bringup lacks '$_s' -- wrong binary"
    done
else
    REV=unknown
fi

mkdir -p "$OUT" || die "cannot create $OUT"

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
root = os.path.expanduser(\"~/gaudi-device-unroll\")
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

_remote_dir="$REMOTE_DIR_ARG"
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
    sshq "cat > $_remote_logs/h1477un_probe.sh" < "$PROBE_LOCAL" || return 1
    local lm rm
    lm=$(md5sum "$PROBE_LOCAL" | awk '{print $1}')
    rm=$(sshqn "md5sum $_remote_logs/h1477un_probe.sh" 2>/dev/null | awk '{print $1}' | tr -d '\r' | tail -1)
    [ "$lm" = "$rm" ] || { say "STOP: probe upload md5 mismatch local=$lm remote=$rm"; return 1; }
    return 0
}

local_md5_list() {
    ( cd "$TREE" && md5sum $MD5_FILES 2>/dev/null \
        | awk '{print $1}' | tr '\n' ' ' | sed 's/ *$//' )
}
raw_md5_list() {
    grep -a '^binary_md5:' "$1" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -20 \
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

PREFLIGHT_N=$(printf '%s\n' $MD5_FILES kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin | wc -l | tr -d ' ')

preflight_sync() {
    say "PREFLIGHT sync+verify tree=$TREE via run_device --remote-dir $REMOTE_DIR_ARG (container preflight)"
    sshqn "rm -f $_remote_dir/.sync_hash" >/dev/null 2>&1 || true
    local out="$OUT/preflight.log" rc=0
    timeout 900 bash docker-gaudi/run_device.sh --host "$HOST" --remote-dir "$REMOTE_DIR_ARG" --sync-check --build-dir "$TREE" -- \
        env H1477UN_PREFLIGHT=1 bash /mnt/run_logs/h1477un_probe.sh preflight >"$out" 2>&1 || rc=$?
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
    if [ "$bad" != 0 ] || [ "$n" -ne "$PREFLIGHT_N" ]; then
        say "STOP: preflight runtime/object md5 gate failed (checked=$n bad=$bad, want $PREFLIGHT_N files) ($out)"
        return 1
    fi
    say "PREFLIGHT OK: $n runtime/object files verified after sync (libscal.so, libhl_logger.so, LUTs, kernels), md5 == local ($out)"
    return 0
}

arm_parse() {
    local arm="$1" rest body shape n k
    ABODY=""; AN=""; AK=""; ASHAPE=""; AMODE=""; AREP=0
    case "$arm" in
        check_*) AMODE=check; rest="${arm#check_}" ;;
        timed_*) AMODE=timed; rest="${arm#timed_}" ;;
        *) return 1 ;;
    esac
    if [ "$AMODE" = timed ]; then
        case "$rest" in *_p[0-9]*) AREP="${rest##*_p}"; rest="${rest%_p*}" ;; *) return 1 ;; esac
        case "$AREP" in ''|*[!0-9]*) return 1 ;; esac
    fi
    body="${rest%_*}"
    shape="${rest##*_}"
    case "$shape" in *x*) ;; *) return 1 ;; esac
    n="${shape%x*}"
    k="${shape#*x}"
    case "$n" in ''|*[!0-9]*) return 1 ;; esac
    case "$k" in ''|*[!0-9]*) return 1 ;; esac
    case "$body" in product|un4|un8) ;; *) return 1 ;; esac
    ABODY="$body"; AN="$n"; AK="$k"; ASHAPE="${n}x${k}"
    return 0
}

log_name() { echo "$1.${REV}.log"; }
clog_name() { echo "console_$1.${REV}.log"; }
rec_path() { echo "$OUT/record_$1.txt"; }

arm_gate() {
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
    kernel="$(kernel_of "$ABODY")"
    want_md5="$(md5_of "$TREE/kernels/${kernel}_gaudi2.o")"
    [ -n "$want_md5" ] || { echo "local object missing for $kernel"; return 1; }
    grep -aq "^kernel_dequant: ${kernel}$" "$raw" || { echo "kernel_dequant header != '$kernel'"; return 1; }
    grep -aqE "^\[PROF REGIME\].*kernel_dequant=${kernel}( |$)" "$raw" || { echo "[PROF REGIME] kernel_dequant != '$kernel'"; return 1; }
    local vexp exp_ver exp_noverify
    if [ "$AMODE" = check ]; then vexp=run; exp_ver=5; exp_noverify=0; else vexp=skip; exp_ver=0; exp_noverify=1; fi
    grep -aqE "^\[PROF DQ\] kernel_dequant=${kernel} verify=${vexp} noverify=${exp_noverify}( |$)" "$raw" || { echo "[PROF DQ] kernel/verify != '$kernel'/'$vexp'"; return 1; }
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
    local ntime nmme nsum nref nsram nverpass nverfail nverall nxk ndq
    ntime=$(prof_count "$raw" '[PROF TIME]')
    nmme=$(prof_count "$raw" '[PROF MME]')
    nsum=$(prof_count "$raw" '[PROF SUM]')
    nref=$(prof_count "$raw" '[PROF REFUSE]')
    nsram=$(prof_count "$raw" '[PROF SRAM]')
    nverpass=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=PASS' | wc -l | tr -d ' ')
    nverfail=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=FAIL' | wc -l | tr -d ' ')
    nverall=$(prof_grep "$raw" '^\[PROF VERIFY\]' | wc -l | tr -d ' ')
    nxk=0; ndq=0
    if [ "$AMODE" = check ]; then
        nxk=$(prof_grep "$raw" "^\[PROF VERIFY\].*check=dequant_xkernel kernel=${kernel} ref_kernel=dequant_q8_0_f16 result=PASS.*mismatches=0 " | wc -l | tr -d ' ')
        ndq=$(prof_grep "$raw" '^\[PROF VERIFY\].*check=dequant result=PASS.*mismatches=0 ' | wc -l | tr -d ' ')
    fi
    [ "$ntime" -eq 1 ] || { echo "timing lines=$ntime (want 1)"; return 1; }
    [ "$nmme" -eq 0 ] || { echo "MME lines=$nmme (want 0)"; return 1; }
    [ "$nsum" -eq 0 ] || { echo "SUM lines=$nsum (want 0)"; return 1; }
    [ "$nref" -eq 0 ] || { echo "refusals=$nref"; return 1; }
    [ "$nsram" -eq 0 ] || { echo "SRAM lines=$nsram (want 0)"; return 1; }
    [ "$nverpass" -eq "$exp_ver" ] || { echo "verify PASS=$nverpass (want $exp_ver)"; return 1; }
    [ "$nverfail" -eq 0 ] || { echo "verify FAIL=$nverfail"; return 1; }
    [ "$nverall" -eq "$exp_ver" ] || { echo "verify lines=$nverall (want $exp_ver)"; return 1; }
    if [ "$AMODE" = check ]; then
        [ "$nxk" -eq 1 ] || { echo "check=dequant_xkernel bit-exact PASS lines=$nxk (want 1)"; return 1; }
        [ "$ndq" -eq 1 ] || { echo "check=dequant bit-exact-r2 PASS lines=$ndq (want 1)"; return 1; }
    fi
    return 0
}

write_record() {
    local arm=$1 rc=$2 r0=$3 r1=$4 elapsed=$5 raw=$6 clog=$7 gate_rc=$8
    arm_parse "$arm"
    local rec kernel want_md5 ntime nmme nsum nref nsram nverpass nverfail nxk ndq lm rm ll rl kmd dq_act fl=0 fs=""
    rec="$(rec_path "$arm")"
    kernel="$(kernel_of "$ABODY")"
    want_md5="$(md5_of "$TREE/kernels/${kernel}_gaudi2.o")"
    ntime=$(prof_count "$raw" '[PROF TIME]')
    nmme=$(prof_count "$raw" '[PROF MME]')
    nsum=$(prof_count "$raw" '[PROF SUM]')
    nref=$(prof_count "$raw" '[PROF REFUSE]')
    nsram=$(prof_count "$raw" '[PROF SRAM]')
    nverpass=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=PASS' | wc -l | tr -d ' ')
    nverfail=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=FAIL' | wc -l | tr -d ' ')
    nxk=$(prof_grep "$raw" '^\[PROF VERIFY\].*check=dequant_xkernel' | wc -l | tr -d ' ')
    ndq=$(prof_grep "$raw" '^\[PROF VERIFY\].*check=dequant result=' | wc -l | tr -d ' ')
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
        echo "mode=$AMODE"
        echo "rep=$AREP"
        echo "shape=$ASHAPE"
        echo "target=hbm"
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
        echo "dequant_xkernel_lines=$nxk"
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
    local body=$ABODY n=$AN k=$AK mode=$AMODE rep=$AREP kernel
    kernel="$(kernel_of "$body")"
    local runs warm
    runs="$(runs_of "$mode" "$n")"
    warm="$(warm_of "$mode")"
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
    say "ARM_START $arm body=$body mode=$mode rep=$rep N=$n K=$k kernel=$kernel runs=$runs warmup=$warm object_md5=$cur_md5 resets_before=${r0:-?}"
    local env_args=("H1477UN_EXPECT_MD5=$cur_md5")
    timeout "$TIMEOUT_S" bash docker-gaudi/run_device.sh --host "$HOST" --remote-dir "$REMOTE_DIR_ARG" --sync-check --build-dir "$TREE" -- \
        env "${env_args[@]}" bash /mnt/run_logs/h1477un_probe.sh "$body" "$n" "$k" "$mode" "$rep" "$runs" "$warm" >"$clog" 2>&1 || rc=$?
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
        say "PASS  $arm kernel=$kernel md5=$(rec_val "$arm" kernel_object_md5_log) verify_pass=$(rec_val "$arm" verify_pass_lines) xkernel_lines=$(rec_val "$arm" dequant_xkernel_lines) time_lines=$(rec_val "$arm" prof_time_lines)"
        return 0
    fi
    say "STOP  $arm: gate FAIL: $why"
    return 1
}

summarize() {
    local sfile="$OUT/summary.txt"
    : > "$sfile"
    emit_s() { printf '%s\n' "$*" >> "$sfile"; printf '%s\n' "$*"; }
    emit_s "=== h1477un summary $(date -u +%FT%TZ) rev=$REV tree=$TREE ==="
    emit_s "plan: product (dequant_q8_0_f16, r2 control) / un4 (unroll_count(4) both loops) / un8 (manual 8-window paired loop);"
    emit_s "      K=5120 n_tok=2 HBM dequant; check arms verify host r2 (-0->+0) + cross-kernel bit-exact vs product r2; timed arms NOVERIFY=1"
    emit_s "      timed: N=(2048,4096,17408) x 2 interleaved passes (p1,p2), runs 50 at 4096, 20 at 2048/17408; check arms at 2048 and 4224 (odd nrb, unpaired loop)"

    local tsv="$OUT/.un_rows.$$"
    : > "$tsv"
    local pe a b n k m rep raw med mn mx xm dm ver
    for pe in "${PLAN[@]}"; do
        IFS=':' read -r a b n k m rep <<<"$pe"
        raw="$OUT/$(log_name "$a")"
        [ -s "$raw" ] || continue
        med=$(grep -a '^\[PROF TIME\]' "$raw" | head -1 | sed -n 's/.*median=\([0-9.]*\).*/\1/p')
        mn=$(grep -a '^\[PROF TIME\]' "$raw" | head -1 | sed -n 's/.*min=\([0-9.]*\).*/\1/p')
        mx=$(grep -a '^\[PROF TIME\]' "$raw" | head -1 | sed -n 's/.*max=\([0-9.]*\).*/\1/p')
        if [ "$m" = check ]; then ver=run; else ver=skip; fi
        xm="-"; dm="-"
        if [ "$m" = check ]; then
            xm=$(grep -a '^\[PROF VERIFY\].*check=dequant_xkernel' "$raw" | head -1 | sed -n 's/.*mismatches=\([0-9]*\).*/\1/p')
            dm=$(grep -a '^\[PROF VERIFY\].*check=dequant result=' "$raw" | head -1 | sed -n 's/.*mismatches=\([0-9]*\).*/\1/p')
            [ -n "$xm" ] || xm="?"
            [ -n "$dm" ] || dm="?"
        fi
        [ -n "$med" ] || med="NA"; [ -n "$mn" ] || mn="NA"; [ -n "$mx" ] || mx="NA"
        local vp vf
        vp=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=PASS' | wc -l | tr -d ' ')
        vf=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=FAIL' | wc -l | tr -d ' ')
        printf '%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s\n' \
            "$a" "$m" "$b" "${n}x${k}" "$rep" "$(kernel_of "$b")" "$med" "$mn" "$mx" "$ver" "$xm" "$dm" "$vp" "$vf" >> "$tsv"
    done

    emit_s ""
    emit_s "table 1 -- all arms (median/min/max us per run; verify=run is the 5-line check including dequant_xkernel):"
    emit_s "  arm | mode | body | shape | rep | kernel | median_us | min_us | max_us | verify | xkernel_mism | dequant_mism"
    awk -F'|' '{printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s\n",$1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12}' "$tsv" | tee -a "$sfile" >/dev/null
    awk -F'|' '{printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s\n",$1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12}' "$tsv"

    emit_s ""
    emit_s "table 2 -- timed arms, paired within (shape, pass) against the product control:"
    emit_s "  shape | pass | product_us | un4_us | un4-product_us | un4_pct | un8_us | un8-product_us | un8_pct"
    awk -F'|' '
        $2=="timed" && $7!="NA" {
            key=$4 "|" $5; med[key "|" $3] = $7 + 0
            if (!(($4 "|" $5) in seen)) { seen[$4 "|" $5]=1; ord[++n]=$4 "|" $5 }
        }
        END {
            for (i=1;i<=n;i++) {
                split(ord[i], tok, "|"); sh=tok[1]; rp=tok[2]
                p=med[ord[i] "|product"]; a=med[ord[i] "|un4"]; b=med[ord[i] "|un8"]
                if (p=="") continue
                da=a-p; db=b-p
                pa = p>0 ? da/p*100.0 : 0; pb = p>0 ? db/p*100.0 : 0
                printf "  %s | p%s | %.3f | %.3f | %+.3f | %+.2f%% | %.3f | %+.3f | %+.2f%%\n", sh, rp, p, a, da, pa, b, db, pb
            }
        }' "$tsv" | tee -a "$sfile" >/dev/null
    awk -F'|' '
        $2=="timed" && $7!="NA" {
            key=$4 "|" $5; med[key "|" $3] = $7 + 0
            if (!(($4 "|" $5) in seen)) { seen[$4 "|" $5]=1; ord[++n]=$4 "|" $5 }
        }
        END {
            for (i=1;i<=n;i++) {
                split(ord[i], tok, "|"); sh=tok[1]; rp=tok[2]
                p=med[ord[i] "|product"]; a=med[ord[i] "|un4"]; b=med[ord[i] "|un8"]
                if (p=="") continue
                da=a-p; db=b-p
                pa = p>0 ? da/p*100.0 : 0; pb = p>0 ? db/p*100.0 : 0
                printf "  %s | p%s | %.3f | %.3f | %+.3f | %+.2f%% | %.3f | %+.3f | %+.2f%%\n", sh, rp, p, a, da, pa, b, db, pb
            }
        }' "$tsv"

    emit_s ""
    emit_s "table 3 -- timed arms across passes (mean of pass medians):"
    emit_s "  shape | body | p1_us | p2_us | mean_us | spread_pct | mean_delta_vs_product_us | mean_delta_pct"
    awk -F'|' '
        $2=="timed" && $7!="NA" {
            key=$4 "|" $3 "|" $5; med[key] = $7 + 0
            if (!(($4 "|" $3) in seen)) { seen[$4 "|" $3]=1; ord[++n]=$4 "|" $3 }
        }
        END {
            for (i=1;i<=n;i++) {
                split(ord[i], tok, "|"); sh=tok[1]; body=tok[2]
                p1=med[sh "|" body "|1"]; p2=med[sh "|" body "|2"]
                if (p1=="" || p2=="") continue
                mean=(p1+p2)/2.0; spread=(mean>0 ? (p2-p1)/mean*100.0 : 0)
                pp1=med[sh "|product|1"]; pp2=med[sh "|product|2"]
                if (pp1=="" || pp2=="") continue
                pm=(pp1+pp2)/2.0; d=mean-pm; dpct=(pm>0 ? d/pm*100.0 : 0)
                printf "  %s | %s | %.3f | %.3f | %.3f | %+.2f%% | %+.3f | %+.2f%%\n", sh, body, p1, p2, mean, spread, d, dpct
            }
        }' "$tsv" | tee -a "$sfile" >/dev/null
    awk -F'|' '
        $2=="timed" && $7!="NA" {
            key=$4 "|" $3 "|" $5; med[key] = $7 + 0
            if (!(($4 "|" $3) in seen)) { seen[$4 "|" $3]=1; ord[++n]=$4 "|" $3 }
        }
        END {
            for (i=1;i<=n;i++) {
                split(ord[i], tok, "|"); sh=tok[1]; body=tok[2]
                p1=med[sh "|" body "|1"]; p2=med[sh "|" body "|2"]
                if (p1=="" || p2=="") continue
                mean=(p1+p2)/2.0; spread=(mean>0 ? (p2-p1)/mean*100.0 : 0)
                pp1=med[sh "|product|1"]; pp2=med[sh "|product|2"]
                if (pp1=="" || pp2=="") continue
                pm=(pp1+pp2)/2.0; d=mean-pm; dpct=(pm>0 ? d/pm*100.0 : 0)
                printf "  %s | %s | %.3f | %.3f | %.3f | %+.2f%% | %+.3f | %+.2f%%\n", sh, body, p1, p2, mean, spread, d, dpct
            }
        }' "$tsv"

    emit_s ""
    emit_s "table 4 -- verification arms (check_*): cross-kernel bit-exact vs product r2 + host r2 (-0->+0):"
    emit_s "  arm | body | shape | kernel | verify_pass_lines | verify_fail_lines | dequant_xkernel_mismatches | dequant_host_mismatches | result"
    awk -F'|' '
        $2=="check" { printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s\n", $1, $3, $4, $6, $13, $14, $11, $12, (($13==5 && $14==0 && $11=="0" && $12=="0") ? "PASS" : "CHECK") }
    ' "$tsv" | tee -a "$sfile" >/dev/null
    awk -F'|' '
        $2=="check" { printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s\n", $1, $3, $4, $6, $13, $14, $11, $12, (($13==5 && $14==0 && $11=="0" && $12=="0") ? "PASS" : "CHECK") }
    ' "$tsv"

    emit_s ""
    emit_s "object md5 per arm (header line from the raw log; expected = local tree object):"
    emit_s "  arm | body | kernel | md5_log | md5_expected | match | verify"
    local kmd kexp match_k vexp2
    for pe in "${PLAN[@]}"; do
        IFS=':' read -r a b n k m rep <<<"$pe"
        raw="$OUT/$(log_name "$a")"
        if [ -s "$raw" ]; then
            kmd=$(grep -a '^kernel_object_md5:' "$raw" | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
            kexp=$(md5_of "$TREE/kernels/$(kernel_of "$b")_gaudi2.o")
            if [ "$m" = check ]; then vexp2=run; else vexp2=skip; fi
            if [ -n "$kmd" ] && [ "$kmd" = "$kexp" ]; then match_k=1; else match_k=0; fi
            emit_s "  $a | $b | $(kernel_of "$b") | ${kmd:-missing} | ${kexp:-missing} | $match_k | $vexp2"
        else
            emit_s "  $a | $b | $(kernel_of "$b") | NOT RUN | - | - | $([ "$m" = check ] && echo run || echo skip)"
        fi
    done

    emit_s ""
    emit_s "Per-arm counts and resets (gate_rc=0 PASS):"
    local first_b="" last_a="" anomalies="" rb ra rec
    for pe in "${PLAN[@]}"; do
        IFS=':' read -r a b n k m rep <<<"$pe"
        rec="$(rec_path "$a")"
        if [ -f "$rec" ]; then
            rb=$(rec_val "$a" resets_before); ra=$(rec_val "$a" resets_after)
            [ -n "$first_b" ] || first_b="$rb"
            last_a="$ra"
            emit_s "  $a: gate_rc=$(rec_val "$a" gate_rc) rc=$(rec_val "$a" rc) resets=${rb:-?}->${ra:-?} elapsed_s=$(rec_val "$a" elapsed_s) time$(rec_val "$a" prof_time_lines) verify_pass$(rec_val "$a" verify_pass_lines) xkernel$(rec_val "$a" dequant_xkernel_lines) kernel_md5=$(rec_val "$a" kernel_object_md5_log) raw=$OUT/$(log_name "$a")"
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
    say "PREFLIGHT_DONE tree=$TREE rev=$REV remote_dir=$_remote_dir"
    lock_release
    exit 0
fi

say "START plan=$STAGE tree=$TREE rev=$REV remote_dir=$_remote_dir arms=$([ "$STAGE" = one ] && echo 1 || echo "${#PLAN[@]}") resets_before=$(reset_count)"
say "PLAN ${PLAN[*]}"

HARD_END_EPOCH=""
if [ -n "${H1477UN_HARD_END:-}" ]; then
    HARD_END_EPOCH=$(date -u -d "$(date -u +%Y-%m-%d) ${H1477UN_HARD_END}:00" +%s 2>/dev/null) || HARD_END_EPOCH=""
fi
ARM_EST_S="${H1477UN_ARM_EST_S:-120}"
FAIL_CODE=0
if [ "$STAGE" = one ]; then
    run_one "$ONE_ARM" || FAIL_CODE=$?
else
    for ((_idx = 0; _idx < ${#PLAN[@]}; _idx++)); do
        pe="${PLAN[$_idx]}"
        IFS=':' read -r a b n k m rep <<<"$pe"
        if [ -n "$HARD_END_EPOCH" ] && [ $((_idx % 3)) -eq 0 ]; then
            _now=$(date -u +%s)
            if [ $((_now + 3 * ARM_EST_S)) -gt "$HARD_END_EPOCH" ]; then
                say "DEADLINE_SKIP: not starting group at $a (now=$(date -u +%FT%TZ) est=$((3 * ARM_EST_S))s hard_end=${H1477UN_HARD_END}Z); remaining: ${PLAN[*]:$_idx}"
                break
            fi
        fi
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
exit 0
