#!/bin/bash
# h1477sram_launch.sh -- dev-box launcher for the h1477 Q8_0 strip SRAM
# experiment (gaudi-bringup q8_strip_profile; tree build_gaudi_h1477_sram).
#
# One card owner; one fresh device process per arm (run_device.sh -- <cmd>);
# one run at a time, foreground, timeout per arm; /tmp/gaudi_card.lock on the
# card host taken with mkdir, released with rmdir in a trap on every exit path
# (never removes a lock it did not create).
#
# Arms (6 total; one process each; one arm = one shape):
#   Stage 1 -- minimal isolating comparison (first experiment):
#     mme_512x1024     N=512  K=1024 n_tok=2,512 ARMS=mme,mme_sram
#     mme_1024x5120    N=1024 K=5120 n_tok=2,512 ARMS=mme,mme_sram
#     mme_2048x5120    N=2048 K=5120 n_tok=2,512 ARMS=mme,mme_sram
#     the same MUL_MAT twice: B in HBM vs identical B in SRAM, same f16 A
#     (HBM), same fp16 C slot (HBM); bit-exact C compare on both cells.
#   Stage 2 -- full flow (HBM controls + SRAM arms):
#     flow_1024x5120   N=1024 K=5120 n_tok=2,512
#                      ARMS=all,dequant_sram,mme_sram,chain_sram
#     flow_2048x5120   N=2048 K=5120 n_tok=2,512
#     flow_512x1024    N=512  K=1024 n_tok=2,512
#     dequant into SRAM, MME from SRAM, strip store to HBM, beside the HBM
#     controls; only B is in SRAM (A, C, dst, q/d planes stay HBM).
#
# Stages:
#   bash docker-gaudi/h1477sram_launch.sh list
#   bash docker-gaudi/h1477sram_launch.sh all       # stage 1 then stage 2
#   bash docker-gaudi/h1477sram_launch.sh mme       # stage 1 (isolating, 3 processes)
#   bash docker-gaudi/h1477sram_launch.sh flow      # stage 2 (full flow, 3 processes)
#   bash docker-gaudi/h1477sram_launch.sh one <arm>
#   bash docker-gaudi/h1477sram_launch.sh summary
#
# Tree: build_gaudi_h1477_sram (rev from h1477sram_rev.txt or build_rev.txt;
# override H1477S_TREE). The tree is never written to; the probe script
# docker-gaudi/h1477sram_probe.sh is uploaded to the card host's
# run_logs/h1477sram_probe.sh (md5-verified) and invoked by absolute path
# inside the device container:
#   bash docker-gaudi/run_device.sh --host <host> --sync-check \
#        --build-dir <tree> -- bash /mnt/run_logs/h1477sram_probe.sh <arm>
# run_device.sh ships the build tree with the cross-name swap and fetches the
# remote run_logs/gaudi/ tree back into run_logs/gaudi/device/. The rung is
# model-free, so no model files are needed or carried.
#
# Logs (run_logs/gaudi/device/h1477sram/):
#   <arm>.<rev>.log             canonical per-arm raw log (probe script:
#                               header, verbatim rung output, summary table)
#   console_<arm>.<rev>.log     run_device.sh console capture
#   record_<arm>.txt            per-arm record: kind, gate, md5, counts, resets, rc
#   preflight_<stage>.log, launch.log
#   summary.txt                 combined tables, [PROF SRAM], verify, resets
#
# Lock: /tmp/gaudi_card.lock on the card host. Taken with mkdir before the
# first run of a plan and released with rmdir after the last; never removes a
# lock it did not create; released on every exit path (trap). Polls every
# H1477S_LOCK_POLL_S (60 s) up to H1477S_LOCK_WAIT_S (10800 s = 3 h); all ssh
# calls inside loops use ssh -n.
#
# Exit codes: 0 complete, 1 arm failed / gate FAIL, 2 usage, 3 card busy,
# 4 card reset / reset count unreadable, 5 lock not acquired,
# 6 hard fault, 7 raw log missing.
#
# Env: H1477S_HOST (chraac@192.168.1.115), H1477S_TREE (build_gaudi_h1477_sram),
# H1477S_WANT_REV (optional prefix check), H1477S_LOCK_WAIT_S (10800),
# H1477S_LOCK_POLL_S (60), H1477S_TIMEOUT_S (1800), H1477S_NO_SKIP (0),
# H1477S_RUNS / H1477S_WARMUP (forwarded to the probe as H1477SRAM_RUNS/WARMUP).
set -u
cd "$(dirname "$0")/.." || exit 1

HOST="${H1477S_HOST:-chraac@192.168.1.115}"
TREE_ARG="${H1477S_TREE:-build_gaudi_h1477_sram}"
OUT=run_logs/gaudi/device/h1477sram
LOG="$OUT/launch.log"
PROBE_LOCAL="docker-gaudi/h1477sram_probe.sh"
LOCK_WAIT_S="${H1477S_LOCK_WAIT_S:-10800}"
LOCK_POLL_S="${H1477S_LOCK_POLL_S:-60}"
TIMEOUT_S="${H1477S_TIMEOUT_S:-1800}"

ISOLATE_ARMS=(mme_512x1024 mme_1024x5120 mme_2048x5120)
FLOW_ARMS=(flow_1024x5120 flow_2048x5120 flow_512x1024)
ALL_ARMS=("${ISOLATE_ARMS[@]}" "${FLOW_ARMS[@]}")

FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|Going to reset|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed|DEVICE FAULT'

STAGE="${1:-}"
PLAN=()
FORCE_ONE=0
usage() {
    cat >&2 <<'EOF'
usage: h1477sram_launch.sh <list|all|mme|flow|one <arm>|summary>
  stage 1 (mme, minimal isolating comparison): mme_512x1024 mme_1024x5120 mme_2048x5120
  stage 2 (flow, full flow with HBM controls): flow_1024x5120 flow_2048x5120 flow_512x1024
  all = stage 1 then stage 2 (6 processes)
EOF
    exit 2
}
print_list() {
    cat <<'EOF'
h1477sram_launch.sh plan (one fresh process per arm; tree build_gaudi_h1477_sram):
  stage 1 -- minimal isolating comparison (mme,mme_sram; n_tok=2,512):
    mme_512x1024    N=512  K=1024 (1 MB B, setup floor)
    mme_1024x5120   N=1024 K=5120 (10.5 MB B)
    mme_2048x5120   N=2048 K=5120 (21 MB B)
  stage 2 -- full flow (all,dequant_sram,mme_sram,chain_sram; n_tok=2,512):
    flow_1024x5120  N=1024 K=5120 (10.5 MB B)
    flow_2048x5120  N=2048 K=5120 (21 MB B)
    flow_512x1024   N=512  K=1024 (1 MB B)
  host launch line per arm:
    bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 --sync-check --build-dir <tree> -- bash /mnt/run_logs/h1477sram_probe.sh <arm>
  logs: run_logs/gaudi/device/h1477sram/{<arm>.<rev>.log,record_<arm>.txt,summary.txt}
EOF
}
case "$STAGE" in
    list) print_list; exit 0 ;;
    all) PLAN=("${ALL_ARMS[@]}") ;;
    mme) PLAN=("${ISOLATE_ARMS[@]}") ;;
    flow) PLAN=("${FLOW_ARMS[@]}") ;;
    one)
        [ -n "${2:-}" ] || usage
        case " ${ALL_ARMS[*]} " in
            *" $2 "*) PLAN=("$2"); FORCE_ONE=1 ;;
            *) usage ;;
        esac ;;
    summary) ;;
    *) usage ;;
esac
if [ "${H1477S_NO_SKIP:-0}" = 1 ]; then FORCE_ONE=1; fi

die() { echo "h1477sram_launch: $*" >&2; exit 1; }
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
         kernels/cast_f16_to_f32_gaudi2.o; do
    [ -f "$TREE/$f" ] || die "build tree $TREE lacks $f"
done
[ -f "$TREE/h1477sram_rev.txt" ] || [ -f "$TREE/build_rev.txt" ] || die "build tree $TREE lacks a rev file"
REV_RAW="$(head -n 1 "$TREE/h1477sram_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV_RAW" ] || REV_RAW="$(head -n 1 "$TREE/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV_RAW" ] || die "build tree $TREE rev file is blank"
if [ -n "${H1477S_WANT_REV:-}" ]; then
    case "$REV_RAW" in
        "$H1477S_WANT_REV"*) ;;
        *) die "build tree $TREE rev='$REV_RAW' is not $H1477S_WANT_REV" ;;
    esac
fi
REV="$(printf '%s' "$REV_RAW" | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV=unknown
c=$(grep -ao 'q8_strip_profile' "$TREE/gaudi-bringup" 2>/dev/null | wc -l | tr -d ' \r\n')
[ "${c:-0}" -gt 0 ] || die "$TREE/gaudi-bringup lacks 'q8_strip_profile' -- wrong binary"
c=$(grep -ao 'mme_sram' "$TREE/gaudi-bringup" 2>/dev/null | wc -l | tr -d ' \r\n')
[ "${c:-0}" -gt 0 ] || die "$TREE/gaudi-bringup lacks 'mme_sram' (not the h1477sram build) -- wrong binary"

mkdir -p "$OUT" || die "cannot create $OUT"
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }

# sshq keeps stdin (upload_probe pipes the script); sshqn is for loops.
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
    sshq "cat > $_remote_logs/h1477sram_probe.sh" < "$PROBE_LOCAL" || return 1
    local lm rm
    lm=$(md5sum "$PROBE_LOCAL" | awk '{print $1}')
    rm=$(sshqn "md5sum $_remote_logs/h1477sram_probe.sh" 2>/dev/null | awk '{print $1}' | tr -d '\r' | tail -1)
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
prof_grep() { # <raw> <egrep-pattern>
    awk '/^--- SUMMARY /{exit} {print}' "$1" 2>/dev/null | grep -aE "$2" 2>/dev/null || true
}
prof_count() { # <raw> <literal-prefix>
    awk -v pat="$2" '/^--- SUMMARY /{exit} substr($0,1,length(pat))==pat {n++} END{print n+0}' "$1" 2>/dev/null
}
ensure_remote_tree_matches() {
    local lm rm ll rl
    lm="$(local_md5_list)"
    rm="$(sshqn "cd $_remote_dir/build_gaudi 2>/dev/null && md5sum gaudi-bringup libggml-gaudi.so kernels/dequant_q8_0_f16_gaudi2.o kernels/cast_f32_to_f16_gaudi2.o kernels/cast_f16_to_f32_gaudi2.o libscal.so libhl_logger.so 2>/dev/null | awk '{print \$1}' | tr '\n' ' ' | sed 's/ *\$//'" 2>/dev/null | tr -d '\r' | tail -1)"
    ll="$(local_luts_md5)"
    rl="$(sshqn "cd $_remote_dir/build_gaudi 2>/dev/null && md5sum kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin 2>/dev/null | awk '{print \$1}' | tr '\n' ' ' | sed 's/ *\$//'" 2>/dev/null | tr -d '\r' | tail -1)"
    if [ -n "$lm" ] && [ "$lm" = "$rm" ] && [ -n "$ll" ] && [ "$ll" = "$rl" ]; then
        say "REMOTE tree binaries+luts match local ($lm | $ll)"
        return 0
    fi
    say "WARN remote tree binaries/luts differ from local (binaries remote='${rm:-missing}' local='$lm'; luts remote='${rl:-missing}' local='$ll'); dropping $_remote_dir/.sync_hash so run_device.sh re-syncs on the first arm"
    sshqn "rm -f $_remote_dir/.sync_hash" >/dev/null 2>&1 || true
    return 0
}
preflight_container() { # <tag>
    local tag=$1 out
    out=$(timeout 180 ssh -n -o ConnectTimeout=30 -o BatchMode=yes "$HOST" \
        "cd $_remote_dir/docker-gaudi && env TEST_BACKEND=GAUDI0 'TEST_OPS=ADD' GGML_GAUDI_LAUNCH=hlthunk docker compose -f docker-compose-run.yml --profile device run --rm -T gaudi-device bash -c 'ls -la /mnt/run_logs/h1477sram_probe.sh /mnt/build_gaudi/gaudi-bringup /mnt/build_gaudi/libscal.so /mnt/build_gaudi/libhl_logger.so /mnt/build_gaudi/kernels/tpc_func_lut.bin /mnt/build_gaudi/kernels/tpc_func_lut32.bin /mnt/build_gaudi/kernels/dequant_q8_0_f16_gaudi2.o /mnt/build_gaudi/kernels/cast_f32_to_f16_gaudi2.o /mnt/build_gaudi/kernels/cast_f16_to_f32_gaudi2.o && echo CONTAINER_H1477SRAM_OK'" 2>&1)
    printf '%s\n' "$out" > "$OUT/preflight_${tag}.log"
    case "$out" in
        *CONTAINER_H1477SRAM_OK*) say "PREFLIGHT container probe/build tree OK ($OUT/preflight_${tag}.log)"; return 0 ;;
        *) say "STOP: container preflight failed ($OUT/preflight_${tag}.log)"; return 1 ;;
    esac
}

arm_kind() {
    case "$1" in
        mme_*) echo mme ;;
        flow_*) echo flow ;;
        *) echo unknown ;;
    esac
}
arm_shape() {
    case "$1" in mme_*|flow_*) echo "${1#*_}" ;; *) echo "" ;; esac
}
arm_gate() { # <arm> <raw> <clog>; prints reason on fail; 0 pass / 1 fail
    local arm=$1 raw=$2 clog=$3 kind f
    kind=$(arm_kind "$arm")
    [ -s "$raw" ] || { echo "raw log missing/empty: $raw"; return 1; }
    local endline
    endline=$(grep -a "^--- END $arm rc=" "$raw" 2>/dev/null | tail -1 | tr -d '\r')
    [ -n "$endline" ] || { echo "no '--- END $arm rc=' line"; return 1; }
    case "$endline" in *rc=0*) ;; *) echo "arm END nonzero: $endline"; return 1 ;; esac
    grep -aq '^\[PROF PASS\]' "$raw" || { echo "no [PROF PASS] line"; return 1; }
    if grep -aq '^\[PROF FAIL\]' "$raw"; then echo "[PROF FAIL] present"; return 1; fi
    if grep -aq '\[PROF REFUSE\]' "$raw"; then echo "[PROF REFUSE] present"; return 1; fi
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
    local ntime nmme nsum nref nsram nverpass nverfail ndq nm nch
    ntime=$(prof_count "$raw" '[PROF TIME]')
    nmme=$(prof_count "$raw" '[PROF MME]')
    nsum=$(prof_count "$raw" '[PROF SUM]')
    nref=$(prof_count "$raw" '[PROF REFUSE]')
    nsram=$(awk '/^--- SUMMARY /{exit} /^\[PROF SRAM\] base=0x[1-9a-fA-F]/{n++} END{print n+0}' "$raw" 2>/dev/null)
    nverpass=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=PASS' | wc -l | tr -d ' ')
    nverfail=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=FAIL' | wc -l | tr -d ' ')
    ndq=$(prof_grep "$raw" '^\[PROF VERIFY\].*check=dequant_sram result=PASS.*hbm_mismatches=0' | wc -l | tr -d ' ')
    nm=$(prof_grep "$raw" '^\[PROF VERIFY\].*check=mme_sram result=PASS.*hbm_bitdiff=0' | wc -l | tr -d ' ')
    nch=$(prof_grep "$raw" '^\[PROF VERIFY\].*check=chain_sram result=PASS.*hbm_bitdiff=0' | wc -l | tr -d ' ')
    local et=0 em=0 es=0
    if [ "$kind" = mme ]; then et=4; em=4; es=0; elif [ "$kind" = flow ]; then et=18; em=4; es=2; fi
    [ "$ntime" -eq "$et" ] || { echo "timing lines=$ntime (want $et)"; return 1; }
    [ "$nmme" -eq "$em" ] || { echo "MME lines=$nmme (want $em)"; return 1; }
    [ "$nsum" -eq "$es" ] || { echo "SUM lines=$nsum (want $es)"; return 1; }
    [ "$nref" -eq 0 ] || { echo "refusals=$nref"; return 1; }
    [ "$nsram" -eq 1 ] || { echo "[PROF SRAM] lines=$nsram (want 1)"; return 1; }
    [ "$nverpass" -eq 14 ] || { echo "verify PASS=$nverpass (want 14)"; return 1; }
    [ "$nverfail" -eq 0 ] || { echo "verify FAIL=$nverfail"; return 1; }
    [ "$ndq" -eq 2 ] || { echo "dequant_sram bit-exact lines=$ndq (want 2)"; return 1; }
    [ "$nm" -eq 2 ] || { echo "mme_sram bit-exact lines=$nm (want 2)"; return 1; }
    [ "$nch" -eq 2 ] || { echo "chain_sram bit-exact lines=$nch (want 2)"; return 1; }
    return 0
}

write_record() { # <arm> <rc> <r0> <r1> <elapsed> <raw> <clog> <gate_rc>
    local arm=$1 rc=$2 r0=$3 r1=$4 elapsed=$5 raw=$6 clog=$7 gate_rc=$8
    local rec="$OUT/record_${arm}.txt"
    local kind shape ntime nmme nsum nref nsram nverpass nverfail ndq nm nch lm rm kn="" fl=0 fs=""
    kind=$(arm_kind "$arm"); shape=$(arm_shape "$arm")
    ntime=$(prof_count "$raw" '[PROF TIME]')
    nmme=$(prof_count "$raw" '[PROF MME]')
    nsum=$(prof_count "$raw" '[PROF SUM]')
    nref=$(prof_count "$raw" '[PROF REFUSE]')
    nsram=$(awk '/^--- SUMMARY /{exit} /^\[PROF SRAM\]/{n++} END{print n+0}' "$raw" 2>/dev/null)
    nverpass=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=PASS' | wc -l | tr -d ' ')
    nverfail=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=FAIL' | wc -l | tr -d ' ')
    ndq=$(prof_grep "$raw" '^\[PROF VERIFY\].*check=dequant_sram result=PASS.*hbm_mismatches=0' | wc -l | tr -d ' ')
    nm=$(prof_grep "$raw" '^\[PROF VERIFY\].*check=mme_sram result=PASS.*hbm_bitdiff=0' | wc -l | tr -d ' ')
    nch=$(prof_grep "$raw" '^\[PROF VERIFY\].*check=chain_sram result=PASS.*hbm_bitdiff=0' | wc -l | tr -d ' ')
    lm="$(local_md5_list)"
    rm="$(raw_md5_list "$raw")"
    kn=$(prof_grep "$raw" '^\[PROF SRAM\]' | head -1 | tr -d '\r')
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
        echo "sram_line=$kn"
        echo "prof_time_lines=$ntime"
        echo "prof_mme_lines=$nmme"
        echo "prof_sum_lines=$nsum"
        echo "prof_refuse_lines=$nref"
        echo "verify_pass_lines=$nverpass"
        echo "verify_fail_lines=$nverfail"
        echo "dequant_sram_ok_lines=$ndq"
        echo "mme_sram_ok_lines=$nm"
        echo "chain_sram_ok_lines=$nch"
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
    [ -n "${H1477S_RUNS:-}" ] && env_args+=("H1477SRAM_RUNS=$H1477S_RUNS")
    [ -n "${H1477S_WARMUP:-}" ] && env_args+=("H1477SRAM_WARMUP=$H1477S_WARMUP")
    if [ "${#env_args[@]}" -gt 0 ]; then
        timeout "$TIMEOUT_S" bash docker-gaudi/run_device.sh --host "$HOST" --sync-check --build-dir "$TREE" -- \
            env "${env_args[@]}" bash /mnt/run_logs/h1477sram_probe.sh "$arm" >"$clog" 2>&1 || rc=$?
    else
        timeout "$TIMEOUT_S" bash docker-gaudi/run_device.sh --host "$HOST" --sync-check --build-dir "$TREE" -- \
            bash /mnt/run_logs/h1477sram_probe.sh "$arm" >"$clog" 2>&1 || rc=$?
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
        say "PASS  $arm time_lines=$(rec_val "$arm" prof_time_lines) mme_lines=$(rec_val "$arm" prof_mme_lines) sum_lines=$(rec_val "$arm" prof_sum_lines) verify_pass=$(rec_val "$arm" verify_pass_lines)"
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
    emit_s "=== h1477sram summary $(date -u +%FT%TZ) rev=$REV tree=$TREE ==="

    local a raw
    emit_s ""
    emit_s "SRAM line per arm ([PROF SRAM]: base, reserved bytes/KiB, driver-reported SRAM, arena left):"
    for a in "${ALL_ARMS[@]}"; do
        raw="$OUT/${a}.${REV}.log"
        if [ -s "$raw" ]; then
            emit_s "  $a: $(prof_grep "$raw" '^\[PROF SRAM\]' | head -1 | tr -d '\r')"
        else
            emit_s "  $a: NOT RUN (no raw log $raw)"
        fi
    done

    emit_s ""
    emit_s "Timing table (median/min/max us per run; HBM arms mme/dequant/chain, SRAM arms *_sram):"
    emit_s "  shape | n_tok | arm | median_us | min_us | max_us"
    for a in "${ALL_ARMS[@]}"; do
        raw="$OUT/${a}.${REV}.log"
        [ -s "$raw" ] || continue
        awk '
            /^--- SUMMARY /{exit}
            /^\[PROF TIME\]/ {
                delete v
                for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
                printf "  %s | %s | %s | %s | %s | %s\n", v["shape"], v["n_tok"], v["arm"], v["median"], v["min"], v["max"]
            }' "$raw"
    done | tee -a "$sfile" >/dev/null
    for a in "${ALL_ARMS[@]}"; do
        raw="$OUT/${a}.${REV}.log"
        [ -s "$raw" ] || continue
        awk '
            /^--- SUMMARY /{exit}
            /^\[PROF TIME\]/ {
                delete v
                for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
                printf "  %s | %s | %s | %s | %s | %s\n", v["shape"], v["n_tok"], v["arm"], v["median"], v["min"], v["max"]
            }' "$raw"
    done

    emit_s ""
    emit_s "HBM vs SRAM pairs (median us; delta = sram - hbm; pct):"
    emit_s "  shape | n_tok | pair | hbm_us | sram_us | delta_us | pct"
    for a in "${ALL_ARMS[@]}"; do
        raw="$OUT/${a}.${REV}.log"
        [ -s "$raw" ] || continue
        awk '
            /^\[PROF TIME\]/ {
                delete v
                for (i = 1; i <= NF; i++) {
                    if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] }
                }
                t[v["shape"] "," v["n_tok"] "," v["arm"]] = v["median"]
            }
            END {
                for (k in t) {
                    split(k, kk, ",")
                    if (kk[3] ~ /_sram$/) {
                        base = kk[3]; sub(/_sram$/, "", base)
                        hb = kk[1] "," kk[2] "," base
                        if (hb in t) {
                            d = t[k] - t[hb]
                            p = (t[hb] > 0) ? (d / t[hb] * 100.0) : 0.0
                            printf "  %s | %s | %s | %.3f | %.3f | %+.3f | %+.2f%%\n", kk[1], kk[2], base, t[hb], t[k], d, p
                        }
                    }
                }
            }' "$raw"
    done | tee -a "$sfile" >/dev/null
    for a in "${ALL_ARMS[@]}"; do
        raw="$OUT/${a}.${REV}.log"
        [ -s "$raw" ] || continue
        awk '
            /^\[PROF TIME\]/ {
                delete v
                for (i = 1; i <= NF; i++) {
                    if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] }
                }
                t[v["shape"] "," v["n_tok"] "," v["arm"]] = v["median"]
            }
            END {
                for (k in t) {
                    split(k, kk, ",")
                    if (kk[3] ~ /_sram$/) {
                        base = kk[3]; sub(/_sram$/, "", base)
                        hb = kk[1] "," kk[2] "," base
                        if (hb in t) {
                            d = t[k] - t[hb]
                            p = (t[hb] > 0) ? (d / t[hb] * 100.0) : 0.0
                            printf "  %s | %s | %s | %.3f | %.3f | %+.3f | %+.2f%%\n", kk[1], kk[2], base, t[hb], t[k], d, p
                        }
                    }
                }
            }' "$raw"
    done

    emit_s ""
    emit_s "MME table (HBM arm mme and SRAM arm mme_sram; b_gbs = B bytes / median, sram row):"
    emit_s "  arm | N | K | n_tok | median_us | bytes | b_bytes | gbs | b_gbs | tflops"
    for a in "${ALL_ARMS[@]}"; do
        raw="$OUT/${a}.${REV}.log"
        [ -s "$raw" ] || continue
        awk '
            /^--- SUMMARY /{exit}
            /^\[PROF MME\]/ {
                delete v
                for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
                if (!("arm" in v)) v["arm"] = "mme"
                printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s | %s\n",
                    v["arm"], v["N"], v["K"], v["n_tok"], v["median"], v["bytes"],
                    (("b_bytes" in v) ? v["b_bytes"] : "-"), v["gbs"], (("b_gbs" in v) ? v["b_gbs"] : "-"), v["tflops"]
            }' "$raw"
    done | tee -a "$sfile" >/dev/null
    for a in "${ALL_ARMS[@]}"; do
        raw="$OUT/${a}.${REV}.log"
        [ -s "$raw" ] || continue
        awk '
            /^--- SUMMARY /{exit}
            /^\[PROF MME\]/ {
                delete v
                for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
                if (!("arm" in v)) v["arm"] = "mme"
                printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s | %s\n",
                    v["arm"], v["N"], v["K"], v["n_tok"], v["median"], v["bytes"],
                    (("b_bytes" in v) ? v["b_bytes"] : "-"), v["gbs"], (("b_gbs" in v) ? v["b_gbs"] : "-"), v["tflops"]
            }' "$raw"
    done

    emit_s ""
    emit_s "Verify lines (all arms; check=dequant_sram / mme_sram / chain_sram carry the bit-exact HBM fields):"
    for a in "${ALL_ARMS[@]}"; do
        raw="$OUT/${a}.${REV}.log"
        if [ -s "$raw" ]; then
            prof_grep "$raw" '^\[PROF VERIFY\]' | tr -d '\r' | sed 's/^/  /' >> "$sfile"
            prof_grep "$raw" '^\[PROF VERIFY\]' | tr -d '\r' | sed 's/^/  /'
        fi
    done

    emit_s ""
    emit_s "Per-arm counts and resets:"
    local first_b="" last_a="" anomalies="" rb ra
    for a in "${ALL_ARMS[@]}"; do
        if [ -f "$OUT/record_${a}.txt" ]; then
            rb=$(rec_val "$a" resets_before); ra=$(rec_val "$a" resets_after)
            [ -n "$first_b" ] || first_b="$rb"
            last_a="$ra"
            emit_s "  $a: gate_rc=$(rec_val "$a" gate_rc) rc=$(rec_val "$a" rc) resets=${rb:-?}->${ra:-?} elapsed_s=$(rec_val "$a" elapsed_s) time$(rec_val "$a" prof_time_lines) mme$(rec_val "$a" prof_mme_lines) sum$(rec_val "$a" prof_sum_lines) verify_pass$(rec_val "$a" verify_pass_lines) raw=$OUT/${a}.${REV}.log"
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
lock_state=$(sshqn 'if [ -e /tmp/gaudi_card.lock ]; then echo held; else echo free; fi' 2>/dev/null | tr -d '\r' | tail -1)
say "LOCK_STATE ${lock_state:-unknown}"
exit 0
