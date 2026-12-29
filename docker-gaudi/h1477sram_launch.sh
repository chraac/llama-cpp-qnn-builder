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
#   Stage r4 -- dequant-only placement comparison with the r4 dequant body
#     (what the product now runs; shipped body otherwise):
#     dq_512x1024 dq_1024x5120 dq_2048x5120 dq_4096x5120
#                      n_tok=2,512 ARMS=dequant,dequant_sram
#     (4096x5120 = 40 MiB f16 B; fits the SRAM window and the shrunken arena)
#
# Stages:
#   bash docker-gaudi/h1477sram_launch.sh list
#   bash docker-gaudi/h1477sram_launch.sh all       # stage 1 then stage 2 (shipped body)
#   bash docker-gaudi/h1477sram_launch.sh mme       # stage 1 (isolating, 3 processes)
#   bash docker-gaudi/h1477sram_launch.sh flow      # stage 2 (full flow, 3 processes)
#   bash docker-gaudi/h1477sram_launch.sh r4        # dequant HBM vs SRAM with the r4 body (4 processes)
#   bash docker-gaudi/h1477sram_launch.sh one <arm> [shipped|r4]
#   bash docker-gaudi/h1477sram_launch.sh summary
#
# r4 stage (phase 3): the local tree's kernels/dequant_q8_0_f16_gaudi2.o is
# backed up, replaced by the r4 object (default build_gaudi_h1476_land/kernels/
# dequant_q8_0_f16_gaudi2.o, md5 1f629733e1fe41593e15009275700d77; override
# H1477S_R4_OBJ), md5-checked before and after the copy, and restored to the
# shipped object (md5 17825cf425bc909a1a1e6ba6a6e7a847) after the plan and on
# every exit path (EXIT/INT/TERM trap). The probe re-checks the md5 inside the
# container tree (header kernel_dequant_md5 + post-run dequant_md5 line) and
# the gate requires it to equal the stage's expected md5, so a stale sync or a
# wrong body fails the gate. Remote .sync_hash is dropped on restore so the
# next run re-syncs the shipped object.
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
#   <arm>.<rev>.log             canonical per-arm raw log, shipped stage
#   <arm>.r4.<rev>.log          the same for the r4 stage
#   console_<arm>[.<stage>].<rev>.log  run_device.sh console capture
#   record_<arm>[.<stage>].txt  per-arm record: kind, gate, md5, counts, resets, rc
#   dequant_shipped_backup.<rev>.o     shipped dequant object backup during r4
#   preflight_<stage>.log, launch.log
#   summary.txt                 combined tables, [PROF SRAM], dequant traffic, verify, resets
#
# Lock: /tmp/gaudi_card.lock on the card host. Taken with mkdir before the
# first run of a plan and released with rmdir after the last; never removes a
# lock it did not create; released on every exit path (trap). Polls every
# H1477S_LOCK_POLL_S (60 s) up to H1477S_LOCK_WAIT_S (10800 s = 3 h); all ssh
# calls inside loops use ssh -n.
#
# Exit codes: 0 complete, 1 arm failed / gate FAIL, 2 usage, 3 card busy,
# 4 card reset / reset count unreadable, 5 lock not acquired,
# 6 hard fault, 7 raw log missing, 8 dequant swap/restore failure.
#
# Env: H1477S_HOST (chraac@192.168.1.115), H1477S_TREE (build_gaudi_h1477_sram),
# H1477S_WANT_REV (optional prefix check), H1477S_LOCK_WAIT_S (10800),
# H1477S_LOCK_POLL_S (60), H1477S_TIMEOUT_S (1800), H1477S_NO_SKIP (0),
# H1477S_RUNS / H1477S_WARMUP (forwarded to the probe as H1477SRAM_RUNS/WARMUP),
# H1477S_R4_OBJ (r4 dequant object path).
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
DQ_ARMS=(dq_512x1024 dq_1024x5120 dq_2048x5120 dq_4096x5120)
DQ_REL="kernels/dequant_q8_0_f16_gaudi2.o"
DQ_SHIPPED_MD5="17825cf425bc909a1a1e6ba6a6e7a847"
DQ_R4_MD5="1f629733e1fe41593e15009275700d77"
R4_OBJ="${H1477S_R4_OBJ:-build_gaudi_h1476_land/kernels/dequant_q8_0_f16_gaudi2.o}"
# phase 4: the five-body ladder (r0 = shipped; r1..r3 and r4 lane in
# build_gaudi_h1476/kernels; r4 product in build_gaudi_h1476_land/kernels).
LANE_DIR="${H1477S_LANE_DIR:-build_gaudi_h1476/kernels}"
LADDER_STAGES=(r0 r1 r2 r3 r4lane r4prod)
LADDER_ARMS=(dq_2048x5120 dq_4096x5120)

FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|Going to reset|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed|DEVICE FAULT'

STAGE="${1:-}"
PLAN=()
FORCE_ONE=0
usage() {
    cat >&2 <<'EOF'
usage: h1477sram_launch.sh <list|all|mme|flow|r4|ladder|one <arm> [stage]|summary>
  stage 1 (mme, minimal isolating comparison): mme_512x1024 mme_1024x5120 mme_2048x5120
  stage 2 (flow, full flow with HBM controls): flow_1024x5120 flow_2048x5120 flow_512x1024
  stage r4 (dequant HBM vs SRAM, r4 product body): dq_512x1024 dq_1024x5120 dq_2048x5120 dq_4096x5120
  stage ladder (phase 4 ablation): bodies r0 r1 r2 r3 r4lane r4prod x dq_2048x5120 dq_4096x5120 (12 processes)
  all = stage 1 then stage 2 (shipped body, 6 processes)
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
  stage r4 -- dequant HBM vs SRAM with the r4 product body (dequant,dequant_sram; n_tok=2,512):
    dq_512x1024     N=512  K=1024 (read 0.53 MB, write 1 MB)
    dq_1024x5120    N=1024 K=5120 (read 5.3 MB, write 10 MB)
    dq_2048x5120    N=2048 K=5120 (read 10.6 MB, write 20 MB)
    dq_4096x5120    N=4096 K=5120 (read 21.2 MB, write 40 MB; SRAM 40 MiB window, arena left 7,934 KiB)
  stage ladder -- phase 4 body ablation (dequant,dequant_sram; n_tok=2,512):
    bodies: r0=17825cf425bc909a1a1e6ba6a6e7a847 (shipped)
            r1=8361b4785d7779ec9cdee5f213b45556 r2=31ebf9bd4bb659886baa6969c1ca6411
            r3=1e7c923241c9008d6be4fc8581cce7de r4lane=e9e2b4090e6d167fae8a2c8d79ec2e57
            r4prod=1f629733e1fe41593e15009275700d77 (same body as r4lane, product header)
    shapes: dq_2048x5120, dq_4096x5120 -> 12 processes (body-major)
  host launch line per arm:
    bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 --sync-check --build-dir <tree> -- env H1477SRAM_STAGE=<stage> H1477SRAM_EXPECT_DQ_MD5=<md5> bash /mnt/run_logs/h1477sram_probe.sh <arm>
  logs: run_logs/gaudi/device/h1477sram/{<arm>[.<stage>].<rev>.log,record_<arm>[.<stage>].txt,summary.txt}
EOF
}
case "$STAGE" in
    list) print_list; exit 0 ;;
    all) for _a in "${ALL_ARMS[@]}"; do PLAN+=("shipped:${_a}"); done ;;
    mme) for _a in "${ISOLATE_ARMS[@]}"; do PLAN+=("shipped:${_a}"); done ;;
    flow) for _a in "${FLOW_ARMS[@]}"; do PLAN+=("shipped:${_a}"); done ;;
    r4) for _a in "${DQ_ARMS[@]}"; do PLAN+=("r4:${_a}"); done ;;
    ladder)
        for _b in "${LADDER_STAGES[@]}"; do
            for _a in "${LADDER_ARMS[@]}"; do PLAN+=("${_b}:${_a}"); done
        done ;;
    one)
        [ -n "${2:-}" ] || usage
        ost="${3:-}"
        case " ${ALL_ARMS[*]} " in
            *" $2 "*)
                [ -z "$ost" ] && ost=shipped
                [ "$ost" = shipped ] || usage
                PLAN=("shipped:$2"); FORCE_ONE=1 ;;
            *)
                case " ${DQ_ARMS[*]} " in
                    *" $2 "*)
                        [ -z "$ost" ] && ost=r4
                        case " shipped r0 r1 r2 r3 r4 r4lane r4prod " in
                            *" $ost "*) ;; *) usage ;; esac
                        PLAN=("${ost}:$2"); FORCE_ONE=1 ;;
                    *) usage ;;
                esac ;;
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
md5_of() { md5sum "$1" 2>/dev/null | awk '{print $1}' | tr -d '\r\n'; }

# ---- h1477sram phase 3: r4 dequant object exchange --------------------------
# The tree ships the shipped dequant object. The r4 stage swaps the r4 object
# into $TREE/kernels/ before the sync and restores the shipped object on every
# exit path (plan end, error, INT/TERM). Both sides are md5-verified.
DQ_SWAPPED=0
DQ_STAGE=""
DQ_BACKUP="$OUT/dequant_shipped_backup.${REV}.o"
body_md5() { # <stage>
    case "$1" in
        shipped|r0) echo "$DQ_SHIPPED_MD5" ;;
        r1)         echo "8361b4785d7779ec9cdee5f213b45556" ;;
        r2)         echo "31ebf9bd4bb659886baa6969c1ca6411" ;;
        r3)         echo "1e7c923241c9008d6be4fc8581cce7de" ;;
        r4lane)     echo "e9e2b4090e6d167fae8a2c8d79ec2e57" ;;
        r4|r4prod)  echo "$DQ_R4_MD5" ;;
        *)          echo "" ;;
    esac
}
body_obj() { # <stage>: object file to swap in ("" = the tree's shipped object)
    case "$1" in
        shipped|r0) echo "" ;;
        r1)         echo "$LANE_DIR/dequant_q8_0_f16_h1476_r1_gaudi2.o" ;;
        r2)         echo "$LANE_DIR/dequant_q8_0_f16_h1476_r2_gaudi2.o" ;;
        r3)         echo "$LANE_DIR/dequant_q8_0_f16_h1476_r3_gaudi2.o" ;;
        r4lane)     echo "$LANE_DIR/dequant_q8_0_f16_h1476_r4_gaudi2.o" ;;
        r4|r4prod)  echo "$R4_OBJ" ;;
        *)          echo "" ;;
    esac
}
expect_dq_for_stage() {
    body_md5 "$1"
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
            DQ_STAGE="shipped"
            say "STAGE restored shipped dequant object ($DQ_REL $cur)"
            # The remote slot still carries the swapped body; drop its sync hash
            # so the next run re-syncs the restored shipped tree.
            if [ -n "$_remote_dir" ]; then
                sshqn "rm -f $_remote_dir/.sync_hash" >/dev/null 2>&1 || true
            fi
            return 0
        fi
    fi
    say "RESTORE_FAIL: $TREE/$DQ_REL md5=${cur:-missing} want=$DQ_SHIPPED_MD5 backup=$DQ_BACKUP"
    return 1
}
stage_setup() { # <stage>: verify/swap the local tree's dequant object for a body
    local stage=$1 want obj cur omd
    want="$(body_md5 "$stage")"
    [ -n "$want" ] || { say "STOP: unknown stage '$stage'"; return 1; }
    if [ "$DQ_SWAPPED" = 1 ] && [ "$DQ_STAGE" = "$stage" ]; then
        return 0
    fi
    if [ "$DQ_SWAPPED" = 1 ]; then
        restore_dequant || return 1
    fi
    obj="$(body_obj "$stage")"
    cur="$(md5_of "$TREE/$DQ_REL")"
    if [ "$want" = "$DQ_SHIPPED_MD5" ]; then
        if [ "$cur" != "$DQ_SHIPPED_MD5" ]; then
            say "STOP: stage $stage expects $DQ_REL md5 $DQ_SHIPPED_MD5 but tree has ${cur:-missing} (restore first; not overwriting)"
            return 1
        fi
        DQ_STAGE="$stage"
        say "STAGE $stage dequant verified ($DQ_REL $cur, shipped body)"
        return 0
    fi
    if [ "$cur" != "$DQ_SHIPPED_MD5" ]; then
        say "STOP: stage $stage needs the tree on the shipped object $DQ_SHIPPED_MD5 before swapping (tree has ${cur:-missing})"
        return 1
    fi
    [ -n "$obj" ] || { say "STOP: stage $stage has no object path"; return 1; }
    [ -f "$obj" ] || { say "STOP: stage $stage dequant object missing: $obj"; return 1; }
    omd="$(md5_of "$obj")"
    if [ "$omd" != "$want" ]; then
        say "STOP: stage $stage object $obj md5=$omd, want $want"
        return 1
    fi
    if [ ! -f "$DQ_BACKUP" ] || [ "$(md5_of "$DQ_BACKUP")" != "$DQ_SHIPPED_MD5" ]; then
        cp "$TREE/$DQ_REL" "$DQ_BACKUP" || { say "STOP: cannot back up $TREE/$DQ_REL"; return 1; }
        if [ "$(md5_of "$DQ_BACKUP")" != "$DQ_SHIPPED_MD5" ]; then
            say "STOP: backup md5 mismatch ($DQ_BACKUP)"
            return 1
        fi
    fi
    cp "$obj" "$TREE/$DQ_REL" || { say "STOP: cannot install stage $stage object"; return 1; }
    cur="$(md5_of "$TREE/$DQ_REL")"
    if [ "$cur" != "$want" ]; then
        say "STOP: after swap tree $DQ_REL md5=$cur want $want"
        restore_dequant || true
        return 1
    fi
    DQ_SWAPPED=1
    DQ_STAGE="$stage"
    say "STAGE $stage dequant swapped in ($obj -> $DQ_REL $cur, backup $DQ_BACKUP)"
    if [ -n "$_remote_dir" ]; then
        sshqn "rm -f $_remote_dir/.sync_hash" >/dev/null 2>&1 || true
    fi
    return 0
}

log_name() { # <stage> <arm>
    if [ "$1" = shipped ]; then echo "$2.${REV}.log"; else echo "$2.$1.${REV}.log"; fi
}
clog_name() { # <stage> <arm>
    if [ "$1" = shipped ]; then echo "console_$2.${REV}.log"; else echo "console_$2.$1.${REV}.log"; fi
}
rec_path() { # <stage> <arm>
    if [ "$1" = shipped ]; then echo "$OUT/record_$2.txt"; else echo "$OUT/record_$2.$1.txt"; fi
}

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
        dq_*) echo dq ;;
        *) echo unknown ;;
    esac
}
arm_shape() {
    case "$1" in mme_*|flow_*|dq_*) echo "${1#*_}" ;; *) echo "" ;; esac
}
arm_gate() { # <stage> <arm> <raw> <clog>; prints reason on fail; 0 pass / 1 fail
    local stage=$1 arm=$2 raw=$3 clog=$4 kind f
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
    # the dequant object that actually ran: raw log header + probe post-run line,
    # and the local tree must still be on the stage's object at gate time.
    local want_dq dq_log dq_sum dq_local
    want_dq="$(expect_dq_for_stage "$stage")"
    [ -n "$want_dq" ] || { echo "unknown stage '$stage'"; return 1; }
    dq_log=$(grep -a '^kernel_dequant_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
    [ "$dq_log" = "$want_dq" ] || { echo "kernel_dequant_md5 in log '$dq_log' != stage expected '$want_dq'"; return 1; }
    dq_sum=$(grep -a 'dequant_md5 actual=' "$raw" 2>/dev/null | head -1 | sed -n 's/.*actual=\([0-9a-f]*\) expect=\([0-9a-f]*\) match=\([01]\).*/\1 \2 \3/p')
    [ "$dq_sum" = "$want_dq $want_dq 1" ] || { echo "probe dequant_md5 line '$dq_sum' != '$want_dq $want_dq 1'"; return 1; }
    dq_local="$(md5_of "$TREE/$DQ_REL")"
    [ "$dq_local" = "$want_dq" ] || { echo "local tree $DQ_REL md5='$dq_local' != stage expected '$want_dq'"; return 1; }
    local lm rm ll rl
    lm="$(local_md5_list)"
    rm="$(raw_md5_list "$raw")"
    [ -n "$lm" ] && [ "$lm" = "$rm" ] || { echo "binary md5 mismatch (local '$lm' remote '$rm')"; return 1; }
    ll="$(local_luts_md5)"
    rl="$(raw_luts_md5 "$raw")"
    [ -n "$ll" ] && [ "$ll" = "$rl" ] || { echo "luts md5 mismatch (local '$ll' remote '$rl')"; return 1; }
    local ntime nmme nmme_sram nsum nref nsram nverpass nverfail ndq nm nch
    ntime=$(prof_count "$raw" '[PROF TIME]')
    nmme=$(prof_count "$raw" '[PROF MME]')
    nmme_sram=$(prof_grep "$raw" '^\[PROF MME\].*arm=mme_sram' | wc -l | tr -d ' ')
    nsum=$(prof_count "$raw" '[PROF SUM]')
    nref=$(prof_count "$raw" '[PROF REFUSE]')
    nsram=$(awk '/^--- SUMMARY /{exit} /^\[PROF SRAM\] base=0x[1-9a-fA-F]/{n++} END{print n+0}' "$raw" 2>/dev/null)
    nverpass=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=PASS' | wc -l | tr -d ' ')
    nverfail=$(prof_grep "$raw" '^\[PROF VERIFY\].*result=FAIL' | wc -l | tr -d ' ')
    ndq=$(prof_grep "$raw" '^\[PROF VERIFY\].*check=dequant_sram result=PASS.*hbm_mismatches=0' | wc -l | tr -d ' ')
    nm=$(prof_grep "$raw" '^\[PROF VERIFY\].*check=mme_sram result=PASS.*hbm_bitdiff=0' | wc -l | tr -d ' ')
    nch=$(prof_grep "$raw" '^\[PROF VERIFY\].*check=chain_sram result=PASS.*hbm_bitdiff=0' | wc -l | tr -d ' ')
    local et=0 em=0 ems=0 es=0
    if [ "$kind" = mme ]; then et=4; em=4; ems=2; es=0
    elif [ "$kind" = flow ]; then et=18; em=4; ems=2; es=2
    elif [ "$kind" = dq ]; then et=4; em=0; ems=0; es=0
    fi
    [ "$ntime" -eq "$et" ] || { echo "timing lines=$ntime (want $et)"; return 1; }
    [ "$nmme" -eq "$em" ] || { echo "MME lines=$nmme (want $em)"; return 1; }
    [ "$nmme_sram" -eq "$ems" ] || { echo "MME sram lines=$nmme_sram (want $ems)"; return 1; }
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

write_record() { # <stage> <arm> <rc> <r0> <r1> <elapsed> <raw> <clog> <gate_rc>
    local stage=$1 arm=$2 rc=$3 r0=$4 r1=$5 elapsed=$6 raw=$7 clog=$8 gate_rc=$9
    local rec
    rec="$(rec_path "$stage" "$arm")"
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
    local dq_log dq_act dq_exp
    dq_log=$(grep -a '^kernel_dequant_md5:' "$raw" 2>/dev/null | head -1 | grep -aoE '[0-9a-f]{32}' | head -1)
    dq_exp="$(expect_dq_for_stage "$stage")"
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
        echo "stage=$stage"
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
        echo "dequant_md5_log=$dq_log"
        echo "dequant_md5_probe=$dq_act"
        echo "dequant_md5_expected=$dq_exp"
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

run_one() { # <stage> <arm>
    local stage=$1 arm=$2
    local raw="$OUT/$(log_name "$stage" "$arm")"
    local clog="$OUT/$(clog_name "$stage" "$arm")"
    local rec
    rec="$(rec_path "$stage" "$arm")"
    if [ "$FORCE_ONE" != 1 ] && [ -f "$rec" ] && [ -f "$raw" ] && [ -f "$clog" ]; then
        if arm_gate "$stage" "$arm" "$raw" "$clog" >/dev/null 2>&1; then
            say "SKIP  $arm stage=$stage (already PASS: $raw)"
            return 0
        fi
    fi
    local want_dq cur_dq
    want_dq="$(expect_dq_for_stage "$stage")"
    cur_dq="$(md5_of "$TREE/$DQ_REL")"
    if [ "$cur_dq" != "$want_dq" ]; then
        say "STOP  $arm stage=$stage: tree $DQ_REL md5=$cur_dq != stage expected $want_dq"
        return 8
    fi
    drop_page_cache
    local r0 r1 rc=0 t0 elapsed fault=0
    r0=$(reset_count)
    t0=$(date +%s)
    say "ARM_START $arm stage=$stage kind=$(arm_kind "$arm") dequant_md5=$cur_dq resets_before=${r0:-?}"
    local env_args=("H1477SRAM_STAGE=$stage" "H1477SRAM_EXPECT_DQ_MD5=$want_dq")
    [ -n "${H1477S_RUNS:-}" ] && env_args+=("H1477SRAM_RUNS=$H1477S_RUNS")
    [ -n "${H1477S_WARMUP:-}" ] && env_args+=("H1477SRAM_WARMUP=$H1477S_WARMUP")
    timeout "$TIMEOUT_S" bash docker-gaudi/run_device.sh --host "$HOST" --sync-check --build-dir "$TREE" -- \
        env "${env_args[@]}" bash /mnt/run_logs/h1477sram_probe.sh "$arm" >"$clog" 2>&1 || rc=$?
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
        say "PASS  $arm stage=$stage time_lines=$(rec_val "$stage" "$arm" prof_time_lines) mme_lines=$(rec_val "$stage" "$arm" prof_mme_lines) sum_lines=$(rec_val "$stage" "$arm" prof_sum_lines) verify_pass=$(rec_val "$stage" "$arm" verify_pass_lines) dequant_md5=$(rec_val "$stage" "$arm" dequant_md5_log)"
        return 0
    fi
    say "STOP  $arm: gate FAIL: $why"
    return 1
}
rec_val() { # <stage> <arm> <field>
    local rec
    rec="$(rec_path "$1" "$2")"
    if [ -f "$rec" ]; then
        sed -n "s/^$3=//p" "$rec" | head -1 | tr -d '\r'
    fi
}

summarize() {
    local sfile="$OUT/summary.txt"
    : > "$sfile"
    emit_s() { printf '%s\n' "$*" >> "$sfile"; printf '%s\n' "$*"; }
    emit_s "=== h1477sram summary $(date -u +%FT%TZ) rev=$REV tree=$TREE ==="
    emit_s "dequant objects: shipped=$DQ_SHIPPED_MD5 r4=$DQ_R4_MD5"

    local a raw pa st arm
    local -a PAIRS=()
    for _a in "${ALL_ARMS[@]}"; do PAIRS+=("shipped:${_a}"); done
    for _a in "${DQ_ARMS[@]}"; do PAIRS+=("r4:${_a}"); done
    for _b in "${LADDER_STAGES[@]}"; do
        for _a in "${LADDER_ARMS[@]}"; do PAIRS+=("${_b}:${_a}"); done
    done

    emit_s ""
    emit_s "SRAM line per arm ([PROF SRAM]: base, reserved bytes/KiB, driver-reported SRAM, arena left):"
    for pa in "${PAIRS[@]}"; do
        st=${pa%%:*}; arm=${pa#*:}
        raw="$OUT/$(log_name "$st" "$arm")"
        if [ -s "$raw" ]; then
            emit_s "  $arm [$st]: $(prof_grep "$raw" '^\[PROF SRAM\]' | head -1 | tr -d '\r')"
        else
            emit_s "  $arm [$st]: NOT RUN (no raw log $raw)"
        fi
    done

    # ---- phase 3: r4 dequant stage (the dequant placement question) -------
    emit_s ""
    emit_s "=== r4 dequant stage (body $DQ_R4_MD5): dequant HBM vs dequant_sram ==="
    emit_s "timing + traffic (read = Q8 q+d planes = N*K*17/16; write = f16 = 2*N*K; rates over median):"
    emit_s "  shape | n_tok | arm | median_us | min_us | max_us | read_bytes | write_bytes | write_gbs | agg_gbs"
    for arm in "${DQ_ARMS[@]}"; do
        raw="$OUT/$(log_name r4 "$arm")"
        [ -s "$raw" ] || continue
        awk '
            /^--- SUMMARY /{exit}
            /^\[PROF TIME\]/ {
                delete v
                for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
                N = v["N"] + 0; K = v["K"] + 0; med = v["median"] + 0
                rd = N * K * 17.0 / 16.0; wr = 2.0 * N * K
                wg = med > 0 ? wr / med / 1000.0 : 0
                ag = med > 0 ? (rd + wr) / med / 1000.0 : 0
                printf "  %s | %s | %s | %s | %s | %s | %.0f | %.0f | %.2f | %.2f\n",
                    v["shape"], v["n_tok"], v["arm"], v["median"], v["min"], v["max"], rd, wr, wg, ag
            }' "$raw"
    done | tee -a "$sfile" >/dev/null
    for arm in "${DQ_ARMS[@]}"; do
        raw="$OUT/$(log_name r4 "$arm")"
        [ -s "$raw" ] || continue
        awk '
            /^--- SUMMARY /{exit}
            /^\[PROF TIME\]/ {
                delete v
                for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
                N = v["N"] + 0; K = v["K"] + 0; med = v["median"] + 0
                rd = N * K * 17.0 / 16.0; wr = 2.0 * N * K
                wg = med > 0 ? wr / med / 1000.0 : 0
                ag = med > 0 ? (rd + wr) / med / 1000.0 : 0
                printf "  %s | %s | %s | %s | %s | %s | %.0f | %.0f | %.2f | %.2f\n",
                    v["shape"], v["n_tok"], v["arm"], v["median"], v["min"], v["max"], rd, wr, wg, ag
            }' "$raw"
    done
    emit_s ""
    emit_s "r4 dequant HBM vs SRAM pairs (median us; delta = sram - hbm; pct):"
    emit_s "  shape | n_tok | pair | hbm_us | sram_us | delta_us | pct"
    for arm in "${DQ_ARMS[@]}"; do
        raw="$OUT/$(log_name r4 "$arm")"
        [ -s "$raw" ] || continue
        awk '
            /^\[PROF TIME\]/ {
                delete v
                for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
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
    for arm in "${DQ_ARMS[@]}"; do
        raw="$OUT/$(log_name r4 "$arm")"
        [ -s "$raw" ] || continue
        awk '
            /^\[PROF TIME\]/ {
                delete v
                for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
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
    emit_s "r4 verify lines (check=dequant_sram carries HBM-vs-SRAM bit-exact field):"
    for arm in "${DQ_ARMS[@]}"; do
        raw="$OUT/$(log_name r4 "$arm")"
        if [ -s "$raw" ]; then
            prof_grep "$raw" '^\[PROF VERIFY\]' | tr -d '\r' | sed 's/^/  /' >> "$sfile"
            prof_grep "$raw" '^\[PROF VERIFY\]' | tr -d '\r' | sed 's/^/  /'
            emit_s "  $arm: $(grep -a 'dequant_md5 actual=' "$raw" | head -1 | tr -d '\r')"
        fi
    done

    # ---- phase 4: ladder body ablation (r0..r4lane/r4prod x shapes) --------
    emit_s ""
    emit_s "=== ladder stage (phase 4): dequant body x shape x target ==="
    local ltmp="$OUT/.ladder_rows.$$"
    : > "$ltmp"
    for st in "${LADDER_STAGES[@]}"; do
        for arm in "${LADDER_ARMS[@]}"; do
            raw="$OUT/$(log_name "$st" "$arm")"
            [ -s "$raw" ] || continue
            awk -v body="$st" '
                /^--- SUMMARY /{exit}
                /^\[PROF TIME\]/ {
                    delete v
                    for (i = 1; i <= NF; i++) { if (index($i,"=") > 0) { split($i, a, "="); v[a[1]] = a[2] } }
                    N = v["N"] + 0; K = v["K"] + 0; med = v["median"] + 0
                    rd = N * K * 17.0 / 16.0; wr = 2.0 * N * K
                    wg = med > 0 ? wr / med / 1000.0 : 0
                    ag = med > 0 ? (rd + wr) / med / 1000.0 : 0
                    printf "%s|%s|%s|%s|%s|%s|%s|%.0f|%.0f|%.2f|%.2f\n",
                        body, v["shape"], v["n_tok"], v["arm"], v["median"], v["min"], v["max"], rd, wr, wg, ag
                }' "$raw" >> "$ltmp"
        done
    done
    emit_s "body | shape | n_tok | arm | median_us | min_us | max_us | read_bytes | write_bytes | write_gbs | agg_gbs"
    awk -F'|' '{printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s\n",$1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11}' "$ltmp" | tee -a "$sfile" >/dev/null
    awk -F'|' '{printf "  %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s\n",$1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11}' "$ltmp"
    emit_s ""
    emit_s "ladder pairs per (body, shape, n_tok): hbm_us | sram_us | delta_us | delta_pct | hbm_write_gbs | sram_write_gbs | hbm_agg_gbs | sram_agg_gbs"
    emit_s "  body | shape | n_tok | hbm_us | sram_us | delta_us | pct | hbm_write_gbs | sram_write_gbs | hbm_agg_gbs | sram_agg_gbs"
    awk -F'|' '
        {
            k = $1 "|" $2 "|" $3 "|" $4
            med[k] = $5 + 0; wg[k] = $10 + 0; ag[k] = $11 + 0
            body[k] = $1; shape[k] = $2; ntok[k] = $3; arm[k] = $4
            if (!(( $1 "|" $2 "|" $3 ) in seen)) { seen[$1 "|" $2 "|" $3] = 1; ord[++n] = $1 "|" $2 "|" $3 }
        }
        END {
            for (i = 1; i <= n; i++) {
                split(ord[i], kk, "|")
                hb = kk[1] "|" kk[2] "|" kk[3] "|dequant"
                sr = kk[1] "|" kk[2] "|" kk[3] "|dequant_sram"
                if ((hb in med) && (sr in med)) {
                    d = med[sr] - med[hb]
                    p = med[hb] > 0 ? d / med[hb] * 100.0 : 0.0
                    printf "  %s | %s | %s | %.3f | %.3f | %+.3f | %+.2f%% | %.2f | %.2f | %.2f | %.2f\n",
                        kk[1], kk[2], kk[3], med[hb], med[sr], d, p, wg[hb], wg[sr], ag[hb], ag[sr]
                }
            }
        }' "$ltmp" | tee -a "$sfile" >/dev/null
    awk -F'|' '
        {
            k = $1 "|" $2 "|" $3 "|" $4
            med[k] = $5 + 0; wg[k] = $10 + 0; ag[k] = $11 + 0
            if (!(( $1 "|" $2 "|" $3 ) in seen)) { seen[$1 "|" $2 "|" $3] = 1; ord[++n] = $1 "|" $2 "|" $3 }
        }
        END {
            for (i = 1; i <= n; i++) {
                split(ord[i], kk, "|")
                hb = kk[1] "|" kk[2] "|" kk[3] "|dequant"
                sr = kk[1] "|" kk[2] "|" kk[3] "|dequant_sram"
                if ((hb in med) && (sr in med)) {
                    d = med[sr] - med[hb]
                    p = med[hb] > 0 ? d / med[hb] * 100.0 : 0.0
                    printf "  %s | %s | %s | %.3f | %.3f | %+.3f | %+.2f%% | %.2f | %.2f | %.2f | %.2f\n",
                        kk[1], kk[2], kk[3], med[hb], med[sr], d, p, wg[hb], wg[sr], ag[hb], ag[sr]
                }
            }
        }' "$ltmp"
    for _arm in dequant dequant_sram; do
        emit_s ""
        emit_s "ladder ranking, target=$_arm (fastest first; median_us, body):"
        for _sh in 2048x5120 4096x5120; do
            for _nt in 2 512; do
                local ranked
                ranked=$(awk -F'|' -v a="$_arm" -v sh="$_sh" -v nt="$_nt" \
                    '$4==a && $2==sh && $3==nt {printf "%.3f|%s\n",$5,$1}' "$ltmp" | sort -t'|' -k1,1g \
                    | awk -F'|' '{printf "%s", (NR>1 ? " < " : "") $2 "(" $1 ")"}')
                [ -n "$ranked" ] && emit_s "  shape=$_sh n_tok=$_nt: $ranked"
            done
        done
    done
    emit_s ""
    emit_s "ladder dequant_md5 and check=dequant_sram lines per arm:"
    for st in "${LADDER_STAGES[@]}"; do
        for arm in "${LADDER_ARMS[@]}"; do
            raw="$OUT/$(log_name "$st" "$arm")"
            if [ -s "$raw" ]; then
                emit_s "  $arm [$st]: $(grep -a 'dequant_md5 actual=' "$raw" | head -1 | tr -d '\r')"
                prof_grep "$raw" '^\[PROF VERIFY\].*check=dequant_sram' | tr -d '\r' | sed 's/^/    /' >> "$sfile"
                prof_grep "$raw" '^\[PROF VERIFY\].*check=dequant_sram' | tr -d '\r' | sed 's/^/    /'
            fi
        done
    done
    rm -f "$ltmp"

    # ---- shipped stage (phase 2 isolation + flow) --------------------------
    emit_s ""
    emit_s "timing table, shipped stage (median/min/max us per run; HBM arms mme/dequant/chain, SRAM arms *_sram):"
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
    emit_s "HBM vs SRAM pairs, shipped stage (median us; delta = sram - hbm; pct):"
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
    emit_s "MME table, shipped stage (HBM arm mme and SRAM arm mme_sram; b_gbs = B bytes / median, sram row):"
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
    emit_s "Verify lines, shipped stage (check=dequant_sram / mme_sram / chain_sram carry the bit-exact HBM fields):"
    for a in "${ALL_ARMS[@]}"; do
        raw="$OUT/${a}.${REV}.log"
        if [ -s "$raw" ]; then
            prof_grep "$raw" '^\[PROF VERIFY\]' | tr -d '\r' | sed 's/^/  /' >> "$sfile"
            prof_grep "$raw" '^\[PROF VERIFY\]' | tr -d '\r' | sed 's/^/  /'
        fi
    done

    emit_s ""
    emit_s "Per-arm counts and resets:"
    local first_b="" last_a="" anomalies="" rb ra rec
    for pa in "${PAIRS[@]}"; do
        st=${pa%%:*}; arm=${pa#*:}
        rec="$(rec_path "$st" "$arm")"
        raw="$OUT/$(log_name "$st" "$arm")"
        if [ -f "$rec" ]; then
            rb=$(rec_val "$st" "$arm" resets_before); ra=$(rec_val "$st" "$arm" resets_after)
            [ -n "$first_b" ] || first_b="$rb"
            last_a="$ra"
            emit_s "  $arm [$st]: gate_rc=$(rec_val "$st" "$arm" gate_rc) rc=$(rec_val "$st" "$arm" rc) resets=${rb:-?}->${ra:-?} elapsed_s=$(rec_val "$st" "$arm" elapsed_s) time$(rec_val "$st" "$arm" prof_time_lines) mme$(rec_val "$st" "$arm" prof_mme_lines) sum$(rec_val "$st" "$arm" prof_sum_lines) verify_pass$(rec_val "$st" "$arm" verify_pass_lines) dequant_md5=$(rec_val "$st" "$arm" dequant_md5_log) raw=$raw"
            if [ -z "$rb" ] || [ -z "$ra" ] || [ "$rb" != "$ra" ]; then
                anomalies="$anomalies $arm[$st](${rb:-?}->${ra:-?})"
            fi
        else
            emit_s "  $arm [$st]: NOT RUN (no record)"
        fi
    done
    emit_s "RESETS: first_before=${first_b:-?} last_after=${last_a:-?} anomalies=${anomalies:-none}"
    emit_s "summary written: $sfile"
}

if [ "$STAGE" = summary ]; then
    summarize
    exit 0
fi

on_exit() {
    restore_dequant || true
    lock_release
}
trap 'on_exit' EXIT
trap 'on_exit; exit 130' INT TERM

lock_acquire || exit 5
why=$(card_busy)
if [ -n "$why" ]; then say "STOP: card not idle ($why)"; lock_release; exit 3; fi
resolve_remote || { lock_release; exit 1; }
upload_probe || { lock_release; exit 1; }
# swap in the first arm's body BEFORE the tree sync/preflight so the synced
# tree and the probe's md5 check see the right dequant object
first_st="${PLAN[0]%%:*}"
stage_setup "$first_st" || { lock_release; exit 8; }
ensure_remote_tree_matches
preflight_container "$STAGE" || { lock_release; exit 1; }
say "START plan=$STAGE tree=$TREE rev=$REV arms=${#PLAN[@]} resets_before=$(reset_count) first_body_md5=$(expect_dq_for_stage "$first_st")"
say "PLAN ${PLAN[*]}"

FAIL_CODE=0
for pa in "${PLAN[@]}"; do
    st="${pa%%:*}"; arm="${pa#*:}"
    if ! stage_setup "$st"; then FAIL_CODE=8; break; fi
    run_one "$st" "$arm" || { FAIL_CODE=$?; break; }
done
# restore the shipped object before the summary and on every exit path
if ! restore_dequant; then FAIL_CODE=8; fi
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
