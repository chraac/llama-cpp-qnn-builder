#!/bin/bash
# h1479 L2 launcher (dev box; ONE card owner): TPC kernel text in on-chip SRAM
# (model-free probe). Runs the arms of docker-gaudi/h1479_l2_sram_code_probe.sh,
# one arm per run_device.sh invocation on the build tree (default
# build_gaudi_h1479_l2; override with the first argument or H1479_L2_TREE).
#
#   bash docker-gaudi/h1479_l2_sram_code_probe_launch.sh [build-tree] [arm ...]
#   default tree: build_gaudi_h1479_l2 (also via H1479_L2_TREE)
#   default arms: hbm sram sig50k_hbm sig50k_sram
#     hbm / sram           GATING pair: the shipped decode GEMV with the largest
#                          .text (default gemv_bf16a_r6, 13,568 B; gemv_f16a_r6
#                          ties at the same size), text in hbm_shared vs the
#                          on-chip SRAM code pool (GGML_GAUDI_TPC_CODE_SRAM=1)
#     sig50k_hbm/sram      INFORMATIONAL pair: the 50 KiB sigmoid_exact_f32
#                          (50,144 B) ELF in the same two placements
#
# Card etiquette: takes /tmp/gaudi_card.lock ON THE CARD HOST with mkdir, checks
# the card host is idle, drops the host page cache (posix_fadvise DONTNEED over
# ~/gaudi-device) before every arm, reads the kernel reset count before and
# after every arm, stops on the first fault / gate FAIL / reset-count change.
# Never removes a lock it did not create; never removes a running container.
# Uses run_device.sh --sync-check --build-dir on this tree only.
#
# Fixed bar (plan h1479 L2, revised after the decode GEMV text sizes were
# known): the 12-box pair's second launch at least 0.5 us faster with SRAM text
# (hbm l2_us - sram l2_us >= 0.5 for shape=12x12; 10 ticks at the assumed
# 50 MHz timestamp). The 12x24 and 2x12 shapes and the 50 KiB sig50k pair are
# reported as extra information and do not gate. A smaller difference closes
# the lane. The rung's clock gate (device pair span <= host wall per pair)
# fails any arm whose 50 MHz timestamp assumption does not hold.
#
# Outputs under run_logs/gaudi/device/h1479_l2/:
#   arm_<arm>.<rev>.log          canonical per-arm raw log (fetched)
#   console_<arm>.<rev>.log      run_device.sh console capture
#   launch.log                   launcher verdict log
#   record.txt                   gating ELF + text size, bar, per-shape table
#                                (us + raw ticks + host wall), resets + rcs
set -u
cd "$(dirname "$0")/.." || exit 1
HOST="${H1479_L2_HOST:-chraac@192.168.1.115}"
TAG="h1479_l2"
OUT="run_logs/gaudi/device/${TAG}"
LOG="$OUT/launch.log"
mkdir -p "$OUT" || exit 1
ELF="${H1479_L2_ELF:-gemv_bf16a_r6}"     # gating ELF: largest shipped decode GEMV text
ELF50K="${H1479_L2_ELF_50K:-sigmoid_exact_f32}"
REPS="${H1479_L2_REPS:-30}"
WARM="${H1479_L2_WARMUP:-5}"
BAR_US="${H1479_L2_BAR_US:-0.5}"

TREE_ARG="${H1479_L2_TREE:-build_gaudi_h1479_l2}"
if [ "$#" -gt 0 ]; then
    case "$1" in
        -*) ;;
        *) TREE_ARG="$1"; shift ;;
    esac
fi
ARMS=("$@")
[ "${#ARMS[@]}" -gt 0 ] || ARMS=(hbm sram sig50k_hbm sig50k_sram)
for a in "${ARMS[@]}"; do
    case "$a" in
        hbm|sram|sig50k_hbm|sig50k_sram) ;;
        *) echo "h1479_l2: bad arm '$a' (usage: [build-tree] [hbm|sram|sig50k_hbm|sig50k_sram ...])" >&2; exit 2 ;;
    esac
done

case "$TREE_ARG" in
    /*|[A-Za-z]:[\\/]*) TREE="$TREE_ARG" ;;
    *) TREE="$(cd "$TREE_ARG" 2>/dev/null && pwd)" ;;
esac
[ -n "$TREE" ] && [ -d "$TREE" ] || { echo "h1479_l2: build tree missing: $TREE_ARG" >&2; exit 1; }
TREE="${TREE%/}"
REV="$(head -n 1 "$TREE/h1479_l2_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV="$(head -n 1 "$TREE/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
if [ -z "$REV" ]; then
    echo "h1479_l2: build_rev.txt missing or blank in $TREE (linked-worktree trap? write the rev first)" >&2
    exit 1
fi

[ -f docker-gaudi/h1479_l2_sram_code_probe.sh ] || { echo "h1479_l2: missing driver script" >&2; exit 1; }
cp docker-gaudi/h1479_l2_sram_code_probe.sh "$TREE/h1479_l2_sram_code_probe.sh" || { echo "h1479_l2: copy into tree failed" >&2; exit 1; }
chmod +x "$TREE/h1479_l2_sram_code_probe.sh" "$TREE/gaudi-bringup" 2>/dev/null || true
for f in "$TREE/gaudi-bringup" "$TREE/libggml-gaudi.so" "$TREE/libscal.so" "$TREE/libhl_logger.so" \
         "$TREE/kernels/tpc_func_lut.bin" "$TREE/build_rev.txt"; do
    [ -f "$f" ] || { echo "h1479_l2: missing staging file: $f" >&2; exit 1; }
done
for a in "${ARMS[@]}"; do
    case "$a" in
        hbm|sram) want_elf="$ELF" ;;
        *) want_elf="$ELF50K" ;;
    esac
    [ -f "$TREE/kernels/${want_elf}_gaudi2.o" ] || {
        echo "h1479_l2: missing staging file: $TREE/kernels/${want_elf}_gaudi2.o (arm $a)" >&2
        exit 1
    }
done

say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }

reset_count() {
    sshq "journalctl -k | tr -d '\r' | grep -c 'Successfully finished resetting' || true" 2>/dev/null | tr -d '\r' | tail -1
}

card_busy() { # returns 1 only when verified idle; prints a reason and returns 0 on busy/unknown (fail closed)
    local out rc
    out=$(sshq '
        if ! command -v docker >/dev/null 2>&1; then echo "docker missing"; exit 0; fi
        if ! c=$(docker ps -q 2>&1); then echo "docker ps failed: $c"; exit 0; fi
        n=$(printf "%s\n" "$c" | grep -c . || true)
        if [ "${n:-0}" != 0 ]; then echo "containers=$n"; exit 0; fi
        if ! command -v pgrep >/dev/null 2>&1; then echo "pgrep missing"; exit 0; fi
        p=""
        for name in llama-bench llama-cli llama-perplexity test-backend-op gaudi-bringup; do
            if out=$(pgrep -x "$name" 2>/dev/null); then
                p="$p $(printf "%s" "$out" | tr "\n" " ")"
            else
                r=$?
                if [ "$r" -gt 1 ]; then echo "pgrep $name failed rc=$r"; exit 0; fi
            fi
        done
        if [ -n "$p" ]; then echo "procs=$p"; exit 0; fi
        exit 1' 2>&1); rc=$?
    if [ "$rc" = 1 ] && [ -z "$out" ]; then
        return 1
    fi
    if [ -n "$out" ]; then
        printf 'busy: %s (probe rc=%s)\n' "$out" "$rc"
    else
        printf 'busy: card-host probe failed rc=%s\n' "$rc"
    fi
    return 0
}

drop_page_cache() {
    ssh -o ConnectTimeout=120 -o BatchMode=yes "$HOST" 'python3 -c "
import os
for root, dirs, files in os.walk(os.path.expanduser(\"~/gaudi-device\")):
    for f in files:
        p = os.path.join(root, f)
        try:
            fd = os.open(p, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except OSError:
            pass
"' 2>/dev/null
}

OUR_LOCK=0
lock_acquire() {
    local waited=0 ans
    while :; do
        ans=$(sshq 'if [ ! -e /tmp/gaudi_card.lock ]; then mkdir /tmp/gaudi_card.lock 2>/dev/null && echo GOT || echo RACE; else echo HELD; fi' 2>/dev/null | tr -d '\r' | tail -1)
        case "$ans" in
            GOT) OUR_LOCK=1; return 0 ;;
            RACE) sleep 2 ;;
            HELD)
                if [ "$waited" -ge 3600 ]; then
                    say "STOP: card lock held after 60 min of polling; not running"
                    return 1
                fi
                sleep 10; waited=$((waited + 10))
                ;;
            *) sleep 10; waited=$((waited + 10)); [ "$waited" -le 3600 ] || { say "STOP: ssh/lock probe failed"; return 1; } ;;
        esac
    done
}
lock_release() {
    if [ "$OUR_LOCK" = 1 ]; then
        sshq 'rmdir /tmp/gaudi_card.lock 2>/dev/null || true' >/dev/null 2>&1
        OUR_LOCK=0
    fi
}
trap 'lock_release' EXIT

lock_acquire || exit 5
why=$(card_busy)
if [ -n "$why" ]; then
    say "STOP: card not idle ($why) -- another process is using the card; not touching it"
    exit 3
fi
say "START tag=$TAG tree=$TREE rev=$REV arms=${ARMS[*]} gating_elf=$ELF sig50k_elf=$ELF50K reps=$REPS warmup=$WARM bar=$BAR_US resets_before=$(reset_count)"
mem_free=$(sshq 'free -g 2>&1')
mem_swap=$(sshq 'swapon --show 2>&1')
{
    echo "[$(date -u +%FT%TZ)] CARD free -g:"
    printf '%s\n' "${mem_free:-(no output)}"
    echo "[$(date -u +%FT%TZ)] CARD swapon --show:"
    printf '%s\n' "${mem_swap:-(no output)}"
} | tee -a "$LOG"

rcs=()
for arm in "${ARMS[@]}"; do
    case "$arm" in
        hbm|sram) arm_elf="$ELF" ;;
        *) arm_elf="$ELF50K" ;;
    esac
    clog="$OUT/console_${arm}.${REV}.log"
    drop_page_cache
    r0=$(reset_count)
    START=$(date +%s)
    rc=0
    bash docker-gaudi/run_device.sh --host "$HOST" --sync-check --build-dir "$TREE" -- \
        bash ./h1479_l2_sram_code_probe.sh "$arm" "$REPS" "$WARM" "$arm_elf" >"$clog" 2>&1 || rc=$?
    ELAPSED=$(( $(date +%s) - START ))
    r1=$(reset_count)
    gate=$(grep -a '  gate:' "$clog" 2>/dev/null | tail -1 | tr -d '\r')
    flt=$(grep -a '  faults:' "$clog" 2>/dev/null | tail -1 | tr -d '\r')
    poolp=$(grep -a '  pool_proof:' "$clog" 2>/dev/null | tail -1 | tr -d '\r')
    say "ARM $arm elf=$arm_elf rc=$rc elapsed_s=$ELAPSED resets=${r0:-?}->${r1:-?} ${gate:-gate:?} | ${poolp:-pool_proof:?} | ${flt:-faults:?}"
    rcs+=("$arm:$rc")
    if [ "${r0:-x}" != "${r1:-y}" ]; then
        say "STOP: card reset count changed ${r0:-?} -> ${r1:-?} at arm $arm"
        lock_release
        exit 4
    fi
    if [ "$rc" != 0 ] || ! printf '%s' "$gate" | grep -aq 'PASS'; then
        say "STOP: arm $arm gate not PASS (see $clog) -- nothing further is launched"
        lock_release
        exit 1
    fi
done

# ---- bar: 12-box pair, second launch, SRAM text faster by >= BAR_US ---------
arm_log() { # <arm> -> local canonical log path
    local p="$OUT/arm_$1.${REV}.log"
    if [ -f "$p" ]; then echo "$p"; return 0; fi
    # some fetch layouts keep the remote /mnt/run_logs/gaudi/<tag> nesting
    p="$OUT/$1.${REV}.log"
    if [ -f "$p" ]; then echo "$p"; return 0; fi
    echo ""
}

res_field() { # <log> <shape> <field>
    awk -v sh="$2" -v f="$3" '
        /^\[H1479 RESULT\]/ {
            has = 0; val = "";
            for (i = 1; i <= NF; i++) {
                if ($i == "shape=" sh) has = 1;
                if (index($i, f "=") == 1) { split($i, a, "="); val = a[2]; }
            }
            if (has && val != "") { ans = val; exit; }
        }
        END { print (ans == "" ? "nan" : ans) }
    ' "$1"
}

loader_field() { # <log> <field> (kernel=, kind=, text=, pool=)
    grep -am1 '^\[H1479 L2\] kernel=' "$1" 2>/dev/null | tr ' ' '\n' | sed -n "s/^$2//p" | head -1
}

HBM_L2=$(arm_log hbm)
SRAM_L2=$(arm_log sram)
SIG_HBM=$(arm_log sig50k_hbm)
SIG_SRAM=$(arm_log sig50k_sram)
G_ELF="?"
G_KIND="?"
G_TEXT="?"
G_POOL_HBM="?"
G_POOL_SRAM="?"
if [ -n "$HBM_L2" ] && [ -f "$HBM_L2" ]; then
    G_ELF=$(loader_field "$HBM_L2" kernel=)
    G_KIND=$(loader_field "$HBM_L2" kind=)
    G_TEXT=$(loader_field "$HBM_L2" text=)
    G_POOL_HBM=$(loader_field "$HBM_L2" pool=)
fi
if [ -n "$SRAM_L2" ] && [ -f "$SRAM_L2" ]; then
    G_POOL_SRAM=$(loader_field "$SRAM_L2" pool=)
fi
summary="$OUT/record.txt"
{
    echo "h1479 L2 probe record  tree=$TREE rev=$REV reps=$REPS warmup=$WARM bar=$BAR_US"
    echo "gating_elf=${G_ELF:-(missing)} kind=${G_KIND:-(missing)} text=${G_TEXT:-(missing)} B (largest shipped decode GEMV .text; gemv_f16a_r6 ties at 13,568 B; 50 KiB sigmoid_exact_f32 is the informational sig50k pair)"
    echo "gating_pools: hbm=${G_POOL_HBM:-(missing)} sram=${G_POOL_SRAM:-(missing)}"
    echo "resets_before_launch=$(reset_count) arm_rcs=${rcs[*]}"
    echo "hbm_log=${HBM_L2:-(missing)}"
    echo "sram_log=${SRAM_L2:-(missing)}"
    echo "sig50k_hbm_log=${SIG_HBM:-(missing)}"
    echo "sig50k_sram_log=${SIG_SRAM:-(missing)}"
    echo ""
} >"$summary"

# device pair span vs host wall (the rung's clock gate) reported beside the times
print_pair_table() { # <hbm log> <sram log> <title>
    local hl=$1 sl=$2 title=$3
    local table="" line
    table="${table}${title}"$'\n'
    table="${table}shape      hbm_l2_us (ticks)     sram_l2_us (ticks)    delta_us   wall_us hbm/sram   pair_span_us hbm/sram"$'\n'
    for sh in 12x12 12x24 2x12; do
        local ha sa ht st hp sp hw sw hps sps d
        ha=$(res_field "$hl" "$sh" l2_us);        sa=$(res_field "$sl" "$sh" l2_us)
        ht=$(res_field "$hl" "$sh" l2_ticks);     st=$(res_field "$sl" "$sh" l2_ticks)
        hp=$(res_field "$hl" "$sh" l2_p10_us);    sp=$(res_field "$sl" "$sh" l2_p10_us)
        hw=$(res_field "$hl" "$sh" wall_med_us);  sw=$(res_field "$sl" "$sh" wall_med_us)
        hps=$(res_field "$hl" "$sh" pair_span_med_us); sps=$(res_field "$sl" "$sh" pair_span_med_us)
        d=$(awk -v a="$ha" -v b="$sa" 'BEGIN { if (a+0==a && b+0==b) printf "%.3f", a-b; else print "nan" }')
        line=$(printf '%-10s %-7s (%8s)    %-7s (%8s)    %-10s %s/%s     %s/%s' \
            "$sh" "$ha" "$ht" "$sa" "$st" "$d" "$hw" "$sw" "$hps" "$sps")
        table="${table}${line}"$'\n'
    done
    printf '%s\n' "$table"
}

bar_pass=0
BAR_DELTA="nan"
if [ -n "$HBM_L2" ] && [ -f "$HBM_L2" ] && [ -n "$SRAM_L2" ] && [ -f "$SRAM_L2" ]; then
    table=$(print_pair_table "$HBM_L2" "$SRAM_L2" "GATING pair: elf=$G_ELF text=${G_TEXT} B kind=$G_KIND (hbm=${G_POOL_HBM} sram=${G_POOL_SRAM})")
    BAR_DELTA=$(awk -v a="$(res_field "$HBM_L2" 12x12 l2_us)" -v b="$(res_field "$SRAM_L2" 12x12 l2_us)" \
        'BEGIN { if (a+0==a && b+0==b) printf "%.3f", a-b; else print "nan" }')
    h12=$(res_field "$HBM_L2" 12x12 l2_us)
    s12=$(res_field "$SRAM_L2" 12x12 l2_us)
    bar_line="BAR 12x12 second-launch device time: hbm=${h12} us sram=${s12} us delta=${BAR_DELTA} us (need >= ${BAR_US} us faster with SRAM text; gating elf $G_ELF, text ${G_TEXT} B)"
    bar_pass=$(awk -v d="${BAR_DELTA:-nan}" -v b="$BAR_US" 'BEGIN { print (d+0==d && d >= b) ? 1 : 0 }')
    {
        printf '%s\n' "$table"
        printf '%s\n' "$bar_line"
        echo "note: 12x24 and 2x12 deltas are extra information and do not gate; pair_span_us is the rung's clock-gate interval (ticks/50) against wall_us"
        echo ""
    } | tee -a "$summary"
else
    echo "BAR not evaluated: arm logs missing (hbm='${HBM_L2}' sram='${SRAM_L2}')" | tee -a "$summary"
fi

if [ -n "$SIG_HBM" ] && [ -f "$SIG_HBM" ] && [ -n "$SIG_SRAM" ] && [ -f "$SIG_SRAM" ]; then
    sig_table=$(print_pair_table "$SIG_HBM" "$SIG_SRAM" "INFORMATIONAL pair: 50 KiB elf=sigmoid_exact_f32 text=50144 B (hbm vs sram; does not gate)")
    sig_delta=$(awk -v a="$(res_field "$SIG_HBM" 12x12 l2_us)" -v b="$(res_field "$SIG_SRAM" 12x12 l2_us)" \
        'BEGIN { if (a+0==a && b+0==b) printf "%.3f", a-b; else print "nan" }')
    {
        printf '%s\n' "$sig_table"
        echo "INFO 12x12 second-launch delta (sigmoid_exact_f32 50 KiB): ${sig_delta} us"
        echo ""
    } | tee -a "$summary"
fi

if [ "$bar_pass" = 1 ]; then
    say "BAR PASS: 12x12 l2 delta ${BAR_DELTA:-?} us >= ${BAR_US} us (SRAM text faster, gating elf $G_ELF text ${G_TEXT} B)"
    echo "verdict: BAR PASS (lane proceeds to the 27B Q4 tg256 flagless A/B)" >>"$summary"
    lock_release
    exit 0
fi
say "BAR FAIL: 12x12 l2 delta ${BAR_DELTA:-nan} us < ${BAR_US} us (or missing) -- the lane closes here"
echo "verdict: BAR FAIL (lane closes)" >>"$summary"
lock_release
exit 1
