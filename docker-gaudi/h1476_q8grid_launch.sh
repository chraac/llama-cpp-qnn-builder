#!/bin/bash
# h1476 q8grid launcher (h1477r2 round; dev box, Git Bash): one card owner,
# foreground cells. Measures the Q8_0 strip claim against the TPC Q8 GEMM on
# the product tree build_gaudi_h1477_r2 (rev 4fc8a88b67, dequant object
# 095440575458ea232ac6e99d281cc49c) at n = 2, 4, 8, 16 on five 27B shapes.
#
#   shapes: 17408x5120 5120x17408 6144x5120 5120x12288 5120x10240
#   arms:   tpc   (GGML_GAUDI_Q8_KXN=0, TPC Q8 GEMM)
#           strip (GGML_GAUDI_Q8_KXN=1, forced strip route; the grid-round
#                  arm script defines `strip` as forced Q8_KXN=1 -- with the
#                  new tree's AUTO floor of 32 an unset knob would refuse at
#                  n < 32 and measure the TPC path again)
#   every cell: GGML_GAUDI_BATCH=1 and GGML_GAUDI_CLAIM_TRACE=1 explicit.
#
# The card host's single build slot (~/gaudi-device/build_gaudi, mounted
# /mnt/build_gaudi in the container) is synced to build_gaudi_h1477_r2 when
# its binaries do not already match (cross-name swap, models/ carried), then
# verified by md5 (llama-bench, llama-cli, test-backend-ops, libggml-gaudi.so,
# kernels/dequant_q8_0_f16_gaudi2.o); the four runtime files the tree build
# does not carry (libscal.so, libhl_logger.so, kernels/tpc_func_lut.bin,
# kernels/tpc_func_lut32.bin) are re-carried from build_gaudi_h1472b after
# every sync. The arm script is uploaded to the card host's run_logs/ and
# invoked as /mnt/run_logs/h1476_q8grid_arm.sh. Each cell's canonical log
# header carries the dequant object md5 (kernel_obj_md5_q8) and the arm
# prints GRID_OBJ_MD5_Q8; the launcher gates both against OBJ_MD5.
#
# Output: run_logs/gaudi/device/h1476_q8grid_r2/{launch.log,cells.tsv,
# validation.tsv,summary.txt,console_<tag>.log,raw/h1476_q8grid_r2/*.log}.
# Lock: /tmp/gaudi_card.lock mkdir/rmdir with trap; never removes a foreign lock.
set -u
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT="$REPO/run_logs/gaudi/device/h1476_q8grid_r2"
HOST="${H1476Q_HOST:-chraac@192.168.1.115}"
ARM_LOCAL="$SCRIPT_DIR/h1476_q8grid_arm.sh"
TREE_NAME=build_gaudi_h1477_r2
TREE_RUNTIME_NAME=build_gaudi_h1472b
REV_EXP=4fc8a88b67
OBJ_MD5=095440575458ea232ac6e99d281cc49c
LIB_MD5=e0ce56818e3a6a18d5dc96758bc3e2e2
LB_MD5=ba667456404b34e5538c85a140ac752e
CLI_MD5=650be859c143835a1952e5f9175146e3
TBO_MD5=c80a68672f5a87224286f195cd16d800
EXP_DQ8_SIZE=4512
LOCK_WAIT_S="${H1476Q_LOCK_WAIT_S:-5400}"
POLL_S="${H1476Q_POLL_S:-60}"
SHAPES=("17408:5120" "5120:17408" "6144:5120" "5120:12288" "5120:10240")
NS=(2 4 8 16)
ARMS=(tpc strip)
FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|Going to reset|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed|DEVICE FAULT|kernel object md5 mismatch'

say() { echo "[$(date -u +%FT%TZ)] $*" ; }
sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }
sshqn() { ssh -n -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }

[ -f "$ARM_LOCAL" ] || { echo "gate: missing arm script $ARM_LOCAL" >&2; exit 1; }
TREE="$(cd "$REPO/$TREE_NAME" 2>/dev/null && pwd)" || { echo "gate: tree missing: $TREE_NAME" >&2; exit 1; }
TREE_RUNTIME="$(cd "$REPO/$TREE_RUNTIME_NAME" 2>/dev/null && pwd)" || { echo "gate: runtime tree missing: $TREE_RUNTIME_NAME" >&2; exit 1; }
TREE="${TREE%/}"; TREE_RUNTIME="${TREE_RUNTIME%/}"
for f in llama-bench llama-cli test-backend-ops libggml-gaudi.so kernels/dequant_q8_0_f16_gaudi2.o h1477r2_rev.txt; do
    [ -f "$TREE/$f" ] || { echo "gate: $TREE_NAME lacks $f" >&2; exit 1; }
done
while read -r rf rmd5; do
    [ "$(md5sum "$TREE_RUNTIME/$rf" 2>/dev/null | awk '{print $1}')" = "$rmd5" ] \
        || { echo "gate: runtime source $rf missing/md5 != $rmd5 ($TREE_RUNTIME)" >&2; exit 1; }
done <<'RTE'
libscal.so c129c138ad9df07dd62014fc3d47c62b
libhl_logger.so 0afab21ba68226c71d8489da66a609a4
kernels/tpc_func_lut.bin f1af3039183cfc49dccd48fc14bea483
kernels/tpc_func_lut32.bin b5de768aa9e215d7f063d477a32e02a8
RTE
md5_of() { md5sum "$1" 2>/dev/null | awk '{print $1}'; }
[ "$(md5_of "$TREE/kernels/dequant_q8_0_f16_gaudi2.o")" = "$OBJ_MD5" ] || { echo "gate: tree dequant object md5 mismatch" >&2; exit 1; }
[ "$(md5_of "$TREE/libggml-gaudi.so")" = "$LIB_MD5" ] || { echo "gate: tree libggml-gaudi.so md5 mismatch" >&2; exit 1; }
[ "$(md5_of "$TREE/llama-bench")" = "$LB_MD5" ] || { echo "gate: tree llama-bench md5 mismatch" >&2; exit 1; }
[ "$(md5_of "$TREE/llama-cli")" = "$CLI_MD5" ] || { echo "gate: tree llama-cli md5 mismatch" >&2; exit 1; }
[ "$(md5_of "$TREE/test-backend-ops")" = "$TBO_MD5" ] || { echo "gate: tree test-backend-ops md5 mismatch" >&2; exit 1; }
[ "$(head -n 1 "$TREE/h1477r2_rev.txt" | tr -d '\r\n')" = "$REV_EXP" ] || { echo "gate: tree rev != $REV_EXP" >&2; exit 1; }

mkdir -p "$OUT" || exit 1
LOG="$OUT/launch.log"
: > "$LOG"
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }

OUR_LOCK=0
lock_release() {
    if [ "$OUR_LOCK" = 1 ]; then
        sshqn 'rmdir /tmp/gaudi_card.lock 2>/dev/null || true' >/dev/null 2>&1
        OUR_LOCK=0
        say "LOCK_RELEASED"
    fi
}
trap 'lock_release' EXIT
trap 'lock_release; exit 130' INT TERM

lock_acquire() {
    local waited=0 ans
    while :; do
        ans=$(sshqn 'if [ ! -e /tmp/gaudi_card.lock ]; then mkdir /tmp/gaudi_card.lock 2>/dev/null && echo GOT || echo RACE; else echo HELD; fi' 2>/dev/null | tr -d '\r' | tail -1)
        case "$ans" in
            GOT) OUR_LOCK=1; say "LOCK_ACQUIRED waited=${waited}s"; return 0 ;;
            RACE) sleep 2; waited=$((waited + 2)) ;;
            HELD)
                [ "$waited" -ge "$LOCK_WAIT_S" ] && { say "STOP lock held ${LOCK_WAIT_S}s; not stealing"; return 1; }
                say "WAIT lock held elapsed=${waited}s"; sleep "$POLL_S"; waited=$((waited + POLL_S)) ;;
            *)
                [ "$waited" -ge "$LOCK_WAIT_S" ] && { say "STOP lock probe failed after ${waited}s"; return 1; }
                say "WAIT lock probe failed elapsed=${waited}s"; sleep "$POLL_S"; waited=$((waited + POLL_S)) ;;
        esac
    done
}

reset_count() {
    local n
    n=$(sshqn "journalctl -k 2>/dev/null | tr -d '\r' | grep -F 'Successfully finished resetting' | wc -l" 2>/dev/null | tr -d ' \r\n')
    printf '%s' "$n"
}
card_busy() {
    sshqn 'c=$(docker ps -q | wc -l); p=$(ps -eo comm= 2>/dev/null | grep -xE "llama-bench|llama-cli|llama-perplexity|llama-server|test-backend-ops|gaudi-bringup" | tr "\n" " "); if [ "$c" != 0 ] || [ -n "$p" ]; then echo "busy: containers=$c procs=$p"; fi' 2>/dev/null | tr -d '\r' | tail -1
}
drop_page_cache() {
    sshqn 'python3 -c "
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

_remote_dir='~/gaudi-device'
_remote_logs=''
resolve_remote() {
    local abs
    abs=$(sshqn "mkdir -p $_remote_dir && cd $_remote_dir && pwd" 2>/dev/null | tr -d '\r' | tail -1)
    [ -n "$abs" ] || { say "STOP cannot resolve remote dir"; return 1; }
    _remote_dir="$abs"
    _remote_logs="$_remote_dir/run_logs"
    say "REMOTE_DIR $_remote_dir"
    return 0
}

_sync_to() { # <local-path> <remote-path> (cross-name swap; models/ carried)
    local src="${1%/}" dst="${2%/}"
    if command -v rsync >/dev/null 2>&1; then
        if [ -d "$src" ]; then
            if rsync -av -e "ssh -o ConnectTimeout=15 -o BatchMode=yes" --rsync-path='cd / && rsync' \
                    --exclude='.*.swp' --exclude='models' "$src/" "$HOST:$dst/"; then
                return 0
            fi
        else
            if rsync -av -e "ssh -o ConnectTimeout=15 -o BatchMode=yes" --rsync-path='cd / && rsync' \
                    "$src" "$HOST:$dst"; then
                return 0
            fi
        fi
        echo "rsync push to $HOST:$dst failed; retrying over the tar pipe" >&2
    fi
    local dst_parent dst_name src_name
    dst_parent="$(dirname "$dst")"
    dst_name="$(basename "$dst")"
    src_name="$(basename "$src")"
    local _swap=''
    if [ "$src_name" != "$dst_name" ]; then
        local _d="$dst_parent/$dst_name" _o="$dst_parent/$dst_name.old" _s="$dst_parent/$src_name"
        _swap=" && { if [ -e $_o ]; then if [ -d $_d ]; then rm -rf $_o; else mv $_o $_d || exit 1; fi; fi; }"
        _swap="$_swap && if [ -d $_d ]; then mv $_d $_o || exit 1; fi"
        _swap="$_swap && { mv $_s $_d || { [ -d $_o ] && mv $_o $_d; exit 1; }; }"
        _swap="$_swap && if [ -d $_o/models ]; then [ -e $_d/models ] && rm -rf $_d/models; mv $_o/models $_d/models || exit 1; fi"
        _swap="$_swap && rm -rf $_o"
    fi
    tar -C "$(dirname "$src")" --exclude="$src_name/models" -cf - "$src_name" \
        | sshq "mkdir -p $dst_parent && tar -C $dst_parent -xf -$_swap && { chmod -R +x $dst_parent/$dst_name 2>/dev/null || true; }"
}

remote_slot_md5() { # <path relative to slot>
    sshqn "md5sum $_remote_dir/build_gaudi/$1 2>/dev/null" 2>/dev/null | tr -d '\r' | awk '{print $1}' | tail -1
}

ensure_remote_runtime() {
    local rel md5f rm
    while read -r rel md5f; do
        [ -n "$rel" ] || continue
        rm=$(remote_slot_md5 "$rel")
        if [ "$rm" != "$md5f" ]; then
            say "RUNTIME upload $rel (slot=${rm:-missing} expected=$md5f)"
            sshq "cat > $_remote_dir/build_gaudi/$rel" < "$TREE_RUNTIME/$rel" || return 1
            rm=$(remote_slot_md5 "$rel")
            [ "$rm" = "$md5f" ] || { say "STOP runtime file $rel md5=${rm:-missing} expected=$md5f"; return 1; }
        fi
        say "RUNTIME ok $rel md5=$rm"
    done <<'RTE'
libscal.so c129c138ad9df07dd62014fc3d47c62b
libhl_logger.so 0afab21ba68226c71d8489da66a609a4
kernels/tpc_func_lut.bin f1af3039183cfc49dccd48fc14bea483
kernels/tpc_func_lut32.bin b5de768aa9e215d7f063d477a32e02a8
RTE
    return 0
}

sync_slot() {
    local f lmd rmd need=0
    for f in llama-bench llama-cli test-backend-ops libggml-gaudi.so kernels/dequant_q8_0_f16_gaudi2.o; do
        lmd=$(md5sum "$TREE/$f" 2>/dev/null | awk '{print $1}')
        rmd=$(remote_slot_md5 "$f")
        if [ -z "$rmd" ] || [ "$lmd" != "$rmd" ]; then need=1; fi
    done
    if [ "$need" = 0 ]; then
        say "SYNC skip (slot binaries match $TREE_NAME)"
        ensure_remote_runtime || return 1
        return 0
    fi
    say "SYNC push $TREE_NAME -> slot build_gaudi"
    _sync_to "$TREE/" "$_remote_dir/build_gaudi/" || { say "STOP sync push failed"; return 1; }
    for f in llama-bench llama-cli test-backend-ops libggml-gaudi.so kernels/dequant_q8_0_f16_gaudi2.o; do
        lmd=$(md5sum "$TREE/$f" 2>/dev/null | awk '{print $1}')
        rmd=$(remote_slot_md5 "$f")
        [ "$lmd" = "$rmd" ] || { say "STOP slot $f md5=${rmd:-missing} expected=$lmd"; return 1; }
    done
    say "SYNC verified lib=$LIB_MD5 obj=$OBJ_MD5"
    ensure_remote_runtime || return 1
    return 0
}

upload_arm() {
    local lm rm
    sshqn "mkdir -p $_remote_logs" >/dev/null 2>&1 || return 1
    sshq "cat > $_remote_logs/h1476_q8grid_arm.sh" < "$ARM_LOCAL" || { say "STOP arm upload failed"; return 1; }
    sshq "chmod 0644 $_remote_logs/h1476_q8grid_arm.sh" >/dev/null 2>&1 || true
    lm=$(md5sum "$ARM_LOCAL" | awk '{print $1}')
    rm=$(sshqn "md5sum $_remote_logs/h1476_q8grid_arm.sh 2>/dev/null | awk '{print \$1}'" 2>/dev/null | tr -d '\r' | tail -1)
    [ "$lm" = "$rm" ] || { say "STOP arm upload md5 mismatch local=$lm remote=$rm"; return 1; }
    say "ARM_UPLOADED $_remote_logs/h1476_q8grid_arm.sh md5=$rm"
    return 0
}

cval() { # <clog> <FIELD>
    grep -a "^GRID_$2=" "$1" 2>/dev/null | tail -1 | cut -d= -f2- | tr -d '\r'
}

ACTIVE_TSV=""
CELL_GATE=""; CELL_CODE=0; CELL_US=""; CELL_ENG=""; CELL_REASON=""

run_cell() { # <rows> <k> <n> <arm> <prefix>
    local rows=$1 k=$2 n=$3 arm=$4 prefix=${5:-}
    local tag="${prefix}${rows}x${k}_n${n}_${arm}"
    local clog="$OUT/console_${tag}.log"
    local r0 r1 t0 elapsed rc=0
    local gate reason us armrc fault sample mock notsup bad
    local q8_total q8_eng q8_ref q8_rsn dq8_size kernels obj8 engaged exp fail

    r0=$(reset_count)
    t0=$(date +%s)
    say "CELL_START $tag resets_before=${r0:-?}"
    timeout 700 ssh -o ConnectTimeout=30 -o BatchMode=yes "$HOST" \
        "cd $_remote_dir/docker-gaudi && env TEST_BACKEND=GAUDI0 TEST_OPS=ADD GGML_GAUDI_LAUNCH=hlthunk docker compose -f docker-compose-run.yml --profile device run --rm -T gaudi-device bash -c 'bash /mnt/run_logs/h1476_q8grid_arm.sh $rows $k $n $arm $prefix'" \
        >"$clog" 2>&1 || rc=$?
    elapsed=$(( $(date +%s) - t0 ))
    r1=$(reset_count)

    us=$(cval "$clog" US); armrc=$(cval "$clog" RC)
    fault=$(cval "$clog" FAULT); sample=$(cval "$clog" FAULT_SAMPLE)
    mock=$(cval "$clog" MOCK); notsup=$(cval "$clog" NOTSUP); bad=$(cval "$clog" BAD)
    q8_total=$(cval "$clog" Q8_TOTAL); q8_eng=$(cval "$clog" Q8_ENGAGED)
    q8_ref=$(cval "$clog" Q8_REFUSED); q8_rsn=$(cval "$clog" Q8_REASONS)
    dq8_size=$(cval "$clog" DQ8_SIZE); kernels=$(cval "$clog" KERNELS)
    obj8=$(cval "$clog" OBJ_MD5_Q8)
    q8_total=${q8_total:-0}; q8_eng=${q8_eng:-0}; q8_ref=${q8_ref:-0}
    fault=${fault:-0}; mock=${mock:-0}; notsup=${notsup:-0}; bad=${bad:-0}
    [ -n "$armrc" ] || armrc=99
    if grep -aqE "$FAULT_RE" "$clog" 2>/dev/null; then
        fault=1; [ -n "$sample" ] || sample="console fault line"
    fi

    gate=PASS; reason=""; fail=""; engaged=0
    if [ "$rc" != 0 ] || [ "$armrc" != 0 ]; then fail="rc=$rc arm_rc=$armrc; "; fi
    if [ "$obj8" != "$OBJ_MD5" ]; then
        fail="${fail}dequant object md5 '${obj8:-missing}' != expected $OBJ_MD5; "
    fi
    case "$arm" in
        tpc)
            engaged=$q8_eng
            if [ "$q8_total" -gt 0 ] 2>/dev/null; then
                fail="${fail}Q8 strip trace lines present with Q8_KXN=0 (total=$q8_total eng=$q8_eng ref=$q8_ref); "
            fi
            if [ -n "${dq8_size:-}" ] && [ "${dq8_size:-0}" != 0 ]; then
                fail="${fail}unexpected dequant_q8_0_f16 kernel load (size=$dq8_size); "
            fi
            if [ -z "$us" ]; then fail="${fail}no perf line; "; fi
            if [ "$bad" = 1 ] || [ "$notsup" = 1 ]; then fail="${fail}bad=$bad notsup=$notsup; "; fi
            ;;
        strip)
            engaged=$q8_eng
            if [ -z "$us" ]; then fail="${fail}no perf line; "; fi
            if [ "$bad" = 1 ] || [ "$notsup" = 1 ]; then fail="${fail}bad=$bad notsup=$notsup; "; fi
            if [ "$q8_total" -eq 0 ] 2>/dev/null; then fail="${fail}no Q8 strip trace lines at all; "; fi
            if [ -z "$fail" ]; then
                if [ "$q8_eng" -gt 0 ] && [ "$q8_ref" -eq 0 ]; then
                    if [ "${dq8_size:-0}" != "$EXP_DQ8_SIZE" ]; then
                        fail="dequant_q8_0_f16 kernel size ${dq8_size:-none} != expected $EXP_DQ8_SIZE; "
                    fi
                elif [ "$q8_eng" -eq 0 ] && [ "$q8_ref" -gt 0 ]; then
                    gate=REFUSED; reason="${q8_rsn:-unknown}"
                else
                    fail="mixed/missing Q8 strip trace (engaged=$q8_eng refused=$q8_ref reasons=${q8_rsn:-none}); "
                fi
            else
                [ "$q8_ref" -gt 0 ] 2>/dev/null && fail="${fail}Q8 refusal: $q8_rsn; "
            fi
            ;;
    esac
    if [ "$gate" = PASS ] && [ -n "$fail" ]; then gate=FAIL; reason="$fail"; fi

    if [ -z "$r0" ] || [ -z "$r1" ] || [ "$r0" != "$r1" ]; then
        gate="STOP_RESET"; reason="reset count ${r0:-?}->${r1:-?}"; CELL_CODE=4
    elif [ "$fault" = 1 ] || [ "$mock" = 1 ]; then
        gate="FAULT"; reason="fault=$fault mock=$mock ${sample:-}"; CELL_CODE=6
    elif [ "$gate" = "FAIL" ]; then
        CELL_CODE=1
    else
        CELL_CODE=0
    fi
    reason=$(printf '%s' "$reason" | tr '\t\n' '  ')
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "${rows}x${k}" "$n" "$arm" "${us:-none}" "$gate" "$engaged" "${obj8:-none}" "$reason" >> "$ACTIVE_TSV"
    CELL_GATE="$gate"; CELL_US="$us"; CELL_ENG="$engaged"; CELL_REASON="$reason"
    say "CELL_END $tag gate=$gate us=${us:-none} engaged=$engaged obj_md5=${obj8:-none} dq8_size=${dq8_size:-none} rc=$rc resets=${r0:-?}->${r1:-?} elapsed=${elapsed}s reason=${reason:-none} console=$clog"
    return 0
}

fetch_logs() {
    local remote_tgz=/tmp/h1476_q8grid_r2_logs.tgz
    if sshqn "tar -C ~/gaudi-device/run_logs/gaudi -czf $remote_tgz h1476_q8grid_r2" 2>/dev/null; then
        mkdir -p "$OUT/raw"
        if scp -o ConnectTimeout=30 -o BatchMode=yes "$HOST:$remote_tgz" "$OUT/raw/logs.tar.gz" >/dev/null 2>&1; then
            if tar -C "$OUT/raw" -xzf "$OUT/raw/logs.tar.gz" 2>/dev/null; then
                say "LOGS_FETCHED $OUT/raw/h1476_q8grid_r2"
            else
                say "WARN local tar extract failed ($OUT/raw/logs.tar.gz)"
            fi
        else
            say "WARN scp log fetch failed; raw logs remain on host at ~/gaudi-device/run_logs/gaudi/h1476_q8grid_r2"
        fi
        sshqn "rm -f $remote_tgz" >/dev/null 2>&1 || true
    else
        say "WARN remote log tar failed"
    fi
}

summarize() {
    local sfile="$OUT/summary.txt"
    emit_s() { printf '%s\n' "$*" >> "$sfile"; printf '%s\n' "$*"; }
    : > "$sfile"
    emit_s "=== h1476 q8grid_r2 summary $(date -u +%FT%TZ) tree=$TREE_NAME rev=$REV_EXP obj_md5=$OBJ_MD5 ==="
    emit_s "shape | n | tpc us/run | strip us/run | strip vs tpc % | gate_tpc | gate_strip"
    local pair rows k n us_t us_s gt gs diff line
    for pair in "${SHAPES[@]}"; do
        rows=${pair%%:*}; k=${pair##*:}
        for n in "${NS[@]}"; do
            us_t=$(awk -F'\t' -v s="${rows}x${k}" -v n="$n" -v a=tpc '$1==s && $2==n && $3==a {print $4}' "$ACTIVE_TSV" | tail -1)
            us_s=$(awk -F'\t' -v s="${rows}x${k}" -v n="$n" -v a=strip '$1==s && $2==n && $3==a {print $4}' "$ACTIVE_TSV" | tail -1)
            gt=$(awk -F'\t' -v s="${rows}x${k}" -v n="$n" -v a=tpc '$1==s && $2==n && $3==a {print $5}' "$ACTIVE_TSV" | tail -1)
            gs=$(awk -F'\t' -v s="${rows}x${k}" -v n="$n" -v a=strip '$1==s && $2==n && $3==a {print $5}' "$ACTIVE_TSV" | tail -1)
            diff=$(awk -v t="$us_t" -v s="$us_s" 'BEGIN{ if (t ~ /^[0-9.]+$/ && s ~ /^[0-9.]+$/ && t > 0) printf "%+.2f", (s/t-1)*100; else printf "n/a" }')
            emit_s "${rows}x${k} | $n | ${us_t:-none} | ${us_s:-none} | $diff | ${gt:-none} | ${gs:-none}"
        done
        local first="" n_t
        for n in "${NS[@]}"; do
            us_t=$(awk -F'\t' -v s="${rows}x${k}" -v n="$n" -v a=tpc '$1==s && $2==n && $3==a {print $4}' "$ACTIVE_TSV" | tail -1)
            us_s=$(awk -F'\t' -v s="${rows}x${k}" -v n="$n" -v a=strip '$1==s && $2==n && $3==a {print $4}' "$ACTIVE_TSV" | tail -1)
            if awk -v t="$us_t" -v s="$us_s" 'BEGIN{ exit !(t ~ /^[0-9.]+$/ && s ~ /^[0-9.]+$/ && s < t) }'; then
                first="$n"; break
            fi
        done
        emit_s "FIRST_WIN shape=${rows}x${k} first_n_strip_faster=${first:-none}"
    done
    emit_s "summary written: $sfile"
}

# ------------------------------------------------------------ main
say "=== h1476 q8grid_r2 launch start host=$HOST tree=$TREE_NAME rev=$REV_EXP obj_md5=$OBJ_MD5 ==="
resolve_remote || exit 1
lock_acquire || exit 5
waited=0
while :; do
    why=$(card_busy)
    [ -z "$why" ] && break
    if [ "$waited" -ge 180 ]; then say "STOP card not idle after lock: $why"; exit 3; fi
    say "WAIT card not idle: $why"; sleep 10; waited=$((waited + 10))
done
drop_page_cache
say "PAGE_CACHE dropped under ~/gaudi-device"
sync_slot || { lock_release; exit 1; }
upload_arm || { lock_release; exit 1; }

RESET_START=$(reset_count)
say "START resets_before=${RESET_START:-?}"

ACTIVE_TSV="$OUT/validation.tsv"
printf 'shape\tn\tarm\tus/run\tgate\tengaged\tobj_md5_q8\trefused_reason\n' > "$ACTIVE_TSV"
for arm in tpc strip; do
    run_cell 1024 5120 4 "$arm" val_
    case "$CELL_CODE" in
        4) say "STOP validation reset count changed"; lock_release; exit 4 ;;
        6) say "STOP validation fault"; lock_release; exit 6 ;;
        1) say "STOP validation gate FAIL ($arm: $CELL_REASON)"; lock_release; exit 1 ;;
    esac
    say "VALIDATION_PASS $arm us=$CELL_US engaged=$CELL_ENG"
done

ACTIVE_TSV="$OUT/cells.tsv"
printf 'shape\tn\tarm\tus/run\tgate\tengaged\tobj_md5_q8\trefused_reason\n' > "$ACTIVE_TSV"
GRID_START=$(date +%s)
for pair in "${SHAPES[@]}"; do
    rows=${pair%%:*}; k=${pair##*:}
    for n in "${NS[@]}"; do
        for arm in "${ARMS[@]}"; do
            run_cell "$rows" "$k" "$n" "$arm" ""
            case "$CELL_CODE" in
                0) ;;
                4) say "STOP reset count changed at $pair n=$n arm=$arm -- nothing further launched"; lock_release; exit 4 ;;
                6) say "STOP fault at $pair n=$n arm=$arm -- nothing further launched"; lock_release; exit 6 ;;
                *) say "STOP gate FAIL at $pair n=$n arm=$arm ($CELL_GATE: $CELL_REASON) -- nothing further launched"; lock_release; exit 1 ;;
            esac
        done
    done
    say "SHAPE_DONE ${rows}x${k} elapsed_grid=$(( $(date +%s) - GRID_START ))s"
done

RESET_END=$(reset_count)
say "GRID_DONE elapsed_grid=$(( $(date +%s) - GRID_START ))s resets_end=${RESET_END:-?} rows=$(wc -l < "$ACTIVE_TSV" | tr -d ' ')"
fetch_logs
summarize
lock_release
lock_state=$(sshqn 'if [ -e /tmp/gaudi_card.lock ]; then echo held; else echo free; fi' 2>/dev/null | tr -d '\r' | tail -1)
say "LOCK_STATE ${lock_state:-unknown}"
exit 0
