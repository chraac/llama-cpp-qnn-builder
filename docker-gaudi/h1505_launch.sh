#!/bin/bash
# h1505_launch.sh -- local orchestration for lane p3-listcache-k2 Phase 2.
# One card lock hold for:
#   Phase 0 : md5/sync verification of the four trees
#   Phase 1 : Arm set 1 rung mechanism proof (C1 ctrl vs K1 cand, plus C0)
#   Phase 1b: h1505e sub-experiment on the untouched build_gaudi_sramrung rung
#             (x1-only / x2-only, env A default cache vs B LIST_CACHE=0, ABBAx2)
#   Phase 2 : Arm set 2 product Q4 pair path (Q4_KXN_STRIP_ROWS=half)
#   Phase 3 : Arm set 3 flagless Q8 default (Item B non-regression)
# Never runs while a foreign compute process runs: the acquire loop and every
# arm boundary require lock owner ok, PID 2562969 gone, docker ps -q == 0 and
# zero compute procs. Any violation at a boundary stops cleanly (trap releases
# the lock). Resets are gated per arm against R0.
set -u
HOST=chraac@192.168.1.115
LOCK=/tmp/gaudi_card.lock
ROOT=/h/code/cpp/ml/llama-cpp-qnn-builder
TOKEN="h1505_$(date +%s)_$$"
RUN="$(date +%s)"
OUTROOT="$ROOT/run_logs/gaudi/device/h1505_${RUN}"
mkdir -p "$ROOT/run_logs/gaudi"
LOG="$ROOT/run_logs/gaudi/h1505_launch_${RUN}.log"
: > "$LOG"
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
sshqn() { ssh -o BatchMode=yes -o ConnectTimeout=10 "$HOST" "$@"; }

RC_DIR=/home/chraac/gaudi-device-h1505rc
RK_DIR=/home/chraac/gaudi-device-h1505rk
PC_DIR=/home/chraac/gaudi-device-h1505pc
PK_DIR=/home/chraac/gaudi-device-h1505pk
TREE_RC="$ROOT/build_gaudi_sramrung"
TREE_RK="$ROOT/build_gaudi_h1505_rungcand"
TREE_PC="$ROOT/build_gaudi_h1505_ctrl"
TREE_PK="$ROOT/build_gaudi_h1505_cand"

STATE_CMD='echo "LOCK:$(test -e /tmp/gaudi_card.lock && echo held || echo free) PID:$(ps -p 2562969 -o comm= 2>/dev/null | tr -d " ") DOCKER:$(docker ps -q 2>/dev/null | wc -l | tr -d " ") COMPUTE:$(ps -eo comm | grep -cE "^(llama-|test-backend|gaudi-bringup)" || true) RESETS:$(journalctl -k -b --no-pager | grep -c "Successfully finished resetting")"'
state_line() { sshqn "$STATE_CMD" 2>/dev/null | tr -d '\r' | tail -1; }
field() { printf '%s\n' "$1" | sed -nE "s/.*$2:([^ ]*).*/\1/p"; }
# READY:1 only when the last kernel reset event is a completed reset at least 45 s
# old (the post-reset firmware window is ~40 s; acquiring inside it would race R0).
ready_check() {
    sshqn 'python3 -c "
import subprocess,time
o=subprocess.run([\"journalctl\",\"-k\",\"-b\",\"--no-pager\",\"-o\",\"short-unix\"],capture_output=True,text=True).stdout
ls=[l for l in o.splitlines() if (\"Going to reset device\" in l or \"Successfully finished resetting\" in l)]
if not ls:
    print(\"READY:1 age=noreset kind=none\")
else:
    last=ls[-1]; ts=float(last.split()[0]); age=time.time()-ts
    ok=(\"Successfully finished resetting\" in last) and age>=45.0
    print(\"READY:%d age=%.1f kind=%s\" % (1 if ok else 0, age, \"done\" if \"Successfully\" in last else \"resetting\"))
"' 2>/dev/null | tr -d '\r' | tail -1
}

our=0
release() {
    if [ "$our" = 1 ]; then
        local res
        res=$(sshqn "o=\$(cat $LOCK/owner 2>/dev/null | tr -d '\r\n'); if [ \"\$o\" = '$TOKEN' ]; then rm -rf $LOCK && echo RELEASED; else echo NOT_OWNER; fi" 2>/dev/null | tr -d '\r')
        say "LOCK_RELEASE token=$TOKEN result=${res:-NONE}"
        our=0
    fi
}
trap release EXIT INT TERM

# ---- acquire: lock absent, foreign PID 2562969 gone, docker ps -q == 0, 0 compute procs;
# poll every 60 s up to 60 min. Never touch any foreign process/container/lock.
t0=$(date +%s)
while :; do
    st=$(state_line)
    rd=$(ready_check)
    lk=$(field "$st" LOCK); pid=$(field "$st" PID); dk=$(field "$st" DOCKER); cp=$(field "$st" COMPUTE)
    rdok=$(printf '%s' "$rd" | grep -c '^READY:1' || true)
    say "CARD_STATE $st READY_STATE=[$rd]"
    if [ "$lk" = free ] && [ -z "$pid" ] && [ "$dk" = 0 ] && [ "$cp" = 0 ] && [ "$rdok" = 1 ]; then
        if sshqn "mkdir $LOCK 2>/dev/null && printf '%s' '$TOKEN' > $LOCK/owner" 2>/dev/null; then
            our=1
            break
        fi
    fi
    if [ $(( $(date +%s) - t0 )) -ge 3600 ]; then
        say "PENDING-BUSY-USER-PROC after 3600s: lock=${lk:-?} pid=${pid:-none} docker=${dk:-?} compute=${cp:-?}"
        exit 5
    fi
    sleep 60
done
say "LOCK_ACQUIRED owner=$TOKEN"
R0=$(sshqn 'journalctl -k -b --no-pager | grep -c "Successfully finished resetting"' 2>/dev/null | tr -d '\r')
say "RESETS_R0=$R0"

stage_assets() { # rdir with_models
    local rdir=$1 withm=$2 abs_r m c csrc
    abs_r=$(sshqn "mkdir -p $rdir && cd $rdir && pwd" 2>/dev/null | tr -d '\r' | tail -1)
    [ -n "$abs_r" ] || { say "STOP cannot resolve $rdir"; exit 1; }
    sshqn "mkdir -p '$abs_r/build_gaudi' '$abs_r/run_logs/gaudi' '$abs_r/run_logs/_assets'" >/dev/null 2>&1 || exit 1
    if [ "$withm" = 1 ]; then
        sshqn "mkdir -p '$abs_r/build_gaudi/models'" >/dev/null 2>&1 || exit 1
        for m in Qwen3.8-27B-q4.gguf Qwen3.8-27B-q8.gguf; do
            if ! sshqn "test -e '$abs_r/build_gaudi/models/$m'" 2>/dev/null; then
                sshqn "ln '/home/chraac/gaudi-device/build_gaudi/models/$m' '$abs_r/build_gaudi/models/$m' 2>/dev/null || cp --reflink=auto '/home/chraac/gaudi-device/build_gaudi/models/$m' '$abs_r/build_gaudi/models/$m'" \
                    || { say "STOP model stage failed $m $rdir"; exit 1; }
            fi
        done
    fi
    c="h1363_ppl_corpus.txt"
    csrc="/home/chraac/gaudi-device-h1492-off/run_logs/_assets/h1363_ppl_corpus.txt"
    if ! sshqn "test -e '$abs_r/run_logs/_assets/$c'" 2>/dev/null; then
        sshqn "ln '$csrc' '$abs_r/run_logs/_assets/$c' 2>/dev/null || cp '$csrc' '$abs_r/run_logs/_assets/$c'" \
            || { say "STOP corpus stage failed $rdir"; exit 1; }
    fi
    local lmd rmd
    sshqn "cat > '$abs_r/run_logs/h1505_arm.sh'" < "$ROOT/docker-gaudi/h1505_arm.sh" \
        || { say "STOP arm script stage failed $rdir"; exit 1; }
    lmd=$(md5sum "$ROOT/docker-gaudi/h1505_arm.sh" | awk '{print $1}')
    rmd=$(sshqn "md5sum '$abs_r/run_logs/h1505_arm.sh'" 2>/dev/null | awk '{print $1}' | tr -d '\r' | tail -1)
    [ "$lmd" = "$rmd" ] || { say "STOP arm script md5 mismatch rdir=$rdir local=$lmd remote=$rmd"; exit 1; }
    say "STAGED rdir=$rdir abs_r=$abs_r models=$withm script=yes script_md5=$rmd"
}

drop_pc() {
    sshqn "python3 -c 'import os,sys
for root in sys.argv[1:]:
    for base, dirs, files in os.walk(root):
        for f in files:
            p = os.path.join(base, f)
            try:
                fd = os.open(p, os.O_RDONLY)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                os.close(fd)
            except OSError:
                pass' '$1/build_gaudi/models' '$1/run_logs'" 2>/dev/null || true
}

verify_md5() { # tag tree
    local tag=$1 tree=$2 sum="$OUTROOT/$1.summary.txt" kv fail=0 k v l
    [ -s "$sum" ] || { say "STOP_MISSING_SUMMARY tag=$tag"; exit 1; }
    kv=$(tr -d '\r' < "$sum")
    for k in LIB_SO_MD5 BENCH_MD5 CLI_MD5 PPL_MD5 TBO_MD5 BRINGUP_MD5 DEQ_OBJ_MD5 DEQ4_OBJ_MD5 BUILD_REV; do
        v=$(printf '%s\n' "$kv" | grep "^$k=" | head -1 | cut -d= -f2-)
        case $k in
            LIB_SO_MD5) l=$(md5sum "$tree/libggml-gaudi.so" | awk '{print $1}') ;;
            BENCH_MD5) l=$(md5sum "$tree/llama-bench" | awk '{print $1}') ;;
            CLI_MD5) l=$(md5sum "$tree/llama-cli" | awk '{print $1}') ;;
            PPL_MD5) l=$(md5sum "$tree/llama-perplexity" | awk '{print $1}') ;;
            TBO_MD5) l=$(md5sum "$tree/test-backend-ops" | awk '{print $1}') ;;
            BRINGUP_MD5) l=$(md5sum "$tree/gaudi-bringup" | awk '{print $1}') ;;
            DEQ_OBJ_MD5) l=$(md5sum "$tree/kernels/dequant_q8_0_f16_gaudi2.o" | awk '{print $1}') ;;
            DEQ4_OBJ_MD5) l=$(md5sum "$tree/kernels/dequant_q4_0_f16_blk128_gaudi2.o" | awk '{print $1}') ;;
            BUILD_REV) l=$(tr -d '\r\n' < "$tree/build_rev.txt") ;;
        esac
        if [ "$v" != "$l" ]; then say "MD5_MISMATCH tag=$tag key=$k remote=$v local=$l"; fail=1; fi
    done
    if grep -aq 'not found' "$OUTROOT/${tag}.stdout" 2>/dev/null; then say "MD5_LDD_NOT_FOUND tag=$tag"; fail=1; fi
    if grep -aq 'libscal\.so' "$OUTROOT/${tag}.stdout" 2>/dev/null && ! grep -aq 'libscal\.so => /mnt/build_gaudi/libscal\.so' "$OUTROOT/${tag}.stdout" 2>/dev/null; then
        : # libscal is dlopen'ed; ldd's absence there is expected; scalar check is in the run logs
    fi
    [ "$fail" = 0 ] || { say "STOP_MD5_MISMATCH tag=$tag"; exit 8; }
    say "MD5_OK tag=$tag tree=$tree rev=$(tr -d '\r\n' < "$tree/build_rev.txt")"
}

run_arm() { # tree rdir proj tag mode [extra env assignments as one string]
    local tree=$1 rdir=$2 proj=$3 tag=$4 mode=$5 extra="${6:-}"
    proj="h1505rc"  # reuse the ONE existing h1505rc_default network for all sequential arms (host Docker subnet pools full)
    local abs_remote st lk pid dk cp R sum kv rrc rc fl mock hl lmd5
    abs_remote=$(sshqn "mkdir -p $rdir && cd $rdir && pwd" 2>/dev/null | tr -d '\r' | tail -1)
    [ -n "$abs_remote" ] || { say "STOP cannot resolve $rdir"; exit 1; }
    drop_pc "$abs_remote"
    st=$(state_line)
    rd=$(ready_check)
    lk=$(field "$st" LOCK); pid=$(field "$st" PID); dk=$(field "$st" DOCKER); cp=$(field "$st" COMPUTE); R=$(field "$st" RESETS)
    rdok=$(printf '%s' "$rd" | grep -c '^READY:1' || true)
    if [ "$lk" != held ] || [ -n "$pid" ] || [ "$dk" != 0 ] || [ "$cp" != 0 ] || [ "$rdok" != 1 ]; then
        say "STOP_ARM_BOUNDARY tag=$tag state=$st ready=[$rd]"
        exit 6
    fi
    if [ "$R" != "$R0" ]; then say "STOP_RESET_CHANGED tag=$tag R0=$R0 R=$R state=$st"; exit 4; fi
    say "RUN tag=$tag mode=$mode tree=$tree rdir=$rdir proj=$proj extra=[$extra]"
    local cmd
    if [ -n "$extra" ]; then
        cmd="env H1505_M=$mode H1505_T=$tag H1505_R=$RUN $extra bash /mnt/run_logs/h1505_arm.sh"
    else
        cmd="env H1505_M=$mode H1505_T=$tag H1505_R=$RUN bash /mnt/run_logs/h1505_arm.sh"
    fi
    ./docker-gaudi/run_device.sh --host "$HOST" --build-dir "$tree" \
        --remote-dir "$rdir" --env COMPOSE_PROJECT_NAME="$proj" --sync-check -- $cmd
    rrc=$?
    sum="$OUTROOT/${tag}.summary.txt"
    if [ ! -s "$sum" ]; then say "MISSING_SUM tag=$tag rrc=$rrc"; exit 1; fi
    kv=$(tr -d '\r' < "$sum")
    rc=$(printf '%s\n' "$kv" | grep '^ARM_RC=' | cut -d= -f2)
    fl=$(printf '%s\n' "$kv" | grep '^FAULT_LINES=' | cut -d= -f2)
    mock=$(printf '%s\n' "$kv" | grep '^MOCK_LINES=' | cut -d= -f2)
    hl=$(printf '%s\n' "$kv" | grep '^HL225_LINES=' | cut -d= -f2)
    lmd5=$(printf '%s\n' "$kv" | grep '^LIB_SO_MD5=' | cut -d= -f2)
    say "ARM_DONE tag=$tag rrc=$rrc rc=$rc fault=$fl mock=$mock hl225=$hl lib=$lmd5"
    st=$(state_line)
    R=$(field "$st" RESETS)
    if [ "$R" != "$R0" ]; then say "STOP_RESET_CHANGED tag=$tag R0=$R0 R=$R state=$st"; exit 4; fi
    if [ "${fl:-1}" != 0 ]; then say "STOP_FAULT_LINES tag=$tag fault=$fl state=$st"; exit 7; fi
    if [ "$mode" != md5 ] && [ "${mock:-1}" != 0 ]; then say "STOP_MOCK_LAUNCHER tag=$tag mock=$mock"; exit 7; fi
    if [ "$mode" != md5 ] && [ "${hl:-0}" -lt 1 ]; then say "STOP_NO_HLTHUNK_ATTEST tag=$tag hl=$hl"; exit 7; fi
    return 0
}

sel() { sed -nE "s/^$2=(.*)$/\1/p" "$OUTROOT/$1.summary.txt" | tr -d '\r' | head -1; }

# Lane-local tree pins (round-2 rebuild: sync_program_memo key fix included).
# TREE_RK = rungcand 2885686d8b, TREE_PK = cand e0d769132b (both rebuilt);
# TREE_PC = untouched product ctrl 88fbf152. Fail fast before any arm runs.
pin_trees() {
    [ "$(md5sum "$TREE_RK/libggml-gaudi.so" | awk '{print $1}')" = d5a2069721d953b4e0d04323c81cced7 ] || { say "STOP rungcand lib md5 mismatch"; exit 9; }
    [ "$(md5sum "$TREE_RK/gaudi-bringup" | awk '{print $1}')" = b75b42faf3f11ff91103951b960c2a68 ] || { say "STOP rungcand gaudi-bringup md5 mismatch"; exit 9; }
    [ "$(tr -d '\r\n' < "$TREE_RK/build_rev.txt")" = 2885686d8b357171f8f146582b7e2fcf97af1c60 ] || { say "STOP rungcand build_rev mismatch"; exit 9; }
    [ "$(md5sum "$TREE_PK/libggml-gaudi.so" | awk '{print $1}')" = c349c16d7ad83aced911a58ba7b40294 ] || { say "STOP cand lib md5 mismatch"; exit 9; }
    [ "$(md5sum "$TREE_PK/gaudi-bringup" | awk '{print $1}')" = 902a446a4c13bc5020db39b67de2e906 ] || { say "STOP cand gaudi-bringup md5 mismatch"; exit 9; }
    [ "$(tr -d '\r\n' < "$TREE_PK/build_rev.txt")" = e0d769132b1180af67f7d28a6a8eae4cf4d7d12d ] || { say "STOP cand build_rev mismatch"; exit 9; }
    [ "$(md5sum "$TREE_PC/libggml-gaudi.so" | awk '{print $1}')" = f6f363c16e5bff56fc42099e81bd716e ] || { say "STOP ctrl lib md5 mismatch"; exit 9; }
    [ "$(md5sum "$TREE_PC/gaudi-bringup" | awk '{print $1}')" = 321a3a790a4b06a7bc02b3d790ab938f ] || { say "STOP ctrl gaudi-bringup md5 mismatch"; exit 9; }
    [ "$(tr -d '\r\n' < "$TREE_PC/build_rev.txt")" = 88fbf15234159a55144a946f961cbceb59dd4bfd ] || { say "STOP ctrl build_rev mismatch"; exit 9; }
}

# ---- local pre-conditions: rung ctrl tree must be the untouched build ----
[ "$(md5sum "$TREE_RC/libggml-gaudi.so" | awk '{print $1}')" = faeaf440fc0a163f863cc9b0ead89542 ] || { say "STOP sramrung lib md5 changed locally"; exit 9; }
[ "$(md5sum "$TREE_RC/gaudi-bringup" | awk '{print $1}')" = d6d43a8f74e4028602f71289978aa0a6 ] || { say "STOP sramrung gaudi-bringup md5 changed locally"; exit 9; }
pin_trees

cd "$ROOT" || exit 1
stage_assets "$RC_DIR" 0
stage_assets "$RK_DIR" 0
stage_assets "$PC_DIR" 1
stage_assets "$PK_DIR" 1

# ---- Phase 0: sync + md5 attestation per tree ----
run_arm "$TREE_RC" "$RC_DIR" h1505rc md5_rc md5 || exit 1
verify_md5 md5_rc "$TREE_RC"
run_arm "$TREE_RK" "$RK_DIR" h1505rk md5_rk md5 || exit 1
verify_md5 md5_rk "$TREE_RK"
run_arm "$TREE_PC" "$PC_DIR" h1505pc md5_pc md5 || exit 1
verify_md5 md5_pc "$TREE_PC"
run_arm "$TREE_PK" "$PK_DIR" h1505pk md5_pk md5 || exit 1
verify_md5 md5_pk "$TREE_PK"
if [ "$(md5sum "$TREE_RC/libggml-gaudi.so" | awk '{print $1}')" != faeaf440fc0a163f863cc9b0ead89542 ] || \
   [ "$(md5sum "$TREE_RC/gaudi-bringup" | awk '{print $1}')" != d6d43a8f74e4028602f71289978aa0a6 ]; then
    say "STOP sramrung local md5 changed after sync"; exit 9
fi
pin_trees

# ---- Phase 1: Arm set 1 rung mechanism proof ----
XA="mme_hbm,mme_sram,mme_hbm_x2,mme_sram_x2"
run_arm "$TREE_RC" "$RC_DIR" h1505rc ar1_verify_c1 rv || exit 1
run_arm "$TREE_RK" "$RK_DIR" h1505rk ar1_verify_k1 rv || exit 1
i=0
for r in c k k c c k; do
    i=$((i+1))
    if [ "$r" = c ]; then
        run_arm "$TREE_RC" "$RC_DIR" h1505rc "ar1_c1_r$i" rt "H1505_A=$XA H1505_N=2,8" || exit 1
    else
        run_arm "$TREE_RK" "$RK_DIR" h1505rk "ar1_k1_r$i" rt "H1505_A=$XA H1505_N=2,8" || exit 1
    fi
done
run_arm "$TREE_RC" "$RC_DIR" h1505rc ar1_c0_r1 rt "H1505_A=$XA H1505_N=2,8 H1505_L=0" || exit 1

# ---- Phase 1b: h1505e sub-experiment on ctrl rung (separate K groups) ----
X1="mme_hbm,mme_sram"
X2="mme_hbm_x2,mme_sram_x2"
for grp in x1 x2; do
    if [ "$grp" = x1 ]; then ga="$X1"; else ga="$X2"; fi
    i=0
    for r in A B B A A B B A; do
        i=$((i+1))
        if [ "$r" = A ]; then
            run_arm "$TREE_RC" "$RC_DIR" h1505rc "h1505e_${grp}_A_r$i" rt "H1505_A=$ga H1505_N=2 H1505_P=1" || exit 1
        else
            run_arm "$TREE_RC" "$RC_DIR" h1505rc "h1505e_${grp}_B_r$i" rt "H1505_A=$ga H1505_N=2 H1505_L=0 H1505_P=1" || exit 1
        fi
    done
done

# ---- Phase 2: Arm set 2 product Q4 pair path (Q4_KXN_STRIP_ROWS=half) ----
run_arm "$TREE_PK" "$PK_DIR" h1505pk ar2_pre_k pre "H1505_G=q4 H1505_K=half H1505_C=1" || exit 1
run_arm "$TREE_PC" "$PC_DIR" h1505pc ar2_pre_c pre "H1505_G=q4 H1505_K=half H1505_C=1" || exit 1
K2_K=$(sel ar2_pre_k K2_LINES); K2_C=$(sel ar2_pre_c K2_LINES)
EN_K=$(sel ar2_pre_k K2_ENGAGED); EN_C=$(sel ar2_pre_c K2_ENGAGED)
KN_K=$(sel ar2_pre_k KNOB_Q4ROWS); KN_C=$(sel ar2_pre_c KNOB_Q4ROWS)
say "PREFLIGHT_LINES cand K2_LINES=${K2_K:-?} K2_ENGAGED=${EN_K:-?} knob_q4rows=${KN_K:-?} | ctrl K2_LINES=${K2_C:-?} K2_ENGAGED=${EN_C:-?} knob_q4rows=${KN_C:-?}"
if [ "${K2_K:-0}" = 0 ] || [ "${K2_C:-0}" = 0 ] || [ "$KN_K" != half ] || [ "$KN_C" != half ]; then
    say "STOP_ARSET2_REFUSED pair path not engaged on BOTH trees or knob not half (K2_LINES cand=${K2_K:-?} ctrl=${K2_C:-?} knob cand=${KN_K:-?} ctrl=${KN_C:-?}); skipping Arm set 2"
else
    i=0
    for r in c a a c c a a c c a; do
        i=$((i+1))
        if [ "$r" = c ]; then
            run_arm "$TREE_PC" "$PC_DIR" h1505pc "ar2_pp_ctrl_i$i" pp "H1505_G=q4 H1505_Q=128,256,512 H1505_K=half" || exit 1
        else
            run_arm "$TREE_PK" "$PK_DIR" h1505pk "ar2_pp_cand_i$i" pp "H1505_G=q4 H1505_Q=128,256,512 H1505_K=half" || exit 1
        fi
    done
    run_arm "$TREE_PC" "$PC_DIR" h1505pc ar2_text_ctrl tx "H1505_G=q4 H1505_K=half" || exit 1
    run_arm "$TREE_PK" "$PK_DIR" h1505pk ar2_text_cand tx "H1505_G=q4 H1505_K=half" || exit 1
    run_arm "$TREE_PC" "$PC_DIR" h1505pc ar2_ppl_ctrl ppl "H1505_G=q4 H1505_K=half" || exit 1
    run_arm "$TREE_PK" "$PK_DIR" h1505pk ar2_ppl_cand ppl "H1505_G=q4 H1505_K=half" || exit 1
    run_arm "$TREE_PC" "$PC_DIR" h1505pc ar2_ppl512_ctrl ppl "H1505_G=q4 H1505_K=half H1505_B=512" || exit 1
    run_arm "$TREE_PK" "$PK_DIR" h1505pk ar2_ppl512_cand ppl "H1505_G=q4 H1505_K=half H1505_B=512" || exit 1
fi
run_arm "$TREE_PC" "$PC_DIR" h1505pc ar2_bat_ctrl bat || exit 1
run_arm "$TREE_PK" "$PK_DIR" h1505pk ar2_bat_cand bat || exit 1

# ---- Phase 3: Arm set 3 flagless Q8 default (Item B non-regression) ----
i=0
for r in c a a c c a a c c a; do
    i=$((i+1))
    if [ "$r" = c ]; then
        run_arm "$TREE_PC" "$PC_DIR" h1505pc "ar3_pp_ctrl_i$i" pp "H1505_G=q8 H1505_Q=16,64,128,512" || exit 1
    else
        run_arm "$TREE_PK" "$PK_DIR" h1505pk "ar3_pp_cand_i$i" pp "H1505_G=q8 H1505_Q=16,64,128,512" || exit 1
    fi
done
i=0
for r in c a a c c a a c c a; do
    i=$((i+1))
    if [ "$r" = c ]; then
        run_arm "$TREE_PC" "$PC_DIR" h1505pc "ar3_tg64_ctrl_i$i" tg "H1505_G=q8" || exit 1
    else
        run_arm "$TREE_PK" "$PK_DIR" h1505pk "ar3_tg64_cand_i$i" tg "H1505_G=q8" || exit 1
    fi
done
run_arm "$TREE_PC" "$PC_DIR" h1505pc ar3_ppl_ctrl ppl "H1505_G=q8" || exit 1
run_arm "$TREE_PK" "$PK_DIR" h1505pk ar3_ppl_cand ppl "H1505_G=q8" || exit 1
run_arm "$TREE_PC" "$PC_DIR" h1505pc ar3_text_ctrl tx "H1505_G=q8" || exit 1
run_arm "$TREE_PK" "$PK_DIR" h1505pk ar3_text_cand tx "H1505_G=q8" || exit 1

REND=$(sshqn 'journalctl -k -b --no-pager | grep -c "Successfully finished resetting"' 2>/dev/null | tr -d '\r')
say "DONE run=$RUN resets=$R0->$REND out=$OUTROOT"
if [ "$(md5sum "$TREE_RC/libggml-gaudi.so" | awk '{print $1}')" != faeaf440fc0a163f863cc9b0ead89542 ] || \
   [ "$(md5sum "$TREE_RC/gaudi-bringup" | awk '{print $1}')" != d6d43a8f74e4028602f71289978aa0a6 ]; then
    say "STOP sramrung local md5 changed during campaign"; exit 9
fi
pin_trees
if [ "$REND" != "$R0" ]; then say "STOP final resets changed $R0 -> $REND"; exit 4; fi
release
LOCK_ABSENT=$(sshqn "test -e $LOCK && echo no || echo yes" 2>/dev/null | tr -d '\r')
say "FINAL lock_absent=$LOCK_ABSENT resets=$R0->$REND out=$OUTROOT"
[ "$LOCK_ABSENT" = yes ] || exit 4
exit 0
