#!/bin/bash
# h1500_launch.sh -- local orchestration for lane p3-l10-reloc (h1500 Phase 2).
# One card lock hold:
#   Phase 0: md5/sync attestation of ctrl (build_gaudi_h1505_ctrl) and cand (build_gaudi_h1500_cand)
#   Phase 1: smoke canary on cand + <=1 short IMG_DUMP/IMG_HASH byte trace on cand (knob unset)
#   Phase 2: opt-in GGML_GAUDI_L10_RELOC=1 vs (unset) on SAME cand binary:
#            27B Q8 pp512 round 1 (O N N O) + 1B Q8_0 pp32 (O N N O);
#            decision gate; rounds 2-3 of 27B opt_pp if L10 hit moved;
#            value gates (greedy text, PPL b16/b4, MUL_MAT battery) off vs on;
#            tg64 knob=1 check.
#   Phase 3: flagless cand(unset) vs ctrl on 27B Q8 pp512 and tg64 (C O O C each).
# Card safety: key-auth ssh only; atomic /tmp/gaudi_card.lock + owner token;
# owner-checked release on EXIT/INT/TERM; every arm boundary checks lock held,
# docker ps==0, 0 compute procs, last reset completed >=45 s ago, resets==R0;
# post-arm checks fault==0, mock==0, HL225 attested, LIB_SO_MD5 matches tree,
# resets unchanged. Never touches foreign procs/containers/networks/locks.
# Reuses single existing compose project h1505rc sequentially (host subnet pools full).
set -u
HOST=chraac@192.168.1.115
LOCK=/tmp/gaudi_card.lock
ROOT=/h/code/cpp/ml/llama-cpp-qnn-builder
TOKEN="h1500_$(date +%s)_$$"
RUN="$(date +%s)"
OUTROOT="$ROOT/run_logs/gaudi/device/h1500_${RUN}"
mkdir -p "$ROOT/run_logs/gaudi"
LOG="$ROOT/run_logs/gaudi/h1500_launch_${RUN}.log"
: > "$LOG"
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
sshqn() { ssh -o BatchMode=yes -o ConnectTimeout=10 "$HOST" "$@"; }

PC_DIR=/home/chraac/gaudi-device-h1500k
PK_DIR=/home/chraac/gaudi-device-h1500c
TREE_PC="$ROOT/build_gaudi_h1505_ctrl"
TREE_PK="$ROOT/build_gaudi_h1500_cand"

CAND_REV_EXPECT="18cee0597f7a13fbd559d28fdf0dc0cbd17bc136"
CTRL_REV_EXPECT="88fbf15234159a55144a946f961cbceb59dd4bfd"
CTRL_LIB_EXPECT="f6f363c16e5bff56fc42099e81bd716e"

STATE_CMD='echo "LOCK:$(test -e /tmp/gaudi_card.lock && echo held || echo free) DOCKER:$(docker ps -q 2>/dev/null | wc -l | tr -d " ") COMPUTE:$(ps -eo comm= | grep -cE "^(llama-|test-backend|gaudi-bringup)" || true) RESETS:$(journalctl -k -b --no-pager | grep -c "Successfully finished resetting")"'
state_line() { sshqn "$STATE_CMD" 2>/dev/null | tr -d '\r' | tail -1; }
field() { printf '%s\n' "$1" | sed -nE "s/.*$2:([^ ]*).*/\1/p"; }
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

t0=$(date +%s)
while :; do
    st=$(state_line)
    rd=$(ready_check)
    lk=$(field "$st" LOCK); dk=$(field "$st" DOCKER); cp=$(field "$st" COMPUTE)
    rdok=$(printf '%s' "$rd" | grep -c '^READY:1' || true)
    say "CARD_STATE $st READY_STATE=[$rd]"
    if [ "$lk" = free ] && [ "$dk" = 0 ] && [ "$cp" = 0 ] && [ "$rdok" = 1 ]; then
        if sshqn "mkdir $LOCK 2>/dev/null && printf '%s' '$TOKEN' > $LOCK/owner" 2>/dev/null; then
            our=1
            break
        fi
    fi
    if [ $(( $(date +%s) - t0 )) -ge 3600 ]; then
        say "PENDING-BUSY after 3600s: $st"
        exit 5
    fi
    sleep 60
done
say "LOCK_ACQUIRED owner=$TOKEN"
R0=$(sshqn 'journalctl -k -b --no-pager | grep -c "Successfully finished resetting"' 2>/dev/null | tr -d '\r')
say "RESETS_R0=$R0"

stage_assets() { # rdir
    local rdir=$1 abs_r m c csrc lmd rmd
    abs_r=$(sshqn "mkdir -p $rdir && cd $rdir && pwd" 2>/dev/null | tr -d '\r' | tail -1)
    [ -n "$abs_r" ] || { say "STOP cannot resolve $rdir"; exit 1; }
    sshqn "mkdir -p '$abs_r/build_gaudi/models' '$abs_r/run_logs/gaudi' '$abs_r/run_logs/_assets'" >/dev/null 2>&1 || exit 1
    for m in Qwen3.8-27B-q8.gguf meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf; do
        if ! sshqn "test -e '$abs_r/build_gaudi/models/$m'" 2>/dev/null; then
            sshqn "ln '/home/chraac/gaudi-device/build_gaudi/models/$m' '$abs_r/build_gaudi/models/$m' 2>/dev/null || cp --reflink=auto '/home/chraac/gaudi-device/build_gaudi/models/$m' '$abs_r/build_gaudi/models/$m'" \
                || { say "STOP model stage failed $m $rdir"; exit 1; }
        fi
    done
    c="h1363_ppl_corpus.txt"
    csrc="/home/chraac/gaudi-device-h1492-off/run_logs/_assets/h1363_ppl_corpus.txt"
    if ! sshqn "test -e '$abs_r/run_logs/_assets/$c'" 2>/dev/null; then
        sshqn "ln '$csrc' '$abs_r/run_logs/_assets/$c' 2>/dev/null || cp '$csrc' '$abs_r/run_logs/_assets/$c'" \
            || { say "STOP corpus stage failed $rdir"; exit 1; }
    fi
    sshqn "cat > '$abs_r/run_logs/h1500_arm.sh'" < "$ROOT/docker-gaudi/h1500_arm.sh" \
        || { say "STOP arm script stage failed $rdir"; exit 1; }
    lmd=$(md5sum "$ROOT/docker-gaudi/h1500_arm.sh" | awk '{print $1}')
    rmd=$(sshqn "md5sum '$abs_r/run_logs/h1500_arm.sh'" 2>/dev/null | awk '{print $1}' | tr -d '\r' | tail -1)
    [ "$lmd" = "$rmd" ] || { say "STOP arm script md5 mismatch rdir=$rdir local=$lmd remote=$rmd"; exit 1; }
    say "STAGED rdir=$rdir abs_r=$abs_r script_md5=$rmd"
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
    [ "$fail" = 0 ] || { say "STOP_MD5_MISMATCH tag=$tag"; exit 8; }
    say "MD5_OK tag=$tag tree=$tree rev=$(tr -d '\r\n' < "$tree/build_rev.txt")"
}

run_arm() { # tree rdir tag mode [extra]
    local tree=$1 rdir=$2 tag=$3 mode=$4 extra="${5:-}"
    local proj="h1505rc"
    local abs_remote st lk dk cp R sum kv rrc rc fl mock hl lmd5 lmd5_exp
    abs_remote=$(sshqn "mkdir -p $rdir && cd $rdir && pwd" 2>/dev/null | tr -d '\r' | tail -1)
    [ -n "$abs_remote" ] || { say "STOP cannot resolve $rdir"; exit 1; }
    drop_pc "$abs_remote"
    st=$(state_line)
    local rd rdok
    rd=$(ready_check)
    lk=$(field "$st" LOCK); dk=$(field "$st" DOCKER); cp=$(field "$st" COMPUTE); R=$(field "$st" RESETS)
    rdok=$(printf '%s' "$rd" | grep -c '^READY:1' || true)
    if [ "$lk" != held ] || [ "$dk" != 0 ] || [ "$cp" != 0 ] || [ "$rdok" != 1 ]; then
        say "STOP_ARM_BOUNDARY tag=$tag state=$st ready=[$rd]"
        exit 6
    fi
    if [ "$R" != "$R0" ]; then say "STOP_RESET_CHANGED tag=$tag R0=$R0 R=$R state=$st"; exit 4; fi
    say "RUN tag=$tag mode=$mode tree=$(basename "$tree") extra=[$extra]"
    local cmd
    if [ -n "$extra" ]; then
        cmd="env H1500_M=$mode H1500_T=$tag H1500_R=$RUN $extra bash /mnt/run_logs/h1500_arm.sh"
    else
        cmd="env H1500_M=$mode H1500_T=$tag H1500_R=$RUN bash /mnt/run_logs/h1500_arm.sh"
    fi
    cd "$ROOT" || exit 1
    ./docker-gaudi/run_device.sh --host "$HOST" --build-dir "$tree" \
        --remote-dir "$rdir" --env COMPOSE_PROJECT_NAME="$proj" --sync-check -- $cmd > "$ROOT/run_logs/gaudi/h1500_${tag}_driver.log" 2>&1
    rrc=$?
    sum="$OUTROOT/${tag}.summary.txt"
    if [ ! -s "$sum" ]; then say "MISSING_SUM tag=$tag rrc=$rrc"; exit 1; fi
    kv=$(tr -d '\r' < "$sum")
    rc=$(printf '%s\n' "$kv" | grep '^ARM_RC=' | cut -d= -f2)
    fl=$(printf '%s\n' "$kv" | grep '^FAULT_LINES=' | cut -d= -f2)
    mock=$(printf '%s\n' "$kv" | grep '^MOCK_LINES=' | cut -d= -f2)
    hl=$(printf '%s\n' "$kv" | grep '^HL225_LINES=' | cut -d= -f2)
    lmd5=$(printf '%s\n' "$kv" | grep '^LIB_SO_MD5=' | cut -d= -f2)
    lmd5_exp=$(md5sum "$tree/libggml-gaudi.so" | awk '{print $1}')
    say "ARM_DONE tag=$tag rrc=$rrc rc=$rc fault=$fl mock=$mock hl225=$hl lib=$lmd5"
    st=$(state_line)
    R=$(field "$st" RESETS)
    if [ "$R" != "$R0" ]; then say "STOP_RESET_CHANGED tag=$tag R0=$R0 R=$R state=$st"; exit 4; fi
    if [ "${fl:-1}" != 0 ]; then say "STOP_FAULT_LINES tag=$tag fault=$fl state=$st"; exit 7; fi
    if [ "$mode" != md5 ]; then
        if [ "${rc:-1}" != 0 ] || [ "$rrc" != 0 ]; then say "STOP_ARM_RC tag=$tag rc=$rc rrc=$rrc"; exit 7; fi
        if [ "${mock:-1}" != 0 ]; then say "STOP_MOCK_LAUNCHER tag=$tag mock=$mock"; exit 7; fi
        if [ "${hl:-0}" -lt 1 ]; then say "STOP_NO_HLTHUNK_ATTEST tag=$tag hl=$hl"; exit 7; fi
    fi
    if [ "$lmd5" != "$lmd5_exp" ]; then say "STOP_LIB_MD5 tag=$tag got=$lmd5 want=$lmd5_exp"; exit 8; fi
    return 0
}

sel() { sed -nE "s/^$2=(.*)$/\1/p" "$OUTROOT/$1.summary.txt" | tr -d '\r' | head -1; }

# hit_rate <tag> -> hits misses pct(4dp); empty if missing
hit_stats() { # tag -> "hits misses pct"
    local f
    f=$(sel "$1" L10_FINAL)
    printf '%s\n' "$f" | sed -nE 's/.*: ([0-9]+) hits, ([0-9]+) misses \(([0-9.]+) % hit\).*/\1 \2 \3/p'
}
pp_ts() { # tag substr (e.g. pp512) -> mean ts
    awk -F'|' -v want="$2" 'NR==1{next} { for(i=1;i<=NF;i++){ gsub(/^[ \t]+|[ \t]+$/,"",$i); if($i==want){ v=$(i+1); sub(/^[ \t]+/,"",v); split(v,a," "); print a[1]; exit } } }' "$OUTROOT/$1.summary.txt"
}

# ---- pre-flight local pins ----
[ "$(tr -d '\r\n' < "$TREE_PK/build_rev.txt")" = "$CAND_REV_EXPECT" ] || { say "STOP cand build_rev mismatch: $(cat "$TREE_PK/build_rev.txt")"; exit 9; }
[ "$(tr -d '\r\n' < "$TREE_PC/build_rev.txt")" = "$CTRL_REV_EXPECT" ] || { say "STOP ctrl build_rev mismatch"; exit 9; }
[ "$(md5sum "$TREE_PC/libggml-gaudi.so" | awk '{print $1}')" = "$CTRL_LIB_EXPECT" ] || { say "STOP ctrl lib md5 mismatch"; exit 9; }
CAND_LIB_MD5=$(md5sum "$TREE_PK/libggml-gaudi.so" | awk '{print $1}')
# kernel .o identity between cand and ctrl (must match so kernels are held constant)
(cd "$TREE_PK/kernels" && LC_ALL=C md5sum *_gaudi2.o) > /tmp/h1500_kmd5_cand.txt
(cd "$TREE_PC/kernels" && LC_ALL=C md5sum *_gaudi2.o) > /tmp/h1500_kmd5_ctrl.txt
kdiff=$(diff /tmp/h1500_kmd5_cand.txt /tmp/h1500_kmd5_ctrl.txt | grep -c '^[<>]' || true)
nk=$(wc -l < /tmp/h1500_kmd5_cand.txt | tr -d ' ')
say "KERNEL_MD5_COMPARE cand ctrl diff: $kdiff"
[ "$kdiff" = "0" ] && [ "$nk" = "256" ] || { say "STOP kernel .o mismatch between cand and ctrl kdiff=$kdiff nk=$nk"; exit 9; }

cd "$ROOT" || exit 1
stage_assets "$PC_DIR"
stage_assets "$PK_DIR"

# ---- Phase 0: md5 attestation ----
run_arm "$TREE_PC" "$PC_DIR" md5_ctrl md5
verify_md5 md5_ctrl "$TREE_PC"
run_arm "$TREE_PK" "$PK_DIR" md5_cand md5
verify_md5 md5_cand "$TREE_PK"

# ---- Phase 1: canary smoke + single IMG_DUMP trace (cand knob unset) ----
run_arm "$TREE_PK" "$PK_DIR" smoke_cand smoke
run_arm "$TREE_PK" "$PK_DIR" img_pp512 imgdump "H1500_G=q8 H1500_Q=512 H1500_DR=0:32"
say "IMGDUMP_SUM files=$(sel img_pp512 IMG_BIN_FILES) bytes=$(sel img_pp512 IMG_BIN_BYTES) csv=$(sel img_pp512 IMG_HASH_LINES) rc=$(sel img_pp512 ARM_RC)"
grep -E '^(files=|phase_mod8 )' "$OUTROOT/img_pp512_imgdiff.txt" 2>/dev/null | while read -r l; do say "IMGDUMP $l"; done

# ---- Phase 2: opt-in round 1 on 27B Q8 pp512 and 1B Q8_0 pp32 ----
run_arm "$TREE_PK" "$PK_DIR" opt27_o1 pp "H1500_G=q8 H1500_Q=512 H1500_N=0"
run_arm "$TREE_PK" "$PK_DIR" opt27_n1 pp "H1500_G=q8 H1500_Q=512 H1500_N=0 H1500_K=1"
run_arm "$TREE_PK" "$PK_DIR" opt27_n2 pp "H1500_G=q8 H1500_Q=512 H1500_N=0 H1500_K=1"
run_arm "$TREE_PK" "$PK_DIR" opt27_o2 pp "H1500_G=q8 H1500_Q=512 H1500_N=0"
run_arm "$TREE_PK" "$PK_DIR" opt1b_o1 pp "H1500_G=1b H1500_Q=32 H1500_N=0"
run_arm "$TREE_PK" "$PK_DIR" opt1b_n1 pp "H1500_G=1b H1500_Q=32 H1500_N=0 H1500_K=1"
run_arm "$TREE_PK" "$PK_DIR" opt1b_n2 pp "H1500_G=1b H1500_Q=32 H1500_N=0 H1500_K=1"
run_arm "$TREE_PK" "$PK_DIR" opt1b_o2 pp "H1500_G=1b H1500_Q=32 H1500_N=0"

for t in opt27_o1 opt27_n1 opt27_n2 opt27_o2 opt1b_o1 opt1b_n1 opt1b_n2 opt1b_o2; do
    say "R1_HIT $t $(hit_stats "$t") ts=$(pp_ts "$t" pp512)$(pp_ts "$t" pp32) knob=$(sel "$t" KNOB_L10_RELOC)"
done

hm_sum() {
    for t in "$@"; do sel "$t" L10_FINAL; done | sed -nE 's/.*: ([0-9]+) hits, ([0-9]+) misses.*/\1 \2/p' \
        | awk '{h+=$1; m+=$2} END{printf "%d %d", h, m}'
}
read OH OM < <(hm_sum opt27_o1 opt27_o2)
read NH NM < <(hm_sum opt27_n1 opt27_n2)
read BH BM < <(hm_sum opt1b_o1 opt1b_o2)
read YH YM < <(hm_sum opt1b_n1 opt1b_n2)
LIFT=$(awk -v oh="$OH" -v om="$OM" -v nh="$NH" -v nm="$NM" -v bh="$BH" -v bm="$BM" -v yh="$YH" -v ym="$YM" 'BEGIN{
    o27=(oh+om>0)?100*oh/(oh+om):0; n27=(nh+nm>0)?100*nh/(nh+nm):0;
    o1=(bh+bm>0)?100*bh/(bh+bm):0; n1=(yh+ym>0)?100*yh/(yh+ym):0;
    printf "%.4f %.4f %.4f %.4f", o27, n27, n27-o27, n1-o1}')
say "R1_HIT_LIFT (off27 on27 d27 d1b unused) = $LIFT"
D27=$(printf '%s' "$LIFT" | awk '{print $3}')
D1B=$(printf '%s' "$LIFT" | awk '{print $4}')

SKIP_R23=0
if awk -v a="$D27" -v b="$D1B" 'BEGIN{exit !(a<=0.05 && b<=0.05)}'; then
    SKIP_R23=1
    say "MECHANISM_NULL_R1: L10 hit lift <=0.05 pp on BOTH 27B pp512 and 1B pp32; skipping opt_pp rounds 2-3"
fi

if [ "$SKIP_R23" = 0 ]; then
    i=2
    for seq in "o n n o" "o n n o"; do
        for r in $seq; do
            i=$((i+1))
            if [ "$r" = o ]; then
                run_arm "$TREE_PK" "$PK_DIR" "opt27_o$i" pp "H1500_G=q8 H1500_Q=512 H1500_N=0"
            else
                run_arm "$TREE_PK" "$PK_DIR" "opt27_n$i" pp "H1500_G=q8 H1500_Q=512 H1500_N=0 H1500_K=1"
            fi
        done
    done
fi

# Value gates on cand: greedy text, PPL (b16 and b4), MUL_MAT battery, tg64 knob=1 hit
run_arm "$TREE_PK" "$PK_DIR" val_tx_off tx "H1500_G=q8"
run_arm "$TREE_PK" "$PK_DIR" val_tx_on tx "H1500_G=q8 H1500_K=1"
say "TEXT_SHA off=$(sel val_tx_off TEXT_SHA) bytes=$(sel val_tx_off TEXT_BYTES) | on=$(sel val_tx_on TEXT_SHA) bytes=$(sel val_tx_on TEXT_BYTES)"
run_arm "$TREE_PK" "$PK_DIR" val_ppl16_off ppl "H1500_G=q8 H1500_B=16"
run_arm "$TREE_PK" "$PK_DIR" val_ppl16_on ppl "H1500_G=q8 H1500_B=16 H1500_K=1"
run_arm "$TREE_PK" "$PK_DIR" val_ppl4_off ppl "H1500_G=q8 H1500_B=4"
run_arm "$TREE_PK" "$PK_DIR" val_ppl4_on ppl "H1500_G=q8 H1500_B=4 H1500_K=1"
say "PPL16 off=$(sel val_ppl16_off PPL_FINAL) on=$(sel val_ppl16_on PPL_FINAL) sha_eq=$( [ "$(sel val_ppl16_off PPL_CHUNKS_SHA)" = "$(sel val_ppl16_on PPL_CHUNKS_SHA)" ] && echo yes || echo no )"
say "PPL4 off=$(sel val_ppl4_off PPL_FINAL) on=$(sel val_ppl4_on PPL_FINAL) sha_eq=$( [ "$(sel val_ppl4_off PPL_CHUNKS_SHA)" = "$(sel val_ppl4_on PPL_CHUNKS_SHA)" ] && echo yes || echo no )"
run_arm "$TREE_PK" "$PK_DIR" bat_cand_off bat
run_arm "$TREE_PK" "$PK_DIR" bat_cand_on bat "H1500_K=1"
say "BAT cand_off=[$(sel bat_cand_off BAT_LINE)] cand_on=[$(sel bat_cand_on BAT_LINE)]"
run_arm "$TREE_PK" "$PK_DIR" tg_opt_on tg "H1500_G=q8 H1500_N=64 H1500_Q=0 H1500_K=1"
say "TG_OPT_ON $(hit_stats tg_opt_on) knob=$(sel tg_opt_on KNOB_L10_RELOC)"

# ---- Phase 3: flagless cand(unset) vs ctrl (default OFF non-regression) ----
idx=0
for spec in C O O C C O O C; do
    idx=$((idx+1))
    if [ "$spec" = C ]; then
        run_arm "$TREE_PC" "$PC_DIR" "fl_pp_ctrl_$idx" pp "H1500_G=q8 H1500_Q=512 H1500_N=0"
    else
        run_arm "$TREE_PK" "$PK_DIR" "fl_pp_cand_$idx" pp "H1500_G=q8 H1500_Q=512 H1500_N=0"
    fi
done
idx=0
for spec in C O O C; do
    idx=$((idx+1))
    if [ "$spec" = C ]; then
        run_arm "$TREE_PC" "$PC_DIR" "fltg_ctrl_$idx" pp "H1500_G=q8 H1500_Q=0 H1500_N=64"
    else
        run_arm "$TREE_PK" "$PK_DIR" "fltg_cand_$idx" pp "H1500_G=q8 H1500_Q=0 H1500_N=64"
    fi
done

REND=$(sshqn 'journalctl -k -b --no-pager | grep -c "Successfully finished resetting"' 2>/dev/null | tr -d '\r')
release
LOCK_ABSENT=$(sshqn "test -e $LOCK && echo no || echo yes" 2>/dev/null | tr -d '\r')
ST_END=$(state_line)
say "DONE run=$RUN resets=$R0->$REND lock_absent=$LOCK_ABSENT end_state=[$ST_END] out=$OUTROOT"
[ "$REND" = "$R0" ] || { say "STOP final resets changed"; exit 4; }
[ "$LOCK_ABSENT" = yes ] || exit 4
exit 0
