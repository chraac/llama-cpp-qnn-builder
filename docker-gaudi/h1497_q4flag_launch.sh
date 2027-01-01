#!/bin/bash
# Flagless Q4_0 MME strip STORE_PARTS default 1 -> 8 A/B on 27B Q4_0:
#   ctrl = build_gaudi_p3_sp8flag (dev b871e1d, Q4 store parts hardcoded 1)
#   cand = build_gaudi_q4sp8 (lane f6aaac44, GGML_GAUDI_Q4_STRIP_STORE_PARTS default 8 on serial loop)
# All knobs UNSET via env -u on BOTH arms. Pre-registered bars fixed BEFORE run.
set -u
PROFILE="${Q4_LANE:-sp8}"
case "$PROFILE" in sp8|un4) ;; *) echo "unknown Q4_LANE=$PROFILE (sp8|un4)" >&2; exit 2 ;; esac
MODE="${1:-ab}"
[ "$MODE" = ab ] || { echo "usage: Q4_LANE=<sp8|un4> $0 ab" >&2; exit 2; }
LOCK=/tmp/gaudi_card.lock
HOST=chraac@192.168.1.115
ROOT=/h/code/cpp/ml/llama-cpp-qnn-builder
TOKEN="h1497q4flag_$$_$(date +%s)"
RUN_ID="r$(date +%s)"
our=0
rel() { if [ "$our" = 1 ]; then ssh -o BatchMode=yes "$HOST" "if [ -f $LOCK/owner ] && [ \"\$(cat $LOCK/owner)\" = '$TOKEN' ]; then rm -rf $LOCK; fi" >/dev/null 2>&1; fi }
trap rel EXIT INT TERM
say() { echo "[$(date -u +%FT%TZ)] $*"; }
sshqn() { ssh -o BatchMode=yes -o ConnectTimeout=10 "$HOST" "$@"; }

if [ "$PROFILE" = sp8 ]; then CTREE_LOCAL="$ROOT/build_gaudi_q4sp8"; else CTREE_LOCAL="$ROOT/build_gaudi_q4un4"; fi
cp "$ROOT/docker-gaudi/h1497_q4flag_arm.sh" "$ROOT/build_gaudi_p3_sp8flag/h1497_q4flag_arm.sh" || exit 1
cp "$ROOT/docker-gaudi/h1497_q4flag_arm.sh" "$CTREE_LOCAL/h1497_q4flag_arm.sh" || exit 1

t0=$(date +%s)
while :; do
    if ! sshqn "test -e $LOCK" 2>/dev/null; then
        busy=$(sshqn "(docker ps --format '{{.Names}}' | grep -c 'gaudi-device' || true); (ps -eo comm | grep -cE '^(llama-|test-backend|gaudi-bringup)' || true)" 2>/dev/null | tr -d '\r' | tr '\n' ' ')
        set -- $busy
        if [ "${1:-1}" = 0 ] && [ "${2:-1}" = 0 ]; then
            if sshqn "mkdir $LOCK 2>/dev/null && echo '$TOKEN' > $LOCK/owner"; then
                our=1; break
            fi
        fi
    fi
    [ $(( $(date +%s) - t0 )) -gt 1800 ] && { say "LOCK_TIMEOUT"; exit 5; }
    sleep 15
done
say "lock acquired: /tmp/gaudi_card.lock owner=$TOKEN"
R0=$(sshqn 'journalctl -k -b --no-pager | grep -c "Successfully finished resetting"' | tr -d '\r')
say "RESETS R0=$R0 (gate is r == R0 per arm)"

stage_assets() {
    local role=$1 rdir
    if [ "$role" = ctrl ]; then rdir='~/gaudi-device-p3sp8flag'; elif [ "$PROFILE" = sp8 ]; then rdir='~/gaudi-device-p3q4sp8'; else rdir='~/gaudi-device-p3q4un4'; fi
    local abs_r
    abs_r=$(sshqn "mkdir -p $rdir && cd $rdir && pwd" 2>/dev/null | tr -d '\r' | tail -1)
    [ -n "$abs_r" ] || { say "STOP cannot resolve remote dir for $role"; exit 1; }
    sshqn "mkdir -p '$abs_r/build_gaudi/models' '$abs_r/run_logs/gaudi' '$abs_r/run_logs/_assets'" >/dev/null 2>&1 || exit 1
    local m="Qwen3.8-27B-q4.gguf" src="/home/chraac/gaudi-device/build_gaudi/models/Qwen3.8-27B-q4.gguf"
    if ! sshqn "test -e '$abs_r/build_gaudi/models/$m'" 2>/dev/null; then
        sshqn "ln '$src' '$abs_r/build_gaudi/models/$m' 2>/dev/null || cp --reflink=auto '$src' '$abs_r/build_gaudi/models/$m'" || { say "STOP model stage failed $role"; exit 1; }
    fi
    local c="h1363_ppl_corpus.txt" csrc="/home/chraac/gaudi-device-h1492-off/run_logs/_assets/h1363_ppl_corpus.txt"
    if ! sshqn "test -e '$abs_r/run_logs/_assets/$c'" 2>/dev/null; then
        sshqn "ln '$csrc' '$abs_r/run_logs/_assets/$c' 2>/dev/null || cp '$csrc' '$abs_r/run_logs/_assets/$c'" || { say "STOP corpus stage failed $role"; exit 1; }
    fi
    say "STAGED role=$role abs_r=$abs_r model=$(sshqn "test -e '$abs_r/build_gaudi/models/$m' && echo yes" | tr -d '\r') corpus=$(sshqn "test -e '$abs_r/run_logs/_assets/$c' && echo yes" | tr -d '\r')"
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

run_arm() { # role tag kind
    local role=$1 tag=$2 kind=$3 tree rdir proj
    if [ "$role" = ctrl ]; then
        tree="$ROOT/build_gaudi_p3_sp8flag"; rdir='~/gaudi-device-p3sp8flag'; proj=gaudi-p3sp8flag
    elif [ "$PROFILE" = sp8 ]; then
        tree="$ROOT/build_gaudi_q4sp8"; rdir='~/gaudi-device-p3q4sp8'; proj=gaudi-p3q4sp8
    else
        tree="$ROOT/build_gaudi_q4un4"; rdir='~/gaudi-device-p3q4un4'; proj=gaudi-p3q4un4
    fi
    local abs_remote
    abs_remote=$(sshqn "mkdir -p $rdir && cd $rdir && pwd" 2>/dev/null | tr -d '\r' | tail -1)
    drop_pc "$abs_remote"
    say "RUN tag=$tag role=$role kind=$kind tree=$tree"
    ./docker-gaudi/run_device.sh --host "$HOST" --build-dir "$tree" \
        --remote-dir "$rdir" --env COMPOSE_PROJECT_NAME=$proj --sync-check -- \
        env H1497_Q4_RUN_ID="$RUN_ID" H1497_Q4_TAG="$tag" H1497_Q4_KIND="$kind" bash ./h1497_q4flag_arm.sh
    local rrc=$?
    local sum="$ROOT/run_logs/gaudi/device/h1497q4_$RUN_ID/${tag}.summary.txt"
    if [ ! -s "$sum" ]; then say "MISSING_SUM tag=$tag rrc=$rrc"; return 1; fi
    local kv rc sp qsp q4k q8k ba fl mock hl lmd5
    kv=$(tr -d '\r' < "$sum")
    rc=$(printf '%s\n' "$kv" | grep '^ARM_RC=' | cut -d= -f2)
    sp=$(printf '%s\n' "$kv" | grep '^KNOB_SP=' | cut -d= -f2-)
    qsp=$(printf '%s\n' "$kv" | grep '^KNOB_Q4SP=' | cut -d= -f2-)
    q4k=$(printf '%s\n' "$kv" | grep '^KNOB_Q4KXN=' | cut -d= -f2-)
    q8k=$(printf '%s\n' "$kv" | grep '^KNOB_Q8KXN=' | cut -d= -f2-)
    ba=$(printf '%s\n' "$kv" | grep '^KNOB_BATCH=' | cut -d= -f2-)
    fl=$(printf '%s\n' "$kv" | grep '^FAULT_LINES=' | cut -d= -f2)
    mock=$(printf '%s\n' "$kv" | grep '^MOCK_LINES=' | cut -d= -f2)
    hl=$(printf '%s\n' "$kv" | grep '^HL225_LINES=' | cut -d= -f2)
    lmd5=$(printf '%s\n' "$kv" | grep '^LIB_SO_MD5=' | cut -d= -f2)
    say "LANE=$PROFILE ARM_DONE tag=$tag rrc=$rrc rc=$rc sp=$sp q4sp=$qsp q4kxn=$q4k q8kxn=$q8k batch=$ba fault=$fl mock=$mock hl225=$hl lib=$lmd5"
    local R
    R=$(sshqn 'journalctl -k -b --no-pager | grep -c "Successfully finished resetting"' | tr -d '\r')
    if [ "$R" != "$R0" ]; then say "STOP reset changed $R0 -> $R"; exit 4; fi
    return 0
}

cd "$ROOT" || exit 1
stage_assets ctrl
stage_assets cand

run_arm ctrl trace_ctrl trace || exit 1
run_arm cand trace_cand trace || exit 1

# 5 per arm drift-balanced (c a a c | c a a c | c a)
i=0
for r in c a a c c a a c c a; do
    i=$((i+1))
    if [ "$r" = c ]; then run_arm ctrl "pp_ctrl_i$i" pp || exit 1; else run_arm cand "pp_cand_i$i" pp || exit 1; fi
done

i=0
for r in c a a c c a; do
    i=$((i+1))
    if [ "$r" = c ]; then run_arm ctrl "tg64_ctrl_i$i" tg64 || exit 1; else run_arm cand "tg64_cand_i$i" tg64 || exit 1; fi
done

run_arm ctrl text_ctrl text || exit 1
run_arm cand text_cand text || exit 1

run_arm ctrl ppl4_ctrl ppl4 || exit 1
run_arm cand ppl4_cand ppl4 || exit 1

run_arm ctrl bat_ctrl battery || exit 1
run_arm cand bat_cand battery || exit 1

py="$(command -v python || command -v python3)"
"$py" - "$ROOT/run_logs/gaudi/device/h1497q4_$RUN_ID" "$PROFILE" <<'PY'
import math, os, re, sys
out = sys.argv[1]
profile = sys.argv[2]
ctrl_lib = '50f9cc154388bf669123b78ffecd1942'
ctrl_deq4 = '2ed50dcd3165f0bfd2b84d282cf87541'
if profile == 'sp8':
    expected_libs = {'ctrl': ctrl_lib, 'cand': '30e227f01cd94d34bea987b55aa87442'}
    expected_deq4 = {'ctrl': ctrl_deq4, 'cand': ctrl_deq4}
else:
    # un4 lane: host libggml-gaudi.so unchanged from ctrl; differs ONLY in dequant_q4_0_f16_blk128 .o
    expected_libs = {'ctrl': ctrl_lib, 'cand': ctrl_lib}
    expected_deq4 = {'ctrl': ctrl_deq4, 'cand': '3ceae580610d55f2e5a319baa836a515'}
kvs = {}
for fn in sorted(os.listdir(out)) if os.path.isdir(out) else []:
    if not fn.endswith('.summary.txt'):
        continue
    txt = open(os.path.join(out, fn), encoding='utf-8', errors='replace').read()
    kv = dict(l.split('=', 1) for l in txt.splitlines() if '=' in l)
    kvs[kv.get('TAG', fn)] = (kv, txt)

bad = []
for tag, (kv, txt) in sorted(kvs.items()):
    role = 'ctrl' if '_ctrl' in tag else 'cand'
    ok = (kv.get('ARM_RC') == '0' and kv.get('KNOB_SP') == '(unset)' and kv.get('KNOB_Q4SP') == ({'sp8': {'ctrl': 'missing', 'cand': '(unset)'}, 'un4': {'ctrl': 'missing', 'cand': 'missing'}}[profile][role])
          and kv.get('KNOB_Q4KXN') == '(unset)' and kv.get('KNOB_Q8KXN') == '(unset)'
          and kv.get('KNOB_HOST_STAGE') == '(unset)'
          and kv.get('KNOB_BATCH') == '1' and kv.get('FAULT_LINES') == '0'
          and kv.get('MOCK_LINES') == '0' and int(kv.get('HL225_LINES', '0')) > 0
          and kv.get('LIB_SO_MD5') == expected_libs[role]
          and kv.get('DEQ4_OBJ_MD5') == expected_deq4[role])
    if not ok:
        bad.append(tag)
print('SUMMARY_FILES=%d EXPECTED=24 BAD_ARMS=%d %s' % (len(kvs), len(bad), bad))

def cells_for(prefix, kind):
    c, a = [], []
    for tag, (kv, txt) in kvs.items():
        if not tag.startswith(prefix):
            continue
        role = 'ctrl' if '_ctrl_' in tag or tag in ('text_ctrl',) else 'cand'
        m = re.search(r'\|\s*%s\s*\|\s*([\d.]+)\s*±\s*([\d.]+)\s*\|' % kind, txt)
        if m:
            (c if role == 'ctrl' else a).append(float(m.group(1)))
    return c, a

def stats(c, a, want):
    if len(c) != want or len(a) != want:
        return None
    mc, ma = sum(c)/len(c), sum(a)/len(a)
    vc = sum((x-mc)**2 for x in c)/(len(c)-1) if len(c) > 1 else 0.0
    va = sum((x-ma)**2 for x in a)/(len(a)-1) if len(a) > 1 else 0.0
    se = math.sqrt(vc/len(c) + va/len(a))
    bar = max(1.0, 2.0*se/mc*100.0)
    gain = (ma/mc - 1.0)*100.0
    return c, a, mc, ma, bar, gain

perf_ok = True
for kind in ('pp64', 'pp128', 'pp256', 'pp512'):
    c, a = cells_for('pp_', kind)
    st = stats(c, a, 5)
    if st is None:
        print('PP %s BAD_COUNT ctrl=%s cand=%s' % (kind, c, a)); perf_ok = False; continue
    c, a, mc, ma, bar, gain = st
    # primary bar on pp256 & pp512 (> max(1%, 2SE)); pp128/pp64 non-regression (> -bar)
    ok = (gain > bar) if kind in ('pp256', 'pp512') else (gain > -bar)
    perf_ok = perf_ok and ok
    print('PP %s ctrl=%s cand=%s mean %.3f->%.3f gain=%+.2f%% bar=+/-%.2f%% PASS=%d' % (kind, c, a, mc, ma, gain, bar, 1 if ok else 0))

ct, at = cells_for('tg64_', 'tg64')
st = stats(ct, at, 3)
if st is None:
    print('TG64 BAD_COUNT ctrl=%s cand=%s' % (ct, at)); tg_ok = False
else:
    ct, at, mc, ma, bar, gain = st
    tg_ok = gain > -bar
    print('TG64 ctrl=%s cand=%s mean %.3f->%.3f delta=%+.2f%% -bar=-%.2f%% PASS=%d' % (ct, at, mc, ma, gain, bar, 1 if tg_ok else 0))

def val(tag, k):
    kv = kvs.get(tag, ({}, ''))[0]
    return kv.get(k, 'missing')

tc_s, tc_b = val('text_ctrl', 'TEXT_SHA'), val('text_ctrl', 'TEXT_BYTES')
ac_s, ac_b = val('text_cand', 'TEXT_SHA'), val('text_cand', 'TEXT_BYTES')
text_ok = (tc_s == ac_s and tc_b == ac_b and tc_b.isdigit() and int(tc_b) > 0 and tc_s != 'missing')
print('TEXT ctrl=%s(%sB) cand=%s(%sB) PASS=%d' % (tc_s, tc_b, ac_s, ac_b, 1 if text_ok else 0))

q4_c, q4_a = val('trace_ctrl', 'Q4_ENG'), val('trace_cand', 'Q4_ENG')
trace_ok = (q4_c.isdigit() and int(q4_c) > 0 and q4_a.isdigit() and int(q4_a) > 0)
print('TRACE_Q4_ENG ctrl=%s cand=%s PASS=%d (both must engage Q4 strip at pp256)' % (q4_c, q4_a, 1 if trace_ok else 0))

pf_c, pf_a = val('ppl4_ctrl', 'PPL_FINAL'), val('ppl4_cand', 'PPL_FINAL')
ps_c, ps_a = val('ppl4_ctrl', 'PPL_CHUNKS_SHA'), val('ppl4_cand', 'PPL_CHUNKS_SHA')
pc_c, pc_a = val('ppl4_ctrl', 'PPL_CHUNK_COUNT'), val('ppl4_cand', 'PPL_CHUNK_COUNT')
ppl_ok = (pf_c != 'missing' and pf_c != '' and pf_c == pf_a and ps_c == ps_a
          and pc_c == '4' and pc_a == '4'
          and val('ppl4_ctrl', 'PPL_CHUNK_SEQ_OK') == 'yes' and val('ppl4_cand', 'PPL_CHUNK_SEQ_OK') == 'yes')
print('PPL4 final ctrl=%s cand=%s chunks=%s/%s sha_eq=%d PASS=%d' % (pf_c, pf_a, pc_c, pc_a, 1 if ps_c == ps_a else 0, 1 if ppl_ok else 0))

b_c, b_a = val('bat_ctrl', 'BAT_LINE'), val('bat_cand', 'BAT_LINE')
bm_c = re.search(r'(\d+)/(\d+) tests passed', b_c)
bm_a = re.search(r'(\d+)/(\d+) tests passed', b_a)
batt_ok = bool(bm_c and bm_a and bm_c.groups() == bm_a.groups() and bm_c.group(1) == bm_c.group(2))
print('BATTERY ctrl=[%s] cand=[%s] PASS=%d' % (b_c, b_a, 1 if batt_ok else 0))

verdict = (len(kvs) == 24 and len(bad) == 0 and perf_ok and tg_ok and text_ok and trace_ok and ppl_ok and batt_ok)
print('[Q4 FLAG VERDICT profile=%s] %s' % (profile, 'PASS' if verdict else 'FAIL'))
PY

REND=$(sshqn 'journalctl -k -b --no-pager | grep -c "Successfully finished resetting"' | tr -d '\r')
say "DONE mode=ab run_id=$RUN_ID resets=$R0->$REND"
if [ "$our" = 1 ]; then
    sshqn "if [ -f $LOCK/owner ] && [ \"\$(cat $LOCK/owner)\" = '$TOKEN' ]; then rm -rf $LOCK; fi"
    our=0
fi
say "LOCK_STATE $(sshqn "if [ -e $LOCK ]; then echo held; else echo free; fi" | tr -d '\r' | tail -1)"
exit 0
