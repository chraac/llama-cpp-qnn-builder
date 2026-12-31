#!/bin/bash
# Flagless Q8_STRIP_STORE_PARTS default 1 (build_gaudi_p3_sp1flag) vs default 8
# (build_gaudi_p3_sp8flag) A/B: knob UNSET via env -u on BOTH arms.
set -u
MODE="${1:-ab}"
[ "$MODE" = ab ] || { echo "usage: $0 ab" >&2; exit 2; }
LOCK=/tmp/gaudi_card.lock
HOST=chraac@192.168.1.115
ROOT=/h/code/cpp/ml/llama-cpp-qnn-builder
TOKEN="h1492flag_$$_$(date +%s)"
our=0
rel() { if [ "$our" = 1 ]; then ssh -o BatchMode=yes "$HOST" "if [ -f $LOCK/owner ] && [ \"\$(cat $LOCK/owner)\" = '$TOKEN' ]; then rm -rf $LOCK; fi" >/dev/null 2>&1; fi }
trap rel EXIT INT TERM
say() { echo "[$(date -u +%FT%TZ)] $*"; }
sshqn() { ssh -o BatchMode=yes -o ConnectTimeout=10 "$HOST" "$@"; }

# Verify local trees exist and stage arm script into both build dirs.
cp "$ROOT/docker-gaudi/h1492_flag_arm.sh" "$ROOT/build_gaudi_p3_sp1flag/h1492_flag_arm.sh" || exit 1
cp "$ROOT/docker-gaudi/h1492_flag_arm.sh" "$ROOT/build_gaudi_p3_sp8flag/h1492_flag_arm.sh" || exit 1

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
say "RESETS R0=$R0"

stage_assets() { # role -> sets ABS_R
    local rdir="~/gaudi-device-p3sp${1}flag"
    ABS_R=$(sshqn "mkdir -p $rdir && cd $rdir && pwd" 2>/dev/null | tr -d '\r' | tail -1)
    [ -n "$ABS_R" ] || { say "STOP cannot resolve remote dir for $1"; exit 1; }
    sshqn "mkdir -p '$ABS_R/build_gaudi/models' '$ABS_R/run_logs/gaudi/h1492flag'" >/dev/null 2>&1 || exit 1
    local m="Qwen3.8-27B-q8.gguf" src="/home/chraac/gaudi-device/build_gaudi/models/Qwen3.8-27B-q8.gguf"
    if ! sshqn "test -e '$ABS_R/build_gaudi/models/$m'" 2>/dev/null; then
        sshqn "ln '$src' '$ABS_R/build_gaudi/models/$m' 2>/dev/null || cp --reflink=auto '$src' '$ABS_R/build_gaudi/models/$m'" || { say "STOP model stage failed $1"; exit 1; }
    fi
    say "MODEL role=$1 $(sshqn "ls -la '$ABS_R/build_gaudi/models/$m'" 2>/dev/null | tr -d '\r' | tail -1)"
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
    local role=$1 tag=$2 kind=$3 tree rdir proj rabs abs_remote
    if [ "$role" = ctrl ]; then
        tree="$ROOT/build_gaudi_p3_sp1flag"; rdir='~/gaudi-device-p3sp1flag'; proj=gaudi-p3sp1flag
    else
        tree="$ROOT/build_gaudi_p3_sp8flag"; rdir='~/gaudi-device-p3sp8flag'; proj=gaudi-p3sp8flag
    fi
    abs_remote=$(sshqn "mkdir -p $rdir && cd $rdir && pwd" 2>/dev/null | tr -d '\r' | tail -1)
    drop_pc "$abs_remote"
    say "RUN tag=$tag role=$role kind=$kind tree=$tree"
    ./docker-gaudi/run_device.sh --host "$HOST" --build-dir "$tree" \
        --remote-dir "$rdir" --env COMPOSE_PROJECT_NAME=$proj --sync-check -- \
        env H1492_FLAG_TAG="$tag" H1492_FLAG_KIND="$kind" bash ./h1492_flag_arm.sh
    local rrc=$?
    local sum="$ROOT/run_logs/gaudi/device/h1492flag/${tag}.summary.txt"
    if [ ! -s "$sum" ]; then say "MISSING_SUM tag=$tag rrc=$rrc"; return 1; fi
    local kv rc sp q8 ba fl mock hl sha nb
    kv=$(tr -d '\r' < "$sum")
    rc=$(printf '%s\n' "$kv" | grep '^ARM_RC=' | cut -d= -f2)
    sp=$(printf '%s\n' "$kv" | grep '^KNOB_SP=' | cut -d= -f2-)
    q8=$(printf '%s\n' "$kv" | grep '^KNOB_Q8KXN=' | cut -d= -f2-)
    ba=$(printf '%s\n' "$kv" | grep '^KNOB_BATCH=' | cut -d= -f2-)
    fl=$(printf '%s\n' "$kv" | grep '^FAULT_LINES=' | cut -d= -f2)
    mock=$(printf '%s\n' "$kv" | grep '^MOCK_LINES=' | cut -d= -f2)
    hl=$(printf '%s\n' "$kv" | grep '^HL225_LINES=' | cut -d= -f2)
    sha=$(printf '%s\n' "$kv" | grep '^TEXT_SHA=' | cut -d= -f2)
    nb=$(printf '%s\n' "$kv" | grep '^TEXT_BYTES=' | cut -d= -f2)
    say "ARM_DONE tag=$tag rrc=$rrc rc=$rc sp=$sp q8=$q8 batch=$ba fault=$fl mock=$mock hl225=$hl sha=${sha:-} bytes=${nb:-}"
    local R
    R=$(sshqn 'journalctl -k -b --no-pager | grep -c "Successfully finished resetting"' | tr -d '\r')
    if [ "$R" != "$R0" ]; then say "STOP reset changed $R0 -> $R"; exit 4; fi
    if [ "$rc" != 0 ] || [ "$sp" != "(unset)" ] || [ "$q8" != "(unset)" ] || [ "$ba" != 1 ] || [ "$fl" != 0 ] || [ "$mock" != 0 ] || [ "${hl:-0}" -le 0 ]; then
        say "ARM_GATE_FAIL tag=$tag (continuing to collect data)"
    fi
    return 0
}

cd "$ROOT" || exit 1
stage_assets ctrl
stage_assets cand

run_arm ctrl pp_ctrl_r1 pp || exit 1
run_arm cand pp_cand_r1 pp || exit 1
run_arm cand pp_cand_r2 pp || exit 1
run_arm ctrl pp_ctrl_r2 pp || exit 1
run_arm ctrl pp_ctrl_r3 pp || exit 1
run_arm cand pp_cand_r3 pp || exit 1

run_arm ctrl tg64_ctrl_r1 tg64 || exit 1
run_arm cand tg64_cand_r1 tg64 || exit 1
run_arm cand tg64_cand_r2 tg64 || exit 1
run_arm ctrl tg64_ctrl_r2 tg64 || exit 1

run_arm ctrl text_ctrl text || exit 1
run_arm cand text_cand text || exit 1

py="$(command -v python || command -v python3)"
"$py" - "$ROOT/run_logs/gaudi/device/h1492flag" <<'PY'
import os, re, sys
out = sys.argv[1]
cells = {'pp128': ([], []), 'pp256': ([], []), 'pp512': ([], []), 'tg64': ([], [])}
bad_knob = 0
for fn in sorted(os.listdir(out)):
    if not fn.endswith('.summary.txt'):
        continue
    p = os.path.join(out, fn)
    txt = open(p, encoding='utf-8', errors='replace').read()
    if 'KNOB_SP=(unset)' not in txt:
        bad_knob += 1
    tag = dict(l.split('=', 1) for l in txt.splitlines() if '=' in l).get('TAG', '')
    role = 'ctrl' if '_ctrl' in tag or tag.startswith('text_ctrl') else 'cand'
    for m in re.finditer(r'\|\s*(pp128|pp256|pp512|tg64)\s*\|\s*([\d.]+)\s*±\s*([\d.]+)\s*\|', txt):
        cells[m.group(1)][0 if role == 'ctrl' else 1].append(float(m.group(2)))
# de-dup if dir has older files from prior runs: tags here are unique per launch
widest = 0.0
for k in ('pp128', 'pp256', 'pp512', 'tg64'):
    c, a = cells[k]
    if not c or not a:
        print('CELL %s MISSING ctrl=%s cand=%s' % (k, c, a)); continue
    cm, am = sum(c)/len(c), sum(a)/len(a)
    cs = 100.0*(max(c)-min(c))/cm if len(c) > 1 else 0.0
    as_ = 100.0*(max(a)-min(a))/am if len(a) > 1 else 0.0
    w = max(cs, as_)
    widest = max(widest, w)
    print('CELL %s ctrl_runs=%s cand_runs=%s ctrl_mean=%.3f cand_mean=%.3f delta_pct=%+.2f ctrl_sp=%.2f%% cand_sp=%.2f%%' % (k, c, a, cm, am, (am/cm-1)*100, cs, as_))
sc = open(os.path.join(out, 'text_ctrl.summary.txt')).read() if os.path.exists(os.path.join(out, 'text_ctrl.summary.txt')) else ''
sa = open(os.path.join(out, 'text_cand.summary.txt')).read() if os.path.exists(os.path.join(out, 'text_cand.summary.txt')) else ''
def field(t, k):
    m = re.search(r'^%s=(.*)$' % k, t, re.M)
    return m.group(1).strip() if m else 'missing'
scsha, sash = field(sc, 'TEXT_SHA'), field(sa, 'TEXT_SHA')
scnb, sanb = field(sc, 'TEXT_BYTES'), field(sa, 'TEXT_BYTES')
text_ok = (scsha == sash and scnb == sanb and int(scnb) > 0 and scsha == 'bba18d9daf393ddd34d725575b9d8965e06e11b831a8b8c0aa9a1bb07d75985d')
print('TEXT ctrl_sha=%s(%sB) cand_sha=%s(%sB) match=%d' % (scsha, scnb, sash, sanb, 1 if text_ok else 0))
print('KNOB_UNSET_ALL_ARMS=%d bad_files=%d' % (1 if bad_knob == 0 else 0, bad_knob))
PY

REND=$(sshqn 'journalctl -k -b --no-pager | grep -c "Successfully finished resetting"' | tr -d '\r')
say "DONE mode=ab resets=$R0->$REND"
if [ "$our" = 1 ]; then
    sshqn "if [ -f $LOCK/owner ] && [ \"\$(cat $LOCK/owner)\" = '$TOKEN' ]; then rm -rf $LOCK; fi"
    our=0
fi
say "LOCK_STATE $(sshqn "if [ -e $LOCK ]; then echo held; else echo free; fi" | tr -d '\r' | tail -1)"
exit 0
