#!/bin/bash
# h1493 product opt-in model A/B (Item 2 GGML_GAUDI_HOST_ACT_STAGE) launcher --
# Windows dev box, run from the builder root:
#   bash docker-gaudi/h1493_ab_launch.sh <optin|l10trace|flagless|scope|ppl|list|summary>
#
# Roles (each maps to a tree + env):
#   off   product tree build_gaudi_p3_prod, HOST_ACT_STAGE unset, Q8_KXN unset,
#         Q8_STRIP_STORE_PARTS unset
#   on    product tree build_gaudi_p3_prod, HOST_ACT_STAGE=1 via child env,
#         Q8_KXN unset, Q8_STRIP_STORE_PARTS unset
#   base  control tree build_gaudi_p3_ctrl (pinned @ e2f8eb0d36, libggml-gaudi.so
#         482169ebc874a847eccbb628a27046a2, test-backend-ops
#         28d021be9fad8e80cd7439b3dc9bad3a), all three unset
#
# Two isolated lanes on the card host (never ~/gaudi-device, never the default
# compose project):
#   prod: ~/gaudi-device-h1493prod / project gaudi-h1493prod (roles off, on)
#   ctrl: ~/gaudi-device-h1493ctrl / project gaudi-h1493ctrl (role base)
# docker-compose-run.yml mounts ../build_gaudi:/mnt/build_gaudi:rx and
# ../run_logs:/mnt/run_logs:w relative to <lane>/docker-gaudi, so the lane's
# build_gaudi/models/<GGUF> and run_logs/_card2b_assets/h1363_ppl_corpus.txt
# appear at /mnt/build_gaudi/models and /mnt/run_logs/_card2b_assets inside the
# container. Models are HARDLINKED (ln, same inode, zero extra disk) from
# /home/chraac/gaudi-device/build_gaudi/models/ and the corpus from
# /home/chraac/gaudi-device/run_logs/_card2b_assets/ before the first sync.
# Q4 basename verified from prior Q4 scripts: Qwen3.8-27B-q4.gguf.
#
# run_device.sh fetches <lane>/run_logs/gaudi/ into run_logs/gaudi/device/, so
# the arm's /mnt/run_logs/gaudi/h1493ab lands at run_logs/gaudi/device/h1493ab/.
# H1493_AB_TAG / H1493_AB_OUT are not compose allowlisted, so they travel in the
# container command: `-- env H1493_AB_TAG=... H1493_AB_OUT=... bash
# ./h1493_ab_arm.sh <role> <stage>` (no ';' or '|' in the command).
# GGML_GAUDI_HOST_ACT_STAGE is NOT needed in docker-compose-run.yml: the arm
# clears every inherited GGML_GAUDI_*/GAUDI_* and re-adds it only for role=on.
# Each run_device invocation is one arm (one container, <=2 27B loads: text
# runs two sequential llama-cli processes; bench/battery/ppl run one process).
# After every fetch the role's rows are snapshotted to arms_<role>.tsv so a
# later lane fetch never overwrites an earlier role; the summary unions
# (tag, model, test) across arms_off.tsv / arms_on.tsv / arms_base.tsv.
#
# Modes:
#   optin     decisive FIRST gate (ship-relevant, ~15-20 min):
#             1) 27B Q8 pp512 (off vs on) 3 interleaved ABBA pairs = 6
#                processes: off_r1 on_r1 on_r2 off_r2 off_r3 on_r3
#             2) greedy llama-cli text (prompt327 + prompt_short) off_r1,
#                on_r1, on_r2 (on twice = determinism); off/on/on2 must be
#                byte-identical after ANSI/[gaudi strip (non-empty guard).
#                On any diff: runs ppl off+on, prints
#                [H1493 TEXT DIFF — SUSPECT STALE L10 REPLAY / RACE], exits 9.
#             3) battery 808/808 on off and on (test-backend-ops MUL_MAT)
#   l10trace  27B Q8 -p 128 -n 0 -r 2 with GGML_GAUDI_OP_TRACE=1 on on;
#             reads atexit "L10 pass cache FINAL" hits/misses + [gaudi-op] CAST
#             / [gaudi-hostmap] / [gaudi-pass] counts; gates L10 hits > 0
#   flagless  base dev vs new tree, both defaults off (no-tax check) + base vs
#             on (candidate ON vs base dev): base_r1, off_r4, off_r5, base_r2
#             (reuses optin's on_r1..r3 and off_r1..r3 rows in the summary)
#   scope     27B Q4 pp512 (-p 512 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v, the
#             prior Q4 flag) off/on 2 ABBA pairs + 1B Q8_0 guards (pp32, tg16)
#             off and on
#   ppl       27B Q8 llama-perplexity -c 512 -b 512 --chunks 60 off and on
#   clean     remove the two lanes' remote run_logs/gaudi/h1493ab/ and the
#             local arms files (only place they are cleared)
#   list      print the plan
#   summary   re-print from local fetched files (no ssh, no lock)
#
# Lock: /tmp/gaudi_card.lock on the card host, acquired ONCE for the whole run
# (lock-absent check + card idle docker ps -q == 0 / ps -eo comm= free ->
# mkdir -> owner token -> post-mkdir re-check). Released on EXIT/INT/TERM only
# when the owner token matches. Every ssh is `ssh -n`. Page cache (lane
# models/ + run_logs/) is dropped via python3 posix_fadvise(DONTNEED) before
# every model stage. KMD reset count R0 (journalctl -k -b, expected 2) is read
# fresh under the lock and re-asserted after EVERY arm; any change aborts 4.
#
# Env: H1493_AB_HOST, H1493_AB_TREE_PROD, H1493_AB_TREE_CTRL,
#      H1493_AB_REMOTE_PROD, H1493_AB_REMOTE_CTRL, H1493_AB_PROJ_PROD,
#      H1493_AB_PROJ_CTRL, H1493_AB_MODELS_SRC, H1493_AB_CORPUS_SRC,
#      H1493_AB_LOCK_WAIT_S (120), H1493_AB_LOCK_POLL_S (10),
#      H1493_AB_TIMEOUT_S (2400), H1493_AB_PPL_TIMEOUT_S (3600).
#
# Exit codes: 0 ok, 1 failed, 2 usage, 3 card busy pre-mkdir, 4 reset count
# unreadable or changed, 5 lock race/busy post-mkdir or lock wait timeout,
# 6 hard fault, 7 summary/log missing, 8 gate FAIL, 9 TEXT_MISMATCH (or empty).
set -u
cd "$(dirname "$0")/.." || exit 1
ROOT="$(pwd)"
_script_dir="$ROOT/docker-gaudi"

MODE="${1:-optin}"
case "$MODE" in
    optin|l10trace|flagless|scope|ppl|clean|list|summary) ;;
    *) echo "usage: $0 <optin|l10trace|flagless|scope|ppl|clean|list|summary>" >&2; exit 2 ;;
esac

HOST="${H1493_AB_HOST:-chraac@192.168.1.115}"
TREE_PROD="${H1493_AB_TREE_PROD:-h:/code/cpp/ml/llama-cpp-qnn-builder/build_gaudi_p3_prod}"
TREE_CTRL="${H1493_AB_TREE_CTRL:-h:/code/cpp/ml/llama-cpp-qnn-builder/build_gaudi_p3_ctrl}"
REMOTE_PROD="${H1493_AB_REMOTE_PROD:-~/gaudi-device-h1493prod}"
REMOTE_CTRL="${H1493_AB_REMOTE_CTRL:-~/gaudi-device-h1493ctrl}"
PROJ_PROD="${H1493_AB_PROJ_PROD:-gaudi-h1493prod}"
PROJ_CTRL="${H1493_AB_PROJ_CTRL:-gaudi-h1493ctrl}"
MODELS_SRC="${H1493_AB_MODELS_SRC:-/home/chraac/gaudi-device/build_gaudi/models}"
CORPUS_SRC="${H1493_AB_CORPUS_SRC:-/home/chraac/gaudi-device/run_logs/_card2b_assets/h1363_ppl_corpus.txt}"
LOCK_WAIT_S="${H1493_AB_LOCK_WAIT_S:-120}"
LOCK_POLL_S="${H1493_AB_LOCK_POLL_S:-10}"
ARM_SRC="$_script_dir/h1493_ab_arm.sh"
OUT_LOCAL="run_logs/gaudi/device/h1493ab"
LOCK="/tmp/gaudi_card.lock"
MODELS=(Qwen3.8-27B-q8.gguf Qwen3.8-27B-q4.gguf meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf)
CORPUS_NAME="h1363_ppl_corpus.txt"
CTRL_REV_PREFIX="e2f8eb0d36"
CTRL_LIB_MD5="482169ebc874a847eccbb628a27046a2"
CTRL_TESTOPS_MD5="28d021be9fad8e80cd7439b3dc9bad3a"
FAULT_RE='tpc_hbw_rresp_err|PMMU|completion STALLED|not completed|Compute error|Segmentation fault|device fault|exceeds LUT cache|MOCK launcher|alloc failed'
DIFF_FLAG='[H1493 TEXT DIFF — SUSPECT STALE L10 REPLAY / RACE]'

if [ "$MODE" = list ]; then
    echo "optin   : pp512 27B Q8 3 ABBA pairs (6 procs off/on); text off,on,on2; battery off,on; summary"
    echo "l10trace: 27B Q8 pp128 OP_TRACE=1 on on; L10 FINAL hits/misses + trace counts"
    echo "flagless: pp512 base_r1, off_r4, off_r5, base_r2 (no-tax base-vs-off, candidate base-vs-on)"
    echo "scope   : pp512_q4 off/on 2 ABBA pairs; 1B pp32+tg16 off,on"
    echo "ppl     : perplexity 60x512 off,on"
    echo "clean   : remove remote <lane>/run_logs/gaudi/h1493ab and local arms files"
    exit 0
fi

mkdir -p "$OUT_LOCAL" || exit 1
LOG="$OUT_LOCAL/launch_${MODE}.log"
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }
sshqn() { ssh -n -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }
sum_val() { sed -n "s/^$2=//p" "$1" 2>/dev/null | head -1 | tr -d '\r'; }
ts_num() { case "$1" in ''|*[!0-9.]*|*.*.*) return 1 ;; *) return 0 ;; esac; }

# ------------------------------------------------------------ summary only
summarize() {
    local py="" c
    for c in python3 python; do
        if "$c" -c 'import sys; sys.exit(0 if sys.version_info[0] == 3 else 1)' >/dev/null 2>&1; then py="$c"; break; fi
    done
    [ -n "$py" ] || { echo "STOP: no python3/python for the summary" >&2; return 1; }
    if [ ! -d "$OUT_LOCAL" ]; then
        echo "STOP: missing $OUT_LOCAL" >&2
        return 1
    fi
    "$py" - "$OUT_LOCAL" <<'PY' | tee -a "$LOG"
import sys, os, glob, hashlib, collections
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
out = sys.argv[1]
FLAG = "[H1493 TEXT DIFF \u2014 SUSPECT STALE L10 REPLAY / RACE]"

def read_kv(path):
    d = {}
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.rstrip("\r\n")
                if "=" in line:
                    k, v = line.split("=", 1)
                    d[k] = v
    except OSError:
        pass
    return d

# ---- union of per-role snapshots (never overwritten across lane fetches)
files = []
for role in ("off", "on", "base"):
    p = os.path.join(out, "arms_%s.tsv" % role)
    if os.path.exists(p) and os.path.getsize(p) > 0:
        files.append(p)
if not files:
    p = os.path.join(out, "arms.tsv")
    if os.path.exists(p):
        files.append(p)
if not files:
    print("STOP: no arms_off.tsv/arms_on.tsv/arms_base.tsv under %s" % out)
    sys.exit(1)
rows = {}
for path in files:
    with open(path, encoding="utf-8", errors="replace") as f:
        hdr = f.readline().rstrip("\r\n").split("\t")
        for line in f:
            p = line.rstrip("\r\n").split("\t")
            if len(p) < len(hdr):
                continue
            r = dict(zip(hdr, p))
            rows[(r.get("tag", ""), r.get("model", ""), r.get("test", ""))] = r
print("SUMMARY arms_files=%s rowkeys=%d" % (",".join(os.path.basename(x) for x in files), len(rows)))

# ---- bench cells
BENCH_STAGES = {"pp512", "pp512_q4", "bench_1b"}
cells = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows.values():
    if r.get("stage", "") not in BENCH_STAGES:
        continue
    role = r.get("role", "")
    try:
        ts = float(r.get("ts", ""))
    except ValueError:
        continue
    if ts <= 0 or role not in ("off", "on", "base"):
        continue
    cells[(r.get("stage", "?"), r.get("model", "?"), r.get("test", "?"))][role].append(ts)
order = {"pp512": 0, "pp128": 1, "pp32": 2, "tg16": 3}
keys = sorted(cells.keys(), key=lambda k: (k[0], k[1], order.get(k[2], 9), k[2]))
widest_pct = -1.0
widest_where = ""
pp_cell = None
for stage, model, test in keys:
    v = cells[(stage, model, test)]
    offs = v.get("off", []); ons = v.get("on", []); bases = v.get("base", [])
    om = sum(offs) / len(offs) if offs else None
    nm = sum(ons) / len(ons) if ons else None
    bm = sum(bases) / len(bases) if bases else None
    delta_pct = (nm / om - 1.0) * 100.0 if (om and nm and om > 0) else None
    off_sp = ((max(offs) - min(offs)) / om * 100.0) if (om and om > 0 and len(offs) > 1) else 0.0
    on_sp = ((max(ons) - min(ons)) / nm * 100.0) if (nm and nm > 0 and len(ons) > 1) else 0.0
    spread_pct = max(off_sp, on_sp) if (om and nm) else 0.0
    margin_pct = (delta_pct - spread_pct) if delta_pct is not None else None
    print("CELL stage=%s model=%s test=%s off_mean=%s on_mean=%s delta_pct=%s widest_same_route_spread_pct=%.2f margin_over_spread_pct=%s off_spread_pct=%.2f on_spread_pct=%.2f off_runs=%d on_runs=%d base_mean=%s base_runs=%d" % (
        stage, model, test,
        ("%.2f" % om) if om else "missing",
        ("%.2f" % nm) if nm else "missing",
        ("%+.2f" % delta_pct) if delta_pct is not None else "missing",
        spread_pct,
        ("%+.2f" % margin_pct) if margin_pct is not None else "missing",
        off_sp, on_sp, len(offs), len(ons),
        ("%.2f" % bm) if bm else "missing", len(bases)))
    if om and bm and bm > 0:
        print("BASE_COMPARE stage=%s model=%s test=%s no_tax_off_vs_base_pct=%+.2f cand_on_vs_base_pct=%s (base=%.2f off=%.2f%s)" % (
            stage, model, test, (om / bm - 1.0) * 100.0,
            ("%+.2f" % ((nm / bm - 1.0) * 100.0)) if nm else "missing",
            bm, om, (" on=%.2f" % nm) if nm else ""))
    if om and nm:
        if spread_pct > widest_pct:
            widest_pct = spread_pct; widest_where = "%s/%s/%s" % (stage, model, test)
        if stage == "pp512" and model == "27bq8" and test == "pp512":
            pp_cell = {"off": om, "on": nm, "delta_pct": delta_pct, "spread_pct": spread_pct}
if widest_pct >= 0:
    print("SUMMARY widest_same_route_spread_pct=%.2f at=%s" % (widest_pct, widest_where))
else:
    print("SUMMARY no off/on bench cells found")

# ---- knob tokens actually observed (from the arms TSV rows)
per_rs = collections.defaultdict(collections.Counter)
for r in rows.values():
    per_rs[(r.get("role", ""), r.get("stage", ""))][
        (r.get("knob_host_act", ""), r.get("knob_q8_parts", ""),
         r.get("knob_q8kxn", ""), r.get("knob_batch", ""),
         r.get("knob_pass", ""))] += 1
for (role, stage) in sorted(per_rs.keys()):
    vals = per_rs[(role, stage)]
    if len(vals) == 1:
        t = list(vals.keys())[0]
        print("KNOBS role=%s stage=%s host_act=%s q8_parts=%s q8_kxn=%s batch=%s pass_cache=%s" % ((role, stage) + t))
    else:
        print("KNOBS role=%s stage=%s MIXED=%s" % (role, stage, dict(vals)))

# ---- greedy text comparison (non-empty guard before sha256)
TAGS = ["text_off_r1", "text_on_r1", "text_on_r2"]
PROMPTS = ["p327", "pshort"]
shas = {}; bytes_ = {}
text_all_ok = True
for t in TAGS:
    for p in PROMPTS:
        f = os.path.join(out, "%s_%s.txt" % (t, p))
        if not os.path.exists(f):
            print("TEXT_MISSING tag=%s prompt=%s path=%s" % (t, p, f))
            text_all_ok = False; continue
        data = open(f, "rb").read()
        if len(data) <= 0:
            print("TEXT_EMPTY tag=%s prompt=%s bytes=0" % (t, p))
            text_all_ok = False; continue
        h = hashlib.sha256(data).hexdigest()
        shas[(t, p)] = h; bytes_[(t, p)] = len(data)
        print("TEXT_SHA tag=%s prompt=%s sha256=%s bytes=%d" % (t, p, h, len(data)))
text_identical = 0
if not text_all_ok:
    print("TEXT_STATUS=MISSING_OR_EMPTY")
else:
    same = True
    for p in PROMPTS:
        a = shas[("text_off_r1", p)]; b = shas[("text_on_r1", p)]; c = shas[("text_on_r2", p)]
        if a == b and a == c:
            print("TEXT_SAME prompt=%s sha256=%s bytes_off/on/on2=%d/%d/%d" % (p, a, bytes_[("text_off_r1", p)], bytes_[("text_on_r1", p)], bytes_[("text_on_r2", p)]))
        else:
            same = False
            print("TEXT_DIFF prompt=%s sha_off=%s sha_on=%s sha_on2=%s" % (p, a, b, c))
    if same:
        text_identical = 1
        print("TEXT_IDENTICAL=1")
        print("TEXT_DETERMINISTIC_ON=1")
    else:
        print("TEXT_IDENTICAL=0")
        print(FLAG)

# ---- battery
def bat(role):
    d = read_kv(os.path.join(out, "battery_%s_r1.summary.txt" % role))
    return d, (d.get("BATTERY_LINE", "missing"), d.get("BATTERY_OK", "missing"))
(bo_d, (bo_line, bo_ok)), (bn_d, (bn_line, bn_ok)) = bat("off"), bat("on")
bo_good = (bo_d.get("BATTERY_OK") == "1")
bn_good = (bn_d.get("BATTERY_OK") == "1")
bat_same = (bo_d.get("BATTERY_PASSED") == bn_d.get("BATTERY_PASSED")
            and bo_d.get("BATTERY_TOTAL") == bn_d.get("BATTERY_TOTAL")
            and bo_d.get("BATTERY_FAIL_SHA") == bn_d.get("BATTERY_FAIL_SHA")
            and bo_d.get("BATTERY_TOTAL") not in ("", None, "missing"))
battery_ok = 1 if (bo_good and bn_good and bat_same) else 0
print("BATTERY_SAME_BETWEEN_ARMS=%d off_pass/total=%s/%s on_pass/total=%s/%s fail_sha_off=%s fail_sha_on=%s" % (
    1 if bat_same else 0, bo_d.get("BATTERY_PASSED"), bo_d.get("BATTERY_TOTAL"),
    bn_d.get("BATTERY_PASSED"), bn_d.get("BATTERY_TOTAL"),
    bo_d.get("BATTERY_FAIL_SHA"), bn_d.get("BATTERY_FAIL_SHA")))
print("BATTERY off=%s ok=%s on=%s ok=%s" % (bo_line, bo_ok, bn_line, bn_ok))
print("BATTERY_STATUS=%s" % ("PASS" if battery_ok else "FAIL_OR_MISSING"))

# ---- L10 trace (on)
l10 = read_kv(os.path.join(out, "l10trace_on_r1.summary.txt"))
l10_hits = l10.get("L10_HITS", "missing")
try:
    l10_hits_i = int(l10_hits)
except ValueError:
    l10_hits_i = -1
l10_ok = 1 if (l10_hits_i > 0 and l10.get("L10_OK", "0") == "1") else 0
print("L10 on hits=%s misses=%s hit_pct=%s stores=%s keys=%s cast_ops=%s hostmap=%s passes=%s d6=%s" % (
    l10_hits, l10.get("L10_MISSES", "missing"), l10.get("L10_HIT_PCT", "missing"),
    l10.get("L10_STORES", "missing"), l10.get("L10_KEYS", "missing"),
    l10.get("TRACE_CAST_OPS", "missing"), l10.get("TRACE_HOSTMAP", "missing"),
    l10.get("TRACE_PASSES", "missing"), l10.get("TRACE_D6", "missing")))
print("L10_FINAL_LINE=%s" % l10.get("L10_FINAL_LINE", "missing"))
print("L10_OK=%d" % l10_ok)

# ---- ppl (if present)
for role in ("off", "on"):
    p = os.path.join(out, "ppl_%s_r1.summary.txt" % role)
    if os.path.exists(p):
        d = read_kv(p)
        print("PPL role=%s final=%s chunks=%s seq_ok=%s line=%s" % (
            role, d.get("PPL_FINAL", "missing"), d.get("PPL_CHUNK_COUNT", "missing"),
            d.get("PPL_CHUNK_SEQ_OK", "missing"), d.get("PPL_FINAL_LINE", "missing")))

# ---- pre-registered bar
gain = pp_cell["delta_pct"] if pp_cell else None
margin = (gain - widest_pct) if (gain is not None and widest_pct >= 0) else None
optin_pass = 1 if (gain is not None and gain >= 4.0 and text_identical == 1 and l10_ok == 1 and battery_ok == 1) else 0
if gain is None:
    verdict = "HOLD_MISSING_PP512"
elif gain < 3.0 or gain <= 0.0:
    verdict = "CLOSE"
elif gain >= 4.0 and margin is not None and margin >= 0.0 and optin_pass == 1:
    verdict = "SHIP_CANDIDATE"
else:
    verdict = "HOLD"
print("BAR_GAIN_PCT=%s BAR_WIDEST_SPREAD_PCT=%.2f BAR_GAIN_OVER_SPREAD_PCT=%s BAR_TEXT_IDENTICAL=%d BAR_L10_OK=%d BAR_BATTERY_OK=%d BAR_OPTIN_PASS=%d BAR_VERDICT=%s" % (
    ("%+.2f" % gain) if gain is not None else "missing",
    widest_pct if widest_pct >= 0 else 0.0,
    ("%+.2f" % margin) if margin is not None else "missing",
    text_identical, l10_ok, battery_ok, optin_pass, verdict))
print("[H1493 BAR] optin_pass=%d gain=%s%% widest_spread=%.2f%% margin=%s%% text_identical=%d l10_hits=%s battery=%d verdict=%s" % (
    optin_pass, ("%+.2f" % gain) if gain is not None else "missing",
    widest_pct if widest_pct >= 0 else 0.0,
    ("%+.2f" % margin) if margin is not None else "missing",
    text_identical, l10_hits, battery_ok, verdict))
PY
}

if [ "$MODE" = summary ]; then
    summarize
    exit $?
fi

# ------------------------------------------------------------ local gates
[ -f "$ARM_SRC" ] || { echo "gate: missing arm script: $ARM_SRC" >&2; exit 1; }
TREE_PROD_ABS="$(cd "$TREE_PROD" 2>/dev/null && pwd)" || { echo "gate: prod tree missing: $TREE_PROD" >&2; exit 1; }
TREE_CTRL_ABS="$(cd "$TREE_CTRL" 2>/dev/null && pwd)" || { echo "gate: ctrl tree missing: $TREE_CTRL" >&2; exit 1; }
TREE_PROD_ABS="${TREE_PROD_ABS%/}"
TREE_CTRL_ABS="${TREE_CTRL_ABS%/}"
for t in "$TREE_PROD_ABS" "$TREE_CTRL_ABS"; do
    for f in llama-bench llama-cli llama-perplexity test-backend-ops libggml-gaudi.so libscal.so libhl_logger.so kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin; do
        [ -f "$t/$f" ] || { echo "gate: tree lacks $f: $t" >&2; exit 1; }
    done
done
# Control pins fixed by the spec (base = dev e2f8eb0d36, floor 32 un4+L2).
rev_ctrl="$(head -n 1 "$TREE_CTRL_ABS/build_rev.txt" 2>/dev/null | tr -d '\r\n ')"
case "$rev_ctrl" in
    ${CTRL_REV_PREFIX}*) ;;
    *) echo "gate: ctrl tree rev '$rev_ctrl' does not start with ${CTRL_REV_PREFIX}: $TREE_CTRL_ABS" >&2; exit 1 ;;
esac
md5_ctrl_lib="$(md5sum "$TREE_CTRL_ABS/libggml-gaudi.so" | awk '{print $1}' | tr -d '\r')"
md5_ctrl_ops="$(md5sum "$TREE_CTRL_ABS/test-backend-ops" | awk '{print $1}' | tr -d '\r')"
[ "$md5_ctrl_lib" = "$CTRL_LIB_MD5" ] || { echo "gate: ctrl libggml-gaudi.so md5=$md5_ctrl_lib != $CTRL_LIB_MD5" >&2; exit 1; }
[ "$md5_ctrl_ops" = "$CTRL_TESTOPS_MD5" ] || { echo "gate: ctrl test-backend-ops md5=$md5_ctrl_ops != $CTRL_TESTOPS_MD5" >&2; exit 1; }
say "TREES prod=$TREE_PROD_ABS rev=$(head -n 1 "$TREE_PROD_ABS/build_rev.txt" 2>/dev/null | tr -d '\r\n') lib_md5=$(md5sum "$TREE_PROD_ABS/libggml-gaudi.so" | awk '{print $1}' | tr -d '\r') ctrl=$TREE_CTRL_ABS rev=$rev_ctrl lib_md5=$md5_ctrl_lib ops_md5=$md5_ctrl_ops"

# Stage the arm into BOTH trees (LF only; run_device.sh syncs the tree, not
# docker-gaudi/). Re-copy only when the content differs so --sync-check's tree
# hash stays stable.
stage_arm() {
    local t dst cr
    for t in "$TREE_PROD_ABS" "$TREE_CTRL_ABS"; do
        dst="$t/h1493_ab_arm.sh"
        if ! cmp -s "$ARM_SRC" "$dst" 2>/dev/null; then
            cp "$ARM_SRC" "$dst" || { echo "gate: cannot stage arm into $t" >&2; return 1; }
            sed -i 's/\r$//' "$dst" 2>/dev/null || true
            chmod +x "$dst" 2>/dev/null || true
        fi
        cr=$(tr -cd '\r' < "$dst" | wc -c | tr -d ' ')
        [ "$cr" = 0 ] || { echo "gate: staged arm has $cr CR bytes: $dst" >&2; return 1; }
    done
    return 0
}
stage_arm || exit 1

# ------------------------------------------------------------ lock handling
TOKEN="h1493ab_$(hostname 2>/dev/null || echo box)_$$_$(date +%s)"
OUR_LOCK=0
lock_release() {
    [ "$OUR_LOCK" = 1 ] || return 0
    local cur
    cur="$(sshqn "cat $LOCK/owner 2>/dev/null" 2>/dev/null | tr -d '\r\n ')"
    if [ "$cur" = "$TOKEN" ]; then
        sshqn "rm -f $LOCK/owner && rmdir $LOCK" >/dev/null 2>&1
        say "lock released: $LOCK owner=$TOKEN"
    else
        say "lock NOT released: owner='${cur:-none}' ours='$TOKEN'"
    fi
    OUR_LOCK=0
    return 0
}
trap 'lock_release' EXIT
trap 'lock_release; exit 130' INT TERM

# 0 busy (prints why), 1 idle, 2 probe failed
card_busy() {
    local out docker_n procs
    out="$(sshqn "echo DOCKER=\$(docker ps -q 2>/dev/null | tr -d '\r' | grep -c . || true); echo PROCS=\$(ps -eo comm= 2>/dev/null | tr -d '\r' | grep -cE 'test-backend|llama-|gaudi-bringup' || true)" 2>/dev/null | tr -d '\r')"
    docker_n="$(printf '%s\n' "$out" | sed -n 's/^DOCKER=//p')"
    procs="$(printf '%s\n' "$out" | sed -n 's/^PROCS=//p')"
    if [ -z "$docker_n" ] || [ -z "$procs" ]; then
        echo "card probe failed: '$out'"
        return 2
    fi
    if [ "$docker_n" != 0 ] || [ "$procs" != 0 ]; then
        echo "card busy: containers=$docker_n procs=$procs"
        return 0
    fi
    return 1
}

lock_acquire() {
    local waited=0 r why cur brc b
    while :; do
        if sshqn "test -e $LOCK" 2>/dev/null; then
            r=HELD
        else
            why="$(card_busy)"; brc=$?
            case "$brc" in
                1) r=FREE ;;
                0) r="BUSY $why" ;;
                *) r=PROBE_FAIL ;;
            esac
        fi
        if [ "$r" = FREE ]; then
            if sshqn "mkdir $LOCK 2>/dev/null" 2>/dev/null; then
                OUR_LOCK=1
                if ! sshqn "printf '%s\n' '$TOKEN' > $LOCK/owner" 2>/dev/null; then
                    say "cannot write lock owner; releasing"
                    lock_release
                    return 5
                fi
                b="$(card_busy)"; brc=$?
                if [ "$brc" != 1 ]; then
                    say "post-mkdir re-check busy/failed (rc=$brc ${b:-}); releasing lock"
                    lock_release
                    return 5
                fi
                cur="$(sshqn "cat $LOCK/owner 2>/dev/null" 2>/dev/null | tr -d '\r\n ')"
                if [ "$cur" != "$TOKEN" ]; then
                    say "lock owner mismatch after mkdir ('${cur:-none}'); releasing"
                    lock_release
                    return 5
                fi
                say "lock acquired: $LOCK owner=$TOKEN"
                return 0
            fi
            r=RACE
        fi
        if [ "$waited" -ge "$LOCK_WAIT_S" ]; then
            say "STOP: lock acquire failed (${r}); waited ${waited}s, not stealing the card"
            return 5
        fi
        say "WAIT: ${r}; polling (waited ${waited}s, limit ${LOCK_WAIT_S}s)"
        sleep "$LOCK_POLL_S"
        waited=$((waited + LOCK_POLL_S))
    done
}

reset_count() {
    sshqn "journalctl -k -b --no-pager 2>/dev/null | tr -d '\r' | grep -c 'Successfully finished resetting' || true" 2>/dev/null | tr -d '\r\n '
}

# ------------------------------------------------------------ remote assets
REMOTE_PROD_ABS=""
REMOTE_CTRL_ABS=""
stage_assets() { # <prod|ctrl>: resolve lane remote dir, hardlink models + corpus
    local lane=$1 rdir abs m src
    if [ "$lane" = prod ]; then rdir="$REMOTE_PROD"; else rdir="$REMOTE_CTRL"; fi
    abs=$(sshqn "mkdir -p $rdir && cd $rdir && pwd" 2>/dev/null | tr -d '\r' | tail -1)
    [ -n "$abs" ] || { say "STOP: cannot resolve remote dir '$rdir'"; return 1; }
    if [ "$lane" = prod ]; then REMOTE_PROD_ABS="$abs"; else REMOTE_CTRL_ABS="$abs"; fi
    sshqn "mkdir -p '$abs/build_gaudi/models' '$abs/run_logs/_card2b_assets' '$abs/run_logs/gaudi/h1493ab'" >/dev/null 2>&1 \
        || { say "STOP: cannot create lane dirs in $abs"; return 1; }
    for m in "${MODELS[@]}"; do
        if ! sshqn "test -e '$abs/build_gaudi/models/$m'" 2>/dev/null; then
            sshqn "ln '$MODELS_SRC/$m' '$abs/build_gaudi/models/$m' 2>/dev/null || cp --reflink=auto '$MODELS_SRC/$m' '$abs/build_gaudi/models/$m'" \
                || { say "STOP: model staging failed lane=$lane $m (src=$MODELS_SRC)"; return 1; }
        fi
        sshqn "test -e '$abs/build_gaudi/models/$m'" 2>/dev/null \
            || { say "STOP: model missing after staging lane=$lane $m"; return 1; }
        say "MODEL lane=$lane $m $(sshqn "ls -la '$abs/build_gaudi/models/$m'" 2>/dev/null | tr -d '\r' | tail -1)"
    done
    if ! sshqn "test -e '$abs/run_logs/_card2b_assets/$CORPUS_NAME'" 2>/dev/null; then
        sshqn "ln '$CORPUS_SRC' '$abs/run_logs/_card2b_assets/$CORPUS_NAME' 2>/dev/null || cp --reflink=auto '$CORPUS_SRC' '$abs/run_logs/_card2b_assets/$CORPUS_NAME'" \
            || { say "STOP: corpus staging failed lane=$lane (src=$CORPUS_SRC)"; return 1; }
    fi
    sshqn "test -e '$abs/run_logs/_card2b_assets/$CORPUS_NAME'" 2>/dev/null \
        || { say "STOP: corpus missing after staging lane=$lane"; return 1; }
    say "CORPUS lane=$lane $CORPUS_NAME $(sshqn "ls -la '$abs/run_logs/_card2b_assets/$CORPUS_NAME'" 2>/dev/null | tr -d '\r' | tail -1)"
    return 0
}

# Drop page cache ONLY over this lane's models/ and run_logs/ (h1477u4_launch
# pattern; root restricted; the hardlinked GGUF is what matters).
drop_page_cache() { # <role>
    local abs
    case "$1" in
        base) abs="$REMOTE_CTRL_ABS" ;;
        *) abs="$REMOTE_PROD_ABS" ;;
    esac
    [ -n "$abs" ] || return 1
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
                pass' '$abs/build_gaudi/models' '$abs/run_logs'" 2>/dev/null
}

# ------------------------------------------------------------ run plumbing
run_arm() { # <role> <stage> <tag> [timeout_s]
    local role=$1 stage=$2 tag=$3 to=${4:-}
    local tree rdir proj clog rc=0
    [ -n "$to" ] || to="${H1493_AB_TIMEOUT_S:-2400}"
    case "$role" in
        base) tree="$TREE_CTRL_ABS"; rdir="$REMOTE_CTRL"; proj="$PROJ_CTRL" ;;
        *)    tree="$TREE_PROD_ABS"; rdir="$REMOTE_PROD"; proj="$PROJ_PROD" ;;
    esac
    clog="$OUT_LOCAL/${tag}.run_device.log"
    say "RUN_DEVICE stage=$stage role=$role tag=$tag tree=$tree remote=$rdir project=$proj"
    timeout "$to" bash "$_script_dir/run_device.sh" --host "$HOST" \
        --remote-dir "$rdir" --build-dir "$tree" \
        --env "COMPOSE_PROJECT_NAME=$proj" \
        --sync-check \
        -- env "H1493_AB_TAG=$tag" "H1493_AB_OUT=/mnt/run_logs/gaudi/h1493ab" \
        bash ./h1493_ab_arm.sh "$role" "$stage" \
        > "$clog" 2>&1 || rc=$?
    return "$rc"
}

run_stage() { # <role> <stage> <tag> [timeout_s]
    local role=$1 stage=$2 tag=$3 to=${4:-}
    local sum="$OUT_LOCAL/${tag}.summary.txt" rc=0 rc_arm r1 kha kqp kq8 kb kt kpass fault why lf n local_fault=0
    case "$stage" in
        pp512|pp512_q4|text|bench_1b|ppl|l10trace)
            drop_page_cache "$role" || say "WARN: page-cache drop failed role=$role" ;;
    esac
    say "ARM_START stage=$stage role=$role tag=$tag resets_before=$R0"
    run_arm "$role" "$stage" "$tag" "$to" || rc=$?
    # Per-role snapshot (rows filtered by the role column) so a later lane
    # fetch overwriting local arms.tsv never loses a prior role's history.
    if [ -f "$OUT_LOCAL/arms.tsv" ]; then
        awk -F'\t' -v r="$role" 'NR==1 { print; next } $2 == r { print }' "$OUT_LOCAL/arms.tsv" > "$OUT_LOCAL/arms_${role}.tsv.tmp" \
            && mv -f "$OUT_LOCAL/arms_${role}.tsv.tmp" "$OUT_LOCAL/arms_${role}.tsv"
    fi
    # ---- reset count asserted fresh after EVERY stage; abort on any change
    r1="$(reset_count)"
    case "$r1" in
        ''|*[!0-9]*) say "STOP: reset count unavailable after $tag (R0=$R0 R1='$r1')"; exit 4 ;;
    esac
    if [ "$r1" != "$R0" ]; then
        say "STOP: reset count changed at $tag ($R0 -> $r1)"
        exit 4
    fi
    if [ ! -s "$sum" ]; then
        say "STOP: arm summary missing/empty: $sum (run_device rc=$rc)"
        exit 7
    fi
    rc_arm="$(sum_val "$sum" ARM_RC)"
    kha="$(sum_val "$sum" KNOB_HOST_ACT_STAGE)"
    kqp="$(sum_val "$sum" KNOB_Q8_STRIP_STORE_PARTS)"
    kq8="$(sum_val "$sum" KNOB_Q8KXN)"
    kb="$(sum_val "$sum" KNOB_BATCH)"
    kt="$(sum_val "$sum" KNOB_TIMING)"
    kpass="$(sum_val "$sum" KNOB_PASS_CACHE)"
    fault="$(sum_val "$sum" FAULT_LINES)"
    # ---- local fault scan of the fetched raw logs (never the launch/console)
    for lf in "$OUT_LOCAL/${tag}".*.log "$OUT_LOCAL/${tag}.log"; do
        [ -f "$lf" ] || continue
        case "$lf" in *.run_device.log) continue ;; esac
        n=$(grep -acE "$FAULT_RE" "$lf" 2>/dev/null || true); n=$(printf '%s' "${n:-0}" | tr -d '\r')
        local_fault=$(( local_fault + ${n:-0} ))
    done
    why=""
    local bat_bok bat_kbo
    bat_bok="$(sum_val "$sum" BATTERY_OK)"; bat_kbo="$(sum_val "$sum" BATTERY_KNOWN_BASELINE_ONLY)"
    if [ "$stage" = battery ] && [ "$bat_bok" = 1 ] && [ "$bat_kbo" = 1 ] && [ "$rc" = 1 ] && [ "$rc_arm" = 1 ]; then
        say "BATTERY_BASELINE_ONLY tag=$tag raw_arm_rc=$rc_arm raw_run_device_rc=$rc (sole failure = pre-existing mxfp4 n=1 case)"
        rc=0; rc_arm=0
    fi
    [ "$rc" = 0 ] || why="$why run_device_rc=$rc"
    [ "$rc_arm" = 0 ] || why="$why arm_rc=${rc_arm:-missing}"
    case "$role" in
        on) [ "$kha" = 1 ] || why="$why knob_host_act=${kha:-missing}" ;;
        base) case "$kha" in "(unset)"|"(absent)") ;; *) why="$why knob_host_act=${kha:-missing}" ;; esac ;;
        *) [ "$kha" = "(unset)" ] || why="$why knob_host_act=${kha:-missing}" ;;
    esac
    if [ "$role" = base ]; then
        case "$kqp" in "(unset)"|"(absent)") ;; *) why="$why knob_q8_parts=${kqp:-missing}" ;; esac
    else
        [ "$kqp" = "(unset)" ] || why="$why knob_q8_parts=${kqp:-missing}"
    fi
    [ "$kq8" = "(unset)" ] || why="$why knob_q8kxn=${kq8:-missing}"
    [ "$kb" = 1 ] || why="$why knob_batch=${kb:-missing}"
    [ "$kt" = 1 ] || why="$why knob_timing=${kt:-missing}"
    case "$kpass" in "(unset)"|1) ;; *) why="$why knob_pass_cache=${kpass:-missing}" ;; esac
    [ "${fault:-x}" = 0 ] || why="$why arm_fault_lines=${fault:-missing}"
    [ "$local_fault" = 0 ] || why="$why local_fault_lines=$local_fault"
    if [ -n "$why" ]; then
        say "GATE $tag FAIL:$why"
        local fmsg=""
        for lf in "$OUT_LOCAL/${tag}".*.log "$OUT_LOCAL/${tag}.log"; do
            [ -f "$lf" ] || continue
            case "$lf" in *.run_device.log) continue ;; esac
            if fmsg=$(grep -aE "$FAULT_RE" "$lf" 2>/dev/null | head -1 | tr -d '\r' | cut -c1-200) && [ -n "$fmsg" ]; then break; fi
            fmsg=""
        done
        if [ -n "$fmsg" ]; then say "FAULT_HIT tag=$tag sample: $fmsg"; exit 6; fi
        case "${fault:-0}" in
            ''|*[!0-9]*) ;;
            *) [ "$fault" != 0 ] && exit 6 ;;
        esac
        [ "$local_fault" != 0 ] && exit 6
        if [ "$rc" != 0 ]; then exit "$rc"; fi
        exit 8
    fi
    # ---- stage-specific gates
    case "$stage" in
        pp512|pp512_q4)
            local ts; ts="$(sum_val "$sum" RESULT_TS)"
            if ! ts_num "$ts" || ! awk -v t="$ts" 'BEGIN{exit !(t>0)}'; then
                say "GATE $tag FAIL: RESULT_TS='${ts:-missing}'"; exit 8
            fi ;;
        bench_1b)
            local nres; nres=$(grep -ac '^RESULT sub=' "$sum" 2>/dev/null || true); nres=$(printf '%s' "${nres:-0}" | tr -d '\r')
            if [ "$nres" != 2 ]; then say "GATE $tag FAIL: bench_1b RESULT lines $nres != 2"; exit 8; fi
            if grep -q '^RESULT sub=.* ts=-' "$sum" 2>/dev/null; then say "GATE $tag FAIL: bench_1b empty ts"; exit 8; fi ;;
        text)
            local tok; tok="$(sum_val "$sum" TEXT_OK)"
            [ "$tok" = 1 ] || { say "GATE $tag FAIL: TEXT_OK=${tok:-missing}"; exit 8; } ;;
        battery)
            local bok; bok="$(sum_val "$sum" BATTERY_OK)"
            [ "$bok" = 1 ] || { say "GATE $tag FAIL: BATTERY_OK=${bok:-missing}"; exit 8; } ;;
        ppl)
            local pv pc; pv="$(sum_val "$sum" PPL_FINAL)"; pc="$(sum_val "$sum" PPL_CHUNK_COUNT)"
            case "$pv" in ''|missing|*[!0-9.]*) say "GATE $tag FAIL: PPL_FINAL='${pv:-missing}'"; exit 8 ;; esac
            [ "$pc" = 60 ] || { say "GATE $tag FAIL: PPL_CHUNK_COUNT='${pc:-missing}' != 60"; exit 8; } ;;
        l10trace)
            local lh lo; lh="$(sum_val "$sum" L10_HITS)"; lo="$(sum_val "$sum" L10_OK)"
            case "$lh" in ''|*[!0-9]*) say "GATE $tag FAIL: L10_HITS='${lh:-missing}'"; exit 8 ;; esac
            if [ "$lh" -le 0 ] || [ "$lo" != 1 ]; then say "GATE $tag FAIL: L10_HITS=$lh L10_OK=${lo:-missing} (want >0)"; exit 8; fi ;;
    esac
    say "ARM_END stage=$stage role=$role tag=$tag rc=$rc_arm resets=$R0->$r1 ok"
    return 0
}

# ------------------------------------------------------------ text compare
text_compare() {
    local tags=(text_off_r1 text_on_r1 text_on_r2) prompts=(p327 pshort)
    local t p f b s ok=1 diff=0
    local -A SHA BYTES
    for t in "${tags[@]}"; do
        for p in "${prompts[@]}"; do
            f="$OUT_LOCAL/${t}_${p}.txt"
            if [ ! -f "$f" ]; then say "TEXT_MISSING $f"; ok=0; continue; fi
            b=$(wc -c < "$f" | tr -d ' ')
            if [ "${b:-0}" -le 0 ]; then say "TEXT_EMPTY $f"; ok=0; continue; fi
            s=$(sha256sum "$f" | awk '{print $1}')
            SHA["${t}:${p}"]="$s"; BYTES["${t}:${p}"]="${b:-0}"
            say "TEXT_SHA tag=$t prompt=$p sha256=$s bytes=${b:-0}"
        done
    done
    if [ "$ok" != 1 ]; then
        say "STOP: greedy text missing/empty (non-empty guard; not compared)"
        return 9
    fi
    for p in "${prompts[@]}"; do
        if [ "${SHA["text_off_r1:$p"]}" = "${SHA["text_on_r1:$p"]}" ] \
           && [ "${SHA["text_off_r1:$p"]}" = "${SHA["text_on_r2:$p"]}" ]; then
            say "TEXT_SAME prompt=$p sha256=${SHA["text_off_r1:$p"]} bytes_off/on/on2=${BYTES["text_off_r1:$p"]}/${BYTES["text_on_r1:$p"]}/${BYTES["text_on_r2:$p"]}"
        else
            diff=1
            say "TEXT_DIFF prompt=$p off=${SHA["text_off_r1:$p"]} on=${SHA["text_on_r1:$p"]} on2=${SHA["text_on_r2:$p"]}"
        fi
    done
    if [ "$diff" = 0 ]; then
        say "TEXT_IDENTICAL=1 prompt327 prompt_short off==on==on2 (on deterministic across processes)"
        return 0
    fi
    say "$DIFF_FLAG"
    say "TEXT_IDENTICAL=0"
    return 1
}

run_ppl_pair() {
    run_stage off ppl ppl_off_r1 "${H1493_AB_PPL_TIMEOUT_S:-3600}"
    run_stage on  ppl ppl_on_r1  "${H1493_AB_PPL_TIMEOUT_S:-3600}"
    say "PPL_FINAL off=$(sum_val "$OUT_LOCAL/ppl_off_r1.summary.txt" PPL_FINAL) chunks=$(sum_val "$OUT_LOCAL/ppl_off_r1.summary.txt" PPL_CHUNK_COUNT) line=$(sum_val "$OUT_LOCAL/ppl_off_r1.summary.txt" PPL_FINAL_LINE)"
    say "PPL_FINAL on=$(sum_val "$OUT_LOCAL/ppl_on_r1.summary.txt" PPL_FINAL) chunks=$(sum_val "$OUT_LOCAL/ppl_on_r1.summary.txt" PPL_CHUNK_COUNT) line=$(sum_val "$OUT_LOCAL/ppl_on_r1.summary.txt" PPL_FINAL_LINE)"
}

# ------------------------------------------------------------ clean
do_clean() {
    local lane abs
    for lane in prod ctrl; do
        if [ "$lane" = prod ]; then abs="$REMOTE_PROD_ABS"; else abs="$REMOTE_CTRL_ABS"; fi
        sshqn "rm -rf '$abs/run_logs/gaudi/h1493ab' && mkdir -p '$abs/run_logs/gaudi/h1493ab'" >/dev/null 2>&1 \
            || { say "STOP: clean failed lane=$lane ($abs)"; return 1; }
        say "CLEAN lane=$lane removed $abs/run_logs/gaudi/h1493ab"
    done
    rm -f "$OUT_LOCAL/arms.tsv" "$OUT_LOCAL"/arms_*.tsv
    say "CLEAN local removed $OUT_LOCAL/arms.tsv $OUT_LOCAL/arms_*.tsv"
    return 0
}

# ------------------------------------------------------------ main
say "START mode=$MODE host=$HOST prod=$TREE_PROD_ABS@$PROJ_PROD ctrl=$TREE_CTRL_ABS@$PROJ_CTRL"
lock_acquire || exit 5
R0="$(reset_count)"
case "$R0" in
    ''|*[!0-9]*) say "STOP: cannot read reset count R0='$R0'"; exit 4 ;;
esac
say "RESETS R0=$R0 (logged only; expected 2)"
stage_assets prod || exit 1
stage_assets ctrl || exit 1

case "$MODE" in
    clean)
        do_clean || exit 1
        say "DONE mode=clean"
        lock_release
        exit 0 ;;

    optin)
        run_stage off pp512 pp512_off_r1
        run_stage on  pp512 pp512_on_r1
        run_stage on  pp512 pp512_on_r2
        run_stage off pp512 pp512_off_r2
        run_stage off pp512 pp512_off_r3
        run_stage on  pp512 pp512_on_r3
        run_stage off text text_off_r1
        run_stage on  text text_on_r1
        run_stage on  text text_on_r2
        text_compare; trc=$?
        if [ "$trc" = 9 ]; then
            say "STOP: greedy text missing/empty; optin aborted"
            exit 9
        fi
        if [ "$trc" != 0 ]; then
            say "TEXT_MISMATCH: running ppl on off and on before flagging"
            run_ppl_pair
            say "$DIFF_FLAG"
            say "STOP: opt-in text mismatch; see PPL_FINAL above and L10/L10-trace"
            exit 9
        fi
        run_stage off battery battery_off_r1
        run_stage on  battery battery_on_r1
        # L10 mini-stage rides at the end of optin so the opt-in gate is
        # self-contained (L10 hits > 0 is part of the pre-registered bar).
        run_stage on  l10trace l10trace_on_r1
        summarize ;;

    l10trace)
        run_stage on l10trace l10trace_on_r1
        say "L10TRACE on: $(grep -a '^L10_\|^TRACE_' "$OUT_LOCAL/l10trace_on_r1.summary.txt" 2>/dev/null | tr '\n' ' ')"
        summarize ;;

    flagless)
        run_stage base pp512 pp512_base_r1
        run_stage off  pp512 pp512_off_r4
        run_stage off  pp512 pp512_off_r5
        run_stage base pp512 pp512_base_r2
        summarize ;;

    scope)
        run_stage off pp512_q4 pp512_q4_off_r1
        run_stage on  pp512_q4 pp512_q4_on_r1
        run_stage on  pp512_q4 pp512_q4_on_r2
        run_stage off pp512_q4 pp512_q4_off_r2
        run_stage off bench_1b 1b_off_r1
        run_stage on  bench_1b 1b_on_r1
        summarize ;;

    ppl)
        run_ppl_pair
        summarize ;;
esac

REND="$(reset_count)"
case "$REND" in
    ''|*[!0-9]*) say "STOP: cannot read reset count REND='$REND'"; exit 4 ;;
esac
if [ "$REND" != "$R0" ]; then
    say "STOP: reset count changed ($R0 -> $REND)"
    exit 4
fi
say "DONE mode=$MODE resets=$R0->$REND"
lock_release
say "LOCK_STATE $(sshqn 'if [ -e /tmp/gaudi_card.lock ]; then echo held; else echo free; fi' 2>/dev/null | tr -d '\r' | tail -1)"
exit 0
