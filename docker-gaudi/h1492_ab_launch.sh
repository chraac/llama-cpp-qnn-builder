#!/bin/bash
# h1492 Phase 3 Item 1 opt-in A/B launcher -- Windows dev box, run from the
# builder root:
#   bash docker-gaudi/h1492_ab_launch.sh [trace|optin|full|ppl|summary|list|clean]
#
# Product opt-in A/B of GGML_GAUDI_Q8_STRIP_STORE_PARTS (8) and the u4 cast
# body (GGML_GAUDI_CAST_BODY=unroll) on the Gaudi card, through
# docker-gaudi/run_device.sh into FOUR isolated remote lanes / compose
# projects (never ~/gaudi-device, never the default project). Role -> tree:
#   off    build_gaudi_p3_prod (product lane, all new knobs UNSET)
#   sp8    build_gaudi_p3_prod (GGML_GAUDI_Q8_STRIP_STORE_PARTS=8)
#   sp8u4  build_gaudi_p3_prod (GGML_GAUDI_Q8_STRIP_STORE_PARTS=8,
#                               GGML_GAUDI_CAST_BODY=unroll)
#   base   build_gaudi_p3_ctrl (external flagless control, pre-Item-1 tree)
# Each role has its own remote lane ~/gaudi-device-h1492-<role>, compose
# project gaudi-h1492-<role>, and its own remote run_logs/gaudi/h1492ab/.
# A run_device.sh call runs ONE arm stage in ONE container, so at most one 27B
# model load process is ever alive (bench_1b runs 2 and text runs 1 sequential
# processes; each exits before the next loads).
#
# The tree md5s are READ from <tree>/libggml-gaudi.so and <tree>/test-backend-ops
# at launch and logged per arm (TREE_PIN ...); nothing about the product tree
# is pinned here because it is built after this script lands. The control tree
# build_gaudi_p3_ctrl is pinned to its known md5s (override with
# H1492_AB_CTRL_SO_MD5 / H1492_AB_CTRL_TBO_MD5 only if the control is rebuilt).
#
# Isolation + mount map (identical to h1491_ab_launch.sh, verified there):
#   * --env COMPOSE_PROJECT_NAME=<proj> lands in `env $_run_envs docker compose`
#     (run_device.sh:294-296, 351/369); the compose service mounts
#     ../build_gaudi -> /mnt/build_gaudi:rx and ../run_logs -> /mnt/run_logs:w
#     relative to $_remote_dir/docker-gaudi. Models and the PPL corpus are
#     hardlinked (cp --reflink=auto fallback) into each lane BEFORE the first
#     sync; the sync's cross-name swap carries models/ across.
#   * H1492_AB_TAG / H1492_AB_OUT are not in the compose allowlist, so they
#     travel in the command: -- env H1492_AB_TAG=<tag>
#     H1492_AB_OUT=/mnt/run_logs/gaudi/h1492ab bash ./h1492_ab_arm.sh <role> <stage>
#   * run_device.sh fetches $_remote_dir/run_logs/gaudi/ into
#     <builder>/run_logs/gaudi/device/, so every lane's
#     /mnt/run_logs/gaudi/h1492ab lands at run_logs/gaudi/device/h1492ab/
#     (arms.tsv, *.summary.txt, logs, _p327.txt, .chunks.txt). After each run
#     the freshly fetched arms.tsv is snapshotted per role into
#     arms_<role>.tsv (rows filtered by the role column), so N roles never
#     overwrite one another; `summary` unions arms_<role>.tsv keyed by unique
#     (tag, model, test).
#
# Knob gate (checked in the arm AND re-checked in the launcher on every arm's
# summary): Q8_KXN=(unset) always; Q8_STRIP_STORE_PARTS=(unset) on off and
# base, =8 on sp8/sp8u4 (base's pre-Item-1 tree has no such knob, so its token
# must be absent or (unset)); CAST_BODY=(unset) on off/sp8/base, =unroll on
# sp8u4; BATCH=1, LAUNCH_TIMING=1. (empty) is always a failure: the arm clears
# all inherited GGML_GAUDI_*/GAUDI_* (dropping compose's forwarded empty
# strings) and applies the role knobs through a child `env`.
#
# Engagement proof (trace stage): test-backend-ops perf, model-free, ONE
# process, seconds: built-in MUL_MAT Q8_0 shape m=17408 n=128 k=5120
# (n_tok=128 >= the 32 auto floor, Q8_KXN UNSET) with
# GGML_GAUDI_CLAIM_TRACE=1 ("Q8 strip ENGAGED ...") and
# GGML_GAUDI_BATCH_TRACE=1 ("ggml-gaudi: batch op N: ggml_cast_f16_to_f32[_u4]
# parts P in ..." -> P is the store partition count: 1 for off, 8 for
# sp8/sp8u4; kernel _u4 proves the cast body). Gate: off parts=1
# ggml_cast_f16_to_f32, sp8 parts=8 ggml_cast_f16_to_f32, sp8u4 parts=8
# ggml_cast_f16_to_f32_u4, all ENGAGED>0. Note there is no env trace that
# prints the fan-out fence flag itself; BATCH_TRACE's per-op partition count is
# the launcher-visible partition evidence (the fan-out fence is selected iff
# store_parts > 1 in gaudi-ops.cpp:4932-4934).
#
# L10 pass-cache hits: printed at exit by the unconditional atexit line
# "[gaudi-timing] --- L10 pass cache FINAL: H hits, M misses (P % hit), S
# stored, K keys ---"; with LAUNCH_TIMING=1 (always in BASE) the teardown also
# prints "L10 pass cache: ..." and "L10 pass cache v2: ... refused: A holds,
# B repack-gen, X xgen, C caps, Mo moe-ids, T token-cache". The arm parses the
# last FINAL + last v2/census line into arms.tsv (l10_hits/l10_misses/
# l10_hit_pct/l10_refused) and logs the CB arena size from "ggml-gaudi: batch:
# CB arena at SRAM ... (N KiB)" (arena_kib, the 48,896 KiB pass arena). Warnings
# matching WARN_RE (arena full, pass image full, exceeds the table, ...) are
# counted into warn_lines and gate-fail if non-zero.
#
# Stages:
#   trace   trace_store on off, sp8, sp8u4 (3 model-free processes) ->
#           [H1492 TRACE GATE] PASS/FAIL on knob tokens + ENGAGED + store
#           kernel + store partition count.
#   optin   27B Q8 grouped pp128/256/512 (ONE process per run, 3 rows), off/sp8
#           ABBA x3 pairs = 6 procs; tg64 ABBA x2 pairs = 4 procs; base vs off
#           flagless pp128/256/512 once each = 2 procs. 12 27B processes,
#           est ~15-20 min + sync/lock ~4 min. Print: BUDGET.
#   full    trace gate; optin plan; sp8u4 3-way interleave with off/sp8 on
#           pp128/256/512 (2 pairs = 6 procs); 1B Q8_0 pp32+tg16 on off and
#           winner; greedy llama-cli 327-token text on off and winner (sha256 +
#           diff -> on mismatch run ppl); battery 808/808 on off and winner;
#           L10/arena gate (L10 hits > 0 on off and sp8, arena_kib equal);
#           summary.
#   ppl     llama-perplexity 60x512 on off and winner (winner from pp512 means
#           of sp8/sp8u4, default sp8), chunkwise + Final PPL +/- stderr.
#   summary re-print the summary from arms_<role>.tsv union: per (model,test)
#           mean t/s per role, off-vs-sp8 / off-vs-sp8u4 / off-vs-base /
#           sp8-vs-sp8u4 % gain (positive = second role faster; higher t/s is
#           better), same-arm spread, margin over spread, L10/arena per role,
#           and the pre-registered OPT-IN bar (labeled: not the flagless
#           default-flip bar; the default flip is the user's call).
#   clean   remove each lane's remote run_logs/gaudi/h1492ab/ and the local
#           arms.tsv / arms_*.tsv (the only place arms.tsv is ever cleared).
#   list    print the plan.
#
# Lock: /tmp/gaudi_card.lock on the card host, acquired ONCE for the whole run
# (override H1492_AB_LOCK for the offline harness only). Lock-absent check +
# card idle (docker ps -q == 0, ps -eo comm= has no test-backend|llama-|
# gaudi-bringup) -> mkdir -> owner token -> post-mkdir re-check -> released on
# EXIT/INT/TERM only when the owner token matches. Every ssh is `ssh -n`; no
# pgrep -f. Page cache (models/ + run_logs/ of the lane) is dropped before
# every bench_*/text/ppl run. KMD reset count
# (journalctl -k -b --no-pager | grep -c "Successfully finished resetting")
# is read fresh under the lock (R0, logged only, expected 2) and re-checked
# after EVERY stage; any change or unreadable value aborts (exit 4).
#
# Env: H1492_AB_HOST, H1492_AB_TREE_PROD, H1492_AB_TREE_CTRL,
#      H1492_AB_REMOTE_{OFF,SP8,SP8U4,BASE}, H1492_AB_PROJ_{OFF,SP8,SP8U4,BASE},
#      H1492_AB_MODELS_SRC, H1492_AB_CORPUS_SRC, H1492_AB_LOCK,
#      H1492_AB_LOCK_WAIT_S (120), H1492_AB_LOCK_POLL_S (10),
#      H1492_AB_TIMEOUT_S (2400), H1492_AB_PPL_TIMEOUT_S (3600),
#      H1492_AB_CTRL_SO_MD5, H1492_AB_CTRL_TBO_MD5,
#      H1492_AB_RUN_DEVICE (offline harness hook; default docker-gaudi/run_device.sh).
#
# Exit codes: 0 ok, 1 failed, 2 usage, 3 card busy pre-mkdir, 4 reset count
# unreadable or changed, 5 lock race/busy post-mkdir or lock wait timeout,
# 6 hard fault, 7 summary/log missing, 8 gate FAIL, 10 ppl chunks != 60.
set -u
cd "$(dirname "$0")/.." || exit 1
ROOT="$(pwd)"
_script_dir="$ROOT/docker-gaudi"

MODE="${1:-optin}"
case "$MODE" in
    trace|optin|full|ppl|summary|list|clean|shipgate|shipbat) ;;
    *) echo "usage: $0 [trace|optin|full|ppl|summary|list|clean]" >&2; exit 2 ;;
esac

HOST="${H1492_AB_HOST:-chraac@192.168.1.115}"
TREE_PROD="${H1492_AB_TREE_PROD:-h:/code/cpp/ml/llama-cpp-qnn-builder/build_gaudi_p3_prod}"
TREE_CTRL="${H1492_AB_TREE_CTRL:-h:/code/cpp/ml/llama-cpp-qnn-builder/build_gaudi_p3_ctrl}"
MODELS_SRC="${H1492_AB_MODELS_SRC:-/home/chraac/gaudi-device/build_gaudi/models}"
CORPUS_SRC="${H1492_AB_CORPUS_SRC:-/home/chraac/gaudi-device/run_logs/_card2b_assets/h1363_ppl_corpus.txt}"
LOCK_WAIT_S="${H1492_AB_LOCK_WAIT_S:-120}"
LOCK_POLL_S="${H1492_AB_LOCK_POLL_S:-10}"
RUN_DEVICE="${H1492_AB_RUN_DEVICE:-$_script_dir/run_device.sh}"
ARM_SRC="$_script_dir/h1492_ab_arm.sh"
OUT_LOCAL="run_logs/gaudi/device/h1492ab"
LOCK="${H1492_AB_LOCK:-/tmp/gaudi_card.lock}"
CTRL_PIN_SO="${H1492_AB_CTRL_SO_MD5:-482169ebc874a847eccbb628a27046a2}"
CTRL_PIN_TBO="${H1492_AB_CTRL_TBO_MD5:-28d021be9fad8e80cd7439b3dc9bad3a}"
ROLES=(off sp8 sp8u4 base)
FAULT_RE='tpc_hbw_rresp_err|PMMU|completion STALLED|not completed|Compute error|Segmentation fault|device fault|exceeds LUT cache|MOCK launcher|alloc failed'

if [ "$MODE" = list ]; then
    echo "trace  : trace_store model-free (test-backend-ops perf 17408x128x5120 Q8_0, CLAIM_TRACE+BATCH_TRACE) on off, sp8, sp8u4"
    echo "optin  : pp128/256/512 off/sp8 ABBA x3 pairs (6 procs); tg64 off/sp8 ABBA x2 pairs (4 procs); base+off pp once each (2 procs) = 12 27B procs"
    echo "full   : trace; optin plan; sp8u4 3-way pp x2 pairs (6 procs); 1B pp32+tg16 off+winner (4 procs); text off+winner; ppl if text differs; battery 808/808 off+winner; L10/arena gate"
    echo "ppl    : llama-perplexity 60x512 on off and winner"
    echo "summary: per-(model,test) means, deltas, spreads, OPT-IN bar, L10/arena from arms_<role>.tsv union"
    echo "clean  : remove remote <lane>/run_logs/gaudi/h1492ab/ and local arms.tsv arms_*.tsv"
    exit 0
fi

mkdir -p "$OUT_LOCAL" || exit 1
LOG="$OUT_LOCAL/launch_${MODE}.log"
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }
sshqn() { ssh -n -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }
sum_val() { sed -n "s/^$2=//p" "$1" 2>/dev/null | head -1 | tr -d '\r'; }
ts_num() { case "$1" in ''|*[!0-9.]*|*.*.*) return 1 ;; *) return 0 ;; esac; }
md5_of() { md5sum "$1" 2>/dev/null | awk '{print $1}' | tr -d '\r'; }
find_py() {
    local c
    for c in python3 python; do
        if "$c" -c 'import sys; sys.exit(0 if sys.version_info[0] == 3 else 1)' >/dev/null 2>&1; then
            printf '%s' "$c"; return 0
        fi
    done
    return 1
}

role_tree() {
    case "$1" in
        off|sp8|sp8u4) printf '%s' "$TREE_PROD_ABS" ;;
        base)          printf '%s' "$TREE_CTRL_ABS" ;;
    esac
}
role_remote() {
    case "$1" in
        off)   printf '%s' "${H1492_AB_REMOTE_OFF:-~/gaudi-device-h1492-off}" ;;
        sp8)   printf '%s' "${H1492_AB_REMOTE_SP8:-~/gaudi-device-h1492-sp8}" ;;
        sp8u4) printf '%s' "${H1492_AB_REMOTE_SP8U4:-~/gaudi-device-h1492-sp8u4}" ;;
        base)  printf '%s' "${H1492_AB_REMOTE_BASE:-~/gaudi-device-h1492-base}" ;;
    esac
}
role_proj() {
    case "$1" in
        off)   printf '%s' "${H1492_AB_PROJ_OFF:-gaudi-h1492-off}" ;;
        sp8)   printf '%s' "${H1492_AB_PROJ_SP8:-gaudi-h1492-sp8}" ;;
        sp8u4) printf '%s' "${H1492_AB_PROJ_SP8U4:-gaudi-h1492-sp8u4}" ;;
        base)  printf '%s' "${H1492_AB_PROJ_BASE:-gaudi-h1492-base}" ;;
    esac
}
REMOTE_ABS_OFF=""; REMOTE_ABS_SP8=""; REMOTE_ABS_SP8U4=""; REMOTE_ABS_BASE=""
set_remote_abs() {
    case "$1" in
        off)   REMOTE_ABS_OFF=$2 ;;
        sp8)   REMOTE_ABS_SP8=$2 ;;
        sp8u4) REMOTE_ABS_SP8U4=$2 ;;
        base)  REMOTE_ABS_BASE=$2 ;;
    esac
}
get_remote_abs() {
    case "$1" in
        off)   printf '%s' "$REMOTE_ABS_OFF" ;;
        sp8)   printf '%s' "$REMOTE_ABS_SP8" ;;
        sp8u4) printf '%s' "$REMOTE_ABS_SP8U4" ;;
        base)  printf '%s' "$REMOTE_ABS_BASE" ;;
    esac
}
exp_sp_of() { case "$1" in sp8|sp8u4) printf '8' ;; *) printf '(unset)' ;; esac; }
exp_cast_of() { case "$1" in sp8u4) printf 'unroll' ;; *) printf '(unset)' ;; esac; }
exp_parts_of() { case "$1" in sp8|sp8u4) printf '8' ;; *) printf '1' ;; esac; }
exp_kern_of() { case "$1" in sp8u4) printf 'ggml_cast_f16_to_f32_u4' ;; *) printf 'ggml_cast_f16_to_f32' ;; esac; }

# ------------------------------------------------------------ summary (local)
summarize() {
    local py="" c files=() f
    py="$(find_py)" || { echo "STOP: no python3/python for the summary" >&2; return 1; }
    # Union EVERY per-role snapshot (arms_<role>.tsv), plus the last-fetched
    # arms.tsv if present (same rows, deduped by (tag, model, test)).
    for f in "$OUT_LOCAL"/arms_*.tsv; do
        [ -s "$f" ] && files+=("$f")
    done
    if [ -s "$OUT_LOCAL/arms.tsv" ]; then files+=("$OUT_LOCAL/arms.tsv"); fi
    if [ "${#files[@]}" = 0 ]; then
        echo "STOP: no arms.tsv / arms_<role>.tsv under $OUT_LOCAL" >&2
        return 1
    fi
    "$py" - "${files[@]}" <<'PY' | tee -a "$LOG"
import sys, collections, os

files = sys.argv[1:]
rows = {}
for path in files:
    try:
        f = open(path, encoding="utf-8", errors="replace")
    except OSError:
        continue
    with f:
        hdr = f.readline().rstrip("\r\n").split("\t")
        if not hdr or hdr[0] != "tag":
            continue
        for line in f:
            p = line.rstrip("\r\n").split("\t")
            if len(p) < len(hdr):
                p = p + [""] * (len(hdr) - len(p))
            r = dict(zip(hdr, p))
            rows[(r.get("tag", ""), r.get("model", ""), r.get("test", ""))] = r

roles = ["off", "sp8", "sp8u4", "base"]
cells = collections.defaultdict(lambda: collections.defaultdict(list))
extras = {}
for r in rows.values():
    role = r.get("role", "")
    st = r.get("stage", "")
    if role not in roles:
        continue
    if st.startswith("bench_"):
        try:
            ts = float(r.get("ts", ""))
        except ValueError:
            continue
        if ts > 0:
            cells[(r.get("model", "?"), r.get("test", "?"))][role].append(r)
    else:
        extras[(role, st)] = r

order = {"pp128": 0, "pp256": 1, "pp512": 2, "tg64": 3, "pp32": 4, "tg16": 5}
keys = sorted(cells.keys(), key=lambda k: (k[0], order.get(k[1], 99), k[1]))

def vals(rs):
    return [float(x["ts"]) for x in rs]
def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0
def spr(xs):
    return (max(xs) - min(xs)) if len(xs) > 1 else 0.0

print("SUMMARY arms_files=%s cells=%d rowkeys=%d" % (",".join(files), len(keys), len(rows)))
print("SUMMARY SIGN higher_ts_is_better=1 delta_pct=(b_mean/a_mean-1)*100 positive_means_b_faster")

cmp = {}
for key in keys:
    model, test = key
    means = {}
    spreads = {}
    counts = {}
    parts = []
    for role in roles:
        rs = cells[key].get(role, [])
        if rs:
            xs = vals(rs)
            means[role] = mean(xs)
            spreads[role] = spr(xs)
            counts[role] = len(xs)
            parts.append("%s_mean=%.2f %s_n=%d %s_spread=%.2f" % (role, means[role], role, counts[role], role, spreads[role]))
    print("CELL model=%s test=%s %s" % (model, test, " ".join(parts) if parts else "MISSING"))
    for a, b in (("off", "sp8"), ("off", "sp8u4"), ("off", "base"), ("sp8", "sp8u4")):
        if a in means and b in means:
            ma, mb = means[a], means[b]
            delta = mb - ma
            pct = (mb / ma - 1.0) * 100.0 if ma > 0 else 0.0
            sp = max(spreads[a], spreads[b])
            margin = abs(delta) - sp
            cmp[(model, test, a, b)] = dict(pct=pct, delta=delta, spread=sp, margin=margin,
                                            ma=ma, mb=mb, na=counts[a], nb=counts[b],
                                            sa=spreads[a], sb=spreads[b])
            print("PAIR model=%s test=%s a=%s b=%s a_mean=%.2f b_mean=%.2f delta_ts=%+.3f delta_pct=%+.2f a_spread=%.2f b_spread=%.2f pair_spread_ts=%.2f margin_ts=%+.3f a_n=%d b_n=%d" % (
                model, test, a, b, ma, mb, delta, pct, spreads[a], spreads[b], sp, margin, counts[a], counts[b]))

# widest same-arm spread across all cells/roles, and min off-vs-sp8 margin
widest_ts = -1.0; widest_where = ""; widest_rel = 0.0
for key in keys:
    model, test = key
    for role in roles:
        rs = cells[key].get(role, [])
        if len(rs) > 1:
            xs = vals(rs)
            s = max(xs) - min(xs)
            rel = 100.0 * s / mean(xs) if mean(xs) > 0 else 0.0
            if s > widest_ts:
                widest_ts = s; widest_where = "%s/%s/%s" % (model, test, role); widest_rel = rel
if widest_ts >= 0:
    print("SUMMARY widest_same_arm_spread_ts=%.2f at=%s rel=%.2f%%" % (widest_ts, widest_where, widest_rel))
else:
    print("SUMMARY widest_same_arm_spread_ts=(no multi-run cells)")

min_margin = None; min_where = ""
for (model, test, a, b), c in cmp.items():
    if (a, b) != ("off", "sp8"):
        continue
    if min_margin is None or c["margin"] < min_margin:
        min_margin = c["margin"]; min_where = "%s/%s" % (model, test)
if min_margin is not None:
    print("SUMMARY off_vs_sp8_min_margin_over_cell_spread_ts=%+.3f at=%s" % (min_margin, min_where))
else:
    print("SUMMARY off_vs_sp8_min_margin_over_cell_spread_ts=(missing)")

# --- BASE vs OFF: did adding the opt-in code tax the default path?
for key in keys:
    model, test = key
    c = cmp.get((model, test, "off", "base"))
    if c:
        within1 = "YES" if abs(c["pct"]) <= 1.0 else "NO"
        print("BASE_VS_OFF model=%s test=%s off_mean=%.2f base_mean=%.2f delta_pct=%+.2f pair_spread_ts=%.2f margin_ts=%+.3f within_1pct=%s" % (
            model, test, c["ma"], c["mb"], c["pct"], c["spread"], c["margin"], within1))

# --- SP8U4 comparisons
for key in keys:
    model, test = key
    for a, b in (("off", "sp8u4"), ("sp8", "sp8u4")):
        c = cmp.get((model, test, a, b))
        if c:
            print("SP8U4_VS_%s model=%s test=%s gain_pct=%+.2f delta_ts=%+.3f pair_spread_ts=%.2f margin_ts=%+.3f a_mean=%.2f b_mean=%.2f" % (
                a.upper(), model, test, c["pct"], c["delta"], c["spread"], c["margin"], c["ma"], c["mb"]))

# --- pre-registered OPT-IN bar (sp8 vs off; 1B guards off vs the pp512 winner)
print("BAR_OPTIN label=OPT-IN-candidate knob=GGML_GAUDI_Q8_STRIP_STORE_PARTS=8 note=not_a_flagless_default_flip")
bar_results = []
def cell_mean(model, test, role):
    rs = cells.get((model, test), {}).get(role, [])
    return mean(vals(rs)) if rs else None
def winner_of_rows():
    # Same rule as winner_role(): highest pp512 mean among sp8/sp8u4 vs off,
    # tie prefers sp8. run_full measures the 1B guards on off and this winner.
    off_m = cell_mean("27bq8", "pp512", "off")
    cands = []
    for role in ("sp8", "sp8u4"):
        m = cell_mean("27bq8", "pp512", role)
        if m is not None:
            cands.append((role, m - (off_m if off_m is not None else 0.0)))
    if not cands:
        return "sp8"
    cands.sort(key=lambda t: (-t[1], 0 if t[0] == "sp8" else 1))
    return cands[0][0]
guard_role = winner_of_rows()
def bar_item(name, model, test, kind, need, b="sp8"):
    c = cmp.get((model, test, "off", b))
    if c is None:
        print("BAR_OPTIN item=%s model=%s test=%s result=MISSING" % (name, model, test))
        bar_results.append("MISSING")
        return
    if kind == "gain_ge":
        ok = c["pct"] >= need
        print("BAR_OPTIN item=%s model=%s test=%s gain_pct=%+.2f need_ge=%+.2f spread_ts=%.2f margin_ts=%+.3f result=%s" % (
            name, model, test, c["pct"], need, c["spread"], c["margin"], "PASS" if ok else "FAIL"))
    else:  # within_spread: |delta_ts| <= spread (no regression beyond noise)
        ok = abs(c["delta"]) <= c["spread"] + 1e-9
        print("BAR_OPTIN item=%s model=%s test=%s delta_ts=%+.3f pair_spread_ts=%.2f within_spread=%s result=%s" % (
            name, model, test, c["delta"], c["spread"], "YES" if ok else "NO", "PASS" if ok else "FAIL"))
    bar_results.append("PASS" if ok else "FAIL")
bar_item("27bq8_pp512", "27bq8", "pp512", "gain_ge", 5.0)
bar_item("27bq8_pp256", "27bq8", "pp256", "gain_ge", 3.0)
bar_item("27bq8_tg64", "27bq8", "tg64", "within_spread", 0.0)
bar_item("1bq8_pp32", "1bq8", "pp32", "within_spread", 0.0, guard_role)
bar_item("1bq8_tg16", "1bq8", "tg16", "within_spread", 0.0, guard_role)
if "FAIL" in bar_results:
    overall = "FAIL"
elif "MISSING" in bar_results:
    overall = "INCOMPLETE"
else:
    overall = "PASS"
print("BAR_OPTIN overall=%s" % overall)
print("BAR_FLAGLESS_DEFAULT_FLIP not_evaluated=1 note=knob_is_opt_in_default_flip_is_the_users_call")

# --- L10 / arena / warnings (per role, unique runs only: one row per tag)
by_tag = {}
for (tag, model, test), r in rows.items():
    if r.get("stage", "").startswith("bench_") and r.get("role") in roles:
        by_tag[(r["role"], tag)] = r
def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None
for role in roles:
    rs = [r for (rr, t), r in by_tag.items() if rr == role]
    if not rs:
        continue
    hits = [num(r.get("l10_hits")) for r in rs]
    hits = [h for h in hits if h is not None]
    pcts = [num(r.get("l10_hit_pct")) for r in rs]
    pcts = [p for p in pcts if p is not None]
    refused = [num(r.get("l10_refused")) for r in rs]
    refused = [x for x in refused if x is not None]
    arenas = sorted({r.get("arena_kib", "") for r in rs if r.get("arena_kib", "") not in ("", "-")})
    warn = 0
    for r in rs:
        w = num(r.get("warn_lines"))
        if w is not None:
            warn += int(w)
    som = sorted({r.get("so_md5", "") for r in rs if r.get("so_md5", "")})
    print("L10_ROLE role=%s runs=%d hits_mean=%.1f hits_max=%s hit_pct_mean=%s refused_sum=%d arena_kib=%s warn_sum=%d so_md5=%s" % (
        role, len(rs),
        (sum(hits) / len(hits)) if hits else 0.0,
        ("%d" % int(max(hits))) if hits else "missing",
        ("%.2f" % (sum(pcts) / len(pcts))) if pcts else "missing",
        int(sum(refused)), ",".join(arenas) if arenas else "missing", warn,
        ",".join(som) if som else "missing"))

# --- non-bench stage rows (text sha, battery passed, ppl, trace)
for (role, st) in sorted(extras.keys()):
    r = extras[(role, st)]
    print("EXTRA role=%s stage=%s test=%s value=%s rc=%s so_md5=%s" % (
        role, st, r.get("test", ""), r.get("ts", ""), r.get("rc", ""), r.get("so_md5", "")))

# --- PPL chunkwise compare (local chunk files next to arms_<role>.tsv)
base_dir = os.path.dirname(files[0]) if files else "."
def read_chunks(role):
    path = os.path.join(base_dir, "ppl_%s.chunks.txt" % role)
    out = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                val = line.split("]", 1)[1].rstrip(",") if "]" in line else line.rstrip(",")
                try:
                    out.append(float(val))
                except ValueError:
                    pass
    except OSError:
        return None
    return out
ch_off = read_chunks("off")
if ch_off:
    for role in roles:
        if role == "off":
            continue
        ch = read_chunks(role)
        if not ch:
            continue
        n = min(len(ch_off), len(ch))
        diffs = [abs(ch_off[i] - ch[i]) for i in range(n)]
        nd = sum(1 for d in diffs if d > 0.0)
        print("PPL_CHUNK_DIFF off_vs_%s off_chunks=%d %s_chunks=%d diff_chunks=%d max_abs_diff=%.6f" % (
            role, len(ch_off), role, len(ch), nd, max(diffs) if diffs else 0.0))
PY
}

# ------------------------------------------------------------ text/ppl compare
run_text_compare() { # <roleA> <roleB>; 0 match, 9 mismatch (diff saved)
    local a=$1 b=$2
    local sa="$OUT_LOCAL/text_${a}.summary.txt" sb="$OUT_LOCAL/text_${b}.summary.txt"
    local fa="$OUT_LOCAL/text_${a}_p327.txt" fb="$OUT_LOCAL/text_${b}_p327.txt"
    local lsa lsb la lb sha_a sha_b bytes_a bytes_b
    lsa="$(grep -a '^TEXT_SHA ' "$sa" 2>/dev/null | tail -1 | tr -d '\r')"
    lsb="$(grep -a '^TEXT_SHA ' "$sb" 2>/dev/null | tail -1 | tr -d '\r')"
    say "TEXT $a $lsa"
    say "TEXT $b $lsb"
    for f in "$fa" "$fb"; do
        [ -s "$f" ] || { say "STOP: text missing/empty: $f"; return 9; }
    done
    la="$(sha256sum "$fa" | awk '{print $1}')"
    lb="$(sha256sum "$fb" | awk '{print $1}')"
    bytes_a="$(wc -c < "$fa" | tr -d ' ')"
    bytes_b="$(wc -c < "$fb" | tr -d ' ')"
    sha_a="$(printf '%s\n' "$lsa" | tr ' ' '\n' | sed -n 's/^prompt327=//p')"
    sha_b="$(printf '%s\n' "$lsb" | tr ' ' '\n' | sed -n 's/^prompt327=//p')"
    if [ -z "$sha_a" ] || [ -z "$sha_b" ] || [ "$sha_a" != "$la" ] || [ "$sha_b" != "$lb" ]; then
        say "STOP: TEXT_SHA mismatch vs local files $a(sum=$sha_a local=$la) $b(sum=$sha_b local=$lb)"
        return 9
    fi
    if [ "$bytes_a" -le 0 ] || [ "$bytes_b" -le 0 ]; then
        say "STOP: text empty $a_bytes=$bytes_a $b_bytes=$bytes_b"
        return 9
    fi
    if [ "$sha_a" = "$sha_b" ]; then
        say "TEXT_MATCH prompt327 sha256=$sha_a bytes $a=$bytes_a $b=$bytes_b"
        return 0
    fi
    local df="$OUT_LOCAL/text_diff_${a}_${b}.txt"
    diff -u "$fa" "$fb" > "$df" 2>&1 || true
    say "TEXT_DIFF prompt327 ${a}_sha=$sha_a($bytes_a) ${b}_sha=$sha_b($bytes_b) diff_file=$df"
    say "TEXT_MISMATCH_RUN_PPL_NEXT"
    return 9
}

ppl_compare() { # <roleA> <roleB>
    local a=$1 b=$2
    local ca="$OUT_LOCAL/ppl_${a}.chunks.txt" cb="$OUT_LOCAL/ppl_${b}.chunks.txt"
    local out rc py
    if [ ! -s "$ca" ] || [ ! -s "$cb" ]; then
        say "PPL_CHUNK_COMPARE missing chunk files ($ca / $cb)"
        return 0
    fi
    py="$(find_py)" || return 0
    out="$("$py" - "$a" "$b" "$ca" "$cb" <<'PY'
import re, sys
a, b, ca, cb = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
def read(p):
    out = []
    for line in open(p, encoding="utf-8", errors="replace"):
        m = re.search(r'\[(\d+)\]([0-9]+\.[0-9]+),', line)
        if m:
            out.append((int(m.group(1)), float(m.group(2))))
    return out
xa, xb = read(ca), read(cb)
da, db = dict(xa), dict(xb)
ks = sorted(set(da) & set(db))
diffs = [abs(da[k] - db[k]) for k in ks]
nd = sum(1 for d in diffs if d > 0.0)
print("PPL_CHUNK_COMPARE %s_chunks=%d %s_chunks=%d common=%d diff_chunks=%d max_abs_diff=%.6f" % (
    a, len(xa), b, len(xb), len(ks), nd, max(diffs) if diffs else 0.0))
PY
)"; rc=$?
    say "$out"
    return $rc
}

run_ppl_both() { # <roleA> <roleB>
    local a=$1 b=$2
    run_stage "$a" ppl "ppl_${a}" "${H1492_AB_PPL_TIMEOUT_S:-3600}"
    run_stage "$b" ppl "ppl_${b}" "${H1492_AB_PPL_TIMEOUT_S:-3600}"
    local fa="$OUT_LOCAL/ppl_${a}.summary.txt" fb="$OUT_LOCAL/ppl_${b}.summary.txt"
    say "PPL_FINAL $a=$(sum_val "$fa" PPL_FINAL) line=$(sum_val "$fa" PPL_FINAL_LINE)"
    say "PPL_FINAL $b=$(sum_val "$fb" PPL_FINAL) line=$(sum_val "$fb" PPL_FINAL_LINE)"
    ppl_compare "$a" "$b"
}

winner_role() { # highest pp512 mean among sp8/sp8u4 (default sp8)
    local py out
    py="$(find_py)" || { printf 'sp8'; return 0; }
    out="$("$py" - "$OUT_LOCAL" <<'PY'
import glob, os, sys, collections
d = sys.argv[1]
means = collections.defaultdict(list)
for path in glob.glob(os.path.join(d, "arms_*.tsv")):
    try:
        f = open(path, encoding="utf-8", errors="replace")
    except OSError:
        continue
    with f:
        hdr = f.readline().rstrip("\r\n").split("\t")
        for line in f:
            p = line.rstrip("\r\n").split("\t")
            if len(p) < len(hdr):
                continue
            r = dict(zip(hdr, p))
            if r.get("stage") == "bench_pp" and r.get("test") == "pp512" and r.get("role") in ("off", "sp8", "sp8u4"):
                try:
                    ts = float(r.get("ts", ""))
                except ValueError:
                    continue
                if ts > 0:
                    means[r["role"]].append(ts)
off = means.get("off", [])
cands = []
for role in ("sp8", "sp8u4"):
    xs = means.get(role, [])
    if xs:
        base = sum(off) / len(off) if off else 0.0
        cands.append((role, sum(xs) / len(xs) - base))
if not cands:
    print("sp8")
else:
    cands.sort(key=lambda t: (-t[1], 0 if t[0] == "sp8" else 1))
    print(cands[0][0])
PY
)"
    [ -n "$out" ] || out=sp8
    printf '%s' "$out"
}

l10_gate() {
    local py out rc
    py="$(find_py)" || { say "L10_GATE: no python3/python"; return 1; }
    out="$("$py" - "$OUT_LOCAL" <<'PY'
import glob, os, sys, collections
d = sys.argv[1]
by_tag = {}
for path in glob.glob(os.path.join(d, "arms_*.tsv")):
    try:
        f = open(path, encoding="utf-8", errors="replace")
    except OSError:
        continue
    with f:
        hdr = f.readline().rstrip("\r\n").split("\t")
        for line in f:
            p = line.rstrip("\r\n").split("\t")
            if len(p) < len(hdr):
                p = p + [""] * (len(hdr) - len(p))
            r = dict(zip(hdr, p))
            if r.get("stage", "").startswith("bench_") and r.get("role") in ("off", "sp8", "sp8u4", "base"):
                by_tag[(r["role"], r.get("tag", ""))] = r
def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None
def role_arena(role):
    return sorted({r.get("arena_kib", "") for (rr, t), r in by_tag.items()
                   if rr == role and r.get("arena_kib", "") not in ("", "-")})
def role_hits_pos(role):
    for (rr, t), r in by_tag.items():
        if rr == role:
            h = num(r.get("l10_hits"))
            if h is not None and h > 0:
                return True
    return False
ok = True
for role in ("off", "sp8", "sp8u4", "base"):
    rs = [r for (rr, t), r in by_tag.items() if rr == role]
    if not rs:
        continue
    hits = [num(r.get("l10_hits")) for r in rs]; hits = [h for h in hits if h is not None]
    pcts = [num(r.get("l10_hit_pct")) for r in rs]; pcts = [p for p in pcts if p is not None]
    ref = [num(r.get("l10_refused")) for r in rs]; ref = [x for x in ref if x is not None]
    warn = sum(int(num(r.get("warn_lines")) or 0) for r in rs)
    print("L10_CHECK role=%s runs=%d hits_mean=%.1f hits_max=%s hit_pct_mean=%s refused_sum=%d arena_kib=%s warn_sum=%d so_md5=%s" % (
        role, len(rs),
        (sum(hits) / len(hits)) if hits else 0.0,
        ("%d" % int(max(hits))) if hits else "missing",
        ("%.2f" % (sum(pcts) / len(pcts))) if pcts else "missing",
        int(sum(ref)), ",".join(role_arena(role)) or "missing", warn,
        ",".join(sorted({r.get("so_md5", "") for r in rs if r.get("so_md5", "")})) or "missing"))
    if warn > 0:
        ok = False
a_off, a_sp8 = role_arena("off"), role_arena("sp8")
eq = (a_off == a_sp8) and bool(a_off)
print("ARENA_CHECK off=%s sp8=%s equal=%s" % (",".join(a_off) or "missing", ",".join(a_sp8) or "missing", "YES" if eq else "NO"))
if not eq:
    ok = False
h_off, h_sp8 = role_hits_pos("off"), role_hits_pos("sp8")
print("L10_HITS_CHECK off_positive=%s sp8_positive=%s result=%s" % (h_off, h_sp8, "PASS" if (h_off and h_sp8) else "FAIL"))
if not (h_off and h_sp8):
    ok = False
print("[H1492 L10/ARENA GATE] %s" % ("PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)
PY
)"; rc=$?
    printf '%s\n' "$out" | tee -a "$LOG"
    return $rc
}

if [ "$MODE" = summary ]; then
    summarize
    exit $?
fi

# ------------------------------------------------------------ local gates
[ -f "$ARM_SRC" ] || { echo "gate: missing arm script: $ARM_SRC" >&2; exit 1; }
[ -f "$RUN_DEVICE" ] || { echo "gate: missing run_device script: $RUN_DEVICE" >&2; exit 1; }
TREE_PROD_ABS="$(cd "$TREE_PROD" 2>/dev/null && pwd)" || { echo "gate: prod tree missing: $TREE_PROD" >&2; exit 1; }
TREE_CTRL_ABS="$(cd "$TREE_CTRL" 2>/dev/null && pwd)" || { echo "gate: ctrl tree missing: $TREE_CTRL" >&2; exit 1; }
TREE_PROD_ABS="${TREE_PROD_ABS%/}"
TREE_CTRL_ABS="${TREE_CTRL_ABS%/}"
for t in "$TREE_PROD_ABS" "$TREE_CTRL_ABS"; do
    for f in llama-bench llama-cli llama-perplexity test-backend-ops libggml-gaudi.so libscal.so libhl_logger.so kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin kernels/dequant_q8_0_f16_gaudi2.o kernels/cast_f32_to_f16_gaudi2.o kernels/cast_f16_to_f32_gaudi2.o kernels/cast_f16_to_f32_u4_gaudi2.o; do
        [ -f "$t/$f" ] || { echo "gate: tree lacks $f: $t" >&2; exit 1; }
    done
done
# Control pin (build_gaudi_p3_ctrl at e2f8eb0d36). The product tree is NOT
# pinned here: its md5s are read at launch and logged per arm.
CTRL_SO_NOW="$(md5_of "$TREE_CTRL_ABS/libggml-gaudi.so")"
CTRL_TBO_NOW="$(md5_of "$TREE_CTRL_ABS/test-backend-ops")"
if [ "$CTRL_SO_NOW" != "$CTRL_PIN_SO" ] || [ "$CTRL_TBO_NOW" != "$CTRL_PIN_TBO" ]; then
    echo "gate: ctrl tree pin mismatch: libggml-gaudi.so=$CTRL_SO_NOW (want $CTRL_PIN_SO) test-backend-ops=$CTRL_TBO_NOW (want $CTRL_PIN_TBO)" >&2
    exit 1
fi

# Stage the arm into BOTH trees (LF only; run_device.sh syncs the tree, not
# docker-gaudi/). The arm is invoked as `bash ./h1492_ab_arm.sh ...`.
stage_arm() {
    local t dst cr
    for t in "$TREE_PROD_ABS" "$TREE_CTRL_ABS"; do
        dst="$t/h1492_ab_arm.sh"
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
TOKEN="h1492ab_$(hostname 2>/dev/null || echo box)_$$_$(date +%s)"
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
stage_assets() { # <role>: resolve the lane remote dir, hardlink models + corpus
    local role=$1 rdir abs m
    rdir="$(role_remote "$role")"
    abs=$(sshqn "mkdir -p $rdir && cd $rdir && pwd" 2>/dev/null | tr -d '\r' | tail -1)
    [ -n "$abs" ] || { say "STOP: cannot resolve remote dir '$rdir' role=$role"; return 1; }
    set_remote_abs "$role" "$abs"
    sshqn "mkdir -p '$abs/build_gaudi/models' '$abs/run_logs/_assets' '$abs/run_logs/gaudi/h1492ab'" >/dev/null 2>&1 \
        || { say "STOP: cannot create lane dirs in $abs role=$role"; return 1; }
    for m in Qwen3.8-27B-q8.gguf meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf; do
        if ! sshqn "test -e '$abs/build_gaudi/models/$m'" 2>/dev/null; then
            sshqn "ln '$MODELS_SRC/$m' '$abs/build_gaudi/models/$m' 2>/dev/null || cp --reflink=auto '$MODELS_SRC/$m' '$abs/build_gaudi/models/$m'" \
                || { say "STOP: model staging failed role=$role $m (src=$MODELS_SRC)"; return 1; }
        fi
        sshqn "test -e '$abs/build_gaudi/models/$m'" 2>/dev/null \
            || { say "STOP: model missing after staging role=$role $m"; return 1; }
        say "MODEL role=$role $(sshqn "ls -la '$abs/build_gaudi/models/$m'" 2>/dev/null | tr -d '\r' | tail -1)"
    done
    if ! sshqn "test -e '$abs/run_logs/_assets/h1363_ppl_corpus.txt'" 2>/dev/null; then
        sshqn "ln '$CORPUS_SRC' '$abs/run_logs/_assets/h1363_ppl_corpus.txt' 2>/dev/null || cp --reflink=auto '$CORPUS_SRC' '$abs/run_logs/_assets/h1363_ppl_corpus.txt'" \
            || { say "STOP: corpus staging failed role=$role (src=$CORPUS_SRC)"; return 1; }
    fi
    sshqn "test -e '$abs/run_logs/_assets/h1363_ppl_corpus.txt'" 2>/dev/null \
        || { say "STOP: corpus missing after staging role=$role"; return 1; }
    say "CORPUS role=$role $(sshqn "ls -la '$abs/run_logs/_assets/h1363_ppl_corpus.txt'" 2>/dev/null | tr -d '\r' | tail -1)"
    return 0
}

# Drop page cache ONLY over this lane's models/ and run_logs/ (root restricted;
# h1477u4_launch.sh:113-127 pattern).
drop_page_cache() { # <role>
    local abs
    abs="$(get_remote_abs "$1")"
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
    local tree rdir proj clog rc=0 so tbo
    [ -n "$to" ] || to="${H1492_AB_TIMEOUT_S:-2400}"
    tree="$(role_tree "$role")"
    rdir="$(role_remote "$role")"
    proj="$(role_proj "$role")"
    # Read (never assume) the tree binary md5s and log them per arm. The
    # control tree is checked against its pins; the product tree is logged.
    so="$(md5_of "$tree/libggml-gaudi.so")"
    tbo="$(md5_of "$tree/test-backend-ops")"
    say "TREE_PIN role=$role stage=$stage tag=$tag tree=$tree libggml-gaudi.so=$so test-backend-ops=$tbo"
    if [ "$role" = base ]; then
        if [ "$so" != "$CTRL_PIN_SO" ] || [ "$tbo" != "$CTRL_PIN_TBO" ]; then
            say "STOP: ctrl tree pin changed at $tag: so=$so tbo=$tbo"
            return 8
        fi
    fi
    clog="$OUT_LOCAL/${tag}.run_device.log"
    say "RUN_DEVICE stage=$stage role=$role tag=$tag tree=$tree remote=$rdir project=$proj"
    timeout "$to" bash "$RUN_DEVICE" --host "$HOST" \
        --remote-dir "$rdir" --build-dir "$tree" \
        --env "COMPOSE_PROJECT_NAME=$proj" \
        --sync-check \
        -- env "H1492_AB_TAG=$tag" "H1492_AB_OUT=/mnt/run_logs/gaudi/h1492ab" \
        bash ./h1492_ab_arm.sh "$role" "$stage" \
        > "$clog" 2>&1 || rc=$?
    return "$rc"
}

run_stage() { # <role> <stage> <tag> [timeout_s]
    local role=$1 stage=$2 tag=$3 to=${4:-}
    local sum="$OUT_LOCAL/${tag}.summary.txt" rc=0 rc_arm r1 kq8 ksp kcast kb kt fault warn why lf n local_fault=0
    local exp_sp exp_cast tree so_now tbo_now so
    exp_sp="$(exp_sp_of "$role")"
    exp_cast="$(exp_cast_of "$role")"
    tree="$(role_tree "$role")"
    so_now="$(md5_of "$tree/libggml-gaudi.so")"
    tbo_now="$(md5_of "$tree/test-backend-ops")"
    case "$stage" in
        bench_*|text|ppl)
            drop_page_cache "$role" || say "WARN: page-cache drop failed role=$role" ;;
    esac
    say "ARM_START stage=$stage role=$role tag=$tag resets_before=$R0 tree=$tree so_md5=$so_now tbo_md5=$tbo_now"
    run_arm "$role" "$stage" "$tag" "$to" || rc=$?
    # Snapshot the freshly fetched arms.tsv per role (rows filtered by the role
    # column) so N roles never overwrite one another; the per-role snapshots
    # survive across stages until `clean`.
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
    kq8="$(sum_val "$sum" KNOB_Q8KXN)"
    ksp="$(sum_val "$sum" KNOB_Q8_STRIP_STORE_PARTS)"
    kcast="$(sum_val "$sum" KNOB_CAST_BODY)"
    kb="$(sum_val "$sum" KNOB_BATCH)"
    kt="$(sum_val "$sum" KNOB_TIMING)"
    fault="$(sum_val "$sum" FAULT_LINES)"
    warn="$(sum_val "$sum" WARN_LINES)"
    so="$(sum_val "$sum" SO_MD5)"
    # ---- local fault/warn scan of the fetched raw logs (never launch/console)
    for lf in "$OUT_LOCAL/${tag}".*.log "$OUT_LOCAL/${tag}.log"; do
        [ -f "$lf" ] || continue
        case "$lf" in *.run_device.log) continue ;; esac
        n=$(grep -acE "$FAULT_RE" "$lf" 2>/dev/null || true); n=$(printf '%s' "${n:-0}" | tr -d '\r')
        local_fault=$(( local_fault + ${n:-0} ))
    done
    why=""
    local bat_bok bat_kbo
    bat_bok="$(sum_val "$sum" BATTERY_OK)"; bat_kbo="$(sum_val "$sum" BATTERY_KNOWN_BASELINE_ONLY)"
    if [ "$stage" = battery ] && [ "$bat_bok" = 1 ] && [ "$bat_kbo" = 1 ] && [ "$rc_arm" = 1 ] && { [ "$rc" = 0 ] || [ "$rc" = 1 ]; }; then
        say "BATTERY_BASELINE_ONLY tag=$tag raw_arm_rc=$rc_arm raw_run_device_rc=$rc (sole failure = pre-existing mxfp4 n=1 case)"
        rc=0; rc_arm=0
    fi
    [ "$rc" = 0 ] || why="$why run_device_rc=$rc"
    [ "$rc_arm" = 0 ] || why="$why arm_rc=${rc_arm:-missing}"
    [ "$kq8" = "(unset)" ] || why="$why knob_q8kxn=${kq8:-missing}"
    if [ "$role" = base ]; then
        case "$ksp" in
            "(unset)"|"(missing)") ;;
            *) why="$why knob_sp=${ksp:-missing}(base_want=absent_or_unset)" ;;
        esac
    else
        [ "$ksp" = "$exp_sp" ] || why="$why knob_sp=${ksp:-missing}(want=$exp_sp)"
    fi
    [ "$kcast" = "$exp_cast" ] || why="$why knob_cast=${kcast:-missing}(want=$exp_cast)"
    [ "$kb" = "1" ] || why="$why knob_batch=${kb:-missing}"
    [ "$kt" = "1" ] || why="$why knob_timing=${kt:-missing}"
    [ "${fault:-x}" = 0 ] || why="$why arm_fault_lines=${fault:-missing}"
    [ "$local_fault" = 0 ] || why="$why local_fault_lines=$local_fault"
    [ "${warn:-x}" = 0 ] || why="$why warn_lines=${warn:-missing}"
    if [ -z "$so" ] || [ "$so" != "$so_now" ]; then
        why="$why so_md5=${so:-missing}(tree=$so_now)"
    fi
    if [ "$role" = base ] && { [ "$so_now" != "$CTRL_PIN_SO" ] || [ "$tbo_now" != "$CTRL_PIN_TBO" ]; }; then
        why="$why ctrl_tree_pin_changed"
    fi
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
        case "$why" in *fault_lines*) exit 6 ;; esac
        if [ "$rc" != 0 ]; then exit "$rc"; fi
        exit 8
    fi
    # ---- stage-specific gates
    case "$stage" in
        bench_pp)
            local want_tests t nres nmatch=0
            want_tests="pp128 pp256 pp512"
            nres=$(grep -ac '^RESULT sub=' "$sum" 2>/dev/null || true); nres=$(printf '%s' "${nres:-0}" | tr -d '\r')
            if [ "$nres" != 3 ]; then say "GATE $tag FAIL: bench_pp RESULT lines $nres != 3"; exit 8; fi
            for t in $want_tests; do
                if grep -q "^RESULT sub=$t test=$t ts=[0-9]" "$sum" 2>/dev/null; then
                    nmatch=$(( nmatch + 1 ))
                else
                    say "GATE $tag FAIL: bench_pp missing/invalid RESULT line for $t"
                fi
            done
            if [ "$nmatch" != 3 ]; then exit 8; fi
            if grep -q '^RESULT sub=.* ts=-' "$sum" 2>/dev/null; then say "GATE $tag FAIL: bench_pp empty ts row"; exit 8; fi ;;
        bench_tg64)
            local ts; ts="$(sum_val "$sum" RESULT_TS)"
            if ! ts_num "$ts" || ! awk -v t="$ts" 'BEGIN{exit !(t>0)}'; then
                say "GATE $tag FAIL: RESULT_TS='${ts:-missing}'"; exit 8
            fi ;;
        bench_1b)
            local nres; nres=$(grep -ac '^RESULT sub=' "$sum" 2>/dev/null || true); nres=$(printf '%s' "${nres:-0}" | tr -d '\r')
            if [ "$nres" != 2 ]; then say "GATE $tag FAIL: bench_1b RESULT lines $nres != 2"; exit 8; fi
            for t in pp32 tg16; do
                grep -q "^RESULT sub=$t test=$t ts=[0-9]" "$sum" 2>/dev/null \
                    || { say "GATE $tag FAIL: bench_1b missing/invalid RESULT line for $t"; exit 8; }
            done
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
            [ "$pc" = 60 ] || { say "GATE $tag FAIL: PPL_CHUNK_COUNT='${pc:-missing}' != 60"; exit 10; } ;;
        trace_store)
            local tok eng kern parts ep ek
            tok="$(sum_val "$sum" TRACE_OK)"
            eng="$(sum_val "$sum" TRACE_ENGAGED)"
            kern="$(sum_val "$sum" TRACE_STORE_KERNEL)"
            parts="$(sum_val "$sum" TRACE_STORE_PARTS_MAX)"
            ep="$(exp_parts_of "$role")"; ek="$(exp_kern_of "$role")"
            [ "$tok" = 1 ] || { say "GATE $tag FAIL: TRACE_OK=${tok:-missing}"; exit 8; }
            case "$eng" in ''|*[!0-9]*) say "GATE $tag FAIL: TRACE_ENGAGED='${eng:-missing}'"; exit 8 ;; esac
            [ "$eng" -gt 0 ] || { say "GATE $tag FAIL: TRACE_ENGAGED=0"; exit 8; }
            [ "$kern" = "$ek" ] || { say "GATE $tag FAIL: store kernel='${kern:-missing}' want=$ek"; exit 8; }
            [ "$parts" = "$ep" ] || { say "GATE $tag FAIL: store parts='${parts:-missing}' want=$ep"; exit 8; } ;;
    esac
    say "ARM_END stage=$stage role=$role tag=$tag rc=$rc_arm resets=$R0->$r1 ok l10_hits=$(sum_val "$sum" L10_HITS) l10_pct=$(sum_val "$sum" L10_HIT_PCT) arena_kib=$(sum_val "$sum" ARENA_KIB)"
    return 0
}

# ------------------------------------------------------------ stage plans
run_trace_gate() {
    run_stage off trace_store trace_store_off
    run_stage sp8 trace_store trace_store_sp8
    run_stage sp8u4 trace_store trace_store_sp8u4
    local r so="$OUT_LOCAL"
    local ok=1
    for r in off sp8 sp8u4; do
        local f="$so/trace_store_${r}.summary.txt"
        local tok eng kern parts ek ep
        tok="$(sum_val "$f" TRACE_OK)"; eng="$(sum_val "$f" TRACE_ENGAGED)"
        kern="$(sum_val "$f" TRACE_STORE_KERNEL)"; parts="$(sum_val "$f" TRACE_STORE_PARTS_MAX)"
        ek="$(exp_kern_of "$r")"; ep="$(exp_parts_of "$r")"
        say "TRACE $r engaged=${eng:-?} store_kernel=${kern:-?} store_parts=${parts:-?} pub_parts_max=$(sum_val "$f" TRACE_PUB_PARTS_MAX) l10=$(sum_val "$f" L10_HITS) knob_sp=$(sum_val "$f" KNOB_Q8_STRIP_STORE_PARTS) knob_cast=$(sum_val "$f" KNOB_CAST_BODY)"
        [ "$tok" = 1 ] || ok=0
        case "$eng" in ''|*[!0-9]*) ok=0 ;; *) [ "$eng" -gt 0 ] || ok=0 ;; esac
        [ "$kern" = "$ek" ] || ok=0
        [ "$parts" = "$ep" ] || ok=0
    done
    if [ "$ok" = 1 ]; then
        say "[H1492 TRACE GATE] PASS engagement=CLAIM_TRACE(Q8 strip ENGAGED) partition=off:1 sp8:8 sp8u4:8 kernel=ggml_cast_f16_to_f32/_u4 shape=17408x128x5120 q8_kxn=unset"
    else
        say "[H1492 TRACE GATE] FAIL (see TRACE lines above)"
        exit 8
    fi
}

run_optin_body() {
    say "BUDGET optin: pp off/sp8 ABBA x3 pairs = 6 procs (ONE process per run, grouped -p 128,256,512 -r 5); tg64 off/sp8 ABBA x2 pairs = 4 procs; base+off flagless pp once each = 2 procs; total 12 27B procs, est ~15-20 min + sync/lock ~4 min"
    # pp128/256/512, off vs sp8, ABBA x3 pairs (pair1 off,sp8; pair2 sp8,off; pair3 off,sp8)
    run_stage off bench_pp pp_off_r1
    run_stage sp8 bench_pp pp_sp8_r1
    run_stage sp8 bench_pp pp_sp8_r2
    run_stage off bench_pp pp_off_r2
    run_stage off bench_pp pp_off_r3
    run_stage sp8 bench_pp pp_sp8_r3
    # tg64, off vs sp8, ABBA x2 pairs
    run_stage off bench_tg64 tg64_off_r1
    run_stage sp8 bench_tg64 tg64_sp8_r1
    run_stage sp8 bench_tg64 tg64_sp8_r2
    run_stage off bench_tg64 tg64_off_r2
    # external flagless control: base tree vs product tree flagless off, once each
    run_stage base bench_pp pp_base_r1
    run_stage off bench_pp pp_off_b1
}

run_full() {
    say "BUDGET full: trace 3 model-free procs; optin 12 27B procs; sp8u4 3-way pp 2 pairs = 6 procs; 1B guard 4 procs; text 2 procs; battery 2 procs; ppl 0-2 procs if text differs; est ~35-45 min + sync/lock"
    run_trace_gate
    run_optin_body
    # sp8u4 three-way interleave with off/sp8 on pp128/256/512 (2 pairs)
    run_stage off bench_pp pp3_off_r1
    run_stage sp8 bench_pp pp3_sp8_r1
    run_stage sp8u4 bench_pp pp3_sp8u4_r1
    run_stage sp8u4 bench_pp pp3_sp8u4_r2
    run_stage sp8 bench_pp pp3_sp8_r2
    run_stage off bench_pp pp3_off_r2
    local winner
    winner="$(winner_role)"
    say "WINNER role=$winner (highest pp512 mean among sp8/sp8u4 vs off)"
    # 1B Q8_0 guards on off and winner
    run_stage off bench_1b 1b_off_r1
    run_stage "$winner" bench_1b "1b_${winner}_r1"
    # greedy llama-cli text on off and winner
    run_stage off text text_off
    run_stage "$winner" text "text_${winner}"
    local trc=0
    run_text_compare off "$winner" || trc=$?
    if [ "$trc" = 9 ]; then
        say "TEXT_MISMATCH -> running ppl on off and $winner"
        run_ppl_both off "$winner"
    fi
    # battery 808/808 on off AND winner
    run_stage off battery battery_off
    run_stage "$winner" battery "battery_${winner}"
    # L10 pass-cache hits > 0 on off and sp8 + arena check
    l10_gate || { say "[H1492 FULL GATE] FAIL L10/arena"; exit 8; }
    say "[H1492 FULL GATE] PASS"
    summarize
}

run_optin() {
    run_optin_body
    summarize
}

run_ppl_mode() {
    local winner
    winner="$(winner_role)"
    say "PPL winner=$winner"
    run_ppl_both off "$winner"
}

# ------------------------------------------------------------ clean
do_clean() {
    local role abs
    for role in "${ROLES[@]}"; do
        abs="$(get_remote_abs "$role")"
        [ -n "$abs" ] || { say "STOP: clean failed role=$role (remote dir unresolved)"; return 1; }
        sshqn "rm -rf '$abs/run_logs/gaudi/h1492ab' && mkdir -p '$abs/run_logs/gaudi/h1492ab'" >/dev/null 2>&1 \
            || { say "STOP: clean failed role=$role ($abs)"; return 1; }
        say "CLEAN role=$role removed $abs/run_logs/gaudi/h1492ab"
    done
    rm -f "$OUT_LOCAL/arms.tsv" "$OUT_LOCAL"/arms_*.tsv "$OUT_LOCAL/arms_*.tsv.tmp"
    say "CLEAN local removed $OUT_LOCAL/arms.tsv $OUT_LOCAL/arms_*.tsv"
    return 0
}

# ------------------------------------------------------------ main
say "START mode=$MODE host=$HOST prod=$TREE_PROD_ABS ctrl=$TREE_CTRL_ABS ctrl_so=$CTRL_SO_NOW ctrl_tbo=$CTRL_TBO_NOW"
say "TREE_PIN_DISCOVER prod_so=$(md5_of "$TREE_PROD_ABS/libggml-gaudi.so") prod_tbo=$(md5_of "$TREE_PROD_ABS/test-backend-ops") prod_bench=$(md5_of "$TREE_PROD_ABS/llama-bench")"
lock_acquire || exit 5
R0="$(reset_count)"
case "$R0" in
    ''|*[!0-9]*) say "STOP: cannot read reset count R0='$R0'"; exit 4 ;;
esac
say "RESETS R0=$R0 (logged only; expected 2)"
for role in "${ROLES[@]}"; do
    stage_assets "$role" || exit 1
done

case "$MODE" in
    clean)
        do_clean || exit 1
        say "DONE mode=clean"
        lock_release
        exit 0 ;;
    trace)
        run_trace_gate ;;
    optin)
        run_optin ;;
    shipgate)
        run_stage off bench_1b 1b_off_r1
        run_stage sp8 bench_1b 1b_sp8_r1
        run_stage sp8u4 bench_1b 1b_sp8u4_r1
        run_stage off text text_off
        run_stage sp8 text text_sp8
        run_stage sp8u4 text text_sp8u4
        trc8=0; trcu=0
        run_text_compare off sp8 || trc8=$?
        run_text_compare off sp8u4 || trcu=$?
        if [ "$trc8" != 0 ] || [ "$trcu" != 0 ]; then
            say "SHIPGATE text mismatch (trc_sp8=$trc8 trc_sp8u4=$trcu) -> PPL off vs sp8"
            run_ppl_both off sp8
        fi
        run_stage off battery battery_off
        run_stage sp8 battery battery_sp8
        run_stage sp8u4 battery battery_sp8u4
        py="$(find_py)" || { say "SHIPGATE: no python3/python"; exit 8; }
        "$py" - "$OUT_LOCAL" <<'PY'
import os, sys
def kv(p):
    d = {}
    for line in open(p, encoding='utf-8', errors='replace'):
        if '=' in line:
            k, v = line.rstrip('\r\n').split('=', 1)
            d[k] = v
    return d
out = sys.argv[1]
bo = kv(os.path.join(out, 'battery_off.summary.txt'))
same = 1
for r in ('sp8', 'sp8u4'):
    br = kv(os.path.join(out, 'battery_%s.summary.txt' % r))
    ok = (bo.get('BATTERY_OK') == '1' and br.get('BATTERY_OK') == '1'
          and bo.get('BATTERY_PASSED') == br.get('BATTERY_PASSED')
          and bo.get('BATTERY_TOTAL') == br.get('BATTERY_TOTAL')
          and bo.get('BATTERY_FAIL_SHA') == br.get('BATTERY_FAIL_SHA'))
    print('SHIPGATE_BAT %s ok=%d line=%s pass/total=%s/%s fail_sha=%s' % (r, 1 if ok else 0, br.get('BATTERY_LINE'), br.get('BATTERY_PASSED'), br.get('BATTERY_TOTAL'), br.get('BATTERY_FAIL_SHA')))
    if not ok:
        same = 0
print('SHIPGATE_BAT_ALL_SAME=%d' % same)
PY
        summarize || true
        say "SHIPGATE_DONE text_sp8_rc=$trc8 text_sp8u4_rc=$trcu" ;;
    shipbat)
        run_stage off battery battery_off_sb
        run_stage sp8 battery battery_sp8_sb
        run_stage sp8u4 battery battery_sp8u4_sb
        py="$(find_py)" || { say "SHIPBAT: no python3/python"; exit 8; }
        "$py" - "$OUT_LOCAL" <<'PY'
import os, sys
def kv(p):
    d = {}
    for line in open(p, encoding='utf-8', errors='replace'):
        if '=' in line:
            k, v = line.rstrip('\r\n').split('=', 1)
            d[k] = v
    return d
out = sys.argv[1]
bo = kv(os.path.join(out, 'battery_off_sb.summary.txt'))
same = 1
for r in ('sp8', 'sp8u4'):
    br = kv(os.path.join(out, 'battery_%s_sb.summary.txt' % r))
    ok = (bo.get('BATTERY_OK') == '1' and br.get('BATTERY_OK') == '1'
          and bo.get('BATTERY_PASSED') == br.get('BATTERY_PASSED')
          and bo.get('BATTERY_TOTAL') == br.get('BATTERY_TOTAL')
          and bo.get('BATTERY_FAIL_SHA') == br.get('BATTERY_FAIL_SHA'))
    print('SHIPBAT_BAT %s ok=%d line=%s pass/total=%s/%s fail_sha=%s strict_allpass=%s' % (r, 1 if ok else 0, br.get('BATTERY_LINE'), br.get('BATTERY_PASSED'), br.get('BATTERY_TOTAL'), br.get('BATTERY_FAIL_SHA'), br.get('BATTERY_STRICT_ALLPASS')))
    if not ok:
        same = 0
print('SHIPBAT_ALL_SAME=%d off_line=%s off_pass/total=%s/%s off_strict=%s' % (same, bo.get('BATTERY_LINE'), bo.get('BATTERY_PASSED'), bo.get('BATTERY_TOTAL'), bo.get('BATTERY_STRICT_ALLPASS')))
PY
        say "SHIPBAT_DONE" ;;
    full)
        run_full ;;
    ppl)
        run_ppl_mode ;;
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
say "LOCK_STATE $(sshqn "if [ -e $LOCK ]; then echo held; else echo free; fi" 2>/dev/null | tr -d '\r' | tail -1)"
exit 0
