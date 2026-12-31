#!/bin/bash
# h1491 Q8_0 strip AUTO-floor A/B (32 vs 8) launcher -- Windows dev box,
# run from the builder root:
#   bash docker-gaudi/h1491_ab_launch.sh [quick|rest|full|ppl|list|summary]
#
# Flagless A/B of build_gaudi_p3_ctrl (floor 32) vs build_gaudi_p3_cand
# (floor 8) on the Gaudi card, through docker-gaudi/run_device.sh into TWO
# isolated remote dirs / compose projects (never ~/gaudi-device, never the
# default project):
#   ctrl: ~/gaudi-device-p3fctrl, remote build dir ~/gaudi-device-p3fctrl/build_gaudi
#   cand: ~/gaudi-device-p3fcand, remote build dir ~/gaudi-device-p3fcand/build_gaudi
#   compose projects gaudi-p3fctrl / gaudi-p3fcand
#
# Isolation + mount map (verified in docker-gaudi/run_device.sh and
# docker-gaudi/docker-compose-run.yml, service gaudi-device):
#   * run_device.sh passes NO -p/--project-name to docker compose (grep: none)
#     and docker-compose-run.yml has no top-level `name:`. `--env
#     COMPOSE_PROJECT_NAME=<proj>` lands in `env $_run_envs docker compose ...`
#     (run_device.sh:294-296, 351/369), and compose reads COMPOSE_PROJECT_NAME
#     from the process env, so the project is <proj> (containers
#     <proj>-gaudi-device-run-<hash>, never docker-gaudi-gaudi-device-run-*).
#   * docker-compose-run.yml service gaudi-device volumes (lines 1942-1951):
#       ../build_gaudi:/mnt/build_gaudi:rx   -> $_remote_dir/build_gaudi
#       ../run_logs:/mnt/run_logs:w          -> $_remote_dir/run_logs
#     relative to the compose dir $_remote_dir/docker-gaudi. So staging the
#     GGUF models in $_remote_dir/build_gaudi/models and the PPL corpus in
#     $_remote_dir/run_logs/_assets makes them visible at /mnt/build_gaudi/models
#     and /mnt/run_logs/_assets inside the container. run_device.sh excludes
#     models/ from its sync, so they are hardlinked (cp --reflink=auto fallback
#     only if ln fails) BEFORE the first sync; the sync's cross-name swap
#     carries models/ across.
#   * run_device.sh:374-383 fetches $_remote_dir/run_logs/gaudi/ into
#     <builder>/run_logs/gaudi/device/, so the arm's /mnt/run_logs/gaudi/h1491ab
#     lands at run_logs/gaudi/device/h1491ab/ (arms.tsv, *.summary.txt, logs,
#     _p{8,16,327}.txt).
#   * H1491_AB_TAG / H1491_AB_OUT are NOT in the compose allowlist, so `--env`
#     would silently drop them. They travel in the command instead:
#         -- env H1491_AB_TAG=<tag> H1491_AB_OUT=/mnt/run_logs/gaudi/h1491ab \
#            bash ./h1491_ab_arm.sh <role> <stage>
#     run_device.sh's `-- <cmd>` runs it inside the container's `bash -c`;
#     the string has no ';', '|', '&&' or single quote.
#
# Stages:
#   quick   trace8 on ctrl then cand (assert ctrl ENGAGED=0 & REFUSED32>0,
#           cand ENGAGED>0 & REFUSED8>0 -> [H1491 TRACE GATE] PASS/FAIL), then
#           bench_pp_low (ONE process = -p 8,16,32, 3 rows) ABBA: pair 1
#           ctrl,cand; pair 2 cand,ctrl (4 multi-p processes; each arm 2 runs
#           x -r 5 at pp8/pp16/pp32). Tags: pp_low_{ctrl,cand}_r{1,2}.
#   rest    bench_pp_rest (ONE process = -p 4,24,64, 3 rows) ABBA (4 processes;
#           tags pp_rest_*); bench_tg64 (explicit -p 0 -n 64) ABBA (4
#           processes; tags tg64_*); bench_1b on ctrl then cand; text on ctrl
#           then cand (sha256 compare + non-empty guard; on mismatch print
#           TEXT_MISMATCH_RUN_PPL_NEXT and exit 9 WITHOUT running ppl);
#           battery on cand flagless.
#   full    quick then rest (pauses after quick; `rest` is the no-trace rerun)
#   ppl     llama-perplexity 60x512 on ctrl then cand (run after a mismatch)
#   clean   remove the two lanes' remote run_logs/gaudi/h1491ab/ and the local
#           arms.tsv (only place arms.tsv is ever cleared; otherwise append)
#   list    print the plan
#   summary re-print the summary table from the fetched arms.tsv (aggregates
#           by actual test column, keyed (tag, model, test) so the 3 rows of a
#           grouped run and both ABBA pairs all survive; history of quick and
#           rest is preserved across invocations)
#
# Lock: /tmp/gaudi_card.lock on the card host, acquired ONCE for the whole
# run: lock-absent check + card idle (docker ps -q == 0, ps -eo comm= has no
# test-backend|llama-|gaudi-bringup) -> mkdir -> owner token file -> immediate
# post-mkdir re-check of idle + owner. Released on EXIT/INT/TERM only when the
# owner token matches (rm -f owner then rmdir; never rm -rf). Every ssh is
# `ssh -n`; no pgrep -f. Page cache (models/ + run_logs/ of the lane) is
# dropped before every bench_*/trace8/text/ppl run. KMD reset count
# (`journalctl -k -b --no-pager | grep -c "Successfully finished resetting"`)
# is read fresh under the lock (R0, logged, not hardcoded) and re-checked
# after EVERY stage; any change or unreadable value aborts immediately.
#
# Env: H1491_AB_HOST, H1491_AB_TREE_CTRL, H1491_AB_TREE_CAND,
#      H1491_AB_REMOTE_CTRL, H1491_AB_REMOTE_CAND, H1491_AB_PROJ_CTRL,
#      H1491_AB_PROJ_CAND, H1491_AB_MODELS_SRC, H1491_AB_CORPUS_SRC,
#      H1491_AB_LOCK_WAIT_S (120), H1491_AB_LOCK_POLL_S (10),
#      H1491_AB_TIMEOUT_S (2400), H1491_AB_PPL_TIMEOUT_S (3600).
#
# Exit codes: 0 ok, 1 failed, 2 usage, 3 card busy pre-mkdir, 4 reset count
# unreadable or changed, 5 lock race/busy post-mkdir or lock wait timeout,
# 6 hard fault, 7 summary/log missing, 8 gate FAIL, 9 TEXT_MISMATCH_RUN_PPL_NEXT.
set -u
cd "$(dirname "$0")/.." || exit 1
ROOT="$(pwd)"
_script_dir="$ROOT/docker-gaudi"

MODE="${1:-quick}"
case "$MODE" in
    quick|rest|full|ppl|battery|clean|list|summary) ;;
    *) echo "usage: $0 [quick|rest|full|ppl|battery|clean|list|summary]" >&2; exit 2 ;;
esac

HOST="${H1491_AB_HOST:-chraac@192.168.1.115}"
TREE_CTRL="${H1491_AB_TREE_CTRL:-h:/code/cpp/ml/llama-cpp-qnn-builder/build_gaudi_p3_ctrl}"
TREE_CAND="${H1491_AB_TREE_CAND:-h:/code/cpp/ml/llama-cpp-qnn-builder/build_gaudi_p3_cand}"
REMOTE_CTRL="${H1491_AB_REMOTE_CTRL:-~/gaudi-device-p3fctrl}"
REMOTE_CAND="${H1491_AB_REMOTE_CAND:-~/gaudi-device-p3fcand}"
PROJ_CTRL="${H1491_AB_PROJ_CTRL:-gaudi-p3fctrl}"
PROJ_CAND="${H1491_AB_PROJ_CAND:-gaudi-p3fcand}"
MODELS_SRC="${H1491_AB_MODELS_SRC:-/home/chraac/gaudi-device/build_gaudi/models}"
CORPUS_SRC="${H1491_AB_CORPUS_SRC:-/home/chraac/gaudi-device/run_logs/_card2b_assets/h1363_ppl_corpus.txt}"
LOCK_WAIT_S="${H1491_AB_LOCK_WAIT_S:-120}"
LOCK_POLL_S="${H1491_AB_LOCK_POLL_S:-10}"
ARM_SRC="$_script_dir/h1491_ab_arm.sh"
OUT_LOCAL="run_logs/gaudi/device/h1491ab"
LOCK="/tmp/gaudi_card.lock"
PT_QUICK=(bench_pp_low)
PT_REST=(bench_pp_rest bench_tg64)
FAULT_RE='tpc_hbw_rresp_err|PMMU|completion STALLED|not completed|Compute error|Segmentation fault|device fault|exceeds LUT cache|MOCK launcher|alloc failed'

if [ "$MODE" = list ]; then
    echo "quick: trace8 gate (ctrl, cand); bench_pp_low (-p 8,16,32, ONE process) ABBA x2 pairs = 4 processes (tags pp_low_{ctrl,cand}_r{1,2})"
    echo "rest : bench_pp_rest (-p 4,24,64, ONE process) ABBA = 4 processes; bench_tg64 (-p 0 -n 64) ABBA = 4 processes;"
    echo "       bench_1b ctrl,cand; text ctrl,cand (sha256); battery cand"
    echo "full : quick then rest"
    echo "ppl  : ppl ctrl,cand"
    echo "clean: remove remote <lane>/run_logs/gaudi/h1491ab/ and local arms.tsv (otherwise arms.tsv is append-only)"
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
    local py="" c files=()
    for c in python3 python; do
        if "$c" -c 'import sys; sys.exit(0 if sys.version_info[0] == 3 else 1)' >/dev/null 2>&1; then py="$c"; break; fi
    done
    [ -n "$py" ] || { echo "STOP: no python3/python for the summary" >&2; return 1; }
    # Per-role snapshots (arms_ctrl.tsv, arms_cand.tsv) carry the full history
    # of each lane; arms.tsv is the last-fetched lane file (same rows, deduped).
    for c in "$OUT_LOCAL/arms_ctrl.tsv" "$OUT_LOCAL/arms_cand.tsv" "$OUT_LOCAL/arms.tsv"; do
        [ -s "$c" ] && files+=("$c")
    done
    if [ "${#files[@]}" = 0 ]; then
        echo "STOP: no arms.tsv / arms_<role>.tsv under $OUT_LOCAL" >&2
        return 1
    fi
    "$py" - "${files[@]}" <<'PY' | tee -a "$LOG"
import sys, collections
rows = {}
for path in sys.argv[1:]:
    with open(path, encoding="utf-8", errors="replace") as f:
        hdr = f.readline().rstrip("\r\n").split("\t")
        for line in f:
            p = line.rstrip("\r\n").split("\t")
            if len(p) < len(hdr):
                continue
            r = dict(zip(hdr, p))
            # Key by (tag, model, test): a grouped multi-p run emits 3 rows
            # that share one tag but have distinct test labels, and rows are
            # appended across quick/rest/reruns (never cleared except `clean`).
            # A rerun of the same tag overwrites its own rows only (last wins).
            rows[(r.get("tag", ""), r.get("model", ""), r.get("test", ""))] = r
cells = collections.defaultdict(lambda: {"ctrl": [], "cand": []})
for r in rows.values():
    if not r.get("stage", "").startswith("bench_"):
        continue
    try:
        ts = float(r.get("ts", ""))
    except ValueError:
        continue
    if ts <= 0 or r.get("role") not in ("ctrl", "cand"):
        continue
    cells[(r.get("model", "?"), r.get("test", "?"))][r["role"]].append(ts)
order = {"pp4": 0, "pp8": 1, "pp16": 2, "pp24": 3, "pp32": 4, "pp64": 5, "tg64": 6, "tg16": 7}
keys = sorted(cells.keys(), key=lambda k: (k[0], order.get(k[1], 99), k[1]))
print("SUMMARY arms files=%s cells=%d rowkeys=%d" % (",".join(sys.argv[1:]), len(keys), len(rows)))
widest_ts = -1.0; widest_where = ""; widest_rel = 0.0
min_margin = None; min_where = ""; min_abs = None; min_abs_where = ""
for model, test in keys:
    cs = cells[(model, test)]["ctrl"]; as_ = cells[(model, test)]["cand"]
    if not cs or not as_:
        print("CELL model=%s test=%s MISSING (ctrl_runs=%d cand_runs=%d)" % (model, test, len(cs), len(as_)))
        continue
    cm = sum(cs) / len(cs); am = sum(as_) / len(as_)
    delta = am - cm
    pct = (am / cm - 1.0) * 100.0 if cm > 0 else 0.0
    cdiff = (max(cs) - min(cs)) if len(cs) > 1 else 0.0
    adiff = (max(as_) - min(as_)) if len(as_) > 1 else 0.0
    spread = max(cdiff, adiff)
    margin = abs(delta) - spread
    print("CELL model=%s test=%s ctrl_mean=%.2f cand_mean=%.2f delta_ts=%+.2f delta_pct=%+.2f ctrl_pair_diff=%.2f cand_pair_diff=%.2f pair_spread_ts=%.2f margin_ts=%+.2f ctrl_runs=%d cand_runs=%d" % (model, test, cm, am, delta, pct, cdiff, adiff, spread, margin, len(cs), len(as_)))
    if spread > widest_ts:
        widest_ts = spread; widest_where = "%s/%s" % (model, test)
        widest_rel = 100.0 * spread / cm if cm > 0 else 0.0
    if min_margin is None or margin < min_margin:
        min_margin = margin; min_where = "%s/%s" % (model, test)
    if min_abs is None or abs(delta) < min_abs:
        min_abs = abs(delta); min_abs_where = "%s/%s" % (model, test)
if widest_ts >= 0:
    print("SUMMARY widest_same_arm_pair_spread_ts=%.2f at=%s rel=%.2f%% min_abs_delta_ts=%.2f at=%s min_margin_over_cell_spread_ts=%+.2f at=%s" % (widest_ts, widest_where, widest_rel, min_abs or 0.0, min_abs_where, min_margin, min_where))
    print("SUMMARY margin_over_widest_spread_ts=%+.2f" % ((min_abs or 0.0) - widest_ts))
else:
    print("SUMMARY no bench cells found")
PY
}

if [ "$MODE" = summary ]; then
    summarize
    exit $?
fi

# ------------------------------------------------------------ local gates
[ -f "$ARM_SRC" ] || { echo "gate: missing arm script: $ARM_SRC" >&2; exit 1; }
TREE_CTRL_ABS="$(cd "$TREE_CTRL" 2>/dev/null && pwd)" || { echo "gate: ctrl tree missing: $TREE_CTRL" >&2; exit 1; }
TREE_CAND_ABS="$(cd "$TREE_CAND" 2>/dev/null && pwd)" || { echo "gate: cand tree missing: $TREE_CAND" >&2; exit 1; }
TREE_CTRL_ABS="${TREE_CTRL_ABS%/}"
TREE_CAND_ABS="${TREE_CAND_ABS%/}"
for t in "$TREE_CTRL_ABS" "$TREE_CAND_ABS"; do
    for f in llama-bench llama-cli llama-perplexity test-backend-ops libggml-gaudi.so libscal.so libhl_logger.so kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin; do
        [ -f "$t/$f" ] || { echo "gate: tree lacks $f: $t" >&2; exit 1; }
    done
done

# Stage the arm into BOTH trees (LF only; run_device.sh syncs the tree, not
# docker-gaudi/). The arm is invoked as `bash ./h1491_ab_arm.sh ...`.
stage_arm() {
    local t dst cr
    for t in "$TREE_CTRL_ABS" "$TREE_CAND_ABS"; do
        dst="$t/h1491_ab_arm.sh"
        # Re-copy only when the content differs: a fresh mtime would change
        # run_device.sh --sync-check's tree hash and force a full re-sync.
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
TOKEN="h1491ab_$(hostname 2>/dev/null || echo box)_$$_$(date +%s)"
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
REMOTE_CTRL_ABS=""
REMOTE_CAND_ABS=""
stage_assets() { # <role>: resolve the lane remote dir, hardlink models + corpus
    local role=$1 rdir="" abs="" m
    if [ "$role" = ctrl ]; then rdir="$REMOTE_CTRL"; else rdir="$REMOTE_CAND"; fi
    abs=$(sshqn "mkdir -p $rdir && cd $rdir && pwd" 2>/dev/null | tr -d '\r' | tail -1)
    [ -n "$abs" ] || { say "STOP: cannot resolve remote dir '$rdir'"; return 1; }
    if [ "$role" = ctrl ]; then REMOTE_CTRL_ABS="$abs"; else REMOTE_CAND_ABS="$abs"; fi
    sshqn "mkdir -p '$abs/build_gaudi/models' '$abs/run_logs/_assets' '$abs/run_logs/gaudi/h1491ab'" >/dev/null 2>&1 \
        || { say "STOP: cannot create lane dirs in $abs"; return 1; }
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

# Drop page cache ONLY over this lane's models/ and run_logs/ (the 29 GB GGUF
# is what matters; h1477u4_launch.sh:113-127 pattern, root restricted).
drop_page_cache() { # <role>
    local abs
    if [ "$1" = ctrl ]; then abs="$REMOTE_CTRL_ABS"; else abs="$REMOTE_CAND_ABS"; fi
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
    [ -n "$to" ] || to="${H1491_AB_TIMEOUT_S:-2400}"
    if [ "$role" = ctrl ]; then
        tree="$TREE_CTRL_ABS"; rdir="$REMOTE_CTRL"; proj="$PROJ_CTRL"
    else
        tree="$TREE_CAND_ABS"; rdir="$REMOTE_CAND"; proj="$PROJ_CAND"
    fi
    clog="$OUT_LOCAL/${tag}.run_device.log"
    say "RUN_DEVICE stage=$stage role=$role tag=$tag tree=$tree remote=$rdir project=$proj"
    timeout "$to" bash "$_script_dir/run_device.sh" --host "$HOST" \
        --remote-dir "$rdir" --build-dir "$tree" \
        --env "COMPOSE_PROJECT_NAME=$proj" \
        --sync-check \
        -- env "H1491_AB_TAG=$tag" "H1491_AB_OUT=/mnt/run_logs/gaudi/h1491ab" \
        bash ./h1491_ab_arm.sh "$role" "$stage" \
        > "$clog" 2>&1 || rc=$?
    return "$rc"
}

run_stage() { # <role> <stage> <tag> [timeout_s]
    local role=$1 stage=$2 tag=$3 to=${4:-}
    local sum="$OUT_LOCAL/${tag}.summary.txt" rc=0 rc_arm r1 kq8 kb kt fault why lf n local_fault=0
    case "$stage" in
        bench_*|trace8|text|ppl)
            drop_page_cache "$role" || say "WARN: page-cache drop failed role=$role" ;;
    esac
    say "ARM_START stage=$stage role=$role tag=$tag resets_before=$R0"
    run_arm "$role" "$stage" "$tag" "$to" || rc=$?
    # Each lane has its OWN remote <lane>/run_logs/gaudi/h1491ab/arms.tsv (its
    # full history), but run_device.sh fetches both lanes into the same local
    # dir, so the second lane's arms.tsv would overwrite the first's. Snapshot
    # the just-fetched file per role (rows filtered by the role column) for the
    # summary; the per-role snapshots survive across quick/rest until `clean`.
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
    kb="$(sum_val "$sum" KNOB_BATCH)"
    kt="$(sum_val "$sum" KNOB_TIMING)"
    fault="$(sum_val "$sum" FAULT_LINES)"
    # ---- local fault scan of the fetched raw logs (never the launch/console)
    for lf in "$OUT_LOCAL/${tag}".*.log "$OUT_LOCAL/${tag}.log"; do
        [ -f "$lf" ] || continue
        case "$lf" in *.run_device.log) continue ;; esac
        n=$(grep -acE "$FAULT_RE" "$lf" 2>/dev/null || true); n=$(printf '%s' "${n:-0}" | tr -d '\r')
        local_fault=$(( local_fault + ${n:-0} ))
    done
    why=""
    [ "$rc" = 0 ] || why="$why run_device_rc=$rc"
    [ "$rc_arm" = 0 ] || why="$why arm_rc=${rc_arm:-missing}"
    [ "$kq8" = "(unset)" ] || why="$why knob_q8kxn=${kq8:-missing}"
    [ "$kb" = "1" ] || why="$why knob_batch=${kb:-missing}"
    [ "$kt" = "1" ] || why="$why knob_timing=${kt:-missing}"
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
        case "$why" in *fault_lines*) exit 6 ;; esac
        if [ "$rc" != 0 ]; then exit "$rc"; fi
        exit 8
    fi
    # ---- stage-specific gates
    case "$stage" in
        bench_pp4|bench_pp8|bench_pp16|bench_pp24|bench_pp32|bench_pp64|bench_tg64)
            local ts; ts="$(sum_val "$sum" RESULT_TS)"
            if ! ts_num "$ts" || ! awk -v t="$ts" 'BEGIN{exit !(t>0)}'; then
                say "GATE $tag FAIL: RESULT_TS='${ts:-missing}'"; exit 8
            fi ;;
        bench_pp_low|bench_pp_rest)
            # grouped multi-p: ONE process, 3 rows with real labels.
            local want_tests t nres nmatch=0
            if [ "$stage" = bench_pp_low ]; then want_tests="pp8 pp16 pp32"; else want_tests="pp4 pp24 pp64"; fi
            nres=$(grep -ac '^RESULT sub=' "$sum" 2>/dev/null || true); nres=$(printf '%s' "${nres:-0}" | tr -d '\r')
            if [ "$nres" != 3 ]; then say "GATE $tag FAIL: $stage RESULT lines $nres != 3"; exit 8; fi
            for t in $want_tests; do
                if grep -q "^RESULT sub=$t test=$t ts=[0-9]" "$sum" 2>/dev/null; then
                    nmatch=$(( nmatch + 1 ))
                else
                    say "GATE $tag FAIL: $stage missing/invalid RESULT line for $t"
                fi
            done
            if [ "$nmatch" != 3 ]; then exit 8; fi
            if grep -q '^RESULT sub=.* ts=-' "$sum" 2>/dev/null; then say "GATE $tag FAIL: $stage empty ts row"; exit 8; fi ;;
        bench_1b)
            local nres; nres=$(grep -ac '^RESULT sub=' "$sum" 2>/dev/null || true); nres=$(printf '%s' "${nres:-0}" | tr -d '\r')
            if [ "$nres" != 4 ]; then say "GATE $tag FAIL: bench_1b RESULT lines $nres != 4"; exit 8; fi
            if grep -q '^RESULT sub=.* ts=-' "$sum" 2>/dev/null; then say "GATE $tag FAIL: bench_1b empty ts"; exit 8; fi ;;
        trace8)
            local e r32 r8
            e="$(sum_val "$sum" TRACE8_ENGAGED)"; r32="$(sum_val "$sum" TRACE8_REFUSED32)"; r8="$(sum_val "$sum" TRACE8_REFUSED8)"
            case "$e$r32$r8" in ''|*[!0-9]*) say "GATE $tag FAIL: trace8 tokens missing (eng=$e r32=$r32 r8=$r8)"; exit 8 ;; esac ;;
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
    esac
    say "ARM_END stage=$stage role=$role tag=$tag rc=$rc_arm resets=$R0->$r1 ok"
    return 0
}

# ------------------------------------------------------------ stage plans
trace_gate() {
    run_stage ctrl trace8 trace8_ctrl
    run_stage cand trace8 trace8_cand
    local ce cr32 cr8 ke kr32 kr8 ok=1 v
    ce="$(sum_val "$OUT_LOCAL/trace8_ctrl.summary.txt" TRACE8_ENGAGED)"
    cr32="$(sum_val "$OUT_LOCAL/trace8_ctrl.summary.txt" TRACE8_REFUSED32)"
    cr8="$(sum_val "$OUT_LOCAL/trace8_ctrl.summary.txt" TRACE8_REFUSED8)"
    ke="$(sum_val "$OUT_LOCAL/trace8_cand.summary.txt" TRACE8_ENGAGED)"
    kr32="$(sum_val "$OUT_LOCAL/trace8_cand.summary.txt" TRACE8_REFUSED32)"
    kr8="$(sum_val "$OUT_LOCAL/trace8_cand.summary.txt" TRACE8_REFUSED8)"
    for v in "$ce" "$cr32" "$cr8" "$ke" "$kr32" "$kr8"; do
        case "$v" in ''|*[!0-9]*) ok=0 ;; esac
    done
    if [ "$ok" = 1 ]; then
        [ "$ce" = 0 ] || ok=0
        [ "$cr32" -gt 0 ] || ok=0
        [ "$ke" -gt 0 ] || ok=0
        [ "$kr8" -gt 0 ] || ok=0
    fi
    local msg="ctrl(engaged=${ce:-?} refused32=${cr32:-?} refused8=${cr8:-?}) cand(engaged=${ke:-?} refused32=${kr32:-?} refused8=${kr8:-?})"
    say "TRACE8 ctrl: $(grep -a '^TRACE8_' "$OUT_LOCAL/trace8_ctrl.summary.txt" 2>/dev/null | tr '\n' ' ')"
    say "TRACE8 cand: $(grep -a '^TRACE8_' "$OUT_LOCAL/trace8_cand.summary.txt" 2>/dev/null | tr '\n' ' ')"
    if [ "$ok" = 1 ]; then
        say "[H1491 TRACE GATE] PASS $msg"
    else
        say "[H1491 TRACE GATE] FAIL $msg"
        exit 8
    fi
}

run_abba_cells() { # <bench stage>...: pair1 ctrl,cand; pair2 cand,ctrl
    local pt base c a
    for pt in "$@"; do
        base="${pt#bench_}"
        run_stage ctrl "$pt" "${base}_ctrl_r1"
        run_stage cand "$pt" "${base}_cand_r1"
        run_stage cand "$pt" "${base}_cand_r2"
        run_stage ctrl "$pt" "${base}_ctrl_r2"
    done
}

run_text_compare() {
    run_stage ctrl text text_ctrl
    run_stage cand text text_cand
    local p csha asha lc la lcb lac mismatch=0
    local sc="$OUT_LOCAL/text_ctrl.summary.txt" sa="$OUT_LOCAL/text_cand.summary.txt"
    local linc lina
    linc="$(grep -a '^TEXT_SHA ' "$sc" 2>/dev/null | tail -1 | tr -d '\r')"
    lina="$(grep -a '^TEXT_SHA ' "$sa" 2>/dev/null | tail -1 | tr -d '\r')"
    say "TEXT ctrl $linc"
    say "TEXT cand $lina"
    for p in 8 16 327; do
        for c in ctrl cand; do
            if [ ! -s "$OUT_LOCAL/text_${c}_p${p}.txt" ]; then
                say "STOP: text missing/empty: $OUT_LOCAL/text_${c}_p${p}.txt"
                exit 8
            fi
        done
        csha=$(printf '%s\n' "$linc" | tr ' ' '\n' | sed -n "s/^prompt${p}=//p")
        asha=$(printf '%s\n' "$lina" | tr ' ' '\n' | sed -n "s/^prompt${p}=//p")
        lc=$(sha256sum "$OUT_LOCAL/text_ctrl_p${p}.txt" | awk '{print $1}')
        la=$(sha256sum "$OUT_LOCAL/text_cand_p${p}.txt" | awk '{print $1}')
        lcb=$(wc -c < "$OUT_LOCAL/text_ctrl_p${p}.txt" | tr -d ' ')
        lac=$(wc -c < "$OUT_LOCAL/text_cand_p${p}.txt" | tr -d ' ')
        if [ -z "$csha" ] || [ -z "$asha" ] || [ "$csha" != "$lc" ] || [ "$asha" != "$la" ]; then
            say "STOP: TEXT_SHA mismatch vs local files prompt=$p ctrl(sum=$csha local=$lc) cand(sum=$asha local=$la)"
            exit 8
        fi
        if [ "$lcb" -le 0 ] || [ "$lac" -le 0 ]; then
            say "STOP: text empty prompt=$p ctrl_bytes=$lcb cand_bytes=$lac"
            exit 8
        fi
        if [ "$csha" = "$asha" ]; then
            say "TEXT_SAME prompt$p sha256=$csha bytes ctrl=$lcb cand=$lac"
        else
            mismatch=1
            say "TEXT_DIFF prompt$p ctrl_sha=$csha($lcb) cand_sha=$asha($lac)"
        fi
    done
    if [ "$mismatch" = 0 ]; then
        say "TEXT_MATCH prompt8 prompt16 prompt327 all sha256 equal"
    else
        say "TEXT_MISMATCH_RUN_PPL_NEXT"
        exit 9
    fi
}

run_rest_cells() {
    run_abba_cells "${PT_REST[@]}"
    run_stage ctrl bench_1b 1b_ctrl_r1
    run_stage cand bench_1b 1b_cand_r1
    run_text_compare
    run_stage cand battery battery_cand
}

run_ppl() {
    run_stage ctrl ppl ppl_ctrl "${H1491_AB_PPL_TIMEOUT_S:-3600}"
    run_stage cand ppl ppl_cand "${H1491_AB_PPL_TIMEOUT_S:-3600}"
    say "PPL_FINAL ctrl=$(sum_val "$OUT_LOCAL/ppl_ctrl.summary.txt" PPL_FINAL) line=$(sum_val "$OUT_LOCAL/ppl_ctrl.summary.txt" PPL_FINAL_LINE)"
    say "PPL_FINAL cand=$(sum_val "$OUT_LOCAL/ppl_cand.summary.txt" PPL_FINAL) line=$(sum_val "$OUT_LOCAL/ppl_cand.summary.txt" PPL_FINAL_LINE)"
}

# ------------------------------------------------------------ clean
do_clean() {
    local role abs
    for role in ctrl cand; do
        if [ "$role" = ctrl ]; then abs="$REMOTE_CTRL_ABS"; else abs="$REMOTE_CAND_ABS"; fi
        sshqn "rm -rf '$abs/run_logs/gaudi/h1491ab' && mkdir -p '$abs/run_logs/gaudi/h1491ab'" >/dev/null 2>&1 \
            || { say "STOP: clean failed role=$role ($abs)"; return 1; }
        say "CLEAN role=$role removed $abs/run_logs/gaudi/h1491ab"
    done
    rm -f "$OUT_LOCAL/arms.tsv" "$OUT_LOCAL"/arms_*.tsv
    say "CLEAN local removed $OUT_LOCAL/arms.tsv $OUT_LOCAL/arms_*.tsv"
    return 0
}

# ------------------------------------------------------------ main
say "START mode=$MODE host=$HOST ctrl=$TREE_CTRL_ABS@$PROJ_CTRL cand=$TREE_CAND_ABS@$PROJ_CAND"
lock_acquire || exit 5
R0="$(reset_count)"
case "$R0" in
    ''|*[!0-9]*) say "STOP: cannot read reset count R0='$R0'"; exit 4 ;;
esac
say "RESETS R0=$R0 (logged only; expected 2)"
stage_assets ctrl || exit 1
stage_assets cand || exit 1

case "$MODE" in
    clean)
        do_clean || exit 1
        say "DONE mode=clean"
        lock_release
        exit 0 ;;
    quick)
        trace_gate
        run_abba_cells "${PT_QUICK[@]}"
        summarize ;;
    rest)
        run_rest_cells
        summarize ;;
    full)
        trace_gate
        run_abba_cells "${PT_QUICK[@]}"
        run_rest_cells
        summarize ;;
    ppl)
        run_ppl ;;
    battery)
        run_stage cand battery battery_cand ;;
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
