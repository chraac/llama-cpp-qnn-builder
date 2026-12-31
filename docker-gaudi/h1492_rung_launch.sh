#!/bin/bash
# h1492_rung_launch.sh -- dev-box launcher for the h1492 model-free Q8 strip
# widen-store / A-cast parts rung ladder (gemm-optimization-phase3 Item 1;
# rung q8_strip_profile ported in llama.cpp-p3-item1).
#
# Runs on the Windows dev box from the builder root:
#   bash docker-gaudi/h1492_rung_launch.sh <smoke|main|cast|secondary|all>
#
#   smoke      1 process: 17408x5120 n_tok=32 runs=5 warmup=2, baseline
#              store_parts=1 cast_parts=1 shipped, arms store,chain_hbm
#   main       17408x5120, n_tok 2,32,128,512, runs=20 warmup=5: 3 interleaved
#              passes (p1 forward, p2 reverse, p3 forward) x 8 configs =
#              24 fresh gaudi-bringup processes (base shipped + base unroll +
#              store_parts {4,8,24} x body {shipped,unroll})
#   cast       17408x5120: 3 passes (c1/c2/c3) x 4 configs (cast_parts
#              {1,4,8,24} at store_parts=1 shipped, arms cast,chain_hbm) =
#              12 processes
#   secondary  5120x17408: 3 passes (s1/s2/s3) x 4 configs (base shipped,
#              store_parts=8 shipped/unroll, cast_parts=8) = 12 processes
#   all        main, then cast, then secondary in ONE container call (48 cells)
#
# One `run_device.sh -- bash ./h1492_rung_arm.sh stage <stage>` call runs the
# whole cell loop inside the container: one tree sync, one container startup,
# and ONE continuous hold of /tmp/gaudi_card.lock for the whole ladder. The arm
# script re-enters its `cell` mode as a child per cell (one fresh
# `gaudi-bringup q8_strip_profile` process per cell) and aborts the loop on the
# first HANG (rc 42) / FAULT (rc 43) / gate FAIL (rc 1), recording STAGE_OK or
# STAGE_FAIL in /mnt/run_logs/gaudi/h1492rung/status.txt.
#
# Plumbing verified by reading docker-gaudi/run_device.sh and
# docker-gaudi/docker-compose-run.yml:
#   * --build-dir (run_device.sh:80-92): an absolute path is used as is and
#     normalised with `cd <dir> && pwd`; the tree basename need not be
#     build_gaudi -- _sync_to (run_device.sh:191-215) archives the source
#     under its own basename, renames the remote top-level entry to the
#     destination basename build_gaudi/ (_swap), so build_gaudi_p3_item1 lands
#     at <remote-dir>/build_gaudi on the card host.
#   * compose (docker-compose-run.yml:869, 1942-1954): service gaudi-device
#     mounts ../build_gaudi:/mnt/build_gaudi:rx and ../run_logs:/mnt/run_logs:w
#     relative to the compose file dir <remote-dir>/docker-gaudi, so the
#     container sees <remote-dir>/build_gaudi as /mnt/build_gaudi (cwd,
#     LD_LIBRARY_PATH) and <remote-dir>/run_logs as /mnt/run_logs
#     (RUN_LOG_PATH=/mnt/run_logs).
#   * isolation: --remote-dir ~/gaudi-device-p3item1; docker-compose-run.yml
#     has no top-level `name:` and run_device.sh passes no -p, so
#     --env COMPOSE_PROJECT_NAME=gaudi-p3item1 (forwarded through
#     `env $_run_envs docker compose`, run_device.sh:290-296, 351) selects an
#     isolated compose project. Shared ~/gaudi-device is never touched.
#   * log fetch (run_device.sh:376-383 + _sync_from:217-227): remote
#     <remote-dir>/run_logs/gaudi/ (the container's /mnt/run_logs/gaudi/) is
#     pulled into <builder>/run_logs/gaudi/device/, so the ladder's
#     /mnt/run_logs/gaudi/h1492rung/ lands locally at
#     run_logs/gaudi/device/h1492rung/ (rows.tsv, status.txt,
#     <pass>_<cell>.log). run_device.sh:342-361 also captures the arm script's
#     stdout at /mnt/run_logs/gaudi/<cmd>.<rev>.log (fetched beside it).
#   * `-- <cmd>` is embedded unquoted in the remote `bash -c '...'` string
#     (run_device.sh:351-361), so it carries no ';', '|' or single quotes:
#     `bash ./h1492_rung_arm.sh stage <stage>` (container cwd /mnt/build_gaudi).
#
# Lock: /tmp/gaudi_card.lock on the card host. Before mkdir: lock absent AND
# `docker ps -q` == 0 AND `ps -eo comm=` free of test-backend/llama-*/
# gaudi-bringup. Atomic mkdir, owner token file inside, immediate re-check.
# Release removes ONLY our own owner file then rmdir (OUR_LOCK guard, trap on
# EXIT/INT/TERM; never rm -rf the lock dir; ssh -n everywhere; never pgrep -f).
# Resets: R0 = `journalctl -k -b` reset count before the run (expected 2,
# reported), R1 right after run_device returns; R1 != R0 aborts (exit 4).
#
# After the lock is released the local Python summary reads the fetched
# rows.tsv/status.txt and prints the per-config medians (median of pass
# medians), drops vs the same-run baseline, store GB/s (bytes = 6*N*n_tok),
# and the pre-registered bar on main 17408x5120 n_tok=512:
#   best store <= 250 us AND its chain_hbm AND chain drops >= 25 % vs the
#   same-run baseline AND n_tok=32 not worse than the widest baseline pass
#   spread -> H1492_RUNG_BAR: PASS/FAIL (saved to summary.txt).
#
# Exit codes: 0 ok; 1 gate/bar FAIL or arm run failed; 2 bad usage / local pin
# failure; 3 lock present / card busy / ssh probe failed; 4 reset count
# unreadable or R1 != R0; 5 busy on the post-mkdir re-check; 42 HANG from the
# arm script; otherwise run_device.sh's exit status.
set -u

cd "$(dirname "$0")/.." || exit 1
STAGE="${1:-}"
case "$STAGE" in
    smoke|main|cast|secondary|all) ;;
    *)
        echo "usage: bash docker-gaudi/h1492_rung_launch.sh <smoke|main|cast|secondary|all>" >&2
        exit 2 ;;
esac

HOST="${H1492_HOST:-chraac@192.168.1.115}"
REMOTE_DIR="${H1492_REMOTE_DIR:-~/gaudi-device-p3item1}"
BUILD_DIR="${H1492_BUILD_DIR:-h:/code/cpp/ml/llama-cpp-qnn-builder/build_gaudi_p3_item1}"
PROJECT="${H1492_PROJECT:-gaudi-p3item1}"
LOCK="/tmp/gaudi_card.lock"
OWNER="h1492-rung-$$-$(date +%s)"
ARM_LOCAL="docker-gaudi/h1492_rung_arm.sh"
OUT_ROOT="${H1492_OUT_ROOT:-run_logs/gaudi/device/h1492rung}"
RESET_EXPECT=2

PIN_BRINGUP="03d48e5c0393ee2692f5114534e547b0"
PIN_LIBGAUDI="482169ebc874a847eccbb628a27046a2"
REQ_FILES="gaudi-bringup test-backend-ops libggml-gaudi.so libscal.so libhl_logger.so kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin kernels/dequant_q8_0_f16_gaudi2.o kernels/cast_f32_to_f16_gaudi2.o kernels/cast_f16_to_f32_gaudi2.o kernels/cast_f16_to_f32_u4_gaudi2.o"

rssh() { ssh -n -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }
md5_of() { md5sum "$1" 2>/dev/null | awk '{print $1}' | tr -d '\r\n'; }

# ------------------------------------------------------------- local pins
[ -f "$ARM_LOCAL" ] || { echo "missing arm script: $ARM_LOCAL" >&2; exit 2; }
mkdir -p "$BUILD_DIR" || { echo "cannot create build dir: $BUILD_DIR" >&2; exit 2; }
bad=0
for rel in $REQ_FILES; do
    [ -f "$BUILD_DIR/$rel" ] || { echo "LOCAL MISSING $rel ($BUILD_DIR)" >&2; bad=$((bad + 1)); }
done
got="$(md5_of "$BUILD_DIR/gaudi-bringup")"
[ "$got" = "$PIN_BRINGUP" ] || { echo "LOCAL PIN MISMATCH gaudi-bringup: actual=$got pinned=$PIN_BRINGUP" >&2; bad=$((bad + 1)); }
got="$(md5_of "$BUILD_DIR/libggml-gaudi.so")"
[ "$got" = "$PIN_LIBGAUDI" ] || { echo "LOCAL PIN MISMATCH libggml-gaudi.so: actual=$got pinned=$PIN_LIBGAUDI" >&2; bad=$((bad + 1)); }
for tok in 'Q8PROF BITCHECK' 'GAUDI_PROF_STORE_PARTS' 'GAUDI_PROF_CAST_PARTS'; do
    grep -aq "$tok" "$BUILD_DIR/gaudi-bringup" 2>/dev/null || { echo "LOCAL MISSING token '$tok' in gaudi-bringup" >&2; bad=$((bad + 1)); }
done
[ "$bad" = 0 ] || { echo "STOP: local tree ($BUILD_DIR) failed pin checks ($bad problems)" >&2; exit 2; }

# ------------------------------------------------------------- stage arm script
cp "$ARM_LOCAL" "$BUILD_DIR/h1492_rung_arm.sh" || exit 2
sed -i 's/\r$//' "$BUILD_DIR/h1492_rung_arm.sh" || exit 2
chmod +x "$BUILD_DIR/h1492_rung_arm.sh" 2>/dev/null || true
staged_cr="$(tr -cd '\r' < "$BUILD_DIR/h1492_rung_arm.sh" | wc -c | tr -d ' ')"
src_cr="$(tr -cd '\r' < "$ARM_LOCAL" | wc -c | tr -d ' ')"
if [ "$staged_cr" != 0 ] || [ "$src_cr" != 0 ]; then
    echo "arm script CR bytes: src=$src_cr staged=$staged_cr (want 0/0)" >&2
    exit 2
fi
sm="$(md5_of "$ARM_LOCAL")"; tm="$(md5_of "$BUILD_DIR/h1492_rung_arm.sh")"
if [ "$sm" != "$tm" ]; then
    echo "staged arm script md5 mismatch: src=$sm staged=$tm" >&2
    exit 2
fi
echo "staged arm script: $BUILD_DIR/h1492_rung_arm.sh (CR=0 md5=$tm)"

# ------------------------------------------------------------- lock handling
OUR_LOCK=0
release_lock() {
    [ "$OUR_LOCK" = 1 ] || return 0
    local cur
    cur="$(rssh "cat $LOCK/owner 2>/dev/null" 2>/dev/null | tr -d '\r\n ')"
    if [ "$cur" = "$OWNER" ]; then
        # owner file then rmdir only -- never rm -rf the lock dir
        rssh "rm -f $LOCK/owner && rmdir $LOCK" 2>/dev/null
        echo "lock released: $LOCK"
    else
        echo "lock NOT released: owner='$cur' ours='$OWNER'" >&2
    fi
    OUR_LOCK=0
    return 0
}
trap release_lock EXIT
trap 'release_lock; exit 130' INT TERM

# 0 = busy, 1 = idle, 2 = ssh probe failed
card_busy() {
    local out docker_n procs
    out="$(rssh "echo DOCKER=\$(docker ps -q 2>/dev/null | tr -d '\r' | grep -c . || true); echo PROCS=\$(ps -eo comm= 2>/dev/null | tr -d '\r' | grep -cE 'test-backend|llama-|gaudi-bringup' || true)" 2>/dev/null | tr -d '\r')"
    docker_n="$(printf '%s\n' "$out" | sed -n 's/^DOCKER=//p')"
    procs="$(printf '%s\n' "$out" | sed -n 's/^PROCS=//p')"
    if [ -z "$docker_n" ] || [ -z "$procs" ]; then
        echo "card probe failed: '$out'" >&2
        return 2
    fi
    if [ "$docker_n" != 0 ] || [ "$procs" != 0 ]; then
        echo "card busy: docker_containers=$docker_n procs=$procs" >&2
        return 0
    fi
    return 1
}

reset_count() {
    rssh "journalctl -k -b --no-pager 2>/dev/null | tr -d '\r' | grep -c 'Successfully finished resetting' || true" 2>/dev/null | tr -d '\r\n '
}

# ------------------------------------------------------------- acquire lock
lock_rc=0
rssh "test -e $LOCK" 2>/dev/null || lock_rc=$?
case "$lock_rc" in
    0) echo "lock present: $LOCK on $HOST -- another card run is active; failing fast" >&2; exit 3 ;;
    1) ;;
    *) echo "lock probe failed (ssh rc=$lock_rc)" >&2; exit 3 ;;
esac

busy_rc=1
card_busy || busy_rc=$?
if [ "$busy_rc" != 1 ]; then
    echo "pre-acquire card check failed/busy (rc=$busy_rc)" >&2
    exit 3
fi

# tight acquire: no sleep between the checks and mkdir
if ! rssh "mkdir $LOCK" 2>/dev/null; then
    echo "lock mkdir failed (race?): $LOCK" >&2
    exit 3
fi
OUR_LOCK=1
if ! rssh "echo '$OWNER' > $LOCK/owner" 2>/dev/null; then
    echo "cannot write lock owner; releasing" >&2
    release_lock
    exit 3
fi

# immediate post-mkdir re-check (if busy: release and exit 5)
busy_rc=1
card_busy || busy_rc=$?
if [ "$busy_rc" != 1 ]; then
    echo "post-mkdir re-check failed/busy (rc=$busy_rc); releasing lock" >&2
    release_lock
    exit 5
fi
echo "lock acquired: $LOCK owner=$OWNER"

# ------------------------------------------------------------- reset count R0
R0="$(reset_count)"
case "$R0" in
    ''|*[!0-9]*) echo "cannot read reset count R0='$R0'" >&2; release_lock; exit 4 ;;
esac
if [ "$R0" != "$RESET_EXPECT" ]; then
    echo "WARN: reset count R0=$R0 differs from fresh baseline $RESET_EXPECT (continuing; R1 must equal R0)" >&2
fi
echo "reset count R0=$R0 (expect $RESET_EXPECT)"

# clear old ladder logs ONLY inside the isolated remote dir
rssh "rm -f $REMOTE_DIR/run_logs/gaudi/h1492rung/*.log $REMOTE_DIR/run_logs/gaudi/h1492rung/rows.tsv $REMOTE_DIR/run_logs/gaudi/h1492rung/status.txt $REMOTE_DIR/run_logs/gaudi/h1492rung/summary.txt" 2>/dev/null || true

# ------------------------------------------------------------- run the ladder
echo "--- running stage=$STAGE inside the device container (one lock hold) ---"
rd_rc=0
timeout 1800 ./docker-gaudi/run_device.sh --host "$HOST" --remote-dir "$REMOTE_DIR" \
    --build-dir "$BUILD_DIR" --env "COMPOSE_PROJECT_NAME=$PROJECT" \
    -- bash ./h1492_rung_arm.sh stage "$STAGE"
rd_rc=$?
echo "run_device rc=$rd_rc"

# ------------------------------------------------------------- reset count R1
R1="$(reset_count)"
case "$R1" in
    ''|*[!0-9]*) echo "cannot read reset count R1='$R1'" >&2; release_lock; exit 4 ;;
esac
if [ "$R1" != "$R0" ]; then
    echo "RESET COUNT CHANGED: R0=$R0 R1=$R1 (device reset during ladder)" >&2
    release_lock
    exit 4
fi
echo "reset count R1=$R1 == R0 OK"

release_lock

# ------------------------------------------------------------- local summary
mkdir -p "$OUT_ROOT" 2>/dev/null || true
if ! [ -s "$OUT_ROOT/rows.tsv" ] && ! [ -f "$OUT_ROOT/status.txt" ]; then
    echo "h1492_rung_launch: no fetched rows.tsv/status.txt under $OUT_ROOT (rd_rc=$rd_rc)" >&2
    if [ "$rd_rc" != 0 ]; then exit "$rd_rc"; fi
    exit 1
fi

PY=""
if command -v python >/dev/null 2>&1; then PY=python
elif command -v python3 >/dev/null 2>&1; then PY=python3
fi
SUM_RC=0
if [ -z "$PY" ]; then
    echo "h1492_rung_launch: no python found for the local summary" >&2
    SUM_RC=2
else
    "$PY" -I - "$STAGE" "$OUT_ROOT" <<'PY' | tee "$OUT_ROOT/summary.txt"
import os
import sys

stage = sys.argv[1]
out_root = sys.argv[2]
rows_path = os.path.join(out_root, "rows.tsv")
status_path = os.path.join(out_root, "status.txt")

SHAPE = {
    "main": (17408, 5120),
    "cast": (17408, 5120),
    "secondary": (5120, 17408),
    "smoke": (17408, 5120),
}
BASE_CELL = {
    "main": "base_shipped",
    "cast": "cp1_shipped",
    "secondary": "base_shipped",
    "smoke": "base_shipped",
}
EXPECT_ROWS = {"smoke": 2, "main": 312, "cast": 96, "secondary": 144}
EXPECT_PASSES = {"smoke": 1, "main": 3, "cast": 3, "secondary": 3}


def stage_of(pass_id):
    if pass_id.startswith("sm"):
        return "smoke"
    if pass_id.startswith("p"):
        return "main"
    if pass_id.startswith("c"):
        return "cast"
    if pass_id.startswith("s"):
        return "secondary"
    return "other"


def read_status():
    out = []
    if os.path.exists(status_path):
        with open(status_path, "r", encoding="utf-8", errors="replace") as f:
            for ln in f:
                ln = ln.strip()
                if ln:
                    out.append(ln)
    return out


def read_rows():
    rows = []
    if not os.path.exists(rows_path):
        return rows
    with open(rows_path, "r", encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.rstrip("\r\n")
            if not ln.strip():
                continue
            parts = ln.split("\t")
            if parts[0] == "cell":
                continue
            if len(parts) < 11:
                print("H1492_ROWS_WARN: short row: " + ln[:160])
                continue
            try:
                rows.append({
                    "cell": parts[0], "pass": parts[1], "arm": parts[2],
                    "n_tok": int(parts[3]), "parts_store": int(parts[4]),
                    "parts_cast": int(parts[5]), "cast_body": parts[6],
                    "median_us": float(parts[7]), "min_us": float(parts[8]),
                    "max_us": float(parts[9]), "bitcheck_pass": int(parts[10]),
                })
            except ValueError:
                print("H1492_ROWS_WARN: malformed row: " + ln[:160])
    return rows


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return None
    if n % 2 == 1:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def analyze(stg, rows):
    rs = [r for r in rows if stage_of(r["pass"]) == stg]
    configs = []
    meta = {}
    data = {}
    for r in rs:
        c = r["cell"]
        if c not in meta:
            meta[c] = (r["parts_store"], r["parts_cast"], r["cast_body"])
            configs.append(c)
        data.setdefault((c, r["n_tok"], r["arm"]), {})[r["pass"]] = r["median_us"]
    stats = {}
    for k in data:
        pd = data[k]
        vals = list(pd.values())
        med = median(vals)
        stats[k] = {
            "median": med,
            "npass": len(vals),
            "min": min(vals),
            "max": max(vals),
            "spread_pct": ((max(vals) - min(vals)) / med * 100.0) if med and med > 0 else 0.0,
            "passes": pd,
        }
    return rs, configs, meta, stats


def fnum(v, w=10, p=3):
    if v is None:
        return f"{'n/a':>{w}}"
    return f"{v:>{w}.{p}f}"


def print_table(stg, configs, meta, stats):
    n_rows, k_cols = SHAPE[stg]
    base = BASE_CELL[stg]
    ntoks = sorted({k[1] for k in stats})
    arms_order = ["null", "cast", "dequant", "mme", "store", "chain", "chain_hbm"]
    print("")
    print(f"--- {stg} stage: shape={n_rows}x{k_cols} configs={len(configs)} n_tok={ntoks} ---")
    print(f"{'config':<14} {'n_tok':>5} {'arm':<10} {'median_us':>10} {'base_us':>10} {'drop%':>8} {'spread%':>8} {'store_GBs':>9} {'passes'}")
    for c in configs:
        for nt in ntoks:
            arms = [a for a in arms_order if (c, nt, a) in stats]
            arms += sorted(a for (cc, n2, a) in stats if cc == c and n2 == nt and a not in arms)
            for arm in arms:
                st = stats[(c, nt, arm)]
                bst = stats.get((base, nt, arm))
                base_us = bst["median"] if bst else None
                drop = ((base_us - st["median"]) / base_us * 100.0) if (base_us and base_us > 0) else None
                if arm == "store" and st["median"] and st["median"] > 0:
                    gbs = f"{6 * n_rows * nt / (st['median'] * 1e3):>9.2f}"
                else:
                    gbs = f"{'':>9}"
                print(f"{c:<14} {nt:>5} {arm:<10} {st['median']:>10.3f} {fnum(base_us,10)} {fnum(drop,8,2)} {st['spread_pct']:>8.2f} {gbs} {st['npass']}")


def evaluate_main_bar(meta, stats):
    n_rows, _ = SHAPE["main"]
    nt = 512
    base = BASE_CELL["main"]
    b_store = stats.get((base, nt, "store"))
    b_chb = stats.get((base, nt, "chain_hbm"))
    b_chain = stats.get((base, nt, "chain"))
    cands = []
    for c in meta:
        if c == base:
            continue
        st = stats.get((c, nt, "store"))
        if st and st["median"] is not None:
            cands.append((st["median"], c))
    print("")
    if not cands or b_store is None:
        print("H1492_RUNG_BAR: FAIL (missing store rows at 17408x5120 n_tok=512)")
        return 1
    cands.sort()
    best_us, best_c = cands[0]
    best_chb = stats.get((best_c, nt, "chain_hbm"))
    best_chain = stats.get((best_c, nt, "chain"))
    b_store_us = b_store["median"]
    drop_store = (b_store_us - best_us) / b_store_us * 100.0
    drop_chb = ((b_chb["median"] - best_chb["median"]) / b_chb["median"] * 100.0) if (b_chb and best_chb) else None
    drop_chain = ((b_chain["median"] - best_chain["median"]) / b_chain["median"] * 100.0) if (b_chain and best_chain) else None
    spreads32 = {}
    b32 = {}
    for arm in ("store", "chain", "chain_hbm"):
        st = stats.get((base, 32, arm))
        if st and st["median"]:
            spreads32[arm] = st["spread_pct"]
            b32[arm] = st["median"]
    spread32 = max(spreads32.values()) if spreads32 else 0.0
    drop32 = {}
    for arm in ("store", "chain_hbm"):
        st = stats.get((best_c, 32, arm))
        if st and b32.get(arm):
            drop32[arm] = (b32[arm] - st["median"]) / b32[arm] * 100.0
        else:
            drop32[arm] = None
    c1 = best_us <= 250.0
    c2 = drop_chb is not None and drop_chb >= 25.0
    c3 = drop_chain is not None and drop_chain >= 25.0
    c4 = drop32["store"] is not None and drop32["store"] >= -spread32
    c4b = drop32["chain_hbm"] is not None and drop32["chain_hbm"] >= -spread32
    ok = c1 and c2 and c3 and c4 and c4b
    bytes_ = 6 * n_rows * nt
    bsp = meta[best_c]
    print(f"H1492_BAR_BYTES: bytes = 2*N*n + 4*N*n = 6*N*n_tok = 6*{n_rows}*{nt} = {bytes_} B ({bytes_ / 1e6:.3f} MB); GB/s = bytes/(median_us*1e-6)/1e9 = bytes/(median_us*1000)")
    print(f"H1492_BAR_INPUTS: shape=17408x5120 n_tok=512 base_config={base} base_store_us={b_store_us:.3f} base_store_gbs={bytes_ / (b_store_us * 1e3):.2f}")
    print(f"H1492_BAR_WINNER: config={best_c} parts_store={bsp[0]} parts_cast={bsp[1]} cast_body={bsp[2]} store_us={best_us:.3f} store_drop_pct={drop_store:.2f} store_gbs={bytes_ / (best_us * 1e3):.2f} "
          f"chain_us={(best_chain['median'] if best_chain else float('nan')):.3f} chain_drop_pct={(drop_chain if drop_chain is not None else float('nan')):.2f} "
          f"chain_hbm_us={(best_chb['median'] if best_chb else float('nan')):.3f} chain_hbm_drop_pct={(drop_chb if drop_chb is not None else float('nan')):.2f}")
    print("H1492_BAR_SPREAD32: baseline pass spread at n_tok=32: " + " ".join(f"{k}={v:.2f}%" for k, v in sorted(spreads32.items())) + f" widest={spread32:.2f}%")
    print(f"H1492_BAR_N32: winner={best_c} store_drop_pct={fnum(drop32['store'],8,2)} chain_hbm_drop_pct={fnum(drop32['chain_hbm'],8,2)} (floor -spread = -{spread32:.2f}%)")
    print(f"H1492_BAR_CHECKS: store<=250us={c1} ({best_us:.3f}) chain_hbm_drop>=25%={c2} ({fnum(drop_chb,6,2)}) chain_drop>=25%={c3} ({fnum(drop_chain,6,2)}) n32_store_in_spread={c4} ({fnum(drop32['store'],6,2)}) n32_chain_hbm_in_spread={c4b} ({fnum(drop32['chain_hbm'],6,2)})")
    print("H1492_RUNG_BAR: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def cast_readout(meta, stats):
    nt = 512
    base = BASE_CELL["cast"]
    bcast = stats.get((base, nt, "cast"))
    bchb = stats.get((base, nt, "chain_hbm"))
    print("")
    rows_out = []
    for c in meta:
        if c == base:
            continue
        cs = stats.get((c, nt, "cast"))
        hs = stats.get((c, nt, "chain_hbm"))
        cdrop = (bcast["median"] - cs["median"]) / bcast["median"] * 100.0 if (bcast and cs) else None
        hdrop = (bchb["median"] - hs["median"]) / bchb["median"] * 100.0 if (bchb and hs) else None
        rows_out.append((c, meta[c][1], cs["median"] if cs else None, cdrop, hdrop))
        print(f"H1492_CAST_ROW: config={c} cast_parts={meta[c][1]} n_tok=512 cast_us={fnum(cs['median'] if cs else None,10,3)} cast_drop_pct={fnum(cdrop,8,2)} chain_hbm_drop_pct={fnum(hdrop,8,2)}")
    if rows_out:
        # pick the config with the lowest cast median at n_tok=512
        best = min([r for r in rows_out if r[2] is not None], key=lambda r: r[2], default=None)
        if best is not None:
            print(f"H1492_CAST_READOUT: best_config={best[0]} cast_parts={best[1]} cast_us={best[2]:.3f} cast_drop_pct={fnum(best[3],8,2)} chain_hbm_drop_pct={fnum(best[4],8,2)}")
        else:
            print("H1492_CAST_READOUT: missing cast rows at n_tok=512")


def secondary_readout(meta, stats):
    n_rows, _ = SHAPE["secondary"]
    nt = 512
    base = BASE_CELL["secondary"]
    b_store = stats.get((base, nt, "store"))
    b_chb = stats.get((base, nt, "chain_hbm"))
    cands = []
    for c in meta:
        if c == base:
            continue
        st = stats.get((c, nt, "store"))
        if st and st["median"] is not None:
            cands.append((st["median"], c))
    print("")
    if cands and b_store:
        cands.sort()
        us, c = cands[0]
        bytes_ = 6 * n_rows * nt
        drop = (b_store["median"] - us) / b_store["median"] * 100.0
        hs = stats.get((c, nt, "chain_hbm"))
        hdrop = (b_chb["median"] - hs["median"]) / b_chb["median"] * 100.0 if (b_chb and hs) else None
        print(f"H1492_SECONDARY_READOUT: shape=5120x17408 n_tok=512 base_store_us={b_store['median']:.3f} base_store_gbs={bytes_ / (b_store['median'] * 1e3):.2f} "
              f"best_config={c} store_us={us:.3f} store_drop_pct={drop:.2f} store_gbs={bytes_ / (us * 1e3):.2f} chain_hbm_drop_pct={fnum(hdrop,8,2)}")
    else:
        print("H1492_SECONDARY_READOUT: missing store rows at 5120x17408 n_tok=512")


status = read_status()
rows = read_rows()
ok_line = next((l for l in reversed(status) if l.startswith("STAGE_OK ")), None)
print(f"H1492_STATUS: {status[-1] if status else '(no status.txt)'}")
if ok_line is None:
    print("H1492_RESULT: FAIL (stage did not complete; no STAGE_OK)")
    if stage in ("main", "all"):
        print("H1492_RUNG_BAR: NOT-EVALUATED")
    sys.exit(2)

stg_list = ["main", "cast", "secondary"] if stage == "all" else [stage]
res = {}
problems = []
for stg in stg_list:
    rs, configs, meta, stats = analyze(stg, rows)
    res[stg] = (rs, configs, meta, stats)
    if len(rs) != EXPECT_ROWS[stg]:
        problems.append(f"{stg}:rows={len(rs)} want={EXPECT_ROWS[stg]}")
    for k, st in stats.items():
        if st["npass"] != EXPECT_PASSES[stg]:
            problems.append(f"{stg}:{k[0]}/n{k[1]}/{k[2]}:passes={st['npass']} want={EXPECT_PASSES[stg]}")

for stg in stg_list:
    rs, configs, meta, stats = res[stg]
    print_table(stg, configs, meta, stats)

if problems:
    for p in problems:
        print("H1492_ROWS_MISMATCH: " + p)
    if stage in ("main", "all"):
        print("H1492_RUNG_BAR: NOT-EVALUATED (incomplete rows)")
    else:
        print("H1492_RESULT: FAIL (incomplete rows)")
    sys.exit(1)

if stage == "smoke":
    rs, configs, meta, stats = res["smoke"]
    arms = sorted({k[2] for k in stats})
    passed = (len(rs) == 2 and "store" in arms and "chain_hbm" in arms and all(st["median"] and st["median"] > 0 for st in stats.values()))
    print("")
    print("H1492_SMOKE: " + ("PASS" if passed else "FAIL"))
    sys.exit(0 if passed else 1)

bar_rc = 0
if "main" in res:
    _, _, meta, stats = res["main"]
    bar_rc = evaluate_main_bar(meta, stats)
else:
    print("")
    print("H1492_RUNG_BAR: N/A (bar is store on 17408x5120 n_tok=512 in the main stage)")

if "cast" in res:
    _, _, meta, stats = res["cast"]
    cast_readout(meta, stats)
if "secondary" in res:
    _, _, meta, stats = res["secondary"]
    secondary_readout(meta, stats)

sys.exit(bar_rc)
PY
    SUM_RC=${PIPESTATUS[0]}
fi

if [ "$rd_rc" != 0 ]; then
    echo "h1492_rung_launch: ladder stage=$STAGE failed (run_device rc=$rd_rc); see $OUT_ROOT/"
    exit "$rd_rc"
fi
if [ "$SUM_RC" != 0 ]; then
    echo "h1492_rung_launch: summary/bar exit $SUM_RC for stage=$STAGE"
    exit 1
fi
echo "h1492_rung_launch: stage=$STAGE done (summary: $OUT_ROOT/summary.txt)"
exit 0
