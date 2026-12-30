#!/bin/bash
# h1479 L1 bar-3 opt-in A/B launcher (dev box; ONE card owner).
#
#   bash docker-gaudi/h1479_l1_probe_launch.sh <stage> [build-tree]
#   stages: smoke | rateA | rateB | text | compare | all
#   default build-tree: build_gaudi_h1479_l1
#   H1479_L1_ROUNDS: total interleaved rounds N (default 8). rateA runs rounds
#   1..min(4,N); rateB runs rounds 5..N (only when N >= 5); compare uses the
#   rounds 1..N whose logs are present and fails if fewer than 4 are present.
#
# One binary, two arms, knob set inside the container by h1479_l1_probe.sh:
#   on  = GGML_GAUDI_MOE_SLOT_XP=1
#   off = GGML_GAUDI_MOE_SLOT_XP unset (shipped default before any flip)
#
#   smoke : canary, no model load (staged ELFs/libs/fixtures, knob strings)
#   rateA : interleaved rounds 1..4; each round q4 on/off + mixed on/off
#           (odd rounds on-then-off, even rounds off-then-on)
#   rateB : interleaved rounds 5..8, same order rule
#           q4    = Qwen4-35B-A3B-q4, -p 512 -n 256 -r 3 -lm dio  (tg256)
#           mixed = h1405_..._f8_l24_39_q8, -p 512 -n 128 -r 3 -lm mmap
#                   with GGML_GAUDI_WEIGHT_ON_DEVICE=1 (tg128)
#   text  : greedy llama-cli 64-token text pairs, 35B Q4 (-lm dio) and mixed
#           (-lm mmap), on/off
#   compare: host-only (no lock, no card); reads the fetched logs under
#           run_logs/gaudi/device/h1479_l1/ and prints the bar-3 clauses
#   all   : smoke, rateA, rateB, text, compare in order
#
# Card etiquette: takes /tmp/gaudi_card.lock on the card host with mkdir,
# refuses if the card is busy, drops the host page cache before every arm,
# reads the kernel reset count before and after every arm, stops on the first
# fault, reset-count change, arm failure or gate FAIL. Never removes a lock it
# did not create; never removes a running container.
#
# Bar 3 (fixed in plans/h1479):
#   35B Q4 tg256  >= +2.0 % against 15.53 t/s and on >= off * 1.02
#   mixed F8/Q8 tg128 guard >= -1.0 % against 14.29 t/s and on >= off * 0.99
#   greedy text identical (both fixtures), L10 hits > 0, resets unchanged,
#   no faults.
# Outputs: run_logs/gaudi/device/h1479_l1/ (driver logs fetched there;
# launch_<stage>.log, arms/<name>.log, h1479_*.log, text stdout/stderr files).
set -u
cd "$(dirname "$0")/.." || exit 1
STAGE="${1:-}"
TREE_ARG="${2:-build_gaudi_h1479_l1}"
case "$STAGE" in smoke|rateA|rateB|text|compare|all) ;; *) echo "usage: $0 smoke|rateA|rateB|text|compare|all [build-tree]" >&2; exit 2 ;; esac
HOST="${H1479_HOST:-chraac@192.168.1.115}"
ROUNDS="${H1479_L1_ROUNDS:-8}"
case "$ROUNDS" in ''|*[!0-9]*) echo "h1479 l1: H1479_L1_ROUNDS must be a positive integer (got '$ROUNDS')" >&2; exit 2 ;; esac
[ "$ROUNDS" -ge 1 ] || { echo "h1479 l1: H1479_L1_ROUNDS must be >= 1 (got '$ROUNDS')" >&2; exit 2; }
OUT=run_logs/gaudi/device/h1479_l1
mkdir -p "$OUT/arms" || exit 1

case "$TREE_ARG" in
    /*|[A-Za-z]:[\\/]*) TREE="$TREE_ARG" ;;
    *) TREE="$(cd "$TREE_ARG" 2>/dev/null && pwd)" ;;
esac
[ -n "$TREE" ] && [ -d "$TREE" ] || { echo "h1479 l1: build tree missing: $TREE_ARG" >&2; exit 1; }
TREE="${TREE%/}"
REV="$(head -n 1 "$TREE/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || { echo "h1479 l1: build_rev.txt empty in $TREE" >&2; exit 1; }

FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|Going to reset|reset device|completion STALLED|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|slot arena failed|reading .* failed|upload failed|repack failed'

say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }
reset_count() { sshq "journalctl -k | tr -d '\r' | grep -c 'Successfully finished resetting' || true" 2>/dev/null | tr -d '\r' | tail -1; }
card_busy() {
    sshq 'c=$(docker ps -q | wc -l); p=$(pgrep -x llama-bench; pgrep -x llama-cli; pgrep -x llama-perplexity; pgrep -x test-backend-ops; pgrep -x gaudi-bringup; pgrep -x test-gaudi-moe-slot-xp-card); if [ "$c" != 0 ] || [ -n "$p" ]; then echo "busy: containers=$c procs=$(echo $p | tr "\n" " ")"; exit 0; fi; exit 1' 2>/dev/null
}
drop_page_cache() {
    ssh -o ConnectTimeout=180 -o BatchMode=yes "$HOST" 'python3 -c "
import os
for base, dirs, files in os.walk(os.path.expanduser(\"~/gaudi-device\")):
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

OUR_LOCK=0
lock_acquire() {
    local waited=0 ans
    while :; do
        ans=$(sshq 'if [ ! -e /tmp/gaudi_card.lock ]; then mkdir /tmp/gaudi_card.lock 2>/dev/null && echo GOT || echo RACE; else echo HELD; fi' 2>/dev/null | tr -d '\r' | tail -1)
        case "$ans" in
            GOT) OUR_LOCK=1; return 0 ;;
            RACE) sleep 2 ;;
            HELD)
                if [ "$waited" -ge 3600 ]; then say "STOP: card lock held after 60 min; not running"; return 1; fi
                sleep 10; waited=$((waited + 10)) ;;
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

stage_lock() {
    LOG="$OUT/launch_${STAGE}.log"
    lock_acquire || exit 5
    why=$(card_busy)
    if [ -n "$why" ]; then say "STOP: card not idle ($why) -- not touching the card"; lock_release; exit 3; fi
    say "START stage=$STAGE tree=$TREE rev=$REV resets_before=$(reset_count)"
}

check_tree_files() {
    local f
    for f in "$TREE/llama-bench" "$TREE/llama-cli" "$TREE/libggml-gaudi.so" "$TREE/libscal.so" \
             "$TREE/libhl_logger.so" "$TREE/kernels/tpc_func_lut.bin" "$TREE/kernels/tpc_func_lut32.bin" \
             "$TREE/kernels/moe_q4_0_slot_gemv_kc_gaudi2.o" "$TREE/kernels/moe_q4_0_slot_gemv_kc_xp_gaudi2.o" \
             "$TREE/kernels/moe_q8_0_slot_gemv_kc_gaudi2.o" "$TREE/kernels/moe_q8_0_slot_gemv_kc_xp_gaudi2.o" \
             "$TREE/kernels/quantize_q8_1_pack_xp_gaudi2.o" "$TREE/build_rev.txt"; do
        [ -f "$f" ] || { echo "h1479 l1: missing staged file: $f" >&2; exit 1; }
    done
    [ -f docker-gaudi/h1479_l1_probe.sh ] || { echo "h1479 l1: missing docker-gaudi/h1479_l1_probe.sh" >&2; exit 1; }
    cp docker-gaudi/h1479_l1_probe.sh "$TREE/h1479_l1_probe.sh" || { echo "h1479 l1: copy driver into tree failed" >&2; exit 1; }
    chmod +x "$TREE/h1479_l1_probe.sh" "$TREE/llama-bench" "$TREE/llama-cli" 2>/dev/null || true
    grep -aq 'GGML_GAUDI_MOE_SLOT_XP' "$TREE/libggml-gaudi.so" || {
        echo "h1479 l1: $TREE/libggml-gaudi.so carries no GGML_GAUDI_MOE_SLOT_XP string -- not the L1 tree?" >&2; exit 1; }
}

raw_log_path() { # <args...> -> run_logs/gaudi/device/<tr ' /' '__'>.<rev>.log
    local joined name
    joined="$(printf '%s' "bash ./h1479_l1_probe.sh $*" | tr ' /' '__')"
    echo "run_logs/gaudi/device/${joined}.${REV}.log"
}

run_arm() { # <name> <driver-args...>
    local name=$1; shift
    local raw rawlog r0 r1 rc=0 t0 elapsed fault=0 gate=PASS drv
    raw="$(printf '%s' "bash ./h1479_l1_probe.sh $*" | tr ' /' '__')"
    rawlog="run_logs/gaudi/device/${raw}.${REV}.log"
    if [ "$1" = smoke ]; then drv="$OUT/h1479_smoke.${REV}.log"
    else drv="$OUT/h1479_${1}_${2}$( [ -n "${3:-}" ] && echo "_r${3}" || true ).${REV}.log"; fi
    # another session's sync (without --sync-check) can replace ~/gaudi-device/build_gaudi
    # while leaving our .sync_hash; drop the stamp so run_device.sh re-syncs instead of
    # skipping with a stale tree (h1479 resume failed with exit 127 on 2026-12-30).
    if ! sshq 'test -f ~/gaudi-device/build_gaudi/h1479_l1_probe.sh'; then
        sshq 'rm -f ~/gaudi-device/.sync_hash' >/dev/null 2>&1
    fi
    drop_page_cache
    r0=$(reset_count)
    t0=$(date +%s)
    say "ARM_START $name resets_before=${r0:-?} cmd=$*"
    bash docker-gaudi/run_device.sh --host "$HOST" --sync-check \
        --build-dir "$TREE" -- bash ./h1479_l1_probe.sh "$@" \
        > "$OUT/arms/${name}.log" 2>&1 || rc=$?
    elapsed=$(( $(date +%s) - t0 ))
    r1=$(reset_count)
    if [ -f "$rawlog" ] && grep -aqE "$FAULT_RE" "$rawlog"; then fault=1; fi
    if grep -aqE "$FAULT_RE" "$OUT/arms/${name}.log" 2>/dev/null; then fault=1; fi
    if [ -f "$drv" ]; then
        if grep -aqE "$FAULT_RE" "$drv"; then fault=1; fi
        grep -aq '^  gate: PASS$' "$drv" || gate=FAIL
    else
        gate=FAIL
    fi
    say "ARM_END $name rc=$rc elapsed_s=$elapsed resets=${r0:-?}->${r1:-?} fault=$fault gate=$gate driver_log=$drv"
    echo "ARM $name rc=$rc resets=${r0:-?}->${r1:-?} fault=$fault gate=$gate driver_log=$drv" >> "$LOG"
    if [ "${r0:-x}" != "${r1:-y}" ]; then say "STOP: card reset count changed ${r0:-?} -> ${r1:-?} at $name"; lock_release; exit 4; fi
    if [ "$fault" != 0 ]; then say "STOP: hard fault at $name (see $OUT/arms/${name}.log)"; lock_release; exit 6; fi
    if [ "$rc" != 0 ]; then say "STOP: arm $name failed rc=$rc (see $OUT/arms/${name}.log)"; lock_release; exit 1; fi
    [ -f "$drv" ] || { say "STOP: driver log missing at $name ($drv)"; lock_release; exit 7; }
    if [ "$gate" != PASS ]; then say "STOP: arm $name gate FAIL (see $drv) -- nothing further is launched"; lock_release; exit 1; fi
}

run_rounds() { # <first> <last>
    local r a
    for r in "$@"; do
        if [ $((r % 2)) = 1 ]; then local -a ord=(on off); else local -a ord=(off on); fi
        echo "[$(date -u +%FT%TZ)] === rate round $r order ${ord[*]} (q4 then mixed per arm) ===" | tee -a "$LOG"
        for a in "${ord[@]}"; do
            run_arm "q4_${a}_r${r}"    q4    "$a" "$r"
            run_arm "mixed_${a}_r${r}" mixed "$a" "$r"
        done
    done
}

# ---------------------------------------------------------------- compare (host-only)
run_compare() {
    LOG="$OUT/launch_compare.log"
    local py=python3
    python3 -c 'import sys' >/dev/null 2>&1 || py=python
    "$py" -I - "$OUT" "$REV" "$ROUNDS" <<'PY'
import sys, os, re, glob, statistics as st
OUT, REV, NROUNDS = sys.argv[1], sys.argv[2], int(sys.argv[3])
print("rounds=%d" % NROUNDS)
errors = []
clauses = {}
def read(p):
    try:
        return open(p, encoding="utf-8", errors="replace").read().replace("\r", "")
    except OSError:
        return ""
def clean(t):
    return re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", t)
def bench(log, test):
    t = clean(log)
    for line in t.splitlines():
        if "|" not in line: continue
        cells = [c.strip() for c in line.split("|")]
        if test in cells:
            i = cells.index(test)
            if i + 1 < len(cells):
                m = re.search(r"([0-9]+\.[0-9]+)", cells[i + 1])
                if m: return float(m.group(1))
    return None
def parse_arm(path):
    log = read(path)
    d = {"exists": bool(log), "log": log}
    d["gate"] = bool(re.search(r"^  gate: PASS$", log, re.M))
    m = re.search(r"^  knob_xp: (GGML_GAUDI_MOE_SLOT_XP=[^ \n]*) expect=(GGML_GAUDI_MOE_SLOT_XP=[^ \n]*)", log, re.M)
    d["knob"] = (m.group(1), m.group(2)) if m else (None, None)
    m = re.search(r"^  kernels: (kernel_q4=(\d+) kernel_q4xp=(\d+) kernel_q8=(\d+) kernel_q8xp=(\d+))", log, re.M)
    d["kern"] = tuple(int(m.group(i)) for i in (2, 3, 4, 5)) if m else None
    m = re.search(r"L10 pass cache FINAL: (\d+) hits", log)
    d["hits"] = int(m.group(1)) if m else 0
    m = re.search(r"^  faults: count=(\d+)", log, re.M)
    d["faults"] = int(m.group(1)) if m else -1
    m = re.search(r"^next_token_ids: n=(\d+) sha=([0-9a-f-]+)", log, re.M)
    d["ids"] = (int(m.group(1)), m.group(2)) if m else (0, "-")
    m = re.search(r"^stdout_response: bytes=(\d+) sha=([0-9a-f-]+)", log, re.M)
    d["resp"] = (int(m.group(1)), m.group(2)) if m else (0, "-")
    return d

# launcher ARM lines (resets, rc, fault, gate)
launch = {}
for lp in sorted(glob.glob(os.path.join(OUT, "launch_*.log"))):
    for line in read(lp).splitlines():
        m = re.match(r"ARM (\S+) rc=(\S+) resets=(\S+)->(\S+) fault=(\S+) gate=(\S+) driver_log=(.*)$", line)
        if m:
            launch[m.group(1)] = {"rc": m.group(2), "r0": m.group(3), "r1": m.group(4),
                                  "fault": m.group(5), "gate": m.group(6), "drv": m.group(7).strip()}

def arm_path(mode, arm, rnd=None):
    lab = "%s_%s%s" % (mode, arm, ("_r%d" % rnd) if rnd is not None else "")
    return os.path.join(OUT, "h1479_%s.%s.log" % (lab, REV))

def check_arm(name, mode, arm, rnd=None, text=False):
    path = arm_path(mode, arm, rnd)
    d = parse_arm(path)
    if not d["exists"]:
        errors.append("%s: driver log missing (%s)" % (name, path)); return d
    if not d["gate"]: errors.append("%s: driver gate FAIL" % name)
    if d["faults"] != 0: errors.append("%s: faults=%d" % (name, d["faults"]))
    if d["hits"] <= 0: errors.append("%s: L10 hits=%d (need > 0)" % (name, d["hits"]))
    want = "GGML_GAUDI_MOE_SLOT_XP=1" if arm == "on" else "GGML_GAUDI_MOE_SLOT_XP=(unset)"
    if d["knob"] != (want, want):
        errors.append("%s: knob state %s (want %s)" % (name, d["knob"], want))
    k = d["kern"]
    if k is None:
        errors.append("%s: kernel load line missing" % name)
    else:
        q4, q4xp, q8, q8xp = k
        fam = "q4" if mode in ("q4", "textq4") else "q8"
        if fam == "q4":
            ok = (q4xp > 0) if arm == "on" else (q4 > 0 and q4xp == 0)
        else:
            ok = (q8xp > 0) if arm == "on" else (q8 > 0 and q8xp == 0)
        if not ok: errors.append("%s: kernel attribution wrong %s" % (name, k))
    if text:
        if d["ids"][0] <= 0 or d["resp"][0] <= 0:
            errors.append("%s: empty text summary ids=%s resp=%s" % (name, d["ids"], d["resp"]))
    lm = launch.get(name)
    if lm is None:
        errors.append("%s: launcher ARM line missing" % name)
    else:
        if lm["r0"] != lm["r1"]:
            errors.append("%s: reset count changed %s->%s" % (name, lm["r0"], lm["r1"]))
        if lm["fault"] != "0": errors.append("%s: launcher fault=%s" % (name, lm["fault"]))
        if lm["rc"] != "0": errors.append("%s: launcher rc=%s" % (name, lm["rc"]))
        if lm["gate"] != "PASS": errors.append("%s: launcher gate=%s" % (name, lm["gate"]))
    return d

# smoke is required if present in launch log; warn only if absent (compare can run after rate/text)
if "smoke" in launch:
    lm = launch["smoke"]
    if lm["r0"] != lm["r1"] or lm["fault"] != "0" or lm["rc"] != "0" or lm["gate"] != "PASS":
        errors.append("smoke: launcher state bad %s" % (lm,))
else:
    print("note: smoke ARM line not found (run smoke first for the canary)")

ALL_ROUNDS = list(range(1, NROUNDS + 1))
# "the rounds 1..N that are present in the logs": a round counts as present
# when all four arm logs (q4 on/off, mixed on/off) exist.
present_rounds = [r for r in ALL_ROUNDS
                  if all(os.path.isfile(arm_path(m, a, r))
                         for m in ("q4", "mixed") for a in ("on", "off"))]
print("present_rounds=%d available=%s" % (len(present_rounds), ",".join(str(r) for r in present_rounds)))
if len(present_rounds) < 4:
    errors.append("only %d round(s) present in 1..%d (need at least 4)" % (len(present_rounds), NROUNDS))
data = {"q4": {"on": [], "off": []}, "mixed": {"on": [], "off": []}}
for r in present_rounds:
    for mode, test in (("q4", "tg256"), ("mixed", "tg128")):
        for arm in ("on", "off"):
            name = "%s_%s_r%d" % (mode, arm, r)
            d = check_arm(name, mode, arm, r)
            v = bench(d["log"], test) if d["exists"] else None
            d["val"] = v
            data[mode][arm].append(v)
            if v is None: errors.append("%s: bench %s missing" % (name, test))
# text pairs
text = {}
for mode in ("textq4", "textmixed"):
    for arm in ("on", "off"):
        text[(mode, arm)] = check_arm("%s_%s" % (mode, arm), mode, arm, None, text=True)

def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else float("nan")
def delta_pct(a, b):
    return (a - b) / b * 100.0 if b else float("nan")

def pair_check(mode, test, base_tps, lift_min):
    on = data[mode]["on"]; off = data[mode]["off"]
    on_m = mean(on); off_m = mean(off)
    dl = delta_pct(on_m, off_m)
    ab_ok = (on_m >= off_m * (1.0 + lift_min / 100.0))
    floor = base_tps * (1.0 + lift_min / 100.0)
    base_ok = (on_m >= floor)
    print("%s %s: on mean=%.4f (min %.4f max %.4f) off mean=%.4f (min %.4f max %.4f) | delta=%+.2f%% (bar >= %+.1f%%) | baseline=%.2f t/s floor %.4f on_vs_base=%+.2f%%"
          % (mode, test, on_m, min([x for x in on if x is not None] or [0]), max([x for x in on if x is not None] or [0]),
             off_m, min([x for x in off if x is not None] or [0]), max([x for x in off if x is not None] or [0]),
             dl, lift_min, base_tps, floor, delta_pct(on_m, base_tps)))
    paired = [delta_pct(a, b) for a, b in zip(on, off) if a is not None and b is not None]
    if paired:
        print("  paired round deltas: mean=%+.2f%% min=%+.2f%% max=%+.2f%%" % (st.mean(paired), min(paired), max(paired)))
    print("  clause %s_ab: %s | clause %s_baseline: %s" % (mode, "PASS" if ab_ok else "FAIL", mode, "PASS" if base_ok else "FAIL"))
    return ab_ok, base_ok

q4_ab, q4_base = pair_check("q4", "tg256", 15.53, 2.0)
mx_ab, mx_base = pair_check("mixed", "tg128", 14.29, -1.0)

text_ok = True
for mode in ("textq4", "textmixed"):
    on = text[(mode, "on")]; off = text[(mode, "off")]
    ids_ok = on["ids"][0] > 0 and on["ids"] == off["ids"]
    resp_ok = on["resp"][0] > 0 and on["resp"] == off["resp"]
    ok = ids_ok and resp_ok
    text_ok = text_ok and ok
    print("%s text: on ids(n=%d sha=%s) resp(bytes=%d sha=%s) | off ids(n=%d sha=%s) resp(bytes=%d sha=%s) | ids=%s resp=%s"
          % (mode, on["ids"][0], on["ids"][1], on["resp"][0], on["resp"][1],
             off["ids"][0], off["ids"][1], off["resp"][0], off["resp"][1],
             "MATCH" if ids_ok else "MISMATCH", "MATCH" if resp_ok else "MISMATCH"))

l10_ok = all(parse_arm(arm_path(m, a, r))["hits"] > 0 for r in present_rounds for m in ("q4", "mixed") for a in ("on", "off"))
l10_ok = l10_ok and all(text[(m, a)]["hits"] > 0 for m in ("textq4", "textmixed") for a in ("on", "off"))
if not l10_ok: errors.append("L10 hits == 0 on at least one arm")
reset_fault_ok = all(lm["r0"] == lm["r1"] and lm["fault"] == "0" for lm in launch.values())
if not reset_fault_ok: errors.append("reset count changed or fault flagged in launch log")
no_errors_ok = not errors
clauses = [("errors_clean", no_errors_ok), ("q4_ab_lift", q4_ab), ("q4_baseline", q4_base),
           ("mixed_ab_guard", mx_ab), ("mixed_baseline_guard", mx_base),
           ("text_identical", text_ok), ("l10_hits", l10_ok), ("resets_faults", reset_fault_ok)]
print("clauses: " + " ".join("%s=%s" % (k, "PASS" if v else "FAIL") for k, v in clauses))
if errors:
    print("errors (%d):" % len(errors))
    for e in errors[:40]: print("  - " + e)
ok = all(v for _, v in clauses)
print("BAR3 %s result=%s" % ("PASS" if ok else "FAIL", "PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)
PY
}

check_tree_files
case "$STAGE" in
    compare)
        run_compare
        exit $?
        ;;
    all)
        for st in smoke rateA rateB text compare; do
            bash "$0" "$st" "$TREE_ARG" || exit $?
        done
        exit 0
        ;;
    smoke)
        stage_lock
        run_arm smoke smoke
        say "STAGE_DONE stage=smoke resets_after=$(reset_count)"
        lock_release
        exit 0
        ;;
    rateA)
        stage_lock
        local_a=4; [ "$ROUNDS" -lt 4 ] && local_a="$ROUNDS"
        run_rounds $(seq 1 "$local_a")
        say "STAGE_DONE stage=rateA rounds=1..$local_a resets_after=$(reset_count)"
        lock_release
        exit 0
        ;;
    rateB)
        if [ "$ROUNDS" -lt 5 ]; then
            echo "h1479 l1: rateB is empty with H1479_L1_ROUNDS=$ROUNDS (rounds 5..N); nothing to run"
            exit 0
        fi
        stage_lock
        run_rounds $(seq 5 "$ROUNDS")
        say "STAGE_DONE stage=rateB rounds=5..$ROUNDS resets_after=$(reset_count)"
        lock_release
        exit 0
        ;;
    text)
        stage_lock
        run_arm textq4_on     textq4    on
        run_arm textq4_off    textq4    off
        run_arm textmixed_on  textmixed on
        run_arm textmixed_off textmixed off
        say "STAGE_DONE stage=text resets_after=$(reset_count)"
        lock_release
        exit 0
        ;;
esac
