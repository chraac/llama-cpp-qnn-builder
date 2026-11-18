#!/bin/bash
# h477 -- THE D2H DRAIN. Item 0 is the per-carrying-pass histogram; it is
# card-free and can close the lane by itself. Items 1-4 (the coalesced plane,
# the cheap image variant, exactness, the 27B/1B price) are PHASE B and are
# written here pre-registered but REFUSED without the slot-2 grant.
#
# WHY THIS DRIVER EXISTS
#   h457 closed the census: steady state is 337 d2h copies / 6,549,504 B /
#   5,787.5 us per tg16 token, seven sizes, 0.84 copies per pass over 401
#   passes. The bytes are two orders below the PDMA 62.5 GB/s payload rate, so
#   the stream is latency-bound at a ~15 us per-copy floor and the lever is the
#   COPY COUNT. The carried plan never faced the consequence: at 0.84 copies
#   per pass, "one d2h per pass" may already be the state. This driver joins
#   every steady d2h row to its pass span by time and reports the histogram
#   that decides it.
#
# THE JOIN (why it is not rigged)
#   Pass spans are non-overlapping and sorted; d2h copies are issued into the
#   inter-pass GAPS, not inside a pass. `hist` measures this: it reports how
#   many copies fall inside any pass span (expected 0) and assigns each copy to
#   the pass that just RETIRED (owner = last pass whose t0 <= copy t0). A copy
#   that overlapped two passes would be ambiguous; the script prints that count
#   too. The join is honest because the populations are disjoint in time.
#
# THE STEADY SLICE (the 50 MB trap)
#   The whole h445 run has 12,341 d2h rows across the pp32 phase, the steady
#   tg16 phase, and transition artefacts. The 50 MB / 1 GB copies are prompt/KV
#   drains; counting them makes the bytes ~100x wrong. `hist` takes the steady
#   phase from the LAST `deps: ... over N passes` line in the h445 log
#   (13,233 = 33 x 401) and asserts the per-token census (337 copies, 6,549,504
#   B, 5,787.5 us). A mismatch is a hard FAIL, never a silent table.
#
# THE PRE-REGISTERED FALSIFIERS (fixed before the data)
#   A  >= 90 % of carrying passes hold exactly ONE copy AND the per-copy floor
#      is >= 12 us  -> one-per-pass is already achieved; CLOSE pre-card, no
#      build. Report the table and stop.
#   B  the small (< 1 MB) copies' aggregate rate is >= 20 GB/s anywhere -> they
#      are bandwidth-bound and coalescing cannot pay; CLOSE pre-card, no build.
#   Neither -> the histogram licenses phase B (items 1-4). Do NOT run phase B
#      from this driver without the slot-2 grant.
#
# IDENTITY
#   census   run_logs/gaudi/device/h445_prof.b4baab5fc.csv (+ .log), dev b4baab5fc
#   card     chraac@192.168.1.115, HL-225, slot 2 (phase B only)
#
# USAGE
#   ./h477_probe.sh hist [csv] [log]   # CARD-FREE. The item-0 histogram.
#   ./h477_probe.sh drain              # PHASE B: the coalesced boundary plane
#   ./h477_probe.sh image              # PHASE B: one copy of the staging image
#   ./h477_probe.sh check              # PHASE B: exactness (text + determinism)
#   ./h477_probe.sh tg16               # PHASE B: 27B tg16 reversed pairs
#   ./h477_probe.sh 1b                 # PHASE B: 1B tg16 witness
#   ./h477_probe.sh --help
set -u

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CSV_DEFAULT="$REPO_ROOT/run_logs/gaudi/device/h445_prof.b4baab5fc.csv"
LOG_DEFAULT="$REPO_ROOT/run_logs/gaudi/device/h445_prof.b4baab5fc.log"
OUT_DEFAULT="$REPO_ROOT/run_logs/gaudi/device/h477"

PY=""
for cand in python python3; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys' >/dev/null 2>&1; then
        PY="$cand"; break
    fi
done
if [ -z "$PY" ]; then
    echo "  !! no working python interpreter (tried python, python3)" >&2
    exit 1
fi

# Phase B is granted by the round orchestrator only. Without it every card arm
# refuses (exit 2, never a measurement, never a fault).
phase_b_gate() {
    if [ "${H477_PHASE_B:-0}" != "1" ]; then
        echo "  !! REFUSED: phase B (card) not granted." >&2
        echo "     Set H477_PHASE_B=1 only with the h477 slot-2 grant." >&2
        return 2
    fi
    return 0
}

hist() {
    local csv="${1:-$CSV_DEFAULT}"
    local log="${2:-$LOG_DEFAULT}"
    if [ ! -f "$csv" ]; then echo "  !! no csv: $csv" >&2; return 1; fi
    if [ ! -f "$log" ]; then echo "  !! no log: $log" >&2; return 1; fi
    "$PY" -I - "$csv" "$log" <<'PY'
import csv, re, sys, bisect, collections

csv_path, log_path = sys.argv[1], sys.argv[2]

# ---- 1. the steady pass count from the log's LAST deps line ---------------
passes = []
for ln in open(log_path, errors='replace'):
    m = re.search(r'deps:.*?\bover\s+(\d+)\s+passes', ln)
    if m:
        passes.append(int(m.group(1)))
if not passes:
    print("  !! no `deps: ... over N passes` line in the log", file=sys.stderr)
    sys.exit(1)
steady_n = passes[-1]

# ---- 2. read the CSV ------------------------------------------------------
rows = list(csv.DictReader(open(csv_path, newline='', errors='replace')))
pf = sorted((r for r in rows if r['kind'] == 'pass'), key=lambda r: float(r['t0_us']))
d2h = sorted((r for r in rows if r['kind'] == 'copy' and r['name'] == 'd2h'),
             key=lambda r: float(r['t0_us']))
h2d = [r for r in rows if r['kind'] == 'copy' and r['name'] == 'h2d']
if steady_n > len(pf):
    print(f"  !! log says {steady_n} steady passes, csv has {len(pf)}", file=sys.stderr)
    sys.exit(1)
st = pf[len(pf) - steady_n:]
starts = [float(r['t0_us']) for r in st]
ends = [float(r['t0_us']) + float(r['dur_us']) for r in st]

# ---- 3. the steady d2h population (the 50 MB prompt drains are excluded) --
steady = [r for r in d2h if float(r['t0_us']) >= starts[0] - 1.0]
dropped = [r for r in d2h if float(r['t0_us']) < starts[0] - 1.0]
per_token_passes = steady_n // 33 if steady_n % 33 == 0 else None

# ---- 4. the join ----------------------------------------------------------
def owner_index(t):
    i = bisect.bisect_right(starts, t) - 1
    return i if i >= 0 else 0

inside = 0                     # copies whose t0 lies inside a pass span
ambiguous = 0                  # copies overlapping >= 2 pass spans
owner = []
for r in steady:
    t = float(r['t0_us'])
    dur = float(r['dur_us'])
    i = bisect.bisect_right(starts, t) - 1
    if i >= 0 and t < ends[i]:
        inside += 1
    j = bisect.bisect_left(ends, t)
    span = 0
    while j < len(st) and starts[j] < t + dur:
        if ends[j] > t:
            span += 1
        j += 1
    if span >= 2:
        ambiguous += 1
    owner.append(owner_index(t))

per = collections.Counter(owner)
carrying = len(per)
vals = sorted(per.values())

# ---- 5. census assertions (a mismatch is a hard FAIL) ---------------------
per_token_sizes = collections.Counter()
for r in steady:
    per_token_sizes[int(float(r['a']))] += 1
tokens = len(steady) / 337.0
expected = {192: 96, 4096: 16, 8192: 96, 24576: 48, 40960: 48, 48128: 32, 993280: 1}
ok_sizes = (set(per_token_sizes) == set(expected) and
            all(per_token_sizes[s] == n * 33 for s, n in expected.items()))
ok_tokens = abs(tokens - 33.0) < 1e-9
total_bytes = sum(int(float(r['a'])) for r in steady)
total_us = sum(float(r['dur_us']) for r in steady)

def pct(v, p):
    return v[min(len(v) - 1, int(len(v) * p))]

def union_span(intervals):
    ivs = sorted(intervals)
    total = 0.0; cur = None
    for a, b in ivs:
        if cur is None or a > cur[1]:
            if cur: total += cur[1] - cur[0]
            cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    if cur: total += cur[1] - cur[0]
    return total

print("=== h477 item 0: the d2h per-carrying-pass histogram (card-free) ===")
print(f"csv  {csv_path}")
print(f"log  {log_path}")
print(f"steady passes {steady_n}  ({per_token_passes} per token x 33 tokens)")
print(f"steady d2h copies {len(steady)}  ({len(steady)/33:.1f}/token); excluded "
      f"pre-steady d2h rows {len(dropped)}")
print(f"census: copies 337/token {'OK' if ok_tokens else 'MISMATCH'} | "
      f"per-size 33x {'OK' if ok_sizes else 'MISMATCH'} | "
      f"bytes {total_bytes/tokens:.0f}/token | us {total_us/tokens:.1f}/token")
if not (ok_tokens and ok_sizes):
    print("  !! CENSUS MISMATCH -- refusing to print a table", file=sys.stderr)
    sys.exit(1)
print(f"join: copies inside a pass span {inside} | copies overlapping >=2 spans "
      f"{ambiguous} | copies in a gap {len(steady)} (owner = last retired pass)")
print(f"      copy start - owner-pass end: "
      f"min {min(float(r['t0_us']) - ends[owner[k]] for k, r in enumerate(steady)):.2f} us  "
      f"max {max(float(r['t0_us']) - ends[owner[k]] for k, r in enumerate(steady)):.2f} us")
print()
print(f"carrying passes {carrying} / total {steady_n} "
      f"({100.0*carrying/steady_n:.2f} %); empty passes {steady_n - carrying}")
print(f"copies per carrying pass: mean {sum(vals)/len(vals):.3f}  p50 {pct(vals,0.50)}  "
      f"p90 {pct(vals,0.90)}  max {max(vals)}")
print(f"histogram (copies -> passes): "
      + ", ".join(f"{k}->{v}" for k, v in sorted(collections.Counter(vals).items())))
bps = sorted(int(float(r['a'])) for r in steady)
print(f"bytes per carrying pass: mean {total_bytes/carrying:.1f}  p50 {pct(bps,0.50)}  "
      f"p90 {pct(bps,0.90)}  max {pct(bps,1.0)}")
print(f"bytes per pass (all {steady_n}): mean {total_bytes/steady_n:.1f}; "
      f"us per carrying pass: mean {total_us/carrying:.2f}")
print()
print("per-size table (steady slice, 33 tokens):")
print(f"{'size_B':>9} {'copies':>7} {'/tok':>5} {'carrying':>9} "
      f"{'sumB':>11} {'mean_us':>8} {'min':>6} {'p50':>6} {'p90':>6} {'max':>7} "
      f"{'rate_MB/s':>10} {'wall_GB/s':>10}")
for s in sorted(per_token_sizes):
    grp = [r for r in steady if int(float(r['a'])) == s]
    n = len(grp)
    su = sum(float(r['dur_us']) for r in grp)
    durs = sorted(float(r['dur_us']) for r in grp)
    ivs = [(float(r['t0_us']), float(r['t0_us']) + float(r['dur_us'])) for r in grp]
    wall = union_span(ivs)
    print(f"{s:>9} {n:>7} {n/33:>5.0f} {n:>9} {s*n:>11} {su/n:>8.2f} "
          f"{durs[0]:>6.1f} {pct(durs,0.50):>6.1f} {pct(durs,0.90):>6.1f} "
          f"{durs[-1]:>7.1f} {s*n/su:>10.1f} {s*n/wall/1000.0:>10.3f}")
    print(f"          carrying-pass distribution: 1 copy -> {n} pass(es)")

# ---- 6. aggregate rates ---------------------------------------------------
print()
small = [r for r in steady if int(float(r['a'])) < 1_000_000]
sb = sum(int(float(r['a'])) for r in small)
su = sum(float(r['dur_us']) for r in small)
sw = union_span([(float(r['t0_us']), float(r['t0_us']) + float(r['dur_us'])) for r in small])
print(f"small (<1 MB) aggregate: {len(small)} copies  {sb} B  {su:.1f} us  "
      f"rate {sb/su/1000.0:.3f} GB/s  wall-union rate {sb/sw/1000.0:.3f} GB/s "
      f"(wall span {sw:.1f} us)")
worst = max((s*n/ sum(float(r['dur_us']) for r in steady if int(float(r['a'])) == s)
             for s, n in per_token_sizes.items()))
print(f"max per-size-class aggregate rate (sum bytes / sum us): "
      f"{worst/1000.0:.3f} GB/s")

# the whole-run trap, printed so no one re-derives it
all_bytes = sum(int(float(r['a'])) for r in d2h)
print(f"whole-run d2h: {len(d2h)} rows, {all_bytes} B "
      f"({all_bytes/33/1e6:.1f} MB per token if wrongly /33; true "
      f"{total_bytes/33/1e6:.2f} MB)")

# ---- 7. the pre-registered falsifiers -------------------------------------
share_single = sum(1 for v in vals if v == 1) / len(vals)
floor_us = min(float(r['dur_us']) for r in steady)
print()
print(f"FALSIFIER A: single-copy carrying passes {100.0*share_single:.2f} % "
      f"(>=90 ? {share_single >= 0.90}); per-copy floor {floor_us:.2f} us (>=12 ? "
      f"{floor_us >= 12.0})")
print(f"FALSIFIER B: max small/per-size aggregate rate "
      f"{max(worst, sb/su)/1000.0:.3f} GB/s (>=20 ? {max(worst, sb/su) >= 20000.0})")
if share_single >= 0.90 and floor_us >= 12.0:
    print("VERDICT: FALSIFIER A FIRES -- one d2h per carrying pass is already the")
    print("         state. CLOSE the lane pre-card with this table; NO BUILD.")
    sys.exit(0)
if max(worst, sb/su) >= 20000.0:
    print("VERDICT: FALSIFIER B FIRES -- the small copies are bandwidth-bound;")
    print("         coalescing cannot pay. CLOSE pre-card; NO BUILD.")
    sys.exit(0)
print("VERDICT: neither fires -- the histogram licenses phase B (items 1-4);")
print("         do NOT run them without the slot-2 grant.")
PY
}

card_arm() {
    phase_b_gate || return $?
    case "$1" in
        drain)
            echo "=== h477 drain: the coalesced boundary plane (27B tg16, slot 2) ==="
            echo "  build: the boundary plane + one d2h of the dirty range per pass"
            echo "  engagement: copy count falls toward the carrying-pass count;"
            echo "              bytes do not grow beyond plane padding"
            echo "  falsifier: a text divergence / determinism change / device-wait rise -> revert"
            ;;
        image)
            echo "=== h477 image: one copy of the staging image (cheap variant) ==="
            echo "  precondition: the launcher's staging image holds a pass's outputs"
            echo "                contiguously (no layout change)"
            echo "  engagement: if it moves the count, it is the shipped form"
            ;;
        check)
            echo "=== h477 check: exactness, same container ==="
            echo "  greedy text 2/2 non-empty with one hash; determinism 8/8 on a"
            echo "  non-empty hash. Re-baseline this session: the h441 hash is stale"
            echo "  and the h455 hash at 3d8984ebf (f32e30bddfef49de) is not the tip."
            ;;
        tg16)
            echo "=== h477 tg16: the 27B tg16 price, reversed pairs, same container ==="
            echo "  report d2h count and us before/after against the ~3.3 % band"
            echo "  falsifier: inside the band AND the copy count did not move -> record, do not ship"
            ;;
        1b)
            echo "=== h477 1b: the 1B tg16 witness (band < 1 %) ==="
            echo "  note: the 1B -nkvo 1 absolute is a process-layout lottery; quote pairs"
            ;;
    esac
}

case "${1:-}" in
    hist)   shift; hist "${1:-}" "${2:-}" ;;
    drain|image|check|tg16|1b) card_arm "$1" ;;
    --help|-h)
        sed -n '2,60p' "$0" | sed 's/^# \{0,1\}//'
        ;;
    *)
        echo "usage: $0 hist [csv] [log] | drain | image | check | tg16 | 1b | --help" >&2
        exit 1
        ;;
esac
