#!/bin/bash
# h487 -- THE CROSS-PASS D2H DRAIN. Item 0 (the count arithmetic) is decisive
# and CARD-FREE; it closed the lane at first contact. Items 2-3 (the union
# accumulator design, its sim, and the 27B price) are written here
# pre-registered and REFUSED: the bound fired before any build.
#
# WHY THIS DRIVER EXISTS
#   h477 closed WITHIN-pass d2h coalescing: 337 copies/token, 100.00 % of
#   carrying passes hold exactly one, 13.60 us floor, 7.654 GB/s max, and the
#   copies never overlap. The one shape it left unpriced is CROSS-pass
#   batching at the S20 deferred wait (end_graph without a drain). The plan
#   pre-registered the bound: if deferred waits/token >= 337 copies, one drain
#   per deferred wait cannot reduce the count -> CLOSE pre-card, no build.
#
# THE COUNT (why it is not ambiguous)
#   The launcher counts the thing directly: every end_graph() in the batch +
#   cross_graph regime does `defer_graphs_++` (gaudi-launch-hlthunk.cpp:1647)
#   and the destructor prints `S20: %llu graphs deferred ...` (same file
#   :~375). The steady phase's line reports 13,233 graphs over 33 tg16 runs
#   (llama-bench "eval time = ... / 33 runs"), i.e. 401.0 deferred waits/token.
#   The CSV graph rows corroborate (13,232 in the steady slice; the missing
#   one straddles the boundary). The copy count is the h457/h477 census, 337.
#
# THE ARITHMETIC (pre-registered, applied literally)
#   waits >= copies  -> no saving is possible; CLOSE, no build
#   waits <  copies  -> max saving (337 - waits) x 13.60 us
#                       < 561 us (0.5 % of 112.23 ms) -> still CLOSE
#
# USAGE
#   ./h487_probe.sh count [csv] [log]   # CARD-FREE. The decisive arithmetic.
#   ./h487_probe.sh contract [csv] [log]# CARD-FREE. The S20 consumer analysis.
#   ./h487_probe.sh design              # REFUSED (bound fired at item 0)
#   ./h487_probe.sh sim                 # REFUSED (no design to sim)
#   ./h487_probe.sh --help
set -u

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CSV_DEFAULT="$REPO_ROOT/run_logs/gaudi/device/h445_prof.b4baab5fc.csv"
LOG_DEFAULT="$REPO_ROOT/run_logs/gaudi/device/h445_prof.b4baab5fc.log"

# the h457/h477 census (fixed before this session's data)
COPIES_PER_TOKEN=337
FLOOR_US=13.60
TOKEN_MS=112.23
SAVING_FLOOR_US=561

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

count() {
    local csv="${1:-$CSV_DEFAULT}"
    local log="${2:-$LOG_DEFAULT}"
    [ -f "$csv" ] || { echo "  !! no csv: $csv" >&2; return 1; }
    [ -f "$log" ] || { echo "  !! no log: $log" >&2; return 1; }
    "$PY" -I - "$csv" "$log" "$COPIES_PER_TOKEN" "$FLOOR_US" "$TOKEN_MS" "$SAVING_FLOOR_US" <<'PY'
import csv, re, sys, collections

csv_path, log_path = sys.argv[1], sys.argv[2]
copies_pt, floor_us, token_ms, floor_save = float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])

# ---- 1. the launcher's own deferred-wait counter, per teardown block -------
txt = open(log_path, errors='replace').read()
blocks = re.findall(r'S20:\s+(\d+)\s+graphs deferred,\s+host copies\s+(\d+),\s+drains\s+(\d+)', txt)
deps   = [int(m) for m in re.findall(r'deps:.*?\bover\s+(\d+)\s+passes', txt)]
runs   = [int(m) for m in re.findall(r'eval time\s*=.*?/\s*(\d+)\s+runs', txt)]
if not blocks:
    print("  !! no `S20: N graphs deferred` line in the log", file=sys.stderr)
    sys.exit(1)
print("S20 teardown blocks (graphs deferred, host copies, drains):")
for b in blocks:
    print(f"  {b[0]:>7} deferred  {b[1]:>7} host copies  {b[2]:>5} drains")
print(f"deps lines (passes/block): {deps}")
print(f"llama-bench eval runs:     {runs}")

# the steady block is the last (largest) one; the earlier block is the pp32
# phase, whose pass/graph ratio is >1 and which is NOT the census window.
waits_steady = int(blocks[-1][0])
tokens = float(runs[-1]) if runs else 33.0

# ---- 2. the CSV corroboration --------------------------------------------
rows = list(csv.DictReader(open(csv_path, errors='replace')))
pf = sorted((r for r in rows if r['kind'] == 'pass'), key=lambda r: float(r['t0_us']))
steady_n = deps[-1]
st = pf[len(pf) - steady_n:]
t0 = float(st[0]['t0_us'])
graphs = sorted((r for r in rows if r['kind'] == 'graph'), key=lambda r: float(r['t0_us']))
gs = [r for r in graphs if float(r['t0_us']) >= t0 - 1.0]
d2h = sorted((r for r in rows if r['kind'] == 'copy' and r['name'] == 'd2h'), key=lambda r: float(r['t0_us']))
sd = [r for r in d2h if float(r['t0_us']) >= t0 - 1.0]
sizes = collections.Counter(int(float(r['a'])) for r in sd)
per_tok_sizes = {s: n / tokens for s, n in sizes.items()}
copy_bytes_pt = sum(int(float(r['a'])) for r in sd) / tokens
copy_us_pt = sum(float(r['dur_us']) for r in sd) / tokens

print()
print(f"{'quantity':<52}{'value':>14}")
print("-" * 66)
print(f"{'steady passes (last deps line)':<52}{steady_n:>14}")
print(f"{'steady CSV pass rows sliced':<52}{len(st):>14}")
print(f"{'steady deferred waits (S20 counter)':<52}{waits_steady:>14}")
print(f"{'steady CSV graph rows':<52}{len(gs):>14}")
print(f"{'tokens (llama-bench eval runs)':<52}{tokens:>14.0f}")
print(f"{'deferred waits / token':<52}{waits_steady/tokens:>14.3f}")
print(f"{'passes / token':<52}{steady_n/tokens:>14.1f}")
print(f"{'graphs / pass (steady)':<52}{waits_steady/steady_n:>14.4f}")
print(f"{'d2h copies / token (h457 census)':<52}{copies_pt:>14.1f}")
print(f"{'d2h copies / token (this slice)':<52}{len(sd)/tokens:>14.1f}")
print(f"{'copies per deferred wait':<52}{copies_pt/(waits_steady/tokens):>14.3f}")
print(f"{'bytes / token':<52}{copy_bytes_pt:>14.0f}")
print(f"{'copy wall / token (us)':<52}{copy_us_pt:>14.1f}")
print(f"per-size/token: {dict(sorted(per_tok_sizes.items()))}")

# ---- 3. the pre-registered bound, applied literally ----------------------
waits_pt = waits_steady / tokens
print()
print(f"BOUND: waits {waits_pt:.1f} vs copies {copies_pt:.0f}")
if waits_pt >= copies_pt:
    saving = 0.0
    print(f"  one drain per deferred wait cannot reduce the count "
          f"(waits >= copies, {copies_pt/(waits_pt):.3f} copies per wait)")
    print(f"  max saving {saving:.0f} us = 0.00 % of {token_ms:.2f} ms")
    print(f"VERDICT: CLOSE pre-card -- the wait count, no build, no card.")
    sys.exit(0)
saving = (copies_pt - waits_pt) * floor_us
print(f"  max saving ({copies_pt:.0f} - {waits_pt:.1f}) x {floor_us:.2f} = "
      f"{saving:.0f} us = {100.0*saving/(token_ms*1000.0):.2f} % of {token_ms:.2f} ms")
if saving < floor_save:
    print(f"VERDICT: CLOSE pre-card -- {saving:.0f} us < the {floor_save:.0f} us "
          f"(0.5 %) floor, no build, no card.")
    sys.exit(0)
print("VERDICT: the bound licenses item 1 (the contract analysis). Do NOT")
print("         design or build before every batched result's consumer is named.")
PY
}

contract() {
    local csv="${1:-$CSV_DEFAULT}"
    local log="${2:-$LOG_DEFAULT}"
    [ -f "$csv" ] || { echo "  !! no csv: $csv" >&2; return 1; }
    "$PY" -I - "$csv" <<'PY'
import csv, sys, collections

rows = list(csv.DictReader(open(sys.argv[1], errors='replace')))
pf = sorted((r for r in rows if r['kind'] == 'pass'), key=lambda r: float(r['t0_us']))
st = pf[len(pf) - 13233:]
t0 = float(st[0]['t0_us'])
d2h = [r for r in rows if r['kind'] == 'copy' and r['name'] == 'd2h'
       and float(r['t0_us']) >= t0 - 1.0]
sizes = collections.Counter(int(float(r['a'])) for r in d2h)

# h457/h479 attribution of the seven sizes -> the host consumer of each read.
# The consumer is the code that called ggml_backend_tensor_get (ggml-gaudi.cpp:335),
# i.e. a CPU split op between two graphs, or llama.cpp's logits read.
CONSUMER = {
    192:    "cpu delta-tower island (ssm dt/beta); h479 SCALE 96 solo + SIGMOID 48 GDN",
    4096:   "cpu full-attention split (one k/v row), 2 per full-attn layer x 8? -> 16",
    8192:   "cpu GDN state island (h479 GET_ROWS/CPY 48 state + 48 conv)",
    24576:  "cpu conv cluster (h479 SILU/SSM_CONV 48), conv/norm out",
    40960:  "cpu GDN in-proj island (h479 GATED_DELT 48)",
    48128:  "UNRESOLVED in h457; 32 = 2 x 16 full-attn layers, shape matches ROPE's 32 splits (h479:33) -- not proven",
    993280: "llama.cpp logits read -> sampler (the only in-token large copy)",
}
print("the 337 copies, by size, with the host consumer that issues each read:")
print(f"{'bytes':>9} {'copies/tok':>10}  {'consumer (host side of ggml_backend_tensor_get)'}")
print("-" * 96)
tot = 0
for s in sorted(sizes, reverse=True):
    n = sizes[s] / 33.0
    tot += n
    print(f"{s:>9} {n:>10.0f}  {CONSUMER.get(s, 'UNATTRIBUTED')}")
print(f"{'total':>9} {tot:>10.0f}")
print()
print("S20 contract: get_tensor() drains the producing pass (launcher_drain_for_range")
print("-> inflight_touches -> synchronize, gaudi-launch.h:471-479) and then copies")
print("IN THE SAME CALL. The copy IS the consumer's read: there is no separate")
print("scheduled drain to defer. Holding a result to a later deferred wait means")
print("its consumer (a framework CPU split, or the sampler) runs on stale host")
print("bytes before that wait. FALSIFIER: a batched result read before its drain")
print("-> unsound, CLOSE, do not widen inflight_touches.")
print()
print("Each of the 337 consumers runs once per token, immediately after the")
print("producing graph; the only copy that could legitimately move is the logits")
print("one (993,280 B), and it is already the token's last read. Batching it")
print("with the next token's copies would delay the sampler -- a token stall.")
PY
}

refuse() {
    echo "  !! REFUSED: $1" >&2
    echo "     h487 item 0 closed the lane pre-card (401 deferred waits/token >= 337" >&2
    echo "     copies/token). No union accumulator, no sim, no build, no card." >&2
    echo "     Re-open only if the wait count or the copy census moves." >&2
    return 2
}

# the design/sim arms are documented so a later reader knows what they were
design_doc() {
    cat <<'DOC'
=== h487 design (NOT BUILT -- refused by item 0) ===
  The shape the bound would have licensed if waits < 337:
  one hlthunk copy of the union of B consecutive passes' dirty ranges, issued
  at the B-th deferred wait; the CBs of passes 1..B-1 kept alive until the
  sequence retires; two order proofs (a two-chunk order dump and a
  drain-on-touch check over the union).
  Why it is refused: 401 waits > 337 copies, so the batching unit (the wait)
  outnumbers the thing being batched, and item 1 shows each copy is a
  consumer's own read, not a deferrable drain.
DOC
}

case "${1:-}" in
    count)    shift; count "$@" ;;
    contract) shift; contract "$@" ;;
    design)   design_doc; refuse "items 2-3 (design) not licensed" ;;
    sim)      refuse "items 2-3 (sim) not licensed -- there is no design" ;;
    --help|-h|"")
        sed -n '2,40p' "$0" ;;
    *) echo "  !! unknown arm '$1' (count|contract|design|sim)" >&2; exit 1 ;;
esac
