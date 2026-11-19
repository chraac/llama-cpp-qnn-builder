#!/bin/bash
# h499 -- PRICE THE CPU-SPLIT ISLAND with the committed per-split gap instrument.
#
# STAGE 3 (plan correction): the lane's validation target (~15 ms = 32 % of
# 47.19 ms) is a 27B number (h445). A 1B island cannot validate it. The 1B
# Q4_0 cell faulted twice in stage 2 (repack readback); this stage runs ONE
# 1B Q4_K_M load as a pre-flight + mechanics check, then ONE 27B load for the
# price. The 27B is both the oracle's cell and the decision's cell.
#
# WHAT THE INSTRUMENT EMITS (dev 2d88d855c, -DGGML_GAUDI_PROFILING=on)
#   graph  one per Gaudi graph_compute (spans [entry, exit])
#   gap    the host interval between two graph_compute calls = the CPU split(s)
#          between them; c=1 marks a cross-token gap (excluded from the island)
#   token  a per-token sum, emitted only on get_tensor_async (logits read). A
#          llama-bench cell never reads logits, so `token` rows are expected to
#          be ABSENT -- the analyzer then windows by the MEASURED token period S
#          (the per-graph op-name sequence repeats every token) and groups the
#          trailing S-graph runs, excluding the warmup generation token.
#   pass   a device-busy span; its union inside a gap is the bracket (removed
#          from the raw gap to give host-only)
#   sync   forced drains (reported as the sync bracket)
#   copy   label h2d/d2h, b=1 on a d2h copy
#
# ARMS
#   preflight   ./gaudi-bringup smoke, then the 1B Q4_K_M cell
#               (-p 32 -n 64 -ngl 99 -nkvo 1 -r 1) -> h499_preflight.<rev>.{log,csv}
#               (a smoke failure stops before any model load; a cell fault stops
#                the session -- the 27B is NOT spent)
#   price       the 27B cell (-p 32 -n 32 -ngl 99 -nkvo 1 -r 1)
#               -> h499_price27.<rev>.{log,csv}
#   all         preflight, then price
#   analyze <csv> [decode_tokens] [token_ms]
#               card-free. token-row path when the count matches, else the
#               measured-period window. Prints raw gap, pass-union bracket,
#               host-only, d2h, island, sync, CVs, share of the token, and the
#               ratio to the 15 ms oracle.
#
# Usage: ./h499_probe.sh preflight | price | all
#        bash ./h499_probe.sh analyze <csv> [decode_tokens] [token_ms]
# ENV:   H499_MODEL_1B / H499_MODEL_27B (container paths),
#        H499_TIP (rev for default names), RUN_LOG_PATH (default /mnt/run_logs).
set -u

REPO_ROOT="$(cd "$(dirname "$0")/.." 2>/dev/null && pwd)"
MODEL_1B="${H499_MODEL_1B:-models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf}"
MODEL_27B="${H499_MODEL_27B:-models/Qwen3.8-27B-q4.gguf}"

if [ -d /mnt/build_gaudi ]; then
    IN_CONTAINER=1
    OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
    REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
else
    IN_CONTAINER=0
    OUT="$REPO_ROOT/run_logs/gaudi/device"
    REV="${H499_TIP:-$(cat "$REPO_ROOT/build_gaudi_h499/build_rev.txt" 2>/dev/null || echo unknown)}"
fi
mkdir -p "$OUT"

attest() { # $1 = log
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || {
        echo "  !! NO DEVICE ATTESTATION -- not a Gaudi2 run" >&2; return 1; }
    if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
        echo "  !! MOCK LAUNCHER -- nothing was computed" >&2; return 1
    fi
    return 0
}

run_smoke() {
    [ "$IN_CONTAINER" -eq 1 ] || { echo "run_smoke: not in the device container" >&2; exit 1; }
    cd /mnt/build_gaudi || exit 1
    REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
    local LOG="$OUT/${SMOKE_LABEL:-h499_smoke}.${REV}.log"
    echo "=== pre-flight -- gaudi-bringup smoke (rev $REV) ==="
    ./gaudi-bringup smoke > "$LOG" 2>&1
    local rc=$?
    # the smoke tool prints its own header (card: HL225, TPCs, RUNG 1 PASS); it
    # does not print the launcher attestation, so gate on its own lines.
    grep -q '^card: HL' "$LOG" || {
        echo "  !! smoke: no card line -- not a real device" >&2; tail -5 "$LOG" >&2; exit 1; }
    if ! grep -q 'smoke OK' "$LOG"; then
        echo "  !! smoke NOT green (exit $rc) -- no model load, stopping" >&2
        tail -5 "$LOG" >&2
        exit 1
    fi
    echo "  smoke OK ($LOG)"
    return 0
}

run_cell() { # $1 = label, $2 = model, $3 = n_predict
    local label="$1" model="$2" n="$3"
    [ "$IN_CONTAINER" -eq 1 ] || { echo "run_cell: not in the device container" >&2; exit 1; }
    cd /mnt/build_gaudi || exit 1
    REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
    local LOG="$OUT/h499_${label}.${REV}.log"
    local CSV="$OUT/h499_${label}.${REV}.csv"
    [ -f "$model" ] || { echo "  !! model missing: $model" >&2; exit 1; }
    rm -f "$CSV"
    echo "=== h499 $label -- $model, -p 32 -n $n -r 1 (rev $REV) ==="
    echo "  log: $LOG"
    echo "  csv: $CSV"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    GGML_GAUDI_PROFILE="$CSV" ./llama-bench -m "$model" -p 32 -n "$n" \
        -ngl 99 -nkvo 1 -r 1 > "$LOG" 2>&1
    local rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    attest "$LOG" || exit 1
    echo "  csv rows: $(wc -l < "$CSV" 2>/dev/null || echo 0)"
    for k in graph op pass copy gap token sync; do
        printf '    %-6s %s\n' "$k" "$(awk -F, -v k="$k" '$1==k{n++} END{print n+0}' "$CSV")"
    done
    echo "  llama-bench rows:"
    grep -E '^\| (Qwen|Llama|meta|qwen|llama)' "$LOG" | sed 's/^/    /' || true
    echo "  build: $(grep -m1 '^build:' "$LOG" || echo 'build: ?')"
    if [ "$rc" -ne 0 ]; then
        echo "  !! cell exited $rc -- stop; do not retry a faulted cell" >&2
        exit "$rc"
    fi
    return 0
}

# h517: the profiling build with the profiler OFF (empty GGML_GAUDI_PROFILE)
# and ON (a CSV path) on the SAME cell. The discriminator: if the OFF arm
# faults too, the repack-readback fault is the card's state, not the
# instrument. A fault stops the run -- never retry, never load the 27B after.
FAULT_RE='repack: reading the weight back failed|tpc_hbw_rresp_err'

run_h517_cell() { # $1 = arm label, $2 = model, $3 = n_predict, $4 = off|csv, $5 = log prefix (default h517)
    local arm="$1" model="$2" n="$3" mode="${4:-csv}" prefix="${5:-h517}"
    [ "$IN_CONTAINER" -eq 1 ] || { echo "run_h517_cell: not in the device container" >&2; exit 1; }
    cd /mnt/build_gaudi || exit 1
    REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
    local LOG="$OUT/${prefix}_${arm}.${REV}.log"
    local CSV="$OUT/${prefix}_${arm}.${REV}.csv"
    [ -f "$model" ] || { echo "  !! model missing: $model" >&2; exit 1; }
    rm -f "$CSV"
    local prof=""
    [ "$mode" = csv ] && prof="$CSV"
    echo "=== h517 $arm -- $model, -p 32 -n $n -ngl 99 -nkvo 1 -r 1, GGML_GAUDI_PROFILE='${prof}' (rev $REV) ==="
    echo "  log: $LOG"
    echo "  csv: ${prof:-<none, profiler off>}"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    # empty assignment = profiler off (gaudi-prof.h treats "" as off); the
    # binary is the same GGML_GAUDI_PROFILING build either way.
    GGML_GAUDI_PROFILE="$prof" timeout 1800 ./llama-bench -m "$model" -p 32 -n "$n" \
        -ngl 99 -nkvo 1 -r 1 > "$LOG" 2>&1
    local rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    attest "$LOG" || exit 1
    if [ -n "$prof" ]; then
        echo "  csv rows: $(wc -l < "$CSV" 2>/dev/null || echo 0)"
        for k in graph op pass copy gap token sync; do
            printf '    %-6s %s\n' "$k" "$(awk -F, -v k="$k" '$1==k{n++} END{print n+0}' "$CSV" 2>/dev/null)"
        done
    fi
    echo "  llama-bench rows:"
    grep -E '^\| (Qwen|Llama|meta|qwen|llama)' "$LOG" | sed 's/^/    /' || true
    if grep -Eq "$FAULT_RE" "$LOG"; then
        echo "  !! FAULT: repack readback -- recording verbatim, stopping (no retry)" >&2
        grep -nE 'not completed|no pass snapshot|LIN_DMA|repack|failed|error' "$LOG" | sed 's/^/    /' >&2
        exit 3
    fi
    if [ "$rc" -ne 0 ]; then
        echo "  !! $arm exited $rc -- stop; do not retry a faulted cell" >&2
        tail -20 "$LOG" | sed 's/^/    /' >&2
        exit "$rc"
    fi
    return 0
}

# ------------------------------------------------------------- h538 -------
# h538 (label-only wrapper, no new measurement logic): the h499 instrument
# under the mandated h538_ artifact prefix. The LUT arena is a hard gate --
# h525 proved a fresh tree without kernels/tpc_func_lut*.bin faults the card
# (CS 176 tpc_hbw_rresp_err), so refuse to load any model before checking it.
run_h538_cell() { # $1 = arm label, $2 = model, $3 = n_predict
    local lut1=/mnt/build_gaudi/kernels/tpc_func_lut.bin lut32=/mnt/build_gaudi/kernels/tpc_func_lut32.bin
    echo "=== h538 LUT arena: $(ls /mnt/build_gaudi/kernels/tpc_func_lut*.bin 2>/dev/null | tr '\n' ' ')"
    if [ ! -f "$lut1" ] || [ ! -f "$lut32" ]; then
        echo "  !! LUT arena incomplete -- refusing to load a model (h525)" >&2; exit 1
    fi
    run_h517_cell "$@" csv h538
}

# ------------------------------------------------------------- analyze ---
analyze_arm() {
    python -I - "$@" <<'PY'
import sys, statistics as st

def load(path):
    rows = []
    with open(path) as f:
        f.readline()
        for line in f:
            p = line.rstrip("\n").split(",")
            if len(p) != 7: continue
            try:
                t0, dur = float(p[2]), float(p[3])
                a, b, c = int(float(p[4])), int(float(p[5])), int(float(p[6]))
            except ValueError:
                continue
            rows.append((p[0], p[1], t0, dur, a, b, c))
    return rows

def union_overlap(ivs, t0, t1):
    if t1 <= t0: return 0.0
    segs = []
    for (a, b) in ivs:
        lo, hi = max(a, t0), min(b, t1)
        if hi > lo: segs.append((lo, hi))
    if not segs: return 0.0
    segs.sort(); total = 0.0; cs, ce = segs[0]
    for lo, hi in segs[1:]:
        if lo <= ce: ce = max(ce, hi)
        else: total += ce - cs; cs, ce = lo, hi
    total += ce - cs; return total

def contain(t0, t1, rows):
    return sum(rd for (rt, rd) in rows if rt >= t0 and rt <= t1)

def cv(xs):
    return 100.0 * st.pstdev(xs) / st.mean(xs) if len(xs) > 1 and st.mean(xs) else 0.0

def win(gs, passes, d2hs, syncs):
    """per-token metrics over a list of gap rows; returns dict or None."""
    if not gs: return None
    raw = sum(g[3] for g in gs); ho = d2h = sb = 0.0
    for g in gs:
        g0, g1 = g[2], g[2] + g[3]
        ho  += max(0.0, g[3] - union_overlap(passes, g0, g1))
        d2h += contain(g0, g1, d2hs)
        sb  += contain(g0, g1, syncs)
    return dict(raw=raw, ho=ho, d2h=d2h, sync=sb,
                island=max(0.0, ho - d2h), ng=len(gs), dur=None)

def print_stats(per, token_ms, want, label):
    dec = per
    ho=[p["ho"] for p in dec]; isl=[p["island"] for p in dec]
    d2=[p["d2h"] for p in dec]; sb=[p["sync"] for p in dec]
    raw=[p["raw"] for p in dec]
    mho=st.mean(ho); misl=st.mean(isl); msb=st.mean(sb); mraw=st.mean(raw)
    print(f"--- {label} per-token (ms) ---")
    print(f"raw gap     mean={mraw/1e3:.2f} med={st.median(raw)/1e3:.2f} CV={cv(raw):.1f}%")
    print(f"pass-union  mean={(mraw-mho)/1e3:.2f} ({100.0*(mraw-mho)/mraw if mraw else 0:.1f}% of raw)")
    print(f"host-only   mean={mho/1e3:.2f} med={st.median(ho)/1e3:.2f} CV={cv(ho):.1f}%")
    print(f"d2h         mean={st.mean(d2)/1e3:.3f} med={st.median(d2)/1e3:.3f} CV={cv(d2):.1f}%")
    print(f"island      mean={misl/1e3:.2f} med={st.median(isl)/1e3:.2f} "
          f"CV={cv(isl):.1f}% p10={sorted(isl)[len(isl)//10]/1e3:.2f} "
          f"p90={sorted(isl)[9*len(isl)//10]/1e3:.2f}")
    print(f"sync bracket mean={msb/1e3:.3f} ({100.0*msb/mho if mho else 0:.1f}% of host-only, "
          f"{100.0*msb/misl if misl else 0:.1f}% of island)")
    if misl:
        print(f"non-island (d2h) share of island = {100.0*st.mean(d2)/misl:.1f}%")
    print(f"vs oracle 15.0 ms: island/15 = {misl/1e3/15.0:.3f}x ({misl/1e3/15.0-1:+.1%})")
    if token_ms:
        # h545: misl is in us and token_ms in ms; without /1e3 this printed
        # 14384 % for 16.58 us of a 116.144 ms token.
        print(f"share of the token ({token_ms:.2f} ms, same log) = {100.0*(misl/1e3)/token_ms:.1f}%")
    if want:
        print(f"tokens reported={len(per)} (decode-token count {want})")

def main():
    path = sys.argv[1]
    want = int(sys.argv[2]) if len(sys.argv) > 2 else None
    token_ms = float(sys.argv[3]) if len(sys.argv) > 3 else None
    rows = load(path)
    kinds = {}
    for r in rows: kinds[r[0]] = kinds.get(r[0], 0) + 1
    print("kinds:", dict(sorted(kinds.items())))
    gaps  = [r for r in rows if r[0] == "gap"]
    toks  = [r for r in rows if r[0] == "token"]
    # h538: `pass` rows are (t0_us, dur_us) and union_overlap() expects (start, end).
    # They were fed raw, so every interval failed `hi > lo` (dur << t0) and the
    # pass-union was always 0 -- the printed "island" absorbed the device drain
    # (75.81 ms / +405 % on the h538 27B CSV; 16.6 ms with this fix, reproducing
    # h499's 16.9). copy/sync stay (t0, dur): contain() reads only the start.
    passes= [(r[2], r[2] + r[3]) for r in rows if r[0] == "pass"]
    d2hs  = [(r[2], r[3]) for r in rows if r[0] == "copy" and r[5] == 1]
    syncs = [(r[2], r[3]) for r in rows if r[0] == "sync"]
    graphs= sorted([r for r in rows if r[0] == "graph"], key=lambda r: r[2])
    ops   = sorted([r for r in rows if r[0] == "op"], key=lambda r: r[2])
    print(f"gaps={len(gaps)} tokens={len(toks)} passes={len(passes)} "
          f"d2h={len(d2hs)} sync={len(syncs)} graphs={len(graphs)} ops={len(ops)}")

    # ---- path A: token rows, accepted only when they == the decode count ----
    if toks and (want is None or len(toks) == want):
        by_index = {r[4]: r for r in sorted(gaps, key=lambda r: r[2])}
        per = []
        for tr in sorted(toks, key=lambda r: r[2]):
            a_cnt, b_end = tr[4], tr[5]
            gs = [by_index[i] for i in range(b_end - a_cnt, b_end) if i in by_index]
            p = win(gs, passes, d2hs, syncs)
            if p is None: continue
            errs = abs(tr[3] - p["raw"])
            p["rowerr"] = errs
            per.append(p)
        print(f"ACCEPT token rows: count == decode-token count ({len(toks)}); "
              f"max |token.row - sum(gaps)| = {max(p['rowerr'] for p in per):.3f} us")
        print_stats(per, token_ms, want, "decode")
        return
    if toks:
        print(f"token rows={len(toks)} != decode-token count {want}: use the measured-period window")

    # ---- path B: window by the MEASURED token period S ----
    # llama-bench never reads logits, so no `token` rows exist: delimit the
    # decode region by graph DURATION (a prefill split runs 32 tokens through a
    # matmul and is an order of magnitude slower than a decode split), then
    # refine S downward with the per-graph op-name signature. The signature
    # alone cannot fix S: the model's layers repeat, so the split sequence is
    # periodic with the per-LAYER period, not just the per-token one -- the
    # largest valid period <= the duration upper bound is the token period.
    graphs = [g for g in graphs if g[3] > 0]
    if want is None:
        print("supply the decode-token count: analyze <csv> <tokens> [token_ms]"); return
    if len(graphs) < 4:
        print("not enough graph rows to window"); return

    import bisect
    op_ts = [o[2] for o in ops]
    sigs = []
    for g in graphs:
        lo = g[2]; hi = g[2] + g[3]
        i0 = bisect.bisect_left(op_ts, lo); i1 = bisect.bisect_right(op_ts, hi)
        sigs.append(tuple(o[1] for o in ops[i0:i1]))

    n = len(graphs)
    durs = [g[3] for g in graphs]
    tail = durs[-min(200, n):]
    thr = 4.0 * st.median(tail)
    decode_start = 0
    for i in range(n - 1, -1, -1):
        if durs[i] > thr:
            decode_start = i + 1
            break
    decode_n = n - decode_start
    US = decode_n // (want + 1)   # (want timed tokens + 1 warmup gen token)
    print(f"decode delim: {decode_start} graph(s) before the last slow prefill split, "
          f"decode_n={decode_n} (thr {thr/1e3:.2f} ms); upper bound S<={US}; "
          f"crude G=graphs/tokens={n/want:.2f}")
    if US < 4:
        print("  !! decode region too short to hold want+1 tokens; cannot window"); return
    S = US
    for s in range(US, 3, -1):
        if all(sigs[i] == sigs[i - s] for i in range(n - (want + 1) * s, n)):
            S = s; break
    print(f"measured token period S={S} graphs/token "
          f"(signature-verified over {want+1} trailing tokens)")
    gs_sorted = sorted(gaps, key=lambda r: r[2])
    if len(gs_sorted) != n - 1:
        print(f"  note: gaps={len(gs_sorted)} != graphs-1={n-1}; pairing may be off")

    def token_gaps(start):
        # gap j sits between graph j and graph j+1 -> internal j in [start, start+S-2]
        return gs_sorted[start:start + S - 1] if start + S - 1 <= len(gs_sorted) else []

    # groups from the END: the last `want` S-graph runs are the timed tokens;
    # the run before them is the warmup generation token (reported, excluded).
    per = []
    for gidx in range(want + 1):
        start = n - (gidx + 1) * S
        gs = token_gaps(start)
        p = win(gs, passes, d2hs, syncs)
        if p is None: continue
        p["idx"] = gidx
        per.append(p)
    warm = [p for p in per if p["idx"] == want]
    dec  = [p for p in per if p["idx"] < want][::-1]
    if not dec:
        print("  !! no complete token group inside the decode region; cannot window"); return
    if warm:
        print(f"warmup gen token (excluded): raw={warm[0]['raw']/1e3:.2f} ms "
              f"island={warm[0]['island']/1e3:.2f} ms")
    print_stats(dec, token_ms, want, "decode")
    # cross-token gap (between the last two timed tokens) for the record
    j = n - S - 1
    if 0 <= j < len(gs_sorted):
        print(f"cross-token gap (excluded from the island): {gs_sorted[j][3]/1e3:.3f} ms")

main()
PY
}

case "${1:-}" in
    preflight) run_smoke; run_cell preflight "$MODEL_1B" 64 ;;
    price)     run_cell price27 "$MODEL_27B" 32 ;;
    all)       run_smoke; run_cell preflight "$MODEL_1B" 64 || exit $?; echo; run_cell price27 "$MODEL_27B" 32 ;;
    # h517 discriminator: OFF first; if it faults the session stops before the
    # ON arm and before any 27B load.
    off)       SMOKE_LABEL=h517_smoke run_smoke; run_h517_cell off "$MODEL_1B" 64 off ;;
    on)        run_h517_cell on "$MODEL_1B" 64 csv ;;
    disc)      SMOKE_LABEL=h517_smoke run_smoke; \
               run_h517_cell off "$MODEL_1B" 64 off || exit $?; echo; \
               run_h517_cell on "$MODEL_1B" 64 csv ;;
    price27)   run_h517_cell price27 "$MODEL_27B" 32 csv ;;
    h538)      SMOKE_LABEL=h538_smoke run_smoke; \
               run_h538_cell 1b "$MODEL_1B" 64 || exit $?; echo; \
               run_h538_cell 27b "$MODEL_27B" 32 ;;
    analyze)   shift; analyze_arm "$@" ;;
    *) echo "usage: $0 preflight | price | all | off | on | disc | price27 | h538 | analyze <csv> [tokens] [token_ms]" >&2; exit 2 ;;
esac
