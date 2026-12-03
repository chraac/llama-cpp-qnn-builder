#!/bin/bash
# h1244 -- the server path's first 27B product number: `llama-server --parallel 1`
# decode (timings.predicted_per_second) at the shipped defaults, against a
# `llama-bench -p 512 -n 64` row from the SAME build, plus every server-only
# term with a number (transport, the L10 hit rate, the per-token op/graph count)
# and the first correctness gate of the L10 pass cache on the server path.
#
# BAR (pre-registered, plans/h1244): |server t/s - bench tg64| <= 3 %, else the
# gap is attributed to <= 2 named terms.  TEXT: the server's greedy 64-token
# completion == the CLI's, and cache-ON == cache-OFF -- a mismatch is a DEFECT
# (exit 1, the lane stops).  Baseline: the FLAGLESS default (no GGML_GAUDI_*
# set by this driver except the one B-arm variable); -nkvo OFF (host KV, the
# bench's regime); the in-plane decode body ON by its own default.
#
# Two containers, 4 x 27B loads, zero builds.  ONE `bash -c` per container: the
# `run --rm -T` form kills a long-lived server at container exit, so the server
# and every request against it live in the same script invocation.
#   A  llama-server (default env, L10 ON by compose)  [load 1]
#        warm (pp512 + 1 decode), wget floor, 3 sequential /completion
#        (n_predict 64, cache_prompt false, a 512-token prompt), one
#        /v1/chat/completions (the text gate's CLI-shaped request), stop
#      llama-cli text reference (-c 4608 -n 64 --temp 0 -st)  [load 2]
#   B  llama-bench -p 512 -n 64 -r 3 -ngl 99 -lm dio          [load 1]
#      llama-server with GGML_GAUDI_PASS_CACHE=0 (set INSIDE this script, on the
#        server process only) + the same requests + one census probe  [load 2]
#
# The server recipe = h1111's start_server / parse_resp with: --parallel 1,
# -c 4608 (the KV pool), NO -nkvo (host KV), -lm dio (the bench's load mode),
# --no-warmup + --cache-ram 0.  --no-warmup is the ONE deliberate flag: the
# stock warm-up is a 2-token zero-state prefill that would add an unknown graph
# count to the census differential below; the explicit warm request replaces it
# and the measured requests stay in the steady state.
#
# TEXT GATE SHAPE (this tip): llama-cli is a client of an in-process
# llama-server; its `-p` prompt goes through the model's chat template and the
# model's <think> block is rendered as "[Start thinking] ... [End thinking]".
# So the server-side reference is /v1/chat/completions with the SAME single user
# message: message.reasoning_content / message.content are compared to the CLI's
# rendering split at those markers (both whitespace-stripped at the field
# boundaries; the CLI console's framing newlines are not reproducible).  The
# measured /completion contents are compared exactly: A's three identical, and
# A == B (cache ON vs OFF).
#
# PER-TOKEN CENSUS.  `[gaudi-timing] --- L10 census` is one process-cumulative
# line (atexit; counted on replay too, so cache ON/OFF count alike).  Per-token
# counts come from a differential on the SERVER pair, and the bench is solved
# with the server's pp count:
#   server A = c0 + 5*P + 253*T   (warm: 1 pp512 + 1 decode; 3 x (1 pp512 + 63
#                                  decodes): the first token comes from the
#                                  prompt's logits, predicted_ms spans n_gen-1;
#                                  the chat request: the templated prompt (512 +
#                                  ~13 tokens: the same kernel class, so the same
#                                  split count) + 63 decodes)
#   server B = A + P              (one extra /completion with n_predict 1: a
#                                  pp512 and zero decodes)  =>  P = B - A
#   c0 = (the first `[gaudi-pass-cache] 1 graph(s) stored .. M misses` line's
#         M) - 1 = the graphs before the first request (0 with --no-warmup)
#   T_server = (A - c0 - 5P) / 253
#   bench    = c0b + 4*P + 193*T  (pp512 instance: 1 warmup + 3 reps of 512
#                                  tokens; tg64 instance: 1 warmup + 3 x 64
#                                  decodes from an empty context, n_ctx 64)
#   T_bench  = (C - c0b - 4P) / 193   -- P is the server's; the sensitivity is
#                                  4/193 per graph of P (0.14 % per 10 % of P)
#   ops likewise (ops_B - ops_A = the pp512 op count).
# Falsifier: T_server or ops/token differ from the bench's by > 1 % -> the
# server builds a different graph; a term, not noise.
#
# Refuses to run unless build_rev.txt starts with <rev> and llama-server,
# llama-bench and llama-cli each report that rev on --version.  Logs:
#   h1244_{server_A,server_B,bench_B,cli_A}.<rev>.log  h1244_summary.<rev>.log
#   h1244_req.<rev>.csv  h1244_prompt.<rev>.txt  (+ the response JSONs)
#
# Runs INSIDE the device container (cwd /mnt/build_gaudi) through run_device.sh,
# which ships build_gaudi/ ONLY -- copy this file there first (h347):
#   ./docker-gaudi/run_device.sh --host chraac@192.168.1.115 -- ./h1244_probe.sh <rev> A
#   ./docker-gaudi/run_device.sh --host chraac@192.168.1.115 -- ./h1244_probe.sh <rev> B
# The image has wget (no curl) and python3.  Exit 0 = every gate green.
set -u

EXPECT_REV="${1:-}"
PART="${2:-}"
case "$PART" in
    A|B) ;;
    *) echo "usage: $0 <rev-prefix> A|B   (in the device container; A then B, one container each)" >&2; exit 2 ;;
esac
[ -d /mnt/build_gaudi ] || { echo "h1244: not in the device container (no /mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1

REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
case "$EXPECT_REV" in
    *[!0-9a-f]*|'') echo "h1244: REFUSE: arg 1 must be the go message's rev prefix (hex), got '$EXPECT_REV'" >&2; exit 1 ;;
esac
[ "${#EXPECT_REV}" -ge 7 ] || { echo "h1244: REFUSE: rev prefix '$EXPECT_REV' shorter than 7 chars" >&2; exit 1; }
case "$REV" in
    "$EXPECT_REV"*) ;;
    *) echo "h1244: REFUSE: build_rev.txt is '$REV', expected a prefix '$EXPECT_REV' -- not this build" >&2; exit 1 ;;
esac

OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
export LD_LIBRARY_PATH="/mnt/build_gaudi:${LD_LIBRARY_PATH:-}"
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels

M27=models/Qwen3.8-27B-q4.gguf
PORT=8099
NC=4608                 # -c: the KV pool; --parallel 1 -> n_ctx_slot 4608
NP=64                   # n_predict: 64 tokens = 63 decode steps
TARGET_TOK=512          # the prompt, by the server's own /tokenize count
TOK_TOL=8               # gate: 512 +- 8
SUMLOG="$OUT/h1244_summary.$REV.log"
CSV="$OUT/h1244_req.$REV.csv"
PROMPT_FILE="$OUT/h1244_prompt.$REV.txt"
BASE="http://127.0.0.1:$PORT"
PY=/tmp/h1244_util.py

FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|completion STALLED|Device or resource busy|hlthunk_device_memory_alloc failed|spills to VLM|no usable device|segmentation|PAGE_FAULT|ggml_abort|exceeds the available context size|out of memory|OOM'
fail=0
note()  { echo "$@" | tee -a "$SUMLOG"; }
load1() { awk '{print $1}' /proc/loadavg; }
stamp() { echo "host: load $(load1) (5m $(awk '{print $2}' /proc/loadavg) 15m $(awk '{print $3}' /proc/loadavg))  $(grep MemAvailable /proc/meminfo)"; }
# the 27B load on a 14 GB host: wait for a quiet machine before each load
wait_clean() { local i=0 max="${1:-24}" l; while [ "$i" -lt "$max" ]; do l=$(load1); awk "BEGIN{exit !($l < 1.0)}" && return 0; sleep 5; i=$((i+1)); done; return 1; }
pre_load() { local pre; if wait_clean 24; then pre=$(load1); else pre=$(load1); note "  (host not quiet after 120 s: load $pre -- loading anyway, recorded)"; fi; note "  pre-load load=$pre  $(stamp)"; }

attest() { # <log>
    grep -aq '\[gaudi-device\] hlthunk launcher: card' "$1" || { echo "  !! NO ATTESTATION in $1" >&2; return 1; }
    grep -aq '\[gaudi-device\] MOCK launcher' "$1" && { echo "  !! MOCK launcher in $1 -- no card compute" >&2; return 1; }
    grep -am1 '\[gaudi-device\] hlthunk launcher: card' "$1" | cut -c1-120 | sed 's/^/  /'
    return 0
}
fault_gate() { # <log>
    if grep -aqE "$FAULT_RE" "$1"; then
        echo "  !! FAULT in $1 -- the lane STOPS here:" >&2; grep -aEm3 "$FAULT_RE" "$1" >&2
        kill "${SPID:-0}" 2>/dev/null
        exit 1
    fi
    return 0
}

# ---- the pre-flight: same build, tools, regime, kernel arena -----------------
[ "$PART" = A ] && : > "$SUMLOG"
note "== h1244 $PART  rev=$REV (expected prefix $EXPECT_REV)  $(date -u +%Y-%m-%dT%H:%M:%SZ)  $(stamp)"
VER_OK=1
for b in llama-server llama-bench llama-cli; do
    [ -x "$b" ] || { echo "h1244: REFUSE: $b missing from the build tree" >&2; exit 1; }
    # h1244 fix: llama-bench prints its device-info line FIRST on --version, so
    # the commit stamp sits past char 90 -- test the FULL string, display a cut one.
    v="$(./"$b" --version 2>&1 | tr '\n' ' ')"
    case "$v" in *"$REV"*) ;; *) VER_OK=0 ;; esac
    note "  binary $b: $(printf '%s' "${v:-<no output>}" | cut -c1-90)"
done
[ "$VER_OK" = 1 ] || { echo "h1244: REFUSE: a binary does not report build_rev $REV on --version" >&2; note "  !! SAME-BUILD GATE FAIL"; exit 1; }
note "  same-build gate: PASS (server, bench, cli report $REV); build_rev.txt mtime $(date -u -r build_rev.txt +%FT%TZ 2>/dev/null)"
for f in llama-server libllama-server-impl.so llama-bench llama-cli; do
    [ -e "$f" ] && note "    mtime $f: $(date -u -r "$f" +%FT%TZ 2>/dev/null)"
done
command -v wget    >/dev/null 2>&1 || { echo "h1244: REFUSE: no wget in the image" >&2; exit 1; }
command -v python3 >/dev/null 2>&1 || { echo "h1244: REFUSE: no python3 in the image" >&2; exit 1; }
[ -f "$M27" ] || { echo "h1244: REFUSE: missing $M27" >&2; exit 1; }
[ -f kernels/tpc_func_lut.bin ] && [ -f kernels/tpc_func_lut32.bin ] || { echo "h1244: REFUSE: LUT arena incomplete (kernels/tpc_func_lut*.bin; h525)" >&2; exit 1; }
ls kernels/*_gaudi2.o >/dev/null 2>&1 || { echo "h1244: REFUSE: no kernels/*_gaudi2.o in the tree" >&2; exit 1; }

# The baseline is the FLAGLESS default: compose forwards these EMPTY.  A non-empty
# one means the host set it -- not the baseline; refuse rather than record it.
for k in GGML_GAUDI_Q4_XD_IN_PLANE GGML_GAUDI_GEMV_SP GGML_GAUDI_Q4_DECODE_PARTS GGML_GAUDI_Q4_ROT GGML_GAUDI_PC_DIFF; do
    eval "v=\${$k:-}"
    [ -z "$v" ] || { echo "h1244: REFUSE: $k='$v' is set -- the baseline is the flagless default" >&2; exit 1; }
done
[ "${GGML_GAUDI_PASS_CACHE:-}" = 1 ] || { echo "h1244: REFUSE: GGML_GAUDI_PASS_CACHE='${GGML_GAUDI_PASS_CACHE:-}' (compose default is 1; run through run_device.sh, not docker exec)" >&2; exit 1; }
note "  regime: GGML_GAUDI_PASS_CACHE=${GGML_GAUDI_PASS_CACHE} (A/bench ON; B's server =0 on its own process)  Q4_KERNEL=${GGML_GAUDI_Q4_KERNEL:-<unset>}  LAUNCH=$GGML_GAUDI_LAUNCH  xd-in-plane/GEMV_SP/DECODE_PARTS unset (defaults)"
[ "$PART" = B ] && { [ "${GGML_GAUDI_PASS_CACHE_MULTI:-}${GGML_GAUDI_PASS_CACHE_FILL:-}" = "" ] || note "  NOTE: PASS_CACHE_MULTI/FILL set (${GGML_GAUDI_PASS_CACHE_MULTI:-}/${GGML_GAUDI_PASS_CACHE_FILL:-})"; }

# ---- helpers (python3 does JSON; wget does HTTP) ------------------------------
cat > "$PY" <<'PYEOF'
import json, sys, re, hashlib, urllib.request

def rd(p): return open(p, encoding='utf-8', errors='replace').read()
def wr(p, s): open(p, 'w', encoding='utf-8', newline='').write(s)
def sha(s): return hashlib.sha256(s.encode('utf-8')).hexdigest()

def post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode('utf-8'),
                                 headers={'Content-Type': 'application/json'}, method='POST')
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8'))

def tokenize(base, text, add_special=True):
    return post(base + '/tokenize', {'content': text, 'add_special': add_special}, 120)['tokens']

def fitprompt(base, textfile, target, out):      # whole-word prefix of the text whose token count is nearest the target
    words = rd(textfile).split()
    n_full = len(tokenize(base, ' '.join(words)))
    w, best, seen = max(1, round(len(words) * target / n_full)), None, set()
    while w not in seen:
        seen.add(w)
        cand = ' '.join(words[:w]); n = len(tokenize(base, cand))
        if best is None or abs(n - target) < abs(best[1] - target): best = (cand, n)
        if abs(n - target) <= 2: break
        w = max(1, min(len(words), round(w * target / n)))
    wr(out, best[0]); print(best[1])

def mkbody(promptfile, n_predict, out):            # /completion: h1111's body + ignore_eos
    wr(out, json.dumps({'prompt': rd(promptfile), 'n_predict': int(n_predict), 'temperature': 0,
                        'cache_prompt': False, 'stream': False, 'ignore_eos': True}))

def mkchat(promptfile, out, n_predict=64):         # /v1/chat/completions: the CLI's single user message
    wr(out, json.dumps({'messages': [{'role': 'user', 'content': rd(promptfile)}], 'stream': False,
                        'temperature': 0, 'max_tokens': int(n_predict), 'ignore_eos': True,
                        'cache_prompt': False}))

def parse(resp):   # -> "prompt_n predicted_n predicted_per_second predicted_ms prompt_ms cache_n ntok content_sha tokens_sha content_len stop_type"
    try:
        d = json.load(open(resp, encoding='utf-8')); t = d.get('timings') or {}
        toks = d.get('tokens') or []; c = d.get('content') or ''
        print('%d %d %.4f %.4f %.4f %d %d %s %s %d %s' % (
            int(t['prompt_n']), int(t['predicted_n']), float(t['predicted_per_second']),
            float(t['predicted_ms']), float(t.get('prompt_ms', 0.0)), int(t.get('cache_n', -1)),
            len(toks), sha(c)[:16] if c else 'EMPTY', sha(json.dumps(toks))[:16] if toks else 'NA',
            len(c), str(d.get('stop_type', '-'))))
    except Exception:
        print('NA NA NA NA NA NA NA NA NA NA NA')

def chatfields(resp, prefix):                      # -> "<prefix>.R" "<prefix>.C" (stripped); prints their lengths, or NA NA
    try:
        d = json.load(open(resp, encoding='utf-8'))
        m = d['choices'][0]['message']
        R = (m.get('reasoning_content') or '').strip(); C = (m.get('content') or '').strip()
        wr(prefix + '.R', R); wr(prefix + '.C', C); print(len(R), len(C))
    except Exception:
        print('NA NA')

def clean(s):
    s = re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', s)
    s = re.sub(r'\[gaudi-[^\n]*\n?', '', s)
    return re.sub(r'[\x00-\x08\x0b-\x1f\x7f]', '', s)

def cliextract(log, promptfile, prefix):           # the CLI's rendering -> "<prefix>.R"/".C"/".filtered.log"
    s = clean(rd(log)); prompt = rd(promptfile).strip(); i = s.find('> ' + prompt)
    wr(prefix + '.filtered.log', s)
    e = s.find('[ Prompt:', i + 2 + len(prompt)) if i >= 0 else -1
    if i < 0 or e < 0: print('NA NA'); return
    body = s[i + 2 + len(prompt):e]                # everything the console printed between the echo and the perf line
    if '[Start thinking]' in body and '[End thinking]' in body:
        R = body.split('[Start thinking]', 1)[1].split('[End thinking]', 1)[0]; C = body.split('[End thinking]', 1)[1]
    else:
        R, C = '', body
    R = R.strip(); C = C.strip(); wr(prefix + '.R', R); wr(prefix + '.C', C); print(len(R), len(C))

def benchrows_fields(log):                        # -> [pp512 tps, pp512 sd, tg64 tps, tg64 sd] (NA-filled when a row is absent)
    s = re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', rd(log)); out = {}
    for m in re.finditer(r'\|\s*(pp\d+|tg\d+)\s*\|\s*([\d.]+)\s*±\s*([\d.]+)\s*\|', s):
        out[m.group(1)] = (m.group(2), m.group(3))
    p = out.get('pp512', ('NA', 'NA')); t = out.get('tg64', ('NA', 'NA'))
    return [p[0], p[1], t[0], t[1]]

def benchrows(log): print(' '.join(benchrows_fields(log)))

def census_fields(log):   # -> [graphs chunks ops flushes fills | hits misses hit% | first-store misses], NA-filled when absent
    s = rd(log)
    c = re.findall(r'L10 census: (\d+) graphs, submitted (\d+) chunks, (\d+) ops over (\d+) flushes, (\d+) host fills', s)
    if not c: return ['NA'] * 9
    f = re.findall(r'pass cache FINAL: (\d+) hits, (\d+) misses \(([\d.]+) % hit\)', s)
    m = re.search(r'\[gaudi-pass-cache\] 1 graph\(s\) stored, (\d+) hits, (\d+) misses', s)
    f = f[-1] if f else ('0', '0', 'NA')           # the LAST census is the atexit one (an earlier block can be zeros)
    return list(c[-1]) + [f[0], f[1], f[2], (m.group(2) if m else 'NA')]

def census(log): print(' '.join(census_fields(log)))

def table(csv, a_srv, b_srv, bench_log):           # the deliverable table: CSV columns are
    rows = [l.split(',') for l in rd(csv).splitlines() if l and not l.startswith('part,')]   # part,kind,req,rc,wall_ms,prompt_n,
    def med(v): v = sorted(v); return v[len(v)//2] if len(v) % 2 else (v[len(v)//2-1] + v[len(v)//2]) / 2.0   # predicted_n,tps,pred_ms,prompt_ms,...
    def msr(part): return [r for r in rows if r[0] == part and r[1] == 'measured' and r[3] == '0' and r[5] != 'NA']
    A, B = msr('A'), msr('B')
    ca, cb, cn = census_fields(a_srv), census_fields(b_srv), census_fields(bench_log)
    br = benchrows_fields(bench_log)
    row = lambda k, v: print('  %-36s %s' % (k, v))
    row('server A t/s (median of %d)' % len(A), '%.2f' % med([float(r[7]) for r in A]) if A else 'NA')
    row('server B t/s (PASS_CACHE=0, median)', '%.2f' % med([float(r[7]) for r in B]) if B else 'NA')
    if not A or not B or 'NA' in ca[:1] + cb[:1] + cn[:1] + br:
        row('table', 'incomplete (A rows=%d, B rows=%d, census A=%s B=%s bench=%s, bench rows=%s)' % (len(A), len(B), ca[0], cb[0], cn[0], ' '.join(br))); return
    tg = float(br[2]); pp = float(br[0])
    tps = med([float(r[7]) for r in A]); pm = med([float(r[8]) for r in A]); pr = med([float(r[9]) for r in A]); wl = med([float(r[4]) for r in A])
    bm  = med([float(r[7]) for r in B]) if B else float('nan')
    G, O = lambda x: int(x[0]), lambda x: int(x[2])
    dG, dO = G(cb) - G(ca), O(cb) - O(ca)          # the extra pp512 of B's probe request
    Ts, Tos = (G(ca) - 5*dG) / 253.0, (O(ca) - 5*dO) / 253.0   # A = c0 + 5P + 253T (warm, 3 measured, the chat request)
    Tb, Tob = (G(cn) - 4*dG) / 193.0, (O(cn) - 4*dO) / 193.0  # bench = c0b + 4P + 193T
    tr  = wl - (pm + pr)                           # (i)  transport: the client wall minus the server's own two spans
    dv  = pm - 63.0 * 1000.0 / tg                  # (ii) decode-side: predicted_ms (63 steps) minus 63 bench tokens
    pf  = pr - 512000.0 / pp                       # prefill term: prompt_ms minus the bench's pp512 (guard row)
    wb  = 512000.0 / pp + 63.0 * 1000.0 / tg       # the bench-equivalent request: one pp512 + 63 decode steps
    row('bench pp512 / tg64 t/s', '%s +- %s / %s +- %s' % tuple(br))
    row('gap % (A vs tg64)', '%+.2f %%   (= server_tps / tg64 - 1)' % ((tps / tg - 1) * 100))
    row('server ms/token vs bench ms/token', '%.2f vs %.2f   (= predicted_ms / 63 vs 1000 / tg64)' % (pm / 63.0, 1000.0 / tg))
    row('(i) transport ms/request', '%.1f ms, %.3f ms/token   (= wall_ms - (predicted_ms + prompt_ms); / 64)' % (tr, tr / 64.0))
    row('(ii) decode ms/request', '%+.1f ms   (= predicted_ms - 63 * bench_ms/token)' % dv)
    row('prefill ms/request (guard +-10 %%)', '%+.1f ms   (= prompt_ms - 512000 / pp512)' % pf)
    row('wall A vs bench-equivalent request', '%.1f vs %.1f ms; W_s - W_b = %+.1f = (i)+(ii)+pp %+.1f (residual %.1f)' % (wl, wb, wl - wb, tr + dv + pf, (wl - wb) - (tr + dv + pf)))
    row('L10 hit rate (process FINAL)', 'A %s %% (%s hits / %s misses); bench %s %% (%s / %s); B cache OFF' % (ca[7], ca[5], ca[6], cn[7], cn[5], cn[6]))
    row('per decode token (census)', 'server %.1f graphs %.1f ops; bench %.1f graphs %.1f ops; P = %d graphs %d ops per pp512' % (Ts, Tos, Tb, Tob, dG, dO))
    row('server vs bench per token', 'graphs %+.2f %%, ops %+.2f %%   (falsifier: |x| > 1 %% = a different graph)' % ((Ts / Tb - 1) * 100, (Tos / Tob - 1) * 100))
    row('B decode t/s (cache OFF)', '%.2f   (A - B = the cache OFF cost; same graph)' % bm)
    row('census inputs', 'c0(A)=%s c0(bench)=%s (first-store misses - 1); graphs A=%s B=%s bench=%s' % (
        (int(ca[8]) - 1) if ca[8].isdigit() else ca[8], (int(cn[8]) - 1) if cn[8].isdigit() else cn[8], G(ca), G(cb), G(cn)))

cmd = sys.argv[1]
if   cmd == 'fitprompt':  fitprompt(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])
elif cmd == 'tokcount':   print(len(tokenize(sys.argv[2], rd(sys.argv[3]))))
elif cmd == 'mkbody':     mkbody(sys.argv[2], int(sys.argv[3]), sys.argv[4])
elif cmd == 'mkchat':     mkchat(sys.argv[2], sys.argv[3])
elif cmd == 'parse':      parse(sys.argv[2])
elif cmd == 'chatfields': chatfields(sys.argv[2], sys.argv[3])
elif cmd == 'cliextract': cliextract(sys.argv[2], sys.argv[3], sys.argv[4])
elif cmd == 'benchrows':  benchrows(sys.argv[2])
elif cmd == 'census':     census(sys.argv[2])
elif cmd == 'table':      table(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
PYEOF

csv_row() { # part kind req rc wall_ms + the 11 space-separated parse fields -> one CSV row
    [ -f "$CSV" ] || echo 'part,kind,req,rc,wall_ms,prompt_n,predicted_n,predicted_per_second,predicted_ms,prompt_ms,cache_n,ntok,content_sha,tokens_sha,content_len,stop_type' > "$CSV"
    echo "$1,$2,$3,$4,$5,$(echo "$6" | tr ' ' ',')" >> "$CSV"
}
post() { # $1 url  $2 body  $3 out  $4 timeout-s  -> RC, WALL_MS
    local t0 t1
    t0=$(date +%s.%N)
    wget -q -O "$3" --timeout="$4" --tries=1 --header='Content-Type: application/json' --post-file="$2" "$1" 2>"$3.err"
    RC=$?
    t1=$(date +%s.%N)
    WALL_MS=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", (b-a)*1000}')
}
srv_timings() { # the server's own print_timing lines for the request just served
    grep -a 'print_timing' "$SRVLOG" | grep -aE 'prompt eval time|[^t] eval time' | tail -2 | sed -E 's/^.*print_timing: //; s/^/    srv /'
}
sh16() { [ -s "$1" ] && sha256sum < "$1" | cut -c1-16 || echo NA; }   # NA for a missing/empty extract: never a false IDENTICAL
measured_shas() { grep -a "^$1,measured" "$CSV" | cut -d, -f13 | sort -u | tr '\n' ' ' | sed 's/ $//'; }   # one sha = identical; NA/EMPTY = not evaluable
pc_engage() { # $1 = A|B, after the warm request: A must have stored a pass, B (PASS_CACHE=0) must have no store line at all
    local n; n=$(grep -ac '\[gaudi-pass-cache\]' "$SRVLOG")
    if [ "$1" = B ]; then
        [ "$n" -eq 0 ] && note "  pass cache: OFF confirmed in B (0 [gaudi-pass-cache] lines after the warm request)" || { note "  !! pass cache NOT off in B ($n store lines) -- the arm is invalid"; fail=1; }
    else
        [ "$n" -ge 1 ] && note "  pass cache: ON confirmed in A ($n [gaudi-pass-cache] line(s) after the warm request)" || { note "  !! pass cache did NOT engage in A (no store line) -- the arm is invalid"; fail=1; }
    fi
}

SPID=""
stop_server() {
    [ -n "$SPID" ] || return 0
    kill "$SPID" 2>/dev/null
    local i=0; while [ "$i" -lt 60 ] && kill -0 "$SPID" 2>/dev/null; do sleep 1; i=$((i+1)); done
    if kill -0 "$SPID" 2>/dev/null; then kill -9 "$SPID" 2>/dev/null; note "  !! server did not exit on SIGTERM within 60 s -- SIGKILL (the atexit census is lost)"; fail=1; fi
    wait "$SPID" 2>/dev/null; note "  server stopped (SIGTERM, exited after ${i}s)"; SPID=""
}
trap 'stop_server' EXIT
trap 'exit 130' INT TERM

start_server() { # $1 = A|B ; $2 = extra flag text for the record
    SRVLOG="$OUT/h1244_server_$1.$REV.log"; : > "$SRVLOG"
    if [ "$1" = B ]; then
        env GGML_GAUDI_PASS_CACHE=0 ./llama-server -m "$M27" -ngl 99 -c "$NC" --parallel 1 -lm dio --no-warmup --cache-ram 0 \
            --host 127.0.0.1 --port "$PORT" > "$SRVLOG" 2>&1 &
    else
        ./llama-server -m "$M27" -ngl 99 -c "$NC" --parallel 1 -lm dio --no-warmup --cache-ram 0 \
            --host 127.0.0.1 --port "$PORT" > "$SRVLOG" 2>&1 &
    fi
    SPID=$!
    local i body ok=0
    for i in $(seq 1 300); do
        body=$(wget -q -O - --timeout=5 --tries=1 "$BASE/health" 2>/dev/null)
        case "$body" in *'"ok"'*) ok=1; break;; esac
        kill -0 "$SPID" 2>/dev/null || break
        sleep 1
    done
    note "== server $1 ($2): -ngl 99 -c $NC --parallel 1 -lm dio --no-warmup --cache-ram 0 (no -nkvo: host KV)  ready=$ok after ${i}s pid=$SPID  $(stamp)"
    [ "$i" -le 180 ] && note "  health gate: PASS (ready <= 180 s)" || note "  health gate: NOTE ready after ${i}s (> 180 s)"
    if [ "$ok" != 1 ]; then
        note "  !! server $1 did not become ready"; tail -30 "$SRVLOG" | cut -c1-200 | sed 's/^/    /' | tee -a "$SUMLOG"; fail=1; return 1
    fi
    attest "$SRVLOG" | tee -a "$SUMLOG"; [ "${PIPESTATUS[0]}" = 0 ] || fail=1
    fault_gate "$SRVLOG"
    grep -aE 'n_slots = |n_ctx_slot|n_ctx_per_seq|n_ctx =|n_batch|n_threads|CPU KV|KV self|n_ctx_train' "$SRVLOG" | head -8 | cut -c1-160 | sed 's/^/    /' | tee -a "$SUMLOG"
    local ns; ns=$(grep -aoE 'n_slots = [0-9]+' "$SRVLOG" | head -1 | grep -oE '[0-9]+')
    [ "${ns:-1}" = 1 ] || { note "  !! n_slots=$ns, expected 1 (--parallel 1)"; fail=1; }
}

# one /completion; $1 kind, $2 req label, $3 n_predict -> RC, WALL_MS, F (the parse fields), S (summary line)
request() {
    local kind="$1" label="$2" np="$3" body resp
    body="$OUT/h1244_${PART}_${label}.$REV.body.json"; resp="$OUT/h1244_${PART}_${label}.$REV.json"
    python3 "$PY" mkbody "$PROMPT_FILE" "$np" "$body"
    post "$BASE/completion" "$body" "$resp" 1800
    F="$(python3 "$PY" parse "$resp")"
    read -r pn gn tps gms pms cn ntok csha tsha clen stop <<< "$F"
    S="rc=$RC wall=${WALL_MS}ms prompt_n=$pn predicted_n=$gn tps=$tps predicted_ms=$gms prompt_ms=$pms cache_n=$cn ntok=$ntok content=$csha/${clen}ch tokens=$tsha stop=$stop"
    csv_row "$PART" "$kind" "$label" "$RC" "$WALL_MS" "$F"
    [ "$RC" = 0 ] && [ "$pn" != NA ] || { note "  !! request $label failed: $S"; tail -3 "$resp.err" 2>/dev/null | sed 's/^/    /' | tee -a "$SUMLOG"; fail=1; }
}

# ============================================================================
# PART A: server (default env) + CLI text reference
# ============================================================================
if [ "$PART" = A ]; then
    pre_load
    start_server A "default env, L10 ON" || exit 1

    # the prompt: a whole-word prefix of the corpus text whose /tokenize count is nearest 512
    cat > "$OUT/h1244_corpus.$REV.txt" <<'EOF'
The harbour at first light was a study in grey and silver: the water lay flat as poured metal, the fishing boats rested on their moorings with their nets folded and drying, and a thin line of smoke rose from the bakery on the quay where the ovens had been lit since four. Marta came down the hill with the day's ledger under her arm, as she had done every morning for nineteen years, counting the boats as she went, and noting without surprise that the Odysseia was still absent. It had sailed on Tuesday with a full hold of ice and a crew of six, bound for the deep banks two days to the north where the herring had been running late into the season this year. The other captains had turned back on Thursday when the barometer began to fall, but Karolis never turned back if he could help it, and Marta had long ago stopped asking him to. At the office she put the kettle on, opened the shutters, and wrote the date at the top of a fresh page in the ledger, and then she sat for a while with her hands folded, listening to the gulls argue over the quay and the slow knock of a hammer from the shipyard where two men were caulking a hull. The forecast on the radio spoke of a low pressure system moving in from the west, with winds rising to gale force by evening and seas of four to five metres offshore. Marta wrote this down too, in the margin, in the shorthand her father had invented and that nobody else in the harbour could read. When the telephone rang at half past seven she knew before she lifted it who would be speaking. It was the coastguard at the headland, a young man with a careful voice, asking whether the Odysseia had reported in. She said that it had not, and that it was not due until the weekend, and the young man said that was understood, and that he would call again if anything came in on the wireless. After he rang off she made the tea and did not drink it. She thought about the winter of the great storm, when she was a girl, and how her father had walked the quay all night with a lantern, and how three boats had come home at dawn and two had not, and how the harbour had seemed smaller afterwards, as if something had been removed from it that could not be replaced by any amount of rebuilding. The morning passed in the ordinary way. The fish market opened and closed. The ferry came in from the island with a handful of passengers and a load of empty crates. A man from the insurance office came by with papers for Karolis to sign and Marta signed them herself and said nothing about where the skipper was. At noon the wind shifted to the south west and the smoke from the bakery began to lean across the square instead of rising straight up, and the older men on the bench outside the chandlery stopped talking about football and began to talk about the weather instead, which in that harbour meant that they were worried. Marta went out twice to the end of the pier and looked at the sea, and each time it was a little steeper and a little whiter than before, and the Odysseia was not there. By the middle of the afternoon the first of the other boats had come in and been hauled up the slip, and their crews stood about in the yard with their hands in their pockets looking out to sea. The coastguard called again at four to say that a merchant ship forty miles to the north had sighted a small fishing vessel running before the wind under bare poles, and that it had not answered the wireless, and that it had been making for the shelter of the headland. Marta thanked him and went back to the window. The light was going. The harbour lights came on one by one along the quay, and the white line of the lighthouse at the point began to turn, and the rain arrived in earnest, drumming on the shutters and running in streams down the hill. At six the men from the yard came up to the office without being asked and stood about in the passage, and somebody put a match to the stove in the corner, and nobody said very much. It was full dark when the harbour master's son came running up the hill with the news that a light had been seen off the point, a small light, low in the water, moving slowly, and that the lifeboat crew had been called. Marta put on her coat and went down to the quay with the others, and stood in the rain at the end of the slip with the ledger still under her arm, and watched the light come up the channel towards them, stuttering as the waves came between, until the Odysseia came out of the dark with her rail bent and her wheelhouse glass gone and Karolis standing in the doorway with his oilskins streaming, and he raised one hand as he saw them, and the men on the slip began to shout, and Marta found that she had been holding the ledger so tightly that the edges had left marks in her fingers.
EOF
    NTOK=$(python3 "$PY" fitprompt "$BASE" "$OUT/h1244_corpus.$REV.txt" "$TARGET_TOK" "$PROMPT_FILE")
    case "$NTOK" in ''|*[!0-9]*) note "  !! prompt calibration failed (tokenize: '$NTOK')"; exit 1 ;; esac
    note "  prompt: $OUT/h1244_prompt.$REV.txt  prompt_n=$NTOK by /tokenize (target $TARGET_TOK +-$TOK_TOL; $(wc -w < "$PROMPT_FILE") words)"
    if [ "$NTOK" -ge $((TARGET_TOK - TOK_TOL)) ] && [ "$NTOK" -le $((TARGET_TOK + TOK_TOL)) ]; then note "  prompt_n gate: PASS"; else note "  !! prompt_n gate: FAIL ($NTOK)"; fail=1; fi

    note "-- warm: /completion n_predict 2 (1 pp512 + 1 decode) --"
    request warm warm 2; note "  [warm] $S  $(stamp)"; srv_timings | tee -a "$SUMLOG"
    pc_engage A

    note "-- wget floor: 5 x GET /health --"
    FLOOR=""
    for i in 1 2 3 4 5; do
        t0=$(date +%s.%N); wget -q -O /dev/null --timeout=5 --tries=1 "$BASE/health" 2>/dev/null; t1=$(date +%s.%N)
        FLOOR="$FLOOR $(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", (b-a)*1000}')"
    done
    FLOOR_MIN=$(echo $FLOOR | tr ' ' '\n' | sort -g | head -1)
    note "  wget floor (GET /health, ms):$FLOOR  -> min $FLOOR_MIN (the client wall's fixed share; subtract from transport)"

    note "-- 3 sequential /completion: n_predict 64, temperature 0, cache_prompt false, stream false, ignore_eos --"
    for r in 1 2 3; do
        request measured "req$r" "$NP"
        note "  [A req$r] $S  $(stamp)"; srv_timings | tee -a "$SUMLOG"
    done

    note "-- text gate request: /v1/chat/completions (the CLI's single user message, non-stream) --"
    python3 "$PY" mkchat "$PROMPT_FILE" "$OUT/h1244_A_chat.$REV.body.json"
    post "$BASE/v1/chat/completions" "$OUT/h1244_A_chat.$REV.body.json" "$OUT/h1244_A_chat.$REV.json" 1800
    read -r RLEN CLEN <<< "$(python3 "$PY" chatfields "$OUT/h1244_A_chat.$REV.json" "$OUT/h1244_A_chat.$REV")"
    note "  [A chat] rc=$RC reasoning=${RLEN}ch content=${CLEN}ch (sha R=$(sh16 "$OUT/h1244_A_chat.$REV.R") C=$(sh16 "$OUT/h1244_A_chat.$REV.C"))  $(stamp)"
    [ "$RC" = 0 ] && [ "$RLEN" != NA ] || { note "  !! chat request failed"; tail -3 "$OUT/h1244_A_chat.$REV.json.err" 2>/dev/null | sed 's/^/    /' | tee -a "$SUMLOG"; fail=1; }

    note "-- first-store line (c0 = misses - 1 = graphs before the first request) --"
    grep -am1 '\[gaudi-pass-cache\] 1 graph(s) stored' "$SRVLOG" | sed 's/^/  /' | tee -a "$SUMLOG"
    note "  (c0 readout assumes the first request's first graph is storable -- the bench's own line shows misses=1; misses > 1 here means startup graphs OR refused first builds, so c0 is then an upper bound)"
    stop_server
    CENSUS_A="$(python3 "$PY" census "$SRVLOG")"
    note "  census A: $CENSUS_A  (graphs chunks ops flushes fills | hits misses hit% | first-store misses)"
    note "  $(grep -a 'L10 pass cache FINAL\|L10 multicache' "$SRVLOG" | tail -2 | tr '\n' ' ' | cut -c1-220)"
    case "$CENSUS_A" in NA*) note "  !! no L10 census line in the server log (killed before atexit?)"; fail=1 ;; esac
    grep -aq 'pass cache FINAL' "$SRVLOG" || { note "  !! no L10 pass cache FINAL line in A -- the cache was not ON"; fail=1; }

    note "-- CLI text reference (the h1237 g3 form, -c 4608) --"
    pre_load
    CLILOG="$OUT/h1244_cli_A.$REV.log"
    ./llama-cli -m "$M27" -c "$NC" -p "$(cat "$PROMPT_FILE")" -n "$NP" --ignore-eos -ngl 99 --temp 0 -st < /dev/null > "$CLILOG" 2>&1
    CLIRC=$?
    note "  cli rc=$CLIRC log=$CLILOG  $(stamp)"
    [ "$CLIRC" = 0 ] || { note "  !! llama-cli rc=$CLIRC"; fail=1; }
    attest "$CLILOG" | tee -a "$SUMLOG"; [ "${PIPESTATUS[0]}" = 0 ] || fail=1
    fault_gate "$CLILOG"
    note "  $(sed -E 's/\x1b\[[0-9;]*m//g' "$CLILOG" | grep -aE '^\[ Prompt:' | tail -1)"
    note "  census cli: $(python3 "$PY" census "$CLILOG")"
    read -r RCLI CCLI <<< "$(python3 "$PY" cliextract "$CLILOG" "$PROMPT_FILE" "$OUT/h1244_cli_A.$REV")"
    note "  [cli] reasoning=${RCLI}ch content=${CCLI}ch (sha R=$(sh16 "$OUT/h1244_cli_A.$REV.R") C=$(sh16 "$OUT/h1244_cli_A.$REV.C"))"
    if [ "$RCLI" = NA ]; then note "  !! TEXT GATE: could not extract the CLI rendering (prompt echo / [ Prompt: not found)"; fail=1
    elif [ "$RLEN" = NA ] || [ ! -f "$OUT/h1244_A_chat.$REV.R" ]; then note "  !! TEXT GATE: not evaluable (the server chat fields are missing)"
    elif cmp -s "$OUT/h1244_A_chat.$REV.R" "$OUT/h1244_cli_A.$REV.R" && cmp -s "$OUT/h1244_A_chat.$REV.C" "$OUT/h1244_cli_A.$REV.C"; then
        note "  TEXT GATE server(chat) == CLI (reasoning + content, boundary-stripped): IDENTICAL"
    else
        note "  !! TEXT GATE DEFECT: server(chat) != CLI"; fail=1
        diff "$OUT/h1244_A_chat.$REV.C" "$OUT/h1244_cli_A.$REV.C" | head -12 | sed 's/^/    /' | tee -a "$SUMLOG"
        diff "$OUT/h1244_A_chat.$REV.R" "$OUT/h1244_cli_A.$REV.R" | head -12 | sed 's/^/    /' | tee -a "$SUMLOG"
    fi
    A_C="$(measured_shas A)"
    if [ "$(grep -ac '^A,measured' "$CSV")" = 3 ] && [ "$(echo "$A_C" | wc -w)" = 1 ] && [ "$A_C" != NA ] && [ "$A_C" != EMPTY ]; then
        note "  A determinism: the 3 measured /completion contents are IDENTICAL (sha $A_C)"
    else note "  !! A determinism FAIL: 3 measured requests must give ONE non-empty content sha (got: '${A_C}')"; fail=1; fi
fi

# ============================================================================
# PART B: llama-bench (default env) + server with GGML_GAUDI_PASS_CACHE=0
# ============================================================================
if [ "$PART" = B ]; then
    [ -f "$PROMPT_FILE" ] || { echo "h1244: REFUSE: $PROMPT_FILE missing -- run part A first (the prompt must be shared)" >&2; note "  !! REFUSE: no shared prompt"; exit 1; }

    pre_load
    BLOG="$OUT/h1244_bench_B.$REV.log"
    ./llama-bench -m "$M27" -p 512 -n 64 -r 3 -ngl 99 -lm dio > "$BLOG" 2>&1
    BRC=$?
    note "== bench B: ./llama-bench -m $M27 -p 512 -n 64 -r 3 -ngl 99 -lm dio  rc=$BRC  $(stamp)"
    [ "$BRC" = 0 ] || { note "  !! llama-bench rc=$BRC"; fail=1; }
    attest "$BLOG" | tee -a "$SUMLOG"; [ "${PIPESTATUS[0]}" = 0 ] || fail=1
    fault_gate "$BLOG"
    note "  rows (pp512 t/s +- sd, tg64 t/s +- sd): $(python3 "$PY" benchrows "$BLOG")"
    sed -E 's/\x1b\[[0-9;]*m//g' "$BLOG" | grep -aE '^\| +[0-9q]' | sed 's/^/  /' | tee -a "$SUMLOG"
    note "  census bench: $(python3 "$PY" census "$BLOG")"
    note "  $(grep -a 'L10 pass cache FINAL' "$BLOG" | tail -1 | cut -c1-120)"

    pre_load
    start_server B "GGML_GAUDI_PASS_CACHE=0 (set on the server process)" || exit 1
    NTOK=$(python3 "$PY" tokcount "$BASE" "$PROMPT_FILE")
    note "  prompt: shared $PROMPT_FILE  prompt_n=$NTOK by /tokenize"
    if [ "$NTOK" -ge $((TARGET_TOK - TOK_TOL)) ] 2>/dev/null && [ "$NTOK" -le $((TARGET_TOK + TOK_TOL)) ]; then note "  prompt_n gate: PASS"; else note "  !! prompt_n gate: FAIL/NA ($NTOK)"; fail=1; fi

    note "-- warm: /completion n_predict 2 --"
    request warm warm 2; note "  [warm] $S  $(stamp)"
    pc_engage B
    note "-- 3 sequential /completion: n_predict 64 --"
    for r in 1 2 3; do
        request measured "req$r" "$NP"
        note "  [B req$r] $S  $(stamp)"; srv_timings | tee -a "$SUMLOG"
    done
    note "-- text gate request: /v1/chat/completions --"
    python3 "$PY" mkchat "$PROMPT_FILE" "$OUT/h1244_B_chat.$REV.body.json"
    post "$BASE/v1/chat/completions" "$OUT/h1244_B_chat.$REV.body.json" "$OUT/h1244_B_chat.$REV.json" 1800
    read -r RLEN CLEN <<< "$(python3 "$PY" chatfields "$OUT/h1244_B_chat.$REV.json" "$OUT/h1244_B_chat.$REV")"
    note "  [B chat] rc=$RC reasoning=${RLEN}ch content=${CLEN}ch (sha R=$(sh16 "$OUT/h1244_B_chat.$REV.R") C=$(sh16 "$OUT/h1244_B_chat.$REV.C"))  $(stamp)"
    note "-- census probe: /completion n_predict 1 (1 pp512, 0 decodes) -> P = census(B) - census(A) --"
    request probe probe 1; note "  [probe] $S"

    stop_server
    CENSUS_B="$(python3 "$PY" census "$SRVLOG")"
    note "  census B: $CENSUS_B"
    case "$CENSUS_B" in NA*) note "  !! no L10 census line in the server log"; fail=1 ;; esac
    grep -aq 'pass cache FINAL' "$SRVLOG" && { note "  !! a pass cache FINAL line exists in B -- the cache was ON; the arm is invalid"; fail=1; }
    grep -aq '\[gaudi-pass-cache\]' "$SRVLOG" && { note "  !! [gaudi-pass-cache] store lines exist in B -- the cache was ON; the arm is invalid"; fail=1; }

    note "-- text gates: B (cache OFF) vs A (cache ON) --"
    if [ -f "$OUT/h1244_server_A.$REV.log" ] && grep -aq '^A,measured' "$CSV"; then
        A_C="$(measured_shas A)"; B_C="$(measured_shas B)"
        if [ "$A_C" = NA ] || [ "$A_C" = EMPTY ] || [ -z "$B_C" ] || [ "$B_C" = NA ] || [ "$B_C" = EMPTY ]; then
            note "  !! TEXT GATE not evaluable: measured contents missing/empty (A: '$A_C' | B: '$B_C')"; fail=1
        elif [ "$A_C" = "$B_C" ] && [ "$(echo "$B_C" | wc -w)" = 1 ] && [ "$(grep -ac '^B,measured' "$CSV")" = 3 ]; then
            note "  TEXT GATE A == B on the 3 measured /completion contents (cache ON vs OFF): IDENTICAL (sha $A_C)"
        else note "  !! TEXT GATE DEFECT: A != B on the measured contents (A: '$A_C' | B: '$B_C')"; fail=1; fi
        if [ -s "$OUT/h1244_A_chat.$REV.R" ] && [ -s "$OUT/h1244_A_chat.$REV.C" ] && [ -s "$OUT/h1244_B_chat.$REV.R" ] && [ -s "$OUT/h1244_B_chat.$REV.C" ]; then
            if cmp -s "$OUT/h1244_A_chat.$REV.R" "$OUT/h1244_B_chat.$REV.R" && cmp -s "$OUT/h1244_A_chat.$REV.C" "$OUT/h1244_B_chat.$REV.C"; then
                note "  TEXT GATE A == B on the chat request (reasoning + content): IDENTICAL"
            else
                note "  !! TEXT GATE DEFECT: A != B on the chat request"; fail=1
                diff "$OUT/h1244_A_chat.$REV.C" "$OUT/h1244_B_chat.$REV.C" | head -8 | sed 's/^/    /' | tee -a "$SUMLOG"
                diff "$OUT/h1244_A_chat.$REV.R" "$OUT/h1244_B_chat.$REV.R" | head -8 | sed 's/^/    /' | tee -a "$SUMLOG"
            fi
        else note "  !! TEXT GATE not evaluable: the chat extracts are missing (A or B chat request failed)"; fail=1; fi
        if [ -s "$OUT/h1244_cli_A.$REV.C" ] && cmp -s "$OUT/h1244_A_chat.$REV.C" "$OUT/h1244_cli_A.$REV.C" && cmp -s "$OUT/h1244_A_chat.$REV.R" "$OUT/h1244_cli_A.$REV.R" \
           && cmp -s "$OUT/h1244_A_chat.$REV.C" "$OUT/h1244_B_chat.$REV.C" && cmp -s "$OUT/h1244_A_chat.$REV.R" "$OUT/h1244_B_chat.$REV.R"; then
            note "  TEXT GATE B(cache OFF) == CLI (via A): IDENTICAL"
        else note "  !! TEXT GATE: B vs CLI not identical/not evaluable (see A's server-vs-CLI result above)"; fail=1; fi
        note "-- deliverable table (A + B; formulas in the header) --"
        python3 "$PY" table "$CSV" "$OUT/h1244_server_A.$REV.log" "$SRVLOG" "$BLOG" | tee -a "$SUMLOG"
    else
        note "  (no part-A data in $OUT -- the A/B comparison and the table are not computed here)"
    fi
fi

if [ "$fail" -eq 0 ]; then note "[h1244 $PART] done, all gates green"; else note "[h1244 $PART] done WITH FAILURES (fail=$fail)"; exit 1; fi
