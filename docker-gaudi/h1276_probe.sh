#!/bin/bash
# h1271 item 0 -- the 1B server path driver at the flipped default:
# `llama-server --parallel 1`, A = pass cache ON (compose default), B =
# GGML_GAUDI_PASS_CACHE=0, text A == B == the CLI, census on the server trace.
# The bench anchor is the 1B flagless row 136.86 +- 0.20 t/s tg64 (c16ecb4711);
# h1244 measured the 27B server at 15.41 t/s (cache +27.6 %).
#
# THIS ROUND (h1271): the driver is built and gated CARD-FREE. `--selftest`
# parses synthetic /completion bodies (no container, no build, no model);
# `--precard` prints the five pre-card checks read-only (no rebuild). The card
# cell (`--card A|B`) is implemented below but is NEXT round's slot.
#
# Card cell shape (plan item 2; TWO containers, one `bash -c` each):
#   A  server A (cache ON; compose default) -> prompt fitted to 512 tokens by
#      /tokenize -> warm n_predict 2 -> 3 x /completion n_predict 64
#      (temperature 0, cache_prompt false, stream false, ignore_eos) -> one
#      /v1/chat/completions text request -> a traced (Q8_TRACE+OP_TRACE, -v)
#      n_predict 2 request for launch_census.py -> the 64-token greedy CLI
#      reference in the same build -> A text == CLI.
#   B  `llama-bench -m $M1 -n 64 -r 5 -ngl 99 -lm dio` -> server B with
#      GGML_GAUDI_PASS_CACHE=0 ON THE SERVER PROCESS ONLY -> the same warm +
#      3 x 64 + chat -> A == B text, server within +-3 % of the same-build
#      bench, cache delta named.
#
# Recipe = h1244's start_server/parse_resp + h1111's /health poll loop:
#   ./llama-server -m models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf \
#       -ngl 99 -c 512 --parallel 1 --host 127.0.0.1 --port 8099 \
#       -lm dio --no-warmup --cache-ram 0        (NO -nkvo: the bench regime)
# `-c 512` is the TOTAL KV pool (--parallel 1 -> n_ctx_slot 512), not the 27B's
# 4608.  --no-warmup is h1244's one deliberate flag (the stock 2-token warm-up
# would add an unknown graph count to the census); the explicit warm request
# replaces it.
#
# Traps carried from the plan:
#   - The server holds the card until killed: kill by PID inside this script,
#     never a foreign container.
#   - A trace without -v prints no launch lines and launch_census.py exits 2.
#     The traced census request is a separate short server launch (one extra
#     1B load) so the 3 timing requests stay untraced: a traced timing arm
#     would be compared against an untraced bench and the +-3 % gate would be
#     biased. This is the ONE deliberate deviation from plan item 2's "~2 x
#     1B loads" (it becomes ~3; a 1B load is seconds).
#   - A missing bench row is NOT MEASURED, never a pass.
#   - The server text arrives JSON-escaped and `[gaudi-*]` lines interleave the
#     logs: chatfields/cliextract parse the JSON resp and strip the chatter
#     (cli_text_diff.py's regexes) before the compare.
#
# Card invocation (NEXT round; copy the driver + the two tools into build_gaudi
# first -- run_device ships build_gaudi/ only, h347):
#   cp docker-gaudi/h1271_probe.sh build_gaudi/
#   mkdir -p build_gaudi/h1271_tools
#   cp docker-gaudi/tools/{launch_census.py,cli_text_diff.py} build_gaudi/h1271_tools/
#   ./docker-gaudi/run_device.sh --host <user@host> \
#       --push-models meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf \
#       -- ./h1271_probe.sh --card <rev> A
#   ./docker-gaudi/run_device.sh --host <user@host> -- ./h1271_probe.sh --card <rev> B
# The image has wget (no curl) and python3.  Exit 0 = every gate green.
set -u

M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
# h1276 adaptation: the plan's recipe `-c 512` (a 512-token prompt) is
# unsatisfiable for its own gate (prompt_n 512 +-8 AND predicted_n 64 need
# >= 576 KV slots; the server rejects even the warm at 512+2). The +-3 % t/s
# gate is insensitive to KV size at n=1, so the TOTAL pool is raised to 640
# (512 prompt + 64 gen + margin). This is the ONLY deviation from h1271.
NC=640                  # -c: the TOTAL KV pool; --parallel 1 -> n_ctx_slot 640
NP=64                   # n_predict; predicted_ms spans n_gen - 1 = 63 steps
TARGET_TOK=512          # prompt_n, by the server's own /tokenize count
TOK_TOL=8               # gate: 512 +- 8
PORT=8099
BASE="http://127.0.0.1:$PORT"
ENV_LOW=$((TARGET_TOK - TOK_TOL))
ENV_HIGH=$((TARGET_TOK + TOK_TOL))
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|completion STALLED|Device or resource busy|hlthunk_device_memory_alloc failed|spills to VLM|no usable device|segmentation|PAGE_FAULT|ggml_abort|exceeds the available context size|out of memory|OOM|kernel ELF not found'

usage() {
    cat >&2 <<EOF
usage: $0 --selftest          card-free parser gate (3 fixtures + the missing-row rejection)
       $0 --precard           the five pre-card checks, READ-ONLY on build_gaudi/ (no rebuild)
       $0 --card <rev> A|B    the card cell (NEXT round's slot; inside the device container)
EOF
}

MODE="${1:-}"
case "$MODE" in
    --selftest|--precard|--card) ;;
    -h|--help) usage; exit 0 ;;
    *) usage; exit 2 ;;
esac

# python3 in the image; `python` is the fallback on the dev box (Git Bash,
# where python3 may be a Store alias that exits non-zero).
PYBIN=""
for c in python3 python; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'print(1)' >/dev/null 2>&1; then PYBIN="$c"; break; fi
done
[ -n "$PYBIN" ] || { echo "h1271: no working python3 (or python) on PATH" >&2; exit 2; }

# parse_resp: h1244's parse()/h1111's parse_resp reduced to the fields this plan
# gates on.  A body with no timings.predicted_per_second MUST come out NA.
parse_resp() { # <resp.json> -> "prompt_n predicted_n predicted_per_second" | "NA NA NA"
    "$PYBIN" - "$1" <<'PY' 2>/dev/null || echo "NA NA NA"
import json, sys
try:
    d = json.load(open(sys.argv[1], encoding="utf-8"))
    t = d.get("timings") or {}
    print("%d %d %.4f" % (int(t["prompt_n"]), int(t["predicted_n"]),
                          float(t["predicted_per_second"])))
except Exception:
    print("NA NA NA")
PY
}

# ============================================================================
# --selftest: three synthetic /completion bodies; the third has no
# timings.predicted_per_second and MUST be rejected.  One line per check;
# non-zero on any failure.  No card, no container, no model.
# ============================================================================
selftest() {
    local d f1 f2 f3 rc=0 pn gn tps pn2 gn2 tps2 pn3 gn3 tps3
    d=$(mktemp -d "${TMPDIR:-/tmp}/h1271_selftest.XXXXXX") || { echo "h1271: mktemp failed" >&2; exit 2; }
    f1="$d/good512.json"; f2="$d/edge520.json"; f3="$d/missing_pps.json"

    cat > "$f1" <<'EOF'
{"content":"The capital of France is Paris.","stop":true,"tokens":["Paris"],
 "timings":{"prompt_n":512,"predicted_n":64,"predicted_per_second":136.86,
            "predicted_ms":467.52,"prompt_ms":12.34,"cache_n":0}}
EOF
    cat > "$f2" <<'EOF'
{"content":"The capital of France is Paris.","stop":true,"tokens":["Paris"],
 "timings":{"prompt_n":520,"predicted_n":64,"predicted_per_second":132.75,
            "predicted_ms":482.10,"prompt_ms":13.00,"cache_n":0}}
EOF
    # no timings.predicted_per_second: the h1111/h1244 parser's rejected shape
    cat > "$f3" <<'EOF'
{"content":"The capital of France is Paris.","stop":true,"tokens":["Paris"],
 "timings":{"prompt_n":512,"predicted_n":64,
            "predicted_ms":467.52,"prompt_ms":12.34,"cache_n":0}}
EOF

    echo "== h1271 --selftest (3 synthetic /completion bodies; no card, no container, no model) =="

    read -r pn gn tps <<< "$(parse_resp "$f1")"
    if [ "$pn" != NA ] && [ "$pn" -ge "$ENV_LOW" ] && [ "$pn" -le "$ENV_HIGH" ]; then
        echo "CHECK 1/3 PASS: good512 prompt_n=$pn within $TARGET_TOK+-$TOK_TOL"
    else
        echo "CHECK 1/3 FAIL: good512 prompt_n=$pn not within $TARGET_TOK+-$TOK_TOL (parse: '$pn $gn $tps')"; rc=1
    fi
    if [ "$gn" != NA ] && [ "$gn" -eq "$NP" ]; then
        echo "CHECK 2/3 PASS: good512 predicted_n=$gn"
    else
        echo "CHECK 2/3 FAIL: good512 predicted_n=$gn != $NP (parse: '$pn $gn $tps')"; rc=1
    fi

    read -r pn2 gn2 tps2 <<< "$(parse_resp "$f2")"
    if [ "$pn2" != NA ] && [ "$pn2" -ge "$ENV_LOW" ] && [ "$pn2" -le "$ENV_HIGH" ] \
       && [ "$gn2" != NA ] && [ "$gn2" -eq "$NP" ]; then
        echo "CHECK 3/3 PASS: edge520 prompt_n=$pn2 (inclusive +-$TOK_TOL boundary), predicted_n=$gn2"
    else
        echo "CHECK 3/3 FAIL: edge520 parse '$pn2 $gn2 $tps2' outside the $TARGET_TOK+-$TOK_TOL / $NP gate"; rc=1
    fi

    read -r pn3 gn3 tps3 <<< "$(parse_resp "$f3")"
    if [ "$tps3" = NA ] && [ "$pn3" = NA ] && [ "$gn3" = NA ]; then
        echo "CHECK reject PASS: missing timings.predicted_per_second rejected (parse: 'NA NA NA')"
    else
        echo "CHECK reject FAIL: a body without predicted_per_second was ACCEPTED (parse: '$pn3 $gn3 $tps3') -- the parser is vacuous"; rc=1
    fi

    rm -rf "$d"
    if [ "$rc" = 0 ]; then
        echo "[h1271 --selftest] 3/3 + the missing-row rejection PASS"
    else
        echo "[h1271 --selftest] FAIL (exit 1)"
        exit 1
    fi
}

# ============================================================================
# --precard: the five pre-card checks, read-only.  (i)/(ii) are OBSERVED facts
# (no rebuild); (iii)-(v) are the written expectations.  Exit 0 only when every
# evaluable check passes.
# ============================================================================
precard() {
    local bd fails=0 bmiss=0 rev b line lib src_model
    bd="${H1271_BUILD_DIR:-}"
    if [ -z "$bd" ]; then
        if [ -d /mnt/build_gaudi ]; then
            bd=/mnt/build_gaudi
        else
            bd="$(cd "$(dirname "$0")/.." 2>/dev/null && pwd)/build_gaudi"
        fi
    fi

    echo "== h1271 --precard (five pre-card checks; READ-ONLY on ${bd}; no rebuild, no container, no card) =="
    if [ ! -d "$bd" ]; then
        echo "CHECK (i) FAIL: build dir '$bd' is absent"
        echo "CHECK (ii) FAIL: no build dir"
        echo "CHECK (iii)-(v): not evaluable without the build tree"
        exit 1
    fi

    # (i) one build_rev.txt, OBSERVED (the other session may be mid-build)
    if [ -f "$bd/build_rev.txt" ]; then
        rev="$(tr -d '\r\n' < "$bd/build_rev.txt" 2>/dev/null)"
    else
        rev=""
    fi
    case "$rev" in
        ''|*[!0-9a-f]*)
            echo "CHECK (i) FAIL: build_gaudi/build_rev.txt = '$rev' (absent or not a hex rev)"; fails=1 ;;
        *)
            echo "CHECK (i) PASS: build_gaudi/build_rev.txt = $rev (OBSERVED; plan first-contact a7e4a1de8b -- a concurrent build moved it; no rebuild)" ;;
    esac

    # (ii) the three binaries (presence + size + mtime; the exec bit is a
    # card-side property: Git Bash on NTFS reports every file -rw-r--r--)
    line=""
    for b in llama-server llama-bench llama-cli; do
        if [ -f "$bd/$b" ] && [ -s "$bd/$b" ]; then
            line="$line $b=present($(stat -c %s "$bd/$b" 2>/dev/null || echo '?')B,$(date -u -r "$bd/$b" +%FT%TZ 2>/dev/null || echo '?'))"
        else
            line="$line $b=MISSING"; bmiss=1
        fi
    done
    lib="libllama-server-impl.so"
    if [ -f "$bd/$lib" ] && [ -s "$bd/$lib" ]; then
        line="$line $lib=present($(stat -c %s "$bd/$lib" 2>/dev/null || echo '?')B)"
    else
        line="$line $lib=MISSING"; bmiss=1
    fi
    if [ "$bmiss" = 0 ]; then
        echo "CHECK (ii) PASS: three binaries:$line"
    else
        echo "CHECK (ii) FAIL: three binaries:$line"; fails=1
    fi

    # the 1B model: repo-root models/ (run_device --push-models once) or the
    # card's build_gaudi/models/ (models are excluded from the ordinary sync)
    src_model="$(dirname "$bd")/models/$(basename "$M1")"
    if [ -f "$bd/$M1" ]; then
        echo "INFO model: $bd/$M1 present"
    elif [ -f "$src_model" ]; then
        echo "INFO model: $src_model present (push once with --push-models on the card run; build_gaudi/models/ is excluded from the ordinary sync)"
    else
        echo "INFO model: neither $bd/$M1 nor $src_model present -- the cell is not ready (item 1 falsifier)"
    fi

    # (iii) the expected envelope, written
    echo "CHECK (iii) WRITTEN: server band 136.86 +- 0.20 t/s x (1 +- 3 %) = 132.7-141.0 t/s, against the SAME-BUILD bench tg64 (-n 64 -r 5 -ngl 99 -lm dio); the old 35.23 t/s (8595d98b8, old tree) is NOT a comparison."
    # (iv) the census shape, written
    echo "CHECK (iv) WRITTEN: a server trace at n_tok == 1 must be 87 blk128shuf_xp / 34 blk128bias_xr, 0 original bodies; a different shape (or an original body) is a term, not noise."
    # (v) the text plan, written
    echo "CHECK (v) WRITTEN: no 64-token CLI reference is on disk (h1262's text sha 03af4adb... is 16 tokens / 78 chars); the card arm takes a new 64-token greedy CLI reference in the same build."
    # the env envelope, written
    echo "INFO env envelope: the cell is flagless -- no GGML_GAUDI_* set except compose's GGML_GAUDI_PASS_CACHE=1 (A/bench) and B's server-only =0; -c 512 total KV pool, --parallel 1, -lm dio, --cache-ram 0, NO -nkvo; n_predict 64; /health poll <= 180 s (wget)."

    if [ "$fails" = 0 ]; then
        echo "[h1271 --precard] five checks printed; (i)/(ii) PASS; (iii)-(v) written; no card"
        exit 0
    fi
    echo "[h1271 --precard] FAIL (exit 1)"
    exit 1
}

# ============================================================================
# --card: the card cell (NEXT round's slot).  Everything below runs INSIDE the
# device container, one `bash -c` per part, and is never touched by --selftest
# or --precard.
# ============================================================================
SPID=""
fail=0
REV=""
OUT=""
LOG=""
SRVLOG=""
PYU=""
TOOLS=""
PROMPT_FILE=""
CSV=""

note() { echo "$@" | tee -a "$LOG"; }
load1() { awk '{print $1}' /proc/loadavg; }
stamp() { echo "host: load $(load1) (5m $(awk '{print $2}' /proc/loadavg) 15m $(awk '{print $3}' /proc/loadavg))  $(grep MemAvailable /proc/meminfo)"; }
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
stop_server() {
    [ -n "$SPID" ] || return 0
    kill "$SPID" 2>/dev/null
    local i=0
    while [ "$i" -lt 60 ] && kill -0 "$SPID" 2>/dev/null; do sleep 1; i=$((i+1)); done
    if kill -0 "$SPID" 2>/dev/null; then
        kill -9 "$SPID" 2>/dev/null
        note "  !! server did not exit on SIGTERM within 60 s -- SIGKILL (the atexit census is lost)"; fail=1
    fi
    wait "$SPID" 2>/dev/null
    note "  server stopped (SIGTERM, exited after ${i}s)"
    SPID=""
}

# h1111's poll loop, h1244's start_server: $1 = A|AT|B, $2 = description
start_server() {
    local tag="$1" desc="$2" i body ok=0 extra=() sv=()
    SRVLOG="$OUT/h1271_server_${tag}_$REV.log"
    [ "$tag" = AT ] && SRVLOG="$OUT/h1271_trace_$REV.log"
    : > "$SRVLOG"
    case "$tag" in
        B)  sv=(env GGML_GAUDI_PASS_CACHE=0) ;;                       # B arm: on the server process only
        AT) sv=(env GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1); extra=(-v) ;;  # trace needs -v (trap)
        *)  sv=() ;;
    esac
    "${sv[@]}" ./llama-server -m "$M1" -ngl 99 -c "$NC" --parallel 1 -lm dio \
        --no-warmup --cache-ram 0 --host 127.0.0.1 --port "$PORT" "${extra[@]}" > "$SRVLOG" 2>&1 &
    SPID=$!
    for i in $(seq 1 180); do
        body=$(wget -q -O - --timeout=5 --tries=1 "$BASE/health" 2>/dev/null)
        case "$body" in *'"ok"'*) ok=1; break;; esac
        kill -0 "$SPID" 2>/dev/null || break
        sleep 1
    done
    note "== server $tag ($desc): -ngl 99 -c $NC --parallel 1 -lm dio --no-warmup --cache-ram 0 (no -nkvo: host KV)  ready=$ok after ${i}s pid=$SPID  $(stamp)"
    if [ "$i" -le 180 ]; then note "  health gate: PASS (ready <= 180 s)"; else note "  health gate: NOTE ready after ${i}s (> 180 s)"; fi
    if [ "$ok" != 1 ]; then
        note "  !! server $tag did not become ready"
        tail -30 "$SRVLOG" | cut -c1-200 | sed 's/^/    /' | tee -a "$LOG"
        fail=1; return 1
    fi
    attest "$SRVLOG" | tee -a "$LOG"; [ "${PIPESTATUS[0]}" = 0 ] || fail=1
    fault_gate "$SRVLOG"
    local ns
    ns=$(grep -aoE 'n_slots = [0-9]+' "$SRVLOG" | head -1 | grep -oE '[0-9]+')
    [ "${ns:-1}" = 1 ] || { note "  !! n_slots=$ns, expected 1 (--parallel 1)"; fail=1; }
    return 0
}

post() { # $1 url  $2 body  $3 out  $4 timeout-s  -> RC, WALL_MS
    local t0 t1
    t0=$(date +%s.%N)
    wget -q -O "$3" --timeout="$4" --tries=1 --header='Content-Type: application/json' --post-file="$2" "$1" 2>"$3.err"
    RC=$?
    t1=$(date +%s.%N)
    WALL_MS=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", (b-a)*1000}')
}

# one /completion; $1 kind, $2 label, $3 n_predict -> RC, WALL_MS, S (summary)
request() {
    local kind="$1" label="$2" np="$3" body resp
    body="$OUT/h1271_${PART}_${label}.$REV.body.json"
    resp="$OUT/h1271_${PART}_${label}.$REV.json"
    "$PYBIN" "$PYU" mkbody "$PROMPT_FILE" "$np" "$body"
    post "$BASE/completion" "$body" "$resp" 1800
    read -r PN GN TPS GMS PMS CN <<< "$("$PYBIN" "$PYU" parse "$resp")"
    S="rc=$RC wall=${WALL_MS}ms prompt_n=$PN predicted_n=$GN tps=$TPS predicted_ms=$GMS prompt_ms=$PMS cache_n=$CN"
    echo "$PART,$kind,$label,$RC,$WALL_MS,$PN,$GN,$TPS,$GMS,$PMS,$CN" >> "$CSV"
    [ "$RC" = 0 ] && [ "$PN" != NA ] && [ "$GN" != NA ] \
        || { note "  !! request $label failed: $S"; tail -3 "$resp.err" 2>/dev/null | sed 's/^/    /' | tee -a "$LOG"; fail=1; }
}

median() { [ "$#" -gt 0 ] || { echo NA; return; }; printf '%s\n' "$@" | sort -g | awk '{a[NR]=$1} END{if(NR%2){print a[(NR+1)/2]} else {printf "%.4f", (a[NR/2]+a[NR/2+1])/2}}'; }
pc_lines() { grep -ac '\[gaudi-pass-cache\]' "$1" 2>/dev/null || true; }
pc_engage() { # $1 = A|B (after the warm request)
    local n; n=$(pc_lines "$SRVLOG")
    if [ "$1" = B ]; then
        [ "$n" -eq 0 ] && note "  pass cache: OFF confirmed in B (0 [gaudi-pass-cache] lines)" \
                        || { note "  !! pass cache NOT off in B ($n lines) -- the arm is invalid"; fail=1; }
    else
        [ "$n" -ge 1 ] && note "  pass cache: ON confirmed in A ($n [gaudi-pass-cache] line(s))" \
                        || { note "  !! pass cache did NOT engage in A (no store line) -- the arm is invalid"; fail=1; }
    fi
}

write_util() {
    PYU=/tmp/h1271_util.py
    cat > "$PYU" <<'PYEOF'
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

def fitprompt(base, textfile, target, out):     # whole-word prefix nearest the target token count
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

def tokcount(base, textfile): print(len(tokenize(base, rd(textfile))))

def mkbody(promptfile, n_predict, out):          # /completion: h1111's body + ignore_eos
    wr(out, json.dumps({'prompt': rd(promptfile), 'n_predict': int(n_predict), 'temperature': 0,
                        'cache_prompt': False, 'stream': False, 'ignore_eos': True}))

def mkchat(promptfile, out, n_predict=64):       # /v1/chat/completions: the CLI's single user message
    wr(out, json.dumps({'messages': [{'role': 'user', 'content': rd(promptfile)}], 'stream': False,
                        'temperature': 0, 'max_tokens': int(n_predict), 'ignore_eos': True,
                        'cache_prompt': False}))

def parse(resp):   # -> "prompt_n predicted_n predicted_per_second predicted_ms prompt_ms cache_n"
    try:
        d = json.load(open(resp, encoding='utf-8')); t = d.get('timings') or {}
        print('%d %d %.4f %.4f %.4f %d' % (
            int(t['prompt_n']), int(t['predicted_n']), float(t['predicted_per_second']),
            float(t['predicted_ms']), float(t.get('prompt_ms', 0.0)), int(t.get('cache_n', -1))))
    except Exception:
        print('NA NA NA NA NA NA')

def chatfields(resp, prefix):                    # -> "<prefix>.R" "<prefix>.C" (stripped); lengths or NA NA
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

def cliextract(log, promptfile, prefix):         # the CLI's rendering -> "<prefix>.R"/".C"
    s = clean(rd(log)); prompt = rd(promptfile).strip(); i = s.find('> ' + prompt)
    e = s.find('[ Prompt:', i + 2 + len(prompt)) if i >= 0 else -1
    if i < 0 or e < 0: print('NA NA'); return
    body = s[i + 2 + len(prompt):e]
    if '[Start thinking]' in body and '[End thinking]' in body:
        R = body.split('[Start thinking]', 1)[1].split('[End thinking]', 1)[0]; C = body.split('[End thinking]', 1)[1]
    else:
        R, C = '', body
    R = R.strip(); C = C.strip(); wr(prefix + '.R', R); wr(prefix + '.C', C); print(len(R), len(C))

def benchrows(log):
    s = re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', rd(log)); out = {}
    for m in re.finditer(r'\|\s*(pp\d+|tg\d+)\s*\|\s*([\d.]+)\s*±\s*([\d.]+)\s*\|', s):
        out[m.group(1)] = (m.group(2), m.group(3))
    p = out.get('pp512', ('NA', 'NA')); t = out.get('tg64', ('NA', 'NA'))
    print('%s %s %s %s' % (p[0], p[1], t[0], t[1]))

cmd = sys.argv[1]
if   cmd == 'fitprompt':  fitprompt(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])
elif cmd == 'tokcount':   tokcount(sys.argv[2], sys.argv[3])
elif cmd == 'mkbody':     mkbody(sys.argv[2], int(sys.argv[3]), sys.argv[4])
elif cmd == 'mkchat':     mkchat(sys.argv[2], sys.argv[3])
elif cmd == 'parse':      parse(sys.argv[2])
elif cmd == 'chatfields': chatfields(sys.argv[2], sys.argv[3])
elif cmd == 'cliextract': cliextract(sys.argv[2], sys.argv[3], sys.argv[4])
elif cmd == 'benchrows':  benchrows(sys.argv[2])
PYEOF
}

card_preflight() {
    local b kv k v
    [ -d /mnt/build_gaudi ] || { echo "h1271: --card must run inside the device container (no /mnt/build_gaudi)" >&2; exit 1; }
    cd /mnt/build_gaudi || exit 1
    REV="$(tr -d '\r\n' < build_rev.txt 2>/dev/null || echo unknown)"
    case "$WANT_REV" in
        *[!0-9a-f]*|'') echo "h1271: REFUSE: arg 2 must be the go message's rev prefix (hex), got '$WANT_REV'" >&2; exit 1 ;;
    esac
    [ "${#WANT_REV}" -ge 7 ] || { echo "h1271: REFUSE: rev prefix '$WANT_REV' shorter than 7 chars" >&2; exit 1; }
    case "$REV" in "$WANT_REV"*) ;; *) echo "h1271: REFUSE: build_rev.txt is '$REV', expected '$WANT_REV*'" >&2; exit 1 ;; esac
    OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
    LOG="$OUT/h1271_summary.$REV.log"
    [ "$PART" = A ] && : > "$LOG"
    CSV="$OUT/h1271_req.$REV.csv"
    PROMPT_FILE="$OUT/h1271_prompt.$REV.txt"
    TOOLS="${H1271_TOOLS:-/mnt/build_gaudi/h1271_tools}"
    export LD_LIBRARY_PATH="/mnt/build_gaudi:${LD_LIBRARY_PATH:-}"
    export GGML_GAUDI_LAUNCH=hlthunk
    export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
    export GGML_GAUDI_REQUIRE_LUTS=1
    export GGML_GAUDI_REQUIRE_DEVICE=1
    for b in llama-server llama-bench llama-cli; do
        [ -x "./$b" ] || { echo "h1271: REFUSE: $b missing/not executable" >&2; exit 1; }
    done
    [ -f "$M1" ] || { echo "h1271: REFUSE: missing $M1 (push once with --push-models)" >&2; exit 1; }
    [ -f kernels/tpc_func_lut.bin ] && [ -f kernels/tpc_func_lut32.bin ] \
        || { echo "h1271: REFUSE: LUT arena incomplete (kernels/tpc_func_lut*.bin; h525)" >&2; exit 1; }
    command -v wget >/dev/null 2>&1 || { echo "h1271: REFUSE: no wget in the image" >&2; exit 1; }
    command -v python3 >/dev/null 2>&1 || { echo "h1271: REFUSE: no python3 in the image" >&2; exit 1; }
    if [ "$PART" = A ]; then
        [ -f "$TOOLS/launch_census.py" ] || { echo "h1271: REFUSE: $TOOLS/launch_census.py absent (copy the tools into build_gaudi/h1271_tools)" >&2; exit 1; }
        [ -f "$TOOLS/cli_text_diff.py" ]  || { echo "h1271: REFUSE: $TOOLS/cli_text_diff.py absent" >&2; exit 1; }
    fi
    # env envelope: flagless; compose forwards PASS_CACHE=1 (A/bench), B sets =0
    # on its server process.  Any inherited non-empty knob is a host artifact.
    while IFS='=' read -r k v; do
        [ -n "$k" ] || continue
        case "$k" in
            GGML_GAUDI_PASS_CACHE)
                [ "$v" = 1 ] || { echo "h1271: REFUSE: GGML_GAUDI_PASS_CACHE='$v' (compose default is 1)" >&2; exit 1; } ;;
            GGML_GAUDI_LAUNCH|GGML_GAUDI_KERNEL_PATH|GGML_GAUDI_REQUIRE_LUTS|GGML_GAUDI_REQUIRE_DEVICE) ;;
            # h1276 adaptation: the tip's compose default is Q4_KERNEL=blk128
            # (${GGML_GAUDI_Q4_KERNEL-blk128}); blk128_gate_body_ok("blk128")
            # is true, i.e. this IS the shipped flagless decode body. The h1271
            # guard predates the explicit compose row; accept only the default.
            GGML_GAUDI_Q4_KERNEL)
                [ "$v" = blk128 ] || { echo "h1276: REFUSE: GGML_GAUDI_Q4_KERNEL='$v' (tip shipped decode default is blk128; empty would select the zp path)" >&2; exit 1; } ;;
            *) [ -z "$v" ] || { echo "h1271: REFUSE: $k='$v' is set -- the cell is flagless" >&2; exit 1; } ;;
        esac
    done <<< "$(env | grep '^GGML_GAUDI_' || true)"
    note "== h1271 $PART  rev=$REV (expected prefix $WANT_REV)  $(date -u +%Y-%m-%dT%H:%M:%SZ)  $(stamp)"
    note "  regime: PASS_CACHE=${GGML_GAUDI_PASS_CACHE} (B's server process =0 only)  LAUNCH=$GGML_GAUDI_LAUNCH  -c $NC --parallel 1 -lm dio, no -nkvo, flagless otherwise"
    [ -f "$CSV" ] || echo 'part,kind,req,rc,wall_ms,prompt_n,predicted_n,predicted_per_second,predicted_ms,prompt_ms,cache_n' > "$CSV"
}

card_part_a() {
    local r pn gn tps i ntok t0 t1 rlen clen rcli ccli floor=() fmin trace_rc
    note "== PART A: server A (cache ON) + traced census + CLI text reference =="
    start_server A "cache ON (compose default)" || exit 1

    # the prompt: a whole-word prefix of `seq 1 2000` tokenized nearest 512
    seq 1 2000 | tr '\n' ' ' > "$OUT/h1271_corpus.$REV.txt"
    ntok=$("$PYBIN" "$PYU" fitprompt "$BASE" "$OUT/h1271_corpus.$REV.txt" "$TARGET_TOK" "$PROMPT_FILE")
    case "$ntok" in ''|*[!0-9]*) note "  !! prompt calibration failed (tokenize: '$ntok')"; exit 1 ;; esac
    note "  prompt: $PROMPT_FILE  prompt_n=$ntok by /tokenize (target $TARGET_TOK +-$TOK_TOL)"
    if [ "$ntok" -ge "$ENV_LOW" ] && [ "$ntok" -le "$ENV_HIGH" ]; then note "  prompt_n gate: PASS"; else note "  !! prompt_n gate: FAIL ($ntok)"; fail=1; fi

    note "-- warm: /completion n_predict 2 (1 pp512 + 1 decode) --"
    request warm warm 2; note "  [warm] $S  $(stamp)"; pc_engage A

    note "-- wget floor: 5 x GET /health --"
    for i in 1 2 3 4 5; do
        t0=$(date +%s.%N); wget -q -O /dev/null --timeout=5 --tries=1 "$BASE/health" 2>/dev/null; t1=$(date +%s.%N)
        floor+=("$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", (b-a)*1000}')")
    done
    fmin=$(printf '%s\n' "${floor[@]}" | sort -g | head -1)
    note "  wget floor (GET /health, ms): ${floor[*]}  -> min $fmin"

    note "-- 3 sequential /completion: n_predict $NP, temperature 0, cache_prompt false, stream false, ignore_eos --"
    for r in 1 2 3; do
        request measured "req$r" "$NP"
        note "  [A req$r] $S  $(stamp)"
    done

    note "-- text gate request: /v1/chat/completions (the CLI's single user message, non-stream) --"
    "$PYBIN" "$PYU" mkchat "$PROMPT_FILE" "$OUT/h1271_A_chat.$REV.body.json"
    post "$BASE/v1/chat/completions" "$OUT/h1271_A_chat.$REV.body.json" "$OUT/h1271_A_chat.$REV.json" 1800
    read -r rlen clen <<< "$("$PYBIN" "$PYU" chatfields "$OUT/h1271_A_chat.$REV.json" "$OUT/h1271_A_chat.$REV")"
    note "  [A chat] rc=$RC reasoning=${rlen}ch content=${clen}ch  $(stamp)"
    [ "$RC" = 0 ] && [ "$rlen" != NA ] || { note "  !! chat request failed"; fail=1; }
    stop_server

    # traced census: a separate short launch so the timing requests stay untraced
    note "-- traced census: server with GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1 -v; one n_predict 2 request --"
    start_server AT "trace (Q8_TRACE+OP_TRACE, -v)" || exit 1
    request trace trace 2; note "  [trace] $S"
    stop_server
    "$PYBIN" -I "$TOOLS/launch_census.py" "$OUT/h1271_trace_$REV.log" --limit 12 > "$OUT/h1271_launchcensus.$REV.log" 2>&1
    trace_rc=$?
    note "  launch_census rc=$trace_rc -> h1271_launchcensus.$REV.log"
    tail -5 "$OUT/h1271_launchcensus.$REV.log" | sed 's/^/    /' | tee -a "$LOG"
    [ "$trace_rc" = 0 ] && note "  census gate: PASS (no original blk128 body launched)" \
                        || { note "  !! census gate: FAIL/NOT MEASURED (rc=$trace_rc: 3 original body, 2 no trace lines, 1 usage)"; fail=1; }

    note "-- CLI text reference (the 64-token greedy reference; not on disk from h1262) --"
    ./llama-cli -m "$M1" -c "$NC" -p "$(cat "$PROMPT_FILE")" -n "$NP" --ignore-eos -ngl 99 --temp 0 -st < /dev/null > "$OUT/h1271_cli.$REV.log" 2>&1
    local clirc=$?
    note "  cli rc=$clirc log=h1271_cli.$REV.log  $(stamp)"
    [ "$clirc" = 0 ] || { note "  !! llama-cli rc=$clirc"; fail=1; }
    attest "$OUT/h1271_cli.$REV.log" | tee -a "$LOG"; [ "${PIPESTATUS[0]}" = 0 ] || fail=1
    fault_gate "$OUT/h1271_cli.$REV.log"
    read -r rcli ccli <<< "$("$PYBIN" "$PYU" cliextract "$OUT/h1271_cli.$REV.log" "$PROMPT_FILE" "$OUT/h1271_cli_A.$REV")"
    note "  [cli] reasoning=${rcli}ch content=${ccli}ch"
    if [ "$rcli" = NA ] || [ "$rlen" = NA ]; then
        note "  !! TEXT GATE: not evaluable (CLI extract or server chat fields missing)"; fail=1
    elif cmp -s "$OUT/h1271_A_chat.$REV.R" "$OUT/h1271_cli_A.$REV.R" \
         && cmp -s "$OUT/h1271_A_chat.$REV.C" "$OUT/h1271_cli_A.$REV.C"; then
        note "  TEXT GATE server(chat) == CLI (reasoning + content, boundary-stripped): IDENTICAL"
    else
        note "  !! TEXT GATE DEFECT: server(chat) != CLI (the server is a defect path; h1244's rule)"; fail=1
    fi

    request_medians "A" > "$OUT/h1271_A_tps.$REV"
    note "  server A median t/s: $(cat "$OUT/h1271_A_tps.$REV")"
}

request_medians() { # $1 part -> the median of that part's measured tps
    local vals
    vals=$(awk -F, -v p="$1" '$1==p && $2=="measured" && $4==0 && $7!="NA"{print $8}' "$CSV")
    median $vals
}

card_part_b() {
    local brc rows tg pp tps_a tps_b gap cache_delta r
    [ -f "$PROMPT_FILE" ] && [ -f "$CSV" ] || { echo "h1271: REFUSE: run part A first (the prompt and the A rows are shared)" >&2; exit 1; }
    note "== PART B: llama-bench tg64 + server B (GGML_GAUDI_PASS_CACHE=0) =="

    ./llama-bench -m "$M1" -n "$NP" -r 5 -ngl 99 -lm dio > "$OUT/h1271_bench.$REV.log" 2>&1
    brc=$?
    note "  bench rc=$brc log=h1271_bench.$REV.log  $(stamp)"
    [ "$brc" = 0 ] || { note "  !! llama-bench rc=$brc"; fail=1; }
    attest "$OUT/h1271_bench.$REV.log" | tee -a "$LOG"; [ "${PIPESTATUS[0]}" = 0 ] || fail=1
    fault_gate "$OUT/h1271_bench.$REV.log"
    rows=$("$PYBIN" "$PYU" benchrows "$OUT/h1271_bench.$REV.log")
    note "  bench rows (pp512 t/s +- sd, tg64 t/s +- sd): $rows"
    read -r pp _ tg _ <<< "$rows"

    start_server B "GGML_GAUDI_PASS_CACHE=0 (set on the server process)" || exit 1
    local ntok
    ntok=$("$PYBIN" "$PYU" tokcount "$BASE" "$PROMPT_FILE")
    note "  prompt: shared prompt_n=$ntok by /tokenize"
    if [ "$ntok" -ge "$ENV_LOW" ] && [ "$ntok" -le "$ENV_HIGH" ]; then note "  prompt_n gate: PASS"; else note "  !! prompt_n gate: FAIL ($ntok)"; fail=1; fi

    request warm warm 2; note "  [warm] $S  $(stamp)"; pc_engage B
    for r in 1 2 3; do
        request measured "req$r" "$NP"
        note "  [B req$r] $S  $(stamp)"
    done
    "$PYBIN" "$PYU" mkchat "$PROMPT_FILE" "$OUT/h1271_B_chat.$REV.body.json"
    post "$BASE/v1/chat/completions" "$OUT/h1271_B_chat.$REV.body.json" "$OUT/h1271_B_chat.$REV.json" 1800
    local rlen clen
    read -r rlen clen <<< "$("$PYBIN" "$PYU" chatfields "$OUT/h1271_B_chat.$REV.json" "$OUT/h1271_B_chat.$REV")"
    note "  [B chat] rc=$RC reasoning=${rlen}ch content=${clen}ch  $(stamp)"
    stop_server

    # the gates: server within +-3 % of the same-build bench; A == B text; cache delta named
    request_medians "B" > "$OUT/h1271_B_tps.$REV"
    request_medians "A" > "$OUT/h1271_A_tps.$REV"
    tps_a=$(cat "$OUT/h1271_A_tps.$REV"); tps_b=$(cat "$OUT/h1271_B_tps.$REV")
    note "  server A t/s (median of 3): $tps_a   server B t/s (median of 3): $tps_b"
    case "$tg" in ''|NA) note "  !! bench tg64 row MISSING -- NOT MEASURED (never a pass)"; fail=1 ;; *)
        gap=$(awk -v s="$tps_a" -v b="$tg" 'BEGIN{printf "%+.2f", (s/b-1)*100}')
        note "  gap A vs same-build bench tg64: $gap % (gate |gap| <= 3 %; bench $tg)"
        awk -v g="$gap" 'BEGIN{exit !(g<=3 && g>=-3)}' || { note "  !! server outside +-3 % of the same-build bench -- attribute to <= 2 named terms, not noise"; fail=1; }
    esac
    cache_delta=$(awk -v a="$tps_a" -v b="$tps_b" 'BEGIN{printf "%+.2f", (b/a-1)*100}')
    note "  cache delta (B cache OFF vs A ON): $cache_delta %"
    if [ -f "$OUT/h1271_A_chat.$REV.R" ] && [ -f "$OUT/h1271_B_chat.$REV.R" ] \
       && [ -s "$OUT/h1271_A_chat.$REV.C" ] \
       && cmp -s "$OUT/h1271_A_chat.$REV.R" "$OUT/h1271_B_chat.$REV.R" \
       && cmp -s "$OUT/h1271_A_chat.$REV.C" "$OUT/h1271_B_chat.$REV.C"; then
        note "  TEXT GATE A == B (reasoning + content): IDENTICAL"
    else
        note "  !! TEXT GATE DEFECT: A != B (or the extracts are missing)"; fail=1
    fi
    if [ -f "$OUT/h1271_cli_A.$REV.R" ] && [ -s "$OUT/h1271_cli_A.$REV.C" ] \
       && cmp -s "$OUT/h1271_A_chat.$REV.C" "$OUT/h1271_cli_A.$REV.C" \
       && cmp -s "$OUT/h1271_A_chat.$REV.R" "$OUT/h1271_cli_A.$REV.R"; then
        note "  TEXT GATE B(cache OFF) == CLI (via A): IDENTICAL"
    else
        note "  !! TEXT GATE: B vs CLI not identical/not evaluable"; fail=1
    fi
    note "  census line (from part A): $(grep -a 'GATE' "$OUT/h1271_launchcensus.$REV.log" 2>/dev/null | tail -1 | cut -c1-200)"
}

card_cell() {
    WANT_REV="${1:-}"; PART="${2:-}"
    case "$PART" in A|B) ;; *) echo "usage: $0 --card <rev-prefix> A|B" >&2; exit 2 ;; esac
    card_preflight
    write_util
    trap 'stop_server' EXIT
    trap 'exit 130' INT TERM
    if [ "$PART" = A ]; then card_part_a; else card_part_b; fi
    if [ "$fail" -eq 0 ]; then note "[h1271 $PART] done, all gates green"; else note "[h1271 $PART] done WITH FAILURES (fail=$fail)"; exit 1; fi
}

case "$MODE" in
    --selftest) selftest ;;
    --precard)  precard ;;
    --card)     card_cell "${2:-}" "${3:-}" ;;
esac
