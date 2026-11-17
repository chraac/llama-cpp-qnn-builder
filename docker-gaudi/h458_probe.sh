#!/bin/bash
# h458 -- the server path: the first serving numbers this deck has taken
# (card slot 4; authored card-free, run by the h458 card lane).
#
# WHY THIS DRIVER EXISTS
#   Every number in the deck is a single-stream bench cell: one llama-bench
#   process, one model, one request. The deployment form is llama-server, which
#   the deck has only ever used as an MTP driver (h427), never measured. It has
#   three properties the bench cannot see: a request loop, continuous batching
#   across slots, and per-request KV allocation. This driver takes (a) the
#   same-container bench comparator, (b) the single-stream server cell from the
#   server's own /completion timings, and (c) the concurrency table at -np 4.
#
# IDENTITY (verify before running)
#   dev    h:/code/cpp/ml/llama.cpp @ b4baab5fc
#   build  build_gaudi/ @ b4baab5fc (build_rev.txt). llama-server and
#          libllama-server-impl.so are staged by build_in_container.sh:293-299;
#          if llama-server is absent this is item 0 (a build), not a measurement.
#   card   chraac@192.168.1.115, HL-225, slot 4
#
# ARMS (one model load per invocation)
#   bench1b    1B  llama-bench -p 0 -n 128 -r 3   (the comparator cell)
#   bench27   27B  llama-bench -p 0 -n 128 -r 3   (the comparator cell)
#   srv1b      1B  llama-server -c 512 -np 1, ONE /completion -n 128
#   srv27     27B  llama-server -c 512 -np 1, ONE /completion -n 128
#   np124      1B  llama-server -c 512 -np 4, 4 concurrent requests -n 64
#   np124_27  27B  same -- flagged EXTRA 27B LOAD (beyond bench27 + srv27);
#                  run only if np124 (1B) fit and a load is spare
#   phase1     1B  bench1b -> srv1b -> np124 in ONE container, in that order
#                  (item 1's +-3 % gate needs the same-container bench cell, so
#                  the comparator arm must run first; ~3 model loads, 1B only)
#
# EXACT FLAG SETS (printed in every arm header; the h427 set)
#   llama-bench  -m <model> -p 0 -n 128 -r 3 -ngl 99 -nkvo 1 -lm dio
#   llama-server -m <model> -c 512 -ngl 99 -nkvo --host 127.0.0.1 --port 8097 \
#                -np <N> -v
#   -nkvo is a BARE flag on the server (common/arg.cpp:2366 -- the BOOL form; a
#   following "1" becomes a stray positional and the server refuses to start).
#   llama-bench has its own value-taking -nkvo, which is why the bench spells it
#   "-nkvo 1". Both mean: KV offload disabled (the shipped 27B regime).
#
# WHY THE CONCURRENCY WAVE USES n_predict=64
#   -c 512 with -np 4 gives each slot 512/4 = 128 tokens of context. A 128-token
#   completion plus the prompt would exceed the slot and the server would refuse
#   the request (server-context.cpp: "request (%d tokens) exceeds the available
#   context size"), which would price a harness mistake, not the server. The
#   wave therefore uses n_predict=64 (H458_CONC_N overrides). The single-stream
#   arms keep n=128 because their slot owns the whole 512.
#
# WHAT EACH ARM RECORDS
#   Every arm attests '[gaudi-device] hlthunk launcher: card' and refuses a
#   '[gaudi-device] MOCK launcher' line (a MOCK run is void). Every log goes to
#   ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/. A 500, a non-JSON body, or an
#   absent/empty timings block is a RECORDED FAILURE (exit 1), never a pass.
#   srv1b/srv27 also compare predicted_per_second against the same-container
#   bench tg128 row (+-3 % gate; the bench mean of 3, the server one sample).
#   NAMED FLAG DIFFERENCE the comparison must carry: the bench loads with
#   "-lm dio"; the server (h427's set) runs its default load mode. Load mode is
#   a load-time choice, not a decode path, but it is the first candidate if the
#   gap leaves +-3 %.
#   np124 reports achieved output t/s (summed decoded tokens over the measured
#   concurrent wave), p50/p95 first-token latency from timings.prompt_ms
#   (nearest-rank), and the distinct id_slot count actually served.
#
# USAGE
#   ./h458_probe.sh bench1b|bench27|srv1b|srv27|np124|np124_27|phase1
#   ./h458_probe.sh --selftest     card-free; planted timings JSON
#   ./h458_probe.sh --help
#
# STAGING (run_device.sh ships only compose/run_in_container/p1_race; a probe
# must be copied into build_gaudi/):
#   cp docker-gaudi/h458_probe.sh build_gaudi/
#   ./docker-gaudi/run_device.sh --host U@H -- bash ./h458_probe.sh bench1b
#
# ENV
#   H458_PORT     server port (default 8097)
#   H458_CONC_N   concurrent-wave n_predict (default 64)
#   H458_PYTHON   interpreter override (default: first working python3/python)
set -u

M27=models/Qwen3.8-27B-q4.gguf
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
PORT="${H458_PORT:-8097}"
URL="http://127.0.0.1:$PORT"
PROMPT='The capital of France is Paris. The city is known for'
NPRED=128                       # the single-stream request (slot owns all of -c 512)
NCONC="${H458_CONC_N:-64}"      # the concurrent wave (512/4 = 128 ctx per slot)
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
HTTP_PY="${TMPDIR:-/tmp}/h458_http.py"
FAIL=0
SRV_PID=''
SRV_LOG=''

PY="${H458_PYTHON:-}"
if [ -z "$PY" ]; then
    for c in python3 python; do
        if command -v "$c" >/dev/null 2>&1 && "$c" -I -c 'import sys' >/dev/null 2>&1; then
            PY="$c"; break
        fi
    done
fi
if [ -z "$PY" ]; then
    echo "h458: no working python3/python on PATH (set H458_PYTHON)" >&2
    exit 2
fi

# ---- the HTTP / timings helper (single source of truth for every number) ---
cat > "$HTTP_PY" <<'PY'
import sys, os, json, time, math, threading
import urllib.request, urllib.error

TIMEOUT = 1800.0

def post(url, prompt, n, temp, timeout=TIMEOUT):
    body = json.dumps({
        "prompt":         prompt,
        "n_predict":      n,
        "temperature":    temp,
        "top_k":          1,
        "top_p":          1.0,
        "min_p":          0.0,
        "repeat_penalty": 1.0,
        "cache_prompt":   False,
        "stream":         False,
    }).encode("utf-8")
    req = urllib.request.Request(url + "/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception as e:
        # connection refused/reset, timeout, or a server that died mid-request:
        # record it as a body so every caller reports a failure instead of a
        # thread traceback. Status 0 is never 200, so this can never pass.
        return 0, json.dumps({"error": {"message": "transport: %s" % e}}).encode()

def health(url):
    try:
        with urllib.request.urlopen(url + "/health", timeout=5) as r:
            d = json.loads(r.read().decode() or "{}")
        return r.status == 200 and d.get("status") == "ok"
    except Exception:
        return False

def dump(path, raw):
    with open(path, "wb") as f:
        f.write(raw)

def err_of(d):
    e = d.get("error")
    if isinstance(e, dict):
        return str(e.get("message") or e)
    return str(e) if e else ""

def timings_of(d):
    """Return (timings, None) for a usable block, or (None, reason)."""
    t = d.get("timings")
    if t is None:
        return None, "no timings block"
    if not isinstance(t, dict):
        return None, "timings is not an object"
    if not t:
        return None, "timings block is empty"
    for k in ("predicted_n", "predicted_per_second", "predicted_per_token_ms", "prompt_ms"):
        if k not in t:
            return None, "timings missing %s" % k
    try:
        n = float(t.get("predicted_n") or 0.0)
    except (TypeError, ValueError):
        return None, "timings.predicted_n is not numeric"
    if n <= 0:
        return None, "timings.predicted_n = %s (no tokens decoded)" % t.get("predicted_n")
    return t, None

def report(d, label=""):
    t, err = timings_of(d)
    if err:
        print("  !! %sFAIL: %s" % (label, err))
        e = err_of(d)
        if e:
            print("  !! server error: %s" % e)
        return 1
    print("  %sid_slot=%s" % (label, d.get("id_slot")))
    print("  %stimings:" % label)
    for k, v in t.items():
        print("    %s = %s" % (k, v))
    return 0

def read_json(path):
    try:
        with open(path, "rb") as f:
            return json.loads(f.read())
    except Exception as e:
        print("  !! %s: not JSON (%s)" % (path, e))
        return None

def parse_file(path):
    if not os.path.exists(path):
        print("  !! %s: absent" % path)
        return 1
    d = read_json(path)
    if d is None:
        return 1
    return report(d, "")

def stat_file(path, key):
    d = read_json(path)
    if d is None:
        return 1
    v = None
    if key in d:
        v = d.get(key)
    elif isinstance(d.get("timings"), dict) and key in d["timings"]:
        v = d["timings"][key]
    if v is None:
        print("  !! %s: no %s" % (path, key))
        return 1
    print(v)
    return 0

def complete(url, out, prompt, n, temp):
    status, raw = post(url, prompt, n, temp)
    dump(out, raw)
    print("  HTTP %s; raw -> %s (%d B)" % (status, out, len(raw)))
    if status != 200:
        print("  !! HTTP %s body: %s" % (status, raw[:400].decode("utf-8", "replace")))
        return 1
    try:
        d = json.loads(raw)
    except Exception as e:
        print("  !! response is not JSON: %s" % e)
        return 1
    rc = report(d, "")
    if rc:
        return rc
    txt = d.get("content", "")
    import hashlib
    print("  n_eval=%s n_pred=%s txt_sha=%s" % (
        d.get("tokens_evaluated"), d.get("tokens_predicted"),
        hashlib.sha256(txt.encode()).hexdigest()[:16]))
    return 0

def pctl(vals, p):
    s = sorted(vals)
    if not s:
        return float("nan")
    k = max(1, int(math.ceil(p / 100.0 * len(s))))
    return s[k - 1]

def summ(d, count, configured):
    rows, bad = [], 0
    for i in range(count):
        p = os.path.join(d, "conc_%d.json" % i)
        if not os.path.exists(p):
            print("  !! req %d: missing response file %s" % (i, p))
            bad += 1
            continue
        dj = read_json(p)
        if dj is None:
            bad += 1
            continue
        t, err = timings_of(dj)
        if err:
            print("  !! req %d: %s" % (i, err))
            e = err_of(dj)
            if e:
                print("  !! req %d server error: %s" % (i, e))
            bad += 1
            continue
        row = {
            "i": i,
            "id_slot": dj.get("id_slot"),
            "prompt_ms": float(t["prompt_ms"]),
            "predicted_n": float(t["predicted_n"]),
            "predicted_ms": float(t.get("predicted_ms") or 0.0),
            "tps": float(t["predicted_per_second"]),
            "n_eval": dj.get("tokens_evaluated"),
        }
        rows.append(row)
        print("  req %d: id_slot=%s prompt_ms=%.2f n_pred=%d tg=%.2f t/s n_eval=%s"
              % (row["i"], row["id_slot"], row["prompt_ms"],
                 int(row["predicted_n"]), row["tps"], row["n_eval"]))

    wall = None
    meta = os.path.join(d, "conc_meta.json")
    if os.path.exists(meta):
        m = read_json(meta)
        if m is not None:
            try:
                wall = float(m.get("wall_s"))
            except (TypeError, ValueError):
                wall = None

    if not rows:
        print("  !! no usable responses -- nothing to report")
        return 1
    if wall is None or wall <= 0:
        print("  !! no usable conc_meta.json wall time -- achieved t/s unmeasured")
        return 1

    total_n = sum(r["predicted_n"] for r in rows)
    print("  achieved: %.2f output t/s (%d tokens / %.3f s wall, %d/%d requests)"
          % (total_n / wall, int(total_n), wall, len(rows), count))
    pms = [r["prompt_ms"] for r in rows]
    print("  first-token latency (timings.prompt_ms, nearest-rank): "
          "p50=%.1f ms p95=%.1f ms" % (pctl(pms, 50), pctl(pms, 95)))
    slots = sorted({r["id_slot"] for r in rows})
    print("  slots served: %d distinct (%s) of %d configured"
          % (len(slots), ",".join(str(s) for s in slots), configured))
    print("  server-side: sum of per-request t/s = %.2f, mean prompt_ms = %.1f"
          % (sum(r["tps"] for r in rows), sum(pms) / len(pms)))
    if bad:
        print("  !! %d/%d requests failed -- a partial wave is not a pass" % (bad, count))
    return 1 if bad else 0

def conc_run(url, outdir, count, n, temp, prompt):
    os.makedirs(outdir, exist_ok=True)
    barrier = threading.Barrier(count)
    rows = [None] * count

    def worker(i):
        out = os.path.join(outdir, "conc_%d.json" % i)
        barrier.wait()
        t0 = time.perf_counter()
        status, raw = post(url, prompt, n, temp)
        t1 = time.perf_counter()
        dump(out, raw)
        rows[i] = {"i": i, "status": status, "t0": t0, "t1": t1}

    ths = [threading.Thread(target=worker, args=(i,)) for i in range(count)]
    for th in ths:
        th.start()
    for th in ths:
        th.join()

    good = [r for r in rows if r is not None]
    if good:
        t0 = min(r["t0"] for r in good)
        t1 = max(r["t1"] for r in good)
        dump(os.path.join(outdir, "conc_meta.json"),
             json.dumps({"count": count, "t0": t0, "t1": t1,
                         "wall_s": t1 - t0}).encode())
    return summ(outdir, count, count)

def main(argv):
    cmd = argv[1] if len(argv) > 1 else ""
    if cmd == "health" and len(argv) == 3:
        return 0 if health(argv[2]) else 1
    if cmd == "complete" and len(argv) == 7:
        return complete(argv[2], argv[3], argv[4], int(argv[5]), float(argv[6]))
    if cmd == "parse" and len(argv) == 3:
        return parse_file(argv[2])
    if cmd == "stat" and len(argv) == 4:
        return stat_file(argv[2], argv[3])
    if cmd == "conc-run" and len(argv) == 8:
        return conc_run(argv[2], argv[3], int(argv[4]), int(argv[5]),
                        float(argv[6]), argv[7])
    if cmd == "summ" and len(argv) == 5:
        return summ(argv[2], int(argv[3]), int(argv[4]))
    print("h458 helper: bad command %r" % (argv[1:],), file=sys.stderr)
    return 2

if __name__ == "__main__":
    sys.exit(main(sys.argv))
PY

# ---- helpers (shapes from h427) -------------------------------------------
attest() { # $1 tag, $2 log
    if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$2"; then
        echo "  !! $1 NOT ATTESTED (no 'hlthunk launcher: card') -- run void"
        FAIL=1; return 1
    fi
    if grep -q '\[gaudi-device\] MOCK launcher' "$2"; then
        echo "  !! $1 MOCK launcher -- run void"
        FAIL=1; return 1
    fi
    echo "  $1 ATTESTED: $(grep -m1 '\[gaudi-device\] hlthunk launcher: card' "$2" \
        | sed 's/^.*\[gaudi-device\]/[gaudi-device]/')"
    return 0
}

srv_args() { # $1 model, $2 np; fills SRV_ARGS
    # -nkvo is the bare BOOL flag here (h427: a following "1" is a stray
    # positional -> "invalid argument: 1").
    SRV_ARGS=(-m "$1" -c 512 -ngl 99 -nkvo --host 127.0.0.1 --port "$PORT" -np "$2" -v)
}

srv_start() { # $1 tag, $2 log, rest = server args
    local tag=$1 log=$2; shift 2
    SRV_LOG=$log
    echo "--- start $tag (log $log, url $URL) ---"
    ./llama-server "$@" > "$log" 2>&1 &
    SRV_PID=$!
    local i
    for i in $(seq 1 900); do
        if ! kill -0 "$SRV_PID" 2>/dev/null; then
            echo "  !! $tag exited during load"
            grep -E "error|failed|GGML_ASSERT|abort|invalid argument" "$log" | tail -8 | sed 's/^/  ! /'
            SRV_PID=''
            return 1
        fi
        if "$PY" -I "$HTTP_PY" health "$URL" 2>/dev/null; then
            echo "  $tag ready after ${i}s"
            return 0
        fi
        sleep 1
    done
    echo "  !! $tag not ready in 900 s"
    return 1
}

srv_stop() {
    [ -n "$SRV_PID" ] || return 0
    kill -TERM "$SRV_PID" 2>/dev/null
    local i
    for i in $(seq 1 90); do
        kill -0 "$SRV_PID" 2>/dev/null || break
        sleep 1
    done
    if kill -0 "$SRV_PID" 2>/dev/null; then kill -KILL "$SRV_PID" 2>/dev/null; fi
    wait "$SRV_PID" 2>/dev/null
    SRV_PID=''
}

port_guard() {
    if "$PY" -I "$HTTP_PY" health "$URL" >/dev/null 2>&1; then
        echo "  !! port $PORT already serves a llama-server -- stop it first"
        echo "     (a stale server on the port contaminates the cell)"
        FAIL=1; return 1
    fi
    return 0
}

bench_tg() { # $1 llama-bench log -> tg128 t/s (first number) or empty
    # The t/s cell is the rightmost numeric cell ("99.73 ± 0.24"). Scan from the
    # right so a column-set change (nkvo/lm are recent columns) cannot silently
    # return the test name from the test column.
    awk -F'|' '/tg128/ {
        for (i = NF; i >= 2; i--) {
            v = $i
            gsub(/^[ \t]+|[ \t]+$/, "", v)
            if (v ~ /^[0-9]+\.[0-9]+/) { split(v, a, " "); print a[1]; exit }
        }
    }' "$1"
}

health_line() { # $1 server log
    local l
    l=$(grep -m1 'initializing, n_slots' "$1" | sed 's/^.*initializing/initializing/')
    printf '%s' "${l:-ABSENT (no 'initializing, n_slots' line -- check the log)}"
}

compare_bench() { # $1 tag, $2 response json
    local tag=$1 resp=$2 btag blog stg btg
    case "$tag" in
        srv1b) btag=bench1b ;;
        srv27) btag=bench27 ;;
        *) return 0 ;;
    esac
    blog="$OUT/h458_${btag}.${REV}.log"
    stg=$("$PY" -I "$HTTP_PY" stat "$resp" predicted_per_second 2>/dev/null) || stg=""
    if [ -z "$stg" ]; then
        echo "  !! no predicted_per_second in $resp"
        FAIL=1; return 1
    fi
    if [ ! -f "$blog" ]; then
        echo "  comparator: $blog absent -- run '$btag' in THIS container first"
        echo "  (item 1 wants the same-container cell, not a cross-session one)"
        return 0
    fi
    btg=$(bench_tg "$blog")
    if [ -z "$btg" ]; then
        echo "  !! $blog carries no tg128 row -- comparator absent"
        FAIL=1; return 1
    fi
    echo "  comparator ($blog): tg128 = $btg t/s (mean of 3)"
    awk -v s="$stg" -v b="$btg" 'BEGIN {
        d = (s - b) / b * 100.0;
        verdict = (d <= 3.0 && d >= -3.0) ? "WITHIN +-3 %" : "OUTSIDE +-3 % -- attribute it (item 1 falsifier)";
        printf "  server vs bench: %.3f vs %.3f t/s -> %+.2f %%  [%s]\n", s, b, d, verdict;
    }'
}

usage() {
    sed -n '/^# USAGE$/,/^# STAGING/{/^# STAGING/!p}' "$0" | sed 's/^# \{0,1\}//'
}

# ---- arms ------------------------------------------------------------------
bench_arm() { # $1 tag, $2 model
    local tag=$1 m=$2 log rc tg
    log="$OUT/h458_${tag}.${REV}.log"
    echo "--- $tag: the same-container comparator cell ---"
    echo "  model: $m"
    echo "  flags: llama-bench -m $m -p 0 -n 128 -r 3 -ngl 99 -nkvo 1 -lm dio"
    echo "  log:   $log"
    ./llama-bench -m "$m" -p 0 -n 128 -r 3 -ngl 99 -nkvo 1 -lm dio > "$log" 2>&1
    rc=$?
    echo "  exit $rc"
    if [ $rc -ne 0 ]; then
        echo "  !! llama-bench exited $rc -- the comparator cell did not complete"
        FAIL=1
    fi
    if ! attest "$tag" "$log"; then
        tail -8 "$log" | sed 's/^/  ! /'
        return 1
    fi
    echo "  row:"
    grep -E '^\|' "$log" | tail -1 | sed 's/^/    /'
    tg=$(bench_tg "$log")
    if [ -z "$tg" ]; then
        echo "  !! no tg128 row in $log -- the comparator cell is absent"
        FAIL=1; return 1
    fi
    echo "  tg128 = $tg t/s  (the srv arm compares predicted_per_second against this)"
    return 0
}

srv_arm() { # $1 tag, $2 model
    local tag=$1 m=$2 log resp rc
    log="$OUT/h458_srv_${tag}.${REV}.log"
    resp="$OUT/h458_srv_${tag}.resp.${REV}.json"
    srv_args "$m" 1
    echo "--- $tag: ONE /completion, one slot ---"
    echo "  model: $m"
    echo "  flags: llama-server ${SRV_ARGS[*]}"
    echo "  url:   $URL"
    echo "  request: n_predict=$NPRED temperature=0 top_k=1 cache_prompt=false"
    echo "  load mode: server default (the bench comparator uses -lm dio -- a named difference)"
    echo "  log:   $log"
    port_guard || return 1
    if ! srv_start "$tag" "$log" "${SRV_ARGS[@]}"; then
        FAIL=1; srv_stop; return 1
    fi
    if ! attest "$tag" "$log"; then
        srv_stop; return 1
    fi
    "$PY" -I "$HTTP_PY" complete "$URL" "$resp" "$PROMPT" "$NPRED" 0.0
    rc=$?
    if [ $rc -ne 0 ]; then
        echo "  !! $tag request failed (rc=$rc) -- recorded failure, not a pass"
        echo "  -- server log tail --"
        tail -12 "$log" | sed 's/^/  ! /'
        FAIL=1
    else
        compare_bench "$tag" "$resp"
    fi
    srv_stop
    echo "  server slots: $(health_line "$log")"
    echo "  server-side eval lines:"
    grep -E 'eval time' "$log" | tail -3 | sed 's/^/    /'
    return $rc
}

conc_arm() { # $1 tag, $2 model, $3 np
    local tag=$1 m=$2 np=$3 log dir rc
    log="$OUT/h458_srv_${tag}.${REV}.log"
    dir="$OUT/h458_${tag}_conc.${REV}"
    srv_args "$m" "$np"
    echo "--- $tag: $np concurrent requests, $np slots ---"
    echo "  model: $m"
    echo "  flags: llama-server ${SRV_ARGS[*]}"
    echo "  url:   $URL"
    echo "  request: $np x /completion n_predict=$NCONC temperature=0 top_k=1 cache_prompt=false"
    echo "  context: -c 512 / -np $np = $((512 / np)) tokens per slot; $NCONC + prompt fits"
    echo "  log:   $log"
    echo "  responses: $dir/conc_<i>.json + conc_meta.json"
    case "$tag" in
        np124_27)
            echo "  !! EXTRA 27B LOAD -- the plan's 2 x 27B budget is bench27 +"
            echo "     srv27; this is a third 27B process. Run it only if np124 (1B)"
            echo "     fit and a load is spare, and record it as such."
            ;;
    esac
    port_guard || return 1
    if ! srv_start "$tag" "$log" "${SRV_ARGS[@]}"; then
        FAIL=1; srv_stop; return 1
    fi
    if ! attest "$tag" "$log"; then
        srv_stop; return 1
    fi
    echo "  $(health_line "$log")"
    "$PY" -I "$HTTP_PY" conc-run "$URL" "$dir" "$np" "$NCONC" 0.0 "$PROMPT"
    rc=$?
    if [ $rc -ne 0 ]; then
        echo "  !! $tag concurrency wave incomplete (rc=$rc)"
        echo "  -- allocation / context failure lines --"
        grep -nE 'exceeds the available context size|failed to allocate|out of memory|alloc/map failed|GGML_ASSERT|error' \
            "$log" | tail -8 | sed 's/^/  ! /'
        FAIL=1
    fi
    srv_stop
    echo "  server slots: $(health_line "$log")"
    echo "  server-side eval lines:"
    grep -E 'eval time' "$log" | tail -6 | sed 's/^/    /'
    return $rc
}

# ---- the h458 cheap phase: the three 1B arms, one container -----------------
# Order is load-bearing: srv1b's item-1 gate reads the bench1b log from THIS
# container, so bench1b must run first. Each arm starts and stops its own
# server; a failure in one arm does not skip the next (every arm attests and
# records its own failure, and FAIL accumulates).
phase1_arm() {
    local rb rs rn
    echo "--- phase1: bench1b -> srv1b -> np124 in one container (items 1 and 2) ---"
    echo "  1B only; no 27B load in this phase"
    bench_arm bench1b "$M1"; rb=$?
    srv_arm   srv1b   "$M1"; rs=$?
    conc_arm  np124   "$M1" 4; rn=$?
    echo "--- phase1 summary: bench1b=$rb srv1b=$rs np124=$rn FAIL=$FAIL ---"
    return $FAIL
}

# ---- card-free selftest ----------------------------------------------------
_selftest() {
    local tmp fails=0

    tmp=$(mktemp -d "${TMPDIR:-/tmp}/h458_selftest.XXXXXX") || {
        echo "h458 --selftest: mktemp failed" >&2; return 2; }
    mkdir -p "$tmp/conc" "$tmp/conc_bad"

    cat > "$tmp/good.json" <<'JSON'
{"content":" Paris. The city is known for its museums.","stop":true,"id_slot":0,
 "tokens_predicted":128,"tokens_evaluated":13,
 "timings":{"prompt_n":13,"prompt_ms":12.5,"prompt_per_token_ms":0.9615384615384616,
            "prompt_per_second":1040.0,"predicted_n":128,"predicted_ms":1003.9,
            "predicted_per_token_ms":7.84296875,"predicted_per_second":127.503}}
JSON
    printf '{"content":"x","stop":true,"id_slot":0}\n' > "$tmp/no_timings.json"
    printf '{"content":"x","stop":true,"id_slot":0,"timings":{}}\n' > "$tmp/empty_timings.json"
    printf 'not json at all\n' > "$tmp/not_json.txt"

    # planted llama-bench rows, both column sets this deck has used. The t/s
    # cell must come out of the rightmost numeric cell, never the test name.
    cat > "$tmp/bench_cols11.log" <<'LOG'
| model                          |       size |     params | backend    | ngl |          nkvo |         lm |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ------------: | ---------: | --------------: | -------------------: |
| llama 1B Q4_K - Medium         | 762.81 MiB |     1.24 B | GAUDI      |  99 |             1 |        dio |           tg128 |        111.02 ± 0.53 |
LOG
    cat > "$tmp/bench_cols9.log" <<'LOG'
| model                          |       size |     params | backend    | ngl |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --------------: | -------------------: |
| llama 1B Q4_K - Medium         | 762.81 MiB |     1.24 B | GAUDI      |  99 |           tg128 |        111.02 ± 0.53 |
LOG

    # a planted 4-response wave: 4 slots, 64 tokens each, wall 2.000 s,
    # prompt_ms 10/20/30/40 -> achieved 128.00 t/s, p50 20.0, p95 40.0
    local i pm
    for i in 0 1 2 3; do
        case "$i" in 0) pm=10.0 ;; 1) pm=20.0 ;; 2) pm=30.0 ;; 3) pm=40.0 ;; esac
        printf '{"content":"x","stop":true,"id_slot":%s,"tokens_evaluated":13,"timings":{"prompt_n":13,"prompt_ms":%s,"prompt_per_token_ms":0.5,"prompt_per_second":2000.0,"predicted_n":64,"predicted_ms":480.0,"predicted_per_token_ms":7.5,"predicted_per_second":133.3}}\n' \
            "$i" "$pm" > "$tmp/conc/conc_$i.json"
        printf '{"count":4,"t0":0.0,"t1":2.0,"wall_s":2.0}\n' > "$tmp/conc/conc_meta.json"
    done
    # the bad wave: request 2 has no timings block, and its meta still exists
    for i in 0 1 3; do
        cp "$tmp/conc/conc_$i.json" "$tmp/conc_bad/conc_$i.json"
    done
    cp "$tmp/no_timings.json" "$tmp/conc_bad/conc_2.json"
    cp "$tmp/conc/conc_meta.json" "$tmp/conc_bad/conc_meta.json"

    _chk() { # exp label pattern cmd...
        local e=$1 l=$2 pat=$3; shift 3
        local out g
        out=$("$@" 2>&1); g=$?
        if [ "$g" -ne "$e" ]; then
            printf '  FAIL %-40s exit %s (want %s)\n' "$l" "$g" "$e"
            printf '%s\n' "$out" | sed 's/^/       /'
            fails=$((fails + 1)); return 0
        fi
        if [ -n "$pat" ] && ! printf '%s\n' "$out" | grep -q -- "$pat"; then
            printf '  FAIL %-40s output lacks %s\n' "$l" "$pat"
            printf '%s\n' "$out" | sed 's/^/       /'
            fails=$((fails + 1)); return 0
        fi
        printf '  OK   %-40s exit %s\n' "$l" "$g"
    }

    echo "=== h458 --selftest (planted timings JSON) ==="
    _chk 0 'good timings parse'          'predicted_per_second = 127.503' \
        "$PY" -I "$HTTP_PY" parse "$tmp/good.json"
    _chk 0 'full block is printed'       'predicted_per_token_ms = 7.84296875' \
        "$PY" -I "$HTTP_PY" parse "$tmp/good.json"
    _chk 1 'missing timings -> fail'     'no timings block' \
        "$PY" -I "$HTTP_PY" parse "$tmp/no_timings.json"
    _chk 1 'empty timings -> fail'       'timings block is empty' \
        "$PY" -I "$HTTP_PY" parse "$tmp/empty_timings.json"
    _chk 1 'non-JSON body -> fail'       'not JSON' \
        "$PY" -I "$HTTP_PY" parse "$tmp/not_json.txt"
    _chk 1 'absent file -> fail'         'absent' \
        "$PY" -I "$HTTP_PY" parse "$tmp/does_not_exist.json"
    _chk 0 'stat predicted_per_second'   '^127.503$' \
        "$PY" -I "$HTTP_PY" stat "$tmp/good.json" predicted_per_second
    _chk 1 'stat of an absent key'       'no predicted_per_second' \
        "$PY" -I "$HTTP_PY" stat "$tmp/no_timings.json" predicted_per_second
    _chk 0 'bench tg128 (nkvo/lm columns)' '^111.02$' \
        bench_tg "$tmp/bench_cols11.log"
    _chk 0 'bench tg128 (legacy columns)'  '^111.02$' \
        bench_tg "$tmp/bench_cols9.log"
    _chk 0 'concurrency achieved t/s'    'achieved: 128.00 output t/s' \
        "$PY" -I "$HTTP_PY" summ "$tmp/conc" 4 4
    _chk 0 'concurrency p50/p95'         'p50=20.0 ms p95=40.0 ms' \
        "$PY" -I "$HTTP_PY" summ "$tmp/conc" 4 4
    _chk 0 'concurrency slot count'      'slots served: 4 distinct (0,1,2,3) of 4' \
        "$PY" -I "$HTTP_PY" summ "$tmp/conc" 4 4
    _chk 1 'partial wave -> fail'        '1/4 requests failed' \
        "$PY" -I "$HTTP_PY" summ "$tmp/conc_bad" 4 4

    rm -rf "$tmp"
    if [ "$fails" -ne 0 ]; then
        echo "h458 --selftest: FAIL ($fails case(s)) -- the timings guard is not live"
        return 1
    fi
    echo "h458 --selftest: PASS (good parses; absent/empty/non-JSON void the cell; the wave aggregates)"
    return 0
}

# ---- dispatch --------------------------------------------------------------
case "${1:-}" in
    --selftest) _selftest; exit $? ;;
    --help|-h)  usage; exit 0 ;;
    "")         usage; exit 2 ;;
esac

cd /mnt/build_gaudi || exit 1
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
mkdir -p "$OUT"

echo "=== h458 rev=$REV host=$(hostname) arm=$1 ==="
echo "  models: 1B=$M1  27B=$M27"
echo "  prompt: '$PROMPT'"
echo "  server url: $URL  conc n_predict=$NCONC"

case "$1" in
    bench1b)  bench_arm bench1b "$M1" ;;
    bench27)  bench_arm bench27 "$M27" ;;
    srv1b)    srv_arm   srv1b   "$M1" ;;
    srv27)    srv_arm   srv27   "$M27" ;;
    np124)    conc_arm  np124   "$M1" 4 ;;
    np124_27) conc_arm  np124_27 "$M27" 4 ;;
    phase1)   phase1_arm ;;
    *)
        echo "usage: $0 bench1b|bench27|srv1b|srv27|np124|np124_27|phase1|--selftest" >&2
        exit 2
        ;;
esac

echo "=== h458 arm=$1 exit FAIL=$FAIL ==="
exit $FAIL
