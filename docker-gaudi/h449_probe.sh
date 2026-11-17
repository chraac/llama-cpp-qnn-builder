#!/bin/bash
# h449 -- the server path: the deck's first serving numbers (card slot 5).
#
# WHY THIS DRIVER EXISTS
#   Every other number in the deck is one llama-bench process, one request. The
#   deployment path is llama-server: a request loop, continuous batching across
#   slots, per-request KV. The 768 MiB allocation rounding says concurrency is
#   the interesting axis. This takes the single-stream cell, the concurrency
#   table, and the attribution.
#
# IDENTITY
#   dev b4baab5fc; tree build_gaudi_h445 (llama-server + libllama-server-impl.so
#   built at the tip); card chraac@192.168.1.115.
#
# ARMS
#   serve1b   1B Q4_K_M, -np 1, one /completion (-n 128, temp 0)
#   conc1b    1B Q4_K_M, -np 4, four concurrent /completion (-n 128 each)
#   serve27   27B Q4_0, -np 1, one /completion (-n 128, temp 0, -c 512)
#
# -nkvo is a BARE flag on llama-server (a numeric value is "invalid argument").
# A MOCK line or a missing [gaudi-device] attestation voids a run.
# Usage: ./h449_probe.sh serve1b|conc1b|serve27
set -u
cd /mnt/build_gaudi || exit 1
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT"
M27=models/Qwen3.8-27B-q4.gguf
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
PORT=${H449_PORT:-8089}
URL="http://127.0.0.1:$PORT"
PID=''

cat > /tmp/h449_http.py <<'PY'
import sys, json, urllib.request, hashlib, threading, time
def health(url):
    try:
        with urllib.request.urlopen(url + "/health", timeout=5) as r:
            return r.status == 200 and json.loads(r.read().decode() or "{}").get("status") == "ok"
    except Exception:
        return False
def one(url, prompt, n):
    body = json.dumps({"prompt": prompt, "n_predict": n, "temperature": 0.0,
                       "top_k": 1, "top_p": 1.0, "min_p": 0.0,
                       "repeat_penalty": 1.0, "cache_prompt": False,
                       "stream": False}).encode()
    req = urllib.request.Request(url + "/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.loads(r.read().decode())
    return d.get("timings", {}), time.time() - t0, d.get("content", "")
if sys.argv[1] == "health":
    sys.exit(0 if health(sys.argv[2]) else 1)
if sys.argv[1] == "one":
    t, w, txt = one(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    print("  single: pred_n={} tg_t/s={:.3f} tg_ms/tok={:.3f} pp_t/s={:.3f} wall_s={:.2f} txt={}".format(
        t.get("predicted_n"), float(t.get("predicted_per_second") or 0),
        float(t.get("predicted_per_token_ms") or 0),
        float(t.get("prompt_per_second") or 0), w,
        hashlib.sha256(txt.encode()).hexdigest()[:16]))
    sys.exit(0)
if sys.argv[1] == "conc":
    nslots, npred = int(sys.argv[3]), int(sys.argv[4])
    res, lock = [], threading.Lock()
    def run(i):
        t, w, txt = one(sys.argv[2], "France %d" % i, npred)
        with lock:
            res.append((i, float(t.get("predicted_per_second") or 0),
                        float(t.get("predicted_per_token_ms") or 0), w,
                        t.get("predicted_n"), hashlib.sha256(txt.encode()).hexdigest()[:8]))
    ths = [threading.Thread(target=run, args=(i,)) for i in range(nslots)]
    t0 = time.time()
    [t.start() for t in ths]; [t.join() for t in ths]
    wall = time.time() - t0
    tot = sum(r[1] for r in res)
    print("  conc np={} slots_answered={} wall_s={:.2f} sum_tg_t/s={:.3f} aggregate={:.3f}".format(
        nslots, len(res), wall, tot, sum((r[4] or 0) for r in res) / wall))
    for r in sorted(res):
        print("    slot {}: tg_t/s={:.3f} tg_ms/tok={:.3f} wall_s={:.2f} n={} txt={}".format(*r))
PY

attest() {
  grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || {
    echo "  !! NO DEVICE ATTESTATION" >&2; return 1; }
  grep -q '\[gaudi-device\] MOCK launcher' "$1" && {
    echo "  !! MOCK LAUNCHER" >&2; return 1; }
  return 0
}

srv_start() { # $1 tag, $2 log, rest = args
  local tag=$1 log=$2; shift 2
  echo "--- start $tag -> $log ---"
  ./llama-server "$@" > "$log" 2>&1 &
  PID=$!
  local i
  for i in $(seq 1 900); do
    kill -0 "$PID" 2>/dev/null || { echo "  !! $tag exited during load"; tail -6 "$log" | sed 's/^/  ! /'; PID=''; return 1; }
    python3 /tmp/h449_http.py health "$URL" 2>/dev/null && { echo "  $tag ready after ${i}s"; return 0; }
    sleep 1
  done
  echo "  !! $tag not ready in 900 s"; return 1
}
srv_stop() {
  [ -n "$PID" ] || return 0
  kill -TERM "$PID" 2>/dev/null
  for i in $(seq 1 90); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
  kill -KILL "$PID" 2>/dev/null; wait "$PID" 2>/dev/null; PID=''
}

case "${1:-}" in
  serve1b)
    srv_start s1b "$OUT/h449_s1b.$REV.log" -m "$M1" -c 512 -ngl 99 -nkvo --host 127.0.0.1 --port "$PORT" -np 1
    attest "$OUT/h449_s1b.$REV.log" || { srv_stop; exit 1; }
    python3 /tmp/h449_http.py one "$URL" "France" 128 | tee "$OUT/h449_s1b.cell.$REV.log"
    srv_stop
    ;;
  conc1b)
    srv_start c1b "$OUT/h449_c1b.$REV.log" -m "$M1" -c 2048 -ngl 99 -nkvo --host 127.0.0.1 --port "$PORT" -np 4
    attest "$OUT/h449_c1b.$REV.log" || { srv_stop; exit 1; }
    python3 /tmp/h449_http.py conc "$URL" 4 128 | tee "$OUT/h449_c1b.cell.$REV.log"
    srv_stop
    ;;
  serve27)
    srv_start s27 "$OUT/h449_s27.$REV.log" -m "$M27" -c 512 -ngl 99 -nkvo --host 127.0.0.1 --port "$PORT" -np 1
    attest "$OUT/h449_s27.$REV.log" || { srv_stop; exit 1; }
    python3 /tmp/h449_http.py one "$URL" "France" 128 | tee "$OUT/h449_s27.cell.$REV.log"
    srv_stop
    ;;
  *)
    echo "usage: $0 serve1b|conc1b|serve27" >&2; exit 2
    ;;
esac
