#!/bin/bash
# h427 -- price MTP/NextN on the 27B (llama-server, --spec-type draft-mtp).
#
# The round's whole card budget is THREE 27B loads, run in ONE container in one
# sequence (same build, same container for both orders):
#   load 1  MTP + GGML_GAUDI_Q8_TRACE : the graph evidence (one traced request)
#   load 2  plain                     : 2 x n=128, the plain wall
#   load 3  MTP  (-v)                 : 2 x n=128, acceptance + the clean wall
# The sequence is M -> P -> M, so plain->MTP and MTP->plain both occur inside
# the container. Pricing is the server's own /completion
# timings.predicted_per_second -- never a client stopwatch.
#
# Arms: wall | graph | plain | plain2 | mtp | mtp2 | acc
set -u
cd /mnt/build_gaudi || exit 1
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT"
PORT=8097
URL="http://127.0.0.1:$PORT"
M27=models/Qwen3.8-27B-q4.gguf
PROMPT='The capital of France is Paris. The city is known for'
NPRED=128        # the acceptance/wall request length (plan item 1/2)
NTRACE=32        # the traced request length (graph evidence only)
DRAFT_MAX=3      # --spec-draft-n-max default per common/common.h:331

export GGML_GAUDI_LAUNCH="${GGML_GAUDI_LAUNCH:-hlthunk}"
export GGML_GAUDI_KERNEL_PATH="${GGML_GAUDI_KERNEL_PATH:-/mnt/build_gaudi/kernels}"
export LD_LIBRARY_PATH="/mnt/build_gaudi:${LD_LIBRARY_PATH:-}"

# ---- helpers -------------------------------------------------------------
cat > /tmp/h427_http.py <<'PY'
import sys, json, hashlib, urllib.request

def health(url):
    try:
        with urllib.request.urlopen(url + "/health", timeout=5) as r:
            d = json.loads(r.read().decode() or "{}")
        return r.status == 200 and d.get("status") == "ok"
    except Exception:
        return False

def complete(url, out, prompt, n, temp):
    body = json.dumps({
        "prompt":          prompt,
        "n_predict":       n,
        "temperature":     temp,
        "top_k":           1,
        "top_p":           1.0,
        "min_p":           0.0,
        "repeat_penalty":  1.0,
        "cache_prompt":    False,
        "stream":          False,
    }).encode("utf-8")
    req = urllib.request.Request(url + "/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        raw = r.read()
    with open(out, "wb") as f:
        f.write(raw)
    d = json.loads(raw)
    t = d.get("timings", {})
    txt = d.get("content", "")
    print("resp: n_pred={} n_prompt={} tg_s={:.3f} tg_ms={:.1f} tg_ms_per_tok={:.3f} "
          "pp_s={:.3f} draft_n={} draft_acc={} txt_sha={}".format(
              t.get("predicted_n"), t.get("prompt_n"),
              float(t.get("predicted_per_second") or 0.0),
              float(t.get("predicted_ms") or 0.0),
              float(t.get("predicted_per_token_ms") or 0.0),
              float(t.get("prompt_per_second") or 0.0),
              t.get("draft_n", "-"), t.get("draft_n_accepted", "-"),
              hashlib.sha256(txt.encode()).hexdigest()[:16]))
    return 0

if sys.argv[1] == "health":
    sys.exit(0 if health(sys.argv[2]) else 1)
if sys.argv[1] == "complete":
    sys.exit(complete(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), float(sys.argv[6])))
sys.exit(2)
PY

# per-graph node census: a graph_compute block that contains an mtp_* node is
# the draft (MTP) context's graph. Prints its size and the unique nodes that
# reached the Gaudi backend (CPU-placed nodes do not appear in this trace).
cat > /tmp/h427_graph.awk <<'AWK'
/graph_compute: [0-9]+ node\(s\)/ { blk++; cnt[blk]=0; has[blk]=0; next }
/graph_compute: node [0-9]+ / {
    cnt[blk]++
    name=$5; op=$6; gsub(/[()]/, "", op)
    if (name ~ /^mtp_/) has[blk]=1
    keys[blk SUBSEP (name " (" op ")")]=1
    next
}
END {
    nd=0; total=0
    for (b=1; b<=blk; b++) if (has[b]) { nd++; total+=cnt[b] }
    printf("draft graph_compute calls: %d of %d; nodes in them (gaudi-placed): %d\n", nd, blk, total)
    for (k in keys) {
        split(k, a, SUBSEP)
        if (has[a[1]]) uniq[a[2]]=1
    }
    n=0
    for (u in uniq) { print "  node " u; n++ }
    printf("unique draft-graph nodes on gaudi: %d\n", n)
}
AWK

SRV_PID=''
SRV_LOG=''
FAIL=0

srv_args() { # $1 = 0 plain | 1 mtp ; fills ARGS
    # -nkvo is the common BOOL flag (bare; a following "1" is a stray positional
    # -> "invalid argument: 1"). It equals llama-bench's "-nkvo 1": KV offload
    # disabled, the shipped 27B regime. (llama-bench has its own value-taking
    # -nkvo, which is why the bench scripts spell it "-nkvo 1".)
    ARGS=(-m "$M27" -c 512 -ngl 99 -nkvo --host 127.0.0.1 --port "$PORT" -np 1 -v)
    if [ "$1" = 1 ]; then
        ARGS+=(--spec-type draft-mtp --spec-draft-n-max "$DRAFT_MAX")
    fi
}

srv_start() { # $1 tag, $2 log, rest = server args
    SRV_TAG=$1; SRV_LOG=$2; shift 2
    echo "--- start $SRV_TAG (log $SRV_LOG) ---"
    ./llama-server "$@" > "$SRV_LOG" 2>&1 &
    SRV_PID=$!
    local i
    for i in $(seq 1 900); do
        if ! kill -0 "$SRV_PID" 2>/dev/null; then
            echo "  !! $SRV_TAG exited during load"
            grep -E "error|failed|GGML_ASSERT|abort" "$SRV_LOG" | tail -8 | sed 's/^/  ! /'
            SRV_PID=''
            return 1
        fi
        if python3 /tmp/h427_http.py health "$URL" 2>/dev/null; then
            echo "  $SRV_TAG ready after ${i}s"
            return 0
        fi
        sleep 1
    done
    echo "  !! $SRV_TAG not ready in 900 s"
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

attest() { # $1 tag, $2 log
    if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$2"; then
        echo "  !! $1 NOT ATTESTED (no 'hlthunk launcher: card')"
        FAIL=1; return 1
    fi
    if grep -q '\[gaudi-device\] MOCK launcher' "$2"; then
        echo "  !! $1 MOCK launcher -- run void"
        FAIL=1; return 1
    fi
    echo "  $1 ATTESTED: $(grep -m1 '\[gaudi-device\] hlthunk launcher: card' "$2" | sed 's/^.*\[gaudi-device\]/[gaudi-device]/')"
    return 0
}

req() { # $1 tag, $2 n
    echo "--- request $1 (n=$2) ---"
    python3 /tmp/h427_http.py complete "$URL" "$OUT/h427_${1}.resp.${REV}.json" "$PROMPT" "$2" 0.0
    local rc=$?
    [ $rc -ne 0 ] && { echo "  !! $1 request failed (rc=$rc)"; FAIL=1; }
    return $rc
}

acc_report() { # $1 log
    echo "--- spec acceptance (cumulative; last line covers all requests) ---"
    grep "statistics.*draft-mtp" "$1" | tail -1 | sed 's/^/  /'
    grep "draft acceptance =" "$1" | tail -1 | sed 's/^/  /'
    grep "acc per pos" "$1" | tail -1 | sed 's/^/  /'
    grep -m1 "creating MTP draft context" "$1" | sed 's/^/  /'
}

graph_report() { # $1 log
    echo "--- graph evidence (GGML_GAUDI_Q8_TRACE) ---"
    echo "  'op not supported' lines: $(grep -c 'op not supported' "$1")"
    grep "op not supported" "$1" | head -5 | sed 's/^/  ! /'
    grep -m1 "creating MTP draft context" "$1" | sed 's/^/  /'
    awk -f /tmp/h427_graph.awk "$1" | sort | sed 's/^/  /'
}

arm_graph() {
    # the backend node trace (ggml-gaudi: graph_compute: node ...). env_on()
    # treats any non-empty value as ON, so every other arm must UNSET it.
    export GGML_GAUDI_Q8_TRACE=1
    srv_args 1
    if ! srv_start mtp_trace "$OUT/h427_srv_mtp_trace.${REV}.log" "${ARGS[@]}"; then
        echo "!! MTP server failed to start -- lane CLOSES at item 0"
        grep -E "failed to create MTP context|error" "$OUT/h427_srv_mtp_trace.${REV}.log" | tail -5 | sed 's/^/!! /'
        FAIL=1; srv_stop; return 1
    fi
    attest mtp_trace "$SRV_LOG"
    req trace_n$NTRACE $NTRACE || true
    srv_stop
    if ! grep -q "graph_compute: node" "$SRV_LOG"; then
        echo "!! TRACE MISSING: no 'graph_compute: node' lines -- graph evidence is absent"
        FAIL=1
    fi
    graph_report "$SRV_LOG"
    acc_report  "$SRV_LOG"
    unset GGML_GAUDI_Q8_TRACE
}

arm_plain() {
    unset GGML_GAUDI_Q8_TRACE
    srv_args 0
    if ! srv_start plain "$OUT/h427_srv_plain.${REV}.log" "${ARGS[@]}"; then
        echo "!! plain server failed to start"; FAIL=1; srv_stop; return 1
    fi
    attest plain "$SRV_LOG"
    req plain_a $NPRED || true
    req plain_b $NPRED || true
    srv_stop
}

arm_mtp() {
    unset GGML_GAUDI_Q8_TRACE
    srv_args 1
    if ! srv_start mtp "$OUT/h427_srv_mtp.${REV}.log" "${ARGS[@]}"; then
        echo "!! MTP server failed to start -- lane CLOSES at item 0"
        grep -E "failed to create MTP context|error" "$OUT/h427_srv_mtp.${REV}.log" | tail -5 | sed 's/^/!! /'
        FAIL=1; srv_stop; return 1
    fi
    attest mtp "$SRV_LOG"
    req mtp_a $NPRED || true
    req mtp_b $NPRED || true
    srv_stop
    acc_report "$SRV_LOG"
}

echo "=== h427 rev=$REV host=$(hostname) arm=${1:-} ==="
echo "prompt: '$PROMPT'  n=$NPRED  draft_max=$DRAFT_MAX  model=$M27"

case "${1:-}" in
    graph)  arm_graph ;;
    plain|plain2) arm_plain ;;
    mtp|mtp2|acc) arm_mtp ;;
    wall)
        echo "=== sequence M(trace) -> P -> M ==="
        arm_graph
        arm_plain
        arm_mtp
        echo "=== sequence done, FAIL=$FAIL ==="
        ;;
    *)
        echo "usage: $0 wall|graph|plain|plain2|mtp|mtp2|acc" >&2
        exit 2
        ;;
esac

echo "=== h427 arm=${1:-} exit FAIL=$FAIL ==="
exit $FAIL
