#!/bin/bash
# h540_probe.sh -- the guarded MTP cell (runs INSIDE the device container).
#
# WHAT THIS SETTLES (h540, plan h540-mtp-cell-handover.md)
#   Does a 27B `llama-server --spec-type draft-mtp` cell produce a token-level
#   result -- or wedge the device once, with the first fault line recorded?
#   MTP is expressible and server-only (h501). The 27B GGUF carries the draft
#   head; the expected CPU islands per draft pass are CONCAT dim0 + SIGMOID.
#
# ORDER (non-negotiable, the guard comes first)
#   pre  : hlthunk open + hw_ip property read (gaudi-bringup smoke) BEFORE the
#          cell -- the "harmless read" half of the health check.
#   lut  : LUT gate on the mounted tree + the runtime `TPC function LUT arena`
#          line from a 1B verbose load (h525: a fresh --output tree faults
#          without it). NO 27B load happens unless this prints.
#   mtp  : ONE llama-server --spec-type draft-mtp request (27B load #1).
#   plain: the same ONE request without --spec-type (27B load #2; the guard
#          runs it only when the MTP arm returned tokens and the card is clean).
#   post : the same smoke again after the cell.
#
# SUBMIT CAP (no backend knob exists; the cap is structural)
#   one HTTP request, prompt = 5 tokens, n_predict = 8, draft n_max = 3
#   (default), --parallel 1. A server that is still up at the request timeout
#   is killed by this script; the one-shot run is hard-capped by the guard.
#
# FAULTS ARE EVIDENCE: this script records the verbatim line and exits non-zero.
# It never retries inside a container.
#
# Usage (inside the device container, cwd /mnt/build_gaudi):
#   ./h540_probe.sh pre | lut | mtp | plain | post | all
set -u

[ -d /mnt/build_gaudi ] || { echo "h540: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1

M27=models/Qwen3.8-27B-q4.gguf
MQ0=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
PORT=8099
NPREDICT=8
PROMPT="The capital of France is"

FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|Device or resource busy|no usable device \(fd=-1\)|hlthunk_device_memory_alloc failed|op not supported'

utc() { date -u '+%Y-%m-%d %H:%M:%S'; }

attest() { # $1 = log
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || {
        echo "  !! NO DEVICE ATTESTATION -- not a Gaudi2 run ($1)" >&2; return 1; }
    if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
        echo "  !! MOCK LAUNCHER -- nothing was computed ($1)" >&2; return 1
    fi
    grep -m1 '\[gaudi-device\] hlthunk launcher: card' "$1" | sed 's/^/  /'
    return 0
}

fault_gate() { # $1 = log  -> 3 on a device fault (verbatim first line)
    if grep -Eq "$FAULT_RE" "$1"; then
        echo "  RESULT: DEVICE FAULT (first divergence, verbatim):"
        grep -nE "$FAULT_RE" "$1" | head -3 | sed 's/^/    /'
        return 3
    fi
    return 0
}

# ------------------------------------------------------------- LUT gate ---
lut_files() {
    local a=/mnt/build_gaudi/kernels/tpc_func_lut.bin b=/mnt/build_gaudi/kernels/tpc_func_lut32.bin
    echo "  LUT: $(ls /mnt/build_gaudi/kernels/tpc_func_lut*.bin 2>/dev/null | tr '\n' ' ')"
    if [ ! -f "$a" ] || [ ! -f "$b" ]; then
        echo "  !! LUT arena incomplete -- refusing to load a model (h525)" >&2
        return 1
    fi
    echo "  LUT: func32 $(stat -c %s "$b" 2>/dev/null || echo ?) B / func $(stat -c %s "$a" 2>/dev/null || echo ?) B, rev $REV"
}

lut_proof() { # the runtime line, from a 1B verbose load (never the 27B)
    local log="$OUT/h540_lut.$REV.log" rc
    [ -f "$MQ0" ] || { echo "  !! model missing: $MQ0" >&2; return 1; }
    echo "=== h540 lut proof (1B Q4_0, verbose tiny load) rev $REV log: $log ==="
    ./llama-bench -v -m "$MQ0" -p 0 -n 2 -ngl 99 -nkvo 0 -r 1 -lm dio > "$log" 2>&1
    rc=$?
    attest "$log" || return 1
    fault_gate "$log" || return $?
    [ "$rc" -eq 0 ] || { echo "  !! lut proof failed (exit $rc)" >&2; tail -10 "$log" | sed 's/^/    /' >&2; return "$rc"; }
    if grep -q 'TPC function LUT arena' "$log"; then
        grep -m1 'TPC function LUT arena' "$log" | sed 's/^/  LUT RUN: /'
    elif grep -q 'no TPC function LUTs' "$log"; then
        echo "  !! runtime reports NO LUTs -- refusing the cell (h525)" >&2; return 1
    else
        echo "  !! no LUT arena line in the verbose run -- cannot prove the LUT" >&2; return 1
    fi
}

# --------------------------------------------------------- health (smoke) --
smoke_arm() { # $1 = tag (pre|post)
    local tag="$1" log="$OUT/h540_smoke_${tag}.$REV.log" rc
    echo "=== h540 health $tag (hlthunk open + hw_ip read + 4K NOP) rev $REV ==="
    ./gaudi-bringup smoke > "$log" 2>&1
    rc=$?
    echo "  end $(utc) exit $rc  log: $log"
    if [ "$rc" -ne 0 ]; then
        tail -20 "$log" | sed 's/^/    /' >&2
        echo "  !! health $tag FAILED (exit $rc)" >&2
        return "$rc"
    fi
    grep -E 'card:|\[RUNG 1 PASS\]' "$log" | sed 's/^/  /'
}

# ------------------------------------------------------------- the cell ---
server_cell() { # $1 = mtp | plain
    local type="$1"
    local log="$OUT/h540_${type}.$REV.log"
    local resp="$OUT/h540_${type}_resp.$REV.json"
    local -a args=(-m "$M27" -c 512 -ngl 99 --host 127.0.0.1 --port "$PORT" --parallel 1)
    [ "$type" = mtp ] && args+=(--spec-type draft-mtp)

    [ -f "$M27" ] || { echo "  !! model missing: $M27" >&2; return 1; }
    echo "=== h540 $type cell (27B, rev $REV) log: $log ==="
    echo "  server: ./llama-server ${args[*]}"
    echo "  request: ONE /completion, prompt=\"$PROMPT\" ($(printf '%s' "$PROMPT" | wc -w) words), n_predict=$NPREDICT, temp=0, seed=1234"
    echo "  start $(utc)"
    ./llama-server "${args[@]}" > "$log" 2>&1 &
    local spid=$!

    # poll /health (the 27B load), then one bounded request; the server is
    # serviced while this runs because it is a child, not a foreground call.
    python3 - "$PORT" "$NPREDICT" "$PROMPT" "$resp" "$type" <<'PY'
import json, sys, time, urllib.request
port, n, prompt, resp_path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
ctype = sys.argv[5]
base = f"http://127.0.0.1:{port}"
deadline = time.time() + 600
while time.time() < deadline:
    try:
        urllib.request.urlopen(base + "/health", timeout=5).read()
        break
    except Exception:
        time.sleep(2)
else:
    print("H540: health timeout (server never became ready)")
    sys.exit(3)
req = urllib.request.Request(
    base + "/completion",
    data=json.dumps({"prompt": prompt, "n_predict": n, "temperature": 0,
                     "seed": 1234, "stream": False, "cache_prompt": False}).encode(),
    headers={"Content-Type": "application/json"})
try:
    raw = urllib.request.urlopen(req, timeout=240).read()
    r = json.loads(raw)
except Exception as e:
    print(f"H540: request failed: {e!r}")
    sys.exit(4)
open(resp_path, "w", encoding="utf-8").write(json.dumps(r, indent=2))
t = r.get("timings") or {}
tail = r.get("content", "").replace("\n", "\\n")
print("H540 RESULT type=%s content=%r tokens_predicted=%s tokens_evaluated=%s "
      "predicted_n=%s predicted_ms=%s prompt_n=%s draft_n=%s draft_n_accepted=%s"
      % (ctype, tail, r.get("tokens_predicted"), r.get("tokens_evaluated"),
         t.get("predicted_n"), t.get("predicted_ms"), t.get("prompt_n"),
         r.get("draft_n"), r.get("draft_n_accepted")))
if t.get("predicted_n") and t.get("predicted_ms"):
    print("H540 TOKENS/S %.3f" % (1000.0 * t["predicted_n"] / t["predicted_ms"]))
PY
    local prc=$?

    # stop the server; the shutdown prints the speculative stats (SPC_TRC)
    kill -TERM "$spid" 2>/dev/null
    for _ in $(seq 1 30); do kill -0 "$spid" 2>/dev/null || break; sleep 1; done
    kill -KILL "$spid" 2>/dev/null
    wait "$spid" 2>/dev/null
    echo "  end $(utc) probe rc=$prc"
    echo "  LUT server: $(grep -c 'TPC function LUT arena' "$log") arena line(s)"

    attest "$log" || return 1
    fault_gate "$log" || return $?
    if [ "$prc" -ne 0 ]; then
        echo "  !! cell did not return a request result (probe rc=$prc)" >&2
        tail -20 "$log" | sed 's/^/    /' >&2
        return "$prc"
    fi
    grep -E 'H540 (RESULT|TOKENS/S)' "$log" || true
    grep -E 'spec .*statistics|#acc rate' "$log" | sed 's/^/  /' || true
    return 0
}

# ------------------------------------------------------------- dispatch ---
lut_files || exit 1
case "${1:-}" in
    pre)   smoke_arm pre ;;
    lut)   lut_proof ;;
    mtp)   server_cell mtp ;;
    plain) server_cell plain ;;
    post)  smoke_arm post ;;
    all)   # one container: pre-health -> LUT gate+proof -> MTP cell -> post-health
        echo "### h540 all (rev $REV) start $(utc)"; echo
        smoke_arm pre || { echo "### STOP: card not healthy before the cell" >&2; exit 1; }
        echo; lut_proof || { echo "### STOP: LUT not proven; no 27B load" >&2; exit 1; }
        echo; server_cell mtp || { echo "### STOP: MTP cell did not return a token result" >&2; exit 1; }
        echo; smoke_arm post || { echo "### STOP: card not healthy after the cell" >&2; exit 1; }
        echo "### h540 all end $(utc)"
        ;;
    *) echo "usage: $0 pre|lut|mtp|plain|post|all" >&2; exit 2 ;;
esac
