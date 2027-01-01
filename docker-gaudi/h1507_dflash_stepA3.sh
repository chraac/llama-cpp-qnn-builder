#!/bin/bash
# Step A3: cross-launcher-safe BATCH=1 diagnostic (non-arena re-upload + sync CS + no L10
# replay) with BATCH_CHUNKS=32 to bound per-pass SO slot allocations in non-arena mode.
# Fault-isolation / multi-context workaround measurement only — not a product default config.
set -u
cd /mnt/build_gaudi || exit 1
OUT=/mnt/run_logs/gaudi/h1507_stepA3
mkdir -p "$OUT" || exit 1
PORT=53883
CLEAR=()
while IFS="=" read -r k _; do
    case "$k" in GGML_GAUDI_*|GAUDI_*) CLEAR+=(-u "$k") ;; esac
done < <(env)
ENV=("${CLEAR[@]}" LD_LIBRARY_PATH=/mnt/build_gaudi:/usr/local/lib GGML_GAUDI_LAUNCH=hlthunk \
     GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_REQUIRE_DEVICE=1 \
     GGML_GAUDI_REQUIRE_LUTS=1 GGML_GAUDI_BATCH=1 GGML_GAUDI_IMG_ARENA=0 \
     GGML_GAUDI_RESTAGE_SKIP=0 GGML_GAUDI_CROSS_GRAPH=0 GGML_GAUDI_PASS_CACHE=0 \
     GGML_GAUDI_BATCH_CHUNKS=32 GGML_GAUDI_ATTN_PREFILL=1 GGML_GAUDI_Q8_KXN=0)
chmod +x ./gaudi-bringup ./llama-server 2>/dev/null || true
smoke_ok=0
for i in $(seq 1 12); do
    s_rc=0
    timeout 30 env "${ENV[@]}" ./gaudi-bringup smoke > "$OUT/smoke.log" 2>&1 || s_rc=$?
    if [ "$s_rc" = 0 ] && grep -aq "smoke OK" "$OUT/smoke.log" && grep -aq "card: HL225" "$OUT/smoke.log"; then
        smoke_ok=1; echo "PREFLIGHT smoke OK attempt $i"; break
    fi
    echo "preflight attempt $i rc=$s_rc"; sleep 5
done
if [ "$smoke_ok" != 1 ]; then
    echo "STEPA3_DFLASH verdict=FAIL preflight" | tee "$OUT/summary.txt"
    exit 2
fi

SPID=""
TEARDOWN_HOLD=0
teardown() {
    local pid="$SPID" w=0
    [ -z "$pid" ] && return 0
    if ! kill -0 "$pid" 2>/dev/null; then
        wait "$pid" 2>/dev/null || true
        echo "TEARDOWN: pid=$pid already gone"
        SPID=""; return 0
    fi
    echo "TEARDOWN: SIGTERM pid=$pid"
    kill -TERM "$pid" 2>/dev/null || true
    while kill -0 "$pid" 2>/dev/null && [ "$w" -lt 120 ]; do sleep 1; w=$((w+1)); done
    if kill -0 "$pid" 2>/dev/null; then
        echo "STOP_TEARING_DOWN_TIMEOUT pid=$pid (no SIGKILL)"
        TEARDOWN_HOLD=1
        exit 99
    fi
    local r=0
    wait "$pid" 2>/dev/null || r=$?
    echo "TEARDOWN: reaped pid=$pid rc=$r after ${w}s"
    SPID=""
}
cleanup_trap() {
    local r=$?
    trap - EXIT INT TERM
    if [ -n "${SPID:-}" ] && [ "${TEARDOWN_HOLD:-0}" != "1" ]; then
        teardown || true
    fi
    exit "$r"
}
trap cleanup_trap EXIT
trap "exit 130" INT
trap "exit 143" TERM

ARGS=(-m models/Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf
      -md models/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf
      --spec-type draft-dflash2 --spec-draft-n-max 15 --spec-draft-n-min 0 --spec-draft-p-min 0
      -ngl 99 -ngld 99 -c 2048 -lm dio -fa on --metrics --parallel 1
      --host 127.0.0.1 --port "$PORT"
      -otd "selector_(predecessor|successor)\.weight=CPU")
SLOG="$OUT/spec_server.log"
env "${ENV[@]}" ./llama-server "${ARGS[@]}" > "$SLOG" 2>&1 &
SPID=$!
echo "STEPA3_PID=$SPID"

health=0
for i in $(seq 1 180); do
    if ! kill -0 "$SPID" 2>/dev/null; then
        echo "SERVER_EXITED_EARLY during load — NOT retrying"
        tail -n 25 "$SLOG"
        echo "STEPA3_DFLASH verdict=FAIL reason=SERVER_EXITED_EARLY_LOAD" | tee "$OUT/summary.txt"
        SPID=""
        exit 4
    fi
    if python3 -c "import urllib.request; urllib.request.urlopen(\"http://127.0.0.1:$PORT/health\", timeout=5).read()" >/dev/null 2>&1; then
        health=1; echo "HEALTH OK after $((i*5))s"; break
    fi
    sleep 5
done
if [ "$health" != 1 ]; then
    echo "STEPA3_DFLASH verdict=FAIL reason=HEALTH_TIMEOUT" | tee "$OUT/summary.txt"
    exit 5
fi

python3 - "$PORT" "$OUT" > "$OUT/runner_stdout.txt" 2>&1 <<'PYEOF'
import json, os, sys, urllib.request
port, out = sys.argv[1], sys.argv[2]
base = "http://127.0.0.1:" + port
def get(u, timeout=30):
    with urllib.request.urlopen(base + u, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")
open(os.path.join(out, "metrics_before.txt"), "w").write(get("/metrics"))
prompts = [
    "What is the capital of France? Give a short answer.",
    "Write one sentence about the sea.",
    "What is 2+3? Answer with just the number and one short sentence.",
    "Name three primary colors in a single short sentence.",
]
summary = []
ok_count = 0
for idx, p in enumerate(prompts):
    body = json.dumps({"messages": [{"role": "user", "content": p}], "temperature": 0, "max_tokens": 16, "stream": False}).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            raw = r.read().decode("utf-8", "replace")
    except Exception as e:
        open(os.path.join(out, "req%d_error.txt" % idx), "w").write(repr(e))
        print("REQ%d_EXCEPTION %r" % (idx, e), flush=True)
        continue
    open(os.path.join(out, "req%d_response.json" % idx), "w").write(raw)
    d = json.loads(raw)
    msg = (d.get("choices") or [{}])[0].get("message") or {}
    txt = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
    tm = d.get("timings") or {}
    dn = tm.get("draft_n") or 0; da = tm.get("draft_n_accepted") or 0
    tps = tm.get("predicted_per_second") or 0.0
    print("REQ%d ok len=%d draft_n=%s draft_n_accepted=%s tps=%.4f predicted_n=%s txt=%r" % (idx, len(txt), dn, da, tps, tm.get("predicted_n"), txt[:70]), flush=True)
    if len(txt) > 0 and dn > 0 and da > 0:
        ok_count += 1
        summary.append((len(txt), dn, da, tps))
open(os.path.join(out, "metrics_after.txt"), "w").write(get("/metrics"))
tot_txt = sum(s[0] for s in summary)
tot_dn = sum(s[1] for s in summary)
tot_da = sum(s[2] for s in summary)
mean_tps = sum(s[3] for s in summary) / len(summary) if summary else 0.0
res = "reqs_ok=%d txt_chars=%d draft_n=%d draft_n_accepted=%d acc_rate=%.4f mean_tps=%.4f" % (ok_count, tot_txt, tot_dn, tot_da, (tot_da / tot_dn if tot_dn else 0.0), mean_tps)
open(os.path.join(out, "runner_result.txt"), "w").write(res + "\n")
print("RUNNER_RESULT " + res, flush=True)
sys.exit(0 if ok_count == len(prompts) else 20)
PYEOF
rrc=$?
cat "$OUT/runner_stdout.txt"
echo "RUNNER_RC=$rrc"
tdr=0
teardown || tdr=$?
echo "TEARDOWN_RC=$tdr"

attest=$(grep -ac "hlthunk launcher: card \"HL225\"" "$SLOG" 2>/dev/null || true)
mock=$(grep -ac "MOCK launcher" "$SLOG" 2>/dev/null || true)
kline=$(grep "^\[gaudi-knobs\]" "$SLOG" | tail -n 1)
kc=$(printf '%s' "$kline" | grep -oE "GGML_GAUDI_(BATCH=1|IMG_ARENA=0|RESTAGE_SKIP=0|CROSS_GRAPH=0|PASS_CACHE=0|BATCH_CHUNKS=32)( |\)|$)" | wc -l)
grep -E "draft acceptance" "$SLOG" | tail -n 6 || true
rline=$(cat "$OUT/runner_result.txt" 2>/dev/null || echo "missing")
verdict=FAIL
if [ "$rrc" = 0 ] && [ "$tdr" = 0 ] && [ "$attest" -ge 1 ] && [ "$mock" = 0 ] && [ "$kc" -eq 6 ]; then
    verdict=PASS
fi
echo "STEPA3_DFLASH verdict=$verdict rrc=$rrc tdr=$tdr attest=$attest mock=$mock env_knobs_hit=$kc/6 $rline" | tee "$OUT/summary.txt"
[ "$verdict" = PASS ] && exit 0
exit 1
