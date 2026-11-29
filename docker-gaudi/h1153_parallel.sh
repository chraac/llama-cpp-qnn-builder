#!/bin/bash
# h1153 -- multi-slot warm reuse under llama-server --parallel 2.
#
# Q: does --parallel 2 give MULTI-SLOT warm reuse (two INDEPENDENT conversations,
# each reusing its OWN turn-1 prefix on turn 2), or does each slot pay a fill?
#
# Mechanism (source, dev tree): with --parallel N set EXPLICITLY, common's
# kv_unified default is false (common.h:582) -> the KV pool is NON-unified and
# split n_ctx/N per slot (n_ctx_slot = llama_n_ctx_seq = 16640/2 = 8320 here).
# try_clear_idle_slots() returns early when !kv_unified (server-context.cpp), so
# an idle slot's LIVE KV is retained across requests. --cache-ram 0 disables the
# host prompt cache (14 GB box). A request pinned with "id_slot":N is routed to
# that slot (get_slot_by_id), and prefix reuse comes from
# slot.prompt.tokens.get_common_prefix() -- exactly h1141's slot-0 mechanism,
# now per slot. Two different prefixes (corpus byte slices) = two independent
# conversations, so neither slot can be served by the OTHER's cache.
#
# Request plan (sequential; only one in flight at a time so no queue contention):
#   s0-turn1: prefix A (~7K tok), id_slot 0, cache_prompt true, n_predict 64 (COLD on slot0)
#   s1-turn1: prefix B (~7K tok), id_slot 1, cache_prompt true, n_predict 64 (COLD on slot1)
#   s0-turn2: prefix A + gen0 + follow-up, id_slot 0, cache_prompt true      (WARM? on slot0)
#   s1-turn2: prefix B + gen1 + follow-up, id_slot 1, cache_prompt true      (WARM? on slot1)
#
# Decisive evidence per request: timings.prompt_n (tokens actually EVALUATED),
# timings.cache_n (served from the slot cache), id_slot (placement).
# FALSIFIER: a slot's turn-2 prompt_n >= 90 % of its turn-1 prompt_n -> NO reuse
# on that slot (it paid a fill). DECISION = per-slot warm status.
#
# Runs INSIDE the device container (cwd /mnt/build_gaudi). run_device.sh ships
# build_gaudi/ only, so the executed copy lives in build_gaudi/. Usage (host):
#   ./docker-gaudi/run_device.sh --host chraac@192.168.1.115 -- bash h1153_parallel.sh
set -u

[ -d /mnt/build_gaudi ] || { echo "h1153: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1

REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1153_parallel.$REV.log"
SRVLOG="$OUT/h1153_srv.$REV.log"
: > "$LOG"

M27=models/Qwen3.8-27B-q4.gguf
CORPUS=h1133_corpus.txt
PORT=8099
NC=16640
NP=2
NGEN=64

# Two INDEPENDENT prefixes from the corpus (ASCII, ~3.7 B/token): ~26K chars
# ~= ~7K tokens each, well under the 8320/slot ctx. Different offsets so the
# conversations are genuinely independent (no shared opening).
S0_START=0;    S0_LEN=26000
S1_START=30000; S1_LEN=26000

FAULT_RE='exceeds the available context size|no usable device|upload failed|spilling|segmentation|double free|abort|terminate called|out of memory|OOM|CUDA error'
stamp() { echo "host: load $(awk '{print $1}' /proc/loadavg)  $(grep MemAvailable /proc/meminfo)"; }
say()   { echo "$@" | tee -a "$LOG"; }

# --- the HTTP/JSON helper (python3 is in the image; wget, not curl) ----------
PY=/tmp/h1153_util.py
cat > "$PY" <<'PYEOF'
import json, sys

def mkprefix(corpus, start, n, out):
    text = open(corpus, encoding="utf-8").read()
    s = int(start); n = int(n)
    with open(out, "w", encoding="utf-8") as f:
        f.write(text[s:s+n])

def mkbody(textfile, n_predict, cache, id_slot, out):
    text = open(textfile, encoding="utf-8").read()
    body = {"prompt": text, "n_predict": int(n_predict), "temperature": 0,
            "cache_prompt": (cache == "true"), "id_slot": int(id_slot), "stream": False}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(body, f)

def mktokreq(textfile, out):
    text = open(textfile, encoding="utf-8").read()
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"content": text, "add_special": True}, f)

def mktext2(pfile, respfile, followfile, out):
    p = open(pfile, encoding="utf-8").read()
    d = json.load(open(respfile, encoding="utf-8"))
    gen = d.get("content") or ""
    follow = open(followfile, encoding="utf-8").read()
    with open(out, "w", encoding="utf-8") as f:
        f.write(p + gen + follow)

def parse(respfile):
    try:
        d = json.load(open(respfile, encoding="utf-8"))
        t = d.get("timings") or {}
        print("%d %d %d %.4f %d %.4f %.4f" % (
            int(d.get("id_slot", -1)),
            int(t.get("cache_n", -1)), int(t.get("prompt_n", -1)),
            float(t.get("prompt_ms", 0.0)), int(t.get("predicted_n", -1)),
            float(t.get("predicted_ms", 0.0)), float(t.get("predicted_per_second", 0.0))))
    except Exception:
        print("NA NA NA NA NA NA NA")

def tokcount(tokfile):
    try:
        toks = json.load(open(tokfile, encoding="utf-8"))["tokens"]
        print(len(toks))
    except Exception:
        print("NA")

cmd = sys.argv[1]
if   cmd == "mkprefix": mkprefix(*sys.argv[2:6])
elif cmd == "mkbody":   mkbody(*sys.argv[2:7])
elif cmd == "mktokreq": mktokreq(*sys.argv[2:4])
elif cmd == "mktext2":  mktext2(*sys.argv[2:6])
elif cmd == "parse":    parse(sys.argv[2])
elif cmd == "tokcount": tokcount(sys.argv[2])
PYEOF

say "== h1153 multi-slot warm reuse (--parallel $NP)  rev=$REV  ONE process, ONE 27B load =="
say "  $(stamp)"
[ -f "$M27" ]    || { say "!! missing model $M27"; exit 1; }
[ -f "$CORPUS" ] || { say "!! missing corpus $CORPUS"; exit 1; }
command -v wget    >/dev/null 2>&1 || { say "!! no wget in image"; exit 1; }
command -v python3 >/dev/null 2>&1 || { say "!! no python3 in image"; exit 1; }

# --- item 0: the two independent prefixes + the shared follow-up -----------
P0=/tmp/h1153_s0p1.txt; P1=/tmp/h1153_s1p1.txt
python3 "$PY" mkprefix "$CORPUS" "$S0_START" "$S0_LEN" "$P0"
python3 "$PY" mkprefix "$CORPUS" "$S1_START" "$S1_LEN" "$P1"
FOLLOW=/tmp/h1153_follow.txt
cat > "$FOLLOW" <<'EOF'
Follow-up question: considering everything above, which single next step would you recommend first, and why? Answer in two short paragraphs, and keep it concise.
EOF
say "  slot0 prefix: offset=$S0_START chars=$S0_LEN -> $P0 bytes=$(wc -c < "$P0")"
say "  slot1 prefix: offset=$S1_START chars=$S1_LEN -> $P1 bytes=$(wc -c < "$P1")"
say "  follow-up: $FOLLOW bytes=$(wc -c < "$FOLLOW")"

# --- start the server (one load, --parallel 2, non-unified KV) --------------
cleanup() {
    if [ -n "${SPID:-}" ]; then
        kill "$SPID" 2>/dev/null; wait "$SPID" 2>/dev/null; sleep 1; kill -9 "$SPID" 2>/dev/null
    fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM

say "--- launching llama-server: -c $NC --parallel $NP --cache-ram 0 (one 27B load) ---"
./llama-server -m "$M27" -ngl 99 -nkvo -c "$NC" --host 127.0.0.1 --port "$PORT" \
    --parallel "$NP" --cache-ram 0 > "$SRVLOG" 2>&1 &
SPID=$!
ready=0
for i in $(seq 1 360); do
    body=$(wget -q -O - --timeout=5 --tries=1 "http://127.0.0.1:$PORT/health" 2>/dev/null)
    case "$body" in *'"ok"'*) ready=1; break;; esac
    kill -0 "$SPID" 2>/dev/null || break
    sleep 1
done
say "  [srv] ready=$ready after ${i}s  pid=$SPID  $(stamp)"
if [ "$ready" != 1 ]; then
    say "!! server not ready (load failed?)"; tail -25 "$SRVLOG" | sed 's/^/   /' | tee -a "$LOG"; exit 1
fi
say "  [srv] init lines:"
grep -aE "n_slots|n_ctx_slot|kv_unified|cache-ram|n_parallel" "$SRVLOG" | head -6 | sed 's/^/    /' | tee -a "$LOG"

post() { wget -q -O "$3" --timeout="$4" --tries=1 \
         --header='Content-Type: application/json' --post-file="$2" "$1" 2>"$3.err"
         echo $?; }

# --- tokenize both prefixes (sizing sanity; no model compute, free) --------
for S in 0 1; do
    if [ "$S" = 0 ]; then PF="$P0"; else PF="$P1"; fi
    TQ="$OUT/h1153_tokreq_s$S.$REV.json"; python3 "$PY" mktokreq "$PF" "$TQ"
    TK="$OUT/h1153_tok_s$S.$REV.json"
    rc=$(post "http://127.0.0.1:$PORT/tokenize" "$TQ" "$TK" 120)
    n=$(python3 "$PY" tokcount "$TK")
    say "  [tokenize slot$S] rc=$rc  prefix_tokens=$n  (n_ctx_slot must exceed this + $NGEN + follow-up)"
done

# fire one completion; sets globals ID CN PN PMS GN GMS TPS WALL; also logs
run_req() { # $1=tag  $2=bodyfile  $3=respfile
    local t0 t1 rc out
    t0=$(date +%s.%N)
    rc=$(post "http://127.0.0.1:$PORT/completion" "$2" "$3" 1800)
    t1=$(date +%s.%N); WALL=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.0f",(b-a)*1000}')
    out="$(python3 "$PY" parse "$3")"
    read -r ID CN PN PMS GN GMS TPS <<< "$out"
    say "  [$1] rc=$rc id_slot=$ID wall=${WALL}ms cache_n=$CN prompt_n=$PN prompt_ms=$PMS pred_n=$GN pred_ms=$GMS pred_tps=$TPS  $(stamp)"
    if [ "$rc" != 0 ]; then say "!! $1 failed rc=$rc"; tail -15 "$3" 2>/dev/null | sed 's/^/   /' | tee -a "$LOG"; fi
}

# --- turn 1 on each slot (COLD on each, pins id_slot) ----------------------
B0a="$OUT/h1153_body_s0t1.$REV.json"; python3 "$PY" mkbody "$P0" "$NGEN" true 0 "$B0a"
B1a="$OUT/h1153_body_s1t1.$REV.json"; python3 "$PY" mkbody "$P1" "$NGEN" true 1 "$B1a"

R0a="$OUT/h1153_resp_s0t1.$REV.json"; run_req "s0-turn1" "$B0a" "$R0a"
ID0a=$ID; CN0a=$CN; PN0a=$PN; PMS0a=$PMS; W0a=$WALL
R1a="$OUT/h1153_resp_s1t1.$REV.json"; run_req "s1-turn1" "$B1a" "$R1a"
ID1a=$ID; CN1a=$CN; PN1a=$PN; PMS1a=$PMS; W1a=$WALL

# --- turn 2: prefix + its OWN 64 gen + follow-up, pinned to the SAME slot --
P0b=/tmp/h1153_s0p2.txt; python3 "$PY" mktext2 "$P0" "$R0a" "$FOLLOW" "$P0b"
P1b=/tmp/h1153_s1p2.txt; python3 "$PY" mktext2 "$P1" "$R1a" "$FOLLOW" "$P1b"
say "  slot0 turn2 bytes=$(wc -c < "$P0b")  slot1 turn2 bytes=$(wc -c < "$P1b")"

B0b="$OUT/h1153_body_s0t2.$REV.json"; python3 "$PY" mkbody "$P0b" "$NGEN" true 0 "$B0b"
B1b="$OUT/h1153_body_s1t2.$REV.json"; python3 "$PY" mkbody "$P1b" "$NGEN" true 1 "$B1b"

R0b="$OUT/h1153_resp_s0t2.$REV.json"; run_req "s0-turn2" "$B0b" "$R0b"
ID0b=$ID; CN0b=$CN; PN0b=$PN; PMS0b=$PMS; W0b=$WALL
R1b="$OUT/h1153_resp_s1t2.$REV.json"; run_req "s1-turn2" "$B1b" "$R1b"
ID1b=$ID; CN1b=$CN; PN1b=$PN; PMS1b=$PMS; W1b=$WALL

# --- attestation (real card, not MOCK) -------------------------------------
say "--- launcher attestation ---"
if grep -aq 'MOCK launcher' "$SRVLOG"; then say "  !! MOCK LAUNCHER — no card compute; DISCARD this run"; fi
grep -a 'hlthunk launcher: card' "$SRVLOG" | head -1 | sed 's/^/   /' | tee -a "$LOG"
grep -aE "$FAULT_RE" "$SRVLOG" | tail -3 | sed 's/^/   FAULT: /' | tee -a "$LOG"

# --- the request table -----------------------------------------------------
say "--- request table (id_slot confirms placement) ---"
printf "  %-10s %-7s %-9s %-8s %-11s %s\n" request id_slot prompt_n cache_n prompt_ms wall_ms | tee -a "$LOG"
row() { printf "  %-10s %-7s %-9s %-8s %-11s %s\n" "$1" "$2" "$3" "$4" "$5" "$6" | tee -a "$LOG"; }
row s0-turn1 "$ID0a" "$PN0a" "$CN0a" "$PMS0a" "$W0a"
row s1-turn1 "$ID1a" "$PN1a" "$CN1a" "$PMS1a" "$W1a"
row s0-turn2 "$ID0b" "$PN0b" "$CN0b" "$PMS0b" "$W0b"
row s1-turn2 "$ID1b" "$PN1b" "$CN1b" "$PMS1b" "$W1b"

# --- per-slot decision -----------------------------------------------------
say "--- decision (per slot: turn-2 prompt_n vs turn-1 prompt_n; falsifier = >= 90 %) ---"
decide() { # $1=slot $2=turn1_prompt_n $3=turn2_prompt_n $4=turn2_cache_n $5=turn2_wall_ms $6=turn2_id_slot
    awk -v s="$1" -v p1="$2" -v p2="$3" -v cn2="$4" -v w2="$5" -v id="$6" '
    BEGIN {
        if (p1 ~ /NA/ || p2 ~ /NA/) { printf "  slot%s: INSUFFICIENT (missing timings)\n", s; exit }
        thr = 0.9 * p1;
        if (p2 >= thr)
            printf "  slot%s turn2: id_slot=%s COLD  prompt_n=%d >= 90%% of turn1 %d  cache_n=%d wall=%dms -> FALSIFIER (no reuse on this slot)\n", s, id, p2, p1, cn2, w2;
        else
            printf "  slot%s turn2: id_slot=%s WARM  prompt_n=%d vs turn1 %d (%.1f%% re-eval)  cache_n=%d wall=%dms -> own prefix reused\n", s, id, p2, p1, 100.0*p2/p1, cn2, w2;
    }' | tee -a "$LOG"
}
decide 0 "$PN0a" "$PN0b" "$CN0b" "$W0b" "$ID0b"
decide 1 "$PN1a" "$PN1b" "$CN1b" "$W1b" "$ID1b"

# overall decision
warm0=0; [ "${PN0b:-NA}" != NA ] && awk -v a="$PN0b" -v b="$PN0a" 'BEGIN{exit !(a < 0.9*b)}' && warm0=1
warm1=0; [ "${PN1b:-NA}" != NA ] && awk -v a="$PN1b" -v b="$PN1a" 'BEGIN{exit !(a < 0.9*b)}' && warm1=1
if [ "$warm0" = 1 ] && [ "$warm1" = 1 ]; then
    say "  DECISION: MULTI-SLOT WARM REUSE = YES — both slots' turn-2 reuse their OWN prefix (slot0 prompt_n $PN0b, slot1 prompt_n $PN1b)"
elif [ "$warm0" = 0 ] && [ "$warm1" = 0 ]; then
    say "  DECISION: MULTI-SLOT WARM REUSE = NO — neither slot reused; each turn-2 paid a fill (slot0 prompt_n $PN0b, slot1 prompt_n $PN1b)"
else
    say "  DECISION: PARTIAL — warm0=$warm0 warm1=$warm1 (one slot reused, one did not; see per-slot lines)"
fi

say "  resp files: $R0a $R1a $R0b $R1b"
say "  server log: $SRVLOG"
say "== h1153 done =="
exit 0
