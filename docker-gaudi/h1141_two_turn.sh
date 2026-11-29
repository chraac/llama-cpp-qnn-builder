#!/bin/bash
# h1141 -- the warm-prefix turn: what a SECOND chat turn actually costs.
#
# Plan: h1141-warm-prefix-turn.md. h1121/h1133 measured a COLD 15.8K first turn
# (fill 239.4 s @ 66.07 t/s + decode 37.9 s @ 3.35 t/s = 277.3 s). A real
# multi-turn chat reuses the prefix: turn 2 = turn 1's prompt + turn 1's 128
# generated tokens + a ~40-token follow-up, a STRICT prefix extension of turn 1.
# llama.cpp's per-slot cache should evaluate ONLY the new tokens. This script
# measures that second-turn cost with ONE llama-server process, ONE 27B load,
# THREE /completion requests on slot 0 -- no restart between turns (a restart
# drops the slot cache and voids the test).
#
#   turn 1: 15.8K prose prompt, cache_prompt true   -> the cold first turn (h1133)
#   turn 2: turn1 + gen1 + follow-up, cache_prompt true  -> the WARM second turn
#   turn 3: SAME extended prompt, cache_prompt false -> cold control (full refill)
#
# The decisive, per-request evidence is `timings.prompt_n` (= tokens the server
# actually EVALUATED in the prompt stage; server-common.cpp:145 n_prompt_processed)
# and `timings.cache_n` (= tokens served from the slot cache; n_prompt_cached).
# FALSIFIER: turn-2 prompt_n >= 90 % of turn-1 -> the prefix was NOT reused; the
# warm saving does not exist on this carrier (report the full-refill cost).
# DECISION: turn-2 total (prompt_ms+predicted_ms) = the per-turn-after-first cost.
#
# `/completion` with a raw `prompt` string applies NO chat template
# (server-context.cpp handle_completions_impl -> tokenize_input_prompts add_special
# only), so turn-2's token stream is a strict extension of turn-1's at the token
# level; item 0 verifies that with /tokenize (first N tokens identical) before
# the warm claim is made.
#
# Server flags: -nkvo BARE; -c 16640 MANDATORY (27B hybrid, ~1 GiB KV at 16K; else
# the 14 GB host OOMs). --parallel 1 (one slot) + id_slot 0 pins every request to
# slot 0. --cache-ram 0: with kv_unified OFF (the default at --parallel 1) the
# live slot KV is NOT cleared on idle, so per-slot prefix reuse is intact; this
# only drops the extra idle-slot RAM copy (host is 14 GB) -- reuse still comes
# from slot.prompt.tokens.get_common_prefix() on the live KV.
#
# Runs INSIDE the device container (cwd /mnt/build_gaudi). The driver
# run_device.sh ships build_gaudi/ only, so the executed copy lives in
# build_gaudi/ (h347: a docker-gaudi script is not shipped). Usage (host):
#   ./docker-gaudi/run_device.sh --host chraac@192.168.1.115 -- bash h1141_two_turn.sh
set -u

[ -d /mnt/build_gaudi ] || { echo "h1141: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1

REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1141_two_turn.$REV.log"
SRVLOG="$OUT/h1141_srv.$REV.log"
: > "$LOG"

M27=models/Qwen3.8-27B-q4.gguf
CORPUS=h1133_corpus.txt
PORT=8099
NC=16640
NGEN1=128          # turn-1 decode span (its 128 outputs seed turn 2)
NGEN2=128          # turn-2 decode span
NGEN3=8            # turn-3 is a prompt_ms control; decode length is irrelevant

FAULT_RE='exceeds the available context size|no usable device|upload failed|spilling|segmentation|double free|abort|terminate called'
stamp() { echo "host: load $(awk '{print $1}' /proc/loadavg)  $(grep MemAvailable /proc/meminfo)"; }
say()   { echo "$@" | tee -a "$LOG"; }

# --- the HTTP/JSON helper (python3 is in the image; wget, not curl) ----------
PY=/tmp/h1141_util.py
cat > "$PY" <<'PYEOF'
import json, sys

def mkbody(textfile, n_predict, cache, out):
    text = open(textfile, encoding="utf-8").read()
    body = {"prompt": text, "n_predict": int(n_predict), "temperature": 0,
            "cache_prompt": (cache == "true"), "id_slot": 0, "stream": False}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(body, f)

def mktokreq(textfile, out):
    text = open(textfile, encoding="utf-8").read()
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"content": text, "add_special": True}, f)

def mktext2(p1file, resp1file, followfile, out):
    p1 = open(p1file, encoding="utf-8").read()
    d = json.load(open(resp1file, encoding="utf-8"))
    gen = d.get("content") or ""
    follow = open(followfile, encoding="utf-8").read()
    with open(out, "w", encoding="utf-8") as f:
        f.write(p1 + gen + follow)

def genlen(respfile):
    try:
        d = json.load(open(respfile, encoding="utf-8"))
        print(len(d.get("content") or ""))
    except Exception:
        print("NA")

def parse(respfile):
    try:
        d = json.load(open(respfile, encoding="utf-8"))
        t = d.get("timings") or {}
        print("%d %d %.4f %d %.4f %.4f" % (
            int(t.get("cache_n", -1)), int(t.get("prompt_n", -1)),
            float(t.get("prompt_ms", 0.0)), int(t.get("predicted_n", -1)),
            float(t.get("predicted_ms", 0.0)), float(t.get("predicted_per_second", 0.0))))
    except Exception:
        print("NA NA NA NA NA NA")

def tokcount(tokfile):
    try:
        toks = json.load(open(tokfile, encoding="utf-8"))["tokens"]
        print(len(toks))
    except Exception:
        print("NA")

def prefix(a, b):
    try:
        ta = json.load(open(a, encoding="utf-8"))["tokens"]
        tb = json.load(open(b, encoding="utf-8"))["tokens"]
        n = min(len(ta), len(tb)); c = 0
        while c < n and ta[c] == tb[c]:
            c += 1
        print("%d %d %d" % (len(ta), len(tb), c))
    except Exception:
        print("NA NA NA")

cmd = sys.argv[1]
if   cmd == "mkbody":   mkbody(*sys.argv[2:6])
elif cmd == "mktokreq": mktokreq(*sys.argv[2:4])
elif cmd == "mktext2":  mktext2(*sys.argv[2:6])
elif cmd == "parse":    parse(sys.argv[2])
elif cmd == "genlen":   genlen(sys.argv[2])
elif cmd == "tokcount": tokcount(sys.argv[2])
elif cmd == "prefix":   prefix(*sys.argv[2:4])
PYEOF

say "== h1141 warm-prefix two-turn  rev=$REV  ONE process, ONE 27B load =="
say "  $(stamp)"

[ -f "$M27" ]    || { say "!! missing model $M27"; exit 1; }
[ -f "$CORPUS" ] || { say "!! missing corpus $CORPUS (copy h1133_corpus.txt into build_gaudi/)"; exit 1; }
command -v wget    >/dev/null 2>&1 || { say "!! no wget in image"; exit 1; }
command -v python3 >/dev/null 2>&1 || { say "!! no python3 in image"; exit 1; }

# --- item 0: turn-1 prompt (the 15.8K corpus) + the ~40-token follow-up ------
P1=/tmp/h1141_p1.txt
cp "$CORPUS" "$P1" || exit 1
p1sha=$(sha256sum "$P1" 2>/dev/null | awk '{print $1}')
say "  turn-1 prompt: $P1 (h1133 corpus)  bytes=$(wc -c < "$P1")  sha256=${p1sha:-n/a}"
FOLLOW=/tmp/h1141_followup.txt
cat > "$FOLLOW" <<'EOF'
Follow-up question: considering everything above, which single next step would you recommend first, and why? Answer in two short paragraphs, and keep it concise.
EOF
say "  follow-up: $FOLLOW  bytes=$(wc -c < "$FOLLOW")"

# --- start the server (one load) -------------------------------------------
cleanup() {
    if [ -n "${SPID:-}" ]; then
        kill "$SPID" 2>/dev/null; wait "$SPID" 2>/dev/null; sleep 1; kill -9 "$SPID" 2>/dev/null
    fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM

say "--- launching llama-server (one 27B load) ---"
./llama-server -m "$M27" -ngl 99 -nkvo -c "$NC" --host 127.0.0.1 --port "$PORT" \
    --parallel 1 --cache-ram 0 > "$SRVLOG" 2>&1 &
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
    say "!! server not ready (load failed?)"; tail -25 "$SRVLOG" | sed 's/^/   /' | tee -a "$LOG"
    exit 1
fi
grep -aE "n_ctx_slot|n_batch|n_parallel|cache-ram|prompt cache|kv.unified" "$SRVLOG" | head -6 | sed 's/^/    /' | tee -a "$LOG"

# fire one POST; saves body to $3, returns wget rc
post() { # $1=url $2=bodyfile $3=outfile $4=timeout
    wget -q -O "$3" --timeout="$4" --tries=1 \
         --header='Content-Type: application/json' --post-file="$2" "$1" 2>"$3.err"
    echo $?
}

# --- item 0b: tokenize turn-1 (verify turn-2 is a strict prefix extension) --
B1="$OUT/h1141_body1.$REV.json";  python3 "$PY" mkbody "$P1" "$NGEN1" true  "$B1"
TREQ1="$OUT/h1141_tokreq1.$REV.json"; python3 "$PY" mktokreq "$P1" "$TREQ1"
TOK1="$OUT/h1141_tok1.$REV.json"
rc=$(post "http://127.0.0.1:$PORT/tokenize" "$TREQ1" "$TOK1" 120)
n1=$(python3 "$PY" tokcount "$TOK1")
say "  [tokenize turn-1] rc=$rc  prompt_tokens=$n1"

# --- turn 1: the cold first turn -------------------------------------------
R1="$OUT/h1141_turn1_resp.$REV.json"
t0=$(date +%s.%N)
rc1=$(post "http://127.0.0.1:$PORT/completion" "$B1" "$R1" 1800)
t1=$(date +%s.%N); w1=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.0f",(b-a)*1000}')
read -r c1_n c1_pn c1_pms c1_gn c1_gms c1_tps <<< "$(python3 "$PY" parse "$R1")"
say "  [turn1] rc=$rc1 wall=${w1}ms  cache_n=$c1_n prompt_n=$c1_pn prompt_ms=$c1_pms predicted_n=$c1_gn predicted_ms=$c1_gms predicted_tps=$c1_tps  $(stamp)"
if [ "$rc1" != 0 ]; then say "!! turn1 failed rc=$rc1"; tail -15 "$R1" 2>/dev/null | sed 's/^/   /' | tee -a "$LOG"; fi

# --- turn 2 text = turn1 prompt + turn1's generated tokens + follow-up ------
P2=/tmp/h1141_p2.txt
python3 "$PY" mktext2 "$P1" "$R1" "$FOLLOW" "$P2"
gen_chars=$(python3 "$PY" genlen "$R1")
say "  turn-2 prompt: turn1 + generated(${gen_chars}chars) + follow-up  -> $P2 bytes=$(wc -c < "$P2")"

B2="$OUT/h1141_body2.$REV.json";    python3 "$PY" mkbody "$P2" "$NGEN2" true  "$B2"
B3="$OUT/h1141_body3.$REV.json";    python3 "$PY" mkbody "$P2" "$NGEN3" false "$B3"
TREQ2="$OUT/h1141_tokreq2.$REV.json"; python3 "$PY" mktokreq "$P2" "$TREQ2"
TOK2="$OUT/h1141_tok2.$REV.json"
rc=$(post "http://127.0.0.1:$PORT/tokenize" "$TREQ2" "$TOK2" 120)
read -r n2 n2b tmatch <<< "$(python3 "$PY" prefix "$TOK1" "$TOK2")"
say "  [tokenize turn-2] rc=$rc  turn1_tokens=$n2  turn2_tokens=$n2b  common_prefix=$tmatch"
if [ "$tmatch" = "$n2" ]; then
    say "  ITEM0 GATE OK: turn-2 shares ALL $n2 turn-1 tokens as a strict prefix"
else
    say "  ITEM0 GATE WARN: common prefix $tmatch of turn-1's $n2 tokens (divergence inside turn-1 prompt)"
fi

# --- turn 2: the WARM second turn (cache_prompt true) ----------------------
R2="$OUT/h1141_turn2_resp.$REV.json"
t0=$(date +%s.%N)
rc2=$(post "http://127.0.0.1:$PORT/completion" "$B2" "$R2" 1800)
t1=$(date +%s.%N); w2=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.0f",(b-a)*1000}')
read -r c2_n c2_pn c2_pms c2_gn c2_gms c2_tps <<< "$(python3 "$PY" parse "$R2")"
say "  [turn2 WARM] rc=$rc2 wall=${w2}ms  cache_n=$c2_n prompt_n=$c2_pn prompt_ms=$c2_pms predicted_n=$c2_gn predicted_ms=$c2_gms predicted_tps=$c2_tps  $(stamp)"

# --- turn 3: the COLD control (same prompt, cache_prompt false) ------------
R3="$OUT/h1141_turn3_resp.$REV.json"
t0=$(date +%s.%N)
rc3=$(post "http://127.0.0.1:$PORT/completion" "$B3" "$R3" 1800)
t1=$(date +%s.%N); w3=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.0f",(b-a)*1000}')
read -r c3_n c3_pn c3_pms c3_gn c3_gms c3_tps <<< "$(python3 "$PY" parse "$R3")"
say "  [turn3 COLD] rc=$rc3 wall=${w3}ms  cache_n=$c3_n prompt_n=$c3_pn prompt_ms=$c3_pms predicted_n=$c3_gn predicted_ms=$c3_gms predicted_tps=$c3_tps  $(stamp)"

# --- attestation (real card, not MOCK) -------------------------------------
say "--- launcher attestation ---"
if grep -aq 'MOCK launcher' "$SRVLOG"; then
    say "  !! MOCK LAUNCHER — no card compute; DISCARD this run"
fi
grep -a 'hlthunk launcher: card' "$SRVLOG" | head -1 | sed 's/^/   /' | tee -a "$LOG"
grep -aE "$FAULT_RE" "$SRVLOG" | tail -3 | sed 's/^/   FAULT: /' | tee -a "$LOG"

# --- the table + the decision ----------------------------------------------
say "--- request table ---"
awk -v a="$c1_n" -v b="$c1_pn" -v c="$c1_pms" -v d="$c1_gn" -v e="$c1_gms" -v f="$c1_tps" -v w="$w1" \
    -v a2="$c2_n" -v b2="$c2_pn" -v c2="$c2_pms" -v d2="$c2_gn" -v e2="$c2_gms" -v f2="$c2_tps" -v w2="$w2" \
    -v a3="$c3_n" -v b3="$c3_pn" -v c3="$c3_pms" -v d3="$c3_gn" -v e3="$c3_gms" -v f3="$c3_tps" -v w3="$w3" '
  function row(tag,cn,pn,pms,gn,gms,tps,wall) {
    printf "  %-12s cache_n=%-6s prompt_n=%-6s prompt_ms=%-10s pred_n=%-4s pred_ms=%-9s pred_tps=%-6s wall_ms=%s\n",
           tag, cn, pn, pms, gn, gms, tps, wall;
  }
  BEGIN {
    row("turn1 cold", a, b, c, d, e, f, w);
    row("turn2 warm", a2, b2, c2, d2, e2, f2, w2);
    row("turn3 coldctl", a3, b3, c3, d3, e3, f3, w3);
  }' | tee -a "$LOG"

say "--- decision ---"
awk -v p1="$c1_pn" -v m1="$c1_pms" -v g1="$c1_gms" \
    -v p2="$c2_pn" -v m2="$c2_pms" -v g2="$c2_gms" \
    -v p3="$c3_pn" -v m3="$c3_pms" -v g3="$c3_gms" -v cn2="$c2_n" '
  BEGIN {
    if (p1 ~ /NA/ || p2 ~ /NA/ || p3 ~ /NA/) { print "  INSUFFICIENT: a request had no timings (see log)"; exit }
    t1 = m1 + g1; t2 = m2 + g2; t3 = m3 + g3;
    printf "  first turn (cold):       %8.1f ms   (prompt_n=%d)\n", t1, p1;
    printf "  second turn (warm):      %8.1f ms   (prompt_n=%d, cache_n=%d)\n", t2, p2, cn2;
    printf "  second turn (cache-off): %8.1f ms   (prompt_n=%d)\n", t3, p3;
    thr = 0.9 * p1;
    if (p2 >= thr) {
      printf "  FALSIFIER TRIGGERED: turn-2 prompt_n %d >= 90%% of turn-1 %d -> prefix NOT reused; second turn pays a full fill (%0.1f s)\n", p2, p1, t2/1000;
    } else {
      printf "  WARM HIT: second turn costs %.1f s (prompt_n %d vs first %d = %.2f%% re-evaluated); per-turn-after-first = %.1f s\n",
             t2/1000, p2, p1, 100.0*p2/p1, t2/1000;
      printf "  mechanism: cache-off refill = %.1f s (prompt_n %d) vs warm %.1f s -> the saving IS the slot prompt cache\n", t3/1000, p3, t2/1000;
    }
  }' | tee -a "$LOG"

say "  resp logs: $R1  $R2  $R3"
say "  server log: $SRVLOG"
say "== h1141 done =="
exit 0
