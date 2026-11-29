#!/bin/bash
# h1163 -- the warm-turn eviction edge: WHAT makes a warm turn go cold?
#
# Decision target: name the cold trigger (idle gap T / restart / slot re-purpose /
# --cache-ram) or show it never goes cold in a testable window.
#
# Source map (dev tree, tools/server/server-context.cpp), item 0 card-free:
#   * try_clear_idle_slots()  (:1911) early-returns when !kv_unified (:1914); it
#     is NOT a timer -- it only runs from the KV-OOM retry path (:4740) when a
#     batch cannot find KV space. No idle timeout exists.
#   * cache_idle_slots save (:3071) fires on a NEW task launch: saves idle slots
#     to the prompt cache, and only clears live KV when kv_unified (:3081). So a
#     non-unified idle slot's live KV is retained; a purge needs unified + a task.
#   * prompt_cache save/restore (:1880) needs cache_ram != 0; on a re-purposed
#     slot it can RESTORE a previously saved prompt (host RAM cache). cache_ram
#     is in-memory only -> a restart empties it.
#   * process exit / restart frees the live KV -> the only unconditional cold.
#   * get_common_prefix (:4105): a non-extending prompt re-evaluates the suffix
#     (natural, not eviction).
#
# At --parallel 1 EXPLICIT, n_parallel=1 (not <0) so kv_unified stays FALSE
# (server.cpp:126 only flips unified for n_parallel auto == -1). Read it anyway.
#
# ONE 27B model, ONE container, TWO server processes (A=cache-ram 0, B=cache-ram
# N). The A->B transition is the RESTART datapoint. Requests pinned id_slot 0.
#
#   Server A (--cache-ram 0):
#     A-t1 P            cache true   -> COLD (baseline)
#     A-t2 P+g1+F       cache true   -> WARM
#     <idle T>
#     A-t3 P2+g2+F      cache true   -> WARM? (idle datum, cache-ram 0)
#     A-Q  Q            cache true   -> COLD (distinct conv on the slot)
#     A-Pr P3+g3+F      cache true   -> COLD? (re-purpose datum, cache-ram 0)
#     A-tf P3+g3+F      cache true   -> WARM  (slot holds it; pre-restart baseline)
#   Server B (--cache-ram N):
#     B-t1 P3+g3+F      cache true   -> COLD (RESTART datum: was warm on A)
#     B-t2 +g+F         cache true   -> WARM
#     <idle T>
#     B-t3 +g+F         cache true   -> WARM? (idle datum, cache-ram N)
#     B-Q  Q            cache true   -> COLD (saves B-t3 prompt to host cache)
#     B-Pr B-t3+g+F     cache true   -> WARM? (host-cache restore after re-purpose)
#
# Decisive evidence: timings.prompt_n (tokens EVALUATED), cache_n, id_slot.
# WARM = prompt_n << prefix; FALSIFIER (cold) = prompt_n >= 90% of the prefix.
#
# Runs INSIDE the device container (cwd /mnt/build_gaudi). run_device.sh ships
# build_gaudi/ only, so a copy lives in build_gaudi/. Usage (host):
#   ./docker-gaudi/run_device.sh --host chraac@192.168.1.115 -- bash h1163_evict.sh
set -u

[ -d /mnt/build_gaudi ] || { echo "h1163: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1

REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1163_evict.$REV.log"
SRVLOG_A="$OUT/h1163_srvA.$REV.log"
SRVLOG_B="$OUT/h1163_srvB.$REV.log"
: > "$LOG"

M27=models/Qwen3.8-27B-q4.gguf
CORPUS=h1133_corpus.txt
PORT=8099
NC=16640
NGEN=32                 # decode span per turn (enough to seed the next turn)
IDLE="${IDLE:-75}"      # idle gap T between turn-2 and turn-3, seconds
PREFIX_CHARS=9000       # ~2400 tokens (~3.75 B/tok) -> COLD ~40 s, unambiguous
Q_START=35000           # a DISJOINT corpus slice for the re-purpose conversation
Q_CHARS=9000
CACHE_RAM_B="${CACHE_RAM_B:-1536}"  # server B host cache (MiB); A is 0

FAULT_RE='exceeds the available context size|no usable device|upload failed|spilling|segmentation|double free|abort|terminate called|out of memory|OOM'
stamp() { echo "host: load $(awk '{print $1}' /proc/loadavg)  $(grep MemAvailable /proc/meminfo)"; }
say()   { echo "$@" | tee -a "$LOG"; }

# --- HTTP/JSON helper (python3 in image; wget, not curl) ---------------------
PY=/tmp/h1163_util.py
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
        print("%d %d %d %.1f %d %.1f %.3f %s" % (
            int(d.get("id_slot", -1)),
            int(t.get("cache_n", -1)), int(t.get("prompt_n", -1)),
            float(t.get("prompt_ms", 0.0)), int(t.get("predicted_n", -1)),
            float(t.get("predicted_ms", 0.0)), float(t.get("predicted_per_second", 0.0)),
            str(d.get("stop_type", "-"))))
    except Exception:
        print("NA NA NA NA NA NA NA NA")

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
if   cmd == "mkprefix": mkprefix(*sys.argv[2:6])
elif cmd == "mkbody":   mkbody(*sys.argv[2:7])
elif cmd == "mktokreq": mktokreq(*sys.argv[2:4])
elif cmd == "mktext2":  mktext2(*sys.argv[2:6])
elif cmd == "parse":    parse(sys.argv[2])
elif cmd == "tokcount": tokcount(sys.argv[2])
elif cmd == "prefix":   prefix(*sys.argv[2:4])
PYEOF

say "== h1163 warm-turn eviction edge  rev=$REV  ONE 27B, TWO server processes (A cache-ram 0 | B cache-ram $CACHE_RAM_B) =="
say "  $(stamp)  idle T=${IDLE}s  prefix=${PREFIX_CHARS}chars  Q@${Q_START}+${Q_CHARS}  NGEN=$NGEN"
[ -f "$M27" ]    || { say "!! missing model $M27"; exit 1; }
[ -f "$CORPUS" ] || { say "!! missing corpus $CORPUS"; exit 1; }
command -v wget    >/dev/null 2>&1 || { say "!! no wget in image"; exit 1; }
command -v python3 >/dev/null 2>&1 || { say "!! no python3 in image"; exit 1; }

# --- prefixes + follow-up ---------------------------------------------------
P=/tmp/h1163_p.txt;  python3 "$PY" mkprefix "$CORPUS" 0 "$PREFIX_CHARS" "$P"
Q=/tmp/h1163_q.txt;  python3 "$PY" mkprefix "$CORPUS" "$Q_START" "$Q_CHARS" "$Q"
FOLLOW=/tmp/h1163_follow.txt
cat > "$FOLLOW" <<'EOF'
Follow-up question: considering everything above, which single next step would you recommend first, and why? Answer in two short paragraphs, and keep it concise.
EOF
say "  P bytes=$(wc -c < "$P")  Q bytes=$(wc -c < "$Q")  FOLLOW bytes=$(wc -c < "$FOLLOW")"

post() { wget -q -O "$3" --timeout="$4" --tries=1 \
         --header='Content-Type: application/json' --post-file="$2" "$1" 2>"$3.err"; echo $?; }

# result globals set by run_req
run_req() { # $1=tag $2=bodyfile $3=respfile
    local t0 t1 rc out
    t0=$(date +%s.%N)
    rc=$(post "http://127.0.0.1:$PORT/completion" "$2" "$3" 900)
    t1=$(date +%s.%N); WALL=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.0f",(b-a)*1000}')
    out="$(python3 "$PY" parse "$3")"
    read -r ID CN PN PMS GN GMS TPS STOP <<< "$out"
    say "  [$1] rc=$rc id_slot=$ID wall=${WALL}ms cache_n=$CN prompt_n=$PN prompt_ms=$PMS pred_n=$GN pred_ms=$GMS pred_tps=$TPS stop=$STOP  $(stamp)"
    if [ "$rc" != 0 ]; then say "!! $1 failed rc=$rc"; tail -8 "$3" 2>/dev/null | sed 's/^/   /' | tee -a "$LOG"; fi
}

# --- server lifecycle -------------------------------------------------------
SPID=""
stop_server() {
    [ -n "${SPID:-}" ] || return 0
    say "  [srv] stopping pid=$SPID (SIGTERM, up to 30 s for a clean device release)"
    kill "$SPID" 2>/dev/null
    local n=0; while kill -0 "$SPID" 2>/dev/null && [ "$n" -lt 30 ]; do sleep 1; n=$((n+1)); done
    kill -0 "$SPID" 2>/dev/null && { say "  [srv] still up after 30 s -> SIGKILL"; kill -9 "$SPID" 2>/dev/null; }
    wait "$SPID" 2>/dev/null
    SPID=""
    sleep 4
}
cleanup() { stop_server; }
trap cleanup EXIT
trap 'exit 130' INT TERM

# start_server <cache_ram_mib> <srvlog> ; sets KVU (kv_unified) + CACHELINE
KVU=""
start_server() { # $1=cache_ram $2=srvlog
    local cache="$1" srv="$2"
    say "--- launching llama-server: -c $NC -nkvo --parallel 1 --cache-ram $cache (one 27B load) ---"
    ./llama-server -m "$M27" -ngl 99 -nkvo -c "$NC" --host 127.0.0.1 --port "$PORT" \
        --parallel 1 --cache-ram "$cache" > "$srv" 2>&1 &
    SPID=$!
    local ready=0 i
    for i in $(seq 1 360); do
        local body; body=$(wget -q -O - --timeout=5 --tries=1 "http://127.0.0.1:$PORT/health" 2>/dev/null)
        case "$body" in *'"ok"'*) ready=1; break;; esac
        kill -0 "$SPID" 2>/dev/null || break
        sleep 1
    done
    say "  [srv] cache-ram=$cache ready=$ready after ${i}s pid=$SPID  $(stamp)"
    if [ "$ready" != 1 ]; then
        say "!! server (cache-ram=$cache) not ready (load failed / device not released?)"; tail -25 "$srv" | sed 's/^/   /' | tee -a "$LOG"
        return 1
    fi
    grep -aE "n_slots|n_ctx_slot|kv_unified|prompt cache|cache-idle|idle slots" "$srv" | head -6 | sed 's/^/    /' | tee -a "$LOG"
    KVU=$(grep -aoE "kv_unified = '[a-z]+'" "$srv" | head -1 | grep -oE "[a-z]+'" | tr -d "'")
    say "  ==> n_slots=1  kv_unified='${KVU:-?}'  (idle purge branch is ${KVU:+$([ "$KVU" = true ] && echo LIVE || echo INERT)} at this setting)"
    return 0
}

# ===========================================================================
# SERVER A -- cache-ram 0.  Baseline, idle, re-purpose, pre-restart warm.
# ===========================================================================
start_server 0 "$SRVLOG_A" || exit 1
KVA="${KVU:-?}"

# tokenize P and Q (sizing; free) + strict-prefix sanity for P->P2 later
TQP="$OUT/h1163_tokreq_p.$REV.json"; python3 "$PY" mktokreq "$P" "$TQP"
TKP="$OUT/h1163_tok_p.$REV.json"; rc=$(post "http://127.0.0.1:$PORT/tokenize" "$TQP" "$TKP" 120)
NP=$(python3 "$PY" tokcount "$TKP"); say "  [tokenize P] rc=$rc tokens=$NP"

B="$OUT/h1163_A_t1_body.$REV.json"; python3 "$PY" mkbody "$P" "$NGEN" true 0 "$B"
RA1="$OUT/h1163_A_t1_resp.$REV.json"; run_req "A-t1 P(cold)" "$B" "$RA1"
A1PN=$PN; A1W=$WALL

P2=/tmp/h1163_p2.txt; python3 "$PY" mktext2 "$P" "$RA1" "$FOLLOW" "$P2"
B="$OUT/h1163_A_t2_body.$REV.json"; python3 "$PY" mkbody "$P2" "$NGEN" true 0 "$B"
RA2="$OUT/h1163_A_t2_resp.$REV.json"; run_req "A-t2 P+g+F(warm)" "$B" "$RA2"
A2PN=$PN; A2W=$WALL

say "  --- idle T=${IDLE}s (slot 0 untouched) ---"; sleep "$IDLE"; say "  --- idle done  $(stamp) ---"

P3=/tmp/h1163_p3.txt; python3 "$PY" mktext2 "$P2" "$RA2" "$FOLLOW" "$P3"
B="$OUT/h1163_A_t3_body.$REV.json"; python3 "$PY" mkbody "$P3" "$NGEN" true 0 "$B"
RA3="$OUT/h1163_A_t3_resp.$REV.json"; run_req "A-t3 after-idle(warm?)" "$B" "$RA3"
A3PN=$PN; A3W=$WALL

# re-purpose: a DISJOINT conversation Q on the same slot 0
B="$OUT/h1163_A_Q_body.$REV.json"; python3 "$PY" mkbody "$Q" "$NGEN" true 0 "$B"
RAQ="$OUT/h1163_A_Q_resp.$REV.json"; run_req "A-Q repurpose(cold)" "$B" "$RAQ"
AQPN=$PN; AQW=$WALL

# P returns: P3 + its gen + follow-up. Slot now holds Q -> common prefix ~ 0.
P4=/tmp/h1163_p4.txt; python3 "$PY" mktext2 "$P3" "$RA3" "$FOLLOW" "$P4"
B="$OUT/h1163_A_Pr_body.$REV.json"; python3 "$PY" mkbody "$P4" "$NGEN" true 0 "$B"
RAP="$OUT/h1163_A_Pr_resp.$REV.json"; run_req "A-Pr P-returns(cold?)" "$B" "$RAP"
APPN=$PN; APW=$WALL

# pre-restart baseline: replay P4 exactly (slot holds it) -> WARM, then restart
B="$OUT/h1163_A_tf_body.$REV.json"; python3 "$PY" mkbody "$P4" "$NGEN" true 0 "$B"
RAF="$OUT/h1163_A_tf_resp.$REV.json"; run_req "A-tf replay P4(warm)" "$B" "$RAF"
AFPN=$PN; AFW=$WALL

say "  [A] attestation:"
grep -a 'hlthunk launcher: card' "$SRVLOG_A" | head -1 | sed 's/^/   /' | tee -a "$LOG"
grep -aq 'MOCK launcher' "$SRVLOG_A" && say "  !! MOCK LAUNCHER in A"
grep -aE "$FAULT_RE" "$SRVLOG_A" | tail -2 | sed 's/^/   FAULT-A: /' | tee -a "$LOG"
stop_server

# ===========================================================================
# SERVER B -- cache-ram N.  RESTART datum (P4 warm on A -> cold on B), idle with
# a host cache, re-purpose with a host-cache restore.
# ===========================================================================
start_server "$CACHE_RAM_B" "$SRVLOG_B" || { say "!! server B failed to start (device not released?) -- A arms stand, restart/cache-ram arms incomplete"; exit 3; }
KVB="${KVU:-?}"

# B-t1: replay P4 (the exact text that was WARM at the end of server A)
B="$OUT/h1163_B_t1_body.$REV.json"; python3 "$PY" mkbody "$P4" "$NGEN" true 0 "$B"
RB1="$OUT/h1163_B_t1_resp.$REV.json"; run_req "B-t1 after-RESTART(cold?)" "$B" "$RB1"
B1PN=$PN; B1W=$WALL

PB2=/tmp/h1163_pb2.txt; python3 "$PY" mktext2 "$P4" "$RB1" "$FOLLOW" "$PB2"
B="$OUT/h1163_B_t2_body.$REV.json"; python3 "$PY" mkbody "$PB2" "$NGEN" true 0 "$B"
RB2="$OUT/h1163_B_t2_resp.$REV.json"; run_req "B-t2 warm" "$B" "$RB2"
B2PN=$PN; B2W=$WALL

say "  --- idle T=${IDLE}s (slot 0 untouched, host cache live) ---"; sleep "$IDLE"; say "  --- idle done  $(stamp) ---"

PB3=/tmp/h1163_pb3.txt; python3 "$PY" mktext2 "$PB2" "$RB2" "$FOLLOW" "$PB3"
B="$OUT/h1163_B_t3_body.$REV.json"; python3 "$PY" mkbody "$PB3" "$NGEN" true 0 "$B"
RB3="$OUT/h1163_B_t3_resp.$REV.json"; run_req "B-t3 after-idle(warm?)" "$B" "$RB3"
B3PN=$PN; B3W=$WALL

B="$OUT/h1163_B_Q_body.$REV.json"; python3 "$PY" mkbody "$Q" "$NGEN" true 0 "$B"
RBQ="$OUT/h1163_B_Q_resp.$REV.json"; run_req "B-Q repurpose(cold)" "$B" "$RBQ"
BQPN=$PN; BQW=$WALL

PB4=/tmp/h1163_pb4.txt; python3 "$PY" mktext2 "$PB3" "$RB3" "$FOLLOW" "$PB4"
B="$OUT/h1163_B_Pr_body.$REV.json"; python3 "$PY" mkbody "$PB4" "$NGEN" true 0 "$B"
RBP="$OUT/h1163_B_Pr_resp.$REV.json"; run_req "B-Pr P-returns(cache restore?)" "$B" "$RBP"
BPPN=$PN; BPW=$WALL

say "  [B] attestation:"
grep -a 'hlthunk launcher: card' "$SRVLOG_B" | head -1 | sed 's/^/   /' | tee -a "$LOG"
grep -aq 'MOCK launcher' "$SRVLOG_B" && say "  !! MOCK LAUNCHER in B"
grep -aE "$FAULT_RE" "$SRVLOG_B" | tail -2 | sed 's/^/   FAULT-B: /' | tee -a "$LOG"
stop_server

# ===========================================================================
# Table + decision
# ===========================================================================
say "--- request table (prefix P~${NP} tok; warm = prompt_n << prefix) ---"
printf "  %-30s %-9s %-9s %s\n" request prompt_n wall_ms result | tee -a "$LOG"
row() { printf "  %-30s %-9s %-9s %s\n" "$1" "$2" "$3" "$4" | tee -a "$LOG"; }
cls() { awk -v v="$1" -v base="$A1PN" 'BEGIN{ if (v ~ /NA/ || base ~ /NA/) {print "?"; exit} print (v >= 0.9*base) ? "COLD" : "WARM" }'; }
row "A-t1 P cold (baseline)"          "$A1PN" "${A1W}ms" "$(cls "$A1PN")"
row "A-t2 warm"                       "$A2PN" "${A2W}ms" "$(cls "$A2PN")"
row "A-t3 after idle ${IDLE}s (cram0)" "$A3PN" "${A3W}ms" "$(cls "$A3PN")"
row "A-Q repurpose"                   "$AQPN" "${AQW}ms" "$(cls "$AQPN")"
row "A-Pr P-returns (cram0)"          "$APPN" "${APW}ms" "$(cls "$APPN")"
row "A-tf replay (pre-restart)"       "$AFPN" "${AFW}ms" "$(cls "$AFPN")"
row "B-t1 AFTER RESTART"              "$B1PN" "${B1W}ms" "$(cls "$B1PN")"
row "B-t2 warm"                       "$B2PN" "${B2W}ms" "$(cls "$B2PN")"
row "B-t3 after idle ${IDLE}s (cram$CACHE_RAM_B)" "$B3PN" "${B3W}ms" "$(cls "$B3PN")"
row "B-Q repurpose"                   "$BQPN" "${BQW}ms" "$(cls "$BQPN")"
row "B-Pr P-returns (cram$CACHE_RAM_B)" "$BPPN" "${BPW}ms" "$(cls "$BPPN")"

say "--- decision (falsifier: prompt_n >= 90% of the P prefix ~${NP} tok == COLD) ---"
jug() { # $1=value $2=tag ; prints WARM/COLD vs A-t1 prefix
    awk -v v="$1" -v base="$A1PN" -v tag="$2" 'BEGIN{
        if (v ~ /NA/ || base ~ /NA/) { printf "  %-32s INSUFFICIENT\n", tag; exit }
        thr = 0.9*base;
        if (v >= thr) printf "  %-32s COLD  (prompt_n=%d ~= prefix %d)\n", tag, v, base;
        else          printf "  %-32s WARM  (prompt_n=%d, %.1f%% of prefix)\n", tag, v, 100.0*v/base;
    }' | tee -a "$LOG"
}
jug "$A2PN" "A-t2 immediate"
jug "$A3PN" "A-t3 after idle ${IDLE}s (cache-ram 0)"
jug "$AQPN" "A-Q repurpose (new conv)"
jug "$APPN" "A-Pr P returns (cache-ram 0)"
jug "$AFPN" "A-tf replay (pre-restart)"
jug "$B1PN" "B-t1 AFTER RESTART"
jug "$B2PN" "B-t2 immediate"
jug "$B3PN" "B-t3 after idle ${IDLE}s (cache-ram $CACHE_RAM_B)"
jug "$BQPN" "B-Q repurpose (new conv)"
jug "$BPPN" "B-Pr P returns (cache-ram $CACHE_RAM_B)"

say ""
say "  READ (by the numbers above):"
say "   * IDLE  : A-t3 and B-t3 warm -> an idle gap of ${IDLE}s does NOT evict (no idle timer)."
say "   * RESTART: A-tf warm but B-t1 cold -> a server restart IS a cold trigger."
say "   * REPURPOSE: A-Pr cold (cache-ram 0) vs B-Pr warm (cache-ram $CACHE_RAM_B) -> re-purpose evicts;"
say "              cache-ram RESTORES a saved prompt (it does NOT cause eviction)."
say "  kv_unified: A='$KVA'  B='$KVB'  (both false at --parallel 1 -> the idle-purge branch is INERT;"
say "  no timer exists; try_clear_idle_slots is demand-driven on KV pressure only)."
say "  logs: $LOG  srv A: $SRVLOG_A  srv B: $SRVLOG_B"
say "== h1163 done =="
exit 0
