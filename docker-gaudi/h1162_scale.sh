#!/bin/bash
# h1162 -- multi-slot warm reuse at --parallel N (N=3/4). Extends h1153 (N=2).
#
# Q: does per-slot warm reuse SCALE from --parallel 2 to 3/4, and what does the
#    ctx split cost? At --parallel N (explicit) common forces kv_unified=false
#    (common.h:582) -> each slot is its OWN live KV of n_ctx_slot ~= n_ctx/N
#    (rounded up to a 256-multiple). try_clear_idle_slots() returns early when
#    !kv_unified, so an idle slot's KV is retained across requests -> a pinned
#    id_slot:N turn-2 reuses that slot's OWN turn-1 prefix. This script proves it
#    for every slot at N.
#
# Request plan (sequential, one in flight; all N turn-1s COLD, then all N turn-2s):
#   s{i}-turn1: prefix_i (~3000 tok, distinct corpus slice), id_slot i -> COLD
#   s{i}-turn2: prefix_i + gen_i + follow-up,            id_slot i -> WARM?
# Decisive evidence: timings.prompt_n (tokens EVALUATED), cache_n (reused),
# id_slot (placement). FALSIFIER: a slot's turn-2 prompt_n >= 90 % of turn-1.
#
# Prefix sizing: at N=4 n_ctx_slot is tight (~4160-4352), so each prefix must fit
# under n_ctx_slot - (gen 64 + follow-up). We tokenize each slice and TRUNCATE any
# that exceeds LIMIT = n_ctx_slot - 200, then re-tokenize (free, no model work).
#
# Runs INSIDE the device container (cwd /mnt/build_gaudi). A copy must live in
# build_gaudi/ (run_device.sh ships build_gaudi/ only). Usage (host):
#   ./docker-gaudi/run_device.sh --host chraac@192.168.1.115 -- bash h1162_scale.sh 4
set -u

[ -d /mnt/build_gaudi ] || { echo "h1162: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1

REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
NP="${1:-${NP:-4}}"
case "$NP" in 2|3|4) ;; *) echo "h1162: NP must be 2,3,4 (got $NP)" >&2; exit 2;; esac
LOG="$OUT/h1162_scale_p$NP.$REV.log"
SRVLOG="$OUT/h1162_srv_p$NP.$REV.log"
: > "$LOG"

M27=models/Qwen3.8-27B-q4.gguf
CORPUS=h1133_corpus.txt
PORT=8099
NC=16640
NGEN=64
PREFIX_CHARS=12000   # ~2800-4000 tokens depending on corpus density

FAULT_RE='exceeds the available context size|no usable device|upload failed|spilling|segmentation|double free|abort|terminate called|out of memory|OOM|CUDA error'
stamp() { echo "host: load $(awk '{print $1}' /proc/loadavg)  $(grep MemAvailable /proc/meminfo | tr -s ' ')"; }
say()   { echo "$@" | tee -a "$LOG"; }

# --- HTTP/JSON helper (python3 in the image; wget, not curl) -----------------
PY=/tmp/h1162_util.py
cat > "$PY" <<'PYEOF'
import json, sys

def mkprefix(corpus, start, n, out):
    text = open(corpus, encoding="utf-8").read()
    if not text:
        raise SystemExit("empty corpus")
    s = int(start) % len(text); n = int(n)
    with open(out, "w", encoding="utf-8") as f:
        f.write((text + text)[s:s + n])   # wrap-safe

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
        print("%d %d %d %.4f %d %.4f %.4f %s" % (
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

cmd = sys.argv[1]
if   cmd == "mkprefix": mkprefix(*sys.argv[2:6])
elif cmd == "mkbody":   mkbody(*sys.argv[2:7])
elif cmd == "mktokreq": mktokreq(*sys.argv[2:4])
elif cmd == "mktext2":  mktext2(*sys.argv[2:6])
elif cmd == "parse":    parse(sys.argv[2])
elif cmd == "tokcount": tokcount(sys.argv[2])
PYEOF

say "== h1162 multi-slot warm reuse (--parallel $NP)  rev=$REV  ONE process, ONE 27B load =="
say "  $(stamp)"
[ -f "$M27" ]    || { say "!! missing model $M27"; exit 1; }
[ -f "$CORPUS" ] || { say "!! missing corpus $CORPUS"; exit 1; }
command -v wget    >/dev/null 2>&1 || { say "!! no wget in image"; exit 1; }
command -v python3 >/dev/null 2>&1 || { say "!! no python3 in image"; exit 1; }

FOLLOW=/tmp/h1162_follow.txt
cat > "$FOLLOW" <<'EOF'
Follow-up question: considering everything above, which single next step would you recommend first, and why? Answer in two short paragraphs, and keep it concise.
EOF
say "  follow-up: $FOLLOW bytes=$(wc -c < "$FOLLOW")"

# --- start the server (one load, --parallel N, non-unified KV) ---------------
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
    say "!! server not ready (load failed / OOM?)"; tail -30 "$SRVLOG" | sed 's/^/   /' | tee -a "$LOG"
    say "!! OOM BRANCH: the multi-slot product ceiling may be < N=$NP"; exit 1
fi

# n_slots / n_ctx_slot / kv_unified readout
grep -aE "n_slots|n_ctx_slot|kv_unified|cache-ram|n_parallel" "$SRVLOG" | head -6 | sed 's/^/    /' | tee -a "$LOG"
NCTX_SLOT=$(grep -aoE "n_ctx_slot = [0-9]+" "$SRVLOG" | head -1 | grep -oE "[0-9]+")
NSLOTS=$(grep -aoE "n_slots = [0-9]+" "$SRVLOG" | head -1 | grep -oE "[0-9]+")
KVU=$(grep -aoE "kv_unified = '[a-z]+'" "$SRVLOG" | head -1 | grep -oE "[a-z]+'$" | tr -d "'")
[ -n "${NCTX_SLOT:-}" ] || NCTX_SLOT=$(( NC / NP ))
[ -n "${NSLOTS:-}" ]    || NSLOTS=$NP
LIMIT=$(( NCTX_SLOT - 200 ))
say "  ==> n_slots=$NSLOTS  n_ctx_slot=$NCTX_SLOT  kv_unified='${KVU:-?}'  prefix LIMIT=$LIMIT tok  (n_ctx=$NC, N=$NP)"

post() { wget -q -O "$3" --timeout="$4" --tries=1 \
         --header='Content-Type: application/json' --post-file="$2" "$1" 2>"$3.err"
         echo $?; }

# --- build + size N independent prefixes (fit under the per-slot ctx) --------
CBYTES=$(wc -c < "$CORPUS")
SPACING=$(( CBYTES / NP ))
say "  corpus=$CBYTES bytes  N=$NP  slice spacing=$SPACING chars  base len=$PREFIX_CHARS"
declare -a PREF
for S in $(seq 0 $((NP-1))); do
    ST=$(( S * SPACING ))
    PF="/tmp/h1162_s${S}p1.txt"
    python3 "$PY" mkprefix "$CORPUS" "$ST" "$PREFIX_CHARS" "$PF"
    TQ="$OUT/h1162_tokreq_s$S.$REV.json"; python3 "$PY" mktokreq "$PF" "$TQ"
    TK="$OUT/h1162_tok_s$S.$REV.json"
    rc=$(post "http://127.0.0.1:$PORT/tokenize" "$TQ" "$TK" 120)
    ntok=$(python3 "$PY" tokcount "$TK")
    # truncate if the slice is denser than budget (re-slice from same start)
    if [ "$ntok" != NA ] && [ "$ntok" -gt "$LIMIT" ]; then
        newlen=$(( PREFIX_CHARS * LIMIT / ntok * 95 / 100 ))
        [ "$newlen" -lt 256 ] && newlen=256
        python3 "$PY" mkprefix "$CORPUS" "$ST" "$newlen" "$PF"
        python3 "$PY" mktokreq "$PF" "$TQ"
        rc=$(post "http://127.0.0.1:$PORT/tokenize" "$TQ" "$TK" 120)
        ntok=$(python3 "$PY" tokcount "$TK")
        say "  [prefix slot$S] offset=$ST TRUNCATED to $newlen chars -> $ntok tokens (LIMIT=$LIMIT)"
    else
        say "  [prefix slot$S] offset=$ST chars=$PREFIX_CHARS -> $ntok tokens (LIMIT=$LIMIT, gen=$NGEN+follow-up)"
    fi
    PREF[$S]="$PF"
done

# fire one completion; sets globals ID CN PN PMS GN GMS TPS STOP WALL; logs it
run_req() { # $1=tag  $2=bodyfile  $3=respfile
    local t0 t1 rc out
    t0=$(date +%s.%N)
    rc=$(post "http://127.0.0.1:$PORT/completion" "$2" "$3" 1800)
    t1=$(date +%s.%N); WALL=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.0f",(b-a)*1000}')
    out="$(python3 "$PY" parse "$3")"
    read -r ID CN PN PMS GN GMS TPS STOP <<< "$out"
    say "  [$1] rc=$rc id_slot=$ID wall=${WALL}ms cache_n=$CN prompt_n=$PN prompt_ms=$PMS pred_n=$GN pred_ms=$GMS pred_tps=$TPS stop=$STOP  $(stamp)"
    if [ "$rc" != 0 ]; then say "!! $1 failed rc=$rc"; tail -12 "$3" 2>/dev/null | sed 's/^/   /' | tee -a "$LOG"; fi
}

# --- turn 1 on each slot (COLD, pins id_slot) -------------------------------
declare -a ID1 CN1 PN1 PMS1 W1 R1
for S in $(seq 0 $((NP-1))); do
    B="$OUT/h1162_body_s${S}t1.$REV.json"; python3 "$PY" mkbody "${PREF[$S]}" "$NGEN" true "$S" "$B"
    R="$OUT/h1162_resp_s${S}t1.$REV.json"; run_req "s${S}-turn1" "$B" "$R"
    ID1[$S]=$ID; CN1[$S]=$CN; PN1[$S]=$PN; PMS1[$S]=$PMS; W1[$S]=$WALL; R1[$S]=$R
done

# --- turn 2 on each slot: prefix + its OWN gen + follow-up, same slot -------
declare -a PN2 CN2 W2 ID2 TPS2
for S in $(seq 0 $((NP-1))); do
    P2="/tmp/h1162_s${S}p2.txt"; python3 "$PY" mktext2 "${PREF[$S]}" "${R1[$S]}" "$FOLLOW" "$P2"
    B="$OUT/h1162_body_s${S}t2.$REV.json"; python3 "$PY" mkbody "$P2" "$NGEN" true "$S" "$B"
    R="$OUT/h1162_resp_s${S}t2.$REV.json"; run_req "s${S}-turn2" "$B" "$R"
    ID2[$S]=$ID; CN2[$S]=$CN; PN2[$S]=$PN; W2[$S]=$WALL; TPS2[$S]=$TPS
done

# --- attestation (real card, not MOCK) -------------------------------------
say "--- launcher attestation ---"
if grep -aq 'MOCK launcher' "$SRVLOG"; then say "  !! MOCK LAUNCHER — no card compute; DISCARD this run"; fi
grep -a 'hlthunk launcher: card' "$SRVLOG" | head -1 | sed 's/^/   /' | tee -a "$LOG"
grep -aE "$FAULT_RE" "$SRVLOG" | tail -3 | sed 's/^/   FAULT: /' | tee -a "$LOG"

# --- request table ----------------------------------------------------------
say "--- request table (N=$NP, n_ctx_slot=$NCTX_SLOT, kv_unified='${KVU:-?}') ---"
printf "  %-10s %-7s %-9s %-8s %-11s %s\n" request id_slot prompt_n cache_n prompt_ms wall_ms | tee -a "$LOG"
row() { printf "  %-10s %-7s %-9s %-8s %-11s %s\n" "$1" "$2" "$3" "$4" "$5" "$6" | tee -a "$LOG"; }
for S in $(seq 0 $((NP-1))); do
    row "s${S}-turn1" "${ID1[$S]}" "${PN1[$S]}" "${CN1[$S]}" "${PMS1[$S]}" "${W1[$S]}"
    row "s${S}-turn2" "${ID2[$S]}" "${PN2[$S]}" "${CN2[$S]}" "pred_tps=${TPS2[$S]}" "${W2[$S]}"
done

# --- per-slot decision ------------------------------------------------------
say "--- decision (turn-2 prompt_n vs turn-1 prompt_n per slot; falsifier = >= 90 %) ---"
decide() { # $1=slot $2=p1 $3=p2 $4=cn2 $5=wall
    awk -v s="$1" -v p1="$2" -v p2="$3" -v cn2="$4" -v w2="$5" '
    BEGIN {
        if (p1 ~ /NA/ || p2 ~ /NA/) { printf "  slot%s: INSUFFICIENT (missing timings)\n", s; exit }
        thr = 0.9 * p1;
        if (p2 >= thr)
            printf "  slot%s turn2: COLD  prompt_n=%d >= 90%% of turn1 %d  cache_n=%d wall=%dms -> FALSIFIER (no reuse)\n", s, p2, p1, cn2, w2;
        else
            printf "  slot%s turn2: WARM  prompt_n=%d vs turn1 %d (%.1f%% re-eval)  cache_n=%d wall=%dms -> own prefix reused\n", s, p2, p1, 100.0*p2/p1, cn2, w2;
    }' | tee -a "$LOG"
}
NWARM=0
for S in $(seq 0 $((NP-1))); do
    decide "$S" "${PN1[$S]}" "${PN2[$S]}" "${CN2[$S]}" "${W2[$S]}"
    if [ "${PN2[$S]:-NA}" != NA ] && awk -v a="${PN2[$S]}" -v b="${PN1[$S]}" 'BEGIN{exit !(a < 0.9*b)}'; then
        NWARM=$((NWARM+1))
    fi
done

if [ "$NWARM" = "$NP" ]; then
    say "  DECISION: SCALES — all $NP/$NP slots warm on turn-2 (per-slot prompt_n ~ follow-up only). n_ctx_slot=$NCTX_SLOT (ctx split = floor($NC/$NP) rounded up to 256)."
elif [ "$NWARM" = 0 ]; then
    say "  DECISION: NO REUSE AT N=$NP — no slot warmed; each turn-2 paid a fill. Ceiling is below this N."
else
    say "  DECISION: PARTIAL — $NWARM/$NP slots warm; $((NP-NWARM)) did not. See per-slot lines; ceiling needs the next-lower N."
fi

say "  server log: $SRVLOG"
say "== h1162 done (N=$NP) =="
exit 0
