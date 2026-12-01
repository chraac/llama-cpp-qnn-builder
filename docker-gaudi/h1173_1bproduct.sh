#!/bin/bash
# h1173 -- the 1B as a fast product: a warm-turn ledger (one 1B Q8 server load).
#
# For P in {256, 2048, 8192}:
#   turn-1 COLD  cache_prompt=false, n_predict=64, greedy(temp 0) -> full prefill
#   turn-2 WARM  cache_prompt=true, strict prefix extension (= turn-1 prompt +
#                turn-1 generated content + follow-up) -> slot-0 KV reused
# Records per cell: prompt_n, cache_n, prompt_ms (TTFT), pred_tps, pred_ms
# (TPOT = pred_ms/pred_n), wall, load(1m).  Then reports R = 27B_warm_turn_wall /
# 1B_warm_turn_wall against the SAME-rev (21fab865e) 27B reference (h1170/h1172).
#
# Runs INSIDE the device container (cwd /mnt/build_gaudi).  A copy must live in
# build_gaudi/ (run_device.sh ships build_gaudi/ only).  Usage (dev host):
#   ./docker-gaudi/run_device.sh --host chraac@192.168.1.115 -- bash h1173_1bproduct.sh
set +u   # one-shot card run: an unforeseen empty var must degrade to "NA", never abort

[ -d /mnt/build_gaudi ] || { echo "h1173: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1

REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1173_1bproduct.$REV.log"
SRVLOG="$OUT/h1173_srv.$REV.log"
: > "$LOG"

M1B=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
CORPUS=h1133_corpus.txt
PORT=8099
NC=16640
NGEN=64

FAULT_RE='exceeds the available context size|no usable device|upload failed|spilling|segmentation|double free|abort|terminate called|out of memory|OOM|CUDA error|ggml_abort'
stamp() { echo "host: load $(awk '{print $1}' /proc/loadavg)  $(grep -m1 MemAvailable /proc/meminfo | tr -s ' ')"; }
say()   { echo "$@" | tee -a "$LOG"; }

# --- HTTP/JSON helper (python3 in the image; wget, not curl) -----------------
PY=/tmp/h1173_util.py
cat > "$PY" <<'PYEOF'
import json, sys

def mkprefix(corpus, start, n, out):
    text = open(corpus, encoding="utf-8").read()
    if not text: raise SystemExit("empty corpus")
    s = int(start) % len(text); n = int(n)
    with open(out, "w", encoding="utf-8") as f:
        f.write((text + text)[s:s + n])

def mkbody(textfile, n_predict, cache, id_slot, out):
    text = open(textfile, encoding="utf-8").read()
    body = {"prompt": text, "n_predict": int(n_predict), "temperature": 0,
            "cache_prompt": (cache == "true"), "id_slot": int(id_slot), "stream": False,
            "ignore_eos": True}   # fixed 64-token decode -> TPOT/wall comparable to the 27B (n_predict 64)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(body, f)

def mktokreq(textfile, out):
    text = open(textfile, encoding="utf-8").read()
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"content": text, "add_special": True}, f)

def parse(respfile):
    try:
        d = json.load(open(respfile, encoding="utf-8")); t = d.get("timings") or {}
        print("%d %d %d %.4f %d %.4f %.4f %s" % (
            int(d.get("id_slot", -1)), int(t.get("cache_n", -1)), int(t.get("prompt_n", -1)),
            float(t.get("prompt_ms", 0.0)), int(t.get("predicted_n", -1)),
            float(t.get("predicted_ms", 0.0)), float(t.get("predicted_per_second", 0.0)),
            str(d.get("stop_type", "-"))))
    except Exception:
        print("NA NA NA NA NA NA NA NA")

def content(respfile, out):
    try:
        d = json.load(open(respfile, encoding="utf-8"))
        with open(out, "w", encoding="utf-8") as f:
            f.write(d.get("content") or "")
    except Exception:
        with open(out, "w", encoding="utf-8") as f:
            f.write("")

def tokcount(tokfile):
    try:
        print(len(json.load(open(tokfile, encoding="utf-8"))["tokens"]))
    except Exception:
        print("NA")

cmd = sys.argv[1]
if   cmd == "mkprefix": mkprefix(*sys.argv[2:6])
elif cmd == "mkbody":   mkbody(*sys.argv[2:7])
elif cmd == "mktokreq": mktokreq(*sys.argv[2:4])
elif cmd == "parse":    parse(sys.argv[2])
elif cmd == "content":  content(*sys.argv[2:4])
elif cmd == "tokcount": tokcount(sys.argv[2])
PYEOF

say "== h1173 1B warm-turn ledger  rev=$REV  ONE 1B Q8 load =="
say "  $(stamp)"
[ -f "$M1B" ]    || { say "!! missing model $M1B"; exit 1; }
[ -f "$CORPUS" ] || { say "!! missing corpus $CORPUS"; exit 1; }
command -v wget    >/dev/null 2>&1 || { say "!! no wget in image"; exit 1; }
command -v python3 >/dev/null 2>&1 || { say "!! no python3 in image"; exit 1; }

cleanup() { if [ -n "${SPID:-}" ]; then kill "$SPID" 2>/dev/null; wait "$SPID" 2>/dev/null; sleep 2; kill -9 "$SPID" 2>/dev/null; fi; }
trap cleanup EXIT
trap 'exit 130' INT TERM

say "--- launching llama-server: 1B Q8 -ngl 99 -nkvo -c $NC --parallel 1 ---"
./llama-server -m "$M1B" -ngl 99 -nkvo -c "$NC" --host 127.0.0.1 --port "$PORT" \
    --parallel 1 > "$SRVLOG" 2>&1 &
SPID=$!
ready=0
for i in $(seq 1 180); do
    body=$(wget -q -O - --timeout=5 --tries=1 "http://127.0.0.1:$PORT/health" 2>/dev/null)
    case "$body" in *'"ok"'*) ready=1; break;; esac
    kill -0 "$SPID" 2>/dev/null || break
    sleep 1
done
say "  [srv] ready=$ready after ${i}s  pid=$SPID  $(stamp)"
if [ "$ready" != 1 ]; then
    say "!! server not ready"; tail -40 "$SRVLOG" | sed 's/^/   /' | tee -a "$LOG"; exit 1
fi
grep -aE "n_slots|n_ctx_slot|kv_unified" "$SRVLOG" | head -4 | sed 's/^/    /' | tee -a "$LOG"

post() { wget -q -O "$3" --timeout="$4" --tries=1 \
         --header='Content-Type: application/json' --post-file="$2" "$1" 2>"$3.err"
         echo $?; }

CBYTES=$(wc -c < "$CORPUS")
LIMIT=$(( NC - 128 ))

# fit a corpus slice so its token count converges to ~= target (never above it),
# report the actual token count (same fitter as h1170/h1141).
fitprefix() { # $1=start $2=target_tok $3=outfile -> echoes token count
    local st="$1" tgt="$2" pf="$3" chars ntok newlen iter=0
    [ "$tgt" -gt "$LIMIT" ] && tgt=$LIMIT
    [ "$tgt" -lt 64 ] && tgt=64
    chars=$(( tgt * 5 )); [ "$chars" -gt "$(( 2 * CBYTES ))" ] && chars=$(( 2 * CBYTES ))
    local tq="$OUT/h1173_tq.$REV.json" tk="$OUT/h1173_tk.$REV.json"
    while : ; do
        python3 "$PY" mkprefix "$CORPUS" "$st" "$chars" "$pf"
        python3 "$PY" mktokreq "$pf" "$tq"; post "http://127.0.0.1:$PORT/tokenize" "$tq" "$tk" 120 >/dev/null
        ntok=$(python3 "$PY" tokcount "$tk")
        iter=$((iter+1)); [ "$iter" -ge 6 ] && break
        [ "$ntok" = NA ] && break
        if [ "$ntok" -gt "$tgt" ]; then
            newlen=$(( chars * tgt / ntok * 95 / 100 )); [ "$newlen" -ge "$chars" ] && newlen=$(( chars * 9 / 10 ))
        elif [ "$ntok" -lt $(( tgt * 90 / 100 )) ]; then
            newlen=$(( chars * tgt / ntok * 99 / 100 )); [ "$newlen" -gt "$(( 2 * CBYTES ))" ] && newlen=$(( 2 * CBYTES ))
            [ "$newlen" -le "$chars" ] && break
        else
            break
        fi
        [ "$newlen" -lt 64 ] && newlen=64
        chars=$newlen
    done
    echo "$ntok"
}

FOLLOW=/tmp/h1173_follow.txt
cat > "$FOLLOW" <<'EOF'
Follow-up question: considering everything above, which single next step would you recommend first, and why? Answer in two concise paragraphs.
EOF

declare -a RP RCN RPN RTTFT RTPOT RWALL WCN WPN WTTFT WTPOT WWALL REUSE
idx=0
for P in 256 2048 8192; do
    TXT="/tmp/h1173_p${P}.txt"
    [ "$P" -gt "$LIMIT" ] && { say "  [P=$P] SKIP: exceeds LIMIT=$LIMIT"; continue; }
    st=$(( idx * 17000 )); ntok=$(fitprefix "$st" "$P" "$TXT")

    # --- cold turn-1 (cache off) ---
    BC="$OUT/h1173_body_cold_p${P}.$REV.json"; python3 "$PY" mkbody "$TXT" "$NGEN" false 0 "$BC"
    RC_="$OUT/h1173_resp_cold_p${P}.$REV.json"
    t0=$(date +%s.%N); rc=$(post "http://127.0.0.1:$PORT/completion" "$BC" "$RC_" 1800); t1=$(date +%s.%N)
    CW=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.0f",(b-a)*1000}')
    read -r cid ccn cpn cpms cgn cgms ctps cstop <<< "$(python3 "$PY" parse "$RC_")"
    ctpot=$(awk -v m="$cgms" -v n="$cgn" 'BEGIN{printf "%.2f",(n>0)? m/n:0}')
    say "  [P=$P COLD t1] rc=$rc id_slot=$cid prompt_n=$cpn (target=$ntok) cache_n=$ccn prompt_ms=$cpms TTFT pred_n=$cgn pred_ms=$cgms TPOT=$ctpot wall=${CW}ms  $(stamp)"

    # --- warm turn-2 (cache on, strict prefix extension) ---
    GEN="$OUT/h1173_gen_p${P}.$REV.txt"; python3 "$PY" content "$RC_" "$GEN"
    P2="/tmp/h1173_p${P}_t2.txt"; cat "$TXT" "$GEN" "$FOLLOW" > "$P2"
    BW_="$OUT/h1173_body_warm_p${P}.$REV.json"; python3 "$PY" mkbody "$P2" "$NGEN" true 0 "$BW_"
    RW_="$OUT/h1173_resp_warm_p${P}.$REV.json"
    t0=$(date +%s.%N); rc=$(post "http://127.0.0.1:$PORT/completion" "$BW_" "$RW_" 1800); t1=$(date +%s.%N)
    WW=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.0f",(b-a)*1000}')
    read -r wid wcn wpn wpms wgn wgms wtps wstop <<< "$(python3 "$PY" parse "$RW_")"
    wtpot=$(awk -v m="$wgms" -v n="$wgn" 'BEGIN{printf "%.2f",(n>0)? m/n:0}')

    # falsifier (reuse): turn-2 prompt_n >= 90 % of turn-1 prompt_n -> no warm reuse
    frac=NA; reuse="NA"
    if [ "$wpn" != NA ] && [ "$cpn" != NA ] && [ "$cpn" -gt 0 ] 2>/dev/null; then
        frac=$(awk -v a="$wpn" -v b="$cpn" 'BEGIN{printf "%.3f", a/b}')
        if awk -v f="$frac" 'BEGIN{exit !(f>=0.90)}'; then reuse="WARN-NO-REUSE"; else reuse="WARM-REUSE"; fi
    fi
    say "  [P=$P WARM t2] rc=$rc id_slot=$wid prompt_n=$wpn cache_n=$wcn prompt_ms=$wpms TTFT pred_n=$wgn pred_ms=$wgms TPOT=$wtpot wall=${WW}ms  <- $reuse (prompt_n/turn1=$frac)"

    RP[$idx]=$P; RCN[$idx]=$ccn; RPN[$idx]=$cpn; RTTFT[$idx]=$cpms; RTPOT[$idx]=$ctpot; RWALL[$idx]=$CW
    WCN[$idx]=$wcn; WPN[$idx]=$wpn; WTTFT[$idx]=$wpms; WTPOT[$idx]=$wtpot; WWALL[$idx]=$WW; REUSE[$idx]=$reuse
    idx=$((idx+1))
done

# ============================================================================
# teardown + attestation
# ============================================================================
say ""
say "--- teardown: stopping server ---"
kill "$SPID" 2>/dev/null; wait "$SPID" 2>/dev/null; sleep 2; SPID=
say "--- launcher attestation ---"
if grep -aq 'MOCK launcher' "$SRVLOG"; then say "  !! MOCK LAUNCHER - no card compute; DISCARD"; fi
grep -a 'hlthunk launcher: card' "$SRVLOG" | head -1 | sed 's/^/   /' | tee -a "$LOG"
grep -aE "$FAULT_RE" "$SRVLOG" | tail -5 | sed 's/^/   FAULT: /' | tee -a "$LOG"

# ============================================================================
# decision: 1B/27B tradeoff line (R = 27B_warm_turn / 1B_warm_turn)
# 27B reference, SAME rev 21fab865e (h1170_serving/h1172): cold-decode TPOT and
# an 8K warm-TTFT floor. A 27B warm turn = small warm TTFT + n_predict*TPOT@P.
# ============================================================================
say ""
say "=== h1173 decision: 1B ledger + 27B/1B ratio ==="
say "  27B(ref 21fab865e h1170/h1172): cold TPOT 73.44 / 87.38 / 168.78 ms/tok at P=256/2048/8192; warm 8K TTFT=338ms"
say "  (27B warm-turn wall(P) = 0.064*TPOT(P)*1000 + warm_TTFT(P); warm_TTFT~0.05/0.10/0.338 s)"
say ""
say "  P     | 1B COLD TTFT | 1B COLD TPOT | 1B WARM TTFT | 1B WARM TPOT | 1B WARM WALL | 27B WARM WALL | R=27B/1B | reuse"
for k in "${!RP[@]}"; do
    P=${RP[$k]}
    case "$P" in
        256)  t27=73.44;  ttft27=0.05 ;;
        2048) t27=87.38;  ttft27=0.10 ;;
        8192) t27=168.78; ttft27=0.338 ;;
        *)    t27=NA;    ttft27=0 ;;
    esac
    if [ "$t27" != NA ]; then
        w27=$(awk -v t="$t27" -v f="$ttft27" 'BEGIN{printf "%.2f", 0.064*t + f}')  # seconds
        w27ms=$(awk -v w="$w27" 'BEGIN{printf "%.0f", w*1000}')
        R=$(awk -v a="$w27ms" -v b="${WWALL[$k]}" 'BEGIN{printf "%.2f",(b>0)? a/b:0}')
        rstr="${R}x"
    else
        w27ms=NA; rstr=NA
    fi
    say "  ${P}   | ${RTTFT[$k]}ms | ${RTPOT[$k]}ms/tok | ${WTTFT[$k]}ms | ${WTPOT[$k]}ms/tok | ${WWALL[$k]}ms | ${w27ms}ms | ${rstr} | ${REUSE[$k]}"
done
say ""
# product falsifier: 1B warm-turn wall >= half the 27B's similar-P wall -> not a latency product
say "  product falsifier (1B warm wall >= 0.5x 27B warm wall => not a latency product):"
for k in "${!RP[@]}"; do
    case "${RP[$k]}" in
        256) t27=73.44; ttft27=0.05 ;;
        2048) t27=87.38; ttft27=0.10 ;;
        8192) t27=168.78; ttft27=0.338 ;;
        *) t27=NA; ttft27=0 ;;
    esac
    [ "$t27" = NA ] && continue
    w27ms=$(awk -v t="$t27" -v f="$ttft27" 'BEGIN{printf "%.0f", 0.064*t*1000 + f*1000}')
    v=$(awk -v a="${WWALL[$k]}" -v b="$w27ms" 'BEGIN{printf "%.2f",(b>0)? a/b:0}')
    if awk -v x="$v" 'BEGIN{exit !(x>=0.5)}'; then verdict="FAILS (1B >= half 27B)"; else verdict="PASSES (1B < half 27B)"; fi
    say "    P=${RP[$k]}: 1B/27B warm-wall = ${v}x -> $verdict"
done
say ""
say "  server log: $SRVLOG"
say "== h1173_1bproduct done (rev=$REV) =="
exit 0
