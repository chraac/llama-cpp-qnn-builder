#!/bin/bash
# h1217 -- device-KV vs host-KV serving, ONE ARM (parameterized copy of
# docker-gaudi/h1170_serving.sh: warm 4 slots, K=1/2/4 bursts, co-execution,
# K=1 text sha). Arm: $1 = host -> -nkvo (host KV, the serving default) |
# device -> -kvo (device KV; KV + GDN claims on device). Same prompts, -c 33792
# --parallel 4, ~2K slot prefixes. Runs INSIDE the container (cwd /mnt/build_gaudi).
# h1170 + h1171 + h1172 + h1179 -- the never-run serving campaign, ONE 27B server load.
#
# One llama-server (--parallel 4, -nkvo host KV, --cache-ram 0) under
# GGML_GAUDI_LAUNCH_TIMING=1 serves every arm:
#   h1172  cold TTFT/TPOT sweep P=256/2048/8192 + one warm-TTFT datum
#   h1179  (item1) cold-vs-warm greedy sha256 of 64 ids (same prompt, cache off/on)
#   h1170  K=1/2/4 concurrent bursts -> aggregate = sum_gen*1000/burst_wall
#   h1171  [gaudi-timing] wait block (teardown; aggregate over the process)
#   h1179  (item2) solo-vs-K4 concurrent greedy sha256 of 64 ids
#
# n_ctx_slot = -c / --parallel.  -c 33792 --parallel 4 -> 8448/slot: fits P=8192+64
# AND keeps 4 slots for K=4, so ONE load covers the whole campaign (the grant is
# 1 x 27B).  Host KV ~2x the -c 16640 footprint (~2 GiB host); weights on device.
#
# Co-execution proof (h1170): coexec_ratio = K*burst_wall / sum(per-slot predicted_ms)
#   == burst_wall / mean(predicted_ms).  ~1 = the K decode windows overlap (batched);
#   ~K = the K requests merely queued (serialised).  (Task labels: ~1 concurrent, ~K queued.)
#
# Runs INSIDE the device container (cwd /mnt/build_gaudi).  A copy must live in
# build_gaudi/ (run_device.sh ships build_gaudi/ only).  Usage (host):
#   ./docker-gaudi/run_device.sh --host chraac@192.168.1.115 -- bash h1170_serving.sh
set +u   # one-shot card run: an unforeseen empty var must degrade to "NA", never abort the campaign

[ -d /mnt/build_gaudi ] || { echo "h1170: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1

# h1217 -- arm selector. The ONLY change vs the committed h1170_serving.sh is
# the KV regime; h1172's TTFT ledger is guarded OFF (not this decision, and its
# P=8192 prefill load-depresses the K cells). llama-server -nkvo is a BOOLEAN
# (common/arg.cpp:2411; handler_bool does not consume a following value), so a
# literal "-nkvo 0" aborts arg parse -- device KV is the POSITIVE -kvo (==
# omit -nkvo). "-nkvo 0" is llama-bench numeric syntax, not the server's.
ARM="${1:-host}"
case "$ARM" in
    host)   KVFLAG="-nkvo"; KVDESC="host KV (-nkvo)"   ;;
    device) KVFLAG="-kvo";  KVDESC="device KV (-kvo)"  ;;
    *) echo "h1217: arm must be host|device (got '$ARM')" >&2; exit 2 ;;
esac

REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1217_serving_${ARM}.$REV.log"
SRVLOG="$OUT/h1217_srv_${ARM}.$REV.log"
: > "$LOG"

M27=models/Qwen3.8-27B-q4.gguf
CORPUS=h1133_corpus.txt
PORT=8099
NP=4
NC=33792           # --parallel 4 -> n_ctx_slot 8448 (fits P=8192+64)
NGEN=64
PREFIX_CHARS=8000  # ~2000 tok per warm slot

export GGML_GAUDI_LAUNCH_TIMING=1   # h1171 buckets (also brackets the product arms; ratios are the assert)

FAULT_RE='exceeds the available context size|no usable device|upload failed|spilling|segmentation|double free|abort|terminate called|out of memory|OOM|CUDA error|ggml_abort'
stamp() { echo "host: load $(awk '{print $1}' /proc/loadavg)  $(grep -m1 MemAvailable /proc/meminfo | tr -s ' ')"; }
say()   { echo "$@" | tee -a "$LOG"; }

# --- HTTP/JSON helper (python3 in the image; wget, not curl) -----------------
PY=/tmp/h1170_util.py
cat > "$PY" <<'PYEOF'
import json, sys, hashlib

def mkprefix(corpus, start, n, out):
    text = open(corpus, encoding="utf-8").read()
    if not text: raise SystemExit("empty corpus")
    s = int(start) % len(text); n = int(n)
    with open(out, "w", encoding="utf-8") as f:
        f.write((text + text)[s:s + n])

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

def shatok(respfile):
    # "pred_n ntok sha" -- sha over the generated token ids (fallback: content)
    try:
        d = json.load(open(respfile, encoding="utf-8")); t = d.get("timings") or {}
        pn = int(t.get("predicted_n", -1))
        toks = d.get("tokens")
        if isinstance(toks, list) and len(toks) > 0:
            blob = json.dumps(toks, separators=(",", ":")).encode(); nt = len(toks)
        else:
            content = d.get("content") or ""; blob = ("C:" + content).encode(); nt = -1
        print("%d %d %s" % (pn, nt, hashlib.sha256(blob).hexdigest()))
    except Exception:
        print("NA NA NA")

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
elif cmd == "shatok":   shatok(sys.argv[2])
elif cmd == "tokcount": tokcount(sys.argv[2])
PYEOF

say "== h1217 arm=$ARM ($KVDESC)  rev=$REV  NP=$NP NC=$NC  ONE 27B load =="
say "  $(stamp)"
[ -f "$M27" ]    || { say "!! missing model $M27"; exit 1; }
[ -f "$CORPUS" ] || { say "!! missing corpus $CORPUS"; exit 1; }
command -v wget    >/dev/null 2>&1 || { say "!! no wget in image"; exit 1; }
command -v python3 >/dev/null 2>&1 || { say "!! no python3 in image"; exit 1; }

cleanup() { if [ -n "${SPID:-}" ]; then kill "$SPID" 2>/dev/null; wait "$SPID" 2>/dev/null; sleep 2; kill -9 "$SPID" 2>/dev/null; fi; }
trap cleanup EXIT
trap 'exit 130' INT TERM

say "--- launching llama-server: $KVFLAG -c $NC --parallel $NP --cache-ram 0 ($KVDESC) ---"
./llama-server -m "$M27" -ngl 99 $KVFLAG -c "$NC" --host 127.0.0.1 --port "$PORT" \
    --parallel "$NP" --cache-ram 0 > "$SRVLOG" 2>&1 &
SPID=$!
ready=0
for i in $(seq 1 420); do
    body=$(wget -q -O - --timeout=5 --tries=1 "http://127.0.0.1:$PORT/health" 2>/dev/null)
    case "$body" in *'"ok"'*) ready=1; break;; esac
    kill -0 "$SPID" 2>/dev/null || break
    sleep 1
done
say "  [srv] ready=$ready after ${i}s  pid=$SPID  $(stamp)"
if [ "$ready" != 1 ]; then
    say "!! server not ready (OOM at -c $NC?)"; tail -40 "$SRVLOG" | sed 's/^/   /' | tee -a "$LOG"
    exit 1
fi

grep -aE "n_slots|n_ctx_slot|kv_unified|cache-ram|n_parallel" "$SRVLOG" | head -6 | sed 's/^/    /' | tee -a "$LOG"
NCTX_SLOT=$(grep -aoE "n_ctx_slot = [0-9]+" "$SRVLOG" | head -1 | grep -oE "[0-9]+")
NSLOTS=$(grep -aoE "n_slots = [0-9]+" "$SRVLOG" | head -1 | grep -oE "[0-9]+")
KVU=$(grep -aoE "kv_unified = '[a-z]+'" "$SRVLOG" | head -1 | grep -oE "[a-z]+'$" | tr -d "'")
[ -n "${NCTX_SLOT:-}" ] || NCTX_SLOT=$(( NC / NP ))
[ -n "${NSLOTS:-}" ]    || NSLOTS=$NP
say "  ==> n_slots=$NSLOTS  n_ctx_slot=$NCTX_SLOT  kv_unified='${KVU:-?}'  (-c $NC / N=$NP)"

post() { wget -q -O "$3" --timeout="$4" --tries=1 \
         --header='Content-Type: application/json' --post-file="$2" "$1" 2>"$3.err"
         echo $?; }

# total generated tokens over the whole process (for h1171 calls/token)
TOTAL_GEN=0
addgen() { case "${1:-}" in ''|*[!0-9]*) return;; esac; TOTAL_GEN=$((TOTAL_GEN + $1)); }

# fit a corpus slice so its token count converges to ~= target (never above it),
# report the actual token count.  Iterates: scales down when over, up when >10%
# under (the corpus density is not uniform, and the 5-chars guess is only a start).
fitprefix() { # $1=start $2=target_tok $3=outfile  -> echoes token count
    local st="$1" tgt="$2" pf="$3" chars ntok newlen iter=0
    [ "$tgt" -gt "$LIMIT" ] && tgt=$LIMIT
    [ "$tgt" -lt 64 ] && tgt=64
    chars=$(( tgt * 5 )); [ "$chars" -gt "$(( 2 * CBYTES ))" ] && chars=$(( 2 * CBYTES ))
    local tq="$OUT/h1170_tq.$REV.json" tk="$OUT/h1170_tk.$REV.json"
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
            [ "$newlen" -le "$chars" ] && break     # cannot grow further; accept
        else
            break                                    # within [0.9*tgt, tgt]
        fi
        [ "$newlen" -lt 64 ] && newlen=64
        chars=$newlen
    done
    echo "$ntok"
}

CBYTES=$(wc -c < "$CORPUS")
LIMIT=$(( NCTX_SLOT - 128 ))

if [ "${H1217_H1172:-0}" = 1 ]; then  # h1217: h1172 TTFT ledger OFF for this campaign
# ============================================================================
# h1172 -- cold TTFT/TPOT sweep on slot 0
# ============================================================================
say ""
say "=== h1172: cold TTFT/TPOT sweep (slot 0, cache_prompt false, distinct prompts) ==="
declare -a H2_P H2_TTFT H2_TPOT H2_CN H2_PN H2_WALL H2_TXT
idx=0
for P in 256 2048 8192; do
    TXT="/tmp/h1172_p${P}.txt"
    [ "$P" -gt "$LIMIT" ] && { say "  [P=$P] SKIP: exceeds slot LIMIT=$LIMIT"; continue; }
    st=$(( idx * 17000 )); ntok=$(fitprefix "$st" "$P" "$TXT")
    B="$OUT/h1172_body_p${P}.$REV.json"; python3 "$PY" mkbody "$TXT" "$NGEN" false 0 "$B"
    R="$OUT/h1172_resp_p${P}.$REV.json"
    t0=$(date +%s.%N); rc=$(post "http://127.0.0.1:$PORT/completion" "$B" "$R" 1800); t1=$(date +%s.%N)
    WALL=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.0f",(b-a)*1000}')
    read -r id cn pn pms gn gms tps stop <<< "$(python3 "$PY" parse "$R")"
    tpot=$(awk -v m="$gms" -v n="$gn" 'BEGIN{printf "%.2f",(n>0)? m/n:0}')
    say "  [P=$P] rc=$rc id_slot=$id prompt_n=$pn (target ntok=$ntok) cache_n=$cn prompt_ms=$pms TTFT pred_n=$gn pred_ms=$gms TPOT=$tpot ms/tok wall=${WALL}ms  $(stamp)"
    H2_P[$idx]=$P; H2_TTFT[$idx]=$pms; H2_TPOT[$idx]=$tpot; H2_CN[$idx]=$cn; H2_PN[$idx]=$pn; H2_WALL[$idx]=$WALL; H2_TXT[$idx]=$TXT
    addgen "$gn"
    idx=$((idx+1))
done

# h1172 item 2 -- warm-TTFT floor: re-send the largest cold prompt cache-on (slot still holds it)
say ""
say "=== h1172: warm-TTFT datum (re-send P=8192 cache_prompt true; slot retains its KV) ==="
WTTFT=NA; WPN=NA; WCN=NA
if [ -f "/tmp/h1172_p8192.txt" ]; then
    B="$OUT/h1172_body_warmp8192.$REV.json"; python3 "$PY" mkbody "/tmp/h1172_p8192.txt" "$NGEN" true 0 "$B"
    R="$OUT/h1172_resp_warmp8192.$REV.json"
    rc=$(post "http://127.0.0.1:$PORT/completion" "$B" "$R" 1800)
    read -r id cn pn pms gn gms tps stop <<< "$(python3 "$PY" parse "$R")"
    WTTFT=$pms; WPN=$pn; WCN=$cn
    wh="WARM-HIT"; { [ "${cn:-0}" -gt 0 ] 2>/dev/null && [ "$pn" != NA ] && [ "${pn:-99999}" -lt 4096 ]; } 2>/dev/null || wh="WARN-NO-REUSE(prompt_n=$pn cache_n=$cn)"
    say "  [warm P=8192] rc=$rc prompt_n=$pn cache_n=$cn prompt_ms=$pms (warm TTFT floor) pred_n=$gn $wh"
    addgen "$gn"
else
    say "  [warm] NOT RUN: no P=8192 cold cell"
fi

fi  # end h1172 guard

# ============================================================================
# h1179 item 1 -- cold vs warm greedy sha256 (SAME prompt text; only cache differs)
# ============================================================================
say ""
say "=== h1179 (item1): cold-vs-warm sha256 of greedy 64 ids (identical prompt, cache off then on) ==="
T1179="/tmp/h1179_p.txt"
n1179=$(fitprefix 30000 2048 "$T1179")
say "  prompt ~$n1179 tok"
BC="$OUT/h1179_body_cold.$REV.json"; python3 "$PY" mkbody "$T1179" "$NGEN" false 0 "$BC"
RC="$OUT/h1179_resp_cold.$REV.json"; rcc=$(post "http://127.0.0.1:$PORT/completion" "$BC" "$RC" 1800)
read -r cid ccn cpn cpms cgn cgms ctps cstop <<< "$(python3 "$PY" parse "$RC")"
read -r ccgn ccnt ccsha <<< "$(python3 "$PY" shatok "$RC")"
addgen "$cgn"
BW_="$OUT/h1179_body_warm.$REV.json"; python3 "$PY" mkbody "$T1179" "$NGEN" true 0 "$BW_"
RW="$OUT/h1179_resp_warm.$REV.json"; rcw=$(post "http://127.0.0.1:$PORT/completion" "$BW_" "$RW" 1800)
read -r wid wcn wpn wpms wgn wgms wtps wstop <<< "$(python3 "$PY" parse "$RW")"
read -r wcgn wcnt wcsha <<< "$(python3 "$PY" shatok "$RW")"
addgen "$wgn"
say "  [cold] rc=$rcc prompt_n=$cpn cache_n=$ccn pred_n=$cgn sha=$ccsha (ntok=$ccnt)"
wh="WARM-HIT"; { [ "$wcn" -gt 0 ] 2>/dev/null && [ "$wpn" != NA ] && [ "$wpn" -lt 1024 ]; } 2>/dev/null || wh="WARN-NO-REUSE(prompt_n=$wpn cache_n=$wcn)"
say "  [warm] rc=$rcw prompt_n=$wpn cache_n=$wcn pred_n=$wgn sha=$wcsha (ntok=$wcnt)  <- $wh"
COLDWARM=NA
if [ "$ccgn" != NA ] && [ "$wgn" != NA ] && [ "$ccgn" -ge 60 ] && [ "$wgn" -ge 60 ] && [ "$ccsha" != "$(printf '' | sha256sum | cut -d' ' -f1)" ]; then
    if [ "$ccsha" = "$wcsha" ]; then COLDWARM=IDENTICAL; else COLDWARM=DIFFERENT; fi
else
    COLDWARM="INSUFFICIENT (non-empty guard failed)"
fi
say "  h1179 item1 DECISION: cold-vs-warm = $COLDWARM  (cold $ccsha / warm $wcsha)"

# ============================================================================
# h1170 -- warm all 4 slots, then K=1/2/4 concurrent bursts
# ============================================================================
say ""
say "=== h1170: warm 4 slots (h1162 machinery), then K=1/2/4 concurrent ==="
declare -a PREF BODY2
FOLLOW=/tmp/h1170_follow.txt
cat > "$FOLLOW" <<'EOF'
Follow-up question: considering everything above, which single next step would you recommend first, and why? Answer in two concise paragraphs.
EOF
CBYTES=$(wc -c < "$CORPUS"); SPACING=$(( CBYTES / NP ))
for S in $(seq 0 $((NP-1))); do
    ST=$(( S * SPACING )); PF="/tmp/h1170_s${S}p1.txt"
    python3 "$PY" mkprefix "$CORPUS" "$ST" "$PREFIX_CHARS" "$PF"
    B="$OUT/h1170_body_s${S}t1.$REV.json"; python3 "$PY" mkbody "$PF" "$NGEN" true "$S" "$B"
    R="$OUT/h1170_resp_s${S}t1.$REV.json"
    rc=$(post "http://127.0.0.1:$PORT/completion" "$B" "$R" 1800)
    read -r id cn pn pms gn gms tps stop <<< "$(python3 "$PY" parse "$R")"
    say "  [s$S-turn1] rc=$rc id_slot=$id prompt_n=$pn cache_n=$cn pred_tps=$tps"
    addgen "$gn"
    # turn-2 = prefix + own gen + follow-up
    P2="/tmp/h1170_s${S}p2.txt"
    python3 - "$PF" "$R" "$FOLLOW" "$P2" <<'PY2'
import json,sys
p=open(sys.argv[1]).read(); d=json.load(open(sys.argv[2])); f=open(sys.argv[3]).read()
open(sys.argv[4],"w").write(p + (d.get("content") or "") + f)
PY2
    B="$OUT/h1170_body_s${S}t2.$REV.json"; python3 "$PY" mkbody "$P2" "$NGEN" true "$S" "$B"
    R="$OUT/h1170_resp_s${S}t2.$REV.json"
    rc=$(post "http://127.0.0.1:$PORT/completion" "$B" "$R" 1800)
    read -r id cn pn pms gn gms tps stop <<< "$(python3 "$PY" parse "$R")"
    say "  [s$S-turn2] rc=$rc id_slot=$id prompt_n=$pn cache_n=$cn pred_tps=$tps (WARM if prompt_n small)"
    addgen "$gn"
    BODY2[$S]="$B"
done

# burst K requests simultaneously; sets BW, SUM_PMS, SUM_GEN, AGG, COEXEC
fire_K() { # $1=K $2=tag
    local K=$1 tag=$2 t0 t1 S rc p pids=()
    SUM_PMS=0; SUM_GEN=0
    t0=$(date +%s.%N)
    for S in $(seq 0 $((K-1))); do
        ( rc=$(post "http://127.0.0.1:$PORT/completion" "${BODY2[$S]}" "$OUT/h1170_resp_${tag}_s${S}.$REV.json" 1800)
          echo $rc > "$OUT/h1170_rc_${tag}_s${S}.$REV" ) &
        pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p"; done
    t1=$(date +%s.%N)
    BW=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f",(b-a)*1000}')
    for S in $(seq 0 $((K-1))); do
        read -r id cn pn pms gn gms tps stop <<< "$(python3 "$PY" parse "$OUT/h1170_resp_${tag}_s${S}.$REV.json")"
        rc=$(cat "$OUT/h1170_rc_${tag}_s${S}.$REV" 2>/dev/null || echo 1)
        say "  [$tag s$S] rc=$rc id_slot=$id prompt_n=$pn pred_n=$gn pred_ms=$gms pred_tps=$tps"
        SUM_PMS=$(awk -v a="$SUM_PMS" -v b="$gms" 'BEGIN{print a+b}')
        case "$gn" in ''|*[!0-9]*) ;; *) SUM_GEN=$((SUM_GEN + gn));; esac
    done
    AGG=$(awk -v g="$SUM_GEN" -v w="$BW" 'BEGIN{printf "%.3f",(w>0)? g*1000.0/w:0}')
    MEAN=$(awk -v s="$SUM_PMS" -v k="$K" 'BEGIN{printf "%.1f",(k>0)? s/k:0}')
    COEXEC=$(awk -v k="$K" -v w="$BW" -v sp="$SUM_PMS" 'BEGIN{printf "%.3f",(sp>0)? k*w/sp:0}')
    say "  [$tag] K=$K burst_wall=${BW}ms sum_gen=$SUM_GEN sum_pred_ms=$SUM_PMS mean_pred=${MEAN}ms aggregate_tps=$AGG coexec_ratio=$COEXEC"
    TOTAL_GEN=$((TOTAL_GEN + SUM_GEN))
}

fire_K 1 k1; AGG1=$AGG
_k1sha="$(python3 "$PY" shatok "$OUT/h1170_resp_k1_s0.$REV.json" 2>/dev/null | awk '{print $3}')"
say "  [k1-sha] K=1 burst slot0 token-sha=${_k1sha:-NA}  (the cross-arm text oracle at K=1)"
fire_K 2 k2; AGG2=$AGG
fire_K 4 k4; AGG4=$AGG

# ============================================================================
# h1179 item 2 -- solo vs K=4 concurrent greedy sha256 (same slot-0 continuation)
# ============================================================================
say ""
say "=== h1179 (item2): solo-vs-K4 sha256 of slot-0 greedy 64 ids (same warm continuation) ==="
RS="$OUT/h1179_resp_solo_s0.$REV.json"
rcs=$(post "http://127.0.0.1:$PORT/completion" "${BODY2[0]}" "$RS" 1800)
read -r sid scn spn spms sgn sgms stps sstop <<< "$(python3 "$PY" parse "$RS")"
read -r sgn2 snt ssha <<< "$(python3 "$PY" shatok "$RS")"
addgen "$sgn"
# concurrent: fire slot0 + slots1-3 together; capture slot0
pids=()
for S in 0 1 2 3; do
    ( rc=$(post "http://127.0.0.1:$PORT/completion" "${BODY2[$S]}" "$OUT/h1179_resp_conc_s${S}.$REV.json" 1800)
      echo $rc > "$OUT/h1179_rc_conc_s${S}.$REV" ) &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
read -r nid ncn npn npms ngn ngms ntps nstop <<< "$(python3 "$PY" parse "$OUT/h1179_resp_conc_s0.$REV.json")"
read -r ngn2 nnt nsha <<< "$(python3 "$PY" shatok "$OUT/h1179_resp_conc_s0.$REV.json")"
for S in 0 1 2 3; do read -r z1 z2 z3 z4 z5 z6 z7 z8 <<< "$(python3 "$PY" parse "$OUT/h1179_resp_conc_s${S}.$REV.json")"; addgen "$z5"; done
say "  [solo   s0] rc=$rcs prompt_n=$spn pred_n=$sgn sha=$ssha (ntok=$snt)"
say "  [K4conc s0] rc=$(cat "$OUT/h1179_rc_conc_s0.$REV") prompt_n=$npn pred_n=$ngn sha=$nsha (ntok=$nnt)"
SOLOCONC=NA
if [ "$sgn" != NA ] && [ "$ngn" != NA ] && [ "$sgn" -ge 60 ] && [ "$ngn" -ge 60 ]; then
    if [ "$ssha" = "$nsha" ]; then SOLOCONC=IDENTICAL; else SOLOCONC=DIFFERENT; fi
else
    SOLOCONC="INSUFFICIENT (non-empty guard failed)"
fi
say "  h1179 item2 DECISION: solo-vs-K4 = $SOLOCONC  (solo $ssha / conc $nsha)"

# ============================================================================
# teardown: capture the [gaudi-timing] block, then attest + decide
# ============================================================================
say ""
say "--- teardown: stopping server to flush the [gaudi-timing] block ---"
kill "$SPID" 2>/dev/null; wait "$SPID" 2>/dev/null; sleep 3; SPID=
say "--- launcher attestation ---"
if grep -aq 'MOCK launcher' "$SRVLOG"; then say "  !! MOCK LAUNCHER - no card compute; DISCARD"; fi
grep -a 'hlthunk launcher: card' "$SRVLOG" | head -1 | sed 's/^/   /' | tee -a "$LOG"
grep -aE "$FAULT_RE" "$SRVLOG" | tail -5 | sed 's/^/   FAULT: /' | tee -a "$LOG"

say ""
say "=== h1171: [gaudi-timing] wait block (process aggregate; teardown) ==="
grep -aE "gaudi-timing\] (--- )?[0-9]+ launches|gaudi-timing\] wait|gaudi-timing\] submit|gaudi-timing\] compute" "$SRVLOG" | head -8 | sed 's/^/   /' | tee -a "$LOG"
WAITLINE=$(grep -aE "gaudi-timing\] wait" "$SRVLOG" | tail -1)
WCALL=$(echo "$WAITLINE" | grep -oE "[0-9]+ calls" | grep -oE "[0-9]+")
WUSCALL=$(echo "$WAITLINE" | sed -nE 's/.*\(([0-9.]+) us\/call.*/\1/p')
if [ -n "${WCALL:-}" ] && [ "$WCALL" -gt 0 ] 2>/dev/null; then
    CPT=$(awk -v c="$WCALL" -v t="$TOTAL_GEN" 'BEGIN{printf "%.1f",(t>0)? c/t:0}')
    say "  h1171: wait ${WUSCALL} us/call, ${WCALL} calls over TOTAL_GEN=$TOTAL_GEN generated tokens -> ${CPT} wait-calls/token (process aggregate, mixes arms)"
    say "  NOTE: [gaudi-timing] dumps only at launcher teardown; K1-vs-K4 per-arm bucket isolation needs TWO processes and the grant is 1 x 27B -> aggregate only (see h1171 record)."
else
    say "  h1171: NOT RUN - no [gaudi-timing] wait line in server log (block absent)"
fi

# ---- decisions ----
say ""
say "=== h1170 decision: aggregate K=1/2/4 ==="
say "  agg1=${AGG1:-NA} agg2=${AGG2:-NA} agg4=${AGG4:-NA} tps"
if [ -n "${AGG1:-}" ] && [ -n "${AGG4:-}" ] && [ "${AGG1:-0}" != 0 ]; then
    R4=$(awk -v a="$AGG4" -v b="$AGG1" 'BEGIN{printf "%.2f", a/b}')
    say "  agg4/agg1 = ${R4}x  (1x=no batching, 4x=perfectly linear, between=amortised)"
fi

say ""
say "=== h1172 decision: NOT RUN in h1217 (TTFT ledger dropped; not this decision) ==="

say ""
say "=== h1179 decision ==="
say "  cold-vs-warm : $COLDWARM"
say "  solo-vs-K4   : $SOLOCONC"

say ""
say "  server log: $SRVLOG"
say "== h1170_serving done (rev=$REV) =="
exit 0
