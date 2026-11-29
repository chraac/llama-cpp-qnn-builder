#!/bin/bash
# h1111 -- does concurrent serving amortise the per-token full pass?
#
# Question (h1102/h1111): llama-server's --parallel N puts N sequences in one
# llama_context. h1081 measured decode as a per-token FULL pass (tg1 == tg128),
# so N sequences batched into one decode pass could raise aggregate decode
# throughput even if each slot's latency is unchanged.
#
# DECISION: sum_decode (the sum of timings.predicted_per_second over the N
# requests) at --parallel 4 rising > 1.18 % over --parallel 1, with NO slot's
# decode below (N=1 mean decode) * (1 - 1.18 %), -> serving amortises through
# batching. Flat or negative sum_decode -> the per-token full pass leaves no
# idle lane. DECODE is the primary metric. prompt_ms is reported per request
# and averaged into the CSV so prefill is visible and wall_s is never mistaken
# for decode.
#
# Per arm (arg 1 = 1b | 27b): for each N in the arm's list, (re)start
#   ./llama-server -m <model> -ngl 99 -nkvo -c $((4608*N)) --parallel N \
#       --host 127.0.0.1 --port 8099
# -c is the TOTAL KV pool and llama-context divides it by n_parallel when
# kv_unified is off (it is, for an explicit --parallel), so -c 4608*N gives
# every slot exactly 4608 tokens. n_parallel is fixed per process, so every N
# is a fresh server (and a fresh model load). Poll /health <= 180 s, warm with
# one tiny request, then fire N concurrent /completion requests (n_predict 32,
# temperature 0, cache_prompt false) against one shared prompt built from
# `seq 1 2000` (~4k tokens). Wall is launch -> last response.
#
# CSV row per cell:
#   arm,N,prompt_n,sum_decode,mean_decode,min_decode,max_decode,prompt_ms,wall_s,rc,host_load
# (sum_decode = Sigma timings.predicted_per_second; prompt_ms = mean per-request
# timings.prompt_ms). A host stamp (load/mem) sits on the log line beside it.
#
# ASSERT / FALLBACK: at N=4 the script logs an explicit PASS when rc=0,
# truncated=0 and timings.prompt_n is within +/-10 % of 4000. If the ~4k prompt
# is refused (rc != 0 / no timings), the cell is retried once with `seq 1 1000`
# and a `# FALLBACK ...` line is written into the CSV -- depth is never changed
# silently. Even with -c 4608*N this is a safety net.
#
# Loads: 1B arm N=1,2,4 -> 3 model loads; 27B arm N=1,4 -> 2 loads (a third
# 27B load risks the 14 GB host). The server is killed between N and arms.
#
# OPERATOR PRE-FLIGHT (on the dev box, before EACH arm; never kill a container):
#   until [ -z "$(ssh chraac@192.168.1.115 'docker ps --format {{.Names}}')" ]; do
#       echo "card busy, retry in 30 s"; sleep 30; done
#
# Runs INSIDE the device container (cwd /mnt/build_gaudi). Copy it into
# build_gaudi/ before run_device.sh or it is not shipped (h347, exit 127).
# The image has wget, not curl; python3 (present) parses the response JSON.
set -u

[ -d /mnt/build_gaudi ] || { echo "h1111: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1

ARM="${1:-}"
case "$ARM" in
    1b)  MODEL=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf; NLIST="1 2 4" ;;
    27b) MODEL=models/Qwen3.8-27B-q4.gguf;                               NLIST="1 4"   ;;
    *)   echo "usage: $0 {1b|27b}" >&2; exit 1 ;;
esac
[ -f "$MODEL" ] || { echo "h1111: missing $MODEL" >&2; exit 1; }

REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1111_${ARM}.$REV.log"; : > "$LOG"
CSV="$OUT/h1111_${ARM}.$REV.csv"
echo 'arm,N,prompt_n,sum_decode,mean_decode,min_decode,max_decode,prompt_ms,wall_s,rc,host_load' > "$CSV"

PORT=8099
EXPECT_TOKENS=4000
TOK_TOL=400                       # +/-10 % "approximately 4000"
PROMPT="$(seq 1 2000 | tr '\n' ' ')"
PROMPT_SMALL="$(seq 1 1000 | tr '\n' ' ')"
WARMBODY="$OUT/h1111_${ARM}_warm.$REV.json"
printf '{"prompt":"warmup","n_predict":1,"temperature":0,"cache_prompt":false,"stream":false}' > "$WARMBODY"

SPID=""
hostload() { awk '{print $1}' /proc/loadavg; }
stamp()    { echo "host: load $(hostload)  $(grep MemAvailable /proc/meminfo)"; }
say()      { echo "$@" | tee -a "$LOG"; }

stop_server() {
    if [ -n "${SPID:-}" ]; then
        kill "$SPID" 2>/dev/null
        wait "$SPID" 2>/dev/null
        sleep 2
        kill -9 "$SPID" 2>/dev/null
        SPID=""
    fi
    local j
    for j in $(seq 1 15); do
        (exec 3<>/dev/tcp/127.0.0.1/"$PORT") 2>/dev/null || return 0
        sleep 1
    done
    return 0
}
trap 'stop_server' EXIT
trap 'exit 130' INT TERM

start_server() { # $1 = N ; returns 0 once /health says ok
    local n="$1" ctx=$((4608 * n)) i body ok=0
    SRVLOG="$OUT/h1111_${ARM}_srv_N${n}.$REV.log"
    ./llama-server -m "$MODEL" -ngl 99 -nkvo -c "$ctx" --parallel "$n" \
        --host 127.0.0.1 --port "$PORT" > "$SRVLOG" 2>&1 &
    SPID=$!
    for i in $(seq 1 180); do
        body=$(wget -q -O - --timeout=5 --tries=1 "http://127.0.0.1:$PORT/health" 2>/dev/null)
        case "$body" in *'"ok"'*) ok=1; break;; esac
        kill -0 "$SPID" 2>/dev/null || break
        sleep 1
    done
    say "  [srv N=$n] ctx=$ctx (n_ctx_slot=$((ctx / n))) ready=$ok after ${i}s pid=$SPID  $(stamp)"
    grep -a 'n_ctx_slot' "$SRVLOG" | tail -1 | sed 's/^/    /' | tee -a "$LOG"
    return $((ok ? 0 : 1))
}

parse_resp() { # file -> "prompt_n predicted_per_second prompt_ms truncated"
    python3 - "$1" <<'PY' 2>/dev/null || echo "NA NA NA NA"
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    t = d.get("timings") or {}
    print("%d %.4f %.4f %d" % (int(t["prompt_n"]), float(t["predicted_per_second"]),
                               float(t.get("prompt_ms", 0.0)),
                               1 if d.get("truncated") else 0))
except Exception:
    print("NA NA NA NA")
PY
}

# run_cell N prompt tag -> sets C_RC C_PROMPT_N C_SUM C_MEAN C_MIN C_MAX
#                              C_PMS C_WALL C_TRUNC C_NOK
run_cell() {
    local n="$1" prompt="$2" tag="$3" i p pids=() body wrc
    local rcf pn ps pms tr
    local sum=0.0 pms_sum=0.0 nok=0 nfail=0 rc=0 trunc=0 prompt_n="" min="" max=""
    local t0 t1

    # warm THIS server once before the measured burst
    wget -q -O /dev/null --timeout=180 --tries=1 --header='Content-Type: application/json' \
        --post-file="$WARMBODY" "http://127.0.0.1:$PORT/completion" 2>/dev/null
    wrc=$?
    say "  [warm N=$n $tag] rc=$wrc  $(stamp)"

    body="$OUT/h1111_${ARM}_${tag}_body_N${n}.$REV.json"
    printf '{"prompt":"%s","n_predict":32,"temperature":0,"cache_prompt":false,"stream":false}' \
        "$prompt" > "$body"

    t0=$(date +%s.%N)
    for i in $(seq 1 "$n"); do
        ( wget -q -O "$OUT/h1111_${ARM}_${tag}_N${n}_r${i}.$REV.json" \
              --timeout=1200 --tries=1 --header='Content-Type: application/json' \
              --post-file="$body" "http://127.0.0.1:$PORT/completion" \
              2>"$OUT/h1111_${ARM}_${tag}_N${n}_r${i}.$REV.err"
          echo $? > "$OUT/h1111_${ARM}_${tag}_N${n}_r${i}.$REV.rc" ) &
        pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p"; done
    t1=$(date +%s.%N)

    for i in $(seq 1 "$n"); do
        rcf=$(cat "$OUT/h1111_${ARM}_${tag}_N${n}_r${i}.$REV.rc" 2>/dev/null || echo 1)
        read -r pn ps pms tr <<< "$(parse_resp "$OUT/h1111_${ARM}_${tag}_N${n}_r${i}.$REV.json")"
        say "    req $i: rc=$rcf prompt_n=$pn predicted_per_second=$ps prompt_ms=$pms truncated=$tr"
        if [ "$rcf" = 0 ] && [ "$pn" != NA ]; then
            sum=$(awk -v a="$sum" -v b="$ps" 'BEGIN{printf "%.4f", a+b}')
            pms_sum=$(awk -v a="$pms_sum" -v b="$pms" 'BEGIN{printf "%.4f", a+b}')
            nok=$((nok + 1)); trunc=$((trunc + tr))
            [ -z "$prompt_n" ] && prompt_n="$pn"
            if [ -z "$min" ]; then
                min="$ps"; max="$ps"
            else
                min=$(awk -v a="$min" -v b="$ps" 'BEGIN{print (b < a) ? b : a}')
                max=$(awk -v a="$max" -v b="$ps" 'BEGIN{print (b > a) ? b : a}')
            fi
        else
            nfail=$((nfail + 1))
            [ "$rc" = 0 ] && rc="${rcf:-1}"
        fi
    done

    if [ "$nfail" -gt 0 ]; then
        grep -aiE 'exceed|too large|out of context|error' "$SRVLOG" 2>/dev/null \
            | tail -3 | sed 's/^/    srv: /' | tee -a "$LOG"
    fi

    C_NOK="$nok"
    C_RC="$rc"
    C_TRUNC="$trunc"
    C_PROMPT_N="${prompt_n:-NA}"
    C_WALL=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.4f", b-a}')
    if [ "$nok" -gt 0 ]; then
        C_SUM=$(awk -v s="$sum" 'BEGIN{printf "%.4f", s}')
        C_MEAN=$(awk -v s="$sum" -v k="$nok" 'BEGIN{printf "%.4f", s/k}')
        C_PMS=$(awk -v s="$pms_sum" -v k="$nok" 'BEGIN{printf "%.4f", s/k}')
        C_MIN="$min"; C_MAX="$max"
    else
        C_SUM=NA; C_MEAN=NA; C_PMS=NA; C_MIN=NA; C_MAX=NA
    fi
}

emit_row() { # $1 = N
    echo "$ARM,$1,$C_PROMPT_N,$C_SUM,$C_MEAN,$C_MIN,$C_MAX,$C_PMS,$C_WALL,$C_RC,$(hostload)" \
        | tee -a "$CSV"
    say "  [cell $ARM N=$1] prompt_n=$C_PROMPT_N sum_decode=$C_SUM mean=$C_MEAN min=$C_MIN max=$C_MAX prompt_ms=$C_PMS wall_s=$C_WALL rc=$C_RC trunc=$C_TRUNC  $(stamp)"
}

assert_n4() { # $1 = used_fallback
    if [ "$1" = 1 ]; then
        say "  [assert N=4] FALLBACK depth=$C_PROMPT_N (original ~4k prompt refused) -- flagged in CSV"
        return
    fi
    if [ "$C_RC" != 0 ]; then
        say "  [assert N=4] FAIL: rc=$C_RC prompt_n=$C_PROMPT_N (no accepted ~4k prompt)"
        return
    fi
    case "$C_PROMPT_N" in
        ''|*[!0-9]*) say "  [assert N=4] FAIL: prompt_n=$C_PROMPT_N not numeric"; return ;;
    esac
    local lo=$((EXPECT_TOKENS - TOK_TOL)) hi=$((EXPECT_TOKENS + TOK_TOL))
    if [ "$C_PROMPT_N" -ge "$lo" ] && [ "$C_PROMPT_N" -le "$hi" ] && [ "$C_TRUNC" = 0 ]; then
        say "  [assert N=4] PASS: rc=0 truncated=0 prompt_n=$C_PROMPT_N (~$EXPECT_TOKENS +/-$TOK_TOL)"
    else
        say "  [assert N=4] NOTE: rc=0 truncated=$C_TRUNC prompt_n=$C_PROMPT_N (expected ~$EXPECT_TOKENS +/-$TOK_TOL; accepted but depth differs)"
    fi
}

say "== h1111 server --parallel probe arm=$ARM rev=$REV =="
say "  model=$MODEL  N=$NLIST  prompt_chars=${#PROMPT}  $(stamp)"

for n in $NLIST; do
    stop_server
    if ! start_server "$n"; then
        C_RC=2; C_PROMPT_N=NA; C_SUM=NA; C_MEAN=NA; C_MIN=NA; C_MAX=NA; C_PMS=NA
        C_WALL=NA; C_TRUNC=0; C_NOK=0
        emit_row "$n"
        say "  [cell $ARM N=$n] server did not become ready - skipped"
        continue
    fi

    used_fallback=0
    run_cell "$n" "$PROMPT" primary
    if [ "$C_RC" != 0 ] || [ "$C_NOK" = 0 ]; then
        prc="$C_RC"; ppn="$C_PROMPT_N"
        say "  [cell $ARM N=$n] primary ~4k prompt refused (rc=$prc prompt_n=$ppn); retrying with seq 1 1000"
        used_fallback=1
        run_cell "$n" "$PROMPT_SMALL" fallback
        echo "# FALLBACK arm=$ARM N=$n primary_refused_rc=$prc retried_prompt_tokens=$C_PROMPT_N" \
            | tee -a "$CSV"
    fi
    emit_row "$n"
    if [ "$n" = 4 ]; then assert_n4 "$used_fallback"; fi
done
stop_server

# decision summary over this arm's CSV (sum_decode = $4, mean = $5, min = $6)
awk -F, -v arm="$ARM" '
    /^#/ && /FALLBACK/ && /N=4/ { fb=1 }
    $1==arm && $2==1 { s1=$4; m1=$5 }
    $1==arm && $2==4 { s4=$4; mn4=$6 }
    END {
        if (fb) {
            print "  [decision] WARNING: N=4 used a FALLBACK prompt (depth differs from N=1) -- no verdict, see CSV"; exit
        }
        if (s1=="" || s4=="" || s1=="NA" || s4=="NA" || mn4=="NA" || m1=="NA") {
            print "  [decision] insufficient rows"; exit
        }
        dr=(s4/s1-1)*100; ds=(mn4/m1-1)*100
        printf "  [decision %s] sum_decode N=4 vs N=1: %+.2f%% (band +1.18%%); worst slot: %+.2f%% (band -1.18%%)\n", arm, dr, ds
        if (dr > 1.18 && ds >= -1.18) print "  -> serving amortises through batching: aggregate decode rose, no slot outside the band";
        else print "  -> flat/negative: the per-token full pass leaves no idle lane";
    }' "$CSV" | tee -a "$LOG"

say "== h1111 done arm=$ARM =="
