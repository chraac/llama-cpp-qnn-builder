#!/bin/bash
# h1339 -- the 27B bf16 decode with the MME claim ON (merged into the pass) against the same
# model with the claim OFF: where the decode GEMV's time goes, and what the headroom is.
#
# The model is models/Qwen3.8-27B-auto.gguf (bf16, 54.6 GB). Its weights MUST be device-resident
# (h769: host-resident weights fail at the first MUL_MAT with `host map failed`), so the control
# is NOT the flagless default: it is GGML_GAUDI_WEIGHT_ON_DEVICE=1 with the claim knob off.
# `-lm none` is MANDATORY (the mmap path never calls set_tensor, so the weight stays on the host).
# ONE LOAD PER PROCESS/CONTAINER (the card host has 14 GB RAM; a load is ~90 s).
#
# Run INSIDE the device container, ONE arm per invocation:
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 --build-dir <tree> \
#       -- ./h1339_probe.sh <arm>
# run_device.sh does NOT ship scripts out of docker-gaudi/: copy this file into the tree first.
#
# ARMS
#   roff  release tree, UNTRACED rate, claim off      } -p 0 -n 128 -r 1, no -v:
#   ron   release tree, UNTRACED rate, claim on       } the product t/s row and nothing else
#   poff  profiling tree, product carrier, claim off  } profile CSV + perf logger + launch
#   pon   profiling tree, product carrier, claim on   } timing + l_pre + op trace, -v, 32 tokens
#   qoff  profiling tree, ONE OP PER PASS, claim off  } the same instruments plus Q8_TRACE;
#   qon   profiling tree, ONE OP PER PASS, claim on   } the per-op step table, 32 tokens
#   h1344 Item 0 -- the untraced A/B of the cap of 50 on the q4 27B, -p 0 -n 64 -r 3, no -v:
#   xbase   the product carrier, nothing set          } logs to h1344/; an r<K> suffix names a
#   xcap50  GGML_GAUDI_BATCH_CHUNKS=50                } repeat (xcap50r2), never overwriting a run
#   xcapN   the same at another cap (Item 1: xcap34, xcap57), untraced, -n 64 -r 3
#   tgate   the text gate for the cap of 50: P1_TOK=32 llama-cli -c 512, cap off and cap on
#
# ONE VARIABLE between off and on: the claim (GGML_GAUDI_MME_MUL_MAT=1 GGML_GAUDI_MME_STATIC_OPCODE=sfg
# GGML_GAUDI_MME_DT=bf16 GGML_GAUDI_MME_IN_PASS=1). The transport knobs are h1334's XPORT set and
# stay in BOTH arms. Never add GGML_GAUDI_MME_STREAM_SUBMIT (it binds compute0 a second time).
# The caches stay at their defaults (ON) in every arm.
#
# Judge by the log text, not the exit status: a device fault leaves a clean-looking tail.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1339: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1339"; mkdir -p "$OUT" || exit 1
M27="${M27:-models/Qwen3.8-27B-auto.gguf}"
[ -f "$M27" ] || { echo "h1339: model missing: $M27" >&2; exit 1; }
M27Q4="${M27Q4:-models/Qwen3.8-27B-q4.gguf}"
# h1342 close-out: the 1B regression rows (llama-bench pp32/tg16, both 1B models, one container).
M1BQ8="${M1BQ8:-models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf}"
M1BQ4="${M1BQ4:-models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf}"

ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault'

# h1334's transport set (the claim's engaging env), plus the device weights this model needs.
XPORT=( GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
        GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1 GGML_GAUDI_STAGING_CG=1
        GGML_GAUDI_BATCH_WAIT=words GGML_GAUDI_CCB_AREA=host_shared
        GGML_GAUDI_CS_TIMEOUT_S=900 GGML_GAUDI_CLAIM_SCOPED_DRAIN=1
        GGML_GAUDI_WEIGHT_ON_DEVICE=1 GGML_GAUDI_DEVICE_MAX_ALLOC_MB=12288 )
CLAIM=( GGML_GAUDI_MME_MUL_MAT=1 GGML_GAUDI_MME_STATIC_OPCODE=sfg
        GGML_GAUDI_MME_DT=bf16 GGML_GAUDI_MME_IN_PASS=1 )

ARM="${1:-}"
BASE=0
Q4=0
H1342=0
H1343=0
H1344=0
H1358=0
REPS=1
PP=0
B1=0
TAG=h1339
MODEL="$M27"
LM=none
case "$ARM" in
    roff)  N=128; VERB="";     EXTRA=() ;;
    ron)   N=128; VERB="";     EXTRA=( "${CLAIM[@]}" ) ;;
    # The product baseline for THIS model: device weights and nothing else. The pass cache stays on
    # (compose sets GGML_GAUDI_PASS_CACHE=1). The XPORT set is not in this arm because its
    # GGML_GAUDI_CLAIM_SCOPED_DRAIN=1 turns the prepared-pass cache off on its own
    # (gaudi-launch-hlthunk.cpp: pass_cache_on()), so `roff` is NOT the product default.
    # Untraced rates at one op per pass (the per-op profile arms carry the perf logger and the op
    # trace, which cost about 30 us per pass: with 1,857 passes per token their t/s is not a rate).
    rqoff) N=64;  VERB="";     EXTRA=( GGML_GAUDI_BATCH_CHUNKS=1 ) ;;
    rqon)  N=64;  VERB="";     EXTRA=( "${CLAIM[@]}" GGML_GAUDI_BATCH_CHUNKS=1 ) ;;
    rbase) N=128; VERB="";     BASE=1; EXTRA=() ;;
    pbase) N=32;  VERB="-v";   BASE=1; EXTRA=() ;;
    poff)  N=32;  VERB="-v";   EXTRA=() ;;
    pon)   N=32;  VERB="-v";   EXTRA=( "${CLAIM[@]}" ) ;;
    qbase) N=32;  VERB="-v";   BASE=1; EXTRA=( GGML_GAUDI_BATCH_CHUNKS=1 GGML_GAUDI_Q8_TRACE=1 ) ;;
    qoff)  N=32;  VERB="-v";   EXTRA=( GGML_GAUDI_BATCH_CHUNKS=1 GGML_GAUDI_Q8_TRACE=1 ) ;;
    qon)   N=32;  VERB="-v";   EXTRA=( "${CLAIM[@]}" GGML_GAUDI_BATCH_CHUNKS=1 GGML_GAUDI_Q8_TRACE=1 ) ;;
    # The q4 27B (the product model) on the DEFAULT route: no MME knob (the claim takes f16/bf16
    # weights only) and no device-weights knob, `-lm dio`. xprod is the product carrier, xop one op
    # per pass with the caches on, xop0 its cache-off twin (the only arm whose launch trace names
    # every pass). Logs and CSVs go to h1340/.
    xprod) N=32;  VERB="-v";   Q4=1; EXTRA=() ;;
    xop)   N=32;  VERB="-v";   Q4=1; EXTRA=( GGML_GAUDI_BATCH_CHUNKS=1 GGML_GAUDI_Q8_TRACE=1 ) ;;
    xop0)  N=32;  VERB="-v";   Q4=1; EXTRA=( GGML_GAUDI_BATCH_CHUNKS=1 GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_PASS_CACHE=0 ) ;;
    # The product carrier's pass-cache-off twin: the only arm whose log names every op of every pass,
    # which is what the pass-composition table is keyed on. It supplies identity; xprod is the base.
    xprod0) N=32; VERB="-v";   Q4=1; EXTRA=( GGML_GAUDI_PASS_CACHE=0 ) ;;
    # h1344 Item 0 -- the untraced A/B of the cap of 50. The product carrier, nothing set, the
    # caches at their defaults, NO -v and NO instrument (a traced rate is not a shipping rate):
    # -p 0 -n 64 -r 3, so llama-bench prints three repeats and its own +/-. An optional r<K>
    # suffix names a REPEAT of the same arm, so the ABBA order's second invocation of an arm
    # never overwrites the first run's log. Logs go to h1344/.
    xbase|xbaser[0-9]*)   N=64; REPS=3; VERB=""; Q4=1; H1344=1; EXTRA=() ;;
    xcap50|xcap50r[0-9]*) N=64; REPS=3; VERB=""; Q4=1; H1344=1; EXTRA=( GGML_GAUDI_BATCH_CHUNKS=50 ) ;;
    # h1344 Item 1 -- the same untraced A/B at another cap (xcap34, xcap58), with the same r<K>
    # repeat suffix. The traced twins (capNt) find the caps that cut after dispatch 6 and 8.
    xcap[0-9]*)
        XCAP="${ARM#xcap}"
        case "$XCAP" in *r[0-9]) XCAP="${XCAP%r*}" ;; esac
        case "$XCAP" in ''|*[!0-9]*) echo "usage: $0 xcap<N>[r<K>] (N in 1..448)" >&2; exit 2 ;; esac
        N=64; REPS=3; VERB=""; Q4=1; H1344=1; EXTRA=( GGML_GAUDI_BATCH_CHUNKS=$XCAP ) ;;
    # h1358 -- the ship plan for the 7|8 cut. Its arms are the `y` forms, so their logs go to h1358/
    # and h1344's `x*` logs are never overwritten in place; each takes the same r<K> repeat suffix.
    #   ybase / ycap50 / ycut7        untraced tg64 (-p 0 -n 64 -r 3): nothing set / the chunk cap of
    #                                  50 / the decode-only op-count cut at 7 (GGML_GAUDI_BATCH_CUT_OPS)
    #   yppbase / yppcap50 / yppcut7  the same three at pp512 (-p 512 -n 0 -r 3): the prefill guard
    #   ytgate                         the text gate for the op-count cut (knob off against 7)
    #   yb1                            the 1B rows
    ybase|ybaser[0-9]*)       N=64;  REPS=3; VERB=""; Q4=1; H1358=1; EXTRA=() ;;
    ycap50|ycap50r[0-9]*)     N=64;  REPS=3; VERB=""; Q4=1; H1358=1; EXTRA=( GGML_GAUDI_BATCH_CHUNKS=50 ) ;;
    ycut7|ycut7r[0-9]*)       N=64;  REPS=3; VERB=""; Q4=1; H1358=1; EXTRA=( GGML_GAUDI_BATCH_CUT_OPS=7 ) ;;
    yppbase|yppbaser[0-9]*)   PP=512; N=0; REPS=3; VERB=""; Q4=1; H1358=1; EXTRA=() ;;
    yppcap50|yppcap50r[0-9]*) PP=512; N=0; REPS=3; VERB=""; Q4=1; H1358=1; EXTRA=( GGML_GAUDI_BATCH_CHUNKS=50 ) ;;
    yppcut7|yppcut7r[0-9]*)   PP=512; N=0; REPS=3; VERB=""; Q4=1; H1358=1; EXTRA=( GGML_GAUDI_BATCH_CUT_OPS=7 ) ;;
    ytgate) N=32; VERB=""; Q4=1; H1358=1; EXTRA=() ;;
    # h1358 Item 2 -- what rebuilds every 256 tokens: the product carrier, traced, 300 tokens, with
    # GGML_GAUDI_BATCH_TRACE=1 so the log names every arena reset (with its hit / miss counts) and
    # the profile CSV carries the per-token `op` rows (a token that rebuilds has many). h1342's
    # `xlong` without the trace knob, and 300 tokens instead of 1,000.
    ytrace300) N=300; VERB="-v"; Q4=1; H1358=1; EXTRA=( GGML_GAUDI_BATCH_TRACE=1 ) ;;
    yb1|yb1r[0-9]*)  N=16; VERB=""; B1=1; H1358=1; EXTRA=() ;;
    # h1358 -- the same 1B rows with the op-count cut at 7 (a default would apply to every model's
    # decode, so the 1B is measured with the knob on as well): yb1cut7, with the r<K> repeat suffix.
    yb1cut7|yb1cut7r[0-9]*) N=16; VERB=""; B1=1; H1358=1; EXTRA=( GGML_GAUDI_BATCH_CUT_OPS=7 ) ;;
    # h1358 Item 1 -- the op-count cut's pass-cache-off twin (ycut7t): the product carrier, traced,
    # with GGML_GAUDI_BATCH_CUT_OPS=7 and the pass cache off, so the log names every op of every
    # pass and says where the cut landed and how many passes a token has (h1344's capNt pattern).
    ycut[0-9]*t)
        XK="${ARM#ycut}"; XK="${XK%t}"
        case "$XK" in ''|*[!0-9]*) echo "usage: $0 ycut<N>t (N in 1..512)" >&2; exit 2 ;; esac
        N=32; VERB="-v"; Q4=1; H1358=1; EXTRA=( GGML_GAUDI_BATCH_CUT_OPS=$XK GGML_GAUDI_PASS_CACHE=0 ) ;;
    # h1344 Item 1 -- the text gate for the cap of 50 (a 32-token greedy llama-cli -c 512, cap
    # off and cap on, hashes equal). The arm's own block runs p1_race twice; logs go to h1344/.
    tgate) N=32; VERB=""; Q4=1; H1344=1; EXTRA=() ;;
    # h1342 -- the chunk cap as a cut. `capN` is the product carrier with GGML_GAUDI_BATCH_CHUNKS=N
    # (caches on); `capNt` its pass-cache-off twin, whose log names every op of every pass and so
    # says where the cap cut each pass. The cap is checked before a dispatch is added, so a cut
    # always falls on a dispatch boundary. `fold` is the product carrier with the pass-key fold
    # timer. Logs and CSVs go to h1342/.
    # h1343: an optional r<K> suffix names a REPEAT of the same cap (cap50r2 is the second sample of
    # cap50), so a second sample never overwrites the first run's log, CSV and lpre row in place.
    cap[0-9]*)
        CAP="${ARM#cap}"; TWIN=0
        case "$CAP" in *t) TWIN=1; CAP="${CAP%t}" ;; esac
        case "$CAP" in *r[0-9]) CAP="${CAP%r*}" ;; esac
        case "$CAP" in ''|*[!0-9]*) echo "usage: $0 cap<N>[t][r<K>] (N in 1..448)" >&2; exit 2 ;; esac
        N=32; VERB="-v"; Q4=1; H1342=1; H1343=1; H1344=1
        if [ "$TWIN" = 1 ]; then EXTRA=( GGML_GAUDI_BATCH_CHUNKS=$CAP GGML_GAUDI_PASS_CACHE=0 )
        else                    EXTRA=( GGML_GAUDI_BATCH_CHUNKS=$CAP ); fi ;;
    fold)  N=32;  VERB="-v";   Q4=1; H1342=1; EXTRA=( GGML_GAUDI_FOLD_TIME=1 ) ;;
    # h1342x -- xprod with a long decode window, for the h579 launch split. With the pass cache on
    # every launch() call of a 32-token run sits in the warm-up tokens (measured: op rows in tokens
    # 3..32 are zero), so the ALL row is the warm-up builds whatever N is; the long window says
    # whether misses come back over a long decode and gives a second sample of the warm-up row.
    # Same instruments as xprod (the h579 timer and the launch-timing buckets are in every arm).
    # Logs and CSVs go to h1342/.
    xlong) N=1000; VERB="-v";  Q4=1; H1342=1; EXTRA=() ;;
    # h1343: the 1B rows are a close-out gate again; they log to h1343/ so h1342's stay.
    b1)    N=16;  VERB="";     B1=1; H1343=1; H1344=1 ;;
    *) echo "usage: $0 <rbase|roff|ron|rqoff|rqon|pbase|qbase|poff|pon|qoff|qon|xprod|xprod0|xop|xop0|xbase|xcap50|xcapN|capN|capNt|fold|xlong|tgate|b1|ybase|ycap50|ycut7|ycutNt|yppbase|yppcap50|yppcut7|ytgate|ytrace300|yb1|yb1cut7> (xbase/xcap50/xcapN/capN and the y arms take an r<K> repeat suffix)" >&2; exit 2 ;;
esac
ENVBASE=( "${XPORT[@]}" )
if [ "$BASE" = 1 ]; then
    ENVBASE=( GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
              GGML_GAUDI_WEIGHT_ON_DEVICE=1 GGML_GAUDI_DEVICE_MAX_ALLOC_MB=12288 )
fi
if [ "$Q4" = 1 ]; then
    [ -f "$M27Q4" ] || { echo "h1339: model missing: $M27Q4" >&2; exit 1; }
    TAG=h1340; MODEL="$M27Q4"; LM=dio
    OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1340"; mkdir -p "$OUT" || exit 1
    if [ "$H1342" = 1 ]; then
        TAG=h1342; OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1342"; mkdir -p "$OUT" || exit 1
    fi
    # h1343: the cap arms (the second cut and the ladder) log to h1343/, so a rerun of h1342's
    # cap60 / cap60t never overwrites h1342's logs in place.
    if [ "$H1343" = 1 ]; then
        TAG=h1343; OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1343"; mkdir -p "$OUT" || exit 1
    fi
    # h1344: the cap arms' first contact and Item 0's untraced arms log to h1344/.
    if [ "$H1344" = 1 ]; then
        TAG=h1344; OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1344"; mkdir -p "$OUT" || exit 1
    fi
    # h1358: the ship plan's arms (first contact, the pp512 guard, the op-count cut) log to h1358/.
    if [ "$H1358" = 1 ]; then
        TAG=h1358; OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1358"; mkdir -p "$OUT" || exit 1
    fi
    ENVBASE=( GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels )
fi

# The CSV paths are fixed per arm (no duplicates in one env array: getenv returns the first match).
case "$ARM" in
    pbase|poff|pon|qbase|qoff|qon|xprod|xprod0|xop|xop0|cap[0-9]*|fold|xlong|ycut[0-9]*t|ytrace300)
        INSTR=( GGML_GAUDI_PROFILE="$OUT/${TAG}_prof_${ARM}.csv"
                GGML_GAUDI_PERF_LOGGER=1 GGML_GAUDI_PERF_LOGGER_FREQUENCY=1
                GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_LPRE_SPLIT="$OUT/${TAG}_lpre_${ARM}.csv"
                GGML_GAUDI_OP_TRACE=1 GGML_GAUDI_SCAL_PASS_TIMING=1 ) ;;
    *)  INSTR=() ;;
esac

# poll VmHWM of a pid until it exits; echo the peak KiB
peak_rss() {
    local pid=$1 vhwm=0 cur
    while kill -0 "$pid" 2>/dev/null; do
        cur=$(awk '/VmHWM:/{print $2}' "/proc/$pid/status" 2>/dev/null)
        [ -n "${cur:-}" ] && [ "$cur" -gt "$vhwm" ] 2>/dev/null && vhwm="$cur"
        sleep 0.4
    done
    echo "$vhwm"
}

log="$OUT/${TAG}_${ARM}.${REV}.log"
out="$OUT/${TAG}_${ARM}.${REV}.out"

# h1342 close-out: the 1B rows. Untraced, the caches at their defaults, one bench per model.
if [ "$B1" = 1 ]; then
    TAG=h1342; OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1342"; mkdir -p "$OUT" || exit 1
    if [ "$H1343" = 1 ]; then
        TAG=h1343; OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1343"; mkdir -p "$OUT" || exit 1
    fi
    if [ "$H1344" = 1 ]; then
        TAG=h1344; OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1344"; mkdir -p "$OUT" || exit 1
    fi
    if [ "$H1358" = 1 ]; then
        TAG=h1358; OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1358"; mkdir -p "$OUT" || exit 1
    fi
    log="$OUT/${TAG}_${ARM}.${REV}.log"; out="$OUT/${TAG}_${ARM}.${REV}.out"
    : >"$log"; : >"$out"
    rc=0
    for m in "$M1BQ8" "$M1BQ4"; do
        [ -f "$m" ] || { echo "h1342 b1: model missing: $m" >&2; exit 1; }
        {
            echo "=== $TAG $ARM @ rev=$REV $(date -u +%FT%TZ) model=$m ==="
            echo "binary: $(md5sum ./llama-bench ./libggml-gaudi.so 2>/dev/null | tr '\n' ' ')"
            echo "argv: ./llama-bench -m $m -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 -lm dio"
            echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels ${EXTRA[*]:-}"
        } >>"$log" 2>&1
        env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels ${EXTRA[@]+"${EXTRA[@]}"} \
            ./llama-bench -m "$m" -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 -lm dio >>"$out" 2>>"$log" || rc=$?
    done
    {
        echo "--- END $ARM rc=$rc ---"
        echo "  attest: $(grep -m1 "$ATTR" "$log")"
        grep -q 'MOCK' "$log" && echo "  !! MOCK -- nothing ran"
        echo "  --- llama-bench table rows ---"
        grep -E '^\|.*(pp[0-9]+|tg[0-9]+)' "$out" | sed 's/^/     /' || true
        if grep -Eq "$FAULT_RE" "$log"; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "build: $REV arm=$ARM rc=$rc"
    } | tee -a "$log"
    exit $rc
fi
# h1344 Item 1 -- the text gate for the cap of 50. A 32-token greedy `llama-cli -c 512` on the
# q4 27B, cap off and cap on, one model load each. The two hashes must be equal, and p1_race
# refuses to hash an empty generation, so an equal pair is two non-empty texts.
# h1358 Item 1 -- the same gate for the op-count cut: the knob off against GGML_GAUDI_BATCH_CUT_OPS=7.
if [ "$ARM" = ytgate ]; then
    GATE_KNOB=GGML_GAUDI_BATCH_CUT_OPS; GATE_VAL=7; GATE_TAG=cut7
elif [ "$ARM" = tgate ]; then
    GATE_KNOB=GGML_GAUDI_BATCH_CHUNKS; GATE_VAL=50; GATE_TAG=cap50
fi
if [ "$ARM" = tgate ] || [ "$ARM" = ytgate ]; then
    : >"$log"; : >"$out"
    rc=0
    for cap in "" "$GATE_VAL"; do
        {
            echo "=== $TAG $ARM $GATE_KNOB=${cap:-off} @ rev=$REV $(date -u +%FT%TZ) model=$MODEL ==="
            echo "binary: $(md5sum ./llama-cli ./libggml-gaudi.so 2>/dev/null | tr '\n' ' ')"
            echo "argv: env P1_MODEL=$MODEL P1_RUNS=1 P1_TOK=$N $GATE_KNOB=${cap:-unset} ./p1_race.sh -c 512"
        } >>"$log" 2>&1
        env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels P1_MODEL="$MODEL" P1_RUNS=1 P1_TOK="$N" \
            ${cap:+$GATE_KNOB=$cap} ./p1_race.sh -c 512 >>"$out" 2>>"$log" || rc=$?
    done
    # The verdict is over the TEXT, with the interleaved instrumentation stripped. p1_race's own
    # hash covers the raw capture, and `[h738]` / `[gaudi-*]` / `ggml-gaudi:` lines land in it
    # mid-token; the pass-cache chatter differs between the two configurations (the cap changes
    # the pass count), so the raw hashes differ even when the generations are identical (h1344).
    tclean() { perl -0pe 's/\[h738\][^\n]*\n?//g; s/\[gaudi-[a-z0-9-]*\][^\n]*\n?//g; s/ggml-gaudi:[^\n]*\n?//g; s/ggml_gaudi_[a-z_]+:[^\n]*\n?//g'; }
    # The range is a flag, not a count: with `n==1` alone the first extraction runs past
    # `--- end ---` and takes the next invocation's `determinism:` / `=== config` / `run 1:` lines
    # too, whose raw hashes differ by construction, so the arm printed DIFFERENT for two identical
    # generations (h1358, first ytgate run; h1344's version of this block was never run on the card).
    awk '/^--- run 1 text ---$/{n++; p=1; next} /^--- end ---$/{p=0; next} p && n==1' "$out" | tclean > "/tmp/${TAG}_tgate_off.txt"
    awk '/^--- run 1 text ---$/{n++; p=1; next} /^--- end ---$/{p=0; next} p && n==2' "$out" | tclean > "/tmp/${TAG}_tgate_${GATE_TAG}.txt"
    h1=$(sha256sum < "/tmp/${TAG}_tgate_off.txt" | cut -c1-16); h2=$(sha256sum < "/tmp/${TAG}_tgate_${GATE_TAG}.txt" | cut -c1-16)
    w1=$(wc -c < "/tmp/${TAG}_tgate_off.txt"); w2=$(wc -c < "/tmp/${TAG}_tgate_${GATE_TAG}.txt")
    {
        echo "--- END $ARM rc=$rc ---"
        echo "  --- p1_race raw hashes (instrumentation included; NOT the gate) ---"
        grep -E '^run [0-9]+: ' "$out" | sed 's/^/     /' || true
        echo "  --- stripped text: sha256[:16] and bytes ---"
        echo "     $GATE_KNOB off: $h1 $w1 B"
        echo "     $GATE_KNOB=$GATE_VAL: $h2 $w2 B"
        if [ "$w1" -gt 0 ] && [ "$w1" = "$w2" ] && [ "$h1" = "$h2" ]; then
            echo "  TEXT GATE: EQUAL ($h1, $w1 B)"
        else
            echo "  TEXT GATE: DIFFERENT OR EMPTY (off='$h1' $w1 B, on='$h2' $w2 B)"; rc=1
        fi
        grep -m2 'EMPTY GENERATION' "$out" "$log" 2>/dev/null | sed 's/^/  !! /' || true
        if grep -Eq "$FAULT_RE" "$log"; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "build: $REV arm=$ARM rc=$rc"
    } | tee -a "$log"
    exit $rc
fi
{
    echo "=== $TAG $ARM @ rev=$REV $(date -u +%FT%TZ) model=$MODEL ==="
    echo "binary: $(md5sum ./llama-bench ./libggml-gaudi.so 2>/dev/null | tr '\n' ' ')"
    echo "argv: ./llama-bench -m $MODEL -p $PP -n $N -r $REPS -ngl 99 -lm $LM $VERB"
    echo "env: ${ENVBASE[*]} ${EXTRA[*]:-} ${INSTR[*]:-}"
    echo "--- BEGIN $ARM ---"
} >"$log" 2>&1

# No `timeout` wrapper: the sampler reads /proc/$pid/status, which must be the benchmark's own
# process. The caller bounds the arm instead.
# shellcheck disable=SC2086
env "${ENVBASE[@]}" ${EXTRA[@]+"${EXTRA[@]}"} ${INSTR[@]+"${INSTR[@]}"} \
    ./llama-bench -m "$MODEL" -p "$PP" -n "$N" -r "$REPS" -ngl 99 -lm "$LM" $VERB >"$out" 2>>"$log" &
pid=$!
rss=$(peak_rss "$pid")
wait "$pid"; rc=$?

{
    echo "--- END $ARM rc=$rc rss_peak_kib=$rss ---"
    echo "RESULT rc=$rc rss_peak_kib=$rss rev=$REV arm=$ARM"
    echo "LOGS $log ; $out"
    grep -m1 "$ATTR" "$log" | sed 's/^/  attest: /' || echo "  !! no attestation line"
    grep -q 'MOCK' "$log" && echo "  !! MOCK -- nothing ran"
    grep -m1 'load time =' "$log" | sed 's/^/  /' || echo "  !! no 'load time' (load did NOT complete)"
    grep -m1 'GAUDI0 model buffer size' "$log" | sed 's/^/  /' || true
    grep -m1 'CPU model buffer size' "$log" | sed 's/^/  /' || true
    echo "  --- llama-bench table rows ---"
    grep -E '^\|.*(pp[0-9]+|tg[0-9]+)' "$out" "$log" 2>/dev/null | sed 's/^/     /' || echo "     (no pp/tg rows)"
    echo "  --- claim engagement ---"
    echo "     seam BOUND:            $(grep -c 'seam BOUND' "$log")"
    echo "     QUEUED-IN-PASS:        $(grep -c 'QUEUED-IN-PASS' "$log")"
    echo "     queue-in-pass refused: $(grep -c 'queue-in-pass refused' "$log")"
    echo "     scal-pass submit refused: $(grep -c 'scal-pass: submit refused' "$log")"
    echo "  --- census (needs -v and GGML_GAUDI_LAUNCH_TIMING) ---"
    grep -E 'chunks: .* total|L10 census|L10 pass cache FINAL|scal list cache FINAL' "$log" | tail -n 6 | sed 's/^/     /' || true
    echo "  --- profile CSV rows by kind ---"
    if [ -f "$OUT/${TAG}_prof_${ARM}.csv" ]; then
        awk -F, 'NR>1{c[$1]++} END{for(k in c) printf "     %-8s %d\n", k, c[k]}' "$OUT/${TAG}_prof_${ARM}.csv"
        tail -n 2 "$OUT/${TAG}_lpre_${ARM}.csv" 2>/dev/null | sed 's/^/     lpre: /' || true
    fi
    echo "  --- failure sites ---"
    grep -m5 'host map failed\|failed to run\|error loading model\|failed to load model\|unable to allocate\|Compute error\|failed to compute\|op not supported\|stall' "$log" | sed 's/^/  !! /' || true
    if grep -Eq "$FAULT_RE" "$log"; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
    echo "build: $REV arm=$ARM rc=$rc"
} | tee -a "$log"
exit $rc
