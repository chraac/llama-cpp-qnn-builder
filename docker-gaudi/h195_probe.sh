#!/bin/bash
# h195 phase 2 -- the GDN scalar-prologue CLASS PRICE on the card.
#
# THIS IS A CLASS PRICE, NOT A CANDIDATE. The probed body
#   ggml_gated_delta_net_f32_abl2_pro   the SHIPPED 2-block body with the two
#                                       per-token scalar loads (g, beta) and the
#                                       v_exp_f32 LUT lookup replaced by the
#                                       constants gt=0.375 / bt=0.3125, so its
#                                       arithmetic is WRONG BY DESIGN: the exp
#                                       is mathematically required in a correct
#                                       GDN. It exists only to price the class
#                                       (213-cw token body, row loop 136
#                                       bit-identical, 30 VRF / 0 VLM / 0 SLM).
# It can never ship and is never correctness-gated. The shipped body is
# re-measured in EVERY container.
#
# ARMS (each = ONE run_device.sh container invocation, <= 2 27B loads):
#   trace         27B llama-cli, -nkvo omitted, shipped mirror + pro  [2 loads]
#   pp512a        llama-bench -p 512 shipped -> pro (forward)         [2 loads]
#   pp512b        llama-bench -p 512 pro -> shipped (reversed)        [2 loads]
#
# Plan budget: <= 3 containers / <= 6 loads (trace + forward + reverse; the
# reverse only if the forward clears +1.0 %).
#
# Gates:
#   trace  selected(pro) > 0, shipped == 0 in the pro arm, shipped > 0 in the
#          mirror. THE ORACLE APPLIES TO THE MIRROR ONLY: the mirror's greedy
#          text md5 must == f5aecf77db9be5c5338c5d69f6564393 (hash via command
#          substitution then printf '%s' | md5sum -- a bare pipeline hashes
#          differently). The PRO arm's text differs BY DESIGN because its
#          arithmetic is wrong, so its md5 is recorded for information and is
#          NOT gated. The oracle was recorded with -n 32 (h171/h173/h178/h190);
#          -n 16 truncates the ~21-token thinking block and changes the hash for
#          no kernel reason, so both arms run -n 32.
#   pp512  >= +1.0 % forward (pro vs shipped), confirmed in reverse, and only
#          from same-container pairs. Below the bar the prologue class closes.
#
# Traps (each one costs a run):
#  - llama-cli's -nkvo is a BOOLEAN; the trace arm OMITS it (that is -nkvo 0).
#  - every claim arm is -nkvo 0 for llama-bench.
#  - GGML_GAUDI_GDN_BLOCK must stay UNSET; it would replace the launch.
#  - GGML_GAUDI_GDN_KERNEL=ggml_gated_delta_net_f32_abl2_pro must resolve to
#    ./gated_delta_net_f32_abl2_pro_gaudi2.o (the loader strips the ggml_
#    prefix) and the dispatch maps it to 2 row blocks (h195 seam); an
#    unregistered name makes the launcher return -1, so a produced bench row
#    proves the ELF loaded.
#  - the 27B needs -c 512 on llama-cli; the host has ~14 GB RAM, so exactly
#    two 27B loads per container.
#  - llama-bench suppresses INFO, so engagement is proven from the llama-cli
#    trace; the bench rows are the numbers.
#  - run_device.sh splits the `--` command on ';', '|' and '&&'; the in-container
#    work is one generated wrapper ($TREE/h195_arm.sh), one arm per container.
#  - logs go to /mnt/run_logs/gaudi inside the container, never /tmp.
#  - run_device.sh's --build-dir is script-relative, but an ABSOLUTE tree works
#    and the default TREE here is absolute ($ROOT/build_gaudi_final).
#  - the container writes build_rev.txt into every log name; never hardcode a
#    rev here (the tree's build_rev.txt is the truth).
#
# Usage:
#   bash docker-gaudi/h195_probe.sh [--host H] [--build-dir TREE]
#        [--no-run] [--no-parse] <arm>
#   <arm> = trace | pp512a | pp512b
#   --no-run    parse already-fetched logs only
#   --no-parse  run the arm only
#   --help      this text
#
# Tree: build_gaudi_final/ (absolute default; the h195 registration adds the
# abl2_pro ELF beside the shipped body).
set -u

_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$_script_dir/.." && pwd)"
TREE="${TREE:-$ROOT/build_gaudi_final}"
LOGDIR="$ROOT/run_logs/gaudi/device"
HOST="${GAUDI_HOST:-chraac@192.168.1.115}"
MODEL="models/Qwen3.8-27B-q4.gguf"
SHIPPED="ggml_gated_delta_net_f32"
PRO="ggml_gated_delta_net_f32_abl2_pro"
EXPECT_HASH="f5aecf77db9be5c5338c5d69f6564393"

do_run=1
do_parse=1
ARM=""

while [ $# -gt 0 ]; do
    case "$1" in
        --host)      HOST="$2"; shift 2 ;;
        --build-dir) TREE="$2"; shift 2 ;;
        --no-run)    do_run=0; shift ;;
        --no-parse)  do_parse=0; shift ;;
        -h|--help)   sed -n '2,/^set -u/p' "$0" | sed '$d'; exit 0 ;;
        -*)          echo "unknown option: $1 (try --help)" >&2; exit 2 ;;
        *)           if [ -z "$ARM" ]; then ARM="$1"; fi; shift ;;
    esac
done

case "$ARM" in
    trace|pp512a|pp512b) ;;
    *) echo "usage: $0 trace|pp512a|pp512b (try --help)" >&2; exit 2 ;;
esac

echo "h195 GDN scalar-prologue class price: run=$do_run parse=$do_parse"
echo "  arm  : $ARM"
echo "  tree : $TREE"
echo "  host : $HOST"
echo "  logs : $LOGDIR"

# ---------------------------------------------------------------------------
# the in-container wrapper (generated into the synced tree)
# ---------------------------------------------------------------------------
make_wrapper() {
    local w="$TREE/h195_arm.sh"
    if [ ! -d "$TREE" ]; then
        echo "FAIL: build tree $TREE does not exist"
        return 1
    fi
    cat > "$w" <<'EOS'
#!/bin/bash
# h195 in-container arm worker (generated by h195_probe.sh; do not edit).
set -u
arm="${1:-}"
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
REV=${REV:-unknown}
OUT=/mnt/run_logs/gaudi
M27=models/Qwen3.8-27B-q4.gguf
CLAIM="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1"
SHIPPED=ggml_gated_delta_net_f32
PRO=ggml_gated_delta_net_f32_abl2_pro
mkdir -p "$OUT" || exit 1
[ -n "${GGML_GAUDI_GDN_BLOCK:-}" ] && echo "WARN: GGML_GAUDI_GDN_BLOCK is set ($GGML_GAUDI_GDN_BLOCK) -- it replaces the launch"

kern_of() { # body tag -> kernel name
    case "$1" in
        shipped) echo "$SHIPPED" ;;
        pro)     echo "$PRO" ;;
        *) echo "" ;;
    esac
}

trace_one() { # label, body tag -- greedy text + engagement trace (llama-cli)
    local label=$1 b=$2 k raw log st gen
    k=$(kern_of "$b")
    if [ -z "$k" ]; then echo "bad body $b"; return 2; fi
    raw="$OUT/h195_trace_${label}.${REV}.raw"
    log="$OUT/h195_trace_${label}.${REV}.log"
    echo "=== trace $label ($b) ==="
    if [ "$b" = shipped ]; then
        env $CLAIM GGML_GAUDI_Q8_TRACE=1 \
          ./llama-cli -m "$M27" -c 512 -p "The capital of France is" -n 32 \
            -ngl 99 -st --temp 0 -v > "$raw" 2> "$log"
    else
        env $CLAIM GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_GDN_KERNEL="$k" \
          ./llama-cli -m "$M27" -c 512 -p "The capital of France is" -n 32 \
            -ngl 99 -st --temp 0 -v > "$raw" 2> "$log"
    fi
    st=$?
    # generated text only: drop the model-load spinner, the startup banner
    # (its `build :` line changes per build) and the prompt timing banner.
    gen=$(grep -v -e '^Loading model\.\.\.' -e '^\[ Prompt:' -e '^build *:' "$raw" 2>/dev/null)
    if [ -n "$gen" ]; then
        printf '%s' "$gen" | md5sum | sed 's/ .*//' > "$OUT/h195_trace_${label}.${REV}.md5"
        echo "text-md5 $label: $(cat "$OUT/h195_trace_${label}.${REV}.md5")"
    else
        echo "text-md5 $label: EMPTY (refusing to hash nothing)"
    fi
    echo "=== trace $label exit $st ==="
    return $st
}

bench_one() { # label, body tag -- pp512 (llama-bench)
    local label=$1 b=$2 k log st
    k=$(kern_of "$b")
    if [ -z "$k" ]; then echo "bad body $b"; return 2; fi
    log="$OUT/h195_bench_${label}.${REV}.log"
    echo "=== bench $label ($b) ==="
    if [ "$b" = shipped ]; then
        env $CLAIM \
          ./llama-bench -m "$M27" -p 512 -n 0 -ngl 99 -nkvo 0 -lm dio -r 3 \
          > "$log" 2>&1
    else
        env $CLAIM GGML_GAUDI_GDN_KERNEL="$k" \
          ./llama-bench -m "$M27" -p 512 -n 0 -ngl 99 -nkvo 0 -lm dio -r 3 \
          > "$log" 2>&1
    fi
    st=$?
    echo "=== bench $label exit $st ==="
    return $st
}

case "$arm" in
trace)
    trace_one trace_ship shipped
    trace_one trace_pro  pro
    ;;
pp512a)
    bench_one a_shipped shipped
    bench_one a_pro     pro
    ;;
pp512b)
    bench_one b_pro     pro
    bench_one b_shipped shipped
    ;;
*)
    echo "usage: $0 trace|pp512a|pp512b" >&2
    exit 2
    ;;
esac
exit 0
EOS
    if [ ! -s "$w" ]; then
        echo "FAIL: wrapper $w was not written"
        return 1
    fi
    chmod +x "$w" 2>/dev/null || true
    if grep -q $'\r' "$w"; then
        echo "FAIL: wrapper has CRLF line endings ($w)"
        return 1
    fi
    bash -n "$w" || { echo "FAIL: wrapper is not bash -n clean"; return 1; }
    echo "wrapper: $w"
    return 0
}

# ---------------------------------------------------------------------------
# run one arm = one run_device.sh container invocation
# ---------------------------------------------------------------------------
run_arm() {
    local arm="$1"
    echo "=== RUN h195 arm $arm ==="
    bash "$ROOT/docker-gaudi/run_device.sh" \
        --host "$HOST" \
        --build-dir "$TREE" \
        -- ./h195_arm.sh "$arm" \
        || { echo "FAIL: run_device.sh exited $? for arm $arm"; return 1; }
    echo "--- arm $arm done; logs fetched into $LOGDIR ---"
    return 0
}

# ---------------------------------------------------------------------------
# parse helpers (fetched logs)
# ---------------------------------------------------------------------------
latest() { # label -> newest fetched h195_<label>.<rev>.log
    ls -1t "$LOGDIR/h195_$1."*.log 2>/dev/null | head -n 1
}

attest() { # log -> hard device attestation
    if [ ! -s "$1" ]; then
        echo "  !! empty log: $1" >&2
        return 1
    fi
    if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
        echo "  !! MOCK launcher -- not a Gaudi2 run: $1" >&2
        return 1
    fi
    if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$1"; then
        echo "  !! no '[gaudi-device] hlthunk launcher: card' line: $1" >&2
        return 1
    fi
    return 0
}

ts_of() { # log, test-name -> t/s (header-aware test column)
    awk -F'|' -v t="$2" '
        function trim(s) { gsub(/^[ \t]+|[ \t]+$/, "", s); return s }
        !ti {
            for (i = 2; i < NF; i++) if (trim($i) == "test") { ti = i; break }
            next
        }
        {
            if (trim($ti) == t) { split(trim($(ti + 1)), a, " "); v = a[1] }
        }
        END { if (v == "") exit 1; print v }' "$1"
}

row_of() { # log -> the raw pp512 llama-bench row
    grep -E "\| +pp512 +\|" "$1" | tail -n 1
}

pct_delta() { # shipped, arm -> (arm - shipped)/shipped * 100
    awk -v a="$1" -v b="$2" 'BEGIN {
        if (a + 0 == 0) exit 1;
        printf "%.2f", (b + 0 - (a + 0)) / (a + 0) * 100.0 }'
}

md5_of() { # trace label -> the fetched text md5
    local f
    f="$(ls -1t "$LOGDIR/h195_trace_$1."*.md5 2>/dev/null | head -n 1)"
    [ -n "$f" ] && [ -s "$f" ] || { echo "  !! no md5 file for $1" >&2; return 1; }
    sed 's/[[:space:]].*//' "$f"
}

parse_trace() { # label, body tag
    local label="$1" body="$2" log sel shp h
    log="$(latest "trace_${label}")"
    [ -n "$log" ] && [ -f "$log" ] || { echo "FAIL: no fetched trace log for $label" >&2; return 1; }
    sel=$(grep -c "launch trace: ${PRO} entry" "$log" || true)
    shp=$(grep -c "launch trace: ${SHIPPED} entry" "$log" || true)
    echo "--- trace $label ($body): $log"
    echo "    selected (${PRO}): $sel"
    echo "    shipped  (${SHIPPED}): $shp"
    attest "$log" || return 1
    h="$(md5_of "$label")" || return 1
    if [ "$body" = shipped ]; then
        echo "    text md5: $h (expect $EXPECT_HASH)"
        if [ "$h" != "$EXPECT_HASH" ]; then
            echo "FAIL: mirror text hash mismatch -- the shipped baseline moved, not the pro arm"
            return 1
        fi
        [ "$shp" -gt 0 ] && echo "    PASS: shipped mirror engaged, text MATCH" && return 0
        echo "FAIL: shipped mirror did not engage"; return 1
    fi
    echo "    text md5: $h (PRO arm, wrong arithmetic BY DESIGN -- recorded, NOT gated)"
    [ "$sel" -gt 0 ] || { echo "FAIL: pro never engaged"; return 1; }
    [ "$shp" -eq 0 ] || { echo "FAIL: shipped body also ran in the pro arm"; return 1; }
    echo "    PASS: pro engaged, shipped absent (text differs by design, not gated)"
    return 0
}

parse_pair() { # order-prefix(a|b)
    local pfx="$1" ship_log arm_log s a d
    ship_log="$(latest "bench_${pfx}_shipped")"
    arm_log="$(latest "bench_${pfx}_pro")"
    [ -n "$ship_log" ] && [ -f "$ship_log" ] || { echo "FAIL: no shipped bench log ($pfx)" >&2; return 1; }
    [ -n "$arm_log" ] && [ -f "$arm_log" ] || { echo "FAIL: no pro bench log ($pfx)" >&2; return 1; }
    attest "$ship_log" || return 1
    attest "$arm_log" || return 1
    s=$(ts_of "$ship_log" pp512) || { echo "FAIL: no pp512 row in $ship_log" >&2; return 1; }
    a=$(ts_of "$arm_log" pp512) || { echo "FAIL: no pp512 row in $arm_log" >&2; return 1; }
    d=$(pct_delta "$s" "$a") || { echo "FAIL: delta math" >&2; return 1; }
    echo "--- pp512 pair [$pfx] pro"
    echo "    shipped $s t/s  $(row_of "$ship_log")"
    echo "    pro     $a t/s  $(row_of "$arm_log")"
    echo "    delta   ${d}%  (pro vs shipped, same container)"
    return 0
}

# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
if [ "$do_run" -eq 1 ]; then
    make_wrapper || exit 1
    run_arm "$ARM" || { echo "run failed"; exit 1; }
fi

if [ "$do_parse" -eq 1 ]; then
    rc=0
    case "$ARM" in
        trace)
            parse_trace trace_ship shipped || rc=1
            parse_trace trace_pro  pro     || rc=1
            ;;
        pp512a) parse_pair a || rc=1 ;;
        pp512b) parse_pair b || rc=1 ;;
    esac
    exit $rc
fi
