#!/bin/bash
# h62 · card probe for the CONCAT transposed-src1 dispatch (one arm per
# invocation).
#
# Invocation (model arms):
#   ./docker-gaudi/run_device.sh --host <h> \
#       --env GGML_GAUDI_CLAIM_EXTRA=1 --env GGML_GAUDI_CLAIM_DELTA=1 \
#       -- ./h62_probe.sh <arm>
#
# Arms:
#   attest     smoke rung (device open/version + NOP CB), no model load
#   bench_off  27B Q4_0 llama-bench -p 32 -n 16 -nkvo 0 -lm dio, seam OFF
#   bench_on   the same, seam UNSET (default ON)            <- the A/B
#   text_off   27B greedy 8 tokens, device KV, seam OFF
#   text_on    the same, seam ON                            <- text equality
#   opgate     test-backend-ops CONCAT correctness + the seam-off contrast
#   closeout   DEV BOX ONLY: summarize the fetched h62 logs
#
# The seam is OPT-OUT (`GGML_GAUDI_CONCAT=0` disables the whole CONCAT claim).
# Each arm sets it EXPLICITLY for its own process: the OFF arms export =0, the
# ON arms `env -u` it, so a caller who exports it globally cannot silently turn
# both arms into the same configuration.
#
# Liveness evidence: every model arm runs with GGML_GAUDI_CLAIM_TRACE=1, and the
# claim prints one line per accepted transposed src1
#   ggml-gaudi: CONCAT CLAIMED (transposed src1 <n_tok>x<channels>)
# The ON arms must show >= 1 such line and the OFF arms exactly 0 — a timing
# delta alone is not evidence that the seam engaged.
#
# Budget: one 27B load per bench/text arm (llama-bench loads the model once for
# both the pp and tg tests). Do not chain arms in one invocation.

cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
mkdir -p /mnt/run_logs/gaudi

M27=models/Qwen3.8-27B-q4.gguf

ARM=${1:-}
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi

echo "=== h62 arm=$ARM rev=$REV ==="
echo "  claims: GGML_GAUDI_CLAIM_EXTRA=${GGML_GAUDI_CLAIM_EXTRA:-<unset>} GGML_GAUDI_CLAIM_DELTA=${GGML_GAUDI_CLAIM_DELTA:-<unset>}"
echo "  seam  : GGML_GAUDI_CONCAT=${GGML_GAUDI_CONCAT:-<unset>} (per-arm override below; 0 = whole CONCAT claim off)"
echo "  launch: GGML_GAUDI_LAUNCH=${GGML_GAUDI_LAUNCH:-<unset>}"

case "$ARM" in
    bench_off|bench_on|text_off|text_on)
        if [ "${GGML_GAUDI_CLAIM_EXTRA:-}" != "1" ] || [ "${GGML_GAUDI_CLAIM_DELTA:-}" != "1" ]; then
            echo "FAIL: the device-KV route needs GGML_GAUDI_CLAIM_EXTRA=1 AND GGML_GAUDI_CLAIM_DELTA=1; refusing to run."
            exit 2
        fi
        ;;
esac

_claimed() { # _claimed <log> -> number of transposed-src1 claim lines
    grep -c "CONCAT CLAIMED (transposed src1" "$1" 2>/dev/null || true
}

# ---- attest -----------------------------------------------------------------
arm_attest() {
    echo "=== smoke (pre-run canary) ==="
    ./gaudi-bringup smoke 2>&1 | sed 's/^/  /'
    return "${PIPESTATUS[0]}"
}

# ---- the A/B ----------------------------------------------------------------
arm_bench() { # arm_bench <off|on>
    local mode=$1
    local tag="27b_$mode"
    local out="$OUT/h62_bench_${tag}.log"
    local -a cmd=(./llama-bench -m "$M27" -p 32 -n 16 -r 2 -ngl 99 -lm dio -nkvo 0)

    if [ ! -f "$M27" ]; then
        echo "FAIL: model $M27 is not in this tree — push it with --push-models once"
        return 1
    fi

    echo "--- bench $tag: ${cmd[*]} ---"
    if [ "$mode" = off ]; then
        env GGML_GAUDI_CONCAT=0 GGML_GAUDI_CLAIM_TRACE=1 "${cmd[@]}" 2>&1 | tee "$out"
    else
        env -u GGML_GAUDI_CONCAT GGML_GAUDI_CLAIM_TRACE=1 "${cmd[@]}" 2>&1 | tee "$out"
    fi
    local rc=${PIPESTATUS[0]}

    local pp tg claimed
    pp=$(grep -E '\| *pp32 *\|' "$out" | tail -1)
    tg=$(grep -E '\| *tg16 *\|' "$out" | tail -1)
    claimed=$(_claimed "$out")
    echo "=== BENCH $tag rc=$rc claimed=$claimed"
    echo "  pp32: ${pp:-<missing>}"
    echo "  tg16: ${tg:-<missing>}"
    if [ "$rc" -ne 0 ] || [ -z "$pp" ] || [ -z "$tg" ]; then
        echo "=== BENCH $tag FAIL: rc=$rc or a missing pp32/tg16 row (see $out)"
        return 1
    fi
    # seam liveness: the ON arm must have engaged, the OFF arm must not
    if [ "$mode" = on ] && [ "$claimed" -lt 1 ]; then
        echo "=== BENCH $tag FAIL: seam is not LIVE (no transposed-src1 claim line)"
        return 1
    fi
    if [ "$mode" = off ] && [ "$claimed" -ne 0 ]; then
        echo "=== BENCH $tag FAIL: seam OFF still claimed CONCAT ($claimed lines)"
        return 1
    fi
}

# ---- text equality ----------------------------------------------------------
# Mirrors h61's extraction: compact (blank lines dropped) and the h54 convention
# (blank lines kept, trailing newline), both printed, never asserted against a
# hard-coded value. An empty extraction is never hashed (the e3b0c442… trap).
arm_text() { # arm_text <off|on>
    local mode=$1
    local tag="27b_$mode"
    local raw="$OUT/h62_raw_${tag}.log"
    local out="$OUT/h62_text_${tag}.log"

    if [ ! -x ./p1_race.sh ]; then
        echo "FAIL: ./p1_race.sh is missing in $(pwd)"
        return 1
    fi
    if [ ! -f "$M27" ]; then
        echo "FAIL: model $M27 is not in this tree — push it with --push-models once"
        return 1
    fi

    echo "--- text $tag: 27B greedy 8 tokens, device KV ---"
    if [ "$mode" = off ]; then
        env GGML_GAUDI_CONCAT=0 GGML_GAUDI_CLAIM_TRACE=1 \
            P1_MODEL=$M27 P1_RAW=$raw P1_RUNS=1 P1_TOK=8 ./p1_race.sh -c 512 2>&1 | tee "$out"
    else
        env -u GGML_GAUDI_CONCAT GGML_GAUDI_CLAIM_TRACE=1 \
            P1_MODEL=$M27 P1_RAW=$raw P1_RUNS=1 P1_TOK=8 ./p1_race.sh -c 512 2>&1 | tee "$out"
    fi
    local rc=${PIPESTATUS[0]}

    local txt sha len
    txt=$(sed -n '/^> France$/,/^Exiting/p' "$raw" |
        grep -v -E 't/s|llama_perf|^[[:space:]]*$|^Exiting|^> France')
    if [ -z "$txt" ]; then
        echo "=== TEXT $tag rc=$rc FAIL: empty extraction -- refusing to hash (e3b0c442 trap)"
        return 1
    fi
    sha=$(printf '%s' "$txt" | sha256sum | cut -d' ' -f1)
    len=${#txt}

    local tmp54 sha54 len54
    tmp54=/tmp/h62_${tag}_h54.txt
    sed -n '/^> France$/,/^\[ Prompt:/p' "$raw" | sed '1d;$d' | sed '1{/^$/d}' > "$tmp54"
    sha54=$(sha256sum "$tmp54" | cut -d' ' -f1)
    len54=$(wc -c < "$tmp54")

    local claimed
    claimed=$(_claimed "$out")
    printf '=== TEXT %s rc=%d claimed=%d\n' "$tag" "$rc" "$claimed"
    printf '    compact_sha256=%s compact_len=%d\n' "$sha" "$len"
    printf '    h54_sha256=%s h54_len=%d\n' "$sha54" "$len54"

    if [ "$len54" -eq 0 ]; then
        echo "=== TEXT $tag FAIL: empty h54 extraction -- refusing to hash"
        return 1
    fi
    if [ "$mode" = on ] && [ "$claimed" -lt 1 ]; then
        echo "=== TEXT $tag FAIL: seam is not LIVE (no transposed-src1 claim line)"
        return 1
    fi
    if [ "$mode" = off ] && [ "$claimed" -ne 0 ]; then
        echo "=== TEXT $tag FAIL: seam OFF still claimed CONCAT ($claimed lines)"
        return 1
    fi
    if [ "$rc" -ne 0 ]; then
        echo "=== TEXT $tag FAIL: p1_race rc=$rc"
        return 1
    fi
    # the cross-arm comparison itself is done by `closeout`
    echo "=== TEXT $tag text ---"; printf '%s\n' "$txt"; echo "=== TEXT $tag end ---"
}

# ---- op gate ----------------------------------------------------------------
# The correctness suite's only v=16 case is 4-D ({7,12,13,14}, ne[2]=13), which
# the claim deliberately rejects (the transpose ELF is 2-D); the 2-D delta
# shape lives in the PERF suite only. So this gate asserts the DENSE forms stay
# green and prints the seam-off contrast; the transposed claim is proven on the
# model arms by the claim-trace lines above.
arm_opgate() {
    local on_log=/tmp/h62_gate_on.log
    local off_log=/tmp/h62_gate_off.log
    echo "=== CONCAT correctness: seam ON (CLAIM_EXTRA=1) ==="
    env GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_TRACE=1 \
        ./test-backend-ops test -o CONCAT -b GAUDI0 >"$on_log" 2>&1
    local rc=$?
    grep -E "tests passed|backends passed|FAIL|not supported" "$on_log" | tail -12 | sed 's/^/  /'
    local line
    line=$(grep -E "^ +[0-9]+/[0-9]+ tests passed" "$on_log" | tail -1)
    echo "=== OPGATE on rc=$rc summary=${line:-<missing>}"
    if [ "$rc" -ne 0 ] || [ -z "$line" ]; then
        echo "=== OPGATE FAIL: seam-on CONCAT suite is not green (see $on_log)"
        return 1
    fi
    # a claimed case must exist: with the seam ON the dense dim-0 forms are on
    # the device, so the supported count is > 0 and equals the passed count
    local n m
    n=$(printf '%s' "$line" | sed -E 's#^ +([0-9]+)/([0-9]+) .*#\1#')
    m=$(printf '%s' "$line" | sed -E 's#^ +([0-9]+)/([0-9]+) .*#\2#')
    if [ "$n" -lt 1 ] || [ "$n" -ne "$m" ]; then
        echo "=== OPGATE FAIL: $n/$m supported CONCAT cases"
        return 1
    fi

    echo "=== CONCAT correctness: seam OFF (contrast, not a gate) ==="
    env GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CONCAT=0 \
        ./test-backend-ops test -o CONCAT -b GAUDI0 >"$off_log" 2>&1
    local rc2=$?
    grep -E "tests passed|backends passed|FAIL|not supported" "$off_log" | tail -12 | sed 's/^/  /'
    echo "=== OPGATE off rc=$rc2 (contrast only: the claim being off leaves the Gaudi with no supported CONCAT case)"
    return 0
}

# ---- closeout (dev box) -----------------------------------------------------
# The fetched evidence can be either the wrapper log (run_device.sh tees the
# whole script to ._h62_probe.sh_<arm>.<rev>.log) or the script's own log
# (h62_<kind>_27b_<mode>.log); take the newest of either.
_pick_log() { # _pick_log <dir> <glob...>
    local dir=$1; shift
    local f
    f=$(ls -1t "$@" 2>/dev/null | head -1)
    printf '%s' "$f"
}

arm_closeout() {
    local root
    root="$(cd "$(dirname "$0")/.." && pwd)"
    cd "$root" || exit 1
    local dir=run_logs/gaudi/device
    local rc=0

    echo "=== h62 closeout: $dir ==="
    for mode in off on; do
        local f b t c
        f=$(_pick_log "$dir" "$dir"/*_h62_probe.sh_bench_${mode}.*.log "$dir"/h62_bench_27b_${mode}.log)
        if [ -z "$f" ]; then
            echo "  bench_$mode: MISSING"; rc=1; continue
        fi
        b=$(grep -E '\| *pp32 *\|' "$f" | tail -1)
        t=$(grep -E '\| *tg16 *\|' "$f" | tail -1)
        c=$(grep -c "CONCAT CLAIMED (transposed src1" "$f" 2>/dev/null || true)
        echo "  bench_$mode log=$f claimed=$c"
        echo "    pp32: $b"
        echo "    tg16: $t"
        if [ "$mode" = on ] && [ "${c:-0}" -lt 1 ]; then
            echo "    FAIL: seam not live on the ON arm"; rc=1
        fi
        if [ "$mode" = off ] && [ "${c:-0}" -ne 0 ]; then
            echo "    FAIL: OFF arm claimed CONCAT ($c lines)"; rc=1
        fi
    done
    local -a compact=() h54=()
    for mode in off on; do
        local f
        f=$(_pick_log "$dir" "$dir"/*_h62_probe.sh_text_${mode}.*.log "$dir"/h62_text_27b_${mode}.log)
        if [ -z "$f" ]; then
            echo "  text_$mode: MISSING"; rc=1; continue
        fi
        local cs hs
        cs=$(grep -E "^    compact_sha256=" "$f" | tail -1 | sed -E 's/.*=([0-9a-f]+).*/\1/')
        hs=$(grep -E "^    h54_sha256=" "$f" | tail -1 | sed -E 's/.*=([0-9a-f]+).*/\1/')
        echo "  text_$mode log=$f compact=$cs h54=$hs"
        compact+=("$cs"); h54+=("$hs")
    done
    if [ "${#compact[@]}" -eq 2 ]; then
        if [ -n "${compact[0]}" ] && [ "${compact[0]}" = "${compact[1]}" ]; then
            echo "  TEXT compact: IDENTICAL ($(printf '%s' "${compact[0]}" | cut -c1-16))"
        else
            echo "  TEXT compact: DIFFER (${compact[0]:-<empty>} vs ${compact[1]:-<empty>})"; rc=1
        fi
        if [ -n "${h54[0]}" ] && [ "${h54[0]}" = "${h54[1]}" ]; then
            echo "  TEXT h54: IDENTICAL ($(printf '%s' "${h54[0]}" | cut -c1-16))"
        else
            echo "  TEXT h54: DIFFER (${h54[0]:-<empty>} vs ${h54[1]:-<empty>})"; rc=1
        fi
    fi
    return $rc
}

case "$ARM" in
    attest)    arm_attest ;;
    bench_off) arm_bench off ;;
    bench_on)  arm_bench on ;;
    text_off)  arm_text off ;;
    text_on)   arm_text on ;;
    opgate)    arm_opgate ;;
    closeout)  arm_closeout ;;
    '')
        echo "usage: ./h62_probe.sh {attest|bench_off|bench_on|text_off|text_on|opgate|closeout}"
        exit 2
        ;;
    *)
        echo "FAIL: unknown arm '$ARM'"
        exit 2
        ;;
esac

echo "=== h62 arm=$ARM DONE rev=$REV ==="
