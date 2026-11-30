#!/bin/bash
# h1190 -- which CLAIM_EXTRA family op corrupts the 27B text. Device-KV only (-kvo).
#
# stage 1 (primary): D, E_ssm0, conditional E      [done: D=REF, E_ssm0=b9b2f5 != REF]
# stage 2 (bisect): per-op knobs at the rebuilt binary (SILU/SIGMOID/SOFTPLUS/
#   SCALE/CONCAT/CPY/SSM_CONV, all default-ON). Find a single op whose OFF at
#   full E flips text back to REF; else characterise the combination.
#
# usage: h1190_probe.sh primary | bisect | text <tag> <extra env...>
set -u
ARM="${1:-x}"; shift || true
[ -d /mnt/build_gaudi ] || { echo "h1190: not in the device container" >&2; exit 1; }
M27=models/Qwen3.8-27B-q4.gguf
PROMPT="Once upon a time there was a machine that could"
REF=5329eb6234e42966
CORRUPT=36613a5374dbac1c
CELL_D="GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_HOST_BUFT=1 GGML_GAUDI_ATTN_D256=1"
EXTRA="GGML_GAUDI_CLAIM_EXTRA=1"
G_OFF="GGML_GAUDI_CLAIM_SILU=0 GGML_GAUDI_CLAIM_SIGMOID=0 GGML_GAUDI_CLAIM_SOFTPLUS=0 GGML_GAUDI_CLAIM_SCALE=0"
load() { echo "[load] $1 load=$(cut -d' ' -f1 /proc/loadavg)  $(grep MemAvailable /proc/meminfo)  $(date +%H:%M:%S)"; }
LAST_SHA=''

run_text() {  # run_text <tag> <extra env string>
    local tag="$1"; local xenv="${2:-}"
    echo "===================== TEXT $tag  EXTRA_ENV=<$xenv>  ====================="
    load "text_$tag"
    env $CELL_D $xenv GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_LAUNCH_TIMING=1 \
        ./llama-cli -m "$M27" -c 512 -p "$PROMPT" -n 64 --ignore-eos \
        -ngl 99 -kvo --temp 0 -st \
        > "/tmp/h1190_${tag}.out" 2> "/tmp/h1190_${tag}.err" < /dev/null
    echo "rc=$?"
    if [ "$(wc -c < "/tmp/h1190_${tag}.out")" -lt 10 ]; then
        echo "  ERRDUMP[$tag]:"; head -20 "/tmp/h1190_${tag}.err" | sed 's/^/    /'
    fi
    grep -aE 'eval time|prompt eval time|tokens per second' "/tmp/h1190_${tag}.err" | tail -4 | sed 's/^/  PERF /'
    grep -aiE 'not supported|cannot run|ggml_abort|abort|stale|corrupt' "/tmp/h1190_${tag}.err" | sed 's/^/  REFUSE /'
    local sha
    sha=$(tr -d '\r' < "/tmp/h1190_${tag}.out" | sed -E 's/\x1b\[[0-9;]*m//g' \
          | sed -n "/^> Once upon a time/,\$p" | grep -v '^\[ Prompt' | sha256sum | cut -c1-16)
    LAST_SHA="$sha"
    echo "TEXT_SHA_$tag=$sha  (ref=$REF corrupt=$CORRUPT)"
    if [ "$sha" = "$REF" ]; then echo "TEXT_MATCH_$tag=REF"
    elif [ "$sha" = "$CORRUPT" ]; then echo "TEXT_MATCH_$tag=CORRUPT"
    else echo "TEXT_MATCH_$tag=OTHER"; fi
    echo "TEXT_$tag<<<"
    tr -d '\r' < "/tmp/h1190_${tag}.out" | sed -E 's/\x1b\[[0-9;]*m//g' \
        | sed -n "/^> Once upon a time/,\$p" | head -8
    echo ">>>"
    load "text_$tag"
    echo
}

do_primary() {
    run_text d ""; local dsha=$LAST_SHA
    echo "D_SHA=$dsha"
    if [ "$dsha" != "$REF" ]; then
        echo "D_GATE=FAIL ($dsha != $REF) -> STOP"; echo "H1190_PRIMARY_DONE"; return
    fi
    echo "D_GATE=PASS"
    run_text e_ssm0 "$EXTRA GGML_GAUDI_CLAIM_SSM_CONV=0"; local ssha=$LAST_SHA
    echo "E_SSM0_SHA=$ssha"
    if [ "$ssha" = "$REF" ]; then
        echo "E_SSM0=HEALED -> reproduce with E"
        run_text e "$EXTRA"; echo "E_SHA=$LAST_SHA"
    else
        echo "E_SSM0=NO_HEAL ($ssha != $REF)"
    fi
    echo "H1190_PRIMARY_DONE"
}

do_bisect() {
    # 0) rebuilt binary sanity: full E must still corrupt; knobs-unset cell unchanged
    run_text e "$EXTRA"; local e=$LAST_SHA
    echo "E_SHA=$e"
    if [ "$e" = "$REF" ]; then echo "REBUILD_BROKE_E (E==REF; default cell changed) -> STOP"; return; fi
    if [ "$e" != "$CORRUPT" ]; then echo "E_NOT_CORRUPT_REPRO (e=$e; h1189 had $CORRUPT)"; fi

    # 1) elementwise-group OFF, at full E (SSM on). If this == REF, SSM is exact and
    #    the culprit is in G; else a non-G claim (SSM/CONCAT/CPY) also contributes.
    run_text g0 "$EXTRA $G_OFF"; local g0=$LAST_SHA
    echo "G0_SHA=$g0"
    if [ "$g0" = "$REF" ]; then
        echo "G0=REF -> elementwise G holds the culprit; SSM/CONCAT/CPY exact"
        run_text gh1 "$EXTRA GGML_GAUDI_CLAIM_SILU=0 GGML_GAUDI_CLAIM_SIGMOID=0"; local gh1=$LAST_SHA
        echo "GH1_SHA=$gh1  (SILU+SIGMOID off)"
        if [ "$gh1" = "$REF" ]; then
            run_text gh2 "$EXTRA GGML_GAUDI_CLAIM_SILU=0"; local gh2=$LAST_SHA
            if [ "$gh2" = "$REF" ]; then echo "CULPRIT=SILU"
            else
                run_text gh4 "$EXTRA GGML_GAUDI_CLAIM_SIGMOID=0"; local gh4=$LAST_SHA
                if [ "$gh4" = "$REF" ]; then echo "CULPRIT=SIGMOID"
                else echo "COMBINATION_WITHIN={SILU,SIGMOID} (each alone != REF, both off == REF)"; fi
            fi
        else
            run_text gh3 "$EXTRA GGML_GAUDI_CLAIM_SOFTPLUS=0"; local gh3=$LAST_SHA
            if [ "$gh3" = "$REF" ]; then echo "CULPRIT=SOFTPLUS"
            else
                run_text gh5 "$EXTRA GGML_GAUDI_CLAIM_SCALE=0"; local gh5=$LAST_SHA
                if [ "$gh5" = "$REF" ]; then echo "CULPRIT=SCALE"
                else echo "COMBINATION_WITHIN={SOFTPLUS,SCALE} (each alone != REF)"; fi
            fi
        fi
    else
        echo "G0_NO_HEAL -> a non-G claim also contributes (SSM/CONCAT/CPY)"
        run_text go "$EXTRA $G_OFF GGML_GAUDI_CLAIM_SSM_CONV=0 GGML_GAUDI_CLAIM_CONCAT=0 GGML_GAUDI_CLAIM_CPY=0"; local go=$LAST_SHA
        echo "GO_SHA=$go  (all extras off)"
        if [ "$go" = "$REF" ]; then
            echo "COMBINATION: G-off alone != REF and SSM-off alone != REF, all-off == REF => >=2 contributors across {G, SSM/CONCAT/CPY}"
        else
            echo "ALL_OFF != REF ($go) -> knob mechanism incomplete or EXTRA has another effect; STOP"
        fi
    fi
    echo "H1190_BISECT_DONE"
}

do_det() {
    # Is default-E deterministic run-to-run? (h1189 E=36613a vs rebuilt E=16ae4c)
    run_text e1 "$EXTRA"; local e1=$LAST_SHA
    run_text e2 "$EXTRA"; local e2=$LAST_SHA
    run_text e3 "$EXTRA"; local e3=$LAST_SHA
    if [ "$e1" = "$e2" ] && [ "$e2" = "$e3" ]; then echo "E_STABLE_3X=$e1"
    else echo "E_NONDETERMINISTIC e1=$e1 e2=$e2 e3=$e3"; fi
    # SCALE exactness: the three transcendentals off, SCALE still claimed.
    run_text gt "$EXTRA GGML_GAUDI_CLAIM_SILU=0 GGML_GAUDI_CLAIM_SIGMOID=0 GGML_GAUDI_CLAIM_SOFTPLUS=0"; local gt=$LAST_SHA
    if [ "$gt" = "$REF" ]; then echo "SCALE_EXACT (unaries off, SCALE on == REF)"; else echo "SCALE_NOT_EXACT (gt=$gt)"; fi
    # control: all elementwise off -> must be REF (repeatability of the healing arm)
    run_text g0x "$EXTRA $G_OFF"; local g0x=$LAST_SHA
    if [ "$g0x" = "$REF" ]; then echo "G0_REF_CONFIRMED"; else echo "G0_NOT_REF (g0x=$g0x)"; fi
    echo "H1190_DET_DONE"
}

do_unaries() {
    # Each arm claims exactly ONE unary (SCALE/SSM/CONCAT/CPY stay on; all are
    # proven exact by GT=REF). Exact op -> deterministic REF; a trigger -> a
    # different (nondeterministic) sha.
    run_text u_silu     "$EXTRA GGML_GAUDI_CLAIM_SIGMOID=0 GGML_GAUDI_CLAIM_SOFTPLUS=0"; local a=$LAST_SHA
    if [ "$a" = "$REF" ]; then echo "SILU_ONLY=EXACT"; else echo "SILU_ONLY=TRIGGERS (a=$a)"; fi
    run_text u_sigmoid  "$EXTRA GGML_GAUDI_CLAIM_SILU=0 GGML_GAUDI_CLAIM_SOFTPLUS=0"; local b=$LAST_SHA
    if [ "$b" = "$REF" ]; then echo "SIGMOID_ONLY=EXACT"; else echo "SIGMOID_ONLY=TRIGGERS (b=$b)"; fi
    run_text u_softplus "$EXTRA GGML_GAUDI_CLAIM_SILU=0 GGML_GAUDI_CLAIM_SIGMOID=0"; local c=$LAST_SHA
    if [ "$c" = "$REF" ]; then echo "SOFTPLUS_ONLY=EXACT"; else echo "SOFTPLUS_ONLY=TRIGGERS (c=$c)"; fi
    echo "H1190_UNARIES_DONE"
}

case "$ARM" in
  primary) do_primary ;;
  bisect)  do_bisect ;;
  det)     do_det ;;
  unaries) do_unaries ;;
  text)    run_text "$1" "${2:-}" ;;
  *) echo "usage: h1190_probe.sh primary|bisect|text <tag> [extra-env...]"; exit 2 ;;
esac
echo "H1190_ARM_${ARM}_COMPLETE"
exit 0
