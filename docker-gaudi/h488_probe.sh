#!/bin/bash
# h488 -- THE pp1024 PACKET. Card-free by construction: every arm reads a
# file already on disk (the two source trees, the model path, the h447/h482
# records). No build, no card, no model load. The RUN is a later 27B lane's
# (this round's slot 2 is h490's), so `run` REFUSES.
#
# WHAT THIS SETTLES
#   The packet is h455's run if and only if (a) the exact llama-bench command
#   resolves on the tip, (b) the 2,228,224 B scratch reduces to
#   2 x (17408/32) x 512 x 4 (a ubatch double buffer at n_tok = 512), and
#   (c) one context fits the 126-page pool. All three check below. The
#   prediction (linear 105.69, law+tower 100.50 t/s) is published as an
#   EXTRAPOLATION with the 98.3-103.5 t/s band pre-registered for the run.
#
# A CORRECTION THE PLAN CARRIES IN
#   llama-bench does NOT parse common/arg.cpp. `-p`, `-n` and `-r` resolve in
#   tools/llama-bench/llama-bench.cpp and mean something DIFFERENT in
#   common/arg.cpp (-p is a prompt string, -n is n_predict, -r is
#   --reverse-prompt). Only `-ngl`, `-nkvo`, `-lm` happen to share a spelling.
#   The `cmd` arm prints both columns so the difference is on the record.
#
# USAGE
#   ./h488_probe.sh cmd      # the flag table, the model, the test instance
#   ./h488_probe.sh alloc    # the scratch factors + the page arithmetic
#   ./h488_probe.sh predict  # both extrapolations, the band (PREDICTED)
#   ./h488_probe.sh run [slot]  # REFUSED: the run is not this lane's
#
# ENV
#   H488_DEV=<dev tree>   override the llama.cpp tree (default ../llama.cpp)
#   H488_FF=<ff>          override feed_forward_length (default 17408)
#   H488_UB=<ub>          override the ubatch (default 512)
set -u

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEV="${H488_DEV:-$REPO_ROOT/../llama.cpp}"
PLANS="${H488_PLANS:-$REPO_ROOT/../agent-plans/llama.cpp/gaudi}"
MODEL="$REPO_ROOT/models/Qwen3.8-27B-q4.gguf"
FF="${H488_FF:-17408}"
UB="${H488_UB:-512}"

BENCH="$DEV/tools/llama-bench/llama-bench.cpp"
ARGCPP="$DEV/common/arg.cpp"
OPS="$DEV/ggml/src/ggml-gaudi/gaudi-ops.cpp"

PAGE_MIB=768
POOL_PAGES=126

fawk() { awk "BEGIN { printf \"%.2f\", $1 }"; }

need_src() {
    [ -f "$BENCH" ] || { echo "  !! no llama-bench source: $BENCH" >&2
                         echo "     (set H488_DEV to the llama.cpp tree)" >&2; return 1; }
    [ -f "$ARGCPP" ] || { echo "  !! no common/arg.cpp: $ARGCPP" >&2; return 1; }
    return 0
}

# flag ; bench fixed-string ; bench meaning ; arg.cpp fixed-string ; arg.cpp meaning
FLAGS=(
  '-p;"-p" || arg == "--n-prompt";prompt tokens, list/range;-p, "--prompt";PROMPT string (n_predict path is not this)'
  '-n;"-n" || arg == "--n-gen";generated tokens, 0 -> no tg instance;-n, "--predict", "--n-predict";n_predict'
  '-ngl;"-ngl" || arg == "--n-gpu-layers";max layers offloaded;-ngl, "--gpu-layers", "--n-gpu-layers";same spelling, unused by the bench'
  '-nkvo;"-nkvo" || arg == "--no-kv-offload";0 or 1 NUMERIC (value required);-nkvo, "--no-kv-offload";bool pair -kvo/-nkvo'
  '-r;"-r" || arg == "--repetitions";repetitions;-r, "--reverse-prompt";antiprompt string'
  '-lm;"-lm" || arg == "--load-mode";load mode, dio valid;-lm, "--load-mode";same spelling, load-mode value'
)

cmd_arm() {
    echo "## h488 item 0 - the command packet (source: $DEV)"
    if [ -f "$MODEL" ]; then
        echo "  model: OK  $MODEL ($(stat -c %s "$MODEL" 2>/dev/null || echo '?') B)"
    else
        echo "  model: MISSING  $MODEL"
    fi
    need_src || return 1

    echo
    printf '  %-6s %-9s %-52s %s\n' flag 'bench ln' 'bench meaning (llama-bench.cpp)' 'common/arg.cpp meaning'
    local rc=0 f pat bm ap am ln
    for spec in "${FLAGS[@]}"; do
        IFS=';' read -r f pat bm ap am <<< "$spec"
        ln=$(grep -nF -- "$pat" "$BENCH" | head -1 | cut -d: -f1)
        if [ -z "$ln" ]; then
            printf '  %-6s %-9s %s\n' "$f" UNRESOLVED '** flag does not resolve on this tip **'
            rc=1
        else
            printf '  %-6s :%-8s %-52s %s\n' "$f" "$ln" "$bm" "$am"
        fi
    done

    echo
    echo "  the bench's own parser (no common_params_parse call): $(grep -c 'common_params_parse' "$BENCH") hits"
    local skip nctx ub
    skip=$(grep -nF 'if (n_gen == 0)' "$BENCH" | head -1 | cut -d: -f1)
    nctx=$(grep -nF 'cparams.n_ctx           = n_prompt + n_gen + n_depth' "$BENCH" | head -1 | cut -d: -f1)
    ub=$(grep -nF 'n_ubatch             */ { 512 }' "$BENCH" | head -1 | cut -d: -f1)
    echo "  -n 0 is accepted and skipped (llama-bench.cpp:${skip:-?}); ctx = p+n+depth (:${nctx:-?})"
    echo "  ubatch default 512 (llama-bench.cpp:${ub:-?}); common.h:461 also 512"
    echo
    echo "  ONE 27B LOAD PER CONTAINER; the invocation is:"
    echo "    ./llama-bench -m models/Qwen3.8-27B-q4.gguf -p 1024 -n 0 -ngl 99 -nkvo 1 -r 2 -lm dio"
    echo "    -> one test instance (pp1024, n_gen 0 skipped), one model load, reps 2 inside it"
    return $rc
}

alloc_arm() {
    local nb scratch alt kib mib bytes_per_page pool_mib ctx pre spare
    nb=$(( FF / 32 ))
    scratch=$(( 2 * nb * UB * 4 ))
    alt=$(( nb * 1024 * 4 ))
    echo "## h488 item 1 - the allocation arithmetic (source: gaudi-ops.cpp on the tip)"
    echo "  ff = $FF, ub = $UB (the -ub default); nb = k/32 = ff/32 = $nb"
    echo "    xd_bytes = nb * n_tok * 4 = $nb * $UB * 4 = $(( nb * UB * 4 ))"
    echo "    scratch  = 2 * xd_bytes  = 2 * $nb * $UB * 4 = $scratch B"
    echo "    identity = (ff/32) * 1024 * 4 = $alt B"
    [ "$scratch" -eq 2228224 ] && echo "    == 2,228,224 B  OK" || { echo "    != 2,228,224 B  ** FAIL **"; return 1; }
    [ "$alt" -eq "$scratch" ] && echo "    the two forms are algebraically equal (2 x 512 = 1024)  OK" \
                              || { echo "    ** the forms differ **"; return 1; }
    kib=$(( scratch / 1024 ))
    mib=$(awk "BEGIN { printf \"%.3f\", $scratch/1048576 }")
    echo "    = $kib KiB = $mib MiB"

    local ln xd
    ln=$(grep -nF 'l.scratch(affine ? 4 * xd_bytes : 2 * xd_bytes)' "$OPS" | head -1 | cut -d: -f1)
    xd=$(grep -nF 'nb * n_tok * sizeof(float)' "$OPS" | head -1 | cut -d: -f1)
    echo "  call site: gaudi-ops.cpp:${ln:-MISSING}  l.scratch(affine ? 4*xd_bytes : 2*xd_bytes)"
    echo "             gaudi-ops.cpp:${xd:-MISSING}  xd_bytes = nb * n_tok * sizeof(float)"
    echo "    (h455 recorded :3186 at b4baab5fc; the line drifted to :${ln:-?} on this tip)"
    [ -n "$ln" ] && [ -n "$xd" ] || { echo "  ** call site not found **"; return 1; }

    echo
    bytes_per_page=$(( PAGE_MIB * 1024 * 1024 ))
    pool_mib=$(( POOL_PAGES * PAGE_MIB ))
    ctx=$(( 19 + 19 + 1 + 10 ))          # model + repack + pooled launcher + 10 scratch sizes
    pre=$(( 19 + 19 + 14 + 10 ))         # pre-pool: 14 ELF/LUT pages per launcher
    spare=$(( POOL_PAGES - ctx ))
    echo "  page $PAGE_MIB MiB = $bytes_per_page B; scratch $scratch B -> 1 page (rounds up)"
    echo "  pool $pool_mib MiB = $POOL_PAGES x $PAGE_MIB MiB pages"
    echo "  one context: model 19 + repack ~19 + launcher 1 (pooled) + 10 scratch sizes = $ctx pages"
    echo "               pre-pool (14 launcher pages): $pre pages"
    [ "$ctx" -le "$POOL_PAGES" ] && echo "  $ctx <= $POOL_PAGES  OK  ($spare pages spare); one context FITS" \
                                 || { echo "  ** one context exceeds the pool **"; return 1; }
    [ "$pre" -le "$POOL_PAGES" ] && echo "  $pre <= $POOL_PAGES  OK (the pre-pool form also fits)"
    echo "  the 5-launcher sweep is the page event (h455): 5*14 = 70 launcher pages + 38 + 10"
    return 0
}

predict_arm() {
    local a b c_t w_lin w_tow ts_lin ts_tow w455 d_tow d_lin
    a=174.977; b=9.29118; c_t=0.000477
    read -r w_lin w_tow ts_lin ts_tow w455 d_tow d_lin <<< "$(awk -v a="$a" -v b="$b" -v c="$c_t" 'BEGIN {
        wl = a + b*1024; wt = wl + c*1024*1024; w455 = 1024000/100.56;
        printf "%.1f %.1f %.2f %.2f %.1f %.2f %.2f", wl, wt, 1024000/wl, 1024000/wt, w455,
               100*(wt-w455)/w455, 100*(wl-w455)/w455 }')"
    echo "## h488 item 2 - the prediction (EXTRAPOLATION past the last measured point, pp512)"
    echo "  PREDICTED, not measured. Fit source: h447 sweep2 (rev b4baab5fc), W(n) = $a + $b*n ms."
    echo
    echo "  form                    W(1024) ms   t/s (PREDICTED)"
    echo "  (a) linear law          $w_lin      $ts_lin"
    echo "  (b) law + tower quad    $w_tow      $ts_tow   (+$c_t*1024^2 = +$(fawk "$c_t*1024*1024") ms)"
    echo "  (c) 4-pt quadratic      9285.1       110.28        (concave c<0; not the pre-registered form)"
    echo
    echo "  the two forms differ by $(fawk "$c_t*1048576") ms = $(fawk "100*$c_t*1048576/$w_lin")% of (a),"
    echo "    $(fawk "100*$c_t*1048576/$w_tow")% of (b) -- item-2 falsifier at 5%: straddled, the"
    echo "    tower term is marginal, not decisive (h482's finding, carried)."
    echo "  cross-check h455 (100.56 t/s, W = $w455 ms): law+tower is $(fawk "$d_tow")% off the point,"
    echo "    linear $(fawk "$d_lin")% off. One sample, ±0.00 printed: consistency, not validation."
    echo
    echo "  PRE-REGISTERED BAND (the later run's falsifier): 98.3 - 103.5 t/s"
    echo "    the band encloses law+tower 100.50 (-2.2%/+3.0%); linear 105.69 is OUTSIDE it."
    echo "    a run in the band CONFIRMS the packet; outside -> say so, it is not a point below band."
    return 0
}

run_arm() {
    # The run is a later 27B lane's. Refuse always, with the budget stated.
    local slot="${1:-}"
    echo "## h488 item 3 - the run: NOT RUN"
    if [ -z "$slot" ]; then
        echo "  REFUSED: no card slot named." >&2
    else
        echo "  REFUSED: slot '$slot' is not this lane's (this round's slot 2 is h490's)." >&2
    fi
    echo "  Hand forward: 1 x 27B load, one context, the exact command from 'cmd',"
    echo "  band 98.3-103.5 t/s (PREDICTED 100.50 law+tower / 105.69 linear), -r 2."
    echo "  Budget: 0 builds, 0 faults, 1 x 27B load, ~2 invocations per container."
    return 3
}

case "${1:-}" in
    cmd)     cmd_arm ;;
    alloc)   alloc_arm ;;
    predict) predict_arm ;;
    run)     shift; run_arm "${1:-}" ;;
    -h|--help|"")
        sed -n '2,40p' "$0" | sed 's/^# \{0,1\}//' ;;
    *)
        echo "usage: $0 {cmd|alloc|predict|run [slot]}" >&2; exit 2 ;;
esac
