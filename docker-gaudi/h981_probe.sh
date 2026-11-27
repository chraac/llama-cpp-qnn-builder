#!/bin/bash
# h981 -- the softplus epilogue's second half: localize the argmax flip, then
# ship or retire.
#
#   loc <tag> <sp> [layer:elem:ulps]
#        one 64-token greedy llama-cli run with GGML_GAUDI_CHAIN_DUMP=1
#        (GEMV_SP=<sp>; the optional third arg arms the bias perturb).
#        The CHAIN lines land in h981_chain_<tag>.<rev>.txt for an offline diff.
#   sweep <N>
#        the 4096-draw exact rung at model shape (K=5120, N=48), model-free:
#        record with GEMV_SP unset, verify with GEMV_SP=1, both SWEEP=N.
#   bench <tag> <sp>
#        llama-bench -p 0 -n 128 (tg128) with the census lines.
#   battery
#        the full op suite with the fusion armed.
set -u
[ -d /mnt/build_gaudi ] || { echo "h981: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h981.$REV.log"; : > "$LOG"
M=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM'

realdev() { grep -aq '\[gaudi-device\] hlthunk launcher: card' "$1" && ! grep -aq 'MOCK launcher' "$1"; }
gate() {
    realdev "$1" || { echo "  !! no card attestation ($1)" | tee -a "$LOG"; return 1; }
    if grep -Eq "$FAULT_RE" "$1"; then echo "  !! FAULT ($1)" | tee -a "$LOG"; grep -Em2 "$FAULT_RE" "$1" | tee -a "$LOG"; return 1; fi
    return 0
}

smoke() {
    ./gaudi-bringup smoke > "$OUT/h981_smoke.$REV.log" 2>&1
    grep -aqE 'card: HL2' "$OUT/h981_smoke.$REV.log" || { echo "  !! smoke" | tee -a "$LOG"; exit 2; }
}

case "${1:-loc}" in
loc)
    tag="$2"; sp="${3:-}"; pert="${4:-}"
    smoke
    log="$OUT/h981_loc_${tag}.$REV.log"; err="$OUT/h981_loc_${tag}.$REV.err"
    echo "== h981 loc $tag: GEMV_SP='$sp' PERTURB='$pert' ==" | tee -a "$LOG"
    env GGML_GAUDI_GEMV_SP="$sp" GGML_GAUDI_CHAIN_DUMP=1 \
        GGML_GAUDI_GEMV_BIAS_PERTURB="$pert" \
        ./llama-cli -m "$M" -c 512 \
        -p "Once upon a time there was a machine that could" -n 64 --ignore-eos \
        -ngl 99 -nkvo --temp 0 -st > "$log" 2> "$err" < /dev/null
    echo "  rc=$?" | tee -a "$LOG"
    gate "$err" || exit 1
    grep -a '^CHAIN ' "$err" > "$OUT/h981_chain_${tag}.$REV.txt"
    echo "  CHAIN lines: $(grep -ac '^CHAIN ' "$err" || true)" | tee -a "$LOG"
    echo "  PERTURB lines: $(grep -ac '^PERTURB ' "$err" || true)" | tee -a "$LOG"
    grep -a '^PERTURB ' "$err" | head -2 | sed 's/^/   /' | tee -a "$LOG"
    echo "  text sha: $(tr -d '\r' < "$log" | sed -E 's/\x1b\[[0-9;]*m//g' | sed -n "/^> Once upon a time/,\$p" | grep -v '^\[ Prompt' | sha256sum | cut -c1-16)" | tee -a "$LOG"
    ;;
sweep)
    n="${2:-4096}"
    smoke
    echo "== h981 sweep N=$n ==" | tee -a "$LOG"
    d="$OUT/h981_sweep_$n.dump"
    env GAUDI_EXACT_DUMP="$d" GAUDI_EXACT_PHASE=record GAUDI_EXACT_SWEEP="$n" \
        ./test-gaudi-exact-device --gtest_filter='GaudiExactDevice.BiasSoftplusScale' \
        > "$OUT/h981_sweep_rec.$REV.log" 2>&1
    echo "  record rc=$?" | tee -a "$LOG"
    env GAUDI_EXACT_DUMP="$d" GAUDI_EXACT_PHASE=verify GGML_GAUDI_GEMV_SP=1 GAUDI_EXACT_SWEEP="$n" \
        ./test-gaudi-exact-device --gtest_filter='GaudiExactDevice.BiasSoftplusScale' \
        > "$OUT/h981_sweep_ver.$REV.log" 2>&1
    echo "  verify rc=$?" | tee -a "$LOG"
    grep -aE '\[exact\] bias-softplus-scale' "$OUT/h981_sweep_ver.$REV.log" | tail -1 | sed 's/^/   /' | tee -a "$LOG"
    grep -aE 'FAILED|REFUSED' "$OUT/h981_sweep_ver.$REV.log" | head -3 | sed 's/^/   /' | tee -a "$LOG"
    ;;
bench)
    tag="$2"; sp="${3:-}"
    smoke
    log="$OUT/h981_bench_${tag}.$REV.log"; err="$OUT/h981_bench_${tag}.$REV.err"
    echo "== h981 bench $tag: GEMV_SP='$sp' ==" | tee -a "$LOG"
    env GGML_GAUDI_GEMV_SP="$sp" GGML_SCHED_DEBUG=2 GGML_GAUDI_LAUNCH_TIMING=1 \
        ./llama-bench -m "$M" -p 0 -n 128 -ngl 99 -nkvo 1 -r 1 > "$log" 2> "$err"
    echo "  rc=$?" | tee -a "$LOG"
    gate "$err" || exit 1
    grep -a 'tg128' "$log" | tail -1 | sed "s/^/   $tag  /" | tee -a "$LOG"
    grep -a 'sched_reserve: graph' "$err" | tail -1 | sed 's/^sched_reserve: /   /' | tee -a "$LOG"
    grep -a 'L10 pass cache FINAL' "$err" | tail -1 | sed 's/^/   /' | tee -a "$LOG"
    ;;
battery)
    smoke
    echo "== h981 battery (GEMV_SP on) ==" | tee -a "$LOG"
    env GGML_GAUDI_GEMV_SP=1 ./test-backend-ops test -b GAUDI0 > "$OUT/h981_battery.$REV.log" 2>&1
    echo "  rc=$?" | tee -a "$LOG"
    grep -aE 'tests passed|backends passed' "$OUT/h981_battery.$REV.log" | tail -2 | sed 's/^/   /' | tee -a "$LOG"
    echo "   FAIL lines: $(grep -ac 'FAIL' "$OUT/h981_battery.$REV.log" || true)" | tee -a "$LOG"
    ;;
*) echo "usage: h981_probe.sh loc|sweep|bench|battery ..." >&2; exit 2 ;;
esac
echo "== h981 done ==" | tee -a "$LOG"
