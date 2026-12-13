#!/bin/bash
# h1356 -- what is a quantizer launch worth? The skip-quantizer timing arm
# (GGML_GAUDI_Q4_SKIP_QUANT) beside the flagless default and the fused route
# (GGML_GAUDI_Q4_FUSE_KMAX) in the 27B's decode path. One arm per invocation;
# every run is ONE process (the knobs are read once per process). Both knobs
# are OFF unless an arm sets one; the "default" arm sets nothing.
#
# THE SKIP ARM'S OUTPUT IS WRONG BY DESIGN (the GEMV reads a stale plane). It is
# a timing probe: it never goes into the text gate, a determinism run or the
# regression set, and it is never left on.
#
#   ab     <kmax> <order>  27B llama-bench tg64, cache on (the default), trace off,
#                          -r 3 per process; <order> is a string of d/s/f letters
#                          (d = flagless default, s = skip-quantizer probe,
#                          f = fused), e.g. dsffsd
#   text   <kmax|default>  27B llama-cli, 64 greedy tokens, trace OFF: the text gate
#                          (the default and the fused arm only)
#   skips                  27B llama-cli, 16 tokens, Q8_TRACE on, pass cache off:
#                          which launches skip their quantizer (a count, not a timing)
#   b1                    the 1B rows alone (both knobs off)
#   regress                the regression set with both knobs at their default (off):
#                          1B rows, MUL_MAT battery, determinism, d4chk
#
# Transport: copy this script into the gate's tree before the sync and run it as
# ONE in-container command:
#   ./docker-gaudi/run_device.sh --host <h> --build-dir ../build_gaudi_fuse -- ./h1356_probe.sh <arm> ...
set -u

[ -d /mnt/build_gaudi ] || { echo "h1356: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1356"
mkdir -p "$OUT" || exit 1
PFX=h1356
ARM="${1:-}"
M27="${M27:-models/Qwen3.8-27B-q4.gguf}"
M1BQ8="${M1BQ8:-models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf}"
M1BQ4="${M1BQ4:-models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf}"
PROMPT="Once upon a time there was a machine that could"
HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|no usable device|device reset|no TPC function LUTs|spills to VLM|repack: reading the weight back failed|upload failed|host map failed'

say() { echo "$@"; }

smoke() {
    local log="$OUT/${PFX}_${ARM}_smoke.$REV.log"
    ./gaudi-bringup smoke > "$log" 2>&1
    if ! grep -aqE 'card: HL2' "$log"; then
        say "  !! smoke: no HL2 card ($log)"
        return 1
    fi
    say "  ATTEST $(grep -aoE 'hlthunk launcher: card [^|]*|card: HL[0-9]+ +dram: [0-9]+ MB +tpcs: [0-9]+' "$log" | head -1)"
    return 0
}

# h1348: a tree without the TPC LUT payload faulted the device twice. Refuse to run.
lut_gate() {
    if [ ! -f kernels/tpc_func_lut.bin ] || [ ! -f kernels/tpc_func_lut32.bin ]; then
        say "  !! no TPC LUT payload in ./kernels -- refusing to run (h1348 faulted the device twice)"
        return 1
    fi
    say "  LUT: func $(stat -c %s kernels/tpc_func_lut.bin) B / func32 $(stat -c %s kernels/tpc_func_lut32.bin) B, rev $REV"
    return 0
}

# fuse_env <kmax|default> -> the knob assignment for `env`, or nothing
fuse_env() {
    case "$1" in
        default) echo "" ;;
        *) echo "GGML_GAUDI_Q4_FUSE_KMAX=$1" ;;
    esac
}

# The generation text alone: stdout from the prompt echo on, instrumentation
# stripped (the `[gaudi-*]` INFO lines and the `[ Prompt` line interleave).
text_of() {
    tr -d '\r' < "$1" | sed -E 's/\x1b\[[0-9;]*m//g' | sed -n "/^> Once upon a time/,\$p" | grep -v '^\[ Prompt' | grep -v '^\[gaudi-'
}

faults() {
    if grep -aqE "$HARD_RE" "$1"; then
        say "  !! HARD-FAULT signature in $1"
        return 1
    fi
    say "  faults: none in $1"
    return 0
}

# cli_run <tag> <kmax|default> <ntok> <trace 0|1> [extra env] -> $OUT/${PFX}_${tag}.$REV.{log,err,txt}
cli_run() {
    local tag=$1 km=$2 ntok=$3 tr=$4 extra="${5:-}"
    local log="$OUT/${PFX}_${tag}.$REV.log" err="$OUT/${PFX}_${tag}.$REV.err" txt="$OUT/${PFX}_${tag}.$REV.txt"
    local fe; fe=$(fuse_env "$km")
    rm -f "$log" "$err" "$txt"
    # shellcheck disable=SC2086
    env $fe $([ "$tr" = 1 ] && echo GGML_GAUDI_Q8_TRACE=1) $extra \
        ./llama-cli -m "$M27" -c 512 -p "$PROMPT" -n "$ntok" --ignore-eos \
        -ngl 99 -nkvo --temp 0 -st > "$log" 2> "$err" < /dev/null
    local rc=$?
    text_of "$log" > "$txt"
    local sha; sha=$(sha256sum < "$txt" | cut -c1-16)
    say "== $tag kmax=$km ntok=$ntok trace=$tr rc=$rc text_bytes=$(stat -c %s "$txt" 2>/dev/null || echo 0) text_sha=$sha"
    grep -aE 'Q4 fused quantizer\+GEMV ENGAGED|Q4 SKIP-QUANT ENGAGED|Q4 decode body|Q4 xd-in-plane ENGAGED|hlthunk launcher: card' "$err" | sed 's/^/   /' | cut -c1-170
    faults "$err" || return 3
    [ "$rc" -ne 0 ] && return 3
    [ ! -s "$txt" ] && { say "  !! EMPTY text"; return 3; }
    return 0
}

case "$ARM" in
ab)
    smoke || exit 2
    lut_gate || exit 2
    km="${2:-}"
    order="${3:-dsffsd}"
    [ -n "$km" ] || { echo "usage: $0 ab <kmax> <order>" >&2; exit 1; }
    i=0
    while [ "$i" -lt "${#order}" ]; do
        c="${order:$i:1}"
        i=$((i + 1))
        case "$c" in
            d) fe=""; arm=default ;;
            s) fe="GGML_GAUDI_Q4_SKIP_QUANT=1"; arm=skip ;;
            f) fe="GGML_GAUDI_Q4_FUSE_KMAX=$km"; arm=fused ;;
            *) say "!! bad order letter '$c'"; exit 1 ;;
        esac
        log="$OUT/${PFX}_ab${i}_${arm}.$REV.log"
        out="$OUT/${PFX}_ab${i}_${arm}.$REV.out"
        rm -f "$log" "$out"
        say "== ab $i/${#order} arm=$arm kmax=$km (cache on, trace off, -r 3)"
        # shellcheck disable=SC2086
        env GGML_GAUDI_LAUNCH_TIMING=1 $fe \
            ./llama-bench -m "$M27" -p 32 -n 64 -r 3 -lm dio -ngl 99 -nkvo 1 > "$out" 2> "$log"
        rc=$?
        say "   rc=$rc  binary: $(md5sum ./llama-bench ./libggml-gaudi.so 2>/dev/null | tr '\n' ' ')"
        grep -aE '^\|.*(pp32|tg64)' "$out" | sed 's/^/   /'
        grep -a 'L10 pass cache:' "$log" | tail -1 | sed 's/^/   /'
        grep -aE 'Q4 fused quantizer\+GEMV ENGAGED|Q4 SKIP-QUANT ENGAGED|Q4 decode body' "$log" | sed 's/^/   /' | cut -c1-170
        # The A/B keeps the trace off, so the counts are the timing summary's
        # counter lines (the last block is the process total; it prints twice).
        echo "   $(grep -a 'quantize:' "$log" | tail -1 | sed 's/.*--- //')  |  $(grep -a 'fused q4 gemv:' "$log" | tail -1 | sed 's/.*--- //; s/^/fused counter: /')"
        grep -a 'gaudi-timing\] --- chunks:' "$log" | tail -1 | sed 's/^/   /'
        faults "$log" || exit 3
        [ "$rc" -ne 0 ] && { say "!! bench rc=$rc"; exit 3; }
    done
    exit 0
    ;;
text)
    smoke || exit 2
    lut_gate || exit 2
    km="${2:-}"
    [ -n "$km" ] || { echo "usage: $0 text <kmax|default>" >&2; exit 1; }
    cli_run "text_$km" "$km" 64 0 || { say "!! text run failed"; exit 3; }
    txt="$OUT/${PFX}_text_$km.$REV.txt"
    say "  --- first 160 chars ---"
    head -c 160 "$txt" | sed 's/^/   /'
    say ""
    exit 0
    ;;
skips)
    smoke || exit 2
    lut_gate || exit 2
    # The pass cache is OFF for the count (a hit skips the node loop, so with it
    # on only the passes that missed are traced). This arm counts; it does not
    # time, and its text is wrong by design.
    cli_run "skips" default 16 1 "GGML_GAUDI_PASS_CACHE=0 GGML_GAUDI_Q4_SKIP_QUANT=1" || { say "!! skips run failed"; exit 3; }
    err="$OUT/${PFX}_skips.$REV.err"
    runs=$(sed -n 's/.*eval time = .* ms \/ *\([0-9][0-9]*\) runs.*/\1/p' "$err" | tail -1)
    say "  decode runs (eval): ${runs:-unknown}; pass cache OFF for this arm"
    say "  --- q4 launches in the decode graphs (n_tok == 1): kernel k n items | launches | per token; SKIPPED = no quantizer launch ---"
    awk '
        /q4 trace: DISPATCH dst / {
            name=$6; k=$8; n=$10; nt=$12;
            if (first == "") first = name;
            if (name == first) { g++; gnt[g] = nt; }
            cur = g;
            if (gnt[cur] == 1) { dk="k="k" n="n; dcount[dk]++; }
        }
        /q4 trace: LAUNCH kernel / {
            kern=$6; k=$8; n=$10; nt=$12; it=$14;
            if (cur > 0 && gnt[cur] == 1) {
                key=kern" k="k" n="n" items="it; c[key]++; tot++; gcount[cur]++;
                if (kern ~ /_xp_fr$/) fused++;
            }
        }
        /quantize SKIPPED/ {
            if (cur > 0 && gnt[cur] == 1) { sk++; gskip[cur]++; }
        }
        END {
            ng = 0; gmin = -1; gmax = -1;
            for (i = 1; i <= g; i++) if (gnt[i] == 1) {
                ng++;
                if (gmin < 0 || gcount[i] < gmin) gmin = gcount[i];
                if (gcount[i] > gmax) gmax = gcount[i];
            }
            for (key in c) printf "  %-58s %6d %8.2f\n", key, c[key], c[key]/ng;
            printf "  TOTAL decode launches %d over %d decode graph(s) = %.2f/token (per graph min %d max %d); fused %d = %.2f/token\n", tot, ng, tot/ng, gmin, gmax, fused, fused/ng;
            printf "  SKIPPED quantizer launches %d over %d decode graph(s) = %.2f/token\n", sk, ng, sk/ng;
            for (dk in dcount) printf "  DISPATCH %-22s %6d  %.2f/token\n", dk, dcount[dk], dcount[dk]/ng;
            for (i = 1; i <= g; i++) printf "  GRAPH %d n_tok %d launches %d skipped %d\n", i, gnt[i], gcount[i]+0, gskip[i]+0;
        }' "$err" | sort
    echo "   SKIPPED lines (all graphs): $(grep -ac 'quantize SKIPPED' "$err")"
    echo "   LAUNCH lines (all graphs): $(grep -ac 'LAUNCH kernel' "$err")"
    echo "   DISPATCH lines (all graphs): $(grep -ac 'DISPATCH dst' "$err")"
    exit 0
    ;;
b1)
    smoke || exit 2
    lut_gate || exit 2
    say "== b1: 1B rows (both knobs off), rev $REV"
    for m in "$M1BQ8" "$M1BQ4"; do
        [ -f "$m" ] || { say "  !! model missing: $m"; exit 1; }
        log="$OUT/${PFX}_b1_$(basename "$m" .gguf).$REV.log"
        out="$OUT/${PFX}_b1_$(basename "$m" .gguf).$REV.out"
        rm -f "$log" "$out"
        env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
            ./llama-bench -m "$m" -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 -lm dio > "$out" 2> "$log"
        say "   $(basename "$m"): rc=$?"
        grep -aE '^\|.*(pp32|tg16)' "$out" | sed 's/^/     /'
        faults "$log" || exit 3
    done
    exit 0
    ;;
regress)
    smoke || exit 2
    lut_gate || exit 2
    say "== regress: 1B rows (both knobs off)"
    for m in "$M1BQ8" "$M1BQ4"; do
        [ -f "$m" ] || { say "  !! model missing: $m"; exit 1; }
        log="$OUT/${PFX}_b1_$(basename "$m" .gguf).$REV.log"
        out="$OUT/${PFX}_b1_$(basename "$m" .gguf).$REV.out"
        env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
            ./llama-bench -m "$m" -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 -lm dio > "$out" 2> "$log"
        say "   $(basename "$m"): rc=$?"
        grep -aE '^\|.*(pp32|tg16)' "$out" | sed 's/^/     /'
        faults "$log" || exit 3
    done
    say "== regress: MUL_MAT battery"
    log="$OUT/${PFX}_battery.$REV.log"
    ./test-backend-ops test -b GAUDI0 > "$log" 2>&1
    say "   rc=$?  $(grep -aE 'tests passed' "$log" | tail -1)"
    grep -aE 'MUL_MAT' "$log" | grep -aE 'tests passed|OK|FAIL' | tail -3 | sed 's/^/     /'
    grep -aE 'Backend GAUDI: (OK|FAIL)|backends passed' "$log" | tail -3 | sed 's/^/     /'
    faults "$log" || exit 3
    say "== regress: determinism 1B (8 runs)"
    log="$OUT/${PFX}_det1b.$REV.log"
    env P1_MODEL="$M1BQ8" P1_RUNS=8 ./p1_race.sh -c 512 > "$log" 2>&1
    say "   rc=$?  $(grep -aE 'deterministic|[0-9]+/[0-9]+' "$log" | tail -2 | tr '\n' ' ')"
    tail -4 "$log" | sed 's/^/     /'
    say "== regress: determinism 27B q4 (2 runs)"
    log="$OUT/${PFX}_det27.$REV.log"
    env P1_MODEL="$M27" P1_RUNS=2 ./p1_race.sh -c 512 > "$log" 2>&1
    say "   rc=$?  $(grep -aE 'deterministic|[0-9]+/[0-9]+' "$log" | tail -2 | tr '\n' ' ')"
    tail -4 "$log" | sed 's/^/     /'
    say "== regress: d4chk (27B pair, D4_Q4=1, -n 1)"
    log="$OUT/${PFX}_d4chk.$REV.log"
    env GGML_GAUDI_D4_Q4=1 GGML_GAUDI_D4_Q4_CHECK=1 \
        ./llama-cli -m "$M27" -c 512 -p France -n 1 -ngl 99 -nkvo -lm dio -st --temp 0 < /dev/null > "$log" 2>&1
    rc=$?
    nchk=$(grep -ac 'gaudi-d4chk' "$log")
    bad=$(grep -a 'gaudi-d4chk' "$log" | grep -cE 'up bad [1-9]|gate bad [1-9]')
    ctl=$(grep -a 'gaudi-d4chk' "$log" | grep -cE 'ctl bad [1-9]')
    say "   rc=$rc self-checks=$nchk fused!=single=$bad ctl-fail=$ctl"
    faults "$log" || exit 3
    exit 0
    ;;
*)
    echo "usage: $0 ab <kmax> <order> | text <kmax|default> | skips | b1 | regress" >&2
    exit 1
    ;;
esac
