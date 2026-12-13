#!/bin/bash
# h1357 -- the MME claim as the f16/bf16 GEMM default: a claimed op at the pass's
# NORMAL chunking. Way A gives the claim a pass of its own (flush before its cast,
# flush after its trim), so a 26-list decode pass never carries the MME and the
# merged program stays under the one-256-B-chunk limit.
#
# The model is models/Qwen3.8-27B-auto.gguf (bf16, 54.6 GB). Its weights MUST be
# device-resident (h769: host-resident weights fail at the first MUL_MAT with
# `host map failed`), so `-lm none` is MANDATORY on the bench arms (the mmap path
# never calls set_tensor, so the weight stays on the host).
# ONE LOAD PER PROCESS/CONTAINER (the card host has 14 GB RAM; a load is ~90 s).
#
# Run INSIDE the device container, ONE arm per invocation:
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 --build-dir <tree> \
#       -- ./h1357_probe.sh <arm>
# run_device.sh does NOT ship scripts out of docker-gaudi/: copy this file into the
# tree first.
#
# ARMS
#   rbase  BASE + MUL_MAT=0          UNTRACED rate, the opt-out (pre-flip default)
#   rflip  BASE, flagless            UNTRACED rate, the flipped default
#   rdef   BASE + CLAIM              UNTRACED rate, the claim pinned explicitly
#   rqon   BASE + CLAIM + CHUNKS=1   UNTRACED rate, one op per pass (the reference
#                                    arm; run only if rdef needs one on this binary)
#   tbase  BASE + MUL_MAT=0          greedy text, the opt-out
#   tflip  BASE, flagless            greedy text, the flipped default
#   tdef   BASE + CLAIM              greedy text, the claim pinned explicitly
#   rflipc BASE, flagless, 32 tokens, -v + LAUNCH_TIMING + CLAIM_TRACE: a CENSUS,
#          not a rate. The gate is seam BOUND above 0 flagless, L10 hits above 0,
#          no refusal, no fault.
#   rdefc  BASE + CLAIM, as rflipc with the claim pinned (h1357 Item 1's arm).
#
# The Q4 arms (the product model, models/Qwen3.8-27B-q4.gguf, `-lm dio`, the
# flagless env of h1339/h1340's `xprod`: only GGML_GAUDI_KERNEL_PATH):
#   xbase  Q4 + MUL_MAT=0            UNTRACED rate, the opt-out
#   xflip  Q4, flagless              UNTRACED rate, the flipped default
#   xon    Q4 + CLAIM                UNTRACED rate, the claim pinned explicitly
#   xbasec / xflipc / xonc  as above, 32 tokens, -v + LAUNCH_TIMING (+CLAIM_TRACE):
#                                    a CENSUS, not a rate (L10 hits, seam counts)
#   xbaset / xflipt / xont  as above, greedy text (the Q4 graph must be unchanged)
#
# A second argument is a per-process tag (`xbase p1`), so several processes of
# one arm keep their own log: h1357_<arm>.<tag>.<rev>.log.
# ONE VARIABLE between base and claim arms: the claim (GGML_GAUDI_MME_MUL_MAT=1,
# GGML_GAUDI_MME_STATIC_OPCODE=sfg, GGML_GAUDI_MME_DT=bf16,
# GGML_GAUDI_MME_IN_PASS=1). The caches stay at their defaults (ON) in every arm.
# NEVER set GGML_GAUDI_MME_STREAM_SUBMIT (it binds compute0 a second time),
# GGML_GAUDI_TPC_LAUNCH_FORM, or any GGML_GAUDI_TPC_CMD*.
#
# THE FLIP (dev e6eaaed58b, h1357 Item 3): the claim is the DEFAULT now, so on a
# flipped build the meaning of the base arms changes. `rbase`/`tbase`/`xbase`/
# `xbaset` carry the OPT-OUT (GGML_GAUDI_MME_MUL_MAT=0 = the pre-flip product
# default); `rflip`/`tflip`/`xflip`/`xflipt` are FLAGLESS (the new default).
# DANGER: on a PRE-FLIP build `GGML_GAUDI_MME_MUL_MAT=0` is ON (the old on()
# parse), so the opt-out arms would turn the claim on. Every flip arm therefore
# refuses to run unless libggml-gaudi.so carries the flipped build's marker
# string. The seam lines (BOUND / QUEUED-IN-PASS) need GGML_GAUDI_CLAIM_TRACE
# since the flip; the census arms set it.
#
# Judge by the log text, not the exit status: a device fault leaves a
# clean-looking tail.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1357: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1357"; mkdir -p "$OUT" || exit 1
M27="${M27:-models/Qwen3.8-27B-auto.gguf}"
[ -f "$M27" ] || { echo "h1357: model missing: $M27" >&2; exit 1; }
M27Q4="${M27Q4:-models/Qwen3.8-27B-q4.gguf}"
M1BQ8="${M1BQ8:-models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf}"
M1BQ4="${M1BQ4:-models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf}"
PROMPT="The capital of France is"

ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault'

BASE=( GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
       GGML_GAUDI_WEIGHT_ON_DEVICE=1 GGML_GAUDI_DEVICE_MAX_ALLOC_MB=12288 )
CLAIM=( GGML_GAUDI_MME_MUL_MAT=1 GGML_GAUDI_MME_STATIC_OPCODE=sfg
        GGML_GAUDI_MME_DT=bf16 GGML_GAUDI_MME_IN_PASS=1 )

ARM="${1:-}"
# Optional second argument: a per-process tag, so several processes of one arm
# (the Q4 A/B runs three each) keep their own log instead of overwriting it.
TAG="${2:-}"
TEXT=0
Q4=0
FLIP=0
B1=0
N=128
EXTRA=()
VERB=""
MODEL="$M27"
LM=none
# Line-buffered stderr so the last lines before a driver kill reach the log.
LINEBUF=""
command -v stdbuf >/dev/null 2>&1 && LINEBUF="stdbuf -oL -eL"
case "$ARM" in
    # The flip (see the header): the opt-out is the pre-flip product default,
    # flagless is the new default. FLIP=1 marks an arm that needs the flipped
    # build; the guard below refuses it on anything older.
    rbase) EXTRA=( GGML_GAUDI_MME_MUL_MAT=0 ); FLIP=1 ;;
    rflip) EXTRA=(); FLIP=1 ;;
    tbase) TEXT=1; EXTRA=( GGML_GAUDI_MME_MUL_MAT=0 ); FLIP=1 ;;
    tflip) TEXT=1; EXTRA=(); FLIP=1 ;;
    # A CENSUS, not a rate: 32 tokens, -v, LAUNCH_TIMING and CLAIM_TRACE, so the
    # log carries the L10 census, the pass-cache FINAL line and the seam counts.
    # The gate is seam BOUND above 0 flagless, L10 hits above 0, no refusal, no
    # fault.
    rflipc) N=32; VERB="-v"; EXTRA=( GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_CLAIM_TRACE=1 ); FLIP=1 ;;
    # The explicit-knob arms. Unchanged in meaning: on a flipped build they
    # still pin MUL_MAT=1, IN_PASS=1, DT=bf16, STATIC_OPCODE=sfg.
    rdef)  EXTRA=( "${CLAIM[@]}" ) ;;
    rqon)  EXTRA=( "${CLAIM[@]}" GGML_GAUDI_BATCH_CHUNKS=1 ) ;;
    tdef)  TEXT=1; EXTRA=( "${CLAIM[@]}" ) ;;
    # h1357 Item 0 diagnosis: rdef with the per-pass trace and the op trace, so
    # the log names the passes around the fault. EXPECTED to reset the card
    # (rdef did, at the first claimed op of the second token); the point is the
    # last lines before the driver kills the process.
    rdeftrace) EXTRA=( "${CLAIM[@]}" GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_OP_TRACE=1 ); VERB="-v" ;;
    # h1357 Item 1: the claim with the prepared-pass cache ON (it is no longer
    # disabled under the knob). A CENSUS arm, not a rate: 32 tokens, -v and
    # LAUNCH_TIMING, so the log carries the L10 census and the pass-cache FINAL
    # line. The gate is L10 hits above 0 with no refusal and no fault.
    rdefc) N=32; VERB="-v"; EXTRA=( "${CLAIM[@]}" GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_CLAIM_TRACE=1 ) ;;
    # The Q4 product model. Before the flip: xbase flagless against xon (the
    # CLAIM set). After it: xbase is the opt-out and xflip is flagless; xon and
    # xont stay the explicit-knob arms. `c` arms are census arms (instrumented,
    # 32 tokens); `t` arms are greedy text (the Q4 graph must be unchanged).
    xbase)  Q4=1; EXTRA=( GGML_GAUDI_MME_MUL_MAT=0 ); FLIP=1 ;;
    xflip)  Q4=1; EXTRA=(); FLIP=1 ;;
    xbaset) Q4=1; TEXT=1; EXTRA=( GGML_GAUDI_MME_MUL_MAT=0 ); FLIP=1 ;;
    xflipt) Q4=1; TEXT=1; EXTRA=(); FLIP=1 ;;
    xflipc) Q4=1; N=32; VERB="-v"; EXTRA=( GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_CLAIM_TRACE=1 ); FLIP=1 ;;
    xon)    Q4=1; EXTRA=( "${CLAIM[@]}" ) ;;
    xbasec) Q4=1; N=32; VERB="-v"; EXTRA=( GGML_GAUDI_MME_MUL_MAT=0 GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_CLAIM_TRACE=1 ); FLIP=1 ;;
    xonc)   Q4=1; N=32; VERB="-v"; EXTRA=( "${CLAIM[@]}" GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_CLAIM_TRACE=1 ) ;;
    xont)   Q4=1; TEXT=1; EXTRA=( "${CLAIM[@]}" ) ;;
    # h1357 close-out: the 1B regression rows, flagless (b1) against the opt-out
    # (b1off) on the SAME binary. Both 1B models in one container; the argv is
    # h1339/h1344's b1 arm's, so the rows compare with that lane's.
    b1)    B1=1; EXTRA=(); FLIP=1 ;;
    b1off) B1=1; EXTRA=( GGML_GAUDI_MME_MUL_MAT=0 ); FLIP=1 ;;
    *) echo "usage: $0 <rbase|rflip|tbase|tflip|rflipc|rdef|rqon|tdef|rdeftrace|rdefc|xbase|xflip|xbaset|xflipt|xflipc|xon|xbasec|xonc|xont|b1|b1off> [tag]" >&2; exit 2 ;;
esac

if [ "$FLIP" = 1 ] && ! grep -aq 'weight is not on a device buffer' ./libggml-gaudi.so 2>/dev/null; then
    echo "h1357: $ARM needs the flipped build (dev e6eaaed58b or later); this tree's libggml-gaudi.so" \
         "carries no flip marker. Refusing: on a pre-flip build GGML_GAUDI_MME_MUL_MAT=0 is ON." >&2
    exit 3
fi

if [ "$Q4" = 1 ]; then
    [ -f "$M27Q4" ] || { echo "h1357: model missing: $M27Q4" >&2; exit 1; }
    MODEL="$M27Q4"; LM=dio
    BASE=( GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels )
fi

log="$OUT/h1357_${ARM}${TAG:+.$TAG}.${REV}.log"
out="$OUT/h1357_${ARM}${TAG:+.$TAG}.${REV}.out"

if [ "$B1" = 1 ]; then
    : >"$log"; : >"$out"
    rc=0
    for m in "$M1BQ8" "$M1BQ4"; do
        [ -f "$m" ] || { echo "h1357 $ARM: model missing: $m" >&2; exit 1; }
        {
            echo "=== h1357 $ARM${TAG:+.$TAG} @ rev=$REV $(date -u +%FT%TZ) model=$m ==="
            echo "binary: $(md5sum ./llama-bench ./libggml-gaudi.so 2>/dev/null | tr '\n' ' ')"
            echo "argv: ./llama-bench -m $m -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 -lm dio"
            echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels ${EXTRA[*]:-}"
        } >>"$log" 2>&1
        # Same argv as h1339/h1344's b1 arm. No -v: llama-bench drops the INFO
        # attestation line without it, so the table row's GAUDI backend column
        # and the absence of a MOCK line are the run proof here.
        env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels ${EXTRA[@]+"${EXTRA[@]}"} \
            ./llama-bench -m "$m" -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 -lm dio >>"$out" 2>>"$log" || rc=$?
    done
    {
        echo "--- END $ARM rc=$rc ---"
        echo "RESULT rc=$rc rev=$REV arm=$ARM${TAG:+.$TAG}"
        echo "LOGS $log ; $out"
        grep -q 'MOCK' "$log" && echo "  !! MOCK -- nothing ran"
        echo "  --- llama-bench table rows ---"
        grep -E '^\|.*(pp[0-9]+|tg[0-9]+)' "$out" | sed 's/^/     /' || true
        echo "  --- claim engagement (CLAIM_TRACE is unset here, so 0 is expected) ---"
        echo "     seam BOUND:            $(grep -c 'seam BOUND' "$log")"
        if grep -Eq "$FAULT_RE" "$log"; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "build: $REV arm=$ARM${TAG:+.$TAG} rc=$rc"
    } | tee -a "$log"
    exit $rc
fi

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

{
    echo "=== h1357 $ARM${TAG:+.$TAG} @ rev=$REV $(date -u +%FT%TZ) model=$MODEL ==="
    echo "binary: $(md5sum ./llama-bench ./llama-cli ./libggml-gaudi.so 2>/dev/null | tr '\n' ' ')"
    if [ "$TEXT" = 1 ]; then
        echo "argv: ./llama-cli -m $MODEL -c 512 -p '$PROMPT' -n 64 --ignore-eos -ngl 99 --temp 0 -st -lm $LM"
    else
        echo "argv: ./llama-bench -m $MODEL -p 0 -n $N -r 1 -ngl 99 -lm $LM $VERB"
    fi
    echo "env: ${BASE[*]} ${EXTRA[*]:-}"
    echo "--- BEGIN $ARM ---"
} >"$log" 2>&1

if [ "$TEXT" = 1 ]; then
    # The h1274 text arm's command and prompt handling, with the load mode this
    # device-weights model needs (`-lm none`: its weight must be placed, not mmapped).
    env "${BASE[@]}" ${EXTRA[@]+"${EXTRA[@]}"} \
        ./llama-cli -m "$MODEL" -c 512 -p "$PROMPT" -n 64 --ignore-eos \
        -ngl 99 --temp 0 -st -lm "$LM" >"$out" 2>>"$log"
    rc=$?
    rss=0
else
    # No `timeout` wrapper: the sampler reads /proc/$pid/status, which must be
    # the benchmark's own process. The caller bounds the arm instead.
    env "${BASE[@]}" ${EXTRA[@]+"${EXTRA[@]}"} $LINEBUF \
        ./llama-bench -m "$MODEL" -p 0 -n "$N" -r 1 -ngl 99 -lm "$LM" $VERB >"$out" 2>>"$log" &
    pid=$!
    rss=$(peak_rss "$pid")
    wait "$pid"; rc=$?
fi

{
    echo "--- END $ARM${TAG:+.$TAG} rc=$rc rss_peak_kib=$rss ---"
    echo "RESULT rc=$rc rss_peak_kib=$rss rev=$REV arm=$ARM${TAG:+.$TAG}"
    echo "LOGS $log ; $out"
    grep -m1 "$ATTR" "$log" | sed 's/^/  attest: /' || echo "  !! no attestation line"
    grep -q 'MOCK' "$log" && echo "  !! MOCK -- nothing ran"
    grep -m1 'load time =' "$log" | sed 's/^/  /' || echo "  !! no 'load time' (load did NOT complete)"
    grep -m1 'GAUDI0 model buffer size' "$log" | sed 's/^/  /' || true
    grep -m1 'CPU model buffer size' "$log" | sed 's/^/  /' || true
    echo "  --- llama-bench table rows ---"
    grep -E '^\|.*(pp[0-9]+|tg[0-9]+)' "$out" "$log" 2>/dev/null | sed 's/^/     /' || echo "     (no pp/tg rows)"
    if [ "$TEXT" = 1 ]; then
        echo "  --- text arm ---"
        echo "     stdout bytes: $(stat -c %s "$out" 2>/dev/null || echo 0)"
        echo "     stdout sha256: $(sha256sum "$out" 2>/dev/null | cut -d' ' -f1)"
        if [ -f tools/cli_text_diff.py ]; then
            python3 -I tools/cli_text_diff.py "$out" "$out" --show 2>&1 | head -2 | sed 's/^/     /'
        fi
    fi
    echo "  --- claim engagement ---"
    echo "     seam BOUND:            $(grep -c 'seam BOUND' "$log")"
    echo "     QUEUED-IN-PASS:        $(grep -c 'QUEUED-IN-PASS' "$log")"
    echo "     queue-in-pass refused: $(grep -c 'queue-in-pass refused' "$log")"
    echo "     scal-pass submit refused: $(grep -c 'scal-pass: submit refused' "$log")"
    echo "  --- census (needs -v and GGML_GAUDI_LAUNCH_TIMING) ---"
    grep -E 'chunks: .* total|L10 census|L10 pass cache FINAL|scal list cache FINAL' "$log" | tail -n 6 | sed 's/^/     /' || true
    if [ -n "$VERB" ]; then
        echo "  --- last pass trace lines ---"
        grep -a '\[gaudi-scal-pass\] pass=' "$log" | tail -n 10 | cut -c1-260 | sed 's/^/     /'
        echo "  --- last submit lines ---"
        grep -aE 'scal-tpc-pass: submitted|scal-stream: vendor compute0 submitted' "$log" | tail -n 6 | cut -c1-220 | sed 's/^/     /'
        echo "  --- last op trace lines ---"
        grep -a '\[gaudi-op\]' "$log" | tail -n 10 | cut -c1-200 | sed 's/^/     /'
    fi
    echo "  --- failure sites ---"
    grep -m5 'host map failed\|failed to run\|error loading model\|failed to load model\|unable to allocate\|Compute error\|failed to compute\|op not supported\|stall' "$log" | sed 's/^/  !! /' || true
    if grep -Eq "$FAULT_RE" "$log"; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
    echo "build: $REV arm=$ARM${TAG:+.$TAG} rc=$rc"
} | tee -a "$log"
exit $rc
