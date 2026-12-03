#!/bin/bash
# h1249 item 1 BEFORE arm + the h1250 baselines. Zero build. Runs INSIDE the
# device container, cwd /mnt/build_gaudi.
#
#   T: the Q4_KERNEL spelling ladder on the 1B (traced, 5 x 1B loads). Each
#      arm sets GGML_GAUDI_Q4_KERNEL to one spelling and runs llama-cli -n 2
#      under Q8_TRACE + OP_TRACE + -v; the launch census
#      (docker-gaudi/tools/launch_census.py) says which body LAUNCHED at
#      n_tok == 1.  Prediction from source (gaudi-ops.cpp q4_blk128_eligible):
#        ggml_gemv_q4_0_blk128shuf      -> xp   (today's compose default)
#        ggml_gemv_q4_0_blk128shuf_xp   -> zp   (the trap: naming the FAST body)
#        ggml_gemv_q4_0_blk128shuf_xr   -> zp   (the trap)
#        gemv_q4_0_blk128shuf           -> zp   (bare name)
#        (empty)                        -> zp   (documented opt-out)
#   B: the flagless baselines at these binaries -- 1B tg64 (-n 64 -r 5) and
#      27B pp512/tg64 (-p 512 -n 64 -r 5); 1 + 1 model loads.
#   X: the text gate for the bare spelling (untraced, 16 tokens, 3 x 1B
#      loads): compose default vs `gemv_q4_0_blk128shuf` vs `..._shuf_xp`.
#      Added after the T arm: the bare spelling launched a kernel UNDER THAT
#      BARE NAME 448 times (the forced-name path, natural-plane geometry) and
#      the 2-token generation was newlines where every other spelling gave
#      "The capital".
#
# The binaries are whatever build_gaudi holds: read build_rev.txt AND say in
# the record which targets are from that rev (a --targets subset build leaves
# the others at their own rev).
set -u
[ -d /mnt/build_gaudi ] || { echo "h1249: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
export LD_LIBRARY_PATH="/mnt/build_gaudi:${LD_LIBRARY_PATH:-}"
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels

M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
M27=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|completion STALLED|Device or resource busy|hlthunk_device_memory_alloc failed'

lut_gate() {
    [ -f /mnt/build_gaudi/kernels/tpc_func_lut.bin ] && [ -f /mnt/build_gaudi/kernels/tpc_func_lut32.bin ] \
        || { echo "  !! LUT arena incomplete -- refusing a model load (h525)" >&2; exit 1; }
}
attest() {
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || { echo "  !! NO ATTESTATION $1" >&2; return 1; }
    grep -q '\[gaudi-device\] MOCK launcher' "$1" && { echo "  !! MOCK $1" >&2; return 1; }
    grep -m1 '\[gaudi-device\] hlthunk launcher: card' "$1" | sed 's/^/  /'
    return 0
}
fault_gate() {
    if grep -Eq "$FAULT_RE" "$1"; then echo "  !! FAULT in $1:" >&2; grep -Em3 "$FAULT_RE" "$1" >&2; return 1; fi
    return 0
}

gate_arm() { # $1 id, $2 value of GGML_GAUDI_Q4_KERNEL (may be empty)
    local id="$1" val="$2" log rc
    log="$OUT/h1249_gate_${id}.$REV.log"
    env -u GGML_GAUDI_Q4_XD_IN_PLANE -u GGML_GAUDI_Q4_XD_IN_PLANE_BIAS \
        GGML_GAUDI_Q4_KERNEL="$val" GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1 \
        ./llama-cli -m "$M1" -c 512 -p "The capital of France is" \
        -n 2 --ignore-eos -ngl 99 --temp 0 -st -v > "$log" 2>&1
    rc=$?
    echo "== gate $id rc=$rc Q4_KERNEL='$val' log=$log"
    attest "$log" || return 1
    fault_gate "$log" || return 1
    # the launched reader kernels at every n_tok (the census splits by n_tok offline)
    grep -oE "launch trace: ggml_gemv_q4_0_[a-z0-9_]+ entry" "$log" | sort | uniq -c | sed 's/^/  /'
    return 0
}

bench_arm() { # $1 id, $2 model, $3... bench args
    local id="$1" model="$2" log rc; shift 2
    log="$OUT/h1249_base_${id}.$REV.log"
    # flagless: whatever the compose file provides (GGML_GAUDI_Q4_KERNEL's
    # default value included) reaches the process untouched.
    env -u GGML_GAUDI_Q8_TRACE -u GGML_GAUDI_OP_TRACE \
        -u GGML_GAUDI_Q4_DECODE_PARTS -u GGML_GAUDI_Q4_ROT \
        ./llama-bench -m "$model" "$@" > "$log" 2>&1
    rc=$?
    echo "== bench $id rc=$rc log=$log"
    attest "$log" || return 1
    fault_gate "$log" || return 1
    sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -E '^\| [A-Za-z]|^\| +[0-9]' | sed 's/^/  /'
    echo "  CENSUS $(grep -m1 '\[gaudi-timing\] --- L10 census:' "$log" | sed 's/.*submitted/submitted/;s/ ---//')"
    return 0
}

text_arm() { # $1 id, $2 value of GGML_GAUDI_Q4_KERNEL, or UNSET for the compose default
    local id="$1" val="$2" log rc text sha
    log="$OUT/h1249_text_${id}.$REV.log"
    if [ "$val" = UNSET ]; then
        ./llama-cli -m "$M1" -c 512 -p "The capital of France is" -n 16 \
            --ignore-eos -ngl 99 --temp 0 -st > "$log" 2>&1
    else
        env GGML_GAUDI_Q4_KERNEL="$val" ./llama-cli -m "$M1" -c 512 -p "The capital of France is" -n 16 \
            --ignore-eos -ngl 99 --temp 0 -st > "$log" 2>&1
    fi
    rc=$?
    echo "== text $id rc=$rc Q4_KERNEL='$val' log=$log"
    attest "$log" || return 1
    fault_gate "$log" || return 1
    # the streamed content tokens, concatenated (the compose default is the reference)
    text="$(sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -o '"content":"[^"]*"' | sed 's/^"content":"//; s/"$//' | tr -d '\n')"
    sha="$(printf '%s' "$text" | sha256sum | cut -c1-16)"
    echo "  TEXT sha256/$sha len=${#text}: [$text]"
    return 0
}

lut_gate
echo "build_rev.txt = $REV"
case "${1:-}" in
    T) gate_arm default ggml_gemv_q4_0_blk128shuf    || exit 1
       gate_arm xp      ggml_gemv_q4_0_blk128shuf_xp || exit 1
       gate_arm xr      ggml_gemv_q4_0_blk128shuf_xr || exit 1
       gate_arm bare    gemv_q4_0_blk128shuf         || exit 1
       gate_arm empty   ""                           || exit 1 ;;
    X) text_arm default UNSET                  || exit 1
       text_arm bare    gemv_q4_0_blk128shuf  || exit 1
       text_arm xp      ggml_gemv_q4_0_blk128shuf_xp || exit 1 ;;
    B) bench_arm 1b "$M1"  -n 64 -r 5 -ngl 99 -lm dio || exit 1
       bench_arm 27b "$M27" -p 512 -n 64 -r 5 -ngl 99 -lm dio || exit 1 ;;
    *) echo "usage: $0 T|X|B" >&2; exit 2 ;;
esac
echo "[h1249 $1] done"
