#!/bin/bash
# h941: fuse the GDN l2-norm's uniform SCALE into the device RMS_NORM by reusing
# the L8 ggml_rms_norm_scale_f32 body, so the 96 solo SCALE islands per token
# lose their launch. Default ON; the same-binary OFF arm is GGML_GAUDI_RMS_SCALE_FUSED=0
# (strict: unset/empty/"0" = OFF, "1" = ON). The L8 MUL form (GGML_GAUDI_RMS_NORM_SCALE)
# stays at its shipped default in BOTH arms, so the A/B isolates the SCALE fold.
#
# Engagement proof: the model-free rung shows the pair as 2 launches (rms_norm +
# ggml_scale_f32) vs 1 (ggml_rms_norm_scale_f32); the 27B arms show the fused
# claim adds ZERO device launches (ops equal to OFF) while tg128 drops -- a stale
# claim that did not fuse would ADD 96 ops/token, and a claim that did not fire
# would leave tg128 equal.
set -u
[ -d /mnt/build_gaudi ] || { echo "h941: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h941.$REV.log"; : > "$LOG"
M=models/Qwen3.8-27B-q4.gguf
BIN=./test-gaudi-exact-device
FAULT_RE='repack: reading the weight back failed|upload failed|tpbw_rresp_err|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED'

realdev() { grep -aq '\[gaudi-device\] hlthunk launcher: card' "$1" && ! grep -aq 'MOCK launcher' "$1"; }

# --- canary: card alive before any 27B load ---
./gaudi-bringup smoke > "$OUT/h941_smoke.$REV.log" 2>&1
if ! grep -aqE 'gaudi-bringup: smoke OK|card: HL2' "$OUT/h941_smoke.$REV.log" || grep -aq 'MOCK' "$OUT/h941_smoke.$REV.log"; then
    echo "  !! smoke: no card attestation -- aborting" | tee -a "$LOG"; exit 2
fi
echo "  smoke: $(grep -aoE 'card: HL[0-9]+' "$OUT/h941_smoke.$REV.log" | head -1) OK" | tee -a "$LOG"

# --- exactness rung (model-free): record the two-launch chain, verify the fused ---
# Both knobs off in the record arm so BOTH tests (MUL form + scalar form) take the
# two-launch chain; both default-on in verify. The dump path is FIXED per test so
# the record and verify processes (separate invocations) share the same file.
exact_arm() { # dumpkey tag phase filter [env...]
    local dkey="$1" tag="$2" phase="$3" filt="$4"; shift 4
    local log="$OUT/h941_ex_${tag}.$REV.log" err="$OUT/h941_ex_${tag}.$REV.err"
    env "$@" GAUDI_EXACT_DUMP="$OUT/h941_dump_${dkey}.bin" GAUDI_EXACT_PHASE="$phase" "$BIN" \
        --gtest_filter="$filt" > "$log" 2> "$err"
    if ! realdev "$err"; then echo "  !! $tag: no card attestation ($err)" | tee -a "$LOG"; return 1; fi
    grep -aE '^\[ *OK|^\[ *FAILED|^\[exact\].*n_diff' "$log" | sed 's/^/   /' | tee -a "$LOG"
    grep -aoE 'kernel=(ggml_rms_norm_scale_f32|ggml_rms_norm_f32|ggml_scale_f32)' "$err" | sort | uniq -c \
        | sed 's/^/   /' | tee -a "$LOG"
}
echo "== exactness: GDN shape {128,16}, two-launch chain vs fused ==" | tee -a "$LOG"
[ -x "$BIN" ] || { echo "  !! $BIN missing" >&2; exit 1; }
MODE="${1:-all}"
if [ "$MODE" = all ] || [ "$MODE" = exact ]; then
exact_arm scalar scalar_record record 'GaudiExactDevice.FusedNormScaleScalar' GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_DUMP_DESC=1 GGML_GAUDI_RMS_SCALE_FUSED=0
exact_arm scalar scalar_verify verify 'GaudiExactDevice.FusedNormScaleScalar' GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_DUMP_DESC=1
exact_arm mul    mul_record    record 'GaudiExactDevice.FusedNormScale'       GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_RMS_NORM_SCALE=0 GGML_GAUDI_RMS_SCALE_FUSED=0
exact_arm mul    mul_verify    verify 'GaudiExactDevice.FusedNormScale'       GGML_GAUDI_LAUNCH_TIMING=1
fi
if [ "$MODE" != exact ]; then

# --- price: 27B -nkvo 1 tg128, ON/OFF alternating, same binary, one container ---
bench() { # tag, FUSED value
    local tag="$1" val="$2"
    env GGML_GAUDI_RMS_SCALE_FUSED="$val" GGML_SCHED_DEBUG=2 ./llama-bench -m "$M" -p 0 -n 128 \
        -ngl 99 -nkvo 1 -r 2 > "$OUT/h941_${tag}.$REV.log" 2> "$OUT/h941_${tag}.$REV.err"
    local ts census ops chunks att fused
    ts=$(grep -a 'tg128' "$OUT/h941_${tag}.$REV.log" | grep -oE '[0-9]+\.[0-9]+ ± [0-9.]+' | head -1)
    census=$(grep -a 'L10 census' "$OUT/h941_${tag}.$REV.err" | head -1)
    ops=$(printf '%s' "$census" | grep -oE '[0-9]+ ops' | head -1)
    chunks=$(printf '%s' "$census" | grep -oE 'submitted [0-9]+ chunks' | head -1)
    fused=$(grep -acE 'SCALE.*\[GAUDI\]|SCALE +[a-z_0-9-]+.*\[GAUDI\]' "$OUT/h941_${tag}.$REV.err")
    if realdev "$OUT/h941_${tag}.$REV.err"; then att=REAL; else att=MOCK/none; fi
    echo "   $tag (FUSED='$val'): tg128 ${ts:-<none>} | ${ops:-<none>} | ${chunks:-<none>} | $att" | tee -a "$LOG"
}
echo "== 27B tg128, RMS_SCALE_FUSED on('1')/off('0') alternating, shared binary ==" | tee -a "$LOG"
bench on1  1
bench off1 0

# --- sched split census: the SCALE nodes' backend per arm ---
for tag in on1 off1; do
    echo "   [$tag] SCALE on GAUDI: $(grep -acE 'SCALE.*\[GAUDI\]' "$OUT/h941_${tag}.$REV.err") | SCALE on CPU: $(grep -acE 'SCALE.*\[CPU\]' "$OUT/h941_${tag}.$REV.err")" | tee -a "$LOG"
done

# --- battery on the ON arm (model-free) ---
echo "== battery test-backend-ops test -b GAUDI0, FUSED=1 ==" | tee -a "$LOG"
env GGML_GAUDI_RMS_SCALE_FUSED=1 ./test-backend-ops test -b GAUDI0 > "$OUT/h941_battery.$REV.log" 2>&1
nok=$(grep -ac '\[ *OK *\]' "$OUT/h941_battery.$REV.log")
nfail=$(grep -ac '\[ *FAILED *\]' "$OUT/h941_battery.$REV.log")
nsum=$(grep -aE 'tests passed|tests failed|Backend GAUDI0:' "$OUT/h941_battery.$REV.log" | tail -1)
echo "   battery: OK=$nok FAILED=$nfail | ${nsum:-<no summary>}" | tee -a "$LOG"
fi
echo "[h941_probe] done" | tee -a "$LOG"
