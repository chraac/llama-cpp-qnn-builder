#!/bin/bash
# h1216 STEP 0 -- engagement trace.
#
# Question: does the shipped 27B decode at build_rev 21fab865e4 ever reach the
# bias+splp GEMV? The arm (GGML_GAUDI_GEMV_SP) is default-OFF, so a plain run
# would never show the splp body; we enable it at RUNTIME (GGML_GAUDI_GEMV_SP=1)
# and watch the launcher kernel census. Decisive signal:
#   - "launch trace: ggml_gemv_q4_0_bias_splp" appears  -> ENGAGE=YES
#   - only the plain bias body (gemv_q4_0_bias / blk128bias) appears -> arm
#     reached but splp gated out (blk128 / not a pair)
#   - neither, and the gated_delta_net block dominates -> subsumed -> INERT
#
# Runs inside the device container (cwd /mnt/build_gaudi).
set -u
[ -d /mnt/build_gaudi ] || { echo "h1216: not inside the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1

REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
M27=models/Qwen3.8-27B-q4.gguf

OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1216"; mkdir -p "$OUT" 2>/dev/null || OUT=/tmp/h1216; mkdir -p "$OUT"
RAW="$OUT/engage_raw.$REV.log"; : > "$RAW" 2>/dev/null || true
LOG="$OUT/h1216_engage.$REV.log"; : > "$LOG" 2>/dev/null || true
say(){ echo "$@" | tee -a "$LOG"; }
strip(){ sed -E 's/\x1b\[[0-9;]*m//g'; }
stamp(){ date '+%H:%M:%S'; }
cnt(){ grep -acE "$1" "$RAW" 2>/dev/null || true; }

say "== h1216 STEP0 engagement rev=$REV host=$(hostname) nproc=$(nproc) $(stamp) =="
say "  $(grep MemTotal /proc/meminfo | tr -s ' ')"
say "  arm: GGML_GAUDI_GEMV_SP=1 (runtime ON) + GGML_GAUDI_Q8_TRACE=1 (launch census) + OP_TRACE; 27B decode n=2"

PROMPT="The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is"
timeout 1800 env GGML_GAUDI_REQUIRE_DEVICE=1 \
    GGML_GAUDI_GEMV_SP=1 GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1 \
    ./llama-cli -m "$M27" -c 512 -p "$PROMPT" -n 2 -ngl 99 -nkvo -st --temp 0 \
    > "$RAW" 2>&1
rc=$?
say "  llama-cli rc=$rc raw_lines=$(wc -l < "$RAW") $(stamp)"

# attestation
if grep -aq 'hlthunk launcher: card' "$RAW"; then say "  ATTEST hlthunk card: OK"; else say "  ATTEST: NO hlthunk-card line (mock/missing -> discard)"; fi
grep -aq 'MOCK launcher' "$RAW" && say "  !! MOCK launcher present"

say "----- [1] bias_splp launches (decisive) -----"
grep -aE 'launch trace: .*bias_splp' "$RAW" | strip | sed -E 's/ loaded.*| built.*| staged.*//' | sort | uniq -c | tee -a "$LOG" || true
say "  bias_splp count=$(cnt 'launch trace: .*bias_splp')"

say "----- [2] plain bias-body launches (gemv_q4_0_bias / blk128bias) -----"
grep -aE 'launch trace: .*(gemv_q4_0_bias|blk128bias)' "$RAW" | strip | sed -E 's/ loaded.*| built.*| staged.*//' | sort | uniq -c | tee -a "$LOG" || true

say "----- [3] launched-kernel census (every kernel, distinct) -----"
grep -aoE 'launch trace: [A-Za-z0-9_]+' "$RAW" | sed 's/launch trace: //' | sort | uniq -c | sort -rn | tee -a "$LOG" || true

say "----- [4] op dispatch census (from [gaudi-op]) -----"
grep -aoE '^\[gaudi-op\] [A-Z_]+' "$RAW" | sed 's/\[gaudi-op\] //' | sort | uniq -c | sort -rn | head -30 | tee -a "$LOG" || true
say "  ADD=$(cnt '^\[gaudi-op\] ADD ') MUL=$(cnt '^\[gaudi-op\] MUL ') UNARY=$(cnt '^\[gaudi-op\] UNARY') MUL_MAT=$(cnt '^\[gaudi-op\] MUL_MAT')"

say "----- [5] GDN block launches -----"
grep -aE 'launch trace: .*(gated_delta_net|gdn_)' "$RAW" | strip | sed -E 's/ loaded.*| built.*| staged.*//' | sort | uniq -c | tee -a "$LOG" || true

say "----- [6] delta-gate named ops in the op trace (ssm/delta/alpha) -----"
grep -aiE '^\[gaudi-op\] .*(ssm_alpha|ssm_dt|delta|_alpha)' "$RAW" | head -20 | sed -E 's/ dst .*//' | tee -a "$LOG" || true

n_splp=$(cnt 'launch trace: .*bias_splp')
if [ "${n_splp:-0}" -gt 0 ]; then say "ENGAGE=YES (bias_splp launched $n_splp time(s))"; else say "ENGAGE=NO (no bias_splp launch with GEMV_SP=1)"; fi
say "== end rc=$rc $(stamp) =="
