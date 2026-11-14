#!/bin/bash
# h262 -- the standing close-out regression set on the round's final binary.
#
# The h254-h256 and h257-h259 rounds each gated their own lanes; this is the
# standing set (smoke, MUL_MAT, 1B Q8_0, 1B Q4_K_M, determinism 8/8, the D4
# in-run oracle) run AS A SET on the binary the round ends on.
#
# Run inside the device container with cwd=/mnt/build_gaudi via run_device.sh:
#   ./docker-gaudi/run_device.sh --host chraac@192.168.1.115 -- ./h262_closeout.sh <arm>
#
# Arms:
#   smoke   gaudi-bringup smoke            -> PASS, HL225 attested
#   mulmat  test-backend-ops -o MUL_MAT    -> 532/532, 2/2 backends, 0 q4_K failures
#   q8      1B Q8_0  llama-bench -p 32 -n 16 -ngl 99 -nkvo 0 -r 2
#   q4km    1B Q4_K_M same shape           -> within +-1% of 797.08 / 104.10
#   det     p1_race.sh -c 512 P1_TOK=32 P1_RUNS=8 (Q4_K_M) -> 8/8, not sha256("")
#   d4      27B D4 in-run oracle (h169 arms): D4_Q4_CHECK=1 CLAIM_EXTRA=1
#           CLAIM_DELTA=1 + Q8_TRACE=1, llama-cli -c 512 -p France -n 16
#           -ngl 99 -nkvo -st --temp 0 -lv 4 -> 0 bad fields summed, non-zero
#           [gaudi-d4chk] lines, entry trace non-zero, daddr/abl 0.
#           h169 ran TWO 27B loads (oracle27: 1089 d4chk / 0 bad, no trace;
#           gdn27: Q8_TRACE=1, 960 entry / 0 daddr / 0 abl). The trace lines are
#           gated by GGML_GAUDI_Q8_TRACE (gaudi-launch-hlthunk.cpp:453) AND are
#           GGML_LOG_INFO, which llama-cli's DEFAULT verbosity suppresses (h262
#           measured 0 INFO lines and 0 trace lines without -lv; every recorded
#           trace arm used `-lv 4`, e.g. h109's 806-GEMV engagement row, and
#           h169_gdn27's log shows verbosity = 2147483647). Both knobs are
#           therefore required; -lv 4 was added after the h262 run and is NOT
#           exercised on the card in that session (one-27B-load budget spent).
#   all     every arm above, in order (one container, one 27B load)
#
# The 1B Q8_0 gate uses the LAST RECORDED value as an anchor when the record
# names one; if none is current, the printed row IS the new baseline and the
# record says so (it does not claim "unmoved").
set -u

REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT" || exit 1
MODE="${1:-all}"

MODEL_Q8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
MODEL_Q4KM=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
MODEL_27B=models/Qwen3.8-27B-q4.gguf

# ---- smoke ---------------------------------------------------------------
smoke_arm() {
    local log="$OUT/h262_smoke.${REV}.log"
    echo "===== smoke ====="
    ./gaudi-bringup smoke > "$log" 2>&1
    local rc=$?
    grep -E 'RUNG 1|PASS|HL225|hlthunk|Gaudi2|FAIL|error' "$log" | head -10
    echo "exit $rc (log $log)"
    echo "===== H262 SMOKE DONE"
}

# ---- MUL_MAT correctness -------------------------------------------------
mulmat_arm() {
    local log="$OUT/h262_mulmat.${REV}.log"
    echo "===== MUL_MAT correctness (GAUDI0) ====="
    # same copy-to-/tmp route as run_in_container.sh (exec-bit on the bind mount)
    cp ./test-backend-ops /tmp/test-backend-ops && chmod +x /tmp/test-backend-ops
    /tmp/test-backend-ops test -b GAUDI0 -o MUL_MAT > "$log" 2>&1
    local rc=$?
    grep -E 'tests passed|backends passed|Backend GAUDI|not supported|FAIL' "$log" | tail -8
    local passed; passed=$(grep -Eo '[0-9]+/[0-9]+ tests passed' "$log" | tail -1)
    local q4kfail; q4kfail=$(grep -cE 'q4_K.*FAIL|MUL_MAT.*q4_K.*wrong' "$log")
    echo "aggregate: ${passed:-MISSING} ; q4_K failure lines: $q4kfail"
    echo "exit $rc (log $log)"
    echo "===== H262 MULMAT DONE"
}

# ---- 1B bench arm --------------------------------------------------------
bench_arm() { # <label> <model>
    local label="$1" model="$2"
    local log="$OUT/h262_${label}.${REV}.log"
    echo "===== bench $label ====="
    ./llama-bench -m "$model" -p 32 -n 16 -ngl 99 -nkvo 0 -r 2 > "$log" 2>&1
    local rc=$?
    grep -E 'pp32|tg16|error|failed|abort|not found' "$log" | head -6
    # empty-row guard: a bench that produced no timing line is not a pass
    if ! grep -qE 'pp32|tg16' "$log"; then
        echo "EMPTY BENCH: no pp32/tg16 row in $log" >&2
    fi
    echo "exit $rc (log $log)"
    echo "===== H262 BENCH $label DONE"
}

# ---- determinism 8/8 -----------------------------------------------------
det_arm() {
    local log="$OUT/h262_det.${REV}.log"
    echo "===== determinism 8/8 (Q4_K_M) ====="
    env P1_MODEL="$MODEL_Q4KM" P1_RUNS=8 P1_TOK=32 ./p1_race.sh -c 512 > "$log" 2>&1
    local rc=$?
    grep -E 'determinism:|ATTESTATION|MOCK|EMPTY' "$log" | head -6
    # reject the empty-input hash explicitly
    if grep -q 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855' "$log"; then
        echo "EMPTY-INPUT HASH: determinism ran on sha256(\"\")" >&2
    fi
    echo "exit $rc (log $log)"
    echo "===== H262 DET DONE"
}

# ---- D4 in-run oracle (27B, h169 arm) ------------------------------------
d4_arm() {
    local log="$OUT/h262_d4.${REV}.log"
    echo "===== D4 in-run oracle (27B, h169 arm) ====="
    env GGML_GAUDI_D4_Q4_CHECK=1 GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1 \
        GGML_GAUDI_Q8_TRACE=1 \
        ./llama-cli -m "$MODEL_27B" -c 512 -p France -n 16 -ngl 99 -nkvo -st --temp 0 -lv 4 > "$log" 2>&1
    local rc=$?
    echo "--- launch trace (entry must be non-zero; daddr/abl must be 0) ---"
    grep -c 'launch trace:.*gated_delta_net_f32 entry' "$log" | sed 's/^/entry /'
    grep -c 'launch trace:.*gated_delta_net_f32_daddr' "$log" | sed 's/^/daddr /'
    grep -c 'launch trace:.*gdn_abl' "$log" | sed 's/^/abl /'
    echo "--- [gaudi-d4chk] bad-field sum (h169: 1089 lines / 0 bad) ---"
    awk '
      /\[gaudi-d4chk\]/ {
        lines++
        n=split($0, f, "|")
        for (i=1;i<=n;i++) {
          if (match(f[i], /up bad [0-9]+\//))     { bad+=substr(f[i],RSTART+7,RLENGTH-8) }
          else if (match(f[i], /gate bad [0-9]+/)){ bad+=substr(f[i],RSTART+9,RLENGTH-9) }
          else if (match(f[i], /ctl bad [0-9]+/)) { bad+=substr(f[i],RSTART+8,RLENGTH-8) }
          else if (match(f[i], /frun bad [0-9]+/)){ bad+=substr(f[i],RSTART+9,RLENGTH-9) }
          else if (match(f[i], /dup bad [0-9]+/)) { bad+=substr(f[i],RSTART+8,RLENGTH-8) }
          else if (match(f[i], /s8 bad [0-9]+/))  { bad+=substr(f[i],RSTART+7,RLENGTH-7) }
        }
      }
      END { printf "d4chk lines %d / bad fields summed %d\n", lines+0, bad+0 }
    ' "$log"
    echo "exit $rc (log $log)"
    echo "===== H262 D4 DONE"
}

case "$MODE" in
    smoke)  smoke_arm ;;
    mulmat) mulmat_arm ;;
    q8)     bench_arm q8   "$MODEL_Q8" ;;
    q4km)   bench_arm q4km "$MODEL_Q4KM" ;;
    det)    det_arm ;;
    d4)     d4_arm ;;
    all)    smoke_arm; mulmat_arm; bench_arm q8 "$MODEL_Q8"; bench_arm q4km "$MODEL_Q4KM"; det_arm; d4_arm ;;
    *)      echo "usage: $0 [smoke|mulmat|q8|q4km|det|d4|all]" >&2; exit 2 ;;
esac
