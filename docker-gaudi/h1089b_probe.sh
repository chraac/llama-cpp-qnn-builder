#!/bin/bash
# h1089b -- the ECB-list lever, first test: does a smaller arena reservation let
# several passes share one submission, and does that pay?
#
# The pre-flight test `arena_used_ + arena_op_bytes(parts) > arena_bytes_` runs
# once per op and reserves parts*0x2000 + 8*0x2000 + 64 KiB = 256 KiB at 16
# parts, against a packed extent of ~parts*1.5 KiB. The 768 KiB SRAM arena
# therefore holds ONE pass, and a token submits 401 CS. GGML_GAUDI_ARENA_PER_OP
# overrides the bound.
#
# Reading rule: `L10 pass cache v2: ... over N flushes` is the CS count.
#   base   shipped bound        (expect ~401 flushes/token = 1 pass per CS)
#   16k    16 KiB per op        (expect fewer flushes iff the bound was the binder)
#   8k     8 KiB per op         (the aggressive end; "arena full" would be visible)
# Then text + battery on whichever arm is fastest. No kernel change.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1089b: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1089b.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM'

echo "== h1089b -- arena reservation vs pass coalescing, rev=$REV ==" | tee -a "$LOG"
./gaudi-bringup smoke > "$OUT/h1089b_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1089b_smoke.$REV.log" || { echo "  !! smoke (no HL2)" | tee -a "$LOG"; exit 2; }
echo "  smoke OK" | tee -a "$LOG"

run_arm() { # name per_op
    local name=$1 po=$2
    local log="$OUT/h1089b_${name}.$REV.log" err="$OUT/h1089b_${name}.$REV.err"
    env GGML_GAUDI_ARENA_PER_OP="$po" GGML_GAUDI_LAUNCH_TIMING=1 \
        ./llama-bench -m "$M27" -p 0 -n 64 -r 3 -lm dio -ngl 99 -nkvo 1 > "$log" 2> "$err"
    echo "  [h1089b $name per_op='${po}'] rc=$?" | tee -a "$LOG"
    grep -aq '\[gaudi-device\] hlthunk launcher: card' "$err" || { echo "  !! no attestation" | tee -a "$LOG"; return 1; }
    grep -Eq "$FAULT_RE" "$err" && echo "  !! FAULT" | tee -a "$LOG"
    grep -a 'arena full' "$err" | head -2 | sed 's/^/   ARENA: /' | tee -a "$LOG"
    grep -aE '\| *tg64 *\|' "$log" | sed 's/^/   /' | tee -a "$LOG"
    grep -a 'L10 pass cache v2' "$err" | tail -1 | sed 's/^/   /' | tee -a "$LOG"
    grep -a 'CB arena:' "$err" | tail -1 | sed 's/^/   /' | tee -a "$LOG"
}

run_arm base ""
run_arm p16k 16384
run_arm p8k   8192

# correctness on the fastest arm (text + battery), all default knobs otherwise
for po in 16384 8192; do
    d="$OUT/h1089b_text_${po}.$REV.log"
    env GGML_GAUDI_ARENA_PER_OP="$po" ./llama-cli -m "$M27" -c 512 \
        -p "Once upon a time there was a machine that could" -n 64 --ignore-eos \
        -ngl 99 -nkvo --temp 0 -st > "$d" 2>/dev/null < /dev/null
    sha=$(tr -d '\r' < "$d" | sed -E 's/\x1b\[[0-9;]*m//g' | sed -n "/^> Once upon a time/,\$p" | grep -v '^\[ Prompt' | sha256sum | cut -c1-16)
    echo "  text sha (per_op=$po): $sha   (reference 5329eb6234e42966)" | tee -a "$LOG"
done
echo "== done ==" | tee -a "$LOG"
