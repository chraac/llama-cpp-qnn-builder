#!/bin/bash
# h1059 -- does a token get slower as the context fills?
#
# Every decode cell in this project is short-context (-c 512 or less). This
# runs tg128 at three KV depths from ONE model load. The instrument is
# llama-bench's -d/--n-depth (fills the KV to depth N before the tg test); this
# build has NO -c/--ctx-size, so the plan's first-contact line was wrong and is
# corrected here. -d takes a comma list, so the matrix reuses the one load.
#
#   -d 512     the shipped cell
#   -d 4096    a real chat window
#   -d 16384   the practical long-context ceiling (KV 64 KiB/token; -nkvo 1
#              keeps it in HBM, so the host stays under its 14 GB wall)
#
# Three separate llama-bench invocations would be three 27B loads and wedge the
# 14 GB host at the third; the list form is one load.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1059: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1059.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device|segmentation'

echo "== h1059 context curve rev=$REV ==" | tee -a "$LOG"
echo "  host: $(uptime | sed 's/.*load average/load/')  $(grep MemAvailable /proc/meminfo)" | tee -a "$LOG"

./gaudi-bringup smoke > "$OUT/h1059_smoke.$REV.log" 2>&1
grep -aq 'card: HL' "$OUT/h1059_smoke.$REV.log" || { echo "  !! smoke: no attestation" | tee -a "$LOG"; exit 2; }
echo "  smoke: $(grep -aoE 'card: HL[0-9]+' "$OUT/h1059_smoke.$REV.log" | head -1) OK" | tee -a "$LOG"

LOG2="$OUT/h1059_curve.$REV.log"; ERR2="$OUT/h1059_curve.$REV.err"
if [ "${1:-curve}" = census ]; then
    # one container, two loads (the budget): a single depth each, so the L10
    # census separates. -r 1 keeps it short.
    for d in 512 16384; do
        env GGML_GAUDI_LAUNCH_TIMING=1 \
            ./llama-bench -m "$M27" -p 0 -n 128 -r 1 -ngl 99 -nkvo 1 -lm dio -d "$d" \
            > "$OUT/h1059_cen${d}.$REV.log" 2> "$OUT/h1059_cen${d}.$REV.err"
        echo "[census d=$d] rc=$?" | tee -a "$LOG"
        grep -aE 'tg128 @' "$OUT/h1059_cen${d}.$REV.log" | tee -a "$LOG"
        grep -a 'L10 census' "$OUT/h1059_cen${d}.$REV.err" | tail -1 | sed 's/^/  /' | tee -a "$LOG"
    done
    echo "== h1059 census done ==" | tee -a "$LOG"
    exit 0
fi

env GGML_GAUDI_LAUNCH_TIMING=1 \
    ./llama-bench -m "$M27" -p 0 -n 128 -r 2 -ngl 99 -nkvo 1 -lm dio -d 512,4096,16384 \
    > "$LOG2" 2> "$ERR2"
rc=$?
echo "[curve -d 512,4096,16384] rc=$rc" | tee -a "$LOG"
grep -Eq "$FAULT_RE" "$ERR2" && echo "  !! FAULT in curve" | tee -a "$LOG"
grep -aE 'tg128 @' "$LOG2" | tee -a "$LOG"
echo "  -- census blocks --" | tee -a "$LOG"
grep -a 'L10 census' "$ERR2" | sed 's/^/  /' | tee -a "$LOG"
grep -aE 'failed to allocate|out of memory|error:' "$ERR2" | head -3 | sed 's/^/  !! /' | tee -a "$LOG"

echo "== h1059 done ==" | tee -a "$LOG"
