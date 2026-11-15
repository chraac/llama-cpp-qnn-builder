#!/bin/sh
# h307 promotion verification — the blk128 body is the DEFAULT now.
#   1. no env at all      -> must behave as the seam-ON arm
#   2. GGML_GAUDI_Q4_KERNEL= (empty) -> must behave as the shipped arm
#   3. op gate with no env
set -u
rev="$(cat build_rev.txt 2>/dev/null || echo unknown)"
logdir="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$logdir"
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
M27=models/Qwen3.8-27B-q4.gguf
rc_all=0

t() { printf '%-22s ' "$1"; grep -E "^\| (llama|qwen)" "$2" 2>/dev/null | sed 's/|//g' | awk '{print $(NF-2), $(NF-1), $NF}'; }

echo "=== h307 promotion verification rev $rev $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

log="$logdir/h307v_27b_default.$rev.log"
env -u GGML_GAUDI_Q4_KERNEL ./llama-bench -m "$M27" -p 0 -n 8 -r 2 -ngl 99 -nkvo 1 -lm dio > "$log" 2>&1
echo "--- 27B, env UNSET, rc=$?"; t "27b default" "$log"

log="$logdir/h307v_27b_optout.$rev.log"
GGML_GAUDI_Q4_KERNEL= ./llama-bench -m "$M27" -p 0 -n 8 -r 2 -ngl 99 -nkvo 1 -lm dio > "$log" 2>&1
echo "--- 27B, env EMPTY (opt-out), rc=$?"; t "27b opt-out" "$log"

log="$logdir/h307v_1b_default.$rev.log"
env -u GGML_GAUDI_Q4_KERNEL ./llama-bench -m "$M1" -p 0 -n 16 -r 3 -ngl 99 -lm dio > "$log" 2>&1
echo "--- 1B, env UNSET, rc=$?"; t "1b default" "$log"

log="$logdir/h307v_ops_default.$rev.log"
env -u GGML_GAUDI_Q4_KERNEL ./test-backend-ops -b GAUDI0 -o MUL_MAT > "$log" 2>&1
echo "--- op gate, env UNSET, rc=$?"; tail -2 "$log"

log="$logdir/h307v_cli1b_default.$rev.log"
env -u GGML_GAUDI_Q4_KERNEL ./llama-cli -m "$M1" -p "The capital of France is" -n 64 --ignore-eos -c 256 -s 42 --temp 0 -st -ngl 99 > "$log" 2>&1
echo "--- 1B CLI, env UNSET, rc=$?"; grep -E "Prompt:|Generation:" "$log" | tail -1
sed -n '/^> The capital/,$p' "$log" | tr -d '\r' | grep -vE "Prompt:|Exiting|^$" > /tmp/h307v_1b.txt
echo "    text bytes: $(wc -c < /tmp/h307v_1b.txt); identical to the seam-ON h307 run: $(cmp -s /tmp/h307v_1b.txt /tmp/t1b_blk.txt && echo YES || echo NO)"

echo "=== h307 promotion verification done ==="
exit "$rc_all"
