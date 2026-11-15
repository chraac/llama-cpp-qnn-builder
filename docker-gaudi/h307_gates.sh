#!/bin/sh
# h307 promotion gates, card, same binary: the standing op gate and the 27B CLI
# with the blk128 seam ON. h275 could not run the 27B CLI (context construction
# aborted on SCALE); h279 unblocked that route, so it is gateable now.
set -u
rev="$(cat build_rev.txt 2>/dev/null || echo unknown)"
logdir="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$logdir"
M27=models/Qwen3.8-27B-q4.gguf
BLK=ggml_gemv_q4_0_blk128shuf
rc_all=0

run() { # <tag> <seam> <cmd...>
    tag="$1"; seam="$2"; shift 2
    log="$logdir/h307gate_$tag.$rev.log"
    echo "=== ARM $tag seam='$seam' -> $log"
    GGML_GAUDI_Q4_KERNEL="$seam" "$@" > "$log" 2>&1
    echo "--- rc=$?"
    [ $? -ne 0 ] && rc_all=1
    return 0
}

echo "=== h307 promotion gates rev $rev $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

run ops_off ""  ./test-backend-ops -b GAUDI0 -o MUL_MAT
grep -cE "^  MUL_MAT.*OK" "$logdir/h307gate_ops_off.$rev.log" 2>/dev/null
tail -3 "$logdir/h307gate_ops_off.$rev.log"

run ops_on "$BLK" ./test-backend-ops -b GAUDI0 -o MUL_MAT
grep -cE "^  MUL_MAT.*OK" "$logdir/h307gate_ops_on.$rev.log" 2>/dev/null
tail -3 "$logdir/h307gate_ops_on.$rev.log"

# 27B CLI: llama-cli's -nkvo is BOOLEAN, so the flag is omitted (device KV).
run cli27_ship ""   ./llama-cli -m "$M27" -c 512 -p "The capital of France is" -n 16 -ngl 99 -st --temp 0 -s 42
run cli27_blk  "$BLK" ./llama-cli -m "$M27" -c 512 -p "The capital of France is" -n 16 -ngl 99 -st --temp 0 -s 42

echo "=== 27B CLI text diff ==="
for a in ship blk; do
    f="$logdir/h307gate_cli27_$a.$rev.log"
    sed -n '/^The capital of France is/,$p' "$f" 2>/dev/null | tr -d '\r' | grep -v "Prompt:" > "/tmp/h307_27b_$a.txt"
    wc -c "/tmp/h307_27b_$a.txt"
    grep -E "Prompt:|Generation:" "$f" | tail -1
done
if cmp -s /tmp/h307_27b_ship.txt /tmp/h307_27b_blk.txt; then echo "27B TEXT IDENTICAL"; else echo "27B TEXT DIFFERS"; diff /tmp/h307_27b_ship.txt /tmp/h307_27b_blk.txt | head -10; fi

echo "=== h307 promotion gates done rc_all=$rc_all ==="
exit "$rc_all"
