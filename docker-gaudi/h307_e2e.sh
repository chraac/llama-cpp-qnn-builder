#!/bin/sh
# h307 e2e — is the blk128 seam still a win at the CURRENT tip? Same binary,
# same container, seam off vs on. Cells are h275's verbatim:
#   1B bench  -p 0 -n 16 -r 3
#   27B bench -p 0 -n 8  -r 2 -nkvo 1        (the 27B's established regime)
#   1B CLI    -n 64 --ignore-eos -c 256 -s 42 --temp 0   (text + rate)
set -u
rev="$(cat build_rev.txt 2>/dev/null || echo unknown)"
logdir="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$logdir"
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
M27=models/Qwen3.8-27B-q4.gguf
BLK=ggml_gemv_q4_0_blk128shuf
rc_all=0

run() { # <tag> <env-value> <cmd...>
    tag="$1"; seam="$2"; shift 2
    log="$logdir/h307e2e_$tag.$rev.log"
    echo "=== ARM $tag seam='$seam' -> $log"
    GGML_GAUDI_Q4_KERNEL="$seam" "$@" > "$log" 2>&1
    rc=$?
    echo "--- rc=$rc"
    grep -E "^\| *pp|^\| *tg|t/s|error|abort|illegal" "$log" | tail -6
    [ "$rc" -ne 0 ] && rc_all=1
    return 0
}

echo "=== h307 e2e rev $rev $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
run 1b_bench_ship ""  ./llama-bench -m "$M1"  -p 0 -n 16 -r 3 -ngl 99 -lm dio
run 1b_bench_blk  "$BLK" ./llama-bench -m "$M1" -p 0 -n 16 -r 3 -ngl 99 -lm dio
run 27b_bench_ship ""  ./llama-bench -m "$M27" -p 0 -n 8 -r 2 -ngl 99 -nkvo 1 -lm dio
run 27b_bench_blk  "$BLK" ./llama-bench -m "$M27" -p 0 -n 8 -r 2 -ngl 99 -nkvo 1 -lm dio
run 1b_cli_ship ""  ./llama-cli -m "$M1" -p "The capital of France is" -n 64 --ignore-eos -c 256 -s 42 --temp 0 -st -ngl 99
run 1b_cli_blk  "$BLK" ./llama-cli -m "$M1" -p "The capital of France is" -n 64 --ignore-eos -c 256 -s 42 --temp 0 -st -ngl 99

echo "=== CLI text diff (generated tokens only) ==="
for a in ship blk; do
    sed -n '/^The capital of France is/,$p' "$logdir/h307e2e_1b_cli_$a.$rev.log" 2>/dev/null \
        | tr -d '\r' > "/tmp/h307_cli_$a.txt"
    wc -c "/tmp/h307_cli_$a.txt"
done
if cmp -s /tmp/h307_cli_ship.txt /tmp/h307_cli_blk.txt; then
    echo "TEXT IDENTICAL"
else
    echo "TEXT DIFFERS:"; diff /tmp/h307_cli_ship.txt /tmp/h307_cli_blk.txt | head -20
fi
echo "=== h307 e2e done rc_all=$rc_all ==="
exit "$rc_all"
