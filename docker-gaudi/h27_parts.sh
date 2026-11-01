#!/bin/bash
# h27: the ordering carrier emits one signal chunk per partition, so the
# decode partition count is now an ordering-cost knob, not just a fan-out one.
# Sweep it (the NOORDER ceiling is +44 % on both models).
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
A="-m $M1 -p 16 -n 16 -ngl 99 -nkvo 0 -r 3"

echo "=== 1B chunk census (BATCH_TRACE, 2 tokens) ==="
GGML_GAUDI_BATCH_TRACE=1 ./llama-bench -m $M1 -p 2 -n 2 -ngl 99 -nkvo 0 -r 1 > /tmp/c1b.txt 2>&1
echo "publish chunks : $(grep -c 'publish chunk' /tmp/c1b.txt)"
echo "wait_idx chunks: $(grep -c 'wait_idx chunk' /tmp/c1b.txt)"
echo "pass lines     : $(grep -c 'batch pass:' /tmp/c1b.txt)"
grep 'batch pass:' /tmp/c1b.txt | tail -4
echo "--- ops per pass ---"; awk '/batch pass:/ {for(i=1;i<=NF;i++) if($i=="ops,") print $(i-1)}' /tmp/c1b.txt | sort -n | uniq -c | head -10
echo "--- chunks per pass ---"; awk '/batch pass:/ {for(i=1;i<=NF;i++) if($i=="chunks,") print $(i-1)}' /tmp/c1b.txt | sort -n | uniq -c | tail -10

for p in 24 16 12 8 6 4 3; do
    echo "=== 1B DECODE_PARTS=$p ==="
    GGML_GAUDI_DECODE_PARTS=$p ./llama-bench $A | grep -E "pp16|tg16"
done
