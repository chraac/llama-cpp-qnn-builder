#!/bin/bash
# h27: what the ordering carrier emits. Counts publish / wait_idx chunks and
# the pass shape on a short 27B decode, plus the same ceiling probe on the 1B.
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
M27=models/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf

echo "=== 27B decode, BATCH_TRACE (chunk census) ==="
GGML_GAUDI_BATCH_TRACE=1 ./llama-bench -m $M27 -p 2 -n 3 -ngl 99 -nkvo 1 -r 1 > /tmp/c27.txt 2>&1
echo "publish chunks : $(grep -c 'publish chunk' /tmp/c27.txt)"
echo "wait_idx chunks: $(grep -c 'wait_idx chunk' /tmp/c27.txt)"
echo "pass lines     : $(grep -c 'batch pass:' /tmp/c27.txt)"
grep 'batch pass:' /tmp/c27.txt | head -8
echo "--- ops per pass histogram ---"
awk -F'[:,]' '/batch pass:/ {print $2}' /tmp/c27.txt | sort -n | uniq -c | head -12
echo "--- chunks per pass histogram ---"
awk '/batch pass:/ {for(i=1;i<=NF;i++) if($i=="chunks") print $(i-1)}' /tmp/c27.txt | sort -n | uniq -c | tail -12

echo "=== 1B decode, NOORDER ceiling ==="
./llama-bench -m $M1 -p 16 -n 16 -ngl 99 -nkvo 0 -r 3 | grep -E "pp16|tg16"
GGML_GAUDI_BATCH_NOORDER=1 ./llama-bench -m $M1 -p 16 -n 16 -ngl 99 -nkvo 0 -r 3 | grep -E "pp16|tg16"
