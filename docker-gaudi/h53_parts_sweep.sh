#!/bin/bash
# h53 · decode-parts vs item-count sweep (2026-11-04)
# Runs inside the device container (cwd /mnt/build_gaudi). The knob is exported
# here rather than passed with --env, because --env only reaches the container
# when docker-compose-run.yml lists it.
cd /mnt/build_gaudi || exit 1
echo "ATTEST rev=$(cat build_rev.txt)"
for parts in 12 16 24; do
  export GGML_GAUDI_DECODE_PARTS=$parts
  for spec in \
      "q4_0 4096 14336" \
      "q8_0 4096 14336" \
      "mxfp4 4096 14336" \
      "q8_0 2048 2048" \
      "q8_0 8192 2048" \
      "q4_K 4096 4096" \
      "q4_K 6144 4096" \
      "q4_K 14336 4096"; do
    set -- $spec
    t=$1; m=$2; k=$3
    out=$(./test-backend-ops perf -o MUL_MAT -p "type_a=$t,type_b=f32,m=$m,n=1,k=$k" 2>&1)
    line=$(printf '%s\n' "$out" | grep -E "us/run" | head -1 | sed 's/  */ /g')
    if [ -z "$line" ]; then
      why=$(printf '%s\n' "$out" | grep -Ei "not supported|alloc failed|error" | head -1)
      line="NO-RESULT ${why}"
    fi
    echo "RESULT parts=$parts $t m=$m n=1 k=$k :: $line"
  done
done
echo "SWEEP DONE"
