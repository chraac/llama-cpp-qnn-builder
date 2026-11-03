#!/bin/bash
# K42 A/B: the shipped gemv_q8_0_lanes_splitk4 (now the K2 step-4 body) vs
# the pre-K42 rolled body, same binary, selected by
# GGML_GAUDI_SPLITK=<kernel name>. No model load.
# NB after K42's rename the rolled ELF is ..._splitk4_rolled; the old
# ..._splitk4_k2 name is no longer built and would silently measure the
# default in both arms.
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GGML_GAUDI_REQUIRE_DEVICE=1
ROLLED=ggml_gemv_q8_0_lanes_splitk4_rolled   # the pre-K42 body; the shipped ELF is the K2 one

perf() { # tag n [env...]
    local tag="$1" n="$2"; shift 2
    echo "=== $tag n=$n ==="
    env "$@" ./test-backend-ops perf -o MUL_MAT         -p "type_a=q8_0,type_b=f32,m=4096,n=$n,k=14336" 2>&1         | grep -E "us/run|samples" | sed 's/^/  /'
}

for n in 1 8 512; do
    perf shipped "$n"
    perf rolled "$n" GGML_GAUDI_SPLITK=$ROLLED
done

echo "=== gate: MUL_MAT default ==="
./test-backend-ops test -o MUL_MAT -b GAUDI0 2>&1 | grep -E "tests passed|backends passed" | head -3
echo "=== gate: MUL_MAT splitk=rolled ==="
GGML_GAUDI_SPLITK=$ROLLED ./test-backend-ops test -o MUL_MAT -b GAUDI0 2>&1 | grep -E "tests passed|backends passed" | head -3
