#!/bin/bash
# h45 probe -- Task 0: same-session q6_K re-baseline (op level, no model load),
# plus the stale controls and the q8_0 anchors shared with h44/h46.
# One test-backend-ops invocation per shape: ';'/'|' break the run_device.sh
# -- path and same-name perf logs overwrite.
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GGML_GAUDI_REQUIRE_DEVICE=1

perf() { # tag shape
    local tag="$1" shape="$2"
    echo "=== $tag $shape ==="
    ./test-backend-ops perf -o MUL_MAT -p "$shape" 2>&1 \
        | grep -E "us/run|samples|alloc failed" | sed 's/^/  /'
}

arm_baseline() {
    # q6_K ladder (Task 0's four baselines)
    perf q6K_n1     'type_a=q6_K,type_b=f32,m=4096,n=1,k=14336'
    perf q6K_n8     'type_a=q6_K,type_b=f32,m=4096,n=8,k=14336'
    perf q6K_n512   'type_a=q6_K,type_b=f32,m=4096,n=512,k=14336'
    perf q6K_k4096  'type_a=q6_K,type_b=f32,m=4096,n=1,k=4096'
    # controls that must not move
    perf q4_0_n1    'type_a=q4_0,type_b=f32,m=4096,n=1,k=14336'
    perf q8_0_n1    'type_a=q8_0,type_b=f32,m=4096,n=1,k=14336'
    perf q5K_n1     'type_a=q5_K,type_b=f32,m=4096,n=1,k=14336'
    perf q5K_n8     'type_a=q5_K,type_b=f32,m=4096,n=8,k=14336'
    perf q5K_n512   'type_a=q5_K,type_b=f32,m=4096,n=512,k=14336'
    # shared anchors for h44/h46 (same container/rev)
    perf q8_0_n8    'type_a=q8_0,type_b=f32,m=4096,n=8,k=14336'
    perf q8_0_n512  'type_a=q8_0,type_b=f32,m=4096,n=512,k=14336'
}

case "$1" in
    baseline) arm_baseline ;;
    *) echo "usage: $0 baseline"; exit 2 ;;
esac
