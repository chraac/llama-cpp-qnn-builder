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

perf() { # tag shape [env...]
    local tag="$1" shape="$2"; shift 2
    echo "=== $tag $shape ==="
    env "$@" ./test-backend-ops perf -o MUL_MAT -p "$shape" 2>&1 \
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

# Item 1 A/B on one binary (rev a597bb0d3): the default walker body vs the
# pre-K21 body selected by name, bracketed default -> pre_k21 -> default at n=1.
arm_ab() {
    local PRE=GGML_GAUDI_Q6K_KERNEL=ggml_gemv_q6_k_lanes_pre_k21
    # default (walkers)
    perf q6K_n1_default    'type_a=q6_K,type_b=f32,m=4096,n=1,k=14336'
    perf q6K_n8_default    'type_a=q6_K,type_b=f32,m=4096,n=8,k=14336'
    perf q6K_k4096_default 'type_a=q6_K,type_b=f32,m=4096,n=1,k=4096'
    # pre-K21 body, same binary
    perf q6K_n1_pre_k21    'type_a=q6_K,type_b=f32,m=4096,n=1,k=14336' "$PRE"
    perf q6K_n8_pre_k21    'type_a=q6_K,type_b=f32,m=4096,n=8,k=14336' "$PRE"
    # bracket: default again at n=1
    perf q6K_n1_default_b  'type_a=q6_K,type_b=f32,m=4096,n=1,k=14336'
    # controls that must not move
    perf q4_0_n1           'type_a=q4_0,type_b=f32,m=4096,n=1,k=14336'
    perf q8_0_n1           'type_a=q8_0,type_b=f32,m=4096,n=1,k=14336'
    perf q5K_n1            'type_a=q5_K,type_b=f32,m=4096,n=1,k=14336'
}

# K43 item 2: untiled vs 2-column-tiled q6_K on one binary (rev 29e8870a6).
# The default dispatches the tile for n >= 2; the untiled body is selected by
# name. n=512 and n=8 are judged against the same-session untiled run that
# precedes them; n=1 must be identical because the tile is not reached.
# Order: untiled -> tiled -> untiled (bracket), then the controls.
arm_item2() {
    local UNT=GGML_GAUDI_Q6K_KERNEL=ggml_gemv_q6_k_lanes
    perf q6K_n512_untiled   'type_a=q6_K,type_b=f32,m=4096,n=512,k=14336' "$UNT"
    perf q6K_n8_untiled     'type_a=q6_K,type_b=f32,m=4096,n=8,k=14336' "$UNT"
    perf q6K_n1_untiled     'type_a=q6_K,type_b=f32,m=4096,n=1,k=14336' "$UNT"
    perf q6K_n512_tiled     'type_a=q6_K,type_b=f32,m=4096,n=512,k=14336'
    perf q6K_n8_tiled       'type_a=q6_K,type_b=f32,m=4096,n=8,k=14336'
    perf q6K_n1_tiled       'type_a=q6_K,type_b=f32,m=4096,n=1,k=14336'
    # bracket: untiled again at n=512
    perf q6K_n512_untiled_b 'type_a=q6_K,type_b=f32,m=4096,n=512,k=14336' "$UNT"
    # controls that must not move
    perf q4_0_n1            'type_a=q4_0,type_b=f32,m=4096,n=1,k=14336'
    perf q8_0_n1            'type_a=q8_0,type_b=f32,m=4096,n=1,k=14336'
    perf q5K_n1             'type_a=q5_K,type_b=f32,m=4096,n=1,k=14336'
}

# Correctness on the same container: the default (tiled for n >= 2) and the
# untiled body, full MUL_MAT suite. Target 532/532 each.
arm_correct() {
    local UNT=GGML_GAUDI_Q6K_KERNEL=ggml_gemv_q6_k_lanes
    echo "=== mulmat_default ==="
    ./test-backend-ops test -o MUL_MAT -b GAUDI0 2>&1 \
        | grep -E "tests passed|backends passed|FAIL|Error" | tail -6
    echo "=== mulmat_untiled ==="
    env "$UNT" ./test-backend-ops test -o MUL_MAT -b GAUDI0 2>&1 \
        | grep -E "tests passed|backends passed|FAIL|Error" | tail -6
}

case "$1" in
    baseline) arm_baseline ;;
    ab)       arm_ab ;;
    item2)    arm_item2 ;;
    correct)  arm_correct ;;
    *) echo "usage: $0 baseline|ab|item2|correct"; exit 2 ;;
esac
