#!/bin/bash
# h260 -- the q4_K gate/up PAIR: split the 16-deep serial int32 MAC chain in
# GEMV_Q4_K_PROJ into two independent int256 accumulators (ia0/ia1) merged
# with 4x v_i32_add_b before convert_int256_to_float256. Bit-exact (int32 add
# is exact), +4 VRF, predicted ~71 cw.
#
# The loader (gaudi-kernel-loader upload()) re-reads <name>_gaudi2.o from
# GGML_GAUDI_KERNEL_PATH on every launch, so the A/B is a same-binary,
# same-container kernel-FILE swap. The device compose mounts build_gaudi
# READ-ONLY (../build_gaudi:/mnt/build_gaudi:rx); the swap happens in a
# writable MIRROR under /tmp with GGML_GAUDI_KERNEL_PATH pointed at it. The
# host's build_gaudi/kernels/<OBJ> stays the POST-edit ELF throughout; every
# arm md5-checks the .o it actually launches.
#
# Op stimulus: GAUDI_SPMU_STIM=q4x_gu (the pair-capable 11-record descriptor,
# default body ggml_gemv_q4_k_lanes_gu), K=14336 N=4096, 100 launches.
#
# Arms (argv[1], default op):
#   op      pair op A/B: prior (the h260_preedit ELF, md5 PRIOR_MD5) then
#           post (the canonical built artifact), both through the mirror
#   e2e     1B Q4_K_M llama-bench -p 32 -n 16 -ngl 99 -nkvo 0 -r 2, prior then post
#   det     determinism on the POST-edit .o, Q4_K_M, p1_race -c 512, P1_TOK=32,
#           P1_RUNS=2, equal hash, re-baselined in-session
#   sanity  one 27B Q4_0 load (-p 32 -n 8) -- BUILD-SANITY ONLY (Q4_0 does not
#           exercise the q4_K body)
#   all     op, e2e, det, sanity -- one container/session
#
# Stage docker-gaudi/h260_preedit/ -> build_gaudi/h260_preedit/ before the
# sync (the compose does not mount docker-gaudi/); override with H260_PRIOR_OBJ.
# Freeze the post-edit md5 with H260_POST_MD5 for a recorded run.
#
#   ./docker-gaudi/run_device.sh --host <h> -- ./h260_ab.sh all
set -u

REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT" || exit 1
MODE="${1:-op}"

KERNELS=/mnt/build_gaudi/kernels
OBJ=gemv_q4_k_lanes_gu_gaudi2.o
MIRROR=/tmp/h260_kernels
MODEL=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
SANITY_MODEL=models/Qwen3.8-27B-q4.gguf
PRIOR_OBJ=${H260_PRIOR_OBJ:-/mnt/build_gaudi/h260_preedit/$OBJ}
PRIOR_MD5=249bcfdac21fb4925b0b19a3a92c9f1c
POST_MD5=''

# ---- helpers -------------------------------------------------------------
md5of() { md5sum "$1" 2>/dev/null | awk '{print $1}'; }

require_md5() { # <file> <expected>
    local got; got=$(md5of "$1")
    if [ "$got" != "$2" ]; then
        echo "MD5 MISMATCH $1: got '$got' want '$2'" >&2
        exit 1
    fi
    echo "md5 OK $1 = $got"
}

post_md5() {
    local m="${H260_POST_MD5:-$(md5of "$KERNELS/$OBJ")}"
    if [ -z "$m" ] || [ "$m" = "$PRIOR_MD5" ]; then
        echo "canonical $KERNELS/$OBJ is missing or still the PRE-edit ELF (md5 '$m') -- the build did not take" >&2
        exit 1
    fi
    printf '%s' "$m"
}

mirror_reset() {
    rm -rf "$MIRROR"
    cp -a "$KERNELS" "$MIRROR"
}

stage_objs() {
    [ -f "$PRIOR_OBJ" ] || {
        echo "missing pre-edit .o at $PRIOR_OBJ -- stage docker-gaudi/h260_preedit/ -> build_gaudi/h260_preedit/ before the sync" >&2
        exit 1
    }
    require_md5 "$PRIOR_OBJ" "$PRIOR_MD5"
    POST_MD5=$(post_md5) || exit 1
    cp "$KERNELS/$OBJ" /tmp/h260_post.o
    require_md5 /tmp/h260_post.o "$POST_MD5"
    echo "pre-edit md5 $PRIOR_MD5 / post-edit md5 $POST_MD5"
}

swap_in() { # <source .o> <expected md5>
    cp "$1" "$MIRROR/$OBJ"
    require_md5 "$MIRROR/$OBJ" "$2"
}

# ---- op-level pair (stimulus q4x_gu, K=14336 N=4096) ---------------------
gu() { # <label>
    local label="$1"
    local log="$OUT/h260_${label}.${REV}.log"
    echo "===== op $label (kernels=$MIRROR) ====="
    env GAUDI_SPMU_SWEEP=24 GAUDI_SPMU_RUNS=100 GAUDI_SPMU_STIM=q4x_gu \
        GAUDI_Q4X_K=14336 GAUDI_Q4X_N=4096 \
        GGML_GAUDI_KERNEL_PATH="$MIRROR" \
        ./gaudi-bringup spmu_probe > "$log" 2>&1
    local rc=$?
    grep -E "sweep +7 \||q4x_gu stimulus|spot-check|spot FAIL" "$log" | head -8
    echo "exit $rc (log $log)"
}

op_arms() {
    stage_objs
    mirror_reset
    swap_in "$PRIOR_OBJ"    "$PRIOR_MD5"
    gu prior_op
    swap_in /tmp/h260_post.o "$POST_MD5"
    gu post_op
    require_md5 "$MIRROR/$OBJ" "$POST_MD5"
    require_md5 "$KERNELS/$OBJ" "$POST_MD5"
    echo "===== H260 OP AB DONE"
}

# ---- deployed e2e A/B ----------------------------------------------------
bench() { # <label> <kernel_path>
    local label="$1" kp="$2"
    local log="$OUT/h260_${label}.${REV}.log"
    echo "===== e2e $label (kernels=$kp) ====="
    env GGML_GAUDI_KERNEL_PATH="$kp" \
        ./llama-bench -m "$MODEL" -p 32 -n 16 -ngl 99 -nkvo 0 -r 2 > "$log" 2>&1
    local rc=$?
    grep -E "pp32|tg16|error|failed|abort|not found" "$log" | head -12
    echo "exit $rc (log $log)"
}

e2e_arms() {
    stage_objs
    mirror_reset
    swap_in "$PRIOR_OBJ"     "$PRIOR_MD5"
    bench prior_e2e "$MIRROR"
    swap_in /tmp/h260_post.o "$POST_MD5"
    bench post_e2e "$MIRROR"
    require_md5 "$MIRROR/$OBJ" "$POST_MD5"
    require_md5 "$KERNELS/$OBJ" "$POST_MD5"
    echo "canonical kernel obj left POST-edit"
    echo "===== H260 E2E AB DONE"
}

# ---- determinism on the POST-edit .o ------------------------------------
det_arm() {
    POST_MD5=$(post_md5) || exit 1
    require_md5 "$KERNELS/$OBJ" "$POST_MD5"
    local log="$OUT/h260_det.${REV}.log"
    echo "===== determinism (post-edit) ====="
    env GGML_GAUDI_KERNEL_PATH="$KERNELS" \
        P1_MODEL="$MODEL" P1_RUNS=2 P1_TOK=32 ./p1_race.sh -c 512 > "$log" 2>&1
    local rc=$?
    grep -E "run [0-9]+:|determinism:|ATTESTATION|MOCK|EMPTY" "$log" | head -12
    if grep -q 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855' "$log"; then
        echo "EMPTY-INPUT HASH: determinism ran on sha256(\"\")" >&2
    fi
    echo "exit $rc (log $log)"
    echo "===== H260 DET DONE"
}

# ---- 27B Q4_0 build-sanity (NOT a q4_K number) --------------------------
sanity_arm() {
    local log="$OUT/h260_sanity27b.${REV}.log"
    echo "===== 27B Q4_0 build-sanity (NOT q4_K) ====="
    env GGML_GAUDI_KERNEL_PATH="$KERNELS" \
        ./llama-bench -m "$SANITY_MODEL" -p 32 -n 8 -ngl 99 -nkvo 1 -r 2 > "$log" 2>&1
    local rc=$?
    grep -E "pp32|tg8|error|failed|abort|not found" "$log" | head -12
    echo "exit $rc (log $log) -- BUILD-SANITY ONLY: Q4_0, does not exercise the q4_K body"
    echo "===== H260 SANITY DONE"
}

case "$MODE" in
    op)     op_arms ;;
    e2e)    e2e_arms ;;
    det)    det_arm ;;
    sanity) sanity_arm ;;
    all)    op_arms; e2e_arms; det_arm; sanity_arm ;;
    *)      echo "usage: $0 [op|e2e|det|sanity|all]" >&2; exit 2 ;;
esac
