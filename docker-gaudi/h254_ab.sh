#!/bin/bash
# h254 -- the q4_K gate+up PAIR edit applied IN PLACE to the production body
# (gemv_q4_k_lanes_gu_gaudi2.c): the convert.u4 unpack + the x2 f32 epilogue,
# applied to BOTH projection branches through the shared J_STEP / PROJ macros.
#
# The loader (gaudi-kernel-loader.cpp upload()) reads <name>_gaudi2.o fresh from
# GGML_GAUDI_KERNEL_PATH on every launch, so the deployed A/B is a same-binary,
# same-container kernel-FILE swap. NOTE: the device compose mounts build_gaudi
# READ-ONLY (../build_gaudi:/mnt/build_gaudi:rx), so the swap is done in a
# writable MIRROR of the kernels dir under /tmp, with GGML_GAUDI_KERNEL_PATH
# pointed at it. The host's build_gaudi/kernels/<obj> stays the POST-edit ELF
# (ro) throughout; the det/sanity arms read it directly.
#
# Arm selector is argv[1] (default: op):
#
#   op  (default) the three op-level probe arms on the h251 pair ELFs (read-only
#       load from /mnt/build_gaudi/kernels; no swap):
#         prior  ggml_gemv_q4_k_lanes_gu_u4cvt_base   (U4CVT=0, EPI_X2=0)
#         ref    ggml_gemv_q4_k_lanes_gu_u4cvt_epix2  (U4CVT=1, EPI_X2=1)
#         new    ggml_gemv_q4_k_lanes_gu              (the in-place body)
#       GAUDI_Q4X_GU_KERNEL is the raw name; the loader strips "ggml_" and
#       appends "_gaudi2.o". Shape K=14336 N=4096 as in h221/h248/h251.
#
#   e2e  deployed 1B e2e A/B: llama-bench (1B Q4_K_M, -p 32 -n 16 -ngl 99
#        -nkvo 0) on a writable /tmp kernel mirror, PRE-edit .o then POST-edit
#        .o. Both arms in THIS one container/session; md5 verified at each swap.
#        The pre-edit .o is read from $PRIOR_OBJ (default
#        /mnt/build_gaudi/h254_preedit/gemv_q4_k_lanes_gu_gaudi2.o) -- stage it
#        from docker-gaudi/h254_preedit/ into build_gaudi/h254_preedit/ first.
#
#   det  determinism on the POST-edit .o (read-only canonical kernels dir):
#        p1_race.sh, 32 tokens (P1_TOK=32), TWO runs, equal hash; re-baselined
#        in-session (no stored hash compared). p1_race.sh refuses an empty
#        generation and requires the hlthunk attestation.
#
#   sanity  one 27B Q4_0 load (Qwen3.8-27B-q4.gguf, -p 32 -n 8) as BUILD-SANITY
#        ONLY -- the 27B is Q4_0 and does NOT exercise the q4_K pair.
#
#   all  op, e2e, det, sanity -- one container/session.
#
# Run inside the device container with cwd=/mnt/build_gaudi via run_device.sh:
#   ./docker-gaudi/run_device.sh --host <h> -- ./h254_ab.sh all
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT" || exit 1
MODE="${1:-op}"

KERNELS=/mnt/build_gaudi/kernels
MIRROR=/tmp/h254_kernels
MODEL=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
SANITY_MODEL=models/Qwen3.8-27B-q4.gguf
PRIOR_OBJ=${H254_PRIOR_OBJ:-/mnt/build_gaudi/h254_preedit/gemv_q4_k_lanes_gu_gaudi2.o}
PRIOR_MD5=5ec65421dfc8bd97eb3689f580d901ae
POST_MD5=249bcfdac21fb4925b0b19a3a92c9f1c

# ---- op-level arms (h251 probe ELFs) -------------------------------------
gu() {
    local label="$1"; shift
    local log="$OUT/h254_${label}.${REV}.log"
    echo "===== $label ====="
    env GAUDI_SPMU_SWEEP=24 GAUDI_SPMU_RUNS=100 GAUDI_SPMU_STIM=q4x_gu \
        GAUDI_Q4X_K=14336 GAUDI_Q4X_N=4096 "$@" \
        ./gaudi-bringup spmu_probe > "$log" 2>&1
    local rc=$?
    grep -E "sweep +7 \||q4x_gu stimulus|spot-check|spot FAIL" "$log" | head -8
    echo "exit $rc (log $log)"
}
op_arms() {
    gu prior GAUDI_Q4X_GU_KERNEL=ggml_gemv_q4_k_lanes_gu_u4cvt_base
    gu ref   GAUDI_Q4X_GU_KERNEL=ggml_gemv_q4_k_lanes_gu_u4cvt_epix2
    gu new   GAUDI_Q4X_GU_KERNEL=ggml_gemv_q4_k_lanes_gu
    echo "===== H254 OP AB DONE"
}

# ---- deployed e2e A/B: kernel-FILE swap in a writable mirror -------------
md5of() { md5sum "$1" 2>/dev/null | awk '{print $1}'; }

require_md5() { # <file> <expected>
    local got; got=$(md5of "$1")
    if [ "$got" != "$2" ]; then
        echo "MD5 MISMATCH $1: got '$got' want '$2'" >&2
        exit 1
    fi
    echo "md5 OK $1 = $got"
}

bench() { # <label> <kernel_path>
    local label="$1" kp="$2"
    local log="$OUT/h254_${label}.${REV}.log"
    echo "===== e2e $label (kernels=$kp) ====="
    env GGML_GAUDI_KERNEL_PATH="$kp" \
        ./llama-bench -m "$MODEL" -p 32 -n 16 -ngl 99 -nkvo 0 -r 2 > "$log" 2>&1
    local rc=$?
    grep -E "pp32|tg16|error|failed|abort|not found" "$log" | head -12
    echo "exit $rc (log $log)"
}

e2e_arms() {
    [ -f "$PRIOR_OBJ" ] || {
        echo "missing pre-edit .o at $PRIOR_OBJ -- stage docker-gaudi/h254_preedit/ -> build_gaudi/h254_preedit/ before the sync" >&2
        exit 1
    }
    # writable mirror of the read-only kernels dir; the canonical obj is saved
    rm -rf "$MIRROR"
    cp -a "$KERNELS" "$MIRROR"
    cp "$KERNELS/gemv_q4_k_lanes_gu_gaudi2.o" /tmp/h254_post.o
    require_md5 /tmp/h254_post.o "$POST_MD5"
    require_md5 "$PRIOR_OBJ"    "$PRIOR_MD5"

    # arm 1: PRE-edit .o in the mirror
    cp "$PRIOR_OBJ" "$MIRROR/gemv_q4_k_lanes_gu_gaudi2.o"
    require_md5 "$MIRROR/gemv_q4_k_lanes_gu_gaudi2.o" "$PRIOR_MD5"
    bench prior_e2e "$MIRROR"

    # arm 2: POST-edit .o restored in the mirror
    cp /tmp/h254_post.o "$MIRROR/gemv_q4_k_lanes_gu_gaudi2.o"
    require_md5 "$MIRROR/gemv_q4_k_lanes_gu_gaudi2.o" "$POST_MD5"
    bench post_e2e "$MIRROR"

    # canonical (ro) build_gaudi/kernels obj is untouched; mirrors left post-edit
    require_md5 "$KERNELS/gemv_q4_k_lanes_gu_gaudi2.o" "$POST_MD5"
    echo "canonical kernel obj left POST-edit"
    echo "===== H254 E2E AB DONE"
}

# ---- determinism on the POST-edit .o (canonical kernels dir) -------------
det_arm() {
    require_md5 "$KERNELS/gemv_q4_k_lanes_gu_gaudi2.o" "$POST_MD5"
    local log="$OUT/h254_det.${REV}.log"
    echo "===== determinism (post-edit) ====="
    env GGML_GAUDI_KERNEL_PATH="$KERNELS" \
        P1_MODEL="$MODEL" P1_RUNS=2 P1_TOK=32 ./p1_race.sh -c 512 > "$log" 2>&1
    local rc=$?
    grep -E "run [0-9]+:|determinism:|ATTESTATION|MOCK|EMPTY" "$log" | head -12
    echo "exit $rc (log $log)"
    echo "===== H254 DET DONE"
}

# ---- 27B Q4_0 build-sanity (NOT a q4_K number) ---------------------------
sanity_arm() {
    local log="$OUT/h254_sanity27b.${REV}.log"
    echo "===== 27B Q4_0 build-sanity (NOT q4_K) ====="
    env GGML_GAUDI_KERNEL_PATH="$KERNELS" \
        ./llama-bench -m "$SANITY_MODEL" -p 32 -n 8 -ngl 99 -nkvo 1 -r 2 > "$log" 2>&1
    local rc=$?
    grep -E "pp32|tg8|error|failed|abort|not found" "$log" | head -12
    echo "exit $rc (log $log) -- BUILD-SANITY ONLY: Q4_0, does not exercise the q4_K pair"
    echo "===== H254 SANITY DONE"
}

case "$MODE" in
    op)     op_arms ;;
    e2e)    e2e_arms ;;
    det)    det_arm ;;
    sanity) sanity_arm ;;
    all)    op_arms; e2e_arms; det_arm; sanity_arm ;;
    *)      echo "usage: $0 [op|e2e|det|sanity|all]" >&2; exit 2 ;;
esac
