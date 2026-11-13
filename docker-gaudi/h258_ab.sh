#!/bin/bash
# h258 -- the q4_K SINGLE body edit applied IN PLACE to the production body
# (gemv_q4_k_lanes_gaudi2.c): the convert.u4 unpack in Q4_K_J_STEP and the
# float128 accumulator pair with mul_x2 / sub_x2 / mac_x2 in the epilogue --
# exactly the two forms h248 censused at 98 cw (U4CVT=1, EPI_X2=1) and h254
# shipped to the gate/up pair. The body is already the default path for every
# non-fused q4_K matmul, so there is no separate flip.
#
# The loader (gaudi-kernel-loader.cpp upload()) re-reads <name>_gaudi2.o from
# GGML_GAUDI_KERNEL_PATH on every launch, so the A/B is a same-binary,
# same-container kernel-FILE swap. The device compose mounts build_gaudi
# READ-ONLY (../build_gaudi:/mnt/build_gaudi:rx), so the swap is done in a
# writable MIRROR under /tmp with GGML_GAUDI_KERNEL_PATH pointed at it. The
# host's build_gaudi/kernels/gemv_q4_k_lanes_gaudi2.o stays the POST-edit ELF
# (ro) throughout; every arm md5-checks the .o it actually launches.
#
# Arm selector is argv[1] (default: op):
#
#   op  (default) op-level A/B, K=14336 N=4096, 100 launches, stimulus
#       GAUDI_SPMU_STIM=q4x GAUDI_SPMU_Q4X_BODY=q4_k (both arms launch the SAME
#       body alias; only the .o in the mirror differs):
#         prior  the PRE-edit .o (from h258_preedit/, md5 PRIOR_MD5)
#         post   the POST-edit .o (the canonical built artifact)
#       The log's "stimulus: kernel=" line names the launched ELF alias.
#
#   e2e  deployed 1B Q4_K_M e2e A/B: llama-bench (-p 32 -n 16 -ngl 99 -nkvo 0
#        -r 2) through the /tmp kernel mirror, PRE-edit .o then POST-edit .o.
#        Both arms in THIS one container/session; md5 verified at each swap.
#
#   det  determinism on the POST-edit .o (canonical kernels dir):
#        p1_race.sh -c 512, P1_TOK=32, P1_RUNS=2, equal hash; re-baselined
#        in-session (no stored hash compared).
#
#   sanity  one 27B Q4_0 load (Qwen3.8-27B-q4.gguf, -p 32 -n 8) as BUILD-SANITY
#        ONLY -- the 27B is Q4_0 and does NOT exercise the edited q4_K body.
#
#   all  op, e2e, det, sanity -- one container/session.
#
# Stage docker-gaudi/h258_preedit/ -> build_gaudi/h258_preedit/ on the host
# before the sync (the compose does not mount docker-gaudi/); override with
# H258_PRIOR_OBJ. The post-edit md5 is read from the canonical .o (stage 2's
# build); freeze it with H258_POST_MD5 for a recorded run.
#
# Run inside the device container with cwd=/mnt/build_gaudi via run_device.sh:
#   ./docker-gaudi/run_device.sh --host <h> -- ./h258_ab.sh all
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT" || exit 1
MODE="${1:-op}"

KERNELS=/mnt/build_gaudi/kernels
OBJ=gemv_q4_k_lanes_gaudi2.o
MIRROR=/tmp/h258_kernels
MODEL=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
SANITY_MODEL=models/Qwen3.8-27B-q4.gguf
PRIOR_OBJ=${H258_PRIOR_OBJ:-/mnt/build_gaudi/h258_preedit/$OBJ}
PRIOR_MD5=dce253762976b5872a0e92eb2c6f91ee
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

# the POST-edit ELF is the canonical built artifact; a frozen value may be
# supplied for the record. Refuse anything that is still the pre-edit ELF.
post_md5() {
    local m="${H258_POST_MD5:-$(md5of "$KERNELS/$OBJ")}"
    if [ -z "$m" ] || [ "$m" = "$PRIOR_MD5" ]; then
        echo "canonical $KERNELS/$OBJ is missing or still the PRE-edit ELF (md5 '$m') -- stage 2 build did not take" >&2
        exit 1
    fi
    printf '%s' "$m"
}

mirror_reset() {
    rm -rf "$MIRROR"
    cp -a "$KERNELS" "$MIRROR"
}

stage_objs() { # fills POST_MD5 and /tmp/h258_post.o; verifies the prior .o
    [ -f "$PRIOR_OBJ" ] || {
        echo "missing pre-edit .o at $PRIOR_OBJ -- stage docker-gaudi/h258_preedit/ -> build_gaudi/h258_preedit/ before the sync" >&2
        exit 1
    }
    require_md5 "$PRIOR_OBJ" "$PRIOR_MD5"
    POST_MD5=$(post_md5) || exit 1
    cp "$KERNELS/$OBJ" /tmp/h258_post.o
    require_md5 /tmp/h258_post.o "$POST_MD5"
    echo "pre-edit md5 $PRIOR_MD5 / post-edit md5 $POST_MD5"
}

swap_in() { # <source .o> <expected md5>
    cp "$1" "$MIRROR/$OBJ"
    require_md5 "$MIRROR/$OBJ" "$2"
}

# ---- op-level arms (stimulus q4x / q4_k, K=14336 N=4096) ------------------
q4() { # <label>
    local label="$1"
    local log="$OUT/h258_${label}.${REV}.log"
    echo "===== op $label (kernels=$MIRROR) ====="
    env GAUDI_SPMU_SWEEP=24 GAUDI_SPMU_RUNS=100 GAUDI_SPMU_STIM=q4x \
        GAUDI_SPMU_Q4X_BODY=q4_k GAUDI_Q4X_K=14336 GAUDI_Q4X_N=4096 \
        GGML_GAUDI_KERNEL_PATH="$MIRROR" \
        ./gaudi-bringup spmu_probe > "$log" 2>&1
    local rc=$?
    grep -E "sweep +7 \||stimulus: kernel|spot-check|spot FAIL" "$log" | head -8
    echo "exit $rc (log $log)"
}

op_arms() {
    stage_objs
    mirror_reset
    swap_in "$PRIOR_OBJ"    "$PRIOR_MD5"
    q4 prior_op
    swap_in /tmp/h258_post.o "$POST_MD5"
    q4 post_op
    require_md5 "$MIRROR/$OBJ" "$POST_MD5"        # mirror left post-edit
    require_md5 "$KERNELS/$OBJ" "$POST_MD5"       # canonical untouched, post-edit
    echo "===== H258 OP AB DONE"
}

# ---- deployed e2e A/B: kernel-FILE swap in the writable mirror -----------
bench() { # <label> <kernel_path>
    local label="$1" kp="$2"
    local log="$OUT/h258_${label}.${REV}.log"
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
    swap_in /tmp/h258_post.o "$POST_MD5"
    bench post_e2e "$MIRROR"
    require_md5 "$MIRROR/$OBJ" "$POST_MD5"        # mirror left post-edit
    require_md5 "$KERNELS/$OBJ" "$POST_MD5"       # canonical untouched, post-edit
    echo "canonical kernel obj left POST-edit"
    echo "===== H258 E2E AB DONE"
}

# ---- determinism on the POST-edit .o (canonical kernels dir) -------------
det_arm() {
    POST_MD5=$(post_md5) || exit 1
    require_md5 "$KERNELS/$OBJ" "$POST_MD5"
    local log="$OUT/h258_det.${REV}.log"
    echo "===== determinism (post-edit) ====="
    env GGML_GAUDI_KERNEL_PATH="$KERNELS" \
        P1_MODEL="$MODEL" P1_RUNS=2 P1_TOK=32 ./p1_race.sh -c 512 > "$log" 2>&1
    local rc=$?
    grep -E "run [0-9]+:|determinism:|ATTESTATION|MOCK|EMPTY" "$log" | head -12
    echo "exit $rc (log $log)"
    echo "===== H258 DET DONE"
}

# ---- 27B Q4_0 build-sanity (NOT a q4_K number) ---------------------------
sanity_arm() {
    local log="$OUT/h258_sanity27b.${REV}.log"
    echo "===== 27B Q4_0 build-sanity (NOT q4_K) ====="
    env GGML_GAUDI_KERNEL_PATH="$KERNELS" \
        ./llama-bench -m "$SANITY_MODEL" -p 32 -n 8 -ngl 99 -nkvo 1 -r 2 > "$log" 2>&1
    local rc=$?
    grep -E "pp32|tg8|error|failed|abort|not found" "$log" | head -12
    echo "exit $rc (log $log) -- BUILD-SANITY ONLY: Q4_0, does not exercise the q4_K body"
    echo "===== H258 SANITY DONE"
}

case "$MODE" in
    op)     op_arms ;;
    e2e)    e2e_arms ;;
    det)    det_arm ;;
    sanity) sanity_arm ;;
    all)    op_arms; e2e_arms; det_arm; sanity_arm ;;
    *)      echo "usage: $0 [op|e2e|det|sanity|all]" >&2; exit 2 ;;
esac
