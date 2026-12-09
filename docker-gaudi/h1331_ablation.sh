#!/bin/bash
# h1331 -- the scal-pass ablation ladder: cut ONE thing per arm and read the
# price of the cut. Every rung is `gaudi-bringup h1325_price` (the h1325 price
# rung plus h1331's arms); this script is a THIN PRINTER of the exact
# run_device.sh command line a card operator types, one arm per invocation, in
# the ladder order. It runs nothing on the card itself.
#
# Why: the scal pass costs ~10.4 us more device time per launch than the legacy
# route with identical kernels, engines and per-kernel launch form. The h1325
# floor (1.95-2.2 us for a dependent scal launch, 0.07 us for a parallel engine
# in the list) has no legacy arm, so the split between the scal front-end and
# our launch form is unknown. The new arms:
#   * legacy / legacy_chain_a / legacy_chain_b -- the missing control: the SAME
#     add CBs, submitted through the shipped route's legacy command stream
#     (submit_at_group / submit_at) and waited with the session CS wait;
#   * sep -- oneeng's scal twin (D one-descriptor lists in ONE program, built by
#     scal_tpc_pass_build at ROUNDS=D, ENGINES=1, CHUNKS=1), so sep - oneeng at
#     equal D prices the list split;
#   * base_launch / base_dispatch / base_norecipe -- the builder options: the
#     vendor's per-launch single ALLOC_BARRIER_V2 + DISPATCH_BARRIER pair, the
#     historical per-dispatch bracket, and the omitted 16-byte
#     UPDATE_RECIPE_BASE_V2.
#
# Build first (the rung is a binary, not a model run):
#   bash docker-gaudi/docker_compose_compile.sh --ctest ...
# then, from the builder repo root, print (and type) one arm:
#   ./h1331_ablation.sh <arm>
#   ./h1331_ablation.sh list      # the ladder in order
#   ./h1331_ablation.sh all       # every command, in ladder order
#
# Every arm is one gaudi-bringup process (one rung, no model load) with the
# h1325 defaults the rung header documents: BURST=1, REPS=20, WARMUP=3. The arm
# identity lives in the in-container `env ...` prefix, so run_device.sh's own
# commit-attributed log name carries the arm:
#   /mnt/run_logs/gaudi/<command-derived>.<build_rev>.log  (fetched to
#   run_logs/gaudi/device/ locally).
#
# The ladder (run in this order; each arm's own log is the evidence):
#   1  floor                       the launch floor
#   2  base                        the full production-shaped pass
#   3  notail                      base minus the protocol chunk
#   4  oneeng d2 d4 d8             D dependent descriptors in ONE static list
#   5  sep d2 d4 d8                D one-descriptor lists in ONE program
#   6  legacy parallel E=1,2,4,8,24 x C=1,7
#   7  legacy chain a/b D=2,4,8
#   8  base_launch                 ONE alloc/dispatch barrier pair per launch
#   9  base_dispatch               the per-dispatch bracket
#   10 base_norecipe               UPDATE_RECIPE_BASE_V2 omitted
#
# Reading the result: [H1325 PRICE] carries pass_us med/p10/p90 per submission
# and submit/wait med; [H1325 LEGACY PRICE] carries per_kernel and
# per_dependent_step. Compare only shapes of equal chunks/engines/programs; the
# fuser (floor/base/notail/oneeng/sep) prints its lists/chunks/programs/engines
# on [H1325 BUILD], the legacy arms on [H1325 LEGACY].
#
# Test seam: H1331_HOST, H1331_BUILD_DIR, H1331_TREE, H1331_TIMEOUT.
set -u

PFX=h1331
HOST="${H1331_HOST:-chraac@192.168.1.115}"
BUILD_DIR="${H1331_BUILD_DIR:-../build_gaudi}"
TREE="${H1331_TREE:-/mnt/build_gaudi}"
TIMEOUT="${H1331_TIMEOUT:-900}"

# The ladder, in order.
ARMS=(
    floor
    base
    notail
    oneeng_d2 oneeng_d4 oneeng_d8
    sep_d2 sep_d4 sep_d8
    legacy_par_e1_c1  legacy_par_e1_c7
    legacy_par_e2_c1  legacy_par_e2_c7
    legacy_par_e4_c1  legacy_par_e4_c7
    legacy_par_e8_c1  legacy_par_e8_c7
    legacy_par_e24_c1 legacy_par_e24_c7
    legacy_chain_a_d2 legacy_chain_a_d4 legacy_chain_a_d8
    legacy_chain_b_d2 legacy_chain_b_d4 legacy_chain_b_d8
    base_launch
    base_dispatch
    base_norecipe
)

usage() {
    sed -n '2,/^set -u/p' "$0" | sed -n 's/^# \{0,1\}//p'
    echo
    echo "usage: $0 <arm> | list | all"
    echo "arms: ${ARMS[*]}"
}

die() { echo "$PFX: $*" >&2; exit 2; }

# The arm's rung knobs (GAUDI_H1325_*). One row per ladder name; every row names
# the arm itself so the process never relies on the rung's default arm.
arm_env() {
    case "$1" in
        floor)              echo "GAUDI_H1325_ARM=floor" ;;
        base)               echo "GAUDI_H1325_ARM=base" ;;
        notail)             echo "GAUDI_H1325_ARM=notail" ;;
        oneeng_d2)          echo "GAUDI_H1325_ARM=oneeng GAUDI_H1325_DESC=2" ;;
        oneeng_d4)          echo "GAUDI_H1325_ARM=oneeng GAUDI_H1325_DESC=4" ;;
        oneeng_d8)          echo "GAUDI_H1325_ARM=oneeng GAUDI_H1325_DESC=8" ;;
        sep_d2)             echo "GAUDI_H1325_ARM=sep GAUDI_H1325_DESC=2" ;;
        sep_d4)             echo "GAUDI_H1325_ARM=sep GAUDI_H1325_DESC=4" ;;
        sep_d8)             echo "GAUDI_H1325_ARM=sep GAUDI_H1325_DESC=8" ;;
        legacy_par_e1_c1)   echo "GAUDI_H1325_ARM=legacy GAUDI_H1325_ENGINES=1 GAUDI_H1325_CHUNKS=1" ;;
        legacy_par_e1_c7)   echo "GAUDI_H1325_ARM=legacy GAUDI_H1325_ENGINES=1 GAUDI_H1325_CHUNKS=7" ;;
        legacy_par_e2_c1)   echo "GAUDI_H1325_ARM=legacy GAUDI_H1325_ENGINES=2 GAUDI_H1325_CHUNKS=1" ;;
        legacy_par_e2_c7)   echo "GAUDI_H1325_ARM=legacy GAUDI_H1325_ENGINES=2 GAUDI_H1325_CHUNKS=7" ;;
        legacy_par_e4_c1)   echo "GAUDI_H1325_ARM=legacy GAUDI_H1325_ENGINES=4 GAUDI_H1325_CHUNKS=1" ;;
        legacy_par_e4_c7)   echo "GAUDI_H1325_ARM=legacy GAUDI_H1325_ENGINES=4 GAUDI_H1325_CHUNKS=7" ;;
        legacy_par_e8_c1)   echo "GAUDI_H1325_ARM=legacy GAUDI_H1325_ENGINES=8 GAUDI_H1325_CHUNKS=1" ;;
        legacy_par_e8_c7)   echo "GAUDI_H1325_ARM=legacy GAUDI_H1325_ENGINES=8 GAUDI_H1325_CHUNKS=7" ;;
        legacy_par_e24_c1)  echo "GAUDI_H1325_ARM=legacy GAUDI_H1325_ENGINES=24 GAUDI_H1325_CHUNKS=1" ;;
        legacy_par_e24_c7)  echo "GAUDI_H1325_ARM=legacy GAUDI_H1325_ENGINES=24 GAUDI_H1325_CHUNKS=7" ;;
        legacy_chain_a_d2)  echo "GAUDI_H1325_ARM=legacy_chain_a GAUDI_H1325_DESC=2" ;;
        legacy_chain_a_d4)  echo "GAUDI_H1325_ARM=legacy_chain_a GAUDI_H1325_DESC=4" ;;
        legacy_chain_a_d8)  echo "GAUDI_H1325_ARM=legacy_chain_a GAUDI_H1325_DESC=8" ;;
        legacy_chain_b_d2)  echo "GAUDI_H1325_ARM=legacy_chain_b GAUDI_H1325_DESC=2" ;;
        legacy_chain_b_d4)  echo "GAUDI_H1325_ARM=legacy_chain_b GAUDI_H1325_DESC=4" ;;
        legacy_chain_b_d8)  echo "GAUDI_H1325_ARM=legacy_chain_b GAUDI_H1325_DESC=8" ;;
        base_launch)        echo "GAUDI_H1325_ARM=base_launch" ;;
        base_dispatch)      echo "GAUDI_H1325_ARM=base_dispatch" ;;
        base_norecipe)      echo "GAUDI_H1325_ARM=base_norecipe" ;;
        *) return 1 ;;
    esac
}

is_legacy() {
    case "$1" in
        legacy_par_*|legacy_chain_*) return 0 ;;
        *) return 1 ;;
    esac
}

in_ladder() {
    local a
    for a in "${ARMS[@]}"; do
        [ "$a" = "$1" ] && return 0
    done
    return 1
}

# Print the exact run_device.sh command line for one arm.
emit() {
    local arm=$1 envs unset_args common
    envs="$(arm_env "$arm")" || die "unknown arm '$arm' (see: $0 list)"
    # The h1325 defaults the rung header documents, named explicitly so the
    # command is self-describing and recoverable from its log name.
    common="GAUDI_H1325_BURST=1 GAUDI_H1325_REPS=20 GAUDI_H1325_WARMUP=3"
    # Never inherit a launch form (the rung refuses a non-vendor value) or a
    # scal-pass builder knob (these arms pass their options directly).
    unset_args="-u GGML_GAUDI_TPC_LAUNCH_FORM -u GGML_GAUDI_SCAL_PASS_BARRIERS"
    if is_legacy "$arm"; then
        # The legacy arms must run on the direct-CS transport and must NOT have
        # the scal seam ambient (a legacy CS never retires under scal_init, B1).
        unset_args="$unset_args -u GGML_GAUDI_SCAL_OPERANDS -u GGML_GAUDI_SCAL_COPY -u GGML_GAUDI_SCAL_PASS"
        envs="$envs GAUDI_SUBMIT=legacy"
    else
        # The scal arms open the seam themselves (the rung setenv's
        # GGML_GAUDI_SCAL_OPERANDS / _SCAL_COPY before scal_operands_open).
        unset_args="$unset_args -u GAUDI_SUBMIT"
    fi
    echo "bash docker-gaudi/run_device.sh --host $HOST --build-dir $BUILD_DIR \\"
    echo "    --env GGML_GAUDI_KERNEL_PATH=$TREE/kernels -- \\"
    echo "    env $unset_args $envs $common \\"
    echo "    timeout $TIMEOUT ./gaudi-bringup h1325_price"
    echo "    # the rung prints [H1325 LEGACY]/[H1325 BUILD]/[H1325 PRICE]; a timeout is exit 2"
}

main() {
    local a first=1
    case "${1:-}" in
        ''|help|-h|--help) usage; exit 0 ;;
        list) for a in "${ARMS[@]}"; do echo "$a"; done; exit 0 ;;
        all)
            for a in "${ARMS[@]}"; do
                [ "$first" -eq 1 ] || echo
                first=0
                echo "## $PFX arm: $a"
                emit "$a"
            done
            exit 0
            ;;
        *)
            in_ladder "$1" || die "'$1' is not a ladder arm (see: $0 list)"
            emit "$1"
            exit 0
            ;;
    esac
}

main "$@"
