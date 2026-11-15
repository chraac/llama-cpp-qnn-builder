#!/bin/bash
# h325 phase 2B: the packed conv-state copy with an initialised squeeze counter,
# ONE arm per process. Run inside the device container (cd /mnt/build_gaudi).
#
#   variant: GGML_GAUDI_CPY_PACKED_KERNEL=ggml_copy_packed_f32_sqz0probe
#            -> reset_sqz_cntr(0,0) + store counter 0 (the h325 probe ELF)
#   control: no kernel override -> the shipped ggml_copy_packed_f32 (store
#            counter 1, never initialised) as the same-container anchor.
#
# Both arms: C=16, S=1 (the h314 shape), ONE packed-arm submit, readback
# immediately, no timing loops. The rung prints the 48 dst words and the
# sentinel/ramp verdict. smoke is the canary: stop if it is not rc=0. A wedge
# is fatal, so at most one copy_ab submit per invocation.
set -u
cd /mnt/build_gaudi

ARM=${1:-}
case "$ARM" in
    variant|control) ;;
    *)
        echo "usage: h325_probe.sh <variant|control>"
        exit 2
        ;;
esac

echo "=== h325: smoke (canary) ==="
./gaudi-bringup smoke
rc=$?
echo "[h325] smoke rc=$rc"
if [ "$rc" -ne 0 ]; then
    echo "[h325] smoke failed - not spending the dispatch"
    exit "$rc"
fi

if [ "$ARM" = "variant" ]; then
    KERNEL_ENV="GGML_GAUDI_CPY_PACKED_KERNEL=ggml_copy_packed_f32_sqz0probe"
else
    KERNEL_ENV=""
fi

echo "=== h325: copy_ab SQZPRB arm=$ARM (ONE packed submit) ==="
env GGML_GAUDI_CPY_PACKED=1 GAUDI_CPY_SQZPRB=1 GAUDI_CPY_C=16 GAUDI_CPY_S=1 \
    GGML_GAUDI_Q8_TRACE=1 $KERNEL_ENV ./gaudi-bringup copy_ab
rc=$?
echo "[h325] copy_ab($ARM) rc=$rc"
exit "$rc"
