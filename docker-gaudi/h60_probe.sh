#!/bin/bash
# h60 probe -- item 1: the MME arm-2 ECB-list submit and the scal FW init on
# ONE fd in ONE process. h56 established that arm 2's submit is inert without a
# scheduler consumer and that rung_fw_bringup cannot help (a different rung,
# its own fd, and its teardown frees the HBM that holds the scheduler FW).
# This probe runs the init through the SAME open fd first, then submits the
# byte-identical 28-byte ring program, then runs the same init teardown. The
# only variable against h56's arm 2 is the in-process FW init.
#
#   attest   H3 smoke rung: hlthunk open/count/hw_ip/version + NOP CB
#   chain    GAUDI_MME_CHAIN=1 mme_hello_mul (arm 2 forced): fw_bringup_init()
#            on the rung's own fd right after attach -> unchanged arm-2 ECB-list
#            submit -> init teardown. The rung prints the FW record
#            (canary/hb/sched_type/assert/exc/init_complete) before init, after
#            init and after submit, so the log says which step consumed it.
#   post     smoke, then a kernel-journal snapshot (reset / AXI evidence)
#
# Positive record for `chain`: "[MME CHAIN] fw after init ... init_complete=1",
# the step-2 descriptor SOB FIRED, and Cout = 1536.0 on all 131072 elements.
# A fired SOB with zeroed FW is the h56 result (nothing consumed); an
# init_complete=1 that still times out isolates the dispatch, not the init.
#
# Zero model loads; the bring-up rungs are their own launcher. One rung per
# invocation. Do not auto-run fw_bringup here: that is the h56 design and it
# is what this probe replaces. Run `post` after an arm that resets the device.
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GGML_GAUDI_REQUIRE_DEVICE=1

echo "=== h60 $(date -u +%Y-%m-%dT%H:%M:%SZ) rev $(cat /mnt/build_gaudi/build_rev.txt 2>/dev/null) ==="
echo "--- device nodes ---"
ls -l /dev/accel/ 2>&1 | sed 's/^/  /'
echo "--- env (exact) ---"
for v in GGML_GAUDI_LAUNCH GGML_GAUDI_KERNEL_PATH GGML_GAUDI_REQUIRE_DEVICE \
         GAUDI_MME_CHAIN GAUDI_MME_ARM GAUDI_MME_WAIT2_MS GAUDI_FW_STEPS \
         GAUDI_FW_SCHED_ALL GAUDI_FW_SCHED_ARC; do
    printf '  %s=%s\n' "$v" "${!v-<unset>}"
done

arm_attest() {
    echo "=== smoke (pre-run canary) ==="
    ./gaudi-bringup smoke 2>&1 | sed 's/^/  /'
}

arm_chain() {
    local out=/tmp/h60_mme_chain.out rc n_chain n_ic n_fired have nmse verdict
    echo "=== prediction: fw after init init_complete=1; step2 SOB FIRED;       ==="
    echo "===             Cout = 1536.0 on all 131072 elems (DIM_W x DIM_K)     ==="
    echo "=== mme_hello_mul (GAUDI_MME_CHAIN=1: scal init on this fd, then the  ==="
    echo "=== arm-2 desc+cmd CB as a scal-CCB ECB list, then the init teardown) ==="
    GAUDI_MME_CHAIN=1 timeout 300 ./gaudi-bringup mme_hello_mul > "$out" 2>&1
    rc=$?
    sed 's/^/  /' "$out"
    echo "=== mme_hello_mul (chain) rc=$rc ==="
    n_chain=$(grep -c '^\[MME CHAIN\]' "$out")
    n_ic=$(grep -c '^\[MME CHAIN\].*init_complete=1' "$out")
    n_fired=$(grep -c 'SOB .* FIRED' "$out")
    have=$(grep -o '1536.0 x[0-9]*' "$out" | head -n 1)
    nmse=$(grep -o 'Cout NMSE [0-9.eE+-]*' "$out" | head -n 1)
    verdict=$(grep -o 'verdict: dispatch=ecb-list .*' "$out" | head -n 1)
    echo "=== check 1536.0: ${have:-<no count>} (want 1536.0 x131072), ${nmse:-<no NMSE>}, chain_lines=$n_chain, init_complete=1 reads=$n_ic, SOB FIRED lines=$n_fired, ${verdict:-<no arm2 verdict>}, rc=$rc ==="
}

arm_post() {
    echo "=== smoke (post-run canary) ==="
    ./gaudi-bringup smoke 2>&1 | sed 's/^/  /'
    # journalctl is absent in the device container (h55): this prints the
    # container's view; read the host journal over SSH for reset/AXI lines.
    echo "=== journalctl -k (last 120 lines, may be absent in-container) ==="
    journalctl -k -n 120 --no-pager 2>&1 | sed 's/^/  /'
}

case "${1:-}" in
    attest) arm_attest ;;
    chain)  arm_chain ;;
    post)   arm_post ;;
    *)
        echo "usage: $0 {attest|chain|post}" >&2
        exit 2
        ;;
esac
