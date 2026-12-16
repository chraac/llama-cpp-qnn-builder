#!/bin/bash
# h1371/h1372 -- model-free decomposition ladders on the batch carrier (scal pass,
# prepared-pass cache ON, host-page mailbox wait).  ONE container invocation runs
# the whole ladder: each arm is its own process (the backend's knobs are
# process-lifetime statics read once in the launcher constructor).
#
# AUTHORING: this file builds nothing and runs nothing on its own; copy it (and
# h1372_probe.sh) into the PROFILING tree (GGML_GAUDI_PROFILING=on) and run it
# INSIDE the device container:
#   ./h1371_probe.sh [arm ...]        (default: all h1371 arms)
#   H_PHASE=h1372 ./h1371_probe.sh    (or ./h1372_probe.sh: all h1372 arms)
#
# Every arm runs `./gaudi-pass21-probe --ops N --k K --rows R --iters I --warmup W
# [--alt] [--chain]` with all inherited GGML_GAUDI_* / GAUDI_SUBMIT removed, then:
#   GGML_GAUDI_KERNEL_PATH=<tree>/kernels  GGML_GAUDI_REQUIRE_LUTS=1
#   GGML_GAUDI_LAUNCH=hlthunk  GGML_GAUDI_PROFILE=<csv>
#   GGML_GAUDI_LAUNCH_TIMING=1  GGML_GAUDI_SCAL_PASS_TIMING=1
#   GGML_GAUDI_PASS_CACHE=<cache>  + exactly the arm's knob(s).
# Each arm is wrapped in `timeout ${H_TIMEOUT:-90}` so an arm can never wedge the
# container; a timeout is a FAILED arm (faults++), never silently ignored.
#
# Arm spec fields (arm_spec): ops|k|rows|cache|ppg|iters|warmup|probe-flags|env...
#   ppg = passes per graph_compute (expected CSV pass rows = (warmup+iters)*ppg;
#   0 for the empty graph). iters/warmup empty -> H_ITERS/H_WARMUP.
#
# Outputs under $H_OUT (h1371 default /mnt/run_logs/gaudi/phase4l_dispatch;
# h1372 default /mnt/run_logs/gaudi/phase4m_pass_fixed):
#   <pfx>_<arm>.<rev>.log / .csv
#   <pfx>_summary.<rev>.log
# A cache-on, ops>0 arm is gated on `L10 pass cache FINAL ... hits` > 0; every
# arm requires rc=0, [H1370 CHECK] ok=1, [H1370 PASS21] ok=1, the expected CSV
# pass-row and graph-row counts, and the expected ops sum in the pass rows.
set -u

PHASE="${H_PHASE:-h1371}"
if [ "$PHASE" = h1372 ]; then
    PFX=h1372
    DEF_TREE=/mnt/build_gaudi
    DEF_OUT=/mnt/run_logs/gaudi/phase4m_pass_fixed
else
    PFX=h1371
    DEF_TREE=/mnt/build_gaudi
    DEF_OUT=/mnt/run_logs/gaudi/phase4l_dispatch
fi
TREE="${H_TREE:-$DEF_TREE}"
OUT="${H_OUT:-$DEF_OUT}"
ITERS="${H_ITERS:-30}"
WARMUP="${H_WARMUP:-5}"
TMO="${H_TIMEOUT:-90}"
BIN=./gaudi-pass21-probe

# ---------------------------------------------------------------------------
# arm tables.  Fields: ops|k|rows|cache|ppg|iters|warmup|flags|envs
# ---------------------------------------------------------------------------
arm_spec_h1371() {
    case "$1" in
        # --- ladder controls (K5120x1, 1 TPC) + program-count / body / alt ---
        n01)          echo "1|5120|1|1|1|||" ;;
        n04)          echo "4|5120|1|1|1|||" ;;
        n08)          echo "8|5120|1|1|1|||" ;;
        n16)          echo "16|5120|1|1|1|||" ;;
        n17)          echo "17|5120|1|1|1|||" ;;
        n20)          echo "20|5120|1|1|1|||" ;;
        n08_tiny)     echo "8|64|1|1|1|||" ;;
        n08_alt)      echo "8|5120|1|1|1|||--alt|" ;;
        n16_alt)      echo "16|5120|1|1|1|||--alt|" ;;
        n08_chain)    echo "8|5120|1|1|1|||--chain|" ;;
        # --- chunk / wait / dependency contrasts (fixed kernel launches) ---
        n01_prev0)    echo "1|5120|1|1|1||||GGML_GAUDI_BATCH_PREVDEP=0" ;;
        n08_prev0)    echo "8|5120|1|1|1||||GGML_GAUDI_BATCH_PREVDEP=0" ;;
        n16_prev0)    echo "16|5120|1|1|1||||GGML_GAUDI_BATCH_PREVDEP=0" ;;
        n08_mw0)      echo "8|5120|1|1|1||||GGML_GAUDI_BATCH_MERGE_WAIT=0" ;;
        n16_mw0)      echo "16|5120|1|1|1||||GGML_GAUDI_BATCH_MERGE_WAIT=0" ;;
        n08_mw0_prev0)  echo "8|5120|1|1|1||||GGML_GAUDI_BATCH_MERGE_WAIT=0 GGML_GAUDI_BATCH_PREVDEP=0" ;;
        n16_mw0_prev0)  echo "16|5120|1|1|1||||GGML_GAUDI_BATCH_MERGE_WAIT=0 GGML_GAUDI_BATCH_PREVDEP=0" ;;
        n08_noorder)  echo "8|5120|1|1|1||||GGML_GAUDI_BATCH_NOORDER=1" ;;
        # --- extra tiny signal chunks at fixed op count (witness knobs) ---
        n01_wit)      echo "1|5120|1|1|1||||GGML_GAUDI_BATCH_WITNESS=1" ;;
        n08_wit)      echo "8|5120|1|1|1||||GGML_GAUDI_BATCH_WITNESS=1" ;;
        n01_witpre)   echo "1|5120|1|1|1||||GGML_GAUDI_BATCH_WITNESS_PRE=1" ;;
        n08_witpre)   echo "8|5120|1|1|1||||GGML_GAUDI_BATCH_WITNESS_PRE=1" ;;
        n01_bothwit)  echo "1|5120|1|1|1||||GGML_GAUDI_BATCH_WITNESS=1 GGML_GAUDI_BATCH_WITNESS_PRE=1" ;;
        # --- closer wait body (1 TPC: FIFO orders tail before closer, safe) ---
        n01_clnop)    echo "1|5120|1|1|1||||GGML_GAUDI_BATCH_CLOSER_NOP=1" ;;
        n08_clnop)    echo "8|5120|1|1|1||||GGML_GAUDI_BATCH_CLOSER_NOP=1" ;;
        # --- list / program layout ---
        n08_round_merge)  echo "8|5120|1|1|1||||GGML_GAUDI_SCAL_PASS_ROUNDING=merge" ;;
        n16_round_merge)  echo "16|5120|1|1|1||||GGML_GAUDI_SCAL_PASS_ROUNDING=merge" ;;
        n20_round_merge)  echo "20|5120|1|1|1||||GGML_GAUDI_SCAL_PASS_ROUNDING=merge" ;;
        n01_split0)       echo "1|5120|1|1|1||||GGML_GAUDI_SCAL_PASS_SPLIT=0" ;;
        n08_split0)       echo "8|5120|1|1|1||||GGML_GAUDI_SCAL_PASS_SPLIT=0" ;;
        # --- engine / parts sweeps on k=128 rows=48 (items=48, MIN_ITEMS=0) ---
        n1_p1)        echo "1|128|48|1|1||||GGML_GAUDI_TPC_PARTS=1 GGML_GAUDI_MIN_ITEMS_PER_PART=0" ;;
        n1_p2)        echo "1|128|48|1|1||||GGML_GAUDI_TPC_PARTS=2 GGML_GAUDI_MIN_ITEMS_PER_PART=0" ;;
        n1_p4)        echo "1|128|48|1|1||||GGML_GAUDI_TPC_PARTS=4 GGML_GAUDI_MIN_ITEMS_PER_PART=0" ;;
        n1_p8)        echo "1|128|48|1|1||||GGML_GAUDI_TPC_PARTS=8 GGML_GAUDI_MIN_ITEMS_PER_PART=0" ;;
        n1_p16)       echo "1|128|48|1|1||||GGML_GAUDI_TPC_PARTS=16 GGML_GAUDI_MIN_ITEMS_PER_PART=0" ;;
        n4_p1)        echo "4|128|48|1|1||||GGML_GAUDI_TPC_PARTS=1 GGML_GAUDI_MIN_ITEMS_PER_PART=0" ;;
        n4_p2)        echo "4|128|48|1|1||||GGML_GAUDI_TPC_PARTS=2 GGML_GAUDI_MIN_ITEMS_PER_PART=0" ;;
        n4_p4)        echo "4|128|48|1|1||||GGML_GAUDI_TPC_PARTS=4 GGML_GAUDI_MIN_ITEMS_PER_PART=0" ;;
        n4_p8)        echo "4|128|48|1|1||||GGML_GAUDI_TPC_PARTS=8 GGML_GAUDI_MIN_ITEMS_PER_PART=0" ;;
        n4_p16)       echo "4|128|48|1|1||||GGML_GAUDI_TPC_PARTS=16 GGML_GAUDI_MIN_ITEMS_PER_PART=0" ;;
        n4_p2_prev0)  echo "4|128|48|1|1||||GGML_GAUDI_TPC_PARTS=2 GGML_GAUDI_MIN_ITEMS_PER_PART=0 GGML_GAUDI_BATCH_PREVDEP=0" ;;
        n4_p16_prev0) echo "4|128|48|1|1||||GGML_GAUDI_TPC_PARTS=16 GGML_GAUDI_MIN_ITEMS_PER_PART=0 GGML_GAUDI_BATCH_PREVDEP=0" ;;
        n4_p2_mw0)    echo "4|128|48|1|1||||GGML_GAUDI_TPC_PARTS=2 GGML_GAUDI_MIN_ITEMS_PER_PART=0 GGML_GAUDI_BATCH_MERGE_WAIT=0" ;;
        n4_p16_noorder) echo "4|128|48|1|1||||GGML_GAUDI_TPC_PARTS=16 GGML_GAUDI_MIN_ITEMS_PER_PART=0 GGML_GAUDI_BATCH_NOORDER=1" ;;
        n1_p16_prev0) echo "1|128|48|1|1||||GGML_GAUDI_TPC_PARTS=16 GGML_GAUDI_MIN_ITEMS_PER_PART=0 GGML_GAUDI_BATCH_PREVDEP=0" ;;
        # --- cache / pipe / cross-graph controls ---
        n01_cacheoff) echo "1|5120|1|0|1|||" ;;
        n08_cacheoff) echo "8|5120|1|0|1|||" ;;
        n01_pipe0)    echo "1|5120|1|1|1||||GGML_GAUDI_BATCH_PIPE=0" ;;
        n08_pipe0)    echo "8|5120|1|1|1||||GGML_GAUDI_BATCH_PIPE=0" ;;
        n01_cross0)   echo "1|5120|1|1|1||||GGML_GAUDI_CROSS_GRAPH=0" ;;
        n08_cross0)   echo "8|5120|1|1|1||||GGML_GAUDI_CROSS_GRAPH=0" ;;
        # --- census arms: SCAL_PASS_TRACE+BATCH_TRACE, short iters (not for timing fits) ---
        c_n01)        echo "1|5120|1|1|1|5|2||GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1" ;;
        c_n08)        echo "8|5120|1|1|1|5|2||GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1" ;;
        c_n16)        echo "16|5120|1|1|1|5|2||GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1" ;;
        c_n20)        echo "20|5120|1|1|1|5|2||GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1" ;;
        c_n1_p1)      echo "1|128|48|1|1|5|2||GGML_GAUDI_TPC_PARTS=1 GGML_GAUDI_MIN_ITEMS_PER_PART=0 GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1" ;;
        c_n1_p8)      echo "1|128|48|1|1|5|2||GGML_GAUDI_TPC_PARTS=8 GGML_GAUDI_MIN_ITEMS_PER_PART=0 GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1" ;;
        c_n1_p16)     echo "1|128|48|1|1|5|2||GGML_GAUDI_TPC_PARTS=16 GGML_GAUDI_MIN_ITEMS_PER_PART=0 GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1" ;;
        c_n4_p4)      echo "4|128|48|1|1|5|2||GGML_GAUDI_TPC_PARTS=4 GGML_GAUDI_MIN_ITEMS_PER_PART=0 GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1" ;;
        c_n08_mw0)    echo "8|5120|1|1|1|5|2||GGML_GAUDI_BATCH_MERGE_WAIT=0 GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1" ;;
        c_n08_prev0)  echo "8|5120|1|1|1|5|2||GGML_GAUDI_BATCH_PREVDEP=0 GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1" ;;
        c_n08_merge)  echo "8|5120|1|1|1|5|2||GGML_GAUDI_SCAL_PASS_ROUNDING=merge GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1" ;;
        c_n20_merge)  echo "20|5120|1|1|1|5|2||GGML_GAUDI_SCAL_PASS_ROUNDING=merge GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1" ;;
        c_n08_wit)    echo "8|5120|1|1|1|5|2||GGML_GAUDI_BATCH_WITNESS=1 GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1" ;;
        c_n08_clnop)  echo "8|5120|1|1|1|5|2||GGML_GAUDI_BATCH_CLOSER_NOP=1 GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1" ;;
        *) return 1 ;;
    esac
}

arm_spec_h1372() {
    case "$1" in
        # --- ladder controls + empty graph ---
        a_n01)        echo "1|5120|1|1|1|||" ;;
        a_n04)        echo "4|5120|1|1|1|||" ;;
        a_n08)        echo "8|5120|1|1|1|||" ;;
        a_n16)        echo "16|5120|1|1|1|||" ;;
        a_n20)        echo "20|5120|1|1|1|||" ;;
        e_empty)      echo "0|5120|1|1|0|||" ;;
        e_empty_coff) echo "0|5120|1|0|0|||" ;;
        # --- parts sweep on 128x48 (items=48), MIN_ITEMS=0 ---
        p_default)    echo "1|128|48|1|1|||" ;;
        p1)           echo "1|128|48|1|1||||GGML_GAUDI_TPC_PARTS=1 GGML_GAUDI_MIN_ITEMS_PER_PART=0" ;;
        p2)           echo "1|128|48|1|1||||GGML_GAUDI_TPC_PARTS=2 GGML_GAUDI_MIN_ITEMS_PER_PART=0" ;;
        p3)           echo "1|128|48|1|1||||GGML_GAUDI_TPC_PARTS=3 GGML_GAUDI_MIN_ITEMS_PER_PART=0" ;;
        p4)           echo "1|128|48|1|1||||GGML_GAUDI_TPC_PARTS=4 GGML_GAUDI_MIN_ITEMS_PER_PART=0" ;;
        p6)           echo "1|128|48|1|1||||GGML_GAUDI_TPC_PARTS=6 GGML_GAUDI_MIN_ITEMS_PER_PART=0" ;;
        p8)           echo "1|128|48|1|1||||GGML_GAUDI_TPC_PARTS=8 GGML_GAUDI_MIN_ITEMS_PER_PART=0" ;;
        p12)          echo "1|128|48|1|1||||GGML_GAUDI_TPC_PARTS=12 GGML_GAUDI_MIN_ITEMS_PER_PART=0" ;;
        p16)          echo "1|128|48|1|1||||GGML_GAUDI_TPC_PARTS=16 GGML_GAUDI_MIN_ITEMS_PER_PART=0" ;;
        # --- extra protocol chunks at fixed work (witness knobs) ---
        w_n01)        echo "1|5120|1|1|1||||GGML_GAUDI_BATCH_WITNESS=1" ;;
        wp_n01)       echo "1|5120|1|1|1||||GGML_GAUDI_BATCH_WITNESS_PRE=1" ;;
        wb_n01)       echo "1|5120|1|1|1||||GGML_GAUDI_BATCH_WITNESS=1 GGML_GAUDI_BATCH_WITNESS_PRE=1" ;;
        w_n08)        echo "8|5120|1|1|1||||GGML_GAUDI_BATCH_WITNESS=1" ;;
        wp_n08)       echo "8|5120|1|1|1||||GGML_GAUDI_BATCH_WITNESS_PRE=1" ;;
        p16_w)        echo "1|128|48|1|1||||GGML_GAUDI_TPC_PARTS=16 GGML_GAUDI_MIN_ITEMS_PER_PART=0 GGML_GAUDI_BATCH_WITNESS=1" ;;
        p16_wp)       echo "1|128|48|1|1||||GGML_GAUDI_TPC_PARTS=16 GGML_GAUDI_MIN_ITEMS_PER_PART=0 GGML_GAUDI_BATCH_WITNESS_PRE=1" ;;
        # --- closer wait body (1 TPC only: FIFO preserves order) ---
        clnop_n01)    echo "1|5120|1|1|1||||GGML_GAUDI_BATCH_CLOSER_NOP=1" ;;
        clnop_n08)    echo "8|5120|1|1|1||||GGML_GAUDI_BATCH_CLOSER_NOP=1" ;;
        # --- chunk-composition / ordering controls ---
        mw0_n08)      echo "8|5120|1|1|1||||GGML_GAUDI_BATCH_MERGE_WAIT=0" ;;
        n08_noorder)  echo "8|5120|1|1|1||||GGML_GAUDI_BATCH_NOORDER=1" ;;
        n01_noorder)  echo "1|5120|1|1|1||||GGML_GAUDI_BATCH_NOORDER=1" ;;
        order_nospin_n01) echo "1|5120|1|1|1||||GGML_GAUDI_ORDER_NOSPIN=1" ;;
        # --- program / list layout ---
        split0_n01)   echo "1|5120|1|1|1||||GGML_GAUDI_SCAL_PASS_SPLIT=0" ;;
        split0_n08)   echo "8|5120|1|1|1||||GGML_GAUDI_SCAL_PASS_SPLIT=0" ;;
        split0_p8)    echo "1|128|48|1|1||||GGML_GAUDI_TPC_PARTS=8 GGML_GAUDI_MIN_ITEMS_PER_PART=0 GGML_GAUDI_SCAL_PASS_SPLIT=0" ;;
        merge_n01)    echo "1|5120|1|1|1||||GGML_GAUDI_SCAL_PASS_ROUNDING=merge" ;;
        merge_n08)    echo "8|5120|1|1|1||||GGML_GAUDI_SCAL_PASS_ROUNDING=merge" ;;
        merge_n16)    echo "16|5120|1|1|1||||GGML_GAUDI_SCAL_PASS_ROUNDING=merge" ;;
        merge_n20)    echo "20|5120|1|1|1||||GGML_GAUDI_SCAL_PASS_ROUNDING=merge" ;;
        merge_p8)     echo "1|128|48|1|1||||GGML_GAUDI_TPC_PARTS=8 GGML_GAUDI_MIN_ITEMS_PER_PART=0 GGML_GAUDI_SCAL_PASS_ROUNDING=merge" ;;
        merge_p12)    echo "1|128|48|1|1||||GGML_GAUDI_TPC_PARTS=12 GGML_GAUDI_MIN_ITEMS_PER_PART=0 GGML_GAUDI_SCAL_PASS_ROUNDING=merge" ;;
        merge_p16)    echo "1|128|48|1|1||||GGML_GAUDI_TPC_PARTS=16 GGML_GAUDI_MIN_ITEMS_PER_PART=0 GGML_GAUDI_SCAL_PASS_ROUNDING=merge" ;;
        lc_off_n01)   echo "1|5120|1|1|1||||GGML_GAUDI_SCAL_PASS_LIST_CACHE=0" ;;
        lc_off_n08)   echo "8|5120|1|1|1||||GGML_GAUDI_SCAL_PASS_LIST_CACHE=0" ;;
        lc_off_p16)   echo "1|128|48|1|1||||GGML_GAUDI_TPC_PARTS=16 GGML_GAUDI_MIN_ITEMS_PER_PART=0 GGML_GAUDI_SCAL_PASS_LIST_CACHE=0" ;;
        # --- pass splitting via BATCH_CHUNKS: ppg = ceil(ops/cap) ---
        cap1_n08)     echo "8|5120|1|1|8||||GGML_GAUDI_BATCH_CHUNKS=1" ;;
        cap2_n08)     echo "8|5120|1|1|4||||GGML_GAUDI_BATCH_CHUNKS=2" ;;
        cap4_n08)     echo "8|5120|1|1|2||||GGML_GAUDI_BATCH_CHUNKS=4" ;;
        cap8_n08)     echo "8|5120|1|1|1||||GGML_GAUDI_BATCH_CHUNKS=8" ;;
        cap1_n16)     echo "16|5120|1|1|16||||GGML_GAUDI_BATCH_CHUNKS=1" ;;
        cap2_n16)     echo "16|5120|1|1|8||||GGML_GAUDI_BATCH_CHUNKS=2" ;;
        cap4_n16)     echo "16|5120|1|1|4||||GGML_GAUDI_BATCH_CHUNKS=4" ;;
        cap8_n16)     echo "16|5120|1|1|2||||GGML_GAUDI_BATCH_CHUNKS=8" ;;
        # --- pipe / cross-graph / cache controls ---
        pipe0_n01)    echo "1|5120|1|1|1||||GGML_GAUDI_BATCH_PIPE=0" ;;
        pipe0_n08)    echo "8|5120|1|1|1||||GGML_GAUDI_BATCH_PIPE=0" ;;
        cross0_n01)   echo "1|5120|1|1|1||||GGML_GAUDI_CROSS_GRAPH=0" ;;
        cross0_n08)   echo "8|5120|1|1|1||||GGML_GAUDI_CROSS_GRAPH=0" ;;
        cacheoff_n01) echo "1|5120|1|0|1|||" ;;
        cacheoff_n08) echo "8|5120|1|0|1|||" ;;
        # --- census arms (trace on, short iters; not for timing fits) ---
        c_n01)        echo "1|5120|1|1|1|5|2||GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1" ;;
        c_n16)        echo "16|5120|1|1|1|5|2||GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1" ;;
        c_n20)        echo "20|5120|1|1|1|5|2||GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1" ;;
        c_p1)         echo "1|128|48|1|1|5|2||GGML_GAUDI_TPC_PARTS=1 GGML_GAUDI_MIN_ITEMS_PER_PART=0 GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1" ;;
        c_p8)         echo "1|128|48|1|1|5|2||GGML_GAUDI_TPC_PARTS=8 GGML_GAUDI_MIN_ITEMS_PER_PART=0 GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1" ;;
        c_p16)        echo "1|128|48|1|1|5|2||GGML_GAUDI_TPC_PARTS=16 GGML_GAUDI_MIN_ITEMS_PER_PART=0 GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1" ;;
        c_merge_p16)  echo "1|128|48|1|1|5|2||GGML_GAUDI_TPC_PARTS=16 GGML_GAUDI_MIN_ITEMS_PER_PART=0 GGML_GAUDI_SCAL_PASS_ROUNDING=merge GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1" ;;
        c_cap4_n08)   echo "8|5120|1|1|2|5|2||GGML_GAUDI_BATCH_CHUNKS=4 GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1" ;;
        *) return 1 ;;
    esac
}

case "$PHASE" in
    h1371) ALL_ARMS='n01 n04 n08 n16 n17 n20 n08_tiny n08_alt n16_alt n08_chain
        n01_prev0 n08_prev0 n16_prev0 n08_mw0 n16_mw0 n08_mw0_prev0 n16_mw0_prev0 n08_noorder
        n01_wit n08_wit n01_witpre n08_witpre n01_bothwit n01_clnop n08_clnop
        n08_round_merge n16_round_merge n20_round_merge n01_split0 n08_split0
        n1_p1 n1_p2 n1_p4 n1_p8 n1_p16 n4_p1 n4_p2 n4_p4 n4_p8 n4_p16
        n4_p2_prev0 n4_p16_prev0 n4_p2_mw0 n4_p16_noorder n1_p16_prev0
        n01_cacheoff n08_cacheoff n01_pipe0 n08_pipe0 n01_cross0 n08_cross0
        c_n01 c_n08 c_n16 c_n20 c_n1_p1 c_n1_p8 c_n1_p16 c_n4_p4 c_n08_mw0 c_n08_prev0 c_n08_merge c_n20_merge c_n08_wit c_n08_clnop' ;;
    h1372) ALL_ARMS='a_n01 a_n04 a_n08 a_n16 a_n20 e_empty e_empty_coff
        p_default p1 p2 p3 p4 p6 p8 p12 p16
        w_n01 wp_n01 wb_n01 w_n08 wp_n08 p16_w p16_wp
        clnop_n01 clnop_n08 mw0_n08 n08_noorder n01_noorder order_nospin_n01
        split0_n01 split0_n08 split0_p8 merge_n01 merge_n08 merge_n16 merge_n20 merge_p8 merge_p12 merge_p16
        lc_off_n01 lc_off_n08 lc_off_p16
        cap1_n08 cap2_n08 cap4_n08 cap8_n08 cap1_n16 cap2_n16 cap4_n16 cap8_n16
        pipe0_n01 pipe0_n08 cross0_n01 cross0_n08 cacheoff_n01 cacheoff_n08
        c_n01 c_n16 c_n20 c_p1 c_p8 c_p16 c_merge_p16 c_cap4_n08' ;;
    *) echo "unknown H_PHASE=$PHASE" >&2; exit 1 ;;
esac

arm_spec() {  # <arm> -> "ops|k|rows|cache|ppg|iters|warmup|flags|envs"
    if [ "$PHASE" = h1372 ]; then arm_spec_h1372 "$1"; else arm_spec_h1371 "$1"; fi
}

die() { echo "$PFX: $*" >&2; exit 1; }

ARMS="$*"
[ -n "$ARMS" ] || ARMS="$ALL_ARMS"

[ -d "$TREE" ] || die "no such tree: $TREE"
TREE_ABS="$(cd "$TREE" && pwd -P)" || die "cannot enter $TREE"
cd "$TREE_ABS" || exit 1
[ -x "$BIN" ] || die "$TREE_ABS/$BIN missing or not executable (build gaudi-pass21-probe, profiling tree)"
[ -f build_rev.txt ] || die "$TREE_ABS has no build_rev.txt"
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV=unknown
for _f in tpc_func_lut.bin tpc_func_lut32.bin; do
    [ -s "$TREE_ABS/kernels/$_f" ] || die "LUT missing: kernels/$_f"
done
mkdir -p "$OUT" || die "cannot create $OUT"

# never inherit a knob: every GGML_GAUDI_* and GAUDI_SUBMIT is removed per arm
UNSET_ARGS=()
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    UNSET_ARGS+=(-u "$_k")
done
UNSET_ARGS+=(-u GAUDI_SUBMIT)
export LD_LIBRARY_PATH="$TREE_ABS:/usr/local/lib"

say() { echo "$@" | tee -a "$SUMLOG"; }

SUMLOG="$OUT/${PFX}_summary.$REV.log"
say "== $PFX $(date -u +%Y-%m-%dT%H:%M:%SZ) tree=$TREE_ABS rev=$REV container=$(hostname) arms=$ARMS =="
say "  binaries: gaudi-pass21-probe=$(md5sum "$BIN" 2>/dev/null | awk '{print $1}') libggml-gaudi.so=$(md5sum libggml-gaudi.so 2>/dev/null | awk '{print $1}')"
say "  iters=$ITERS warmup=$WARMUP timeout=${TMO}s"

FAULTS=0
for a in $ARMS; do
    spec="$(arm_spec "$a")" || die "unknown arm '$a' (phase $PHASE)"
    IFS='|' read -r ops k rows cache ppg s_iters s_warm pflags envs <<< "$spec"
    [ -n "$ops" ] || ops=1
    [ -n "$k" ] || k=5120
    [ -n "$rows" ] || rows=1
    [ -n "$cache" ] || cache=1
    [ -n "$ppg" ] || ppg=1
    [ -n "$s_iters" ] || s_iters="$ITERS"
    [ -n "$s_warm" ] || s_warm="$WARMUP"
    log="$OUT/${PFX}_${a}.$REV.log"
    csv="$OUT/${PFX}_${a}.$REV.csv"
    rm -f "$log" "$csv"
    run_env=("GGML_GAUDI_KERNEL_PATH=$TREE_ABS/kernels" "GGML_GAUDI_REQUIRE_LUTS=1"
             "GGML_GAUDI_LAUNCH=hlthunk" "GGML_GAUDI_PASS_CACHE=$cache"
             "GGML_GAUDI_PROFILE=$csv" "GGML_GAUDI_LAUNCH_TIMING=1"
             "GGML_GAUDI_SCAL_PASS_TIMING=1")
    for _e in $envs; do run_env+=("$_e"); done
    binargs=(--ops "$ops" --k "$k" --rows "$rows" --iters "$s_iters" --warmup "$s_warm")
    for _f in $pflags; do binargs+=("$_f"); done
    timeout "$TMO" env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${run_env[@]+"${run_env[@]}"} \
        "$BIN" "${binargs[@]}" > "$log" 2>&1
    rc=$?

    cfgline="$(grep -a '^\[H1370 CFG\]' "$log" | tail -1)"
    chkline="$(grep -a '^\[H1370 CHECK\]' "$log" | tail -1)"
    passline="$(grep -a '^\[H1370 PASS21\]' "$log" | tail -1)"
    l10="$(grep -a 'L10 pass cache FINAL:' "$log" | tail -1 | sed 's/^\[gaudi-timing\] --- //')"
    mb="$(grep -a 'mailbox host:' "$log" | tail -1 | sed 's/^\[gaudi-timing\] --- //')"
    spt="$(grep -a '^\[scal-pass-timing\]' "$log" | tail -1)"
    chunkline="$(grep -a -e '--- chunks:' "$log" | tail -1 | sed 's/^\[gaudi-timing\] --- //')"
    depsline="$(grep -a -e '--- deps:' "$log" | tail -1 | sed 's/^\[gaudi-timing\] --- //')"
    publine="$(grep -a -e '--- publish-on-behalf:' "$log" | tail -1 | sed 's/^\[gaudi-timing\] --- //')"
    knobsline="$(grep -a '^\[gaudi-knobs\]' "$log" | tail -1)"
    knobsset="$(printf '%s' "$knobsline" | grep -oE '(GGML_GAUDI_|GAUDI_)[A-Za-z0-9_]+=[^ ]+' | grep -vE '=\(unset\)|=\(empty\)' | tr '\n' ' ' | sed 's/ $//')"
    trace_n=$(grep -a -c 'gaudi-scal-pass\] pass=' "$log" 2>/dev/null || true)
    trace_n=${trace_n:-0}
    traceline="$(grep -a 'gaudi-scal-pass\] pass=' "$log" | tail -1)"
    npass=$(grep -a -c '^pass,' "$csv" 2>/dev/null || true)
    npass=${npass:-0}
    ngraph=$(grep -a -c '^graph,' "$csv" 2>/dev/null || true)
    ngraph=${ngraph:-0}

    if [ "$ops" -eq 0 ]; then
        rowstat="ops0"
        bad=0
        [ "$rc" -eq 0 ] || bad=1
        printf '%s\n' "$chkline" | grep -q 'ok=1$' || bad=1
        printf '%s\n' "$passline" | grep -q 'ok=1$' || bad=1
        [ "$npass" -eq 0 ] || bad=1
        [ "$ngraph" -eq "$((s_iters + s_warm))" ] || bad=1
    else
        exp_rows="$(( (s_iters + s_warm) * ppg ))"
        skip="$(( s_warm * ppg ))"
        take="$(( s_iters * ppg ))"
        rowstat="$(awk -v skip="$skip" -v take="$take" -v ops_want="$ops" -v ppg="$ppg" -F, '
             $1=="pass" { tot++; a=$5+0; b=$6+0;
               if (tot > skip && tot <= skip+take) {
                 n++; s+=$4; if(n==1||$4<mn)mn=$4; if(n==1||$4>mx)mx=$4;
                 opsum+=a; bcnt[b]++;
                 if(ppg==1 && a!=ops_want) bada++;
               }
               allops+=a; allb[b]++;
             }
             END {
               if(!n){print "n=0"; exit}
               printf "n=%d mean=%.2f min=%.2f max=%.2f opsum=%d allops=%d bada=%d b=", n, s/n, mn, mx, opsum, allops, bada+0;
               for(k in bcnt) printf "%s:%d ", k, bcnt[k];
               printf "|all_b=";
               for(k in allb) printf "%s:%d ", k, allb[k];
               print ""
             }' "$csv" 2>/dev/null | tr -d '\r')"
        [ -n "$rowstat" ] || rowstat="n=0"
        opsum_got=$(printf '%s' "$rowstat" | sed -n 's/.* opsum=\([0-9]*\).*/\1/p')
        allops_got=$(printf '%s' "$rowstat" | sed -n 's/.* allops=\([0-9]*\).*/\1/p')
        bad=0
        [ "$rc" -eq 0 ] || bad=1
        printf '%s\n' "$chkline" | grep -q 'ok=1$' || bad=1
        printf '%s\n' "$passline" | grep -q 'ok=1$' || bad=1
        [ "$npass" -eq "$exp_rows" ] || bad=1
        [ "$ngraph" -eq "$((s_iters + s_warm))" ] || bad=1
        printf '%s\n' "$rowstat" | grep -q ' bada=0 ' || bad=1
        [ "$opsum_got" = "$(( s_iters * ops ))" ] || bad=1
        [ "$allops_got" = "$(( (s_iters + s_warm) * ops ))" ] || bad=1
        [ -n "$knobsline" ] || bad=1
        printf '%s\n' "$knobsline" | grep -q "GGML_GAUDI_PASS_CACHE=$cache" || bad=1
        if [ "$cache" = 1 ]; then
            printf '%s\n' "$l10" | grep -Eq 'FINAL: [1-9][0-9]* hits' || bad=1
        fi
    fi

    say "ARM $a rev=$REV rc=$rc cache=$cache ops=$ops k=$k rows=$rows ppg=$ppg iters=$s_iters warmup=$s_warm passrows=$npass graphs=$ngraph result=$([ $bad -eq 0 ] && echo ok || echo fault)"
    say "  CFG   $cfgline"
    say "  CHECK $chkline"
    say "  PASS21 $passline"
    say "  ROWS  pass $rowstat"
    say "  L10   ${l10:-none}"
    say "  MAIL  ${mb:-none}"
    say "  SPT   ${spt:-none}"
    say "  CHUNKS $chunkline"
    say "  DEPS  ${depsline:-none}"
    say "  PUB   ${publine:-none}"
    say "  KNOBS ${knobsset:-none}"
    if [ "$trace_n" -gt 0 ]; then
        say "  TRACE n=$trace_n last=$traceline"
    fi
    if [ "$bad" -ne 0 ]; then
        FAULTS=$((FAULTS + 1))
        say "  !! FAULT detail: $(grep -aE 'FAIL|ERROR|not completed|STALLED|Segmentation|Aborted|refused|refused' "$log" | tail -3 | tr '\n' ' ')"
    fi
done
say "[$PFX DONE] faults=$FAULTS arms=$(echo $ARMS | wc -w)"
[ "$FAULTS" -eq 0 ]
