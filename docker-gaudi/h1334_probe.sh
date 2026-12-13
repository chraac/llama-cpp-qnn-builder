#!/bin/bash
# h1334 -- the first MME op in the backend: the existing claim under the DEFAULT scal pass, judged by
# test-backend-ops. Plan: agent-plans/llama.cpp/gaudi/plans/h1334-first-mme-op-in-the-backend-handover.md
#
# Usage: h1334_probe.sh <arm>          one arm per invocation, one variable per arm
#   a0c     control, claim OFF: the n=1 f16 cases (today's TPC GEMV)
#   a0      claim ON (h839's engaging env): the n=1 f16 cases. Does the claim's raw-ring program deliver
#           while the pass's vendor route is the TPC transport, and does the SOB poll see it retire?
#   a0cg    a0 + GGML_GAUDI_MME_CG=1: completion on the group instead of the SOB poll
#   a3c     control, claim OFF: every type_a=f16 case
#   a3      claim ON: every type_a=f16 case. The ship criterion: every admitted n>1 case OK, no FAIL,
#           one seam line per claimed case
#   a4bf16  claim ON + GGML_GAUDI_MME_DT=bf16: type_a=bf16,type_b=f32. bf16's first card run
#   suite   the operator suite with no route knob: the default path's regression (the claim is off by default)
#
# Judge by the log text, not the exit status: a device fault leaves a clean-looking tail.
# The probe runs in /mnt/build_gaudi, the only tree the device container mounts; run_device.sh syncs the
# chosen --build-dir there, so a run from another tree swaps the card host's build_gaudi (an exclusive,
# announced card action -- see the plan's "Shared resources").
set -u
[ -d /mnt/build_gaudi ] || { echo "h1334: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
BIN=./test-backend-ops
[ -f "$BIN" ] || { echo "h1334: test-backend-ops not found in /mnt/build_gaudi" >&2; exit 1; }

ATTR='hlthunk launcher: card'
PASSLINE='launch form vendor_init (scal pass default'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault'
RESET_RE='Going to reset|reset device|no usable device|fd=-1|Device or resource busy'

# The non-claim knobs h839 ran the claim with (it engaged and produced a graph-level result). They stay
# in every claim arm and in its control, so the claim knob is the only variable between the two.
XPORT=( GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
        GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1 GGML_GAUDI_STAGING_CG=1
        GGML_GAUDI_BATCH_WAIT=words GGML_GAUDI_CCB_AREA=host_shared
        GGML_GAUDI_CS_TIMEOUT_S=900 GGML_GAUDI_CLAIM_SCOPED_DRAIN=1 )
# nibble 5: every card-proven MME carrier emits it; unset is 4 (gaudi-scal-stream.cpp:824-833).
E_CLAIM=( "${XPORT[@]}" GGML_GAUDI_MME_MUL_MAT=1 GGML_GAUDI_MME_STATIC_OPCODE=sfg )
E_CLAIM_CG=( "${E_CLAIM[@]}" GGML_GAUDI_MME_CG=1 )
# h1334 A3: the f16 GEMM gate also requires GGML_GAUDI_WEIGHT_ON_DEVICE (strict_on: set, non-empty and not
# exactly "0"; off by default). The first A3 run did not set it, so no multi-token case was admitted.
E_CLAIM_GEMM=( "${E_CLAIM[@]}" GGML_GAUDI_WEIGHT_ON_DEVICE=1 )
# h1337 Item 1: the claim's MME dispatch rides the pass's scheduler program (one
# program, TPC list + MME list, no host wait between the cast and the MME). The
# ONLY variable against the a3/perff16 rows above is GGML_GAUDI_MME_IN_PASS=1.
# Do NOT add GGML_GAUDI_MME_STREAM_SUBMIT here: it binds compute0 a second time.
E_CLAIM_MERGE=( "${E_CLAIM[@]}" GGML_GAUDI_MME_IN_PASS=1 )
E_CLAIM_MERGE_GEMM=( "${E_CLAIM_MERGE[@]}" GGML_GAUDI_WEIGHT_ON_DEVICE=1 )
# h1337 Arm A: one op per pass (GGML_GAUDI_BATCH_CHUNKS=1). The merged pass holds
# a single pending MME dispatch; in a 16-op pass the other claims are refused and
# fall back to the TPC path, which would fill the log with refusals and make the
# per-run figure a mixture. Chunks=1 forces every claim to be merged.
E_CLAIM_MERGE_PERF=( "${E_CLAIM_MERGE_GEMM[@]}" GGML_GAUDI_BATCH_CHUNKS=1 )
# h1337 leg 4 step 2: the same arm with the TPC list end forced back to the
# padding-only end -- the end of the card-proven barrier-less mixed form. One
# variable against m1perf.
E_CLAIM_MERGE_PERF_PAD=( "${E_CLAIM_MERGE_PERF[@]}" GGML_GAUDI_SCAL_PASS_LIST_END=pad )
# h1337 arm 4: bf16 under the merged knob. One variable against m1a3
# (the f16 merged case arm): the MME dtype.
E_CLAIM_MERGE_BF16=( "${E_CLAIM_MERGE_GEMM[@]}" GGML_GAUDI_MME_DT=bf16 )
# h1337 diagnostic bisect: the a3 case set with the merged knob and the DIAG
# bitmask (1 no widen fence, 2 no cast->MME fence, 4 no per-op resets, 8 no
# per-op re-arms, 16 print dcore0 OBJ 0x401/0x400). The DIAG value comes from the
# harness env (run_device.sh --env GGML_GAUDI_MME_IN_PASS_DIAG=N), default 16.
E_CLAIM_MERGE_DIAG=( "${E_CLAIM_MERGE_GEMM[@]}" "GGML_GAUDI_MME_IN_PASS_DIAG=${GGML_GAUDI_MME_IN_PASS_DIAG:-16}" )
E_CLAIM_BF16=( "${E_CLAIM_GEMM[@]}" GGML_GAUDI_MME_DT=bf16 )
E_CTRL=( "${XPORT[@]}" )
E_FLAGLESS=( GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels )
# h1357 Item 3: the flipped default, flagless, with the seam lines on (the flip
# gates them behind GGML_GAUDI_CLAIM_TRACE). f1a3 / f1a4bf16 / fsuite are the
# flagless counterparts of m1a3 / m1a4bf16 / suite: none of the claim knobs and
# no XPORT set, so the prepared-pass cache stays ON. They need dev e6eaaed58b
# or later -- on a pre-flip build flagless means claim OFF.
E_FLAGLESS_TRACE=( "${E_FLAGLESS[@]}" GGML_GAUDI_CLAIM_TRACE=1 )
# h1334 breakdown (Item A7): the PROFILING build's CSV rows plus the scal pass's own buckets, on the ONE
# f16 case the breakdown is about. The L10 prepared-pass cache and the scal list cache stay at their
# defaults (ON): the profile has to show what the measured 299.74 / 293.89 us per op actually pays.
# The CSV path is fixed per arm (no duplicates in one env array: getenv returns the first match).
E_BD_TPC=( "${XPORT[@]}" GGML_GAUDI_SCAL_PASS_TIMING=1 GGML_GAUDI_LAUNCH_TIMING=1
           GGML_GAUDI_PROFILE=/mnt/run_logs/gaudi/h1334_bd_tpc.csv
           GGML_GAUDI_LPRE_SPLIT=/mnt/run_logs/gaudi/h1334_bd_tpc_lpre.csv )
E_BD_MME=( "${XPORT[@]}" GGML_GAUDI_MME_MUL_MAT=1 GGML_GAUDI_MME_STATIC_OPCODE=sfg
           GGML_GAUDI_WEIGHT_ON_DEVICE=1
           GGML_GAUDI_SCAL_PASS_TIMING=1 GGML_GAUDI_LAUNCH_TIMING=1
           GGML_GAUDI_PROFILE=/mnt/run_logs/gaudi/h1334_bd_mme.csv
           GGML_GAUDI_LPRE_SPLIT=/mnt/run_logs/gaudi/h1334_bd_mme_lpre.csv )
# h1334 device-wait sweeps (Item A8): the claim OFF and no profile CSV, so each arm is a rate plus the
# scal pass's own buckets. One variable per arm: the GEMV's partition count (GGML_GAUDI_DECODE_PARTS
# overrides the graph-size rule), the pass's chunk cap, or the K of the shape (the .cases file).
E_SW_BASE=( "${XPORT[@]}" GGML_GAUDI_SCAL_PASS_TIMING=1 GGML_GAUDI_LAUNCH_TIMING=1 )
E_SW_K8=(   "${E_SW_BASE[@]}" GGML_GAUDI_DECODE_PARTS=8 )
E_SW_K24=(  "${E_SW_BASE[@]}" GGML_GAUDI_DECODE_PARTS=24 )
E_SW_P4=(   "${E_SW_BASE[@]}" GGML_GAUDI_DECODE_PARTS=4 )
E_SW_P16=(  "${E_SW_BASE[@]}" GGML_GAUDI_DECODE_PARTS=16 )
E_SW_P24=(  "${E_SW_BASE[@]}" GGML_GAUDI_DECODE_PARTS=24 )
E_SW_C32=(  "${E_SW_BASE[@]}" GGML_GAUDI_BATCH_CHUNKS=32 )
E_SW_C64=(  "${E_SW_BASE[@]}" GGML_GAUDI_BATCH_CHUNKS=64 )
E_SW_C128=( "${E_SW_BASE[@]}" GGML_GAUDI_BATCH_CHUNKS=128 )
# Round 2: the DEFAULT route (no transport knob but the kernel path) against the h839 set above — the
# first TPC control inherited that set from the claim's arms — and the GEMV without its cast launch
# (GGML_GAUDI_WIDE_ACT=0: the upconvert body, the shipped A/B).
E_SW_FLAG=( GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_SCAL_PASS_TIMING=1 )
E_SW_FLAG24=( "${E_SW_FLAG[@]}" GGML_GAUDI_DECODE_PARTS=24 )
E_SW_FLAGX0=( "${E_SW_FLAG[@]}" GGML_GAUDI_WIDE_ACT=0 )
E_SW_X0=( "${E_SW_BASE[@]}" GGML_GAUDI_WIDE_ACT=0 )
# Round 3: where the per-op floor sits. The rows sweep (m at K=1024, plus K=64 and 256 at m=4096) asks
# whether it is row work or K work; one op per pass (GGML_GAUDI_BATCH_CHUNKS=1) gives the pass round trip.
E_SW_C1=( "${E_SW_FLAG[@]}" GGML_GAUDI_BATCH_CHUNKS=1 )
# Round 4: the row stride. Round 3 found the cost per row jumping about fourfold between K=256 and K=1024 and
# flat to K=4096; every K there is a power of two. These shapes sit just off them.
E_SW_ST=( "${E_SW_FLAG[@]}" )
# h1338 one-token f16 weight-size sweep: where the merged MME stops beating the TPC GEMV, judged on
# the SAME binary (rev 4c54ad2947). m1sweep is the merged MME (E_CLAIM_MERGE_PERF) plus the pass/launch
# timing knobs the merged logs have never carried. m1sweepc is the TPC control on that binary (XPORT +
# device weights + one op per pass, NO MME knob) -- the claim knob (GGML_GAUDI_MME_MUL_MAT) is the only
# variable against m1sweep. m1sweepc24 adds the TPC's faster 24-partition fan-out, so the gate beats the
# TPC's BEST case. Do NOT add GGML_GAUDI_MME_STREAM_SUBMIT (it binds compute0 twice).
E_M1SWEEP=( "${E_CLAIM_MERGE_PERF[@]}" GGML_GAUDI_SCAL_PASS_TIMING=1 GGML_GAUDI_LAUNCH_TIMING=1 )
E_M1SWEEPC=( "${XPORT[@]}" GGML_GAUDI_WEIGHT_ON_DEVICE=1 GGML_GAUDI_BATCH_CHUNKS=1
             GGML_GAUDI_SCAL_PASS_TIMING=1 GGML_GAUDI_LAUNCH_TIMING=1 )
E_M1SWEEPC24=( "${E_M1SWEEPC[@]}" GGML_GAUDI_DECODE_PARTS=24 )
# Every shape runs as a SEPARATE process (each process prints its own [scal-pass-timing] at exit; one
# --test-file process would emit a single aggregate line and lose per-shape attribution). "m:k" pairs,
# all type_a=f16,type_b=f32,n=1.
M1_SHAPES="4096:4096 4096:6144 4096:8192 4096:12288 4096:14336 2048:14336 8192:14336"
SHAPES=""
# h1338: the two per-submit trace lines (scal-stream "vendor compute0 submitted", scal-tpc-pass "submitted
# N launches") are behind GGML_GAUDI_SCAL_PASS_TRACE. tr0 is the default route with the knob UNSET: neither
# line may appear. tr1 sets the knob: both come back, with the launcher's own per-pass line. The knob is
# the only variable.
E_TR0=( "${E_FLAGLESS[@]}" )
E_TR1=( "${E_FLAGLESS[@]}" GGML_GAUDI_SCAL_PASS_TRACE=1 )

linebuf=""
command -v stdbuf >/dev/null 2>&1 && linebuf="stdbuf -oL"

ARM="${1:-}"
case "$ARM" in
    a0c)    ENVNAME=E_CTRL;       BUD=300;  ARGS=(test -b GAUDI0 -o MUL_MAT -p 'type_a=f16,type_b=f32,m=16,n=1') ;;
    a0)     ENVNAME=E_CLAIM;      BUD=300;  ARGS=(test -b GAUDI0 -o MUL_MAT -p 'type_a=f16,type_b=f32,m=16,n=1') ;;
    a0cg)   ENVNAME=E_CLAIM_CG;   BUD=300;  ARGS=(test -b GAUDI0 -o MUL_MAT -p 'type_a=f16,type_b=f32,m=16,n=1') ;;
    a3c)    ENVNAME=E_CTRL;       BUD=600;  ARGS=(test -b GAUDI0 -o MUL_MAT -p 'type_a=f16') ;;
    a3)     ENVNAME=E_CLAIM_GEMM;  BUD=600;  ARGS=(test -b GAUDI0 -o MUL_MAT -p 'type_a=f16') ;;
    # h1337 Item 1: claim ON + the merged-program knob ON. m1perf is the timing
    # arm (nothing compared) with ONE OP PER PASS so every claim merges; m1a3
    # compares every type_a=f16 case.
    m1perf) ENVNAME=E_CLAIM_MERGE_PERF; BUD=600; ARGS=(perf -b GAUDI0 -o 'MUL_MAT$' -p 'type_a=f16,type_b=f32,m=4096,n=1,k=14336') ;;
    m1perfpad) ENVNAME=E_CLAIM_MERGE_PERF_PAD; BUD=600; ARGS=(perf -b GAUDI0 -o 'MUL_MAT$' -p 'type_a=f16,type_b=f32,m=4096,n=1,k=14336') ;;
    # h1337 arm 4: every f16 perf case under the merged knob, one op per
    # pass -- a dispatch count past the old 16,384 ceiling.
    m1perff16) ENVNAME=E_CLAIM_MERGE_PERF; BUD=600; ARGS=(perf -b GAUDI0 -o 'MUL_MAT$' -p 'type_a=f16') ;;
    # h1357: the same one shape at the pass's NORMAL chunking (E_CLAIM_MERGE_GEMM
    # has no GGML_GAUDI_BATCH_CHUNKS), so every claimed op gets its own pass
    # through the claim's flushes instead of the chunk cap's. One variable
    # against m1perf.
    m1perfdef) ENVNAME=E_CLAIM_MERGE_GEMM; BUD=600; ARGS=(perf -b GAUDI0 -o 'MUL_MAT$' -p 'type_a=f16,type_b=f32,m=4096,n=1,k=14336') ;;
    # h1357: the six one-token shapes the 27B bf16 decode claims (its rdef BOUND
    # lines), one process per shape, at the pass's normal chunking and f16. The
    # LM head (248320 x 5120, 2.5 GB of weights) goes last. Asks whether the
    # card reset rdef took is shape-specific or needs the 27B's mixed graph.
    m1shapesdef) ENVNAME=E_CLAIM_MERGE_GEMM; BUD=900; SHAPES="5120:17408 12288:5120 5120:6144 17408:5120 10240:5120 248320:5120"; ARGS=() ;;
    m1a3)   ENVNAME=E_CLAIM_MERGE_GEMM; BUD=600; ARGS=(test -b GAUDI0 -o MUL_MAT -p 'type_a=f16') ;;
    # h1337 diagnostic bisect: the a3 case set + the DIAG bitmask (short budget
    # so a stalled arm ends quickly). Set the value with --env.
    m1a3d)  ENVNAME=E_CLAIM_MERGE_DIAG; BUD=180; ARGS=(test -b GAUDI0 -o MUL_MAT -p 'type_a=f16') ;;
    # h1337 arm 4: bf16 under the merged knob (the standalone a4bf16's case set).
    m1a4bf16) ENVNAME=E_CLAIM_MERGE_BF16; BUD=600; ARGS=(test -b GAUDI0 -o MUL_MAT -p 'type_a=bf16,type_b=f32') ;;
    a4bf16) ENVNAME=E_CLAIM_BF16; BUD=600;  ARGS=(test -b GAUDI0 -o MUL_MAT -p 'type_a=bf16,type_b=f32') ;;
    suite)  ENVNAME=E_FLAGLESS;   BUD=1800; ARGS=(test -b GAUDI0) ;;
    # h1357 Item 3: the flagless flipped default (dev e6eaaed58b or later).
    f1a3)     ENVNAME=E_FLAGLESS_TRACE; BUD=600;  ARGS=(test -b GAUDI0 -o MUL_MAT -p 'type_a=f16') ;;
    f1a4bf16) ENVNAME=E_FLAGLESS_TRACE; BUD=600;  ARGS=(test -b GAUDI0 -o MUL_MAT -p 'type_a=bf16,type_b=f32') ;;
    fsuite)   ENVNAME=E_FLAGLESS_TRACE; BUD=1800; ARGS=(test -b GAUDI0) ;;
    perff16c)  ENVNAME=E_CTRL;       BUD=600; ARGS=(perf -b GAUDI0 -o 'MUL_MAT$' -p 'type_a=f16') ;;
    perff16)   ENVNAME=E_CLAIM_GEMM;  BUD=600; ARGS=(perf -b GAUDI0 -o 'MUL_MAT$' -p 'type_a=f16') ;;
    perfbf16c) ENVNAME=E_CTRL;       BUD=600; ARGS=(perf -b GAUDI0 -o 'MUL_MAT$' -p 'type_a=bf16') ;;
    perfbf16)  ENVNAME=E_CLAIM_BF16;  BUD=600; ARGS=(perf -b GAUDI0 -o 'MUL_MAT$' -p 'type_a=bf16') ;;
    # Breakdown: the single f16 one-token case (m=4096, n=1, k=14336), so the claim arm stays far below
    # the 16,384-dispatch sync-object ceiling (852 ops x 4 graphs + 1 warm-up).
    bdtpc)  ENVNAME=E_BD_TPC; BUD=600; ARGS=(perf -b GAUDI0 -o 'MUL_MAT$' -p 'type_a=f16,type_b=f32,m=4096,n=1,k=14336') ;;
    bdmme)  ENVNAME=E_BD_MME; BUD=600; ARGS=(perf -b GAUDI0 -o 'MUL_MAT$' -p 'type_a=f16,type_b=f32,m=4096,n=1,k=14336') ;;
    # Device-wait sweeps, claim off. swktest is the .cases file's correctness gate (perf never compares
    # values); the other K arms time its five shapes at two partition counts.
    swktest) ENVNAME=E_SW_BASE; BUD=600; ARGS=(test -b GAUDI0 --test-file /mnt/build_gaudi/h1334_ksweep.cases) ;;
    swk8)   ENVNAME=E_SW_K8;   BUD=600; ARGS=(perf -b GAUDI0 --test-file /mnt/build_gaudi/h1334_ksweep.cases) ;;
    swk24)  ENVNAME=E_SW_K24;  BUD=600; ARGS=(perf -b GAUDI0 --test-file /mnt/build_gaudi/h1334_ksweep.cases) ;;
    swp4)   ENVNAME=E_SW_P4;   BUD=600; ARGS=(perf -b GAUDI0 -o 'MUL_MAT$' -p 'type_a=f16,type_b=f32,m=4096,n=1,k=14336') ;;
    swp16)  ENVNAME=E_SW_P16;  BUD=600; ARGS=(perf -b GAUDI0 -o 'MUL_MAT$' -p 'type_a=f16,type_b=f32,m=4096,n=1,k=14336') ;;
    swp24)  ENVNAME=E_SW_P24;  BUD=600; ARGS=(perf -b GAUDI0 -o 'MUL_MAT$' -p 'type_a=f16,type_b=f32,m=4096,n=1,k=14336') ;;
    swc32)  ENVNAME=E_SW_C32;  BUD=600; ARGS=(perf -b GAUDI0 -o 'MUL_MAT$' -p 'type_a=f16,type_b=f32,m=4096,n=1,k=14336') ;;
    swc64)  ENVNAME=E_SW_C64;  BUD=600; ARGS=(perf -b GAUDI0 -o 'MUL_MAT$' -p 'type_a=f16,type_b=f32,m=4096,n=1,k=14336') ;;
    swc128) ENVNAME=E_SW_C128; BUD=600; ARGS=(perf -b GAUDI0 -o 'MUL_MAT$' -p 'type_a=f16,type_b=f32,m=4096,n=1,k=14336') ;;
    # Round 2: the default route, and the GEMV without its cast launch.
    swx0test) ENVNAME=E_SW_X0;     BUD=600; ARGS=(test -b GAUDI0 --test-file /mnt/build_gaudi/h1334_ksweep.cases) ;;
    swflag)   ENVNAME=E_SW_FLAG;    BUD=600; ARGS=(perf -b GAUDI0 -o 'MUL_MAT$' -p 'type_a=f16,type_b=f32,m=4096,n=1,k=14336') ;;
    swflagk)  ENVNAME=E_SW_FLAG;    BUD=600; ARGS=(perf -b GAUDI0 --test-file /mnt/build_gaudi/h1334_ksweep.cases) ;;
    swflagk24) ENVNAME=E_SW_FLAG24; BUD=600; ARGS=(perf -b GAUDI0 --test-file /mnt/build_gaudi/h1334_ksweep.cases) ;;
    swx0)     ENVNAME=E_SW_X0;      BUD=600; ARGS=(perf -b GAUDI0 --test-file /mnt/build_gaudi/h1334_ksweep.cases) ;;
    swflagx0) ENVNAME=E_SW_FLAGX0;  BUD=600; ARGS=(perf -b GAUDI0 --test-file /mnt/build_gaudi/h1334_ksweep.cases) ;;
    # Round 3: the floor.
    swrowstest) ENVNAME=E_SW_FLAG;  BUD=600; ARGS=(test -b GAUDI0 --test-file /mnt/build_gaudi/h1334_rows.cases) ;;
    swrows)   ENVNAME=E_SW_FLAG;    BUD=600; ARGS=(perf -b GAUDI0 --test-file /mnt/build_gaudi/h1334_rows.cases) ;;
    swc1k)    ENVNAME=E_SW_C1;      BUD=600; ARGS=(perf -b GAUDI0 --test-file /mnt/build_gaudi/h1334_ksweep.cases) ;;
    swc1r)    ENVNAME=E_SW_C1;      BUD=600; ARGS=(perf -b GAUDI0 --test-file /mnt/build_gaudi/h1334_rows.cases) ;;
    # Round 4: the row stride.
    swstridetest) ENVNAME=E_SW_ST;  BUD=600; ARGS=(test -b GAUDI0 --test-file /mnt/build_gaudi/h1334_stride.cases) ;;
    swstride) ENVNAME=E_SW_ST;      BUD=600; ARGS=(perf -b GAUDI0 --test-file /mnt/build_gaudi/h1334_stride.cases) ;;
    # h1338 one-token f16 weight-size sweep: one process per shape in M1_SHAPES (see the loop below).
    m1sweep)    ENVNAME=E_M1SWEEP;    BUD=600; SHAPES="$M1_SHAPES"; ARGS=() ;;
    m1sweepc)   ENVNAME=E_M1SWEEPC;   BUD=600; SHAPES="$M1_SHAPES"; ARGS=() ;;
    m1sweepc24) ENVNAME=E_M1SWEEPC24; BUD=600; SHAPES="$M1_SHAPES"; ARGS=() ;;
    # h1338: every MUL_MAT perf case on the default route, trace off (tr0) and trace on (tr1).
    tr0) ENVNAME=E_TR0; BUD=600; ARGS=(perf -b GAUDI0 -o 'MUL_MAT$') ;;
    tr1) ENVNAME=E_TR1; BUD=600; ARGS=(perf -b GAUDI0 -o 'MUL_MAT$') ;;
    *) echo "usage: h1334_probe.sh <a0c|a0|a0cg|a3c|a3|m1perf|m1perfpad|m1perff16|m1perfdef|m1shapesdef|m1a3|m1a3d|m1a4bf16|a4bf16|suite|perff16c|perff16|perfbf16c|perfbf16|bdtpc|bdmme|swktest|swk8|swk24|swp4|swp16|swp24|swc32|swc64|swc128|swx0test|swflag|swflagk|swflagk24|swx0|swflagx0|swrowstest|swrows|swc1k|swc1r|swstridetest|swstride|m1sweep|m1sweepc|m1sweepc24|tr0|tr1>" >&2; exit 2 ;;
esac

case "$ARM" in
    f*) if ! grep -aq 'weight is not on a device buffer' ./libggml-gaudi.so 2>/dev/null; then
            echo "h1334: $ARM needs the flipped build (dev e6eaaed58b or later); this tree's" \
                 "libggml-gaudi.so carries no flip marker. Refusing." >&2
            exit 3
        fi ;;
esac

log="$OUT/h1334_${ARM}.${REV}.log"
declare -n ENVAR="$ENVNAME"   # the arm's environment array, by name
{
    echo "=== h1334 $ARM @ rev=$REV $(date -u +%FT%TZ) budget=${BUD}s ==="
    echo "env-array: $ENVNAME"
    echo "env: ${ENVAR[*]}"
    if [ -n "$SHAPES" ]; then
        echo "shapes (one process each): $SHAPES"
        echo "cmd: $BIN perf -b GAUDI0 --test-file <generated one-case .cases> (one process per shape)"
    else
        echo "cmd: $BIN ${ARGS[*]}"
    fi
} >"$log" 2>&1

if [ -n "$SHAPES" ]; then
    # h1338: one process per shape. A separate process gives each shape its own [scal-pass-timing] line
    # at exit (attributable) and a fresh claim sync object (well under the 16,384-dispatch ceiling).
    # The built-in perf case list has only (m=4096,k=4096) and (m=4096,k=14336), so every shape is
    # written as a one-line --test-file case. timeout 100 bounds each shape so the 600 s arm budget
    # cannot be exhausted by one wedged shape.
    (
        cdir="$OUT/h1338_cases"; mkdir -p "$cdir" || exit 1
        for pair in $SHAPES; do
            m=${pair%%:*}; k=${pair##*:}
            cf="$cdir/m${m}_k${k}.cases"
            # test-backend-ops --test-file line: op=28 (MUL_MAT), out type=0 (f32), out ne=[m,1,1,1],
            # 0 op_params, 2 sources -- src0 f16[k,m,1,1] (weights A), src1 f32[k,1,1,1] (act B) -- name.
            echo "28 0 ${m} 1 1 1 0 2 1 ${k} ${m} 1 1 0 0 0 0 0 ${k} 1 1 1 0 0 0 0 m${m}_k${k}" > "$cf"
            echo "=== shape m=${m} n=1 k=${k} start=$(date -u +%FT%TZ) casefile=$cf ==="
            timeout 100 env "${ENVAR[@]}" "$BIN" perf -b GAUDI0 --test-file "$cf" </dev/null
            echo "=== shape m=${m} n=1 k=${k} exit=$? end=$(date -u +%FT%TZ) ==="
        done
    ) >>"$log" 2>&1 &
    pid=$!
else
    $linebuf env "${ENVAR[@]}" "$BIN" "${ARGS[@]}" </dev/null >>"$log" 2>&1 &
    pid=$!
fi
( sleep "$BUD"; kill -9 "$pid" 2>/dev/null ) & wd=$!
t0=$(date +%s)
wait "$pid"; rc=$?
kill "$wd" 2>/dev/null
wall=$(( $(date +%s) - t0 ))

{
    echo "---- h1334 $ARM summary rev=$REV rc=$rc wall=${wall}s ----"
    echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
    echo "  pass default line: $(grep -ac "$PASSLINE" "$log")"
    echo "  seam: BOUND=$(grep -ac 'mme-mulmat seam BOUND' "$log")" \
         "DISPATCHED=$(grep -ac 'mme-mulmat seam DISPATCHED' "$log")" \
         "RETIRED=$(grep -ac 'mme-mulmat seam RETIRED' "$log")" \
         "ENGAGED=$(grep -ac 'mme-mulmat seam ENGAGED' "$log")" \
         "QUEUED_IN_PASS=$(grep -ac 'mme-mulmat seam QUEUED-IN-PASS' "$log")" \
         "STALL=$(grep -ac 'mme-mulmat seam STALL' "$log")"
    # h1337: the launcher's own stall signature. STALL= above counts only the seam's
    # line; a merged pass that never publishes its words shows up here instead (a
    # mailbox/word wait that times out, then the widen launch that failed).
    echo "  launcher stall: not_reached=$(grep -ac 'not reached' "$log")" \
         "widen_failed=$(grep -ac 'device C widen failed' "$log")" \
         "word_stuck=$(grep -ac 'batch: word STUCK' "$log")"
    # Count case lines in the run body only: the harness re-lists every failing signature under
    # "Failing tests:", and a sentinel mismatch prints BEFORE the case name on the line, so the count
    # must not be anchored to a line that starts with the op name (the first A3 run's FAIL=0 was wrong).
    body=$(awk '/^Failing tests:/{exit} {print}' "$log")
    echo "  cases: OK=$(printf '%s\n' "$body" | grep -acE '(MUL_MAT|MUL_MAT_ID)\(.*\): .*OK')" \
         "FAIL=$(printf '%s\n' "$body" | grep -acE '(MUL_MAT|MUL_MAT_ID)\(.*\): .*FAIL')" \
         "sentinel_mismatch=$(printf '%s\n' "$body" | grep -ac 'sentinel mismatch')" \
         "not_supported=$(printf '%s\n' "$body" | grep -ac 'not supported')"
    grep -aE 'Backend [A-Z0-9]+: (OK|FAIL)|tests passed|backends passed' "$log" | sort -u | sed 's/^/    verdict: /'
    printf '%s\n' "$body" | grep -aE 'sentinel mismatch|compare failed' | head -6 | cut -c1-200 | sed 's/^/    /'
    # perf mode: one line per case, "<n> runs - <us> us/run - <flops>"; a case the backend does not
    # claim prints "not supported" and is not timed.
    if printf '%s\n' "$body" | grep -aqE 'runs - .* us/run'; then
        echo "  perf lines:"
        printf '%s\n' "$body" | grep -aE 'runs - .* us/run' | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-220 | sed 's/^/    /'
    fi
    # breakdown arms: the pass's own buckets and the claim's two waits, from the run body
    case "$ARM" in
        bdtpc|bdmme)
            echo "  scal-pass-timing: $(printf '%s\n' "$body" | grep -am1 '^\[scal-pass-timing\]' || echo '(none)')"
            printf '%s\n' "$body" | grep -a '^\[h840-scoped\]' | sed -E 's/.*\(([0-9]+) us\).*/\1/' \
                | awk '{s+=$1; n++; if ($1>m) m=$1} END {if (n) printf "    h840-scoped cast drain: n=%d mean=%.1f us max=%d us\n", n, s/n, m; else print "    h840-scoped cast drain: (none)"}'
            printf '%s\n' "$body" | grep -a 'seam RETIRED' | sed -E 's/.*wall=([0-9]+) us.*/\1/' \
                | awk '{s+=$1; n++; if ($1>m) m=$1} END {if (n) printf "    seam RETIRED wall (MME dispatch to SOB): n=%d mean=%.1f us max=%d us\n", n, s/n, m; else print "    seam RETIRED wall: (none)"}'
            _csv="/mnt/run_logs/gaudi/h1334_bd_${ARM#bd}.csv"
            echo "  csv: $(wc -l < "$_csv" 2>/dev/null || echo 0) rows, $(stat -c %s "$_csv" 2>/dev/null || echo 0) B -> $_csv"
            ;;
        sw*)
            echo "  scal-pass-timing: $(printf '%s\n' "$body" | grep -am1 '^\[scal-pass-timing\]' || echo '(none)')"
            echo "  pass composition (count x launches/programs/B/lists/staged):"
            _comp=$(printf '%s\n' "$body" | grep -a 'scal-tpc-pass: submitted' \
                | sed -E 's/.*submitted ([0-9]+) launches in ([0-9]+) program\(s\), ([0-9]+) B total, lists ([0-9]+) B.*staged=([0-9]+) B.*/\1 launches \2 programs \3 B lists \4 B staged \5 B/' \
                | sort | uniq -c | sort -rn | head -6)
            if [ -n "$_comp" ]; then printf '%s\n' "$_comp" | sed 's/^/    /'
            else echo "    (none: the submit line is behind GGML_GAUDI_SCAL_PASS_TRACE since h1338)"; fi
            echo "  launcher build: $(printf '%s\n' "$body" | grep -am1 '^\[gaudi-timing\] build' || echo '(none)')"
            echo "  launcher wait:  $(printf '%s\n' "$body" | grep -am1 '^\[gaudi-timing\] wait' || echo '(none)')"
            ;;
        m1sweep*)
            # h1338: one [scal-pass-timing] per shape process -- print every one, plus every launcher
            # build/wait line, so device wait and host build/submit are separable per shape.
            echo "  scal-pass-timing (one per shape process):"
            printf '%s\n' "$body" | grep -a '^\[scal-pass-timing\]' | sed 's/^/    /' || true
            echo "  launcher build lines:"
            printf '%s\n' "$body" | grep -a '^\[gaudi-timing\] build' | sed 's/^/    /' || true
            echo "  launcher wait lines:"
            printf '%s\n' "$body" | grep -a '^\[gaudi-timing\] wait' | sed 's/^/    /' || true
            ;;
        tr*)
            # h1338: the gate on the two per-submit trace lines. tr0 must show 0 and 0; tr1 must show both.
            echo "  vendor-submitted lines: $(grep -ac 'scal-stream: vendor compute0 submitted' "$log")"
            echo "  pass-submitted lines:   $(grep -ac 'scal-tpc-pass: submitted' "$log")"
            echo "  launcher pass lines:    $(grep -ac '\[gaudi-scal-pass\] pass=' "$log")"
            echo "  log bytes: $(stat -c %s "$log" 2>/dev/null || echo 0)"
            ;;
    esac
    grep -aE 'mme-mulmat seam (STALL|RETIRED|DISPATCHED|ENGAGED)' "$log" | tail -6 | cut -c1-200 | sed 's/^/    /'
    grep -aE '^\s+(MUL_MAT|MUL_MAT_ID)\(.*\): .*FAIL' "$log" | head -10 | cut -c1-200 | sed 's/^/    FAIL /'
    echo "  mid-run fault lines: $(head -n -40 "$log" 2>/dev/null | grep -aEc "$FAULT_RE" || true)"
    echo "  reset/busy lines: $(grep -acE "$RESET_RE" "$log")"
    grep -aE "$RESET_RE" "$log" | sort | uniq -c | head -6 | sed 's/^/    /'
    if command -v journalctl >/dev/null 2>&1; then
        echo "  kernel journal (last 15 lines):"
        journalctl -k -n 15 --no-pager 2>/dev/null | sed 's/^/    /'
    fi
    echo "  last 6 lines:"
    tail -6 "$log" | cut -c1-200 | sed 's/^/    /'
} | tee -a "$log"
echo "  log=$log"
exit 0
