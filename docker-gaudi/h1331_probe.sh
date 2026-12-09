#!/bin/bash
# h1331 -- the scal-pass ablation ladder as an IN-CONTAINER runner. ONE arm per
# invocation. Every sweep arm runs an ADAPTIVE BURST SWEEP over K = 4, 16, 32,
# 64, 200 of the h1325 price rung (`gaudi-bringup h1325_price`). This replaces
# the print-only h1331_ablation.sh, which produced no usable numbers for two
# measured reasons:
#
#  1. THE BURST. The old ladder ran every arm at GAUDI_H1325_BURST=1. One
#     sample was one pass, so the wait was a single sync-object poll with a
#     ~61.8 us floor and all nine scal arms read 63.7-64.4 us whether they held
#     1, 2 or 8 dependent kernels -- everything sat inside the poll's shadow.
#     The rung's burst submits K passes back to back, waits ONCE and divides
#     the sample by K, so the poll floor is paid once per K passes and the
#     per-pass figure is the slope against K.
#  2. THE LOG NAME. The old ladder put each arm's whole recipe in the `--`
#     command, and run_device.sh derives its log file name from that command
#     (`_cmd_log_name=$(printf '%s' "$_cmd" | tr ' /' '__')`, run_device.sh:336).
#     The `legacy` arms' env prefix was 344 characters, the derived name
#     exceeded the 255-byte file-name limit, the log redirection failed, the
#     rung never started, and the ladder stopped there. This runner puts only a
#     short command in `--` and writes its own per-K logs under $OUT.
#
# PASS 2 (this pass). The first 16 arms ran: the scal price is ~2.0 us per pass
# and ~2.2 us per dependent trivial kernel on one engine, in one list or
# several; legacy is ~3.4 us either way, and parallel engines are free under
# legacy. Still unmeasured: a scal launch with SEVERAL ENGINES PER LIST and
# SEVERAL LISTS -- the shape the real model submits (four lists per launch, up
# to 17 engines in the op lists). The new arms:
#   notail_r1_e<E>   ROUNDS=1, ENGINES=E, CHUNKS=1: ONE list of E parallel
#                    descriptors (the price of an engine inside one list);
#                    E in 2, 4, 8, 17, 24.
#   notail_r4_e<E>   ROUNDS=4, ENGINES=E, CHUNKS=1: FOUR lists of E descriptors
#                    each (the real launch's shape); E in 1, 2, 4, 8, 17, 24.
#   legacy_r4_e<E>   the same 4 x E kernels in ONE legacy command stream;
#                    E in 1, 8, 24.
# The rung's notail path groups chunks into lists with the builder's rule "a
# repeated engine starts the next list" (gaudi-scal-tpc-pass.cpp:190-208), so
# ROUNDS=4 makes four consecutive lists. The notail path is NOT data-chained
# (op i reads `a`, not op i-1's output), so those four lists are sequential,
# not a dependency chain. The legacy parallel arm's chunk array is round-major
# (r, then c, then e), its n_ops is R*E*C, and it submits every chunk with ONE
# submit_at_group, so ROUNDS IS HONOURED (one command stream, 4xE kernels; its
# [H1325 CFG] prints rounds=4). Then the arms of the previous list that did not
# run: legacy_e24_c1, legacy_e24_c7, legacy_chain_a/_b at D=2/4/8,
# notail_launch, notail_dispatch, base, base_launch, base_dispatch.
#
# PASS 3 (cold arms). The rung's h1325 sync-object completion read costs ~60 us,
# which is the floor on every K=1 sample; a launch is 8-12 us. The six cold
# arms give the rung a host-page completion signal instead (the launcher's
# MAILBOX_HOST mechanism): the protocol's closer writes the pass sequence into
# a host-mapped page and the rung polls it with a plain volatile load. Each
# cold arm is run TWICE per invocation:
#   isolated   GAUDI_H1325_BURST=1, REPS=200 WARMUP=5, log <arm>_k1.log
#   warm       the adaptive sweep below,                log <arm>_k<K>.log
# cold_scal_*   the base shape (op lists + protocol chunk) as scal programs
# cold_legacy_* the SAME chunk list as ONE legacy command stream
# xprog         two queued scal programs (A: 8 dependent ops + protocol on
#               engine 0; B: 1 op + protocol on engine 1) with no wait between
#               them; A's signal writes 1 and B's 2 into the same host page
#               word. Isolated only; the runner echoes its [H1325 XPROG] line.
# xprog_launch / xprog_dispatch  the same shape with the builder's launch /
#               dispatch bracket on BOTH programs (the [H1325 BRACKET] line).
# mpair_e<E>    E engines, each with a kernel then a second that reads the
#               first's output, in ONE hand-built static list (2E descriptors;
#               E=17 needs 34 > the emitter's 30 and is refused by name).
# mpair_split_e<E>  the same 2E kernels as two builder lists (first kernels,
#               then second kernels + protocol), two staged/read-back areas.
# cold_scal_r3_e17 / cold_legacy_r3_e17  the generic cold_scal/cold_legacy arm
#               at ROUNDS=3 ENGINES=17 CHUNKS=1 plus the protocol chunk.
# The summary line is
#   [H1331 SUMMARY] arm=<arm> isolated=<us> p10=<us> p90=<us> | \
#       warm: k4=<us> k16=<us> k32=<us> k64=<us> k200=<us> ok=<0|1>
# where the isolated value is the K=1 pass_us med (a real one-pass sample) and
# a skipped warm K prints `-`.
#
# HOST-SIDE ONE-LINER (copy this script into build_gaudi/ first; run_device.sh
# syncs build_gaudi/ and only three files out of docker-gaudi/):
#   cp docker-gaudi/h1331_probe.sh build_gaudi/
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi -- \
#       env H1331_OUT=/mnt/run_logs/gaudi/h1331_759adaa3e1 \
#           GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
#           timeout 1800 ./h1331_probe.sh <arm>
# The `--` command is 146 characters for the longest arm name in the whole
# ladder (`legacy_chain_a_d8`; 142 for this pass's longest, `notail_r4_e24`).
# run_device.sh's `tr ' /' '__'` preserves the length, and the appended
# `.<build_rev>.log` is 15 more (a 10-char rev) -> 161 / 157 bytes, far below
# the 255-byte limit.
#
# ARMS, in this pass's order (ONE arm per invocation):
#   notail_r1_e2  notail_r1_e4  notail_r1_e8  notail_r1_e17  notail_r1_e24
#   notail_r4_e1  notail_r4_e2  notail_r4_e4  notail_r4_e8  notail_r4_e17
#   notail_r4_e24
#   legacy_r4_e1  legacy_r4_e8  legacy_r4_e24
#   legacy_e24_c1  legacy_e24_c7
#   legacy_chain_a_d2  legacy_chain_a_d4  legacy_chain_a_d8
#   legacy_chain_b_d2  legacy_chain_b_d4  legacy_chain_b_d8
#   notail_launch  notail_dispatch
#   base  base_launch  base_dispatch
# base/base_launch/base_dispatch carry the protocol chunk, so the rung refuses
# a burst > 1: they run at K = 1 only and the summary prints k1=.
# The 16 arms already measured in pass 1 (floor, notail, oneeng_* and sep_* at
# D=2/4/8, legacy_e{1,2,4,8}_c{1,7}) are still accepted by name but are not
# part of this pass's order.
#
# THE ADAPTIVE SWEEP (every arm except the K=1 ones). For each K in
#   K = 4 16 32 64 200, in order:
#   warm = 3 for K <= 16, else 2;
#   REPS = the largest value in 3..20 with (warm + REPS) x n_ops x K <= 16000;
#   if no such value exists, SKIP the K (one [H1331 SKIP] line names the K and
#          the bound; the K is not run).
# The bound is the rung's: it checks total_reps = warm + reps (gaudi-bringup.cpp
# :34754,34774). Its 30000-headroom check runs first and a process's SO starts
# at 0, so anything over 16000 here would be a refused run -- the sweep never
# hands the rung such a K (this is what stopped pass 1 at legacy_e8_c7 K=200).
# n_ops per arm: floor / notail / notail_launch / notail_dispatch / base* = 1;
# oneeng / sep / legacy_chain_* = D; notail_r<R>_e<E> and legacy_r4_e<E> =
# R x E x 1; legacy_e<E>_c<C> = E x C (rounds stays 1 there).
# An arm is ok=1 only if at least three Ks RAN and every one exited 0 with a
# clean output check. The K=1 arms cannot sweep and are judged on their single
# K.
#
# OUTPUT: one summary line per arm. A skipped K prints `-` (never a number), and
# the `ran=` list names the Ks the arm actually holds, so a shifted column
# cannot fool a reader:
#   [H1331 SUMMARY] arm=<arm> k4=<us> k16=<us> k32=<us> k64=<us> k200=<us> \
#       ran=<K,K,...> slope_<lo>_<hi>=<us> ok=<0|1>
# `pass_us med` is the rung's [H1325 PRICE] line's `pass_us med` (already
# divided by the burst); a K that ran but produced no timed samples prints -1.
# The slope is value(lo) - value(hi) for the two largest Ks that RAN (how much
# of the poll floor still contributes at the lower K), labelled with those Ks;
# it is `na` when fewer than two Ks ran. K=1 arms print
#   [H1331 SUMMARY] arm=<arm> k1=<us> ran=1 slope=na ok=<0|1>
#
# ENVIRONMENT PER ARM (set here, never inherited):
#   every arm   GGML_GAUDI_TPC_LAUNCH_FORM and GGML_GAUDI_SCAL_PASS_BARRIERS
#               unset. The rung refuses a non-vendor launch form, and it builds
#               through the PURE scal_tpc_pass_build, which resolves the bracket
#               from scal_pass_opts (the GGML_GAUDI_SCAL_PASS_BARRIERS override
#               lives in scal_tpc_pass_submit, which the rung never calls), so
#               notail_launch / notail_dispatch set opts.bracket directly.
#   legacy*     GAUDI_SUBMIT=legacy; GGML_GAUDI_SCAL_OPERANDS, _SCAL_COPY and
#               _SCAL_PASS unset (a legacy CS never retires under scal_init, B1)
#   scal arms   GAUDI_SUBMIT unset
#   per K       GAUDI_H1325_ARM / _BURST / _REPS / _WARMUP and the arm's
#               _DESC (oneeng, sep, legacy_chain_*) or _ROUNDS/_ENGINES/_CHUNKS
#               (every notail and legacy shape)
# Output directory: H1331_OUT (default /mnt/run_logs/gaudi/h1331, under the
# mounted run_logs root, so run_device.sh fetches the per-K logs too).
#
# FAILURE PATHS (each a distinct message; the sweep continues so the remaining
# Ks are still evidence, the arm summary prints ok=0 and the script exits 3):
#   unknown arm          `[H1331 FAIL] unknown arm '<a>' ...` (exit 2)
#   non-zero K           `[H1331 FAIL] arm=<a> k=<K> gaudi-bringup exited rc=<n> ...`
#   failed output check  `[H1331 FAIL] arm=<a> k=<K> output check failed: <[H1325 OUT] line>`
#   missing log          `[H1331 FAIL] arm=<a> k=<K> missing log <path>`
# A per-process hang is a non-zero K via `timeout` (exit 124). A skipped K is
# not a failure by itself, but an arm with fewer than three ran Ks is ok=0.
#
# Test seams: H1331_TREE (default /mnt/build_gaudi), H1331_OUT,
# H1331_K_TIMEOUT (per-K process bound, default 600 s).
set -u

PFX=h1331
TREE="${H1331_TREE:-/mnt/build_gaudi}"
OUT="${H1331_OUT:-/mnt/run_logs/gaudi/h1331}"
K_TIMEOUT="${H1331_K_TIMEOUT:-600}"
BIN=./gaudi-bringup
RUNG=h1325_price
SWEEP_KS='4 16 32 64 200'
MIN_REPS=3
MAX_REPS=20
SO_BOUND=16000
# h1331 pass 3: the cold arms. Each is run TWICE per invocation: once at
# GAUDI_H1325_BURST=1 with this fixed (large) sample count, which the new
# host-page completion wait makes cheap enough to resolve a single isolated
# launch, and once through the adaptive warm sweep for comparison.
ISOLATED_REPS=200
ISOLATED_WARM=5
# This pass, in the required order.
PASS_ARMS=(
    notail_r1_e2 notail_r1_e4 notail_r1_e8 notail_r1_e17 notail_r1_e24
    notail_r4_e1 notail_r4_e2 notail_r4_e4 notail_r4_e8 notail_r4_e17 notail_r4_e24
    legacy_r4_e1 legacy_r4_e8 legacy_r4_e24
    legacy_e24_c1 legacy_e24_c7
    legacy_chain_a_d2 legacy_chain_a_d4 legacy_chain_a_d8
    legacy_chain_b_d2 legacy_chain_b_d4 legacy_chain_b_d8
    notail_launch notail_dispatch
    base base_launch base_dispatch
    cold_scal_r1 cold_scal_r4_e1 cold_scal_r4_e17
    cold_legacy_r1 cold_legacy_r4_e1 cold_legacy_r4_e17
    cold_scal_r3_e17 cold_legacy_r3_e17
    xprog xprog_launch xprog_dispatch
    mpair_e2 mpair_e4 mpair_e17
    mpair_split_e2 mpair_split_e4 mpair_split_e17
)
# Pass 1 arms, already measured; still accepted by name, not in this order.
EARLIER_ARMS=(
    floor notail
    oneeng_d2 oneeng_d4 oneeng_d8
    sep_d2 sep_d4 sep_d8
    legacy_e1_c1 legacy_e1_c7
    legacy_e2_c1 legacy_e2_c7
    legacy_e4_c1 legacy_e4_c7
    legacy_e8_c1 legacy_e8_c7
)

TREE_ABS=''
REV=''
# Arm spec globals, filled by arm_spec:
R_RUNG=''
R_DESC=0
R_ROUNDS=0
R_ENG=0
R_CHUNKS=0
R_LEGACY=0
R_NOPS=0
R_KIND=''
# Per-K result globals, filled by run_one:
RK_MED=-1
RK_P10=-1
RK_P90=-1
RK_OK=0
# Non-zero selects a fixed warm/reps instead of the adaptive rule (the cold
# arms' isolated K=1 run: 200 samples, warmup 5).
R_FIXED_REPS=0
R_FIXED_WARM=0

usage() {
    sed -n '2,/^set -u/p' "$0" | sed -n 's/^# \{0,1\}//p'
    echo
    echo "usage: $0 <arm>   (ONE arm per invocation)"
    echo "this pass, in order: ${PASS_ARMS[*]}"
    echo "already measured, still accepted: ${EARLIER_ARMS[*]}"
}

die() { echo "$PFX: $*" >&2; exit 2; }
say() { echo "$@"; }
md5of() { md5sum "$1" 2>/dev/null | awk '{print $1}'; }

# <arm> -> R_RUNG R_DESC R_ROUNDS R_ENG R_CHUNKS R_LEGACY R_NOPS R_KIND
# n_ops mirrors the rung's own n_ops64: oneeng/sep/legacy_chain use D, every
# other shape uses R*E*C (floor/notail/base default to 1*1*1).
arm_spec() {
    R_RUNG=''; R_DESC=0; R_ROUNDS=0; R_ENG=0; R_CHUNKS=0; R_LEGACY=0; R_NOPS=0; R_KIND=sweep
    case "$1" in
        # ---- this pass: multi-engine / multi-list scal and legacy shapes ----
        notail_r1_e2)        R_RUNG=notail; R_ROUNDS=1; R_ENG=2;  R_CHUNKS=1 ;;
        notail_r1_e4)        R_RUNG=notail; R_ROUNDS=1; R_ENG=4;  R_CHUNKS=1 ;;
        notail_r1_e8)        R_RUNG=notail; R_ROUNDS=1; R_ENG=8;  R_CHUNKS=1 ;;
        notail_r1_e17)       R_RUNG=notail; R_ROUNDS=1; R_ENG=17; R_CHUNKS=1 ;;
        notail_r1_e24)       R_RUNG=notail; R_ROUNDS=1; R_ENG=24; R_CHUNKS=1 ;;
        notail_r4_e1)        R_RUNG=notail; R_ROUNDS=4; R_ENG=1;  R_CHUNKS=1 ;;
        notail_r4_e2)        R_RUNG=notail; R_ROUNDS=4; R_ENG=2;  R_CHUNKS=1 ;;
        notail_r4_e4)        R_RUNG=notail; R_ROUNDS=4; R_ENG=4;  R_CHUNKS=1 ;;
        notail_r4_e8)        R_RUNG=notail; R_ROUNDS=4; R_ENG=8;  R_CHUNKS=1 ;;
        notail_r4_e17)       R_RUNG=notail; R_ROUNDS=4; R_ENG=17; R_CHUNKS=1 ;;
        notail_r4_e24)       R_RUNG=notail; R_ROUNDS=4; R_ENG=24; R_CHUNKS=1 ;;
        legacy_r4_e1)        R_RUNG=legacy; R_ROUNDS=4; R_ENG=1;  R_CHUNKS=1; R_LEGACY=1 ;;
        legacy_r4_e8)        R_RUNG=legacy; R_ROUNDS=4; R_ENG=8;  R_CHUNKS=1; R_LEGACY=1 ;;
        legacy_r4_e24)       R_RUNG=legacy; R_ROUNDS=4; R_ENG=24; R_CHUNKS=1; R_LEGACY=1 ;;
        # ---- pass-1 arms that did not run ----
        legacy_e24_c1)       R_RUNG=legacy; R_ROUNDS=1; R_ENG=24; R_CHUNKS=1; R_LEGACY=1 ;;
        legacy_e24_c7)       R_RUNG=legacy; R_ROUNDS=1; R_ENG=24; R_CHUNKS=7; R_LEGACY=1 ;;
        legacy_chain_a_d2|legacy_chain_a_d4|legacy_chain_a_d8)
                             R_RUNG=legacy_chain_a; R_DESC=${1#legacy_chain_a_d}; R_LEGACY=1 ;;
        legacy_chain_b_d2|legacy_chain_b_d4|legacy_chain_b_d8)
                             R_RUNG=legacy_chain_b; R_DESC=${1#legacy_chain_b_d}; R_LEGACY=1 ;;
        notail_launch)       R_RUNG=notail_launch ;;
        notail_dispatch)     R_RUNG=notail_dispatch ;;
        # ---- pass 3: the isolated-launch arms (host-page completion wait) ----
        # The name fixes the shape in the rung; n_ops includes the protocol
        # chunk's +1 increment so the REPS bound here matches the rung's.
        cold_scal_r1)        R_RUNG=cold_scal_r1;    R_ROUNDS=1; R_ENG=1;  R_CHUNKS=1; R_KIND=cold ;;
        cold_scal_r4_e1)     R_RUNG=cold_scal_r4_e1; R_ROUNDS=4; R_ENG=1;  R_CHUNKS=1; R_KIND=cold ;;
        cold_scal_r4_e17)    R_RUNG=cold_scal_r4_e17;R_ROUNDS=4; R_ENG=17; R_CHUNKS=1; R_KIND=cold ;;
        cold_legacy_r1)      R_RUNG=cold_legacy_r1;    R_ROUNDS=1; R_ENG=1;  R_CHUNKS=1; R_KIND=cold; R_LEGACY=1 ;;
        cold_legacy_r4_e1)   R_RUNG=cold_legacy_r4_e1; R_ROUNDS=4; R_ENG=1;  R_CHUNKS=1; R_KIND=cold; R_LEGACY=1 ;;
        cold_legacy_r4_e17)  R_RUNG=cold_legacy_r4_e17;R_ROUNDS=4; R_ENG=17; R_CHUNKS=1; R_KIND=cold; R_LEGACY=1 ;;
        # The generic cold names take ROUNDS/ENGINES/CHUNKS from the knobs; the
        # rung's cold_scal/cold_legacy arms read them (the fixed cold_* names
        # still fix their shape by name). r3 x 17 is the production launch's
        # round/engine shape with trivial kernels.
        cold_scal_r3_e17)    R_RUNG=cold_scal;   R_ROUNDS=3; R_ENG=17; R_CHUNKS=1; R_KIND=cold ;;
        cold_legacy_r3_e17)  R_RUNG=cold_legacy; R_ROUNDS=3; R_ENG=17; R_CHUNKS=1; R_KIND=cold; R_LEGACY=1 ;;
        # ---- xprog: two queued scal programs, isolated only ------------------
        xprog)               R_RUNG=xprog; R_KIND=xprog ;;
        xprog_launch)        R_RUNG=xprog_launch; R_KIND=xprog ;;
        xprog_dispatch)      R_RUNG=xprog_dispatch; R_KIND=xprog ;;
        # ---- mpair: E engines, a kernel then a second that reads its output --
        # mpair = ONE hand-built static list (2E descriptors); mpair_split =
        # the same kernels as two builder lists. Both host-page, isolated plus
        # the warm sweep; n_ops = 2E + the protocol signal.
        mpair_e2)            R_RUNG=mpair_e2; R_KIND=cold ;;
        mpair_e4)            R_RUNG=mpair_e4; R_KIND=cold ;;
        mpair_e17)           R_RUNG=mpair_e17; R_KIND=cold ;;
        mpair_split_e2)      R_RUNG=mpair_split_e2; R_KIND=cold ;;
        mpair_split_e4)      R_RUNG=mpair_split_e4; R_KIND=cold ;;
        mpair_split_e17)     R_RUNG=mpair_split_e17; R_KIND=cold ;;
        base)                R_RUNG=base;          R_KIND=k1 ;;
        base_launch)         R_RUNG=base_launch;   R_KIND=k1 ;;
        base_dispatch)       R_RUNG=base_dispatch; R_KIND=k1 ;;
        # ---- pass-1 arms, already measured (accepted, not in this order) ----
        floor)               R_RUNG=floor ;;
        notail)              R_RUNG=notail ;;
        oneeng_d2|oneeng_d4|oneeng_d8)
                             R_RUNG=oneeng; R_DESC=${1#oneeng_d} ;;
        sep_d2|sep_d4|sep_d8)
                             R_RUNG=sep; R_DESC=${1#sep_d} ;;
        legacy_e1_c1)        R_RUNG=legacy; R_ROUNDS=1; R_ENG=1;  R_CHUNKS=1; R_LEGACY=1 ;;
        legacy_e1_c7)        R_RUNG=legacy; R_ROUNDS=1; R_ENG=1;  R_CHUNKS=7; R_LEGACY=1 ;;
        legacy_e2_c1)        R_RUNG=legacy; R_ROUNDS=1; R_ENG=2;  R_CHUNKS=1; R_LEGACY=1 ;;
        legacy_e2_c7)        R_RUNG=legacy; R_ROUNDS=1; R_ENG=2;  R_CHUNKS=7; R_LEGACY=1 ;;
        legacy_e4_c1)        R_RUNG=legacy; R_ROUNDS=1; R_ENG=4;  R_CHUNKS=1; R_LEGACY=1 ;;
        legacy_e4_c7)        R_RUNG=legacy; R_ROUNDS=1; R_ENG=4;  R_CHUNKS=7; R_LEGACY=1 ;;
        legacy_e8_c1)        R_RUNG=legacy; R_ROUNDS=1; R_ENG=8;  R_CHUNKS=1; R_LEGACY=1 ;;
        legacy_e8_c7)        R_RUNG=legacy; R_ROUNDS=1; R_ENG=8;  R_CHUNKS=7; R_LEGACY=1 ;;
        *) return 1 ;;
    esac
    [ "$R_ROUNDS" -eq 0 ] && R_ROUNDS=1
    [ "$R_ENG" -eq 0 ]    && R_ENG=1
    [ "$R_CHUNKS" -eq 0 ] && R_CHUNKS=1
    case "$R_RUNG" in
        oneeng|sep|legacy_chain_a|legacy_chain_b)
            R_NOPS=$R_DESC ;;
        cold_*)
            # the op chunks plus the protocol chunk's SO increment
            R_NOPS=$(( R_ROUNDS * R_ENG * R_CHUNKS + 1 )) ;;
        xprog)
            # 8 A ops + A's signal + B's op + B's signal, all on one SO
            R_NOPS=11 ;;
        mpair_e2|mpair_e4|mpair_e17|mpair_split_e2|mpair_split_e4|mpair_split_e17)
            # 2E ops + the protocol signal; E is the arm's number
            case "$R_RUNG" in
                *e2)  R_NOPS=5 ;;
                *e4)  R_NOPS=9 ;;
                *e17) R_NOPS=35 ;;
            esac ;;
        *)
            R_NOPS=$(( R_ROUNDS * R_ENG * R_CHUNKS )) ;;
    esac
    return 0
}

# <n_ops> <K> <warm> -> largest REPS in 3..20 with
# (warm + REPS) * n_ops * K <= 16000 (the rung's total_reps bound), or 0 when
# no value in 3..20 fits (the caller SKIPs that K).
pick_reps() {
    local n=$1 k=$2 w=$3 cap r
    cap=$(( SO_BOUND / (n * k) ))
    r=$(( cap - w ))
    [ "$r" -gt "$MAX_REPS" ] && r=$MAX_REPS
    [ "$r" -lt "$MIN_REPS" ] && r=0
    echo "$r"
}

# <arm> <K> -> RK_MED (the [H1325 PRICE] pass_us med, -1 if none) RK_OK.
# Returns 0 ran+passed, 1 ran+failed, 2 skipped (no REPS in 3..20 fits).
run_one() {
    local arm=$1 K=$2 log="$OUT/${1}_k${2}.log"
    local warm reps rc out need waitln brkln
    if [ "$R_FIXED_REPS" -gt 0 ]; then
        warm=$R_FIXED_WARM
        reps=$R_FIXED_REPS
    else
        if [ "$K" -le 16 ]; then warm=3; else warm=2; fi
        reps=$(pick_reps "$R_NOPS" "$K" "$warm")
    fi
    RK_MED=-1
    RK_P10=-1
    RK_P90=-1
    RK_OK=0
    if [ "$reps" -eq 0 ]; then
        need=$(( (warm + MIN_REPS) * R_NOPS * K ))
        say "  [H1331 SKIP] arm=$arm k=$K warmup=$warm n_ops=$R_NOPS: (warmup+$MIN_REPS)*n_ops*K=$need > $SO_BOUND (no REPS in $MIN_REPS..$MAX_REPS fits)"
        RK_MED='-'
        return 2
    fi
    # Same bound the rung enforces on total_reps * n_ops * K; a fixed (cold)
    # run is checked here too, so an over-bound shape is skipped, never run.
    need=$(( (warm + reps) * R_NOPS * K ))
    if [ "$need" -gt "$SO_BOUND" ]; then
        say "  [H1331 SKIP] arm=$arm k=$K warmup=$warm reps=$reps n_ops=$R_NOPS: (warmup+reps)*n_ops*K=$need > $SO_BOUND (shape cannot be expressed under the rung's increment bound)"
        RK_MED='-'
        return 2
    fi
    local -a UN=( -u GGML_GAUDI_TPC_LAUNCH_FORM -u GGML_GAUDI_SCAL_PASS_BARRIERS -u GAUDI_H1325_WAIT \
                  -u GAUDI_H1325_FAST_WAIT_US )
    local -a EN=( "GAUDI_H1325_ARM=$R_RUNG" "GAUDI_H1325_BURST=$K"
                  "GAUDI_H1325_REPS=$reps" "GAUDI_H1325_WARMUP=$warm" )
    case "$R_RUNG" in
        oneeng|sep|legacy_chain_a|legacy_chain_b)
            EN+=( "GAUDI_H1325_DESC=$R_DESC" ) ;;
        notail|legacy|cold_scal|cold_legacy)
            EN+=( "GAUDI_H1325_ROUNDS=$R_ROUNDS" "GAUDI_H1325_ENGINES=$R_ENG"
                  "GAUDI_H1325_CHUNKS=$R_CHUNKS" ) ;;
    esac
    if [ "$R_LEGACY" -eq 1 ]; then
        EN+=( GAUDI_SUBMIT=legacy )
        UN+=( -u GGML_GAUDI_SCAL_OPERANDS -u GGML_GAUDI_SCAL_COPY -u GGML_GAUDI_SCAL_PASS )
    else
        UN+=( -u GAUDI_SUBMIT )
    fi

    say "== arm $arm k=$K: rung=$R_RUNG n_ops=$R_NOPS reps=$reps warmup=$warm log=$(basename "$log") =="
    say "   env: ${EN[*]}"
    rm -f "$log"
    env "${UN[@]}" "${EN[@]}" timeout "$K_TIMEOUT" "$BIN" "$RUNG" > "$log" 2>&1
    rc=$?

    if [ ! -f "$log" ]; then
        say "  [H1331 FAIL] arm=$arm k=$K missing log $log"
        return 1
    fi
    RK_MED=$(grep -a -F '[H1325 PRICE]' "$log" | tail -1 | \
             sed -n 's/.*pass_us med=\([-0-9.]*\).*/\1/p')
    [ -n "$RK_MED" ] || RK_MED=-1
    RK_P10=$(grep -a -F '[H1325 PRICE]' "$log" | tail -1 | \
             sed -n 's/.* p10=\([-0-9.]*\).*/\1/p')
    [ -n "$RK_P10" ] || RK_P10=-1
    RK_P90=$(grep -a -F '[H1325 PRICE]' "$log" | tail -1 | \
             sed -n 's/.* p90=\([-0-9.]*\).*/\1/p')
    [ -n "$RK_P90" ] || RK_P90=-1
    say "  $(grep -a -F '[H1325 CFG]' "$log" | tail -1)"
    # The cold arms state their completion wait; the other arms have no such
    # line and this prints nothing (the say of an empty string is suppressed).
    waitln=$(grep -a -F '[H1325 WAIT]' "$log" | tail -1)
    [ -n "$waitln" ] && say "  $waitln"
    # Bracket arms (xprog_launch / xprog_dispatch) put the program bytes on
    # record; the line is absent for every other arm.
    brkln=$(grep -a -F '[H1325 BRACKET]' "$log" | tail -1)
    [ -n "$brkln" ] && say "  $brkln"
    out=$(grep -a -F '[H1325 OUT]' "$log" | tail -1)
    say "  ${out:-<no [H1325 OUT] line>}"

    if [ "$rc" -ne 0 ]; then
        say "  [H1331 FAIL] arm=$arm k=$K gaudi-bringup exited rc=$rc (log $(basename "$log"))"
        return 1
    fi
    if ! grep -aq 'bad_slots=0 bad_elems=0 read=ok' "$log"; then
        say "  [H1331 FAIL] arm=$arm k=$K output check failed: ${out:-<no [H1325 OUT] line>}"
        return 1
    fi
    RK_OK=1
    return 0
}

# <arm> -> 0 when the arm is ok, 1 otherwise. Prints the one summary line.
run_arm() {
    local arm=$1 ok=1 K rc v
    local m4=-1 m16=-1 m32=-1 m64=-1 m200=-1
    local ran='' nran=0 pk='' pv='' lk='' lv='' slope=na slabel=slope
    local iso='' ip10='' ip90=''
    arm_spec "$arm" || die "unknown arm '$arm' (see: $0 help)"
    say ""
    say "== $PFX arm=$arm rung=$R_RUNG n_ops=$R_NOPS kind=$R_KIND rev=$REV out=$OUT =="

    if [ "$R_KIND" = k1 ]; then
        # The protocol-chunk arms cannot burst (the rung refuses burst > 1).
        run_one "$arm" 1 || ok=0
        say "[H1331 SUMMARY] arm=$arm k1=$RK_MED ran=1 slope=na ok=$ok"
    elif [ "$R_KIND" = xprog ]; then
        # Isolated only: ONE A/B interleave per sample, no warm sweep.
        R_FIXED_REPS=$ISOLATED_REPS
        R_FIXED_WARM=$ISOLATED_WARM
        run_one "$arm" 1 || ok=0
        iso=$RK_MED
        ip10=$RK_P10
        ip90=$RK_P90
        R_FIXED_REPS=0
        R_FIXED_WARM=0
        xline=$(grep -a -F '[H1325 XPROG]' "$OUT/${arm}_k1.log" 2>/dev/null | tail -1)
        [ -n "$xline" ] && say "  $xline"
        say "[H1331 SUMMARY] arm=$arm isolated=$iso p10=$ip10 p90=$ip90 | warm: none ok=$ok"
    else
        if [ "$R_KIND" = cold ]; then
            # The isolated launch: ONE pass per sample, the host-page wait.
            # A fixed, large sample set (the fast wait makes it affordable).
            R_FIXED_REPS=$ISOLATED_REPS
            R_FIXED_WARM=$ISOLATED_WARM
            run_one "$arm" 1 || ok=0
            iso=$RK_MED
            ip10=$RK_P10
            ip90=$RK_P90
            R_FIXED_REPS=0
            R_FIXED_WARM=0
        fi
        for K in $SWEEP_KS; do
            rc=0
            run_one "$arm" "$K" || rc=$?
            v=$RK_MED
            if [ "$rc" -eq 2 ]; then
                case "$K" in
                    4)   m4='-' ;;
                    16)  m16='-' ;;
                    32)  m32='-' ;;
                    64)  m64='-' ;;
                    200) m200='-' ;;
                esac
                continue
            fi
            case "$K" in
                4)   m4=$v ;;
                16)  m16=$v ;;
                32)  m32=$v ;;
                64)  m64=$v ;;
                200) m200=$v ;;
            esac
            nran=$(( nran + 1 ))
            ran="${ran:+$ran,}$K"
            # The two largest Ks that RAN (SWEEP_KS is ascending).
            pk=$lk; pv=$lv
            lk=$K;  lv=$v
            [ "$rc" -ne 0 ] && ok=0
        done
        # Fewer than three ran Ks cannot establish the slope.
        [ "$nran" -lt 3 ] && ok=0
        if [ -n "$pk" ] && [ "$pv" != -1 ] && [ "$lv" != -1 ]; then
            slope=$(awk -v a="$pv" -v b="$lv" 'BEGIN{printf "%.3f", a - b}')
            slabel="slope_${pk}_${lk}"
        fi
        if [ "$R_KIND" = cold ]; then
            say "[H1331 SUMMARY] arm=$arm isolated=$iso p10=$ip10 p90=$ip90 | warm: k4=$m4 k16=$m16 k32=$m32 k64=$m64 k200=$m200 ok=$ok"
        else
            say "[H1331 SUMMARY] arm=$arm k4=$m4 k16=$m16 k32=$m32 k64=$m64 k200=$m200 ran=${ran:-none} $slabel=$slope ok=$ok"
        fi
    fi

    [ "$ok" -eq 1 ]
}

# ---------------------------------------------------------------------------
CMD="${1:-}"
case "$CMD" in
    ''|-h|--help|help) usage; exit 2 ;;
esac
known=0
for a in "${PASS_ARMS[@]}" "${EARLIER_ARMS[@]}"; do
    [ "$a" = "$CMD" ] && known=1
done
[ "$known" -eq 1 ] || die "unknown arm '$CMD' (this pass: ${PASS_ARMS[*]})"

[ -d "$TREE" ] || die "no such tree: $TREE"
TREE_ABS="$(cd "$TREE" && pwd -P)" || die "cannot enter $TREE"
cd "$TREE_ABS" || exit 1
[ -x "$BIN" ] || die "$TREE_ABS/gaudi-bringup missing or not executable"
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV=unknown
mkdir -p "$OUT" || die "cannot create $OUT"
export LD_LIBRARY_PATH="$TREE_ABS:${LD_LIBRARY_PATH:-/usr/local/lib}"
if [ -z "${GGML_GAUDI_KERNEL_PATH:-}" ] && [ -d "$TREE_ABS/kernels" ]; then
    export GGML_GAUDI_KERNEL_PATH="$TREE_ABS/kernels"
fi

say "== $PFX $CMD $(date -u +%Y-%m-%dT%H:%M:%SZ) tree=$TREE_ABS rev=$REV out=$OUT container=$(hostname) =="
say "  build_rev.txt=$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
say "  binaries: gaudi-bringup=$(md5of "$BIN")"
say "  env at entry: $(env | grep -E '^(GGML_GAUDI_|GAUDI_)' | sort | tr '\n' ' ' | cut -c1-900)"

if run_arm "$CMD"; then
    say "[$PFX $CMD] DONE"
    exit 0
fi
say "[$PFX $CMD] STOPPED (arm failed; see the [H1331 FAIL] lines and $OUT)"
exit 3
