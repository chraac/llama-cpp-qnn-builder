#!/bin/bash
# h1327 -- the ONE-OP-PER-PASS carrier on the SHIPPED route and on the scal pass
# route. This carrier is the BATCH carrier with GGML_GAUDI_BATCH_CHUNKS=1: the
# soft-cap flush (gaudi-launch-hlthunk.cpp:1278) runs BEFORE an op is added once
# the pass already holds one chunk, so every op that launches gets a pass of its
# own -- on BOTH transports. Build-free; run INSIDE the device container. ONE
# arm per invocation.
#
# WHY THIS CARRIER (not GGML_GAUDI_BATCH=0). The per-op carrier proper is a
# legacy CS that never retires under scal_init, so the launcher REFUSES
# GGML_GAUDI_BATCH=0 on the scal pass by name (gaudi-launch-hlthunk.cpp:2269-2277).
# GGML_GAUDI_BATCH_CHUNKS=1 is the per-op carrier on both transports: the batch
# pass is flushed before every op, so a pass carries one op's chunks. The knob's
# floor was 16 and is 1..448 on this tree (gaudi-launch-hlthunk.cpp:4298-4312;
# the default of 256 is unchanged, line 3497).
#
# Run it from <builder> through the card transport (the script is copied into
# build_gaudi/ and invoked inside the container):
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi_prof -- \
#       env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels timeout 1800 \
#       ./h1327_perop_probe.sh perop <arm>
#
# Subcommand and arms (every arm is one llama-bench process, one model load):
#   perop <arm>   K_S27   27B  SHIPPED (one op per pass, no scal knob)
#                 K_S27C  27B  SHIPPED + GGML_GAUDI_PASS_CACHE=1 (h1331: the cache-on
#                              twin of K_S27, queue off)
#                 K_P27   27B  PASSON  (one op per pass + the four scal knobs)
#                 K_P27C  27B  PASSON  + GGML_GAUDI_PASS_CACHE=1 (h1331: the cache-on
#                              twin of K_P27, queue off)
#                 K_P27M  27B  PASSON + GGML_GAUDI_SCAL_PASS_ROUNDING=merge (h1331: the
#                              segment-wise merge — each round-start wait opens its own
#                              list and the chunks up to the next wait merge into one
#                              list; otherwise exactly the K_P27 recipe)
#                 K_P27T  27B  PASSON + GGML_GAUDI_SCAL_PASS_TIMING=1 (h1327: the pass's own
#                              build / stage / submit / wait_prev split, one summary line at exit)
#                 K_P27Q  27B  PASSON + GGML_GAUDI_SCAL_PASS_QUEUE=2 (h1331: submit pass N
#                              before retiring N-1, at most two in flight, per-launch
#                              barrier bracket forced on every program)
#                 K_P27QT 27B  K_P27Q + GGML_GAUDI_SCAL_PASS_TIMING=1 (the queue arm's
#                              own wait_prev bucket: the deferred retirement)
#                 K_S1    1B   SHIPPED
#                 K_S1C   1B   SHIPPED + GGML_GAUDI_PASS_CACHE=1 (h1331: the cache-on
#                              twin of K_S1)
#                 K_P1    1B   PASSON
#                 K_P1C   1B   PASSON  + GGML_GAUDI_PASS_CACHE=1 (h1331: the cache-on
#                              twin of K_P1)
#
# The *C arms price the SAME per-op carrier with the prepared-pass cache ENGAGED
# (h1331: the per-op price with the prepared-pass cache on, queue off). Every
# other arm pins GGML_GAUDI_PASS_CACHE=0, so these twins are what separates the
# cache's per-op benefit from the carrier's own per-op cost. They are K_S27 /
# K_P27 / K_S1 / K_P1 plus that one bit and nothing else.
#
# MEASURED on the *C arms (h1331, dev 8bf65fe7ce) -- read before trusting one:
#   27B  the cache engages (7871 hits / 609 misses) and the carrier is still
#        one op per pass: all 49686 `[gaudi-pass]` lines carry "1 ops". The CSV
#        pass/op ratio reads 10.783 because a replayed graph emits no `op` row,
#        so the *C arms are gated on the per-pass lines, not on that ratio.
#   1B   the cache NEVER engages on this carrier (0 hits, 0 stored: one token is
#        ~310 one-op passes, beyond what the prepared-pass table stores), so the
#        hits>0 gate stops K_S1C / K_P1C by design: there is no cache-on per-op
#        measurement for the 1B here. Their data equals the cache-off arms'.
#
# The arm recipe (all arms):
#   GGML_GAUDI_BATCH_CHUNKS=1 GGML_GAUDI_PASS_CACHE=0 GGML_GAUDI_PERF_LOGGER=1
#   GGML_GAUDI_PERF_LOGGER_FREQUENCY=1 GGML_GAUDI_LPRE_SPLIT=<out>/<arm>_lpre.csv
#   GGML_GAUDI_OP_TRACE=1 GGML_GAUDI_PROFILE=<out>/<arm>_prof.csv
#   GGML_GAUDI_LAUNCH_TIMING=1
#   (the *C arms set GGML_GAUDI_PASS_CACHE=1 and are otherwise identical)
# and, on the K_P arms ONLY, the four scal route knobs:
#   GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_PASS=1 GGML_GAUDI_SCAL_COPY=1
#
#   `parts G<2|4|8>_<S|P>` (27B): the same carrier with GGML_GAUDI_Q4_DECODE_PARTS=<n>, to price
#   the gate/up GEMV's launch under the pass per partition. The 17-partition point is the default
#   (K_S27 / K_P27). The arm gates on the launcher's own 'Q4 decode GEMV parts hint = <n>' line.
#   GGML_GAUDI_SCAL_PASS_ROUTE=vendor
# GGML_GAUDI_BATCH is NOT set: the batch carrier is the default (batch_ = true,
# gaudi-launch-hlthunk.cpp:544) and the unset loop drops an inherited value. The
# scal list cache stays at its default (never set here). GGML_GAUDI_TPC_CMD* and
# GGML_GAUDI_TPC_LAUNCH_FORM are NEVER set.
#
# CAVEAT -- this is NOT the product carrier. On the product carrier (256 chunks)
# a pass amortises one completion over many ops. Here every op pays its pass's
# completion: on the pass route three protocol rounds per op (publish/wait/
# closer), on the shipped route one CS per op. So per-op differences measured
# here are LARGER than the same kernel's difference on the product path. These
# arms price the per-op shape; they are not product rates.
#
# Bench arguments (all arms):
#   ./llama-bench -m <model> -p 0 -n 32 -r 1 -ngl 99 -lm dio -v
#     (-v: the engagement lines are INFO; -p 0 -r 1 carries the cold start.)
#
# Gates for "one op per pass":
#   `pass` rows / `op` rows between 0.80 and 1.05. Ops that launch nothing
#     (RMS_NORM, UNARY, ...) still emit an `op` row but no `pass` row, so the
#     ratio sits just below 1; a collapsed (multi-op) carrier reads ~0.1 and a
#     per-op carrier reads ~0.88 (h1289). Both counts are printed.
#   NOTE: the launcher does NOT print the resolved cap -- no printf references
#     batch_max_chunks_ (searched: the only uses are the flush comparison at
#     :1278 and the knob parse at :4291-4312). The `[gaudi-knobs]` census DOES
#     print the knob's resolved VALUE (`GGML_GAUDI_BATCH_CHUNKS=1`) and is
#     printed as a diagnostic, but the cap's EFFECT is gated by the count ratio
#     alone. The `--- chunks:` and `--- L10 census:` lines are printed too.
#   row kinds: op, stage, pass, graph and sync >= 1; 27B a token row >= 1;
#     1B graph >= 2 and gap >= 1 (its `graph` rows are the token boundaries).
#   the tg32 bench row (the model actually decoded).
#   the `pass` rows stay named "batch" on this carrier (gaudi-launch-hlthunk.cpp:
#     :6450, emit("pass","batch",...)), so there is NO distinct-name gate here --
#     the count ratio is the discriminator.
# Reference for what these arms are compared against: the phase-2 doc
# agent-plans/llama.cpp/gaudi/decode-optimization-phase2.md Sec.3-5 (the SHIPPED
# per-op tables, pass cache off) and Sec.6 (the traps: the perf logger's device
# column is wrong for the Q4 GEMV -- take device time from the CSV `pass` rows;
# and the `graph` row holds no device time -- the wait sits in `sync`/`gap`).
#
# Engagement gates (h1325's, per route):
#   P arms   `launch form vendor_init (scal pass default` >= 1 AND
#            `[gaudi-scal-cache] scal list cache: on` >= 1.
#   S arms   NEITHER scal-list-cache line (cache_on == 0, cache_final == 0).
#            The L10 prepared-pass cache FINAL census is a DIFFERENT line and is
#            present on the cache-on *C arms, the shipped route included.
#   every arm  NO `[gaudi-scal-pass] pass=` line (SCAL_PASS_TRACE stays off),
#            NO explicit `(GGML_GAUDI_TPC_LAUNCH_FORM)` line, and NO
#            `scal-pass: submit refused` (gaudi-launch-hlthunk.cpp:6494).
#            h1331: the [gaudi-knobs] census carries
#            GGML_GAUDI_SCAL_PASS_ROUNDING=merge on K_P27M and on no other arm.
#   *C arms  the run's log carries an `L10 pass cache FINAL:` line whose hit
#            count is > 0 (h1331: the prepared-pass cache must actually be
#            engaged under this carrier; a cache-on arm that never hits is a
#            misconfiguration, not a result). Hits and hit rate are reported on
#            the arm's SCAN line. The scal-list-cache gates above stay per route.
#
# Gates (any failure STOPs the invocation at once: exit 3 and a STOPPED line;
# no retry, no next arm):
#   every arm  rc=0; a card attestation; no MOCK launcher; no hard-fault
#              string; no "submit refused"; no "scal-pass: submit refused";
#              no "mailbox host wait missed"; a non-empty log.
#
# Every run writes under $RUN_LOG_PATH/gaudi/h1327/ (default
# /mnt/run_logs/gaudi/h1327/) and prints the arm, build_rev, binary md5s and
# the decisive env values, so an arm is recoverable from its own log.
#
# Test seam: H1327_TREE, H1327_M1, H1327_M27, H1327_OUT.
set -u

PFX=h1327
TREE="${H1327_TREE:-/mnt/build_gaudi}"
M1="${H1327_M1:-$TREE/models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf}"
M27="${H1327_M27:-$TREE/models/Qwen3.8-27B-q4.gguf}"
PROFILE_ARGS='-p 0 -n 32 -r 1 -ngl 99 -lm dio -v'
HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no usable device|device reset|exceeds LUT cache|repack: reading the weight back failed|upload failed|submit_at: ioctl failed|staging_upload submit rejected|Device or resource busy|hlthunk_device_memory_alloc failed|needs a TPC LUT payload|Segmentation fault|Aborted \(core'
ALL_ARMS='K_S27 K_S27C K_P27 K_P27C K_P27CI K_P27M K_P27T K_P27Q K_P27QT K_S1 K_S1C K_P1 K_P1C K_P1CI G2_S G2_P G4_S G4_P G8_S G8_P'

TREE_ABS=''
OUT=''
REV=''
NARMS=0
R_KIND=''
R_MODEL=''
R_ROUTE=''
R_SET='-'
R_IS1=0
R_PC=0
R_EXTRA=()

usage() {
    sed -n '2,/^set -u/p' "$0" | sed -n 's/^# \{0,1\}//p'
    echo
    echo "arms: $ALL_ARMS   (S = SHIPPED, P = scal pass; K_* = one op per pass, BATCH_CHUNKS=1; *C = prepared-pass cache ON, queue off)"
    echo "usage: $0 perop <arm>   (ONE arm per invocation)"
}

die() { echo "$PFX: $*" >&2; exit 1; }
md5of() { md5sum "$1" 2>/dev/null | awk '{print $1}'; }
last_line() { grep -a -F -- "$2" "$1" 2>/dev/null | tail -1; }
say() { echo "$@"; }
# fixed-string / regex counts that are 0 on a missing file (never empty)
count_of() { local n; n=$(grep -a -F -c -- "$2" "$1" 2>/dev/null); echo "${n:-0}"; }
countE_of() { local n; n=$(grep -a -E -c -- "$2" "$1" 2>/dev/null); echo "${n:-0}"; }

# The prepared-pass cache's FINAL census -> "<hits> <hit-rate>" ("0 n/a" when
# the line is absent, i.e. the cache is off). The LAST block is the real one
# (the timing summary prints twice; the first block is zeros).
pass_cache_final() {   # <log>
    local line h r
    line=$(last_line "$1" 'L10 pass cache FINAL:')
    if [ -z "$line" ]; then echo "0 n/a"; return; fi
    h=$(printf '%s\n' "$line" | sed -n 's/.*FINAL: \([0-9][0-9]*\) hits.*/\1/p')
    r=$(printf '%s\n' "$line" | sed -n 's/.*(\([0-9][0-9.]*\) % hit).*/\1/p')
    echo "${h:-0} ${r:-n/a}"
}

# A non-empty scal route knob is an attempt to route through the pass. The
# compose file forwards these as EMPTY strings when the host leaves them unset,
# so presence alone is not "set" -- only a non-empty value is.
scal_knob_nonempty() {
    local k v
    for k in GGML_GAUDI_SCAL_OPERANDS GGML_GAUDI_SCAL_PASS GGML_GAUDI_SCAL_COPY GGML_GAUDI_SCAL_PASS_ROUTE; do
        v="${!k:-}"
        if [ -n "$v" ]; then echo "$k=$v"; return 0; fi
    done
    return 1
}

lut_gate() {   # <tree>
    local kd="$1/kernels"
    [ -s "$kd/tpc_func_lut.bin" ]   || { echo "  !! LUT MISSING $kd/tpc_func_lut.bin -- refusing any model load" >&2; return 1; }
    [ -s "$kd/tpc_func_lut32.bin" ] || { echo "  !! LUT MISSING $kd/tpc_func_lut32.bin -- refusing any model load" >&2; return 1; }
    return 0
}

init_tree() {
    [ -d "$TREE" ] || die "no such tree: $TREE"
    TREE_ABS="$(cd "$TREE" && pwd -P)" || die "cannot enter $TREE"
    cd "$TREE_ABS" || exit 1
    [ -f build_rev.txt ] || die "$TREE_ABS has no build_rev.txt (is this a build tree?)"
    [ -x ./llama-bench ] || die "$TREE_ABS/llama-bench missing or not executable"
    REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
    [ -n "$REV" ] || REV=unknown
    if [ -n "${H1327_OUT:-}" ]; then
        OUT="$H1327_OUT"
    elif [ -n "${RUN_LOG_PATH:-}" ]; then
        OUT="$RUN_LOG_PATH/gaudi/h1327"
    else
        OUT="/mnt/run_logs/gaudi/h1327"
    fi
    mkdir -p "$OUT" || die "cannot create $OUT"
    # the profiling tree's own libraries FIRST (never another tree's)
    export LD_LIBRARY_PATH="$TREE_ABS:${LD_LIBRARY_PATH:-/usr/local/lib}"
    BASE_ENV=(GGML_GAUDI_KERNEL_PATH="$TREE_ABS/kernels" GGML_GAUDI_REQUIRE_LUTS=1
              GGML_GAUDI_LAUNCH=hlthunk)
    # Unset every inherited GGML_GAUDI_*: every arm sets its whole recipe
    # explicitly, and BATCH must fall back to its default (on). The ONE
    # exception is GGML_GAUDI_MAILBOX_HOST (h1331): a caller-side ablation knob
    # -- with it "0" the pass loses its closer wait + signal chunks and retires
    # through the copy-read word wait instead, on BOTH routes -- so an arm can be
    # run with it without a new arm name. Default on; no arm's recipe changes.
    UNSET_ARGS=()
    for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
        [ "$_k" = GGML_GAUDI_MAILBOX_HOST ] && continue
        UNSET_ARGS+=(-u "$_k")
    done
    UNSET_ARGS+=(-u GAUDI_SUBMIT)
}

merge_env() {   # <extra...> -> RUN_ENV (BASE_ENV minus overridden keys, then extras)
    local kv k e skip
    RUN_ENV=()
    for kv in "${BASE_ENV[@]}"; do
        k=${kv%%=*}; skip=0
        for e in "$@"; do
            [ "${e%%=*}" = "$k" ] && skip=1
        done
        [ "$skip" -eq 0 ] && RUN_ENV+=("$kv")
    done
    for e in "$@"; do RUN_ENV+=("$e"); done
}

# <cmd>:<arm> -> R_KIND R_MODEL R_ROUTE R_SET R_IS1 R_EXTRA
build_recipe() {
    R_EXTRA=()
    R_PC=0
    local _n
    case "$CMD:$ARM" in
        perop:K_S27) R_KIND=profile; R_MODEL="$M27"; R_ROUTE=SHIPPED; R_IS1=0; R_SET=cap1 ;;
        # h1331: K_S27 with the prepared-pass cache engaged (the cache-on twin).
        perop:K_S27C) R_KIND=profile; R_MODEL="$M27"; R_ROUTE=SHIPPED; R_IS1=0; R_SET=cap1; R_PC=1 ;;
        perop:K_P27) R_KIND=profile; R_MODEL="$M27"; R_ROUTE=PASSON;  R_IS1=0; R_SET=cap1 ;;
        # h1331: K_P27 with the prepared-pass cache engaged (the cache-on twin).
        perop:K_P27C) R_KIND=profile; R_MODEL="$M27"; R_ROUTE=PASSON;  R_IS1=0; R_SET=cap1; R_PC=1 ;;
        # h1326 Item 1: K_P27C under the vendor_init launch form (the prefix
        # once per TPC engine per pass). Nothing else differs.
        perop:K_P27CI) R_KIND=profile; R_MODEL="$M27"; R_ROUTE=PASSON; R_IS1=0; R_SET=cap1; R_PC=1
                   R_EXTRA=(GGML_GAUDI_TPC_LAUNCH_FORM=vendor_init) ;;
        # h1331: K_P27 plus the merge rounding (segment-wise: each round-start
        # wait opens a list, the chunks up to the next wait merge into one).
        # Nothing else differs.
        perop:K_P27M) R_KIND=profile; R_MODEL="$M27"; R_ROUTE=PASSON; R_IS1=0; R_SET=cap1
                   R_EXTRA=(GGML_GAUDI_SCAL_PASS_ROUNDING=merge) ;;
        # h1327: K_P27 plus the pass's own host timing (one [scal-pass-timing] line at exit).
        perop:K_P27T) R_KIND=profile; R_MODEL="$M27"; R_ROUTE=PASSON; R_IS1=0; R_SET=cap1
                   R_EXTRA=(GGML_GAUDI_SCAL_PASS_TIMING=1) ;;
        # h1331: K_P27 plus the depth-2 launch queue (submit N before retiring
        # N-1; the per-launch bracket is forced by the source).
        perop:K_P27Q) R_KIND=profile; R_MODEL="$M27"; R_ROUTE=PASSON; R_IS1=0; R_SET=cap1
                   R_EXTRA=(GGML_GAUDI_SCAL_PASS_QUEUE=2) ;;
        # h1331: K_P27Q plus the pass's own host timing.
        perop:K_P27QT) R_KIND=profile; R_MODEL="$M27"; R_ROUTE=PASSON; R_IS1=0; R_SET=cap1
                   R_EXTRA=(GGML_GAUDI_SCAL_PASS_QUEUE=2 GGML_GAUDI_SCAL_PASS_TIMING=1) ;;
        perop:K_S1)  R_KIND=profile; R_MODEL="$M1";  R_ROUTE=SHIPPED; R_IS1=1; R_SET=cap1 ;;
        # h1331: K_S1 with the prepared-pass cache engaged (the cache-on twin).
        perop:K_S1C) R_KIND=profile; R_MODEL="$M1";  R_ROUTE=SHIPPED; R_IS1=1; R_SET=cap1; R_PC=1 ;;
        perop:K_P1)  R_KIND=profile; R_MODEL="$M1";  R_ROUTE=PASSON;  R_IS1=1; R_SET=cap1 ;;
        # h1331: K_P1 with the prepared-pass cache engaged (the cache-on twin).
        perop:K_P1C) R_KIND=profile; R_MODEL="$M1";  R_ROUTE=PASSON;  R_IS1=1; R_SET=cap1; R_PC=1 ;;
        # h1326 Item 1: K_P1C under the vendor_init launch form.
        perop:K_P1CI) R_KIND=profile; R_MODEL="$M1";  R_ROUTE=PASSON;  R_IS1=1; R_SET=cap1; R_PC=1
                   R_EXTRA=(GGML_GAUDI_TPC_LAUNCH_FORM=vendor_init) ;;
        # the gate/up GEMV's partition count (its default is the 24 hint, clamped to 17 items):
        # G<parts>_<S|P> is the one-op-per-pass carrier with the Q4 decode parts hint set
        parts:G*_S) R_KIND=profile; R_MODEL="$M27"; R_ROUTE=SHIPPED; R_IS1=0; R_SET=cap1
                   _n=${ARM#G}; R_EXTRA=(GGML_GAUDI_Q4_DECODE_PARTS=${_n%_S}) ;;
        parts:G*_P) R_KIND=profile; R_MODEL="$M27"; R_ROUTE=PASSON;  R_IS1=0; R_SET=cap1
                   _n=${ARM#G}; R_EXTRA=(GGML_GAUDI_Q4_DECODE_PARTS=${_n%_P}) ;;
        *) return 1 ;;
    esac
    return 0
}

run_arm() {
    build_recipe || die "unknown arm '$ARM' for '$CMD'"
    local a=$ARM
    local log="$OUT/${a}.log"
    local csv="$OUT/${a}_prof.csv"
    local lpre="$OUT/${a}_lpre.csv"
    local args="$PROFILE_ARGS"
    NARMS=$((NARMS + 1))
    rm -f "$log" "$csv" "$lpre"
    [ -f "$R_MODEL" ] || die "model missing: $R_MODEL"

    # The route is chosen by the arm, not the harness: report anything dropped.
    if [ "$R_ROUTE" = SHIPPED ]; then
        local hit
        if hit=$(scal_knob_nonempty); then
            say "  NOTE inherited scal route knob dropped (this arm is SHIPPED): $hit"
        fi
    fi
    if [ -n "${GGML_GAUDI_TPC_LAUNCH_FORM:-}" ]; then
        say "  NOTE inherited GGML_GAUDI_TPC_LAUNCH_FORM=${GGML_GAUDI_TPC_LAUNCH_FORM} dropped (no arm sets a launch form)"
    fi
    if [ -n "${GGML_GAUDI_BATCH:-}" ]; then
        say "  NOTE inherited GGML_GAUDI_BATCH=${GGML_GAUDI_BATCH} dropped (this carrier needs the batch default, ON)"
    fi

    # All arms: the one-op-per-pass carrier + the h1325 set-B instrumentation.
    local -a EXTRA=()
    EXTRA+=(GGML_GAUDI_PROFILE="$csv" GGML_GAUDI_LAUNCH_TIMING=1
            GGML_GAUDI_BATCH_CHUNKS=1 GGML_GAUDI_PASS_CACHE="$R_PC"
            GGML_GAUDI_PERF_LOGGER=1 GGML_GAUDI_PERF_LOGGER_FREQUENCY=1
            GGML_GAUDI_LPRE_SPLIT="$lpre" GGML_GAUDI_OP_TRACE=1)
    if [ "$R_ROUTE" = PASSON ]; then
        EXTRA+=(GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_PASS=1
                GGML_GAUDI_SCAL_COPY=1 GGML_GAUDI_SCAL_PASS_ROUTE=vendor)
    else
        # h1332: the scal pass is the backend's DEFAULT route since 2026-12-10;
        # the shipped arms are the explicit opt-out.
        EXTRA+=(GGML_GAUDI_SCAL_PASS=0)
    fi
    if [ "${#R_EXTRA[@]}" -gt 0 ]; then EXTRA+=("${R_EXTRA[@]}"); fi
    merge_env ${EXTRA[@]+"${EXTRA[@]}"}

    say ""
    say "== arm $a ($NARMS): model=$(basename "$R_MODEL") route=$R_ROUTE set=$R_SET kind=$R_KIND =="
    say "  ARGS: $args"
    say "  ENV: ${RUN_ENV[*]}"
    env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
        ./llama-bench -m "$R_MODEL" $args > "$log" 2>&1
    local rc=$?
    [ -f "$log" ] || : > "$log"

    local att mock fault eng_def eng_exp cache_on cache_final pl ref scal_ref mis bench_build rnd qdep eng_q
    local pc_final pc_hits pc_rate pc_info
    att=ok;  grep -aq 'hlthunk launcher: card' "$log" || att=NO_ATTEST
    mock=$(count_of "$log" 'MOCK launcher')
    fault=$(countE_of "$log" "$HARD_RE")
    eng_def=$(count_of "$log" 'launch form vendor_init (scal pass default')
    eng_exp=$(count_of "$log" '(GGML_GAUDI_TPC_LAUNCH_FORM)')
    cache_on=$(count_of "$log" '[gaudi-scal-cache] scal list cache: on')
    cache_final=$(count_of "$log" '[gaudi-scal-cache] scal list cache FINAL')
    # h1331: the prepared-pass cache's own FINAL census (a DIFFERENT line from
    # the scal list cache above); engaged only on the *C arms.
    pc_final=$(count_of "$log" 'L10 pass cache FINAL:')
    pc_info=$(pass_cache_final "$log")
    pc_hits=${pc_info%% *}
    pc_rate=${pc_info#* }
    pl=$(count_of "$log" '[gaudi-scal-pass] pass=')
    # h1331: the merge rounding must arrive in the [gaudi-knobs] census on K_P27M
    # and never on any other arm (the compose forwards it empty when unset).
    rnd=$(count_of "$log" 'GGML_GAUDI_SCAL_PASS_ROUNDING=merge')
    # h1331: the depth-2 launch queue must arrive on the K_P27Q arms only, in the
    # [gaudi-knobs] census and as the launcher's one engagement line.
    qdep=$(count_of "$log" 'GGML_GAUDI_SCAL_PASS_QUEUE=2')
    eng_q=$(count_of "$log" 'launch queue depth 2')
    # h1327: the pass's own host timing summary (only the K_P27T arm sets the knob).
    local tml
    tml=$(count_of "$log" '[scal-pass-timing]')
    ref=$(count_of "$log" 'submit refused')
    # The scal pass's own submit refusal (gaudi-launch-hlthunk.cpp:6494).
    scal_ref=$(count_of "$log" 'scal-pass: submit refused')
    mis=$(count_of "$log" 'mailbox host wait missed')
    bench_build="$(grep -a -m1 -E '(^| )build: ' "$log" 2>/dev/null | sed 's/.*build: //')"

    say "  RUN rc=$rc log=$(basename "$log")"
    say "  BUILD ${bench_build:-NONE}"
    say "  ATTEST $(last_line "$log" 'hlthunk launcher: card')"
    say "  SCAN mock=$mock fault=$fault eng_default=$eng_def eng_explicit=$eng_exp cache_on=$cache_on cache_final=$cache_final passlines=$pl refused=$ref scal_refused=$scal_ref missed=$mis timing_lines=$tml rounding=$rnd qdepth=$qdep eng_queue=$eng_q pcache_final=$pc_final pcache_hits=$pc_hits pcache_rate=$pc_rate"
    if [ "$a" = K_P27T ] || [ "$a" = K_P27QT ]; then
        say "  TIMING $(last_line "$log" '[scal-pass-timing]')"
    fi

    local have_op=0 have_stage=0 have_pass=0 have_graph=0 have_gap=0 have_sync=0 have_token=0
    local kindlist=''
    if [ -f "$csv" ]; then
        local k c
        for k in op stage pass graph gap sync copy api token; do
            c=$(grep -a -c "^$k," "$csv" 2>/dev/null); c=${c:-0}
            kindlist="$kindlist $k=$c"
            case "$k" in
                op) have_op=$c ;; stage) have_stage=$c ;; pass) have_pass=$c ;;
                graph) have_graph=$c ;; gap) have_gap=$c ;; sync) have_sync=$c ;;
                token) have_token=$c ;;
            esac
        done
    fi
    # pass/op ratio: the one-op-per-pass signal. Ops that launch nothing emit an
    # `op` row but no `pass` row, so the ratio sits just below 1; a collapsed
    # carrier reads ~0.1.
    local ratio ratio_ok
    ratio=$(awk -v p="$have_pass" -v o="$have_op" 'BEGIN{ if (o > 0) printf "%.3f", p / o; else printf "n/a" }')
    ratio_ok=$(awk -v p="$have_pass" -v o="$have_op" 'BEGIN{ if (o <= 0) { print "no"; exit } r = p / o; print (r >= 0.80 && r <= 1.05) ? "yes" : "no" }')
    # h1331: with the prepared-pass cache ON the CSV `op` rows count only BUILT
    # ops (a replayed graph returns before the node loop), so the pass/op CSV
    # ratio is meaningless on the *C arms -- it reads 10.783 on a correct
    # carrier. The carrier proof there is the launcher's own per-pass line,
    # printed for EVERY pass: on this carrier each one carries exactly one op.
    local pl_total pl_one
    pl_total=$(count_of "$log" '[gaudi-pass] ')
    pl_one=$(count_of "$log" '[gaudi-pass] 1 ops,')
    local lknob
    lknob=$(grep -a -o 'GGML_GAUDI_BATCH_CHUNKS=[^ ]*' "$log" 2>/dev/null | tail -1)
    say "  CSV${kindlist} file=$(basename "$csv")"
    say "  CSVPEROP pass_rows=$have_pass op_rows=$have_op ratio=$ratio (want 0.80..1.05; informational on the *C arms)"
    say "  PASSONE pass_lines=$pl_total one_op_lines=$pl_one (the *C arms' carrier proof)"
    say "  KNOBCAP ${lknob:-<not in [gaudi-knobs]>} (the launcher prints no resolved cap; the ratio is the effect)"
    local parts_bad=0 parts_hint=''
    if [ "$CMD" = parts ]; then
        local _n2
        _n2=${ARM#G}; _n2=${_n2%_S}; _n2=${_n2%_P}
        parts_hint=$(last_line "$log" 'Q4 decode GEMV parts hint =')
        say "  PARTSHINT ${parts_hint:-<missing>} (arm wants $_n2)"
        printf '%s' "$parts_hint" | grep -q "parts hint = $_n2 " || { say "  !! parts hint line missing or not $_n2"; parts_bad=1; }
    fi
    say "  CHUNKS $(last_line "$log" '--- chunks:' | sed 's/.*--- chunks: //; s/ ---$//')"
    say "  L10 $(last_line "$log" '--- L10 census:' | sed 's/.*--- L10 census: //; s/ ---$//')"
    say "  PCACHE $(last_line "$log" 'L10 pass cache FINAL:' | sed 's/.*--- L10 pass cache FINAL: //; s/ ---$//')"
    say "  TG32 $(grep -a ' tg32 ' "$log" 2>/dev/null | tail -1)"

    local bad=0
    [ "${parts_bad:-0}" -eq 1 ] && bad=1
    [ "$rc" -eq 0 ] || { say "  !! rc=$rc"; bad=1; }
    [ "$att" = ok ] || { say "  !! attestation=$att"; bad=1; }
    [ "$mock" -eq 0 ] || { say "  !! MOCK launcher lines=$mock"; bad=1; }
    [ "$fault" -eq 0 ] || { say "  !! hard-fault strings=$fault"; bad=1; }
    [ "$ref" -eq 0 ] || { say "  !! submit refused=$ref"; bad=1; }
    [ "$scal_ref" -eq 0 ] || { say "  !! scal-pass: submit refused=$scal_ref"; bad=1; }
    [ "$mis" -eq 0 ] || { say "  !! mailbox host wait missed=$mis"; bad=1; }
    [ -s "$log" ] || { say "  !! log empty"; bad=1; }
    # The per-pass line is trace-gated OFF (h1322 lever A); SCAL_PASS_TRACE is
    # unset here, so it must be ABSENT on every arm.
    [ "$pl" -eq 0 ] || { say "  !! per-pass [gaudi-scal-pass] pass= line present ($pl); SCAL_PASS_TRACE must stay off"; bad=1; }
    # No arm sets a launch form EXCEPT the *CI arms (h1326 Item 1: K_P27CI /
    # K_P1CI run the pass under vendor_init): there the explicit
    # (GGML_GAUDI_TPC_LAUNCH_FORM) line must appear exactly once and the
    # scal-pass-default line never.
    case "$a" in
        K_P27CI|K_P1CI)
            [ "$eng_exp" -eq 1 ] || { say "  !! $a: explicit launch-form line count=$eng_exp (want exactly 1)"; bad=1; }
            [ "$eng_def" -eq 0 ] || { say "  !! $a: carries the scal-pass-default line ($eng_def)"; bad=1; }
            ;;
        *)
            [ "$eng_exp" -eq 0 ] || { say "  !! unexpected explicit launch-form line ($eng_exp); this arm sets no launch form"; bad=1; }
            ;;
    esac
    # The timing summary must be present on the two timing arms and absent
    # everywhere else.
    if [ "$a" = K_P27T ] || [ "$a" = K_P27QT ]; then
        [ "$tml" -ge 1 ] || { say "  !! $a has no [scal-pass-timing] line (the knob did not arrive)"; bad=1; }
    else
        [ "$tml" -eq 0 ] || { say "  !! [scal-pass-timing] line on an arm that does not set the knob ($tml)"; bad=1; }
    fi
    # h1331: the depth-2 queue must reach the process (census) and engage (the
    # launcher's one line) on the K_P27Q arms, and on no other arm.
    case "$a" in
        K_P27Q|K_P27QT)
            [ "$qdep" -ge 1 ] || { say "  !! $a: [gaudi-knobs] census does not carry GGML_GAUDI_SCAL_PASS_QUEUE=2 (the knob did not arrive)"; bad=1; }
            [ "$eng_q" -ge 1 ] || { say "  !! $a: missing the 'launch queue depth 2' engagement line"; bad=1; }
            ;;
        *)
            [ "$qdep" -eq 0 ] || { say "  !! [gaudi-knobs] carries GGML_GAUDI_SCAL_PASS_QUEUE=2 on an arm that does not set it ($qdep)"; bad=1; }
            [ "$eng_q" -eq 0 ] || { say "  !! 'launch queue depth 2' engagement line on an arm that does not set the knob ($eng_q)"; bad=1; }
            ;;
    esac
    # h1331: the merge rounding must reach the process on K_P27M only.
    if [ "$a" = K_P27M ]; then
        [ "$rnd" -ge 1 ] || { say "  !! K_P27M: [gaudi-knobs] census does not carry GGML_GAUDI_SCAL_PASS_ROUNDING=merge (the knob did not arrive)"; bad=1; }
    else
        [ "$rnd" -eq 0 ] || { say "  !! [gaudi-knobs] carries GGML_GAUDI_SCAL_PASS_ROUNDING=merge on an arm that does not set it ($rnd)"; bad=1; }
    fi

    # Engagement expectations, per route.
    local req_def=0 req_cache=0 req_nocache=0
    if [ "$R_ROUTE" = PASSON ]; then req_def=1; req_cache=1; else req_nocache=1; fi
    if [ "$req_def" -eq 1 ]; then
        # h1326 Item 1: the *CI arms run the pass under an explicit launch form
        # (vendor_init), so the scal-pass-DEFAULT line is not theirs to print;
        # their explicit line is gated above.
        case "$a" in
            K_P27CI|K_P1CI) [ "$eng_def" -eq 0 ] || { say "  !! $a: carries the scal-pass-default launch-form line ($eng_def) under an explicit form"; bad=1; } ;;
            *) [ "$eng_def" -ge 1 ] || { say "  !! missing 'launch form vendor_init (scal pass default' line"; bad=1; } ;;
        esac
    else
        [ "$eng_def" -eq 0 ] || { say "  !! S arm carries the scal-pass-default launch-form line ($eng_def)"; bad=1; }
    fi
    if [ "$req_cache" -eq 1 ]; then
        [ "$cache_on" -ge 1 ] || { say "  !! missing '[gaudi-scal-cache] scal list cache: on' line"; bad=1; }
    fi
    if [ "$req_nocache" -eq 1 ]; then
        [ "$cache_on" -eq 0 ] || { say "  !! cache engagement line on a cache-off (S) arm ($cache_on)"; bad=1; }
        [ "$cache_final" -eq 0 ] || { say "  !! cache FINAL census on a cache-off (S) arm ($cache_final)"; bad=1; }
    fi

    # h1331: the *C arms run with the prepared-pass cache ENGAGED (PASS_CACHE=1).
    # The FINAL census must be present AND have hits: under this carrier a
    # cache-on arm that never hits is a misconfiguration, not a result. The
    # cache-off arms are not gated here (their recipes are unchanged).
    case "$a" in
        K_S27C|K_P27C|K_S1C|K_P1C|K_P27CI|K_P1CI)
            [ "$pc_final" -ge 1 ] || { say "  !! $a: no 'L10 pass cache FINAL:' census line (the prepared-pass cache did not engage)"; bad=1; }
            [ "$pc_hits" -ge 1 ] || { say "  !! $a: 'L10 pass cache FINAL:' hits=$pc_hits (a cache-on arm that never hits is a misconfiguration, not a result)"; bad=1; }
            ;;
    esac

    # Row kinds and the one-op-per-pass proof.
    [ -s "$csv" ] || { say "  !! CSV empty/missing"; bad=1; }
    { [ "$have_op" -ge 1 ] && [ "$have_stage" -ge 1 ] && [ "$have_pass" -ge 1 ] \
        && [ "$have_graph" -ge 1 ] && [ "$have_sync" -ge 1 ]; } || \
        { say "  !! CSV missing op/stage/pass/graph/sync rows (op=$have_op stage=$have_stage pass=$have_pass graph=$have_graph sync=$have_sync)"; bad=1; }
    # The one-op-per-pass signal: pass rows / op rows in [0.80, 1.05]. The pass
    # rows stay named "batch" (gaudi-launch-hlthunk.cpp:6450), so the ratio, not
    # the name, is the discriminator. On the *C arms the cache makes the CSV op
    # rows count built ops only, so there the same property is proved from the
    # launcher's per-pass lines instead (every pass carries exactly one op).
    if [ "$R_PC" -eq 1 ]; then
        { [ "$pl_total" -ge 1 ] && [ "$pl_one" -eq "$pl_total" ]; } || \
            { say "  !! per-pass lines: $pl_one of $pl_total carry exactly one op (the *C arms' carrier proof; cap not honoured or wrong carrier)"; bad=1; }
    else
        [ "$ratio_ok" = yes ] || { say "  !! pass/op ratio $ratio outside 0.80..1.05 (pass=$have_pass op=$have_op; cap not honoured or wrong carrier)"; bad=1; }
    fi
    # token boundary: the 27B splits a token into many Gaudi graphs and emits
    # `token` rows; the 1B decodes one Gaudi graph per token, so its `graph`
    # rows ARE the boundaries and it emits no `token` row (h1321).
    if [ "$R_IS1" -eq 1 ]; then
        { [ "$have_graph" -ge 2 ] && [ "$have_gap" -ge 1 ]; } || \
            { say "  !! 1B CSV missing token-boundary rows (graph=$have_graph gap=$have_gap; want graph>=2, gap>=1)"; bad=1; }
    else
        [ "$have_token" -ge 1 ] || { say "  !! CSV missing token rows (token=$have_token)"; bad=1; }
    fi
    grep -aq ' tg32 ' "$log" || { say "  !! no tg32 bench row"; bad=1; }

    if [ "$bad" -ne 0 ]; then
        say "ARM $a rev=$REV rc=$rc att=$att fault=$fault RESULT=fault"
        say "[$PFX $CMD $a] STOPPED"
        return 1
    fi
    say "ARM $a rev=$REV rc=$rc att=ok fault=0 RESULT=ok"
    return 0
}

# ---------------------------------------------------------------------------
CMD="${1:-}"
ARM="${2:-}"
case "$CMD" in
    perop|parts) ;;
    ''|help|-h|--help) usage; exit 2 ;;
    *) echo "$PFX: unknown subcommand '$CMD'" >&2; usage; exit 2 ;;
esac

[ -n "$ARM" ] || { echo "$PFX: need an arm" >&2; usage; exit 2; }
case " $ALL_ARMS " in *" $ARM "*) ;; *) die "$CMD: '$ARM' is not an arm (one of: $ALL_ARMS)" ;; esac

# Never a launch form "default" (it reset the card twice).
[ "${GGML_GAUDI_TPC_LAUNCH_FORM:-}" = default ] && \
    die "GGML_GAUDI_TPC_LAUNCH_FORM=default is never allowed (it reset the card twice)"

# Every arm sets GGML_GAUDI_PASS_CACHE explicitly (0, or 1 on the *C arms); an
# inherited value is dropped by the unset loop and the arm re-sets it, so only note it.
case "${GGML_GAUDI_PASS_CACHE:-}" in
    ''|0|1) ;;
    *) say "  NOTE inherited GGML_GAUDI_PASS_CACHE=${GGML_GAUDI_PASS_CACHE} dropped (every arm sets it: 0, or 1 on the *C arms)" ;;
esac

init_tree
lut_gate "$TREE_ABS" || { say "!! LUT gate failed -- no model load"; exit 1; }

say "== $PFX $CMD $ARM $(date -u +%Y-%m-%dT%H:%M:%SZ) tree=$TREE_ABS rev=$REV container=$(hostname) =="
say "  build_rev.txt=$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
say "  binaries: llama-bench=$(md5of ./llama-bench) libggml-gaudi.so=$(md5of ./libggml-gaudi.so) llama-cli=$(md5of ./llama-cli) test-backend-ops=$(md5of ./test-backend-ops)"
say "  env at entry: $(env | grep -E '^(GGML_GAUDI_|GAUDI_)' | sort | tr '\n' ' ' | cut -c1-900)"

run_arm || exit 3
say "[$PFX $CMD $ARM] DONE"
exit 0
