#!/bin/bash
# h1363 -- quantized GEMM on the MME at more than one token. Item 0: the price table.
# Plan: agent-plans/llama.cpp/gaudi/plans/h1363-quantized-gemm-mme-n-tokens-handover.md
#
# The question: for a weight of a given shape and n tokens, what does the TPC pay on a
# Q4_0 weight today, against what the MME pays on a bf16 weight of the same shape (the
# stand-in for a resident f16 copy: same bytes, same price)? One variable between the two
# arms of a cell: the weight's type. Everything is flagless; on the flipped build
# (dev e6eaaed58b or later) the MME claim is the default for multi-token bf16.
#
# The carrier is test-backend-ops `perf` with a ONE-CASE --test-file: a generic op, so one
# line carries src0 = the weight [K, N], src1 = f32 [K, n], out = f32 [N, n] for any n.
# A generic op prints us/run and GB/s, never TFLOPS. A case the backend does not claim
# prints `not supported` and returns true: the summary counts those lines.
#
# Run INSIDE the device container, ONE arm per invocation:
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 --build-dir ../build_gaudi_mme \
#       -- ./h1363_probe.sh <arm> [...]
# run_device.sh does NOT ship scripts out of docker-gaudi/: copy this file into the tree first.
#
# ARMS
#   smoke                      the case-line generator against a known-good line (K=256,
#                              N=64, n=4, q4_0), then both arms of one cell with the claim
#                              trace on: proves the TPC ran the q4_0 case and the MME claimed
#                              the bf16 case. Run this before `price`.
#   cell <rows> <k> <n> <w>    one cell; w = q4 (Q4_0 weight, the TPC) | bf16 (the MME)
#   price [shapes]             the table: every shape x {1,2,4,8,16,512} x {q4,bf16}.
#                              shapes = "rows:k ..." (default: the 27B's five; the LM head
#                              last, it is the slowest). Stops at the first fault.
#   fixcheck                   on-card falsifier for the refusal fix (the MME GEMM shapes
#                              the descriptor generator splits into several activations
#                              are refused at claim time instead of failing mid-graph).
#                              Six bf16 cells, one process each, in order:
#                                248320x5120 n=512  defect cell: a us/run figure OR a
#                                                   clean `not supported` passes; the old
#                                                   `descriptor plan failed` /
#                                                   `op not supported out` fails
#                                248320x5120 n=256  must be refused (`not supported`)
#                                248320x5120 n=384  must be admitted (figure)
#                                248320x5120 n=128  must be admitted (figure)
#                                17408x5120  n=16   FFN guard, admitted (figure)
#                                5120x17408  n=512  FFN guard, admitted (figure)
#                              Prints one FIXCHECK line per cell and the log path, writes
#                              $OUT/h1363_fixcheck.<rev>.txt, and exits 0 only when every
#                              cell matches AND the kernel reset count is unchanged (the
#                              count is read from journalctl -k / dmesg / /dev/kmsg; when
#                              none is readable in the device container the arm falls back
#                              to the reset/fault signature lines across its logs, and says
#                              so on the resets line).
#
# NEVER set GGML_GAUDI_MME_STREAM_SUBMIT (it binds compute0 a second time),
# GGML_GAUDI_TPC_LAUNCH_FORM, or any GGML_GAUDI_TPC_CMD*.
#
# Judge by the log text, not the exit status: a device fault leaves a clean-looking tail,
# and the kernel journal is the authority on resets.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1363: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1363"; mkdir -p "$OUT" || exit 1
BIN=./test-backend-ops
[ -f "$BIN" ] || { echo "h1363: test-backend-ops not found in /mnt/build_gaudi" >&2; exit 1; }
CASES="$OUT/h1363_cases"; mkdir -p "$CASES" || exit 1

ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault'
CELL_TIMEOUT="${CELL_TIMEOUT:-600}"

# The bf16 arm only engages on the flipped build (dev e6eaaed58b or later).
flip_build() { grep -aq 'weight is not on a device buffer' ./libggml-gaudi.so 2>/dev/null; }

# ggml enums (ggml/include/ggml.h): op 28 = MUL_MAT; type 0 = F32, 2 = Q4_0, 30 = BF16.
OP_MUL_MAT=28
T_F32=0
T_Q4_0=2
T_BF16=30

# One --test-file line: op, out type, out ne[4], 16 op params, n_src, then per source
# (type, ne[4], nb[4]), then the name ("-" = empty). Source order is [weight, activation].
#   q4_0 weight [K, N]: ne = K N 1 1; nb = 18, (K/32)*18, N*(K/32)*18   (18 B per 32 weights)
#   bf16 weight [K, N]: ne = K N 1 1; nb = 2,  2K,        2K*N
#   f32 activation [K, n]: nb = 4, 4K, 4Kn
case_line() {
    local rows=$1 k=$2 n=$3 w=$4 t b0 b1 b2
    if [ "$w" = q4 ]; then
        t=$T_Q4_0; b0=18; b1=$(( (k / 32) * 18 )); b2=$(( rows * b1 ))
    elif [ "$w" = bf16 ]; then
        t=$T_BF16; b0=2;  b1=$(( 2 * k ));        b2=$(( rows * b1 ))
    else
        echo "h1363: unknown weight type '$w' (q4|bf16)" >&2; return 1
    fi
    local a1=$(( 4 * k )) a2=$(( 4 * k * n ))
    echo "$OP_MUL_MAT $T_F32 $rows $n 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 $t $k $rows 1 1 $b0 $b1 $b2 $b2 $T_F32 $k $n 1 1 4 $a1 $a2 $a2 -"
}

# run_cell <rows> <k> <n> <w> [extra env...]: writes the case, runs perf, prints a summary.
# Sets RUN_US (the us/run figure, or empty when the case did not run).
run_cell() {
    local rows=$1 k=$2 n=$3 w=$4; shift 4
    local tag="cell_${rows}x${k}_n${n}_${w}"
    local cf="$CASES/${tag}.cases" log="$OUT/h1363_${tag}.${REV}.log"
    local line; line=$(case_line "$rows" "$k" "$n" "$w") || return 1
    echo "$line" >"$cf"
    {
        echo "=== h1363 $tag @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $(md5sum ./test-backend-ops ./libggml-gaudi.so 2>/dev/null | tr '\n' ' ')"
        echo "case: $line"
        echo "cmd: $BIN perf -b GAUDI0 --test-file $cf"
        echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels $*"
        echo "--- BEGIN $tag ---"
    } >"$log" 2>&1
    timeout "$CELL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels "$@" \
        "$BIN" perf -b GAUDI0 --test-file "$cf" </dev/null >>"$log" 2>&1
    local rc=$?
    # The harness colours its numbers; strip the escape codes BEFORE parsing them.
    local body; body=$(awk '/^Failing tests:/{exit} {print}' "$log" | sed 's/\x1b\[[0-9;]*m//g')
    # The harness pads the figure column (`-  2029.02 us/run`), so accept one or
    # more spaces after the dash; with a single space required, every figure under
    # 100000 us/run parsed as the whole perf line in the e6eaaed58b table file.
    RUN_US=$(printf '%s\n' "$body" | grep -aE 'runs - .* us/run' | sed -E 's/.* - +([0-9.]+) us\/run.*/\1/' | head -1)
    {
        echo "--- END $tag rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after ${CELL_TIMEOUT}s -- no figure for this cell"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        grep -aq 'MOCK launcher' "$log" && echo "  !! MOCK launcher -- nothing ran on the card"
        echo "  perf line: $(printf '%s\n' "$body" | grep -aE 'runs - .* us/run' | sed 's/\x1b\[[0-9;]*m//g' | head -1)"
        echo "  us/run: ${RUN_US:-"(none)"}"
        echo "  not supported: $(printf '%s\n' "$body" | grep -ac 'not supported')"
        echo "  claims (seam BOUND): $(grep -ac 'mme-mulmat seam BOUND' "$log")"
        echo "  refusals: $(grep -ac 'queue-in-pass refused\|scal-pass: submit refused' "$log")"
        grep -am3 'host map failed\|op not supported\|Compute error\|failed to compute\|stall' "$log" | sed 's/^/  !! /'
        if grep -Eq "$FAULT_RE" "$log"; then echo "  !! DEVICE FAULT -- stop"; FAULT=1; else echo "  faults: none in log"; fi
        echo "  log: $log"
    } | tee -a "$log"
    return 0
}

# The harness output of a run_cell log, without the header and the appended summary:
# BEGIN..END, stop at `Failing tests:`, and strip the harness's colour codes.
cell_body() {
    awk '/^--- END /{exit} /^Failing tests:/{exit} /^--- BEGIN /{p=1;next} p{print}' "$1" \
        | sed 's/\x1b\[[0-9;]*m//g'
}

# Kernel reset counter, on the h842 definition (`Going to reset device`). No existing
# h1363 arm reads one; the device container has no journal, so try journalctl -k, then
# dmesg, then /dev/kmsg, and print `unavailable` when none can be read.
RESET_RE='Going to reset device|Successfully finished resetting'
kernel_reset_count() {
    local txt='' n
    if command -v journalctl >/dev/null 2>&1; then
        txt=$(journalctl -k --no-pager -o cat 2>/dev/null || true)
    fi
    if [ -z "$txt" ] && command -v dmesg >/dev/null 2>&1; then
        txt=$(dmesg 2>/dev/null || true)
    fi
    if [ -z "$txt" ] && [ -r /dev/kmsg ]; then
        txt=$(timeout 1 head -c 1048576 /dev/kmsg 2>/dev/null || true)
    fi
    [ -n "$txt" ] || { echo unavailable; return; }
    n=$(printf '%s\n' "$txt" | grep -ciE "$RESET_RE" || true)
    echo "${n:-0}"
}

# Count the fault/reset signature lines across a list of logs (the fallback when the
# kernel counter cannot be read in-container).
log_fault_sigs() {
    local n=0 f
    for f in "$@"; do
        [ -f "$f" ] || continue
        n=$(( n + $(grep -acE "$FAULT_RE" "$f" || true) ))
    done
    echo "$n"
}

# fixcheck_cell <rows> <k> <n> <expect>: one process, one verdict line.
# expect = admit | refuse | admit|refuse (the defect cell).
fixcheck_cell() {
    local rows=$1 k=$2 n=$3 expect=$4
    local tag="cell_${rows}x${k}_n${n}_bf16"
    local log="$OUT/h1363_${tag}.${REV}.log"
    run_cell "$rows" "$k" "$n" bf16
    local body fig rc verdict result=FAIL fault=0
    body=$(cell_body "$log")
    rc=$(sed -nE 's/^--- END .* rc=([0-9]+) ---$/\1/p' "$log" | tail -1)
    # Robust to the harness's column padding: `-  2029.02 us/run` (two spaces) as well
    # as `- 125407.54 us/run` (one). run_cell's own sed assumes the single space.
    fig=$(printf '%s\n' "$body" | grep -aE 'runs - .* us/run' \
          | sed -E 's/.* - +([0-9.]+) us\/run.*/\1/' | head -1 | tr -d '\r')
    [ "${rc:-1}" = 0 ] || fault=1
    printf '%s\n' "$body" | grep -aqE 'op not supported out|descriptor plan failed' && fault=1
    printf '%s\n' "$body" | grep -aqE "$FAULT_RE" && fault=1
    grep -aq 'MOCK launcher' "$log" && fault=1
    if [ "$fault" = 1 ]; then
        verdict=FAULT
    elif [ -n "$fig" ]; then
        verdict="$fig us/run"
    elif printf '%s\n' "$body" | grep -aqE '\): *not supported'; then
        verdict="not supported"
    else
        verdict=FAULT
    fi
    case "$expect" in
        refuse) [ "$verdict" = "not supported" ] && result=PASS ;;
        admit)  [ "$fault" = 0 ] && [ -n "$fig" ] && result=PASS ;;
        *)      [ "$verdict" != FAULT ] && result=PASS ;;
    esac
    printf 'FIXCHECK rows=%s k=%s n=%s verdict=%s expect=%s result=%s\n' \
        "$rows" "$k" "$n" "$verdict" "$expect" "$result" | tee -a "$SUM"
    printf '  log: %s\n' "$log" | tee -a "$SUM"
    LOGS+=("$log")
    [ "$result" = PASS ] || ALL_PASS=0
}

ARM="${1:-}"; shift || true
FAULT=0

case "$ARM" in
    smoke)
        # The generator against a line read off the harness's own format (h1363's source
        # read): K=256, N=64, n=4, q4_0. Both lines must be byte-identical.
        want='28 0 64 4 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 2 256 64 1 1 18 144 9216 9216 0 256 4 1 1 4 1024 4096 4096 -'
        got=$(case_line 64 256 4 q4)
        echo "want: $want"
        echo "got:  $got"
        if [ "$want" != "$got" ]; then echo "h1363: SMOKE FAIL -- the generator's line differs" >&2; exit 1; fi
        echo "generator: OK"
        flip_build || { echo "h1363: smoke needs the flipped build (dev e6eaaed58b or later)" >&2; exit 3; }
        # One small cell, both arms, with the claim trace on: the q4 case must print no
        # seam line and the bf16 case must print them.
        run_cell 64 256 4 q4   GGML_GAUDI_CLAIM_TRACE=1
        [ "$FAULT" = 0 ] || exit 1
        q4_claims=$(grep -ac 'mme-mulmat seam BOUND' "$OUT/h1363_cell_64x256_n4_q4.${REV}.log")
        run_cell 64 256 4 bf16 GGML_GAUDI_CLAIM_TRACE=1
        [ "$FAULT" = 0 ] || exit 1
        bf_claims=$(grep -ac 'mme-mulmat seam BOUND' "$OUT/h1363_cell_64x256_n4_bf16.${REV}.log")
        echo "smoke: q4 claims=$q4_claims (want 0), bf16 claims=$bf_claims (want > 0), us/run q4=${RUN_US:-none}"
        [ "$q4_claims" = 0 ] && [ "$bf_claims" -gt 0 ] || { echo "h1363: SMOKE FAIL -- engagement" >&2; exit 1; }
        ;;
    cell)
        rows=${1:?rows}; k=${2:?k}; n=${3:?n}; w=${4:?w (q4|bf16)}
        if [ "$w" = bf16 ]; then flip_build || { echo "h1363: the bf16 arm needs the flipped build" >&2; exit 3; }; fi
        run_cell "$rows" "$k" "$n" "$w"
        ;;
    price)
        SHAPES="${1:-5120:17408 17408:5120 5120:6144 10240:5120 248320:5120}"
        flip_build || { echo "h1363: price needs the flipped build (dev e6eaaed58b or later)" >&2; exit 3; }
        : >"$OUT/h1363_price_table.${REV}.txt"
        for pair in $SHAPES; do
            rows=${pair%%:*}; k=${pair##*:}
            for n in 1 2 4 8 16 512; do
                run_cell "$rows" "$k" "$n" q4;   q=$RUN_US
                [ "$FAULT" = 0 ] || { echo "h1363: stop at the first fault (shape $pair n=$n arm q4)" >&2; break 2; }
                run_cell "$rows" "$k" "$n" bf16; b=$RUN_US
                [ "$FAULT" = 0 ] || { echo "h1363: stop at the first fault (shape $pair n=$n arm bf16)" >&2; break 2; }
                printf '%s\t%s\t%s\t%s\n' "$rows:$k" "$n" "${q:-none}" "${b:-none}" | tee -a "$OUT/h1363_price_table.${REV}.txt"
            done
        done
        echo "---- h1363 price table rev=$REV (us/run; TPC on q4_0, MME on bf16) ----"
        printf '%-16s %5s %12s %12s\n' "rows:k" "n" "TPC q4_0" "MME bf16"
        awk -F'\t' '{printf "%-16s %5s %12s %12s\n", $1, $2, $3, $4}' "$OUT/h1363_price_table.${REV}.txt"
        echo "table: $OUT/h1363_price_table.${REV}.txt"
        ;;
    fixcheck)
        flip_build || { echo "h1363: fixcheck needs the flipped build (dev e6eaaed58b or later)" >&2; exit 3; }
        SUM="$OUT/h1363_fixcheck.${REV}.txt"
        : >"$SUM"
        LOGS=()
        ALL_PASS=1
        kernel_start=$(kernel_reset_count)
        fixcheck_cell 248320 5120 512 "admit|refuse"
        fixcheck_cell 248320 5120 256 refuse
        fixcheck_cell 248320 5120 384 admit
        fixcheck_cell 248320 5120 128 admit
        fixcheck_cell 17408 5120 16 admit
        fixcheck_cell 5120 17408 512 admit
        kernel_end=$(kernel_reset_count)
        sigs=$(log_fault_sigs "${LOGS[@]}")
        if [ "$kernel_start" != unavailable ] && [ "$kernel_end" != unavailable ]; then
            if [ "$kernel_start" = "$kernel_end" ]; then resets_ok=1; else resets_ok=0; fi
            rres=PASS; [ "$resets_ok" = 1 ] || rres=FAIL
            rline="FIXCHECK resets kernel_start=$kernel_start kernel_end=$kernel_end log_signatures=$sigs result=$rres"
        else
            # No kernel journal in the device container: gate on the reset/fault
            # signature lines in the arm's logs and say the kernel count is unreadable.
            if [ "$sigs" = 0 ]; then resets_ok=1; else resets_ok=0; fi
            rres=PASS; [ "$resets_ok" = 1 ] || rres=FAIL
            rline="FIXCHECK resets kernel=unavailable (no journalctl/dmesg//dev/kmsg in container) log_signatures=$sigs expect=unchanged result=$rres"
        fi
        printf '%s\n' "$rline" | tee -a "$SUM"
        if [ "$ALL_PASS" = 1 ] && [ "$resets_ok" = 1 ]; then
            printf 'FIXCHECK overall=PASS summary=%s\n' "$SUM" | tee -a "$SUM"
            exit 0
        fi
        printf 'FIXCHECK overall=FAIL summary=%s\n' "$SUM" | tee -a "$SUM"
        exit 1
        ;;
    *) echo "usage: $0 <smoke | cell <rows> <k> <n> <q4|bf16> | price [\"rows:k ...\"] | fixcheck>" >&2; exit 2 ;;
esac
[ "$FAULT" = 0 ] || exit 1
exit 0
