#!/bin/bash
# h71 lane B probe — the shipped baseline re-anchored (measurement / re-rank).
# No dev source change: every arm reads the tree at build_rev.txt.
#
#   ./run_device.sh --host <card> --build-dir ../build_gaudi_h71base \
#       -- ./h71_probe.sh <arm> [attempt-tag] [sub-arm]
#
# ONE arm per invocation (the `--` path splits on ; | &&). The claim envs are
# set IN-SCRIPT, not through --env: a name the compose allowlist drops reads as
# shipped and the failure is silent (h50 trap).
#
# Arms (model-load cost in brackets; the card host has 14 GB against a 14.6 GiB
# 27B, so never two 27B loads in one invocation):
#   ops           op ladder, NO model: `test-backend-ops perf -o MUL_MAT` per
#                 dtype at n=1/8/512 (m=4096, k=14336), one cell per process so
#                 the kernel-name set belongs to that cell. Prints the dispatch's
#                 `launch trace: <name>` per cell — a table without the kernel
#                 name describes a kernel that may no longer ship.
#   timing        GGML_GAUDI_LAUNCH_TIMING=1 on the 1B Q8_0 graph; the launcher
#                 teardown prints build/stage/submit/wait/compute buckets plus
#                 the S20/chunks/deps census. [1 x 1B]
#   anchor1b      1B Q8_0 + 1B Q4_K_M, -nkvo 0, pp32/tg16, r=3. [2 x 1B]
#   anchor27b     27B Q4_0 -nkvo 0, pp32/tg16, r=3. [1 x 27B]
#   anchor27b_p8  27B Q4_0 -nkvo 0, pp8/tg8, r=2. [1 x 27B]
#   gates         MUL_MAT correctness 532/532 (model-free) + 27B d4chk [1 x 27B],
#                 or with the third arg `h61:<arm>`: MUL_MAT correctness then
#                 exec ./h61_probe.sh <arm> (no duplicated logic):
#                   h61:det1b    [8 x 1B]   determinism 8/8
#                   h61:det27b   [3 x 27B]  27B determinism (OVER the ~2-load
#                                            budget: run it alone)
#                   h61:text27b  [2 x 27B]  27B device-KV vs host-KV text
#                 h61:text1b is already certified at this rev (compact 39661e80
#                 len 42 / 8c8e1c68 len 47) — do not re-measure it.
#
# Attempt-tag every invocation: same-rev log names otherwise overwrite, and arms
# that differ only by env are indistinguishable afterwards.
#
# `HF` = the host-only re-rank (protential-optimization.md §7) is in the lane
# report, not here: it needs no card.
#
# Traps carried in (see the lane plan): env_on("0") is ON; llama-cli's -nkvo is
# boolean while llama-bench's is numeric; a 27B llama-cli needs -c;
# test-backend-ops perf exits 0 when it measured nothing, so every cell is gated
# on a `runs -` line; never trust a run without the hlthunk launcher attestation.

cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GGML_GAUDI_REQUIRE_DEVICE=1

M8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
MK=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
M27=models/Qwen3.8-27B-q4.gguf
LM="-lm dio"

# -nkvo 0 aborts graph reserve on SCALE without both claim envs.
export GGML_GAUDI_CLAIM_EXTRA=1
export GGML_GAUDI_CLAIM_DELTA=1

ARM=${1:-}
ATT=${2:-a1}
SUB=${3:-}
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
FAIL=0

mkdir -p "$OUT"

echo "=== h71 lane B arm=$ARM attempt=$ATT rev=$REV $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
echo "  launch: GGML_GAUDI_LAUNCH=${GGML_GAUDI_LAUNCH:-<unset>}  kernel path: ${GGML_GAUDI_KERNEL_PATH:-<unset>}"
echo "  claims: GGML_GAUDI_CLAIM_EXTRA=${GGML_GAUDI_CLAIM_EXTRA:-<unset>} GGML_GAUDI_CLAIM_DELTA=${GGML_GAUDI_CLAIM_DELTA:-<unset>}"
echo "  models read from build_gaudi/models/ (run_device.sh never syncs them)"

case "$ARM" in
    ops)          LOADS="0 model loads" ;;
    timing)       LOADS="1 x 1B load" ;;
    anchor1b)     LOADS="2 x 1B loads" ;;
    anchor27b)    LOADS="1 x 27B load" ;;
    anchor27b_p8) LOADS="1 x 27B load" ;;
    gates)
        case "$SUB" in
            h61:det1b)   LOADS="0 (MUL_MAT) + 8 x 1B (h61 det1b)" ;;
            h61:det27b)  LOADS="0 (MUL_MAT) + 3 x 27B (h61 det27b) -- over the ~2-load budget" ;;
            h61:text27b) LOADS="0 (MUL_MAT) + 2 x 27B (h61 text27b)" ;;
            h61:text1b)  LOADS="0 (MUL_MAT) + 4 x 1B (h61 text1b) -- already certified, do not re-run" ;;
            h61:*)       LOADS="0 (MUL_MAT) + the h61 arm's own loads" ;;
            *)           LOADS="0 (MUL_MAT) + 1 x 27B (d4chk)" ;;
        esac ;;
    *)            LOADS="<unknown arm>" ;;
esac
echo "  model-load cost: $LOADS"

# attestation of one raw log: the launcher's own stderr line, never a guess
_attest() { # _attest <raw> -> echo ok|no-device|mock
    local raw=$1
    grep -aq 'hlthunk launcher: card' "$raw" || { echo no-device; return; }
    grep -aq 'MOCK launcher' "$raw" && { echo mock; return; }
    echo ok
}

# ---- op ladder --------------------------------------------------------------
# One process per (dtype, n): the kernel-name set then belongs to exactly that
# cell. `-p` is a regex over test_mul_mat::vars(); the perf sweep is
# all_types x bs {1,2,3,4,5,8,512} at {type_a, f32, m=4096, k=14336}, so
# n=1/8/512 are real cases and the k=4096 H4 acceptance case is excluded.
_ops_cell() { # _ops_cell <type_a> <n> <summary-file>
    local t=$1 n=$2 summary=$3
    local cell=${t}_n${n}
    local raw=/tmp/h71_ops_${cell}_${ATT}.log
    local out=$OUT/h71_ops_${cell}_${ATT}.${REV}.log
    local rc perf kern us att

    echo "=== CELL $t n=$n"
    GGML_GAUDI_Q8_TRACE=1 ./test-backend-ops perf -o MUL_MAT -b GAUDI0 \
        -p "type_a=${t},type_b=f32,m=4096,n=${n},k=14336" >"$raw" 2>&1
    rc=$?

    perf=$(grep -a 'MUL_MAT(type_a=' "$raw" | tail -1)
    us=$(printf '%s' "$perf" | grep -aoE '[0-9.]+ us/run' | head -1)
    # the dispatch's chosen kernel: GGML_GAUDI_Q8_TRACE prints one
    # `launch trace: <name> entry` per launch; a wide-act GEMV also shows its
    # cast kernel, which is information, not noise.
    kern=$(grep -ao 'launch trace: [A-Za-z0-9_]* entry' "$raw" |
        sed 's/launch trace: //; s/ entry$//' | sort | uniq -c |
        awk '{ printf "%s%s x%s", (NR > 1 ? " + " : ""), $2, $1 }')

    att=$(_attest "$raw")

    {
        echo "=== h71 ops cell type_a=$t n=$n rev=$REV rc=$rc attest=$att"
        grep -aE '\[gaudi-device\] (hlthunk|MOCK) launcher' "$raw" | head -2
        printf 'perf: %s\n' "${perf:-<none>}"
        printf 'kernels: %s\n' "${kern:-<none>}"
        grep -aE 'not supported|alloc failed|GGML_ABORT|abort|launch failed' "$raw" | head -5
    } > "$out"

    if [ -z "$perf" ]; then
        printf '%-8s %-5s  %-46s %s\n' "$t" "$n" "MISSING (-p matched nothing / run failed)" "-" |
            tee -a "$summary"
        FAIL=1
    elif printf '%s' "$perf" | grep -q 'not supported'; then
        printf '%-8s %-5s  %-46s %s\n' "$t" "$n" "NOT-SUPPORTED (no claim for this shape)" "-" |
            tee -a "$summary"
    else
        printf '%-8s %-5s  %-46s %s\n' "$t" "$n" "${kern:-<no launch trace!>}" "${us:-?}" |
            tee -a "$summary"
        [ -z "$kern" ] && { echo "  !! $cell: perf ran but no launch trace -- trace knob did not take"; FAIL=1; }
        [ -z "$us" ]   && { echo "  !! $cell: no 'us/run' in the perf line -- exits 0 even when it measured nothing"; FAIL=1; }
    fi
    if [ "$att" != ok ]; then
        echo "  !! $cell: attest=$att -- the cell is void"
        FAIL=1
    fi
    [ "$rc" -eq 0 ] || { echo "  !! $cell: test-backend-ops rc=$rc"; FAIL=1; }
    echo "  -> $out"
}

# ---- gates ------------------------------------------------------------------
_mulmat_gate() {
    local raw=$OUT/h71_mulmat_gate_${ATT}.${REV}.log att rc
    echo "=== MUL_MAT correctness (model-free; the standing gate is 532/532, 2/2 backends)"
    ./test-backend-ops -b GAUDI0 -o MUL_MAT >"$raw" 2>&1
    rc=$?
    grep -aE 'tests passed|backends passed' "$raw" | sed 's/^/  /'
    grep -aE '[0-9]+/[0-9]+ tests failed' "$raw" | sed 's/^/  /'
    att=$(_attest "$raw")
    echo "  attest=$att rc=$rc log=$raw"
    [ "$att" = ok ] || FAIL=1
    [ "$rc" -eq 0 ] || FAIL=1
    grep -aqE '^[[:space:]]*532/532 tests passed' "$raw" || {
        echo "  !! MUL_MAT is not 532/532 -- quote the line above, do not average it"
        FAIL=1
    }
}

_d4chk() {
    local raw=$OUT/h71_d4chk_${ATT}.${REV}.log att n bad ctl rc
    echo "=== d4chk: 27B Q4_0 host-KV arm, D4_Q4=1 (target 0/129) [1 x 27B load]"
    # h50's exact shape: llama-cli's -nkvo is a BOOLEAN (a value makes it a
    # positional and llama-cli dies with `error: invalid argument: 0`), and the
    # recorded 0/129 gate was measured on the host-KV arm, so reproduce it.
    GGML_GAUDI_D4_Q4=1 GGML_GAUDI_D4_Q4_CHECK=1 \
        timeout 900 ./llama-cli -m "$M27" -c 512 -p France -n 1 -ngl 99 -nkvo $LM -st --temp 0 \
        </dev/null >"$raw" 2>&1
    rc=$?
    att=$(_attest "$raw")
    n=$(grep -ac 'gaudi-d4chk' "$raw")
    bad=$(grep -a 'gaudi-d4chk' "$raw" | grep -acE 'up bad [1-9]|gate bad [1-9]')
    ctl=$(grep -a 'gaudi-d4chk' "$raw" | grep -acE 'ctl bad [1-9]')
    echo "  d4chk: self-checks $n   fused!=single $bad   ctl fail $ctl   attest=$att rc=$rc"
    echo "  log=$raw"
    if [ "$att" != ok ] || [ "$n" -eq 0 ]; then
        echo "  raw (first 3 lines -- a fast failure is a command-line error, not a device one):"
        head -3 "$raw" | sed 's/^/    /'
        FAIL=1
    fi
    [ "$bad" -eq 0 ] || { echo "  !! d4chk fused!=single is non-zero"; FAIL=1; }
    [ "$ctl" -eq 0 ] || { echo "  !! d4chk control failed"; FAIL=1; }
    [ "$n" -ge 100 ] || { echo "  !! d4chk ran too few self-checks ($n, expected 129)"; FAIL=1; }
}

# ---- llama-bench ------------------------------------------------------------
_bench() { # _bench <tag> <model> <label> [llama-bench args...]
    local tag=$1 model=$2 label=$3; shift 3
    local raw=$OUT/h71_${tag}_${ATT}.${REV}.log att rc
    echo "=== BENCH $label: $(basename "$model") $*"
    ./llama-bench -m "$model" "$@" >"$raw" 2>&1
    rc=$?
    grep -aE '\| +(pp[0-9]+|tg[0-9]+) +\| +[0-9]' "$raw" | sed 's/^/  /'
    att=$(_attest "$raw")
    echo "  attest=$att rc=$rc log=$raw"
    [ "$att" = ok ] || { echo "  !! $label: launcher attestation failed -- number is void"; FAIL=1; }
    [ "$rc" -eq 0 ] || { echo "  !! $label: llama-bench rc=$rc"; FAIL=1; }
}

# ---- arms -------------------------------------------------------------------
case "$ARM" in
    ops)
        # a dead device must not cost 30 cells
        if ! ./test-backend-ops test -o ADD -b GAUDI0 >/tmp/h71_canary_${ATT}.log 2>&1; then
            echo "FAIL: ADD canary failed -- refusing the ladder"
            grep -aE 'hlthunk launcher|MOCK launcher|error|abort' /tmp/h71_canary_${ATT}.log | head -5
            exit 1
        fi
        echo "  canary: $(grep -aE 'tests passed' /tmp/h71_canary_${ATT}.log | tail -1)"

        summary=$OUT/h71_ops_summary_${ATT}.${REV}.log
        : > "$summary"
        printf '%-8s %-5s  %-46s %s\n' type n "kernel the dispatch chose (count)" "us/run" |
            tee -a "$summary"
        for t in q4_0 q8_0 q4_K q5_K q6_K mxfp4 iq4_xs bf16 f16 f32; do
            for n in 1 8 512; do
                _ops_cell "$t" "$n" "$summary"
            done
        done
        echo "=== ops summary: $summary"
        ;;

    timing)
        raw=$OUT/h71_timing_${ATT}.${REV}.log
        echo "=== LAUNCH TIMING: 1B Q8_0 -nkvo 0, pp32/tg16, r=1 [1 x 1B load]"
        GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M8" -p 32 -n 16 -ngl 99 \
            -nkvo 0 -r 1 $LM >"$raw" 2>&1
        rc=$?
        att=$(_attest "$raw")
        echo "  attest=$att rc=$rc log=$raw"
        [ "$att" = ok ] || FAIL=1
        echo "--- the buckets (divide by the case's n_runs for a per-launch price) ---"
        grep -a '\[gaudi-timing\]' "$raw" | sed 's/^/  /'
        grep -aE '\| +(pp[0-9]+|tg[0-9]+) +\| +[0-9]' "$raw" | sed 's/^/  /'
        grep -aq '\[gaudi-timing\] --- hlthunk launcher' "$raw" || {
            echo "  !! no launcher timing table: LAUNCH_TIMING did not reach the launcher"
            FAIL=1
        }
        ;;

    anchor1b)
        _bench anchor1b_q8 "$M8" "1B Q8_0 -nkvo 0 pp32/tg16 r=3" \
            -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
        _bench anchor1b_q4km "$MK" "1B Q4_K_M -nkvo 0 pp32/tg16 r=3" \
            -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
        ;;

    anchor27b)
        _bench anchor27b "$M27" "27B Q4_0 -nkvo 0 pp32/tg16 r=3" \
            -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM
        ;;

    anchor27b_p8)
        _bench anchor27b_p8 "$M27" "27B Q4_0 -nkvo 0 pp8/tg8 r=2" \
            -p 8 -n 8 -ngl 99 -nkvo 0 -r 2 $LM
        ;;

    gates)
        _mulmat_gate
        case "$SUB" in
            '')
                _d4chk
                ;;
            h61:*)
                sub=${SUB#h61:}
                if [ ! -x ./h61_probe.sh ]; then
                    echo "FAIL: ./h61_probe.sh is missing in $(pwd) -- the snapshot must carry it"
                    exit 2
                fi
                echo "=== delegating: ./h61_probe.sh $sub (its own load budget; no duplicated logic)"
                ./h61_probe.sh "$sub" || FAIL=1
                ;;
            d4chk)
                _d4chk
                ;;
            *)
                echo "FAIL: unknown gates sub '$SUB' (use h61:det1b|h61:det27b|h61:text27b|d4chk)"
                exit 2
                ;;
        esac
        ;;

    '')
        echo "usage: ./h71_probe.sh {ops|timing|anchor1b|anchor27b|anchor27b_p8|gates} [attempt] [sub]"
        exit 2
        ;;

    *)
        echo "FAIL: unknown arm '$ARM'"
        echo "usage: ./h71_probe.sh {ops|timing|anchor1b|anchor27b|anchor27b_p8|gates} [attempt] [sub]"
        exit 2
        ;;
esac

# the card host has 14 GB; print what is left so a second invocation is safe
echo "--- mem after (the 27B leaves page cache behind) ---"
if command -v free >/dev/null 2>&1; then
    free -m | awk '/^Mem:/  {printf "  used %d MB, avail %d MB, cached %d MB\n", $3, $7, $6}
                   /^Swap:/ {printf "  swap used %d MB\n", $3}'
else
    echo "  (no free(1) in the container)"
fi

echo "=== h71 arm=$ARM attempt=$ATT DONE rev=$REV fail=$FAIL ==="
[ "$FAIL" -eq 0 ] || exit 1
