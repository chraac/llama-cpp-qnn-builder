#!/bin/bash
# pgemv -- the decode-GEMV profile (2026-11-24, ad hoc; not an hN lane).
#
# WHAT THIS SETTLES
#   1. Which Q4_0 decode body the shipped path actually launches. The compose
#      exports GGML_GAUDI_Q4_KERNEL: ${GGML_GAUDI_Q4_KERNEL:-} -- the variable is
#      ALWAYS set in this container (empty when not given), and the dispatch
#      reads "set to anything, including empty" as an opt-out to gemv_q4_0_zp.
#      The h589 trace (27B, 2026-11-20) shows 0 blk128 launches and 12,514 zp
#      launch-trace lines. Every arm here runs twice: `default` (the container's
#      own environment) and `unset` (env -u GGML_GAUDI_Q4_KERNEL).
#   FIXED 2026-11-24 in docker-compose-run.yml: the row's default is now the
#      blk128 name (`${VAR-default}`), so `default` IS blk128. To get the old
#      body use the `zp` mode (GGML_GAUDI_Q4_KERNEL=ggml_gemv_q4_0_zp) or pass
#      `--env GGML_GAUDI_Q4_KERNEL=` to run_device.sh (explicit empty = opt-out).
#   2. What that costs end to end on the 27B (llama-bench, one load per call).
#   3. The per-shape MUL_MAT population of a decode token, with n_tok per
#      dispatch (GGML_GAUDI_OP_TRACE) and the kernel each one took.
#
# IDENTITY (verify before running)
#   build_gaudi/build_rev.txt names the dev rev; GGML_GAUDI_Q8_TRACE is
#   forwarded by the compose; LUTs staged (h525 gate).
#
# ARMS   (one per container invocation; a 27B arm loads the model once)
#   env                      what the container's Q4_KERNEL (and friends) look like
#   t1b   default|unset      1B Q4_0 trace, kernel census (whole log + last token)
#   tbops default|unset      test-backend-ops MUL_MAT correctness + kernel census
#   tbperf default|unset     test-backend-ops MUL_MAT perf (the q4_0 rows)
#   b27   <mode> [N [PARTS]] 27B llama-bench -p 0 -n N (default 64) -r 3 -nkvo 1
#   t27   default|unset [N]  27B trace, -n N (default 24): kernel + n_tok census
#   p27   default|unset [N]  27B per-op oracle (GGML_GAUDI_BATCH=0 + PERF_LOGGER)
#
# A MOCK line or a missing attestation voids the arm. A device fault is recorded
# verbatim and the arm STOPS.
# Usage: ./pgemv_probe.sh <arm> [default|unset] [N]
set -u

[ -d /mnt/build_gaudi ] || { echo "pgemv: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1

# Every log name carries the Q4_0 decode body the arm will run, so two arms of
# an A/B can never share a file: `zp` exports the old body's name here (the
# container default is blk128 since the compose fix), `unset` runs with the
# variable removed, and any other mode runs the container's own value.
QTAG=""
case "${2:-}" in
    zp)    export GGML_GAUDI_Q4_KERNEL=ggml_gemv_q4_0_zp ;;
    unset) QTAG="q4k-unset" ;;
esac
[ -n "$QTAG" ] || QTAG="q4k-$(printf '%s' "${GGML_GAUDI_Q4_KERNEL-unset}" | sed 's/^ggml_gemv_q4_0_//')"

M27=models/Qwen3.8-27B-q4.gguf
MQ0=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
MQ8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf

FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|completion STALLED'

lut_gate() {
    local a=/mnt/build_gaudi/kernels/tpc_func_lut.bin b=/mnt/build_gaudi/kernels/tpc_func_lut32.bin
    if [ ! -f "$a" ] || [ ! -f "$b" ]; then
        echo "  !! LUT arena incomplete -- refusing to load a model (h525)" >&2
        exit 1
    fi
    echo "  LUT: func32 $(stat -c %s "$b" 2>/dev/null || echo ?) B / func $(stat -c %s "$a" 2>/dev/null || echo ?) B, rev $REV"
}

attest() { # $1 = log
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || {
        echo "  !! NO DEVICE ATTESTATION -- not a Gaudi2 run ($1)" >&2; return 1; }
    if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
        echo "  !! MOCK LAUNCHER -- nothing was computed ($1)" >&2; return 1
    fi
    grep -m1 '\[gaudi-device\] hlthunk launcher: card' "$1" | sed 's/^/  /'
    return 0
}

fault_gate() { # $1 = log, $2 = rc
    if grep -Eq "$FAULT_RE" "$1"; then
        echo "  !! FAULT in $1:" >&2
        grep -Em3 "$FAULT_RE" "$1" | sed 's/^/    /' >&2
        return 1
    fi
    return 0
}

run_as() { # $1 = default|unset, rest = the command
    local mode="$1"; shift
    case "$mode" in
        default) "$@" ;;
        unset)   env -u GGML_GAUDI_Q4_KERNEL "$@" ;;
        zp)      "$@" ;;   # the old body, exported at the top (QTAG)
        *) echo "  !! mode must be default|unset|zp (got $mode)" >&2; return 2 ;;
    esac
}

census() { # $1 = log, $2 = label  -- every kernel-launch trace line in the log
    echo "== kernels launched, $2 (whole log) =="
    grep -o "launch trace: [A-Za-z0-9_]* entry" "$1" | sed 's/launch trace: //; s/ entry//' \
        | sort | uniq -c | sort -rn
}

lasttok() { # $1 = log -- the kernels between the last two `result_output` nodes
    local a b
    b="$(grep -n 'result_output' "$1" | tail -1 | cut -d: -f1)"
    a="$(grep -n 'result_output' "$1" | tail -2 | head -1 | cut -d: -f1)"
    [ -n "$a" ] && [ -n "$b" ] && [ "$a" != "$b" ] || { echo "  (no token pair found)"; return 0; }
    echo "== kernels in one decode token (log lines $a..$b) =="
    sed -n "${a},${b}p" "$1" | grep -o "launch trace: [A-Za-z0-9_]* entry" | sed 's/launch trace: //; s/ entry//' \
        | sort | uniq -c | sort -rn
    echo "== GEMV dispatches in that token: kernel x (K,N) x n_tok =="
    sed -n "${a},${b}p" "$1" | awk '
        /\[gaudi-d6\] q[48] K [0-9]+ n_tok [0-9]+/ { for (i = 1; i <= NF; i++) { if ($i == "K") k = $(i+1); if ($i == "n_tok") t = $(i+1); } nt = t; nk = k }
        /trace: K [0-9]+ N [0-9]+/ { for (i = 1; i <= NF; i++) { if ($i == "K") K = $(i+1); if ($i == "N") N = $(i+1); } }
        /launching gemv \(items [0-9]+, kernel/ { match($0, /items [0-9]+, kernel [A-Za-z0-9_]+/); s = substr($0, RSTART, RLENGTH);
            n = split(s, f, " "); sub(/^ggml_/, "", f[5]); c[f[5] "  K=" K " N=" N "  n_tok=" nt]++ }
        END { for (x in c) printf "%6d  %s\n", c[x], x }' | sort -k2,2 -k3,3n -k4,4n
}

arm_env() {
    echo "== the container's own Q4 seam variables =="
    env | grep -E '^GGML_GAUDI_(Q4_KERNEL|Q4_TOK_KERNEL|D4|D4_Q4|D4_Q4_KERNEL|MME_MUL_MAT|CLAIM_SCOPED_DRAIN|BATCH)=' | sed 's/^/  /' | cat -A | sed 's/\$$//'
    echo "  (getenv view) $(python3 -c 'import os; v=os.environ.get("GGML_GAUDI_Q4_KERNEL"); print("unset" if v is None else "set to %r" % v)' 2>/dev/null || echo 'python3 unavailable')"
}

arm_t1b() { # $1 mode
    local mode="$1"
    local log="$OUT/pgemv_1b_$mode.$QTAG.$REV.log"
    lut_gate
    GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1 run_as "$mode" \
        ./llama-cli -m "$MQ0" -c 256 -p "The capital of France is" -n 48 --ignore-eos -ngl 99 --temp 0 -st -v > "$log" 2>&1
    local rc=$?
    echo "  mode=$mode rc=$rc log=$log"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return 1
    grep -E "Prompt: .*Generation:" "$log" | tail -1 | sed 's/^ */  /'
    census "$log" "1B $mode"
    lasttok "$log"
}

arm_tbops() { # $1 mode, $2 = test|perf
    local mode="$1" kind="$2"
    local log="$OUT/pgemv_${kind}_$mode.$QTAG.$REV.log"
    lut_gate
    if [ "$kind" = "perf" ]; then
        run_as "$mode" ./test-backend-ops perf -b GAUDI0 -o MUL_MAT > "$log" 2>&1
    else
        GGML_GAUDI_Q8_TRACE=1 run_as "$mode" ./test-backend-ops -b GAUDI0 -o MUL_MAT > "$log" 2>&1
    fi
    local rc=$?
    echo "  mode=$mode kind=$kind rc=$rc log=$log"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return 1
    if [ "$kind" = "perf" ]; then
        echo "== q4_0 perf rows, $mode =="
        grep -E "MUL_MAT\(type_a=q4_0" "$log" | sed -E 's/,bs=\[[^]]*\],nr=\[[^]]*\],per=\[[^]]*\]//' | sed 's/^/  /' | cut -c1-170
    else
        grep -E "[0-9]+/[0-9]+ tests passed" "$log" | tail -2 | sed 's/^/  /'
        census "$log" "battery $mode"
    fi
}

# The partition sweep: the same n=1 GEMV with GGML_GAUDI_TPC_PARTS forced.
# zp has 16 x 256-row items (K=14336), blk128 8 x 512-row items; the launcher's
# decode policy is 12 parts, so this is the per-TPC rate as a function of how
# many TPCs stream at once.
arm_tparts() { # $1 = default|unset|both
    local modes="$1"
    case "$modes" in default|unset) modes="$modes " ;; both) modes="default unset " ;; *) echo "  !! mode must be default|unset|both" >&2; return 2 ;; esac
    local mode P k log row
    lut_gate
    log="$OUT/pgemv_tparts.$QTAG.$REV.log"
    : > "$log"
    # one full-output launch per mode, so the arm is attested and fault-gated
    local ctl
    for mode in $modes; do
        ctl="$OUT/pgemv_tparts_ctl_$mode.$QTAG.$REV.log"
        GGML_GAUDI_TPC_PARTS=12 run_as "$mode" ./test-backend-ops perf -b GAUDI0 -o MUL_MAT             -p "type_a=q4_0,type_b=f32,m=4096,n=1,k=14336," > "$ctl" 2>&1
        attest "$ctl" || return 1
        fault_gate "$ctl" 0 || return 1
    done
    for mode in $modes; do
        for k in 14336 4096; do
            for P in 1 2 4 6 8 12 16 24; do
                row="$(GGML_GAUDI_TPC_PARTS=$P run_as "$mode" ./test-backend-ops perf -b GAUDI0 -o MUL_MAT \
                        -p "type_a=q4_0,type_b=f32,m=4096,n=1,k=$k," 2>&1 | grep -E "MUL_MAT\(type_a=q4_0.*n=1,.*k=$k," | head -1)"
                printf "%-8s k=%-5s parts=%-2s  %s\n" "$mode" "$k" "$P" \
                    "$(printf '%s' "$row" | sed -E 's/.*\): +([0-9]+) runs - +([0-9.]+) us\/run.*/\1 runs \2 us\/run/' | tr -d '\033')" | tee -a "$log"
            done
        done
    done
    grep -q "runs" "$log" || { echo "  !! no rows measured" >&2; return 1; }
}

# The TPC load path's own scaling: the lean `ggml_stream_load` body (one 256 B
# tensor load per payload, 8 accumulator chains) over a plane that cannot be
# cache-resident, at 1..24 partitions across all four dcores (`gaudi-bringup stream_probe`).
# If this curve
# saturates where the decode GEMVs do, the ceiling is the load path, not a body.
arm_stream() { # $1 = parts list, $2 = K, $3 = N
    local parts_list="${1:-1 2 4 6 8 12 18 24}"
    local K="${2:-14336}"
    local N="${3:-16384}"
    local P rc one
    local log="$OUT/pgemv_stream.k$K.n$N.$QTAG.$REV.log"
    : > "$log"
    for P in $parts_list; do
        one="$OUT/pgemv_stream.k$K.n$N.p$P.$QTAG.$REV.log"
        GAUDI_STREAM_MODE=load GAUDI_STREAM_K="$K" GAUDI_STREAM_N="$N" GAUDI_STREAM_PARTS="$P" \
        GAUDI_STREAM_DCORE_MASK=0xF GAUDI_STREAM_RUNS=10 GAUDI_STREAM_WARMUP=3 \
            ./gaudi-bringup stream_probe > "$one" 2>&1
        rc=$?
        printf "parts=%-2s rc=%s  %s\n" "$P" "$rc" \
            "$(grep -E '^\[STREAM' "$one" | tr '\n' '|' | sed 's/\[STREAM\] //g' | cut -c1-420)" | tee -a "$log"
    done
    fault_gate "$log" 0 || return 1
    grep -q "rc=0" "$log" || { echo "  !! no stream arm ran" >&2; return 1; }
}

# The 1B side of the same two knobs (the launcher's decode_parts=12 was tuned on
# the 1B Q8_0): body (default=zp, unset=blk128) x decode partitions, one
# container, one small load per cell.
arm_b1b() { # $1 = -n (64), $2 = parts list
    local n="${1:-64}"
    local mode P
    local log="$OUT/pgemv_b1b.n$n.$QTAG.$REV.log"
    : > "$log"
    lut_gate
    for P in $(printf "%s" "${2:-12 8 6}" | tr ',' ' '); do
        for mode in default unset; do
            local one
            one="$OUT/pgemv_b1b_$mode.n$n.p$P.$QTAG.$REV.log"
            GGML_GAUDI_DECODE_PARTS="$P" run_as "$mode" \
                ./llama-bench -m "$MQ0" -p 0 -n "$n" -r 3 -ngl 99 -lm dio > "$one" 2>&1
            local rc=$?
            attest "$one" >/dev/null || { echo "  !! no attestation in $one" >&2; return 1; }
            fault_gate "$one" "$rc" || return 1
            printf "%-8s parts=%-2s rc=%s  %s\n" "$mode" "$P" "$rc" \
                "$(sed -E 's/\x1b\[[0-9;]*m//g' "$one" | grep -E '^\| [A-Za-z]' | awk -F'|' '{print $2 "|" $NF "|" $(NF-1)}' | tr -s ' ')" | tee -a "$log"
        done
    done
}

# Generic verification cells (one model load per call).
#   cell <mode> <PARTS|-> <1b|1bq8|27b> <ppN|tgN|cli|tbops> [NKVO]
#     default = the container's own environment (blk128 since the compose fix);
#     unset = blk128 with the variable removed; zp = the old body by name.
#     PARTS '-' = the launcher's policy (12); a number sets GGML_GAUDI_DECODE_PARTS.
#     ppN / tgN : llama-bench -p N -n 0 / -p 0 -n N, -r 3 -ngl 99 -lm dio; NKVO (1 default, 0) is
#                 the -nkvo value for the bench (ignored for the 1B, which does not use it).
#     cli       : llama-cli, fixed prompt, 64 greedy tokens (text is compared offline).
#     tbops     : test-backend-ops -o MUL_MAT correctness.
arm_cell() { # $1 mode, $2 parts, $3 model, $4 cell, $5 nkvo
    local mode="$1"
    local parts="$2"
    local model="$3"
    local cell="$4"
    local nk="${5:-1}"
    local mf pp tg nkarg rc
    case "$model" in
        1b)   mf="$MQ0" ;;
        1bq8) mf="$MQ8" ;;
        27b)  mf="$M27" ;;
        *) echo "  !! model must be 1b|1bq8|27b" >&2; return 2 ;;
    esac
    local log="$OUT/pgemv_cell_${model}_${mode}_p${parts}.${cell}nk${nk}.$QTAG.$REV.log"
    lut_gate
    if [ "$parts" != "-" ]; then
        export GGML_GAUDI_DECODE_PARTS="$parts"
    else
        unset GGML_GAUDI_DECODE_PARTS
    fi
    case "$cell" in
        cli)
            if [ "$model" = "27b" ]; then
                run_as "$mode" ./llama-cli -m "$mf" -c 512 -p "The capital of France is" -n 64 --ignore-eos \
                    -ngl 99 --temp 0 -st -nkvo > "$log" 2>&1
            else
                run_as "$mode" ./llama-cli -m "$mf" -c 256 -p "The capital of France is" -n 64 --ignore-eos \
                    -ngl 99 --temp 0 -st > "$log" 2>&1
            fi ;;
        tbops)
            run_as "$mode" ./test-backend-ops -b GAUDI0 -o MUL_MAT > "$log" 2>&1 ;;
        pp*|tg*)
            pp=0; tg=0
            case "$cell" in pp*) pp="${cell#pp}" ;; tg*) tg="${cell#tg}" ;; esac
            nkarg=""
            [ "$model" = "27b" ] && nkarg="-nkvo $nk"
            run_as "$mode" ./llama-bench -m "$mf" -p "$pp" -n "$tg" -r 3 -ngl 99 $nkarg -lm dio > "$log" 2>&1 ;;
        *) echo "  !! cell must be ppN|tgN|cli|tbops" >&2; return 2 ;;
    esac
    rc=$?
    echo "  mode=$mode parts=$parts model=$model cell=$cell nkvo=$nk rc=$rc"
    echo "  log=$log"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return 1
    case "$cell" in
        cli)     sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -E "Prompt: .*Generation:" | tail -1 | sed 's/^ */  /' ;;
        tbops)   grep -E "[0-9]+/[0-9]+ tests passed" "$log" | tail -1 | sed 's/^/  /' ;;
        *)       sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -E '^\| [A-Za-z]' | awk -F'|' '{print "  " $2 "|" $NF "|" $(NF-1)}' | tr -s ' ' ;;
    esac
}

# The host/device split of the token, from the CSV profiler of a PROFILING build
# (run with --build-dir ../build_gaudi_h601 or another -DGGML_GAUDI_PROFILING=on
# tree). Parse with docker-gaudi/tools/token_profile.py.
arm_prof27() { # $1 mode, $2 -n, $3 parts
    local mode="$1"
    local n="${2:-32}"
    local parts="${3:--}"
    local csv rc
    local log="$OUT/pgemv_prof27_$mode.p$parts.$QTAG.$REV.log"
    lut_gate
    if [ "$parts" != "-" ]; then
        export GGML_GAUDI_DECODE_PARTS="$parts"
    else
        unset GGML_GAUDI_DECODE_PARTS
    fi
    csv="$OUT/pgemv_prof27_$mode.p$parts.$QTAG.$REV.csv"
    rm -f "$csv"
    GGML_GAUDI_PROFILE="$csv" run_as "$mode" \
        ./llama-cli -m "$M27" -c 512 -p 0 -n "$n" -ngl 99 -nkvo -st --temp 0 > "$log" 2>&1
    rc=$?
    echo "  mode=$mode parts=$parts rc=$rc"
    echo "  log=$log"
    echo "  csv=$csv ($(wc -l < "$csv" 2>/dev/null || echo 0) rows)"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return 1
    [ -s "$csv" ] || { echo "  !! no profile csv -- not a profiling build?" >&2; return 1; }
}

# The price of the carrier's ordering waits, on today's default:
# GGML_GAUDI_BATCH_NOORDER=1 removes the dependency waits inside a pass. The
# result is INCOHERENT BY DESIGN -- this arm is a timing ceiling only ("how
# much of the wait is sync?"), never a correctness or a perf claim.
arm_noorder() { # $1 mode, $2 parts
    local mode="$1"
    local parts="${2:-12}"
    local log="$OUT/pgemv_noorder_$mode.p$parts.$QTAG.$REV.log"
    lut_gate
    export GGML_GAUDI_DECODE_PARTS="$parts"
    GGML_GAUDI_BATCH_NOORDER=1 run_as "$mode" ./llama-bench -m "$M27" -p 0 -n 64 -r 3 -ngl 99 -nkvo 1 -lm dio > "$log" 2>&1
    local rc=$?
    echo "  mode=$mode parts=$parts rc=$rc  (NOORDER: incoherent, timing only)"
    echo "  log=$log"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return 1
    sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -E '^\| [A-Za-z]' | awk -F'|' '{print "  " $2 "|" $NF "|" $(NF-1)}' | tr -s ' '
}

arm_b27() { # $1 mode, $2 = -n
    local mode="$1" n="${2:-64}"    local mode="$1" n="${2:-64}"
    local parts="${3:-}"
    [ -n "$parts" ] && export GGML_GAUDI_DECODE_PARTS="$parts" || unset GGML_GAUDI_DECODE_PARTS
    local log="$OUT/pgemv_b27_$mode.n$n.p${3:-def}.$QTAG.$REV.log"
    lut_gate
    run_as "$mode" ./llama-bench -m "$M27" -p 0 -n "$n" -r 3 -ngl 99 -nkvo 1 -lm dio > "$log" 2>&1
    local rc=$?
    echo "  mode=$mode rc=$rc log=$log"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return 1
    sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -E '^\|' | grep -vE '^\| [-:]+\?\|' | cut -c1-150 | sed 's/^/  /'
    grep -E "load_tensors:.*MiB|CPU buffer size|CPU_Mapped model buffer|repacked" "$log" | tail -4 | sed 's/^/  /' | cut -c1-170
}

arm_t27() { # $1 mode, $2 = -n
    local mode="$1" n="${2:-24}"    local mode="$1" n="${2:-24}"
    local parts="${3:-}"
    [ -n "$parts" ] && export GGML_GAUDI_DECODE_PARTS="$parts" || unset GGML_GAUDI_DECODE_PARTS
    local log="$OUT/pgemv_t27_$mode.p${3:-def}.$QTAG.$REV.log"
    lut_gate
    GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1 run_as "$mode" \
        ./llama-cli -m "$M27" -c 512 -p 0 -n "$n" -ngl 99 -nkvo -st --temp 0 -v > "$log" 2>&1
    local rc=$?
    echo "  mode=$mode rc=$rc log=$log"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return 1
    grep -E "eval time .*tokens per second" "$log" | sed 's/^[^e]*eval/  eval/' | cut -c1-150
    census "$log" "27B $mode"
    lasttok "$log"
}

arm_p27() { # $1 mode, $2 = -n  -- the per-op oracle: one CS per op, device us per signature
    local mode="$1" n="${2:-8}"    local mode="$1" n="${2:-8}"
    local parts="${3:-}"
    [ -n "$parts" ] && export GGML_GAUDI_DECODE_PARTS="$parts" || unset GGML_GAUDI_DECODE_PARTS
    local log="$OUT/pgemv_p27_$mode.p${3:-def}.$QTAG.$REV.log"
    lut_gate
    GGML_GAUDI_PERF_LOGGER=1 GGML_GAUDI_BATCH=0 run_as "$mode" \
        ./llama-cli -m "$M27" -c 512 -p 0 -n "$n" -ngl 99 -nkvo -st --temp 0 > "$log" 2>&1
    local rc=$?
    echo "  mode=$mode rc=$rc log=$log"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return 1
    grep -E "eval time .*tokens per second" "$log" | sed 's/^[^e]*eval/  eval/' | cut -c1-150
    echo "  timing tables: $(grep -c '^Gaudi Timings:' "$log")   dev/host rows: $(grep -c '\[dev ' "$log")"
}

arm="${1:-}"
case "$arm" in
    env)    arm_env ;;
    t1b)    arm_t1b "${2:-default}" ;;
    tbops)  arm_tbops "${2:-default}" test ;;
    tbperf) arm_tbops "${2:-default}" perf ;;
    tparts) arm_tparts "${2:-both}" ;;
    stream)  arm_stream "$(printf '%s' "${2:-1,2,4,6,8,12,18,24}" | tr ',' ' ')" "${3:-14336}" "${4:-16384}" ;;
    b1b)     arm_b1b "${2:-64}" "${3:-12,8,6,4}" ;;
    cell)    arm_cell "${2:-default}" "${3:--}" "${4:-27b}" "${5:-tg64}" "${6:-1}" ;;
    noorder) arm_noorder "${2:-default}" "${3:-12}" ;;
    prof27)  arm_prof27 "${2:-default}" "${3:-32}" "${4:--}" ;;
    b27)    arm_b27 "${2:-default}" "${3:-64}" "${4:-}" ;;
    t27)    arm_t27 "${2:-default}" "${3:-24}" "${4:-}" ;;
    p27)    arm_p27 "${2:-default}" "${3:-8}" "${4:-}" ;;
    *) echo "usage: ./pgemv_probe.sh env | t1b|tbops|tbperf|tparts|b27|t27|p27 <default|unset> [N [PARTS]]" >&2; exit 2 ;;
esac
rc=$?
echo "[pgemv $arm ${2:-}] rc=$rc"
exit "$rc"
