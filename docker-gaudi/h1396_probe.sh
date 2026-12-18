#!/bin/bash
# h1396 -- the h1364b default's decode gap: default (TPC `ab` copy) vs `tpc0`
# (host `abt` copy), plus the two opt-in candidate knobs P1/P2.
# Plan: agent-plans/llama.cpp/gaudi/plans/h1396-h1364b-decode-gap-handover.md
#
# Knobs under test:
#   (base) GGML_GAUDI_Q4_KXN=0 COPY=1 TPC=1  -- current default copy, TPC builder
#   (base) GGML_GAUDI_Q4_KXN=0 COPY=1 TPC=0  -- host abt reference (tpc0)
#   P1: GGML_GAUDI_Q4_F16_LOAD_COOLDOWN_MS   -- decimal ms (default 0), sleep once
#       before the process's first graph_compute; p1 uses ${H1396_COOLDOWN_MS:-15000}
#   P2: GGML_GAUDI_Q4_F16_LOAD_MODE=host_layout -- TPC-arm allocation order +
#       host-built abt plane, no load-time TPC launch
# Never set GGML_GAUDI_MME_STREAM_SUBMIT, GGML_GAUDI_TPC_LAUNCH_FORM=default, or
# any GGML_GAUDI_TPC_CMD*. The prepared-pass cache stays ON (gate L10 hits > 0).
#
# Run INSIDE the device container, ONE env arm per invocation (copy this file
# into the build tree first; run_device.sh does not ship scripts out of docker-gaudi/):
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi_h1391 -- ./h1396_probe.sh <arm> [...]
#
# ARMS
#   bench27 <arm> [tag] [K=V ...]   llama-bench 27B Q4 -p 512 -n 16,64,256 -r 3
#                                   -ngl 99 -lm dio -v; arm = default|tpc0|p1|p2
#                                   (log: h1396_bench27_<arm>[_tag].<REV>.log)
#   load27 <arm> [tag] [K=V ...]    llama-cli 27B Q4 short prompt -v: memory
#                                   breakdown + copy/knob lines
#
# Extra K=V tokens after bench27/load27 are appended to the arm's env (later
# wins); the log name gains the sanitized suffix unless an explicit `tag` (a
# non-K=V 2nd arg) is given.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1396: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1396"; mkdir -p "$OUT" || exit 1
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault'
M27=models/Qwen3.8-27B-q4.gguf
PROMPT="Once upon a time there was a machine that could"
MD5_FILES="./llama-bench ./llama-cli ./libggml-gaudi.so ./kernels/dequant_q4_0_f16_blk128_gaudi2.o ./kernels/cast_f32_to_f16_gaudi2.o ./kernels/cast_f16_to_f32_gaudi2.o ./kernels/signal_gaudi2.o ./kernels/wait_idx_gaudi2.o ./kernels/closer_fused_gaudi2.o"

# Refuse before any device work: h1348 faulted the device twice without the
# LUT payload; h1391: a fresh tree needs libscal + libhl_logger staged too.
for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin libscal.so libhl_logger.so; do
    [ -f "$f" ] || { echo "h1396: missing $f in /mnt/build_gaudi -- refusing to run" >&2; exit 1; }
done
for b in ./llama-bench ./llama-cli; do
    [ -x "$b" ] || { echo "h1396: missing executable $b in /mnt/build_gaudi" >&2; exit 1; }
done

usage() {
    echo "usage: h1396_probe.sh bench27 <default|tpc0|p1|p2> [tag] [K=V ...] | load27 <default|tpc0|p1|p2> [tag] [K=V ...]" >&2
}

canon_arm() {
    case "$1" in
        default)           echo default ;;
        tpc0|abt)          echo tpc0 ;;
        p1|cooldown)       echo p1 ;;
        p2|host_layout)    echo p2 ;;
        *) return 1 ;;
    esac
}

# The four env arms, explicit so an inherited outer knob cannot change an arm.
# p1 cooldown is passed as an env var on the timeout line (not via compose-only).
arm_env() {
    case "$1" in
        default) echo "GGML_GAUDI_Q4_KXN=0 GGML_GAUDI_Q4_F16_COPY=1 GGML_GAUDI_Q4_F16_TPC=1" ;;
        tpc0)    echo "GGML_GAUDI_Q4_KXN=0 GGML_GAUDI_Q4_F16_COPY=1 GGML_GAUDI_Q4_F16_TPC=0" ;;
        p1)      echo "GGML_GAUDI_Q4_KXN=0 GGML_GAUDI_Q4_F16_COPY=1 GGML_GAUDI_Q4_F16_TPC=1 GGML_GAUDI_Q4_F16_LOAD_COOLDOWN_MS=${H1396_COOLDOWN_MS:-15000}" ;;
        p2)      echo "GGML_GAUDI_Q4_KXN=0 GGML_GAUDI_Q4_F16_COPY=1 GGML_GAUDI_Q4_F16_TPC=1 GGML_GAUDI_Q4_F16_LOAD_MODE=host_layout" ;;
    esac
}

# Selected knob resolution from the ONE `[gaudi-knobs]` line (always direct stderr).
knobs_of() {
    grep -am1 '\[gaudi-knobs\]' "$1" 2>/dev/null \
        | grep -aoE 'GGML_GAUDI_(Q4_KXN|Q4_F16_COPY|Q4_F16_TPC|Q4_F16_LOAD_COOLDOWN_MS|Q4_F16_LOAD_MODE|MME_IN_PASS|CLAIM_TRACE|PASS_CACHE)=[^ ]*' \
        | tr '\n' ' '
}

strip_claims() { grep -acE 'strip claim .* strips [0-9]+ strip_n' "$1" 2>/dev/null || true; }
strip_engaged() { grep -ac 'mme-mulmat seam: strip ENGAGED' "$1" 2>/dev/null || true; }
strip_refused() { grep -ac 'strip claim refused' "$1" 2>/dev/null || true; }
copy_claims() { grep -ac 'f16-copy claim' "$1" 2>/dev/null || true; }
seam_engaged() { grep -ac 'mme-mulmat seam ENGAGED' "$1" 2>/dev/null || true; }
copies_built() { grep -ac 'f16 copy .* built for' "$1" 2>/dev/null || true; }

# run_bench_arm <canonical arm> [extra env] [log tag suffix].
run_bench_arm() {
    local a=$1 extra=${2:-} tag=${3:-}
    local envs log rc fault mock pass rows knobs l10 l10_hits loadtime
    [ -f "$M27" ] || { echo "h1396: model missing: $M27" >&2; BENCH_PASS=0; return 1; }
    envs="$(arm_env "$a")$extra"
    log="$OUT/h1396_bench27_${a}${tag}.${REV}.log"
    {
        echo "=== h1396 bench27 $a @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $(md5sum $MD5_FILES 2>/dev/null | tr '\n' ' ')"
        echo "cmd: ./llama-bench -m $M27 -p 512 -n 16,64,256 -r 3 -ngl 99 -lm dio -v"
        echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels $envs"
        echo "--- BEGIN bench27 $a ---"
    } >"$log" 2>&1
    timeout 1800 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels $envs \
        ./llama-bench -m "$M27" -p 512 -n 16,64,256 -r 3 -ngl 99 -lm dio -v </dev/null >>"$log" 2>&1
    rc=$?
    fault=0; grep -aqE "$FAULT_RE" "$log" && fault=1
    mock=0; grep -aq 'MOCK launcher' "$log" && mock=1
    rows=$(grep -aE '^\|.*\|.*\|' "$log" | sed 's/\x1b\[[0-9;]*m//g' | tr -d '\r' | tail -12)
    l10=$(grep -a 'L10 pass cache FINAL' "$log" | tail -1 | sed 's/\x1b\[[0-9;]*m//g' | tr -d '\r')
    l10_hits=$(printf '%s\n' "$l10" | sed -nE 's/.*FINAL: ([0-9]+) hits.*/\1/p')
    loadtime=$(grep -a 'load time =' "$log" | tail -1 | sed 's/\x1b\[[0-9;]*m//g' | tr -d '\r')
    pass=1
    [ "$rc" = 0 ] || pass=0
    [ "$fault" = 0 ] || pass=0
    [ "$mock" = 0 ] || pass=0
    grep -aq "$ATTR" "$log" || pass=0
    for r in pp512 tg16 tg64 tg256; do
        printf '%s\n' "$rows" | grep -aq "$r" || pass=0
    done
    knobs=$(knobs_of "$log")
    case "$a" in
        default|p1|p2) printf '%s' "$knobs" | grep -q 'GGML_GAUDI_Q4_F16_TPC=1' || pass=0 ;;
        tpc0)          printf '%s' "$knobs" | grep -q 'GGML_GAUDI_Q4_F16_TPC=0' || pass=0 ;;
    esac
    printf '%s' "$knobs" | grep -q 'GGML_GAUDI_Q4_KXN=0' || pass=0
    if printf '%s' "$knobs" | grep -q 'GGML_GAUDI_PASS_CACHE=1'; then
        if [ -z "$l10_hits" ] || [ "$l10_hits" -le 0 ]; then pass=0; fi
    fi
    {
        echo "--- END bench27 $a rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after 1800s"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
        echo "  knobs: $knobs"
        echo "  copies built: $(copies_built "$log") (ab: $(grep -ac 'f16 copy .* ab via TPC kernel' "$log" 2>/dev/null || true), abt: $(grep -ac 'f16 copy .* K-contiguous' "$log" 2>/dev/null || true))"
        echo "  strip claim=$(strip_claims "$log") strip ENGAGED=$(strip_engaged "$log") strip refused=$(strip_refused "$log")"
        echo "  copy claim=$(copy_claims "$log") seam ENGAGED=$(seam_engaged "$log")"
        echo "  load time: ${loadtime:-(not printed)}"
        echo "  L10 pass cache: ${l10:-(none)}"
        echo "  --- rows ---"
        printf '%s\n' "$rows" | sed 's/^/  /'
        if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    BENCH_PASS=$pass
    return 0
}

# run_load_arm <canonical arm> [extra env] [log tag suffix].
run_load_arm() {
    local a=$1 extra=${2:-} tag=${3:-}
    local envs log rc fault mock pass knobs
    [ -f "$M27" ] || { echo "h1396: model missing: $M27" >&2; LOAD_PASS=0; return 1; }
    envs="$(arm_env "$a")$extra"
    log="$OUT/h1396_load27_${a}${tag}.${REV}.log"
    {
        echo "=== h1396 load27 $a @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $(md5sum $MD5_FILES 2>/dev/null | tr '\n' ' ')"
        echo "cmd: ./llama-cli -m $M27 -c 512 -p \"$PROMPT\" -n 4 --ignore-eos -ngl 99 --temp 0 -st -lm dio -v"
        echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels $envs"
        echo "--- BEGIN load27 $a ---"
    } >"$log" 2>&1
    timeout 900 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels $envs \
        ./llama-cli -m "$M27" -c 512 -p "$PROMPT" -n 4 --ignore-eos -ngl 99 --temp 0 -st -lm dio -v </dev/null >>"$log" 2>&1
    rc=$?
    fault=0; grep -aqE "$FAULT_RE" "$log" && fault=1
    mock=0; grep -aq 'MOCK launcher' "$log" && mock=1
    knobs=$(knobs_of "$log")
    pass=1
    [ "$rc" = 0 ] || pass=0
    [ "$fault" = 0 ] || pass=0
    [ "$mock" = 0 ] || pass=0
    grep -aq "$ATTR" "$log" || pass=0
    case "$a" in
        default|p1|p2) printf '%s' "$knobs" | grep -q 'GGML_GAUDI_Q4_F16_TPC=1' || pass=0 ;;
        tpc0)          printf '%s' "$knobs" | grep -q 'GGML_GAUDI_Q4_F16_TPC=0' || pass=0 ;;
    esac
    {
        echo "--- END load27 $a rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after 900s"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
        echo "  knobs: $knobs"
        echo "  copies built: $(copies_built "$log") (ab: $(grep -ac 'f16 copy .* ab via TPC kernel' "$log" 2>/dev/null || true), abt: $(grep -ac 'f16 copy .* K-contiguous' "$log" 2>/dev/null || true))"
        echo "  strip claim=$(strip_claims "$log") strip ENGAGED=$(strip_engaged "$log") strip refused=$(strip_refused "$log")"
        echo "  copy claim=$(copy_claims "$log") seam ENGAGED=$(seam_engaged "$log")"
        echo "  load time: $(grep -a 'load time =' "$log" | tail -1 | sed 's/\x1b\[[0-9;]*m//g' | tr -d '\r')"
        grep -a 'common_memory_breakdown_print' "$log" | sed 's/\x1b\[[0-9;]*m//g' | tr -d '\r' | sed 's/^/  /'
        grep -aE 'tokens per second|eval time' "$log" | tail -3 | sed 's/\x1b\[[0-9;]*m//g' | tr -d '\r' | sed 's/^/  /'
        if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    LOAD_PASS=$pass
    return 0
}

# parse_args: optional non-'=' leading arg = explicit tag, rest = extra K=V.
parse_args() {
    EXTRA=""; TAG=""
    if [ "$#" -gt 0 ] && [ "${1#*=}" = "$1" ]; then
        TAG="_$1"; shift
    fi
    if [ "$#" -gt 0 ]; then
        for kv in "$@"; do EXTRA="$EXTRA $kv"; done
        TAG="${TAG}_$(printf '%s' "$*" | tr -c 'A-Za-z0-9_-' '_')"
    fi
}

ARM="${1:-}"; shift || true
case "$ARM" in
    bench27)
        first="${1:-}"; [ -n "$first" ] || { usage; exit 2; }
        shift || true
        a=$(canon_arm "$first") || { echo "h1396: bench27 arm '$first' (default|tpc0|p1|p2)" >&2; exit 2; }
        parse_args "$@"
        run_bench_arm "$a" "$EXTRA" "$TAG"
        [ "$BENCH_PASS" = 1 ] || exit 1
        ;;
    load27)
        first="${1:-}"; [ -n "$first" ] || { usage; exit 2; }
        shift || true
        a=$(canon_arm "$first") || { echo "h1396: load27 arm '$first' (default|tpc0|p1|p2)" >&2; exit 2; }
        parse_args "$@"
        run_load_arm "$a" "$EXTRA" "$TAG"
        [ "$LOAD_PASS" = 1 ] || exit 1
        ;;
    *)
        usage
        exit 2
        ;;
esac
exit 0
