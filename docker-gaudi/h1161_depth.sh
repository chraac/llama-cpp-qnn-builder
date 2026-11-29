#!/bin/bash
# h1161 -- the decode depth term. Two SEPARATE 27B processes (one -d 0, one
# -d 16384), each -nkvo 1, tg128, -r 3, under GGML_GAUDI_LAUNCH_TIMING=1, so
# each .err carries its OWN [gaudi-timing] block (a -d ladder in one process
# aggregates all depths -- h1156's trap). The two-process split lets the d0
# block (pure decode; d0 has no depth priming) be compared to the d16384 block
# (decode at depth + the one-time 16384-token depth prefill).
#
# Buckets (gaudi-timing.h): build = tpc::build_program; stage = staging DMA
# round trip; submit = hlthunk_command_submission; wait = hlthunk_wait_for_cs
# (device CS completion). Per-bucket TOTAL us = us/call * calls. The decode
# attention over the KV is device work -> it lands in `wait`; the host enqueue
# is build+submit; launches is the launch count.
#
# Usage (inside the device container, cwd /mnt/build_gaudi):
#   ./h1161_depth.sh both        # d0 then d16384, two loads, one container
#   ./h1161_depth.sh d0|d16      # one arm (debug)
# Exit: 0 = both arms attested + no fault; 1 = fault / no attestation.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1161: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
ARM="${1:-both}"
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
SUMMARY="$OUT/h1161_depth.$REV.log"; [ "$ARM" = "both" ] && : > "$SUMMARY"

M27=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device|segmentation|Segmentation|terminated'
FAIL=0
load1() { awk '{print $1}' /proc/loadavg; }
say() { echo "$@" | tee -a "$SUMMARY"; }
attest() { local f; for f in "$@"; do [ -f "$f" ] || return 2; grep -aq 'MOCK launcher' "$f" && return 1; done
           grep -aq 'hlthunk launcher: card "HL225"' "$1"; }

run_arm() { # run_arm <tag> <depth> <timeout_s>
    local tag="$1" d="$2" to="$3"
    local L="$OUT/h1161_${tag}.$REV.log" E="$OUT/h1161_${tag}.$REV.err"
    say "== h1161 arm $tag  d=$d  rev=$REV  timeout=${to}s =="
    say "  pre-load=$(load1)  $(date +%T)  $(grep MemAvailable /proc/meminfo)"
    timeout "$to" env GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench \
        -m "$M27" -p 0 -n 128 -r 3 -ngl 99 -nkvo 1 -lm dio -d "$d" > "$L" 2> "$E"
    local rc=$?
    say "[$tag] rc=$rc  $(date +%T)  post-load=$(load1)"
    grep -Eaq "$FAULT_RE" "$E" "$L" && { say "  !! FAULT $tag (fault regex)"; FAIL=1; }
    if attest "$L" "$E"; then say "  attest: hlthunk card HL225 OK"
    else say "  !! $tag no hlthunk HL225 attestation (or MOCK)"; FAIL=1; fi
    say "  --- bench table ($tag) ---"; grep -aE 'tg128|^\| *model|n_depth' "$L" | sed 's/^/   /' | tee -a "$SUMMARY"
    say "  --- timing block, last dump ($tag) ---"; tail -n 22 "$E" | sed 's/^/   /' | tee -a "$SUMMARY"
}

case "$ARM" in
both)
    say "== h1161 decode depth split  rev=$REV  host=$(hostname)  nproc=$(nproc) =="
    say "  $(grep MemTotal /proc/meminfo)  $(grep MemAvailable /proc/meminfo)"
    run_arm d0  0     1200
    run_arm d16 16384 1800
    ;;
d0)  run_arm d0  0     1200 ;;
d16) run_arm d16 16384 1800 ;;
*) echo "usage: $0 [both|d0|d16]" >&2; exit 2 ;;
esac

if [ "$FAIL" -ne 0 ]; then
    say "== h1161 [$ARM] DECISION: FAULT / NO-ATTEST (see !! rows) rev=$REV =="
    exit 1
fi
say "== h1161 [$ARM] DECISION: both arms attested, no fault; read the per-bucket split rev=$REV =="
exit 0
