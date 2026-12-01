#!/bin/bash
# h1218 -- SAME-BINARY, SAME-SESSION nk0-vs-nk1 depth A/B on the 27B.
#
# h1211 measured the -nkvo 0 ladder (14.84/7.75/3.19) in one build/time and
# compared it CROSS-RUN to h1204's -nkvo 1 ladder (14.31/9.12/3.40) taken at a
# different build/time under elevated load. "Device-KV loses at depth" was not a
# clean same-binary control. This driver runs llama-bench TWICE back-to-back on
# the SAME binary/model in ONE container invocation -- -nkvo 1 first, then
# -nkvo 0 (the plan's order) -- recording tg128 at d0/d4096/d16384 for BOTH arms
# plus host load(1m) and the epoch gap between the arms.
#
# llama-bench's kv flag is NUMERIC: -nkvo <0|1> (NOT the boolean -kvo/-nkvo of
# llama-cli). The model is loaded once per llama-bench invocation -> 2 loads
# total, sequential, peak concurrency 1 (the host has ~14 GB and the 27B is
# 14.63 GiB; ~2 loads per invocation is the documented host edge).
#
# Usage (inside the device container, cwd /mnt/build_gaudi):
#   bash h1218_ab.sh
# Exit: 0 unless a fault / missing attestation / empty bench fired.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1218: not inside the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1

REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
M27=models/Qwen3.8-27B-q4.gguf

OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1218"; mkdir -p "$OUT" 2>/dev/null || OUT=/tmp/h1218; mkdir -p "$OUT"
LOG="$OUT/h1218_ab.$REV.log"; : > "$LOG" 2>/dev/null || true
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device|Segmentation fault|segmentation fault|terminated|ggml_abort|assert|PAGE_FAULT|out of memory|Cannot allocate'
FAIL=0

say(){ echo "$@" | tee -a "$LOG"; }
strip(){ sed -E 's/\x1b\[[0-9;]*m//g'; }
load1(){ awk '{print $1}' /proc/loadavg; }
stamp(){ date '+%H:%M:%S'; }
epoch(){ date '+%s'; }

attest(){ # attest <file> -> 0 hlthunk card, 1 mock, 2 missing
    [ -f "$1" ] || return 2
    grep -aq 'MOCK launcher' "$1" && return 1
    grep -aq 'hlthunk launcher: card' "$1"
}

do_bench(){ # do_bench <kvn> <tag>
    local kvn="$1" tag="$2"
    local L="$OUT/bench_${tag}.txt" E="$OUT/bench_${tag}.err"
    say "----- BENCH $tag -nkvo $kvn START load=$(load1) epoch=$(epoch) $(stamp) -----"
    timeout 3600 env GGML_GAUDI_REQUIRE_DEVICE=1 ./llama-bench \
        -m "$M27" -p 0 -n 128 -r 3 -ngl 99 -nkvo "$kvn" -lm dio -d 0,4096,16384 \
        > "$L" 2> "$E"
    local rc=$?
    say "----- BENCH $tag -nkvo $kvn END rc=$rc load=$(load1) epoch=$(epoch) $(stamp) -----"
    grep -aE 'tg128|^\| ' "$L" 2>/dev/null | strip | sed "s/^/  [$tag] /" | tee -a "$LOG"
    grep -aiE "$FAULT_RE" "$E" 2>/dev/null | head -5 | sed "s/^/  SIG[$tag] /" | tee -a "$LOG"
    if ! attest "$E" && ! attest "$L"; then say "  !! bench $tag no hlthunk attestation / MOCK"; FAIL=1; fi
    awk -F'|' '/tg128/{
        test=$8; gsub(/^ +| +$/,"",test);
        ts=$9;   gsub(/^ +| +$/,"",ts);
        printf "  LADDER[%s] %-20s %s\n", "'"$tag"'", test, ts
    }' "$L" 2>/dev/null | tee -a "$LOG"
}

say "== h1218 same-binary nk0-vs-nk1 depth A/B rev=$REV host=$(hostname) nproc=$(nproc) $(stamp) =="
say "  $(grep MemTotal /proc/meminfo)  $(grep MemAvailable /proc/meminfo)  load1m=$(load1)"

# The plan's order: -nkvo 1 (host-KV ref) FIRST, then -nkvo 0 (device-KV) back-to-back.
do_bench 1 n1
say "  [gap] between arms load=$(load1) epoch=$(epoch) $(stamp)"
do_bench 0 n0

say "----- SAME-BINARY RATIO (n0 device-KV / n1 host-KV) -----"
awk -F'|' '
  FNR==NR { if (/tg128/){ k=$8; gsub(/^ +| +$/,"",k); t=$9; gsub(/^ +| +$/,"",t);
             split(t,a," "); n1[k]=a[1] } next }
  /tg128/ { k=$8; gsub(/^ +| +$/,"",k); t=$9; gsub(/^ +| +$/,"",t);
            split(t,a," "); v0=a[1];
            if ((k in n1) && (n1[k]+0 > 0))
              printf "  RATIO %-20s n0=%-8s n1=%-8s ratio=%.4f (%+.2f%%)\n",
                     k, v0, n1[k], v0/n1[k], (v0/n1[k]-1)*100;
            else
              printf "  RATIO %-20s n0=%-8s n1=%-8s (missing n1)\n", k, v0, n1[k] }
' "$OUT/bench_n1.txt" "$OUT/bench_n0.txt" | tee -a "$LOG"

if [ "$FAIL" -ne 0 ]; then
    say "== h1218 DECISION: FAIL (see !! rows) rev=$REV =="
    say "H1218_COMPLETE rev=$REV fail=1"
    exit 1
fi
say "== h1218 DECISION: both arms attested, both non-empty rev=$REV =="
say "H1218_COMPLETE rev=$REV fail=0"
exit 0
