#!/bin/bash
# h1131 -- old-rev (a484b7614) vs current-rev 1B Q8 d0/d512 A/B in ONE container.
#
# The run tree's TOP is the OLD build (build_rev.txt = a484b7614); the CURRENT
# rev runtime lives in ./_cur/ as its own COMPLETE lib set (a copy of the shipped
# build_gaudi), so no two revs share a backend dir and the current cell is the
# shipped binary, not a mixed tree. Backend discovery enumerates the exe dir and
# cwd (ggml-backend-reg.cpp: get_executable_path + current_path), so running each
# llama-bench from inside its own dir loads exactly that rev's libggml-gaudi.so.
#
# Cells run d0 (unmoved control ~108-110) then the adjacent d512 pair: the d512
# decision holds if the pair is clean (load<1.0) OR adjacent in this container at
# similar load. Every cell stamps pre/post load(1m) and waits for <1.0 first.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1131: not in the device container" >&2; exit 1; }
TOP=/mnt/build_gaudi
CUR="$TOP/_cur"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1

REV_OLD="$(cat "$TOP/build_rev.txt" 2>/dev/null || echo unknown)"
REV_CUR="$(cat "$CUR/build_rev.txt" 2>/dev/null || echo unknown)"
LOG="$OUT/h1131.$REV_OLD.log"; : > "$LOG"

M1Q8="$TOP/models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf"
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device|segmentation'
WAIT_S="${H1131_WAIT_S:-150}"; POLL_S="${H1131_POLL_S:-5}"

load1() { awk '{print $1}' /proc/loadavg; }
stamp() { echo "host: load $(load1) (5m $(awk '{print $2}' /proc/loadavg) 15m $(awk '{print $3}' /proc/loadavg))  $(grep MemAvailable /proc/meminfo)"; }
below1() { awk "BEGIN{exit !($1 < 1.0)}"; }
wait_clean() {
    local el=0 L
    while :; do
        L=$(load1)
        if below1 "$L"; then echo "$L"; return 0; fi
        if [ "$el" -ge "$WAIT_S" ]; then echo "$L"; return 1; fi
        sleep "$POLL_S"; el=$((el + POLL_S))
    done
}

echo "== h1131 old-vs-cur 1B Q8 d0/d512 A/B  rev_old=$REV_OLD rev_cur=$REV_CUR ==" | tee -a "$LOG"
echo "  start $(stamp)" | tee -a "$LOG"

# preflight
[ -f "$M1Q8" ] || { echo "  !! model missing on card: $M1Q8" | tee -a "$LOG"; exit 3; }
[ -x "$CUR/llama-bench" ] || { echo "  !! _cur runtime missing ($CUR/llama-bench)" | tee -a "$LOG"; exit 4; }

# attest the card from the _cur (current) runtime, which carries gaudi-bringup
( cd "$CUR" && env GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_KERNEL_PATH="$CUR/kernels" \
      LD_LIBRARY_PATH="$CUR:${LD_LIBRARY_PATH:-}" ./gaudi-bringup smoke ) \
    > "$OUT/h1131_smoke.$REV_CUR.log" 2>&1
if ! grep -aq 'card: HL' "$OUT/h1131_smoke.$REV_CUR.log"; then
    echo "  !! smoke: no attestation (see h1131_smoke.$REV_CUR.log)" | tee -a "$LOG"; exit 2
fi
echo "  smoke OK (card attested)  $(stamp)" | tee -a "$LOG"

# run_cell <old|cur> <depth> -- cd into that rev's dir so exe-dir+cwd discovery
# loads that rev's backend; kernel path and lib path are that dir's own.
run_cell() {
    local tag="$1" d="$2" dir rev LB rc
    if [ "$tag" = old ]; then dir="$TOP"; rev="$REV_OLD"; else dir="$CUR"; rev="$REV_CUR"; fi
    LB="$OUT/h1131_${tag}_d${d}.${rev}.log"
    echo "  [${tag} d${d}] pre  $(stamp)" | tee -a "$LOG"
    ( cd "$dir" && env GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_LAUNCH=hlthunk \
          GGML_GAUDI_KERNEL_PATH="$dir/kernels" LD_LIBRARY_PATH="$dir:${LD_LIBRARY_PATH:-}" \
          ./llama-bench -m "$M1Q8" -p 0 -n 128 -r 5 -ngl 99 -nkvo 1 -lm dio -d "$d" ) \
        > "$LB" 2>&1
    rc=$?
    echo "[${tag} d${d} rev=$rev] rc=$rc  post $(stamp)" | tee -a "$LOG"
    grep -aE 'tg128' "$LB" | tee -a "$LOG"
    grep -Eq "$FAULT_RE" "$LB" && echo "  !! FAULT ${tag} d${d}" | tee -a "$LOG"
}

for spec in old:0 cur:0 old:512 cur:512; do
    tag=${spec%%:*}; d=${spec##*:}
    Lp=$(wait_clean); rcw=$?
    if [ "$rcw" -ne 0 ]; then
        echo "  [${tag} d${d}] WAIT TIMEOUT: load stayed >=1.0 (achieved $Lp) -- pair is adjacent-paired, not clean" | tee -a "$LOG"
    fi
    run_cell "$tag" "$d"
done

echo "== h1131 done ==" | tee -a "$LOG"
