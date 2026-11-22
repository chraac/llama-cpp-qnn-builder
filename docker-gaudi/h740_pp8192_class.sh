#!/bin/bash
# h740 -- the model floors, ONE ARM PER PROCESS/CONTAINER (a 27B load is the
# budget unit; the card host has 14 GB RAM).
#   pp8192 <i>   : one of six single-process pp8192 reads (the six-read law test)
#   pp4096       : the control read after the six
#   prof512 <c>  : one pp512 profiling cell (c = 1..3), writes the CSV the
#                  class-table tool reads
# Same build_rev.txt and the same command for every read; the arm is the only
# variable. Do NOT average the six: the verdict uses (max-min)/median and the
# 10 % band fixed in writing (h682 Item 1).
set -u
[ -d /mnt/build_gaudi ] || { echo "h740: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
M27="${M27:-models/Qwen3.8-27B-q4.gguf}"
[ -f "$M27" ] || { echo "h740: model missing: $M27" >&2; exit 1; }
FAULT_RE='tpc_hbw_rresp_err|Going to reset|reset device|AXI HBW|RAZWI|ARC_AXI|qm_sw_err|PCIE_ADDR_DEC_ERR'

run_bench() { # $1=log  $2=p  $3=reps  $4=profile_csv(optional)  $5=sched_dump(0/1)
    local log="$1" p="$2" reps="$3" prof="${4:-}" sched="${5:-0}"
    local -a e=(GGML_GAUDI_BATCH_TRACE=1)
    [ -n "$prof" ] && e+=(GGML_GAUDI_PROFILE="$prof")
    # h751: the class-table tool pairs each CSV with a split dump of the same
    # stem; GGML_SCHED_DEBUG=2 writes it into the same log.
    [ "$sched" = 1 ] && e+=(GGML_SCHED_DEBUG=2)
    env "${e[@]}" ./llama-bench -m "$M27" -p "$p" -n 0 -ngl 99 -nkvo 1 \
        -r "$reps" -lm dio -v >"$log" 2>&1
    local rc=$?
    echo "  rc=$rc log=$log"
    grep -E '^\| (qwen|Qwen)|^\| model ' "$log" | tail -2 | sed 's/^/    /'
    grep -m1 'llama-bench: error\|failed to compute\|op not supported' "$log" | sed 's/^/  !! /' || true
    if grep -q 'MOCK' "$log"; then echo "  !! MOCK -- nothing ran" >&2; return 2; fi
    if grep -Eq "$FAULT_RE" "$log"; then echo "  !! FAULT -- stop" >&2; return 2; fi
    return $rc
}

case "${1:-}" in
    pp8192)
        shift
        [ $# -ge 1 ] || { echo "usage: $0 pp8192 <i> [<j> ...] (<=2 per container)" >&2; exit 1; }
        for i in "$@"; do
            run_bench "$OUT/h740_pp8192.${REV}.${i}.log" 8192 1 || exit $?
        done
        ;;
    pp4096)
        run_bench "$OUT/h740_pp4096.${REV}.log" 4096 1
        ;;
    prof512)
        c="${2:?usage: h740_pp8192_class.sh prof512 <cell>}"
        # h751: per-cell LOG (the tool pairs csv<->log by stem), -r 6 for the
        # tool's 5+1 pass groups, and the split dump in that same log.
        run_bench "$OUT/h740_prof512.${REV}.cell${c}.log" 512 6             "$OUT/h740_prof512.${REV}.cell${c}.csv" 1
        # a cell's CSV is the datum; name it by cell so the tool sees the triple
        if [ -f "$OUT/h740_prof512.${REV}.cell${c}.csv" ]; then
            echo "  csv: $OUT/h740_prof512.${REV}.cell${c}.csv ($(wc -l < "$OUT/h740_prof512.${REV}.cell${c}.csv") rows)"
        else
            echo "  !! no profile csv -- GGML_GAUDI_PROFILE did not reach the binary" >&2; exit 1
        fi
        ;;
    *)
        echo "usage: $0 pp8192 <1..6> | pp4096 | prof512 <1..3>" >&2; exit 1
        ;;
esac
