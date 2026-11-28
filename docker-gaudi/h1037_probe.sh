#!/bin/bash
# h1037 -- the device-side plant: does the gate catch a `got`-side fault?
#
#   anchor     : unperturbed                    -> max_ulp_ref 0, n_diff 0
#   got-plant  : GAUDI_EXACT_PLANT_GOT_ULPS=4   -> exactly 4 ulp on a got word
#   dump-plant : --plant-dump <D> 4 between record and verify, then verify with
#                GAUDI_EXACT_PLANT_DUMP_ULPS=4  -> the compare must SEE it
#
# At the sweep=1 anchor want == got bit-exactly, so the got arm selects the same
# word as the want arm: it proves the comparator is provenance-agnostic. The
# dump arm is the one that separates "verify reads the file" from "regenerates it".
set -u
[ -d /mnt/build_gaudi ] || { echo "h1037: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1037.$REV.log"; : > "$LOG"
BIN=./test-gaudi-exact-device
[ -x "$BIN" ] || { echo "  !! $BIN missing" | tee -a "$LOG"; exit 1; }
FILT='GaudiExactDevice.BiasSoftplusScale'

echo "== h1037 device-side plant rev=$REV ==" | tee -a "$LOG"

run_arm() { # tag [extra env or none]
    local tag=$1; shift
    local d="$OUT/h1037_$tag.dump"
    env GAUDI_EXACT_DUMP="$d" GAUDI_EXACT_PHASE=record GAUDI_EXACT_SWEEP=1 \
        "$BIN" --gtest_filter="$FILT" > "$OUT/h1037_${tag}_rec.log" 2>&1
    echo "[$tag] record rc=$?" | tee -a "$LOG"
    if [ "$tag" = "dump" ]; then
        "$BIN" --plant-dump "$d" 4 > "$OUT/h1037_dump_plant.log" 2>&1
        echo "[$tag] plant-dump rc=$?  $(tail -1 "$OUT/h1037_dump_plant.log")" | tee -a "$LOG"
    fi
    env GAUDI_EXACT_DUMP="$d" GAUDI_EXACT_PHASE=verify GGML_GAUDI_GEMV_SP=1 GAUDI_EXACT_SWEEP=1 "$@" \
        "$BIN" --gtest_filter="$FILT" > "$OUT/h1037_${tag}_ver.log" 2>&1
    echo "[$tag] verify rc=$?" | tee -a "$LOG"
    grep -aE '\[exact\] (plant|bias-softplus-scale sweep)' "$OUT/h1037_${tag}_ver.log" | sed 's/^/   /' | tee -a "$LOG"
}

run_arm anchor
run_arm got GAUDI_EXACT_PLANT_GOT_ULPS=4
run_arm dump GAUDI_EXACT_PLANT_DUMP_ULPS=4

echo "== h1037 done ==" | tee -a "$LOG"
