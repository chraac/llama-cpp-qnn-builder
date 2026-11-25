#!/bin/bash
# h878 — is the MUL_MAT ERR wobble the cache, or pre-existing?
#   Runs the MUL_MAT suite four times: OFF, OFF, ON, ON, and compares the
#   failing-shape set and the ERR value per shape. If OFF/OFF differ, the
#   nondeterminism is independent of the cache (and a real defect to name);
#   if OFF/OFF agree and ON differs, it is the replay.
set -u
[ -d /mnt/build_gaudi ] || { echo "h878_err: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1

for spec in 1_off 2_off 3_on 4_on; do
    i="${spec%%_*}"; m="${spec##*_}"
    if [ "$m" = on ]; then pc=1; else pc=; fi
    GGML_GAUDI_PASS_CACHE="$pc" ./test-backend-ops test -b GAUDI0 -o MUL_MAT \
        > "$OUT/h878_err_${i}_${m}.$REV.log" 2>&1
    echo "  run $i ($m): $(grep -aE 'tests passed|tests failed' "$OUT/h878_err_${i}_${m}.$REV.log" | tail -1)"
done

# the failing shapes, reduced to (shape, ERR) with the time stripped
for i in 1 2 3 4; do
    m=off; [ "$i" -ge 3 ] && m=on
    grep -a "FAIL" "$OUT/h878_err_${i}_${m}.$REV.log" \
        | sed -E 's/.*ERR = ([0-9.]+).*(MUL_MAT\([^)]*\)).*/\2 \1/' \
        | sed -E 's/MUL_MAT\(type_a=/[/; s/,type_b=f32//' | sort > "$OUT/h878_err_${i}.txt"
    echo "  run $i: $(wc -l < "$OUT/h878_err_${i}.txt") failing shapes"
done

echo "== shape set identical? =="
for pair in "1 2" "1 3" "1 4" "3 4"; do
    set -- $pair
    a=$(cut -d' ' -f1 "$OUT/h878_err_$1.txt" | md5sum | cut -c1-8)
    b=$(cut -d' ' -f1 "$OUT/h878_err_$2.txt" | md5sum | cut -c1-8)
    [ "$a" = "$b" ] && echo "   run$1 vs run$2: SAME SHAPES" || echo "   run$1 vs run$2: *** DIFFERENT SHAPES ***"
done

echo "== ERR identical? (off/off, then off/on) =="
for pair in "1 2" "1 3" "3 4"; do
    set -- $pair
    if diff -q "$OUT/h878_err_$1.txt" "$OUT/h878_err_$2.txt" >/dev/null; then
        echo "   run$1 vs run$2: ERR IDENTICAL"
    else
        n=$(diff "$OUT/h878_err_$1.txt" "$OUT/h878_err_$2.txt" | grep -c '^<')
        echo "   run$1 vs run$2: *** $n ERRs differ ***"
    fi
done

echo "== the biggest ERRs, run 1 =="
sort -t' ' -k2 -gr "$OUT/h878_err_1.txt" | head -8
