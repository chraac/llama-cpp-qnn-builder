#!/bin/bash
# h878 — the 58 full-suite failures nobody has looked at.
#   The MUL_MAT-filtered suite is 532/532; the FULL suite is 999/1057 and the
#   same shapes' ERR wobbles between runs. So run the full suite twice with the
#   pass cache OFF: if the failing SET is stable but the ERR values differ, the
#   wrong results depend on state left by earlier tests and are nondeterministic
#   WITHOUT the cache. That is a pre-existing defect, not a replay artifact.
set -u
[ -d /mnt/build_gaudi ] || { echo "h878_full: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1

for i in 1 2; do
    GGML_GAUDI_PASS_CACHE= ./test-backend-ops test -b GAUDI0 \
        > "$OUT/h878_full_${i}.$REV.log" 2>&1
    echo "  full run $i (cache off): $(grep -aE 'tests passed|tests failed' "$OUT/h878_full_${i}.$REV.log" | tail -1)"
    grep -a "FAIL" "$OUT/h878_full_${i}.$REV.log" \
        | sed -E 's/.*ERR = ([0-9.]+).*:.*\[1;31mFAIL.*/\1/' > /dev/null 2>&1
    # shape + ERR, in file order (the suite's order is stable)
    grep -a "FAIL" "$OUT/h878_full_${i}.$REV.log" \
        | sed -E 's/^.*ERR = ([0-9.e+-]+) > .*(MUL_MAT|ADD|MUL|RMS_NORM|SOFT_MAX|ROPE|SET_ROWS|GET_ROWS|GLU|UNARY|COPY|CONCAT|FLASH_ATTN)[^:]*:.*FAIL.*$/\2 \1/' \
        > "$OUT/h878_full_${i}.txt"
    echo "  full run $i: $(wc -l < "$OUT/h878_full_${i}.txt") failing rows"
done

echo "== failing ROW COUNT =="
echo "   run1 $(wc -l < "$OUT/h878_full_1.txt")  run2 $(wc -l < "$OUT/h878_full_2.txt")"
echo "== identical ERR values? =="
if diff -q "$OUT/h878_full_1.txt" "$OUT/h878_full_2.txt" > /dev/null; then
    echo "   IDENTICAL — the wrong results are deterministic at this state"
else
    echo "   *** $(diff "$OUT/h878_full_1.txt" "$OUT/h878_full_2.txt" | grep -c '^<') of $(wc -l < "$OUT/h878_full_1.txt") ERRs differ between two cache-OFF runs ***"
    diff "$OUT/h878_full_1.txt" "$OUT/h878_full_2.txt" | head -12
fi
echo "== which ops fail =="
cut -d' ' -f1 "$OUT/h878_full_1.txt" | sort | uniq -c | sort -rn | head

echo "== does each op pass ALONE? (cross-test state is the discriminator) =="
for op in FLASH_ATTN ADD MUL_MAT; do
    GGML_GAUDI_PASS_CACHE= ./test-backend-ops test -b GAUDI0 -o "$op"         > "$OUT/h878_alone_${op}.$REV.log" 2>&1
    echo "   -o $op alone: $(grep -aE 'tests passed|tests failed' "$OUT/h878_alone_${op}.$REV.log" | tail -1)  ($(grep -ac 'FAIL' "$OUT/h878_alone_${op}.$REV.log") FAIL lines)"
done
echo "== same three ops run TOGETHER in one suite =="
GGML_GAUDI_PASS_CACHE= ./test-backend-ops test -b GAUDI0 -o "FLASH_ATTN ADD MUL_MAT"     > "$OUT/h878_together.$REV.log" 2>&1
echo "   together: $(grep -aE 'tests passed|tests failed' "$OUT/h878_together.$REV.log" | tail -1)  ($(grep -ac 'FAIL' "$OUT/h878_together.$REV.log") FAIL lines)"
