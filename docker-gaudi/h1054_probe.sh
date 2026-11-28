#!/bin/bash
# h1054 -- the shape-exact arm: stage 4 at the real op's item count.
#
# THE TWIN IS STAGE 4 ITSELF. No new ELF was built: stage 4's index space
# (rb, c) is get_index_space_offset()/size()-driven and its output descriptor is
# the rung's {w_pad,1} f32 -- at GAUDI_STAGE_ITEMS=10 that is {5120,1}, exactly
# the production blk128 dispatch (gaudi-ops.cpp:4444 w_pad/512=10, tensors[4] =
# gaudi_tensor_view(dst) = {5120,1}). Nothing about the item count or the store
# is compile-time-fixed, so the stage-8 twin would be byte-for-byte stage 4.
# The only difference between the 685-GB/s probe point (items=128) and the real
# op (items=10) is the index space and the partition count.
#
# This driver prices the three remaining causes of the body's ~470 vs probe 685:
#   * item 0 -- the shape: stage 4 at items=10 parts=10 (the real op) vs 685.
#   * item 1 -- the floor: fit t = floor + traffic/R at items {10,20,40,80},
#     parts {8,10}, k=5120 (each item 1.31 MB); report floor and floor%.
#   * item 3 -- the overlap: items=20 vs items=10 at the same parts (per byte).
#   * + a DIRECT real-shape arm at k=17408 items=10 (44.6 MB, the 27B's GEMV)
#     so the rate is measured, not extrapolated (the plan's strongest objection).
#
# All arms in ONE container. Weight-only GB/s is the headline (the rung prints
# it); "reads" GB/s is the all-reads figure (w_q+x_q+w_d+x_d). The floor is
# subtracted before any stage is called slower.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1054: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1054.$REV.log"; : > "$LOG"
FAULT_RE='spills to VLM|tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache'

echo "== h1054 shape-exact arm rev=$REV ==" | tee -a "$LOG"

./gaudi-bringup smoke > "$OUT/h1054_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1054_smoke.$REV.log" || { echo "  !! smoke (no HL2 card)" | tee -a "$LOG"; exit 2; }
echo "  smoke OK" | tee -a "$LOG"

# per-item weight traffic (512 rows * K/2). k=5120 -> 1,310,720 B; k=17408 -> 4,456,448 B.
bwq() { echo $(( 512 * ($1 / 2) )); }

MED=0
run_one() { # k parts items mask tag
    local k=$1 parts=$2 items=$3 mask=$4 tag=$5
    local log="$OUT/h1054_k${k}_p${parts}_i${items}_m${mask}_${tag}.$REV.log"
    env GAUDI_STAGE=4 GAUDI_STAGE_K="$k" GAUDI_STAGE_ITEMS="$items" \
        GAUDI_STAGE_PARTS="$parts" GAUDI_STAGE_DCORE_MASK="$mask" \
        GAUDI_STAGE_RUNS=10 GAUDI_STAGE_WARMUP=3 \
        ./gaudi-bringup stage_probe > "$log" 2>&1
    local rc=$?
    echo "[h1054 k=$k p=$parts items=$items mask=$mask $tag] rc=$rc" | tee -a "$LOG"
    grep -aE '^\[STAGE\]' "$log" | sed 's/^/   /' | tee -a "$LOG"
    if grep -Eq "$FAULT_RE" "$log"; then echo "   !! FAULT in $log" | tee -a "$LOG"; fi
    MED=$(awk '/median .* us\/run/{print $3; exit}' "$log")
    [ -n "$MED" ] || MED=0
}

# linear fit of y = a + m*x over the points passed as "x1:y1 x2:y2 ...";
# prints "floor_us R_GBs". x is bytes, y is us; m = 1/R (bytes/us).
fit() {
    awk -v pts="$*" 'BEGIN{
        n=split(pts,A," ");
        if (n < 2) { print "NOFIT 0"; exit }
        sx=sy=sxx=sxy=0;
        for(i=1;i<=n;i++){ split(A[i],p,":"); x=p[1]; y=p[2];
            if (y<=0) { print "NOFIT 0"; exit }
            sx+=x; sy+=y; sxx+=x*x; sxy+=x*y }
        den=n*sxx - sx*sx;
        if (den == 0) { print "NOFIT 0"; exit }
        m=(n*sxy - sx*sy)/den; a=(sy - m*sx)/n;
        if (m <= 0) { print "NOFIT 0"; exit }
        R=1/m/1000.0;   # bytes/us -> GB/s (decimal)
        printf "%.1f %.1f", a, R
    }'
}

# --- item 0: reproduce the 685 probe point, then the real shape ---
run_one 5120 12 128 0x3 base;    T_685=$MED          # h1032 control: expect ~685
run_one 5120 10 128 0x3 p10;     T_128p10=$MED       # 128 items but 10 TPCs (isolate 12->10)
run_one 5120 10 10  0x3 real;    T_i10=$MED          # the real op shape (item 0 gate)

# --- item 1: the floor fit at k=5120, parts 8 and 10 ---
for P in 8 10; do
    declare -A TT
    for I in 10 20 40 80; do
        run_one 5120 $P $I 0x3 fit
        TT[$I]=$MED
    done
    B=$(bwq 5120)
    PTS=""
    for I in 10 20 40 80; do PTS="$PTS $((I*B)):${TT[$I]}"; done
    read FL RT <<< "$(fit $PTS)"
    if [ "$FL" = "NOFIT" ]; then
        echo "[FIT] k=5120 parts=$P NOFIT (t medians: i10=${TT[10]} i20=${TT[20]} i40=${TT[40]} i80=${TT[80]})" | tee -a "$LOG"
    else
        awk -v fl="$FL" -v R="$RT" -v B="$B" -v i10="${TT[10]}" -v i20="${TT[20]}" \
            -v i40="${TT[40]}" -v i80="${TT[80]}" -v p="$P" 'BEGIN{
            printf "[FIT] k=5120 parts=%d floor=%.1f us R=%.1f GB/s (%.1f GB/s/TPC) | raw i10=%.1f i20=%.1f i40=%.1f i80=%.1f | sub i10=%.1f i20=%.1f i40=%.1f i80=%.1f GB/s\n",
              p, fl, R, R/p,
              B/(i10*1e-6)/1e9, B/(i20*1e-6)/1e9, B/(i40*1e-6)/1e9, B/(i80*1e-6)/1e9,
              B/((i10-fl)*1e-6)/1e9, B/((i20-fl)*1e-6)/1e9, B/((i40-fl)*1e-6)/1e9, B/((i80-fl)*1e-6)/1e9
        }' | tee -a "$LOG"
        echo "FIT5120_$P floor=$FL R=$RT" >> "$OUT/h1054_fits.$REV.txt"
    fi
done

# --- the DIRECT real-shape arm: k=17408 (=the 27B GEMV), items=10 ---
run_one 17408 10 10 0x3 realk;   T_RK10=$MED
run_one 17408 10 20 0x3 realk;   T_RK20=$MED
B17=$(bwq 17408)
read FL17 R17 <<< "$(fit $((10*B17)):$T_RK10 $((20*B17)):$T_RK20)"
FPCT=0; [ "$FL17" != "NOFIT" ] && [ "$T_RK10" -gt 0 ] 2>/dev/null && FPCT=$(awk -v fl="$FL17" -v t="$T_RK10" 'BEGIN{printf "%.1f", 100.0*fl/t}')
awk -v B="$B17" -v t10="$T_RK10" -v t20="$T_RK20" -v fl="$FL17" -v R="$R17" -v fp="$FPCT" 'BEGIN{
    printf "[REALK] k=17408 parts=10: items=10 %.1f us -> %.1f GB/s (%.1f MB); items=20 %.1f us -> %.1f GB/s | fit floor=%s R=%s GB/s | floor%%=%s\n",
      t10, B/(t10*1e-6)/1e9, 10*B/1e6, t20, B/(t20*1e-6)/1e9, fl, R, fp
}' | tee -a "$LOG"

# --- mask 0xF check: does enabling 14 extra idle TPCs move the real-shape rate? ---
run_one 17408 10 10 0xF realk24; T_RK10_24=$MED
awk -v B="$B17" -v t12="$T_RK10" -v t24="$T_RK10_24" 'BEGIN{
    printf "[MASK] k=17408 i=10 p=10: mask0x3(12 TPC,10 used) %.1f us=%.1f GB/s | mask0xF(24 TPC,10 used) %.1f us=%.1f GB/s\n",
      t12, B/(t12*1e-6)/1e9, t24, B/(t24*1e-6)/1e9
}' | tee -a "$LOG"

echo "== done ==" | tee -a "$LOG"
