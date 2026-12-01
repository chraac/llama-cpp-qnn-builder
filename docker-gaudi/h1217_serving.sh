#!/bin/bash
# h1217 -- the serving KV-regime A/B, BOTH arms in ONE container.
#
# Runs docker-gaudi/h1217_arm.sh twice, sequentially, each in its own bash
# process so the first llama-server is fully torn down before the second loads
# (the 14 GB card host holds one 27B server at a time):
#   arm host   -> llama-server -nkvo   (host KV; the serving default)
#   arm device -> llama-server -kvo    (device KV; KV + GDN claims on device)
# Same prompts / -c 33792 --parallel 4 (~2K slot prefixes), same K=1/2/4 burst,
# only the KV regime changes.  Decision: does device-KV beat host-KV by >5 % in
# the K=4 aggregate while leaving the K=1 greedy token-sha unchanged?
#
# Runs INSIDE the device container (cwd /mnt/build_gaudi). Usage (host):
#   ./docker-gaudi/run_device.sh --host chraac@192.168.1.115 -- bash h1217_serving.sh
set +u

[ -d /mnt/build_gaudi ] || { echo "h1217: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1

REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
SU="$OUT/h1217_serving_summary.$REV.log"
: > "$SU"

stamp() { echo "load $(awk '{print $1}' /proc/loadavg)  $(grep -m1 MemAvailable /proc/meminfo | tr -s ' ')"; }

# Between arms: wait for the HTTP port to free and host RAM to recover, so the
# second 27B server does not race the first one's teardown on a 14 GB host.
settle() {
    local i mem
    for i in $(seq 1 90); do
        mem=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
        if ! (command -v ss >/dev/null 2>&1 && ss -ltn 2>/dev/null | grep -q ':8099 '); then
            [ "${mem:-0}" -gt 4000000 ] && { echo "  settle: port 8099 free, MemAvailable=${mem}kB after ${i}x2s"; return 0; }
        fi
        sleep 2
    done
    echo "  settle: WARN still busy/insufficient RAM (mem=${mem:-?}kB) -- proceeding"
    return 0
}

say() { echo "$@" | tee -a "$SU"; }

say "== h1217: TWO arms in one container (host KV then device KV)  rev=$REV =="
say "  $(stamp)"

# --- arm H: host KV ---
say ""
say "######## ARM H (host KV, -nkvo) ########"
timeout 2100 bash h1217_arm.sh host
rcH=$?
say "######## ARM H done rc=$rcH ########"

settle

# --- arm D: device KV ---
say ""
say "######## ARM D (device KV, -kvo) ########"
timeout 2100 bash h1217_arm.sh device
rcD=$?
say "######## ARM D done rc=$rcD ########"

# --- consolidated H-vs-D summary from the two per-arm logs ---
say ""
say "=== h1217 H-vs-D summary (rev $REV) ==="
for A in host device; do
    L="$OUT/h1217_serving_${A}.$REV.log"
    say "--- arm $A  ($L) ---"
    grep -aE 'n_slots=|hlthunk launcher: card|\[cold\] rc=|\[k1-sha\]|\[k1\] K=|\[k2\] K=|\[k4\] K=|agg4/agg1|cold-vs-warm :|solo-vs-K4   :|FAULT:' "$L" 2>/dev/null | sed 's/^/   /' | tee -a "$SU"
done

# side-by-side K aggregates + the cross-arm token-sha equal test
H1=$(grep -aE '\[k1\] K=1' "$OUT/h1217_serving_host.$REV.log"   2>/dev/null | grep -oE 'aggregate_tps=[0-9.]+' | cut -d= -f2)
H4=$(grep -aE '\[k4\] K=4' "$OUT/h1217_serving_host.$REV.log"   2>/dev/null | grep -oE 'aggregate_tps=[0-9.]+' | cut -d= -f2)
D1=$(grep -aE '\[k1\] K=1' "$OUT/h1217_serving_device.$REV.log" 2>/dev/null | grep -oE 'aggregate_tps=[0-9.]+' | cut -d= -f2)
D4=$(grep -aE '\[k4\] K=4' "$OUT/h1217_serving_device.$REV.log" 2>/dev/null | grep -oE 'aggregate_tps=[0-9.]+' | cut -d= -f2)
HS=$(grep -aoE 'token-sha=[0-9a-f]+' "$OUT/h1217_serving_host.$REV.log"   2>/dev/null | head -1 | cut -d= -f2)
DS=$(grep -aoE 'token-sha=[0-9a-f]+' "$OUT/h1217_serving_device.$REV.log" 2>/dev/null | head -1 | cut -d= -f2)

say ""
say "  agg  K=1 : H=${H1:-NA}  D=${D1:-NA} t/s"
say "  agg  K=4 : H=${H4:-NA}  D=${D4:-NA} t/s"
if [ -n "${H1:-}" ] && [ -n "${D1:-}" ] && [ -n "${H4:-}" ] && [ -n "${D4:-}" ] && [ "${H1:-0}" != 0 ] && [ "${H4:-0}" != 0 ]; then
    K1R=$(awk -v d="$D1" -v h="$H1" 'BEGIN{printf "%.2f", d/h}')
    K4R=$(awk -v d="$D4" -v h="$H4" 'BEGIN{printf "%.2f", d/h}')
    say "  D/H ratio: K=1 ${K1R}x  K=4 ${K4R}x  (>1.05 at K=4 -> device KV wins)"
fi
say "  K=1 token-sha: H=${HS:-NA}  D=${DS:-NA}  -> $([ -n "${HS:-}" ] && [ "$HS" = "${DS:-}" ] && echo EQUAL || echo DIFF-OR-MISSING)"
say "  arms rc: host=$rcH device=$rcD"

if [ "$rcH" -ne 0 ] || [ "$rcD" -ne 0 ]; then exit 1; fi
exit 0
