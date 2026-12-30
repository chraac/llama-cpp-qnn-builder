#!/bin/bash
# h1479 L3 master gate runner (dev box). One card owner; lock held for the whole run.
# Stops at the first arm gate FAIL, nonzero rc, fault or reset-count change.
set -u
cd "$(dirname "$0")/.." || exit 1
TREE="${L3_TREE:-/h/code/cpp/ml/llama-cpp-qnn-builder/build_gaudi_h1479_l3_prof}"
HOST="chraac@192.168.1.115"
TAG="h1479l3"
REV="$(head -n 1 "$TREE/build_rev.txt" | tr -d '\r\n')"
OUT="run_logs/gaudi/device/${TAG}"
mkdir -p "$OUT/arms" || exit 1
LOG="$OUT/launch_gate.log"
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }

sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@" 2>/dev/null; }
resets() { sshq "journalctl -k | tr -d '\r' | grep -c 'Successfully finished resetting' || true" | tr -d '\r' | tail -1; }

for f in "$TREE/llama-bench" "$TREE/llama-cli" "$TREE/libggml-gaudi.so" "$TREE/libscal.so" "$TREE/libhl_logger.so" \
         "$TREE/kernels/tpc_func_lut.bin" "$TREE/kernels/ssm_conv_update_f32_gaudi2.o" \
         docker-gaudi/h1479_l3_host_exposed.sh docker-gaudi/h1479_l3_guards.sh docker-gaudi/h1479_l3_ppl.sh "$TREE/llama-perplexity" "$TREE/h1363_ppl_corpus.txt"; do
    [ -f "$f" ] || { say "FATAL missing $f"; exit 2; }
done
cp docker-gaudi/h1479_l3_host_exposed.sh "$TREE/" || exit 2
cp docker-gaudi/h1479_l3_guards.sh "$TREE/" || exit 2
cp docker-gaudi/h1479_l3_ppl.sh "$TREE/" || exit 2
chmod +x "$TREE/h1479_l3_host_exposed.sh" "$TREE/h1479_l3_guards.sh" "$TREE/h1479_l3_ppl.sh"
md5sum "$TREE/libggml-gaudi.so" "$TREE/llama-bench" "$TREE/kernels/ssm_conv_update_f32_gaudi2.o" > "$OUT/binary_md5.txt"

# G0 derivation self-check before any arm
python -I run_logs/gaudi/device/h1474/analysis/h1474_derive.py --g0 > "$OUT/g0.txt" 2>&1 || { say "FATAL G0 failed"; exit 2; }
say "G0 PASS"

# lock: must be free before we start
if [ "$(sshq 'test -e /tmp/gaudi_card.lock && echo held || echo free')" != "free" ]; then
    say "STOP: /tmp/gaudi_card.lock already held before start"; exit 3
fi
if [ "$(sshq 'docker ps -q | wc -l' | tr -d ' \r\n')" != "0" ]; then
    say "STOP: containers running on card host at start"; exit 3
fi
sshq 'mkdir /tmp/gaudi_card.lock' || { say "STOP: lock mkdir failed"; exit 3; }
cleanup() { sshq 'rmdir /tmp/gaudi_card.lock 2>/dev/null || true'; say "lock released by cleanup trap"; }
trap cleanup EXIT
say "LOCK TAKEN resets=$(resets) rev=$REV"

drop_cache() {
    ssh -o ConnectTimeout=180 -o BatchMode=yes "$HOST" 'python3 -c "
import os
for base, dirs, files in os.walk(os.path.expanduser(\"~/gaudi-device\")):
    for f in files:
        p = os.path.join(base, f)
        try:
            fd = os.open(p, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
        except OSError:
            pass
"' >/dev/null 2>&1
}

run_one() { # <label> <driver> <args...>
    local label=$1 drv=$2; shift 2
    local why rc r0 r1 t0 el
    why=$(sshq 'c=$(docker ps -q | wc -l); p=$(pgrep -x llama-bench; pgrep -x llama-cli; pgrep -x test-backend-ops; pgrep -x test-gaudi-conv-update); if [ "$c" != 0 ] || [ -n "$p" ]; then echo busy; else echo idle; fi')
    if [ "$why" != "idle" ]; then say "STOP: card not idle before $label ($why)"; exit 4; fi
    sshq 'test -f ~/gaudi-device/build_gaudi/h1479_l3_host_exposed.sh' || sshq 'rm -f ~/gaudi-device/.sync_hash'
    drop_cache
    r0=$(resets)
    t0=$(date +%s)
    say "ARM_START $label resets_before=$r0 cmd=$*"
    bash docker-gaudi/run_device.sh --host "$HOST" --sync-check --build-dir "$TREE" -- bash "./$drv" "$@" "$TAG" "$label" \
        > "$OUT/arms/${label}.console.log" 2>&1 || rc=$?
    rc=${rc:-0}
    el=$(( $(date +%s) - t0 ))
    r1=$(resets)
    local dlog="$OUT/${TAG}_${label}.${REV}.log" gate fault lines
    gate=$(grep -a '^  gate: ' "$dlog" 2>/dev/null | tail -1 | sed 's/^  gate: //')
    lines=$(grep -aE 'knob_xp|attest=|bench:|stdout_sha256' "$dlog" 2>/dev/null | tail -3 | tr '\n' ' ' | cut -c1-240)
    say "ARM_END $label rc=$rc elapsed_s=$el resets=$r0->$r1 gate=${gate:-MISSING} | $lines"
    echo "ARM $label rc=$rc resets=$r0->$r1 gate=${gate:-MISSING}" >> "$OUT/summary_arms.txt"
    if [ "$r0" != "$r1" ]; then say "STOP: reset count changed $r0 -> $r1 at $label"; exit 4; fi
    if [ "$rc" != 0 ] || [ "$gate" != "PASS" ]; then say "STOP: arm $label failed (rc=$rc gate=$gate)"; exit 1; fi
}

MODESEL="${1:-all}"
if [ "$MODESEL" = "all" ] || [ "$MODESEL" = "main" ]; then
    for a in off_1 on_1 off_2 on_2 off_3 on_3 off_nop on_nop; do
        run_one "$a" h1479_l3_host_exposed.sh "$a"
    done
fi
if [ "$MODESEL" = "rest" ]; then
    run_one "off_4" h1479_l3_host_exposed.sh "off_4"
    run_one "off_nop" h1479_l3_host_exposed.sh "off_nop"
    run_one "on_nop" h1479_l3_host_exposed.sh "on_nop"
fi
if [ "$MODESEL" = "all" ] || [ "$MODESEL" = "guards" ] || [ "$MODESEL" = "rest" ]; then
    i=0
    for m in 1b_off 1b_on 1b_on 1b_off 1b_off 1b_on; do
        i=$((i+1))
        run_one "1b_${m#*_}_r$i" h1479_l3_guards.sh "$m"
    done
    run_one "text_off" h1479_l3_guards.sh text_off
    run_one "text_on" h1479_l3_guards.sh text_on
fi
if [ "$MODESEL" = "followup" ]; then
    for a in off_5 off_6 off_7 off_nop2 on_nop2 off_nop3 on_nop3; do
        run_one "$a" h1479_l3_host_exposed.sh "$a"
    done
fi
if [ "$MODESEL" = "followup" ] || [ "$MODESEL" = "ppl" ]; then
    for m in off on; do
        label="ppl_${m}"
        why=$(sshq 'c=$(docker ps -q | wc -l); if [ "$c" != 0 ]; then echo busy; else echo idle; fi')
        [ "$why" = "idle" ] || { say "STOP: card not idle before $label"; exit 4; }
        drop_cache
        r0=$(resets); t0=$(date +%s)
        say "ARM_START $label resets_before=$r0"
        bash docker-gaudi/run_device.sh --host "$HOST" --sync-check --build-dir "$TREE" -- bash ./h1479_l3_ppl.sh "$m" "$TAG" \
            > "$OUT/arms/${label}.console.log" 2>&1 || rc=$?
        rc=${rc:-0}
        r1=$(resets)
        dlog="$OUT/${TAG}_ppl_${m}.${REV}.log"
        gate=$(grep -a '^  gate: ' "$dlog" 2>/dev/null | tail -1 | sed 's/^  gate: //')
        pplline=$(grep -aE 'Final perplexity' "$dlog" | tail -1 | cut -c1-160)
        say "ARM_END $label rc=$rc elapsed_s=$(( $(date +%s) - t0 )) resets=$r0->$r1 gate=${gate:-MISSING} | $pplline"
        [ "$r0" = "$r1" ] && [ "$rc" = 0 ] && [ "$gate" = PASS ] || { say "STOP: ppl $label failed"; exit 1; }
    done
fi
say "ALL SELECTED STAGES DONE"
