#!/bin/bash
# h612 -- the raw-dispatch teardown double-free probe.
# Arms:
#   syms   static/dynamic symbols for scal_stream + registry in the binary and the .so
#   repro  one mme_mulmat map submit; report the exit rc and the glibc line
# Usage: ./h612_probe.sh syms|repro|dfree
set -u
[ -d /mnt/build_gaudi ] || { echo "h612: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
echo "h612 rev=$REV arm=${1:-}"

case "${1:-syms}" in
syms)
    LOG="$OUT/h612_syms.$REV.log"
    {
        echo "== bin: scal_stream / registry"
        nm -C ./gaudi-bringup 2>/dev/null | grep -E 'scal_stream::|registry\(\)|registry_mutex' | head -20
        echo "== so: scal_stream / registry"
        nm -C ./libggml-gaudi.so 2>/dev/null | grep -E 'scal_stream::|registry\(\)|registry_mutex' | head -20
        echo "== ldd"
        ldd ./gaudi-bringup 2>/dev/null | grep -i gaudi
        echo "== bin undefined scal_stream"
        nm -D -C -u ./gaudi-bringup 2>/dev/null | grep -i scal_stream | head
    } >"$LOG" 2>&1
    cat "$LOG"
    ;;
repro)
    LOG="$OUT/h612_repro.$REV.log"
    env GAUDI_MMEMAT_ARM=map ./gaudi-bringup mme_mulmat >"$LOG" 2>&1
    rc=$?
    echo "rc=$rc log=$LOG"
    grep -nE 'free\(\)|tcache|Aborted|MME_CTRL|STALLED' "$LOG" | tail -6
    ;;
dfree)
    LOG="$OUT/h612_dfree.$REV.log"
    gcc -shared -fPIC -O2 -o libdf.so h612_df.c -ldl || { echo "h612: interposer compile failed" >&2; exit 1; }
    env LD_PRELOAD="$PWD/libdf.so" GAUDI_MMEMAT_ARM=map ./gaudi-bringup mme_mulmat >"$LOG" 2>&1
    rc=$?
    echo "rc=$rc log=$LOG"
    awk '/DOUBLE FREE/{f=1} f' "$LOG" | head -45
    ;;
*)
    echo "usage: h612_probe.sh syms|repro" >&2
    exit 2
    ;;
esac
