#!/bin/bash
# h758 item 4 -- card-free (CI stub) round-trip for the chunked DEVICE buft.
#
# Runs inside the device container at /mnt/build_gaudi (run_device.sh --stub).
# Compiles h758_probe.cpp against the built libs and runs it with a small
# ceiling (GGML_GAUDI_DEVICE_MAX_ALLOC_MB, forwarded by the compose service).
#
# Usage: h758_probe.sh [stub]
set -u
[ -d /mnt/build_gaudi ] || { echo "h758: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1

REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
LOG="$OUT/h758_stub.${REV}.log"

[ -f h758_probe.cpp ] || { echo "h758: h758_probe.cpp missing in $PWD" >&2; exit 1; }
[ -d hdr ] || { echo "h758: hdr/ (ggml public headers) missing in $PWD" >&2; exit 1; }

CXX="$(command -v g++ || command -v c++)"
[ -n "$CXX" ] || { echo "h758: no C++ compiler in the image" | tee "$LOG"; exit 1; }

{
    echo "h758 stub round-trip: rev=$REV  GGML_GAUDI_DEVICE_MAX_ALLOC_MB=${GGML_GAUDI_DEVICE_MAX_ALLOC_MB:-<unset>} MiB"
    "$CXX" -O1 -g -std=c++17 -I./hdr h758_probe.cpp -o /tmp/h758_probe \
        -L. -lggml -lggml-base -lpthread -ldl -Wl,-rpath,/mnt/build_gaudi || exit 1
    LD_LIBRARY_PATH="/mnt/build_gaudi:${LD_LIBRARY_PATH:-}" /tmp/h758_probe
    rc=$?
    echo "h758: probe exit=$rc"
    exit "$rc"
} 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
echo "h758: exit=$rc log=$LOG"
exit "$rc"
