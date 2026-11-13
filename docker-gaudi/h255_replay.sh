#!/bin/bash
# h255 -- compile and run the verbatim MME recipe replay (one card invocation).
#
# Runs on the CARD HOST (chraac@192.168.1.115) from /tmp/m6probe, where the
# Synapse hlthunk/scal headers and libraries are installed under
# /usr/include/habanalabs and /usr/lib/habanalabs. No repo build tree is used.
#
#   ./h255_replay.sh [expected-source-md5] [expected-image-md5]
#
# The source-identity gate is a byte comparison (cmp) of this file against the
# builder's tracked copy, performed by the caller before and after the run; the
# md5 here is the cheap in-band check that refuses a stale host copy.
#
# One reset is the budget. The only device writes are a PDMA into our own
# hbm_shared buffer and one scheduler program submit; every read is inside the
# QMAN window h250 already read cleanly (rc=0, no poll).
set -u
SRC=/tmp/m6probe/m6_ecb_replay.c
IMG=/tmp/m6probe/prod_region.bin
BIN=/tmp/m6probe/m6_ecb_replay
LOG=/tmp/m6probe/h255_replay.log
EXPECT_SRC_MD5="${1:-}"
EXPECT_IMG_MD5="${2:-6effb49ee81af49912586375e59d87a5}"

cd /tmp/m6probe || exit 9

{
    echo "=== H255 MME VERBATIM REPLAY @ $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
    echo "host=$(hostname) driver=$(cat /sys/module/habanalabs/version 2>/dev/null || echo unknown)"

    if [ ! -f "$SRC" ] || [ ! -f "$IMG" ]; then
        echo "STOP: missing $SRC or $IMG"
        echo "RESULT=INPUT_MISSING"
        exit 10
    fi
    got_src=$(md5sum "$SRC" | cut -d' ' -f1)
    got_img=$(md5sum "$IMG" | cut -d' ' -f1)
    echo "source md5=$got_src (expect ${EXPECT_SRC_MD5:-any})"
    echo "image  md5=$got_img (expect $EXPECT_IMG_MD5)"
    if [ "$got_img" != "$EXPECT_IMG_MD5" ]; then
        echo "STOP: capture is not the pinned region"
        echo "RESULT=IMAGE_MISMATCH"
        exit 11
    fi
    if [ -n "$EXPECT_SRC_MD5" ] && [ "$got_src" != "$EXPECT_SRC_MD5" ]; then
        echo "STOP: host source differs from the tracked source"
        echo "RESULT=SOURCE_MISMATCH"
        exit 12
    fi

    echo "--- compile ---"
    gcc -O2 -Wall -Wextra -o "$BIN" "$SRC" \
        -I/tmp/m6probe -I/usr/include/drm \
        -L/usr/lib/habanalabs -lscal -lhl-thunk \
        -Wl,-rpath,/usr/lib/habanalabs
    CRC=$?
    echo "compile_exit=$CRC"
    if [ "$CRC" -ne 0 ] || [ ! -x "$BIN" ]; then
        echo "STOP: compile failed"
        echo "RESULT=COMPILE_FAIL"
        exit 13
    fi

    echo "--- run (one invocation) ---"
    timeout 90 ./m6_ecb_replay 0000:01:00.0 "$IMG"
    RC=$?
    echo "run_exit=$RC"
    if [ "$RC" -eq 124 ]; then
        echo "RESULT=TIMEOUT (possible device fault; do not rerun)"
    elif [ "$RC" -ne 0 ]; then
        echo "RESULT=RUN_FAIL_$RC (do not rerun; record the last line above)"
    else
        echo "RESULT=RUN_COMPLETE"
    fi
} > "$LOG" 2>&1
cat "$LOG"
