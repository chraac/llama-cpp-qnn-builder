#!/bin/bash
# h841 -- the copy-qid saturation. One variable per arm on the h782 `nine`
# sequence (test-backend-ops test -o ADD, one new staged shape per case).
#
#    control  GGML_GAUDI_STAGING_QID unset  -> staging_upload keeps copy_qid() (0)
#    arm1     GGML_GAUDI_STAGING_QID=8      -> the per-shape staging CS moves to qid 8
#
# This wrapper does NOT re-implement the sequence: it invokes the committed
# docker-gaudi/h782_probe.sh `nine` driver verbatim (shipped into
# /mnt/build_gaudi) and only adds what that driver lacks for this campaign:
#   (a) a per-arm log name -- the driver writes h782_nine.<rev>.log, so two arms
#       at one rev would clobber each other;
#   (b) the TRUE EBUSY count. The driver greps the literal `EBUSY`, but
#       submit_at prints `... Device or resource busy` via strerror, so its
#       count is structurally 0; here EBUSY = `Device or resource busy` lines,
#       split per qid from the `submit_at: ioctl failed (... qid N)` line.
#
# Usage: h841_probe.sh control|arm1
set -u
[ -d /mnt/build_gaudi ] || { echo "h841: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1

ARM="${1:-}"
case "$ARM" in
    control) QID=''; LABEL='unset' ;;
    arm1)    QID='8'; LABEL='8' ;;
    *) echo "usage: $0 control|arm1" >&2; exit 1 ;;
esac
export GGML_GAUDI_STAGING_QID="$QID"

# Fault-budget guard for the routed arm only. The control's 6 x 5 s in-band
# word stalls accumulate to the KMD's 30 s per-CS watchdog and reset the device
# (h841 control run: "Command submission 34 has not finished in 30 seconds").
# The wait budget below bounds only the HOST-side observation of the in-band
# word -- when the copy engine executes the CB the word fires in ~2 polls
# (~100 us), so this cannot turn a positive into a negative; if the floor
# holds, the run ends and the fd closes before a second watchdog.
if [ "$ARM" = arm1 ]; then
    : "${GGML_GAUDI_CS_TIMEOUT_US:=500000}"; export GGML_GAUDI_CS_TIMEOUT_US
fi

echo "=== h841 $ARM (STAGING_QID=$LABEL${GGML_GAUDI_CS_TIMEOUT_US:+, poll_budget_us=$GGML_GAUDI_CS_TIMEOUT_US}) @ rev=$REV $(date -u +%FT%TZ) ==="
bash ./h782_probe.sh nine
rc=$?

src="$OUT/h782_nine.${REV}.log"
f="$OUT/h841_${ARM}.${REV}.log"
[ -f "$src" ] && mv "$src" "$f"
if [ ! -f "$f" ]; then
    echo "h841: no driver log ($src) -- driver did not run" >&2
    exit 1
fi

words=$(grep -c 'gaudi-h756-word] completion word' "$f")
busy=$(grep -c 'Device or resource busy' "$f")
iofail=$(grep -c 'submit_at: ioctl failed' "$f")
rej=$(grep -c 'staging_upload submit rejected' "$f")
waitneg=$(grep -c 'scal-copy: completion wait=-1' "$f")

echo "---- h841 summary arm=$ARM qid=$LABEL (rev=$REV) ----"
echo "H841 rc=$rc words_completed=$words"
echo "H841 EBUSY_total=$busy ioctl_failed=$iofail submit_rejected=$rej"
echo "H841 EBUSY per qid:"
grep 'submit_at: ioctl failed' "$f" | grep -o 'qid [0-9]*' | sort | uniq -c | sed 's/^/  /'
echo "H841 EBUSY by (cb size, qid):"
grep 'submit_at: ioctl failed' "$f" | grep -o 'size [0-9]* qid [0-9]*' | sort | uniq -c | sed 's/^/  /'
echo "H841 scal-copy completion wait=-1 = $waitneg"
echo "H841 all submit_at qids seen (cs-trace; staging + launcher + copy_h2d_direct):"
grep -o '\[cs-trace\] submit_at cb=0x[0-9a-f]* size=[0-9]* qid=[0-9]*' "$f" | grep -o 'qid=[0-9]*' | sort | uniq -c | sed 's/^/  /'
echo "H841 last completion words:"
grep 'gaudi-h756-word] completion word' "$f" | tail -3 | sed 's/^/  /'
echo "H841 failure tail:"
grep -E 'submit rejected|Cannot allocate|no usable device|reset|fault' "$f" | tail -6 | sed 's/^/  /'
exit $rc
