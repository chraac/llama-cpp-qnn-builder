#!/bin/bash
# h362 -- the e2e table refresh: the 27B Q4_0 `-nkvo 0` pp32/tg16 cell, re-run
# at the h359 tip (dev 27c28b6d7, build_rev.txt 27c28b6d7). h279 fixed the
# sched_reserve SCALE abort that blocked this cell; the cell has not been
# measured since, so this driver exists to either reproduce or correct it.
#
# ONE arm, ONE container, ONE 27B load (~14.6 GiB on a 14 GB host -> ~2-load
# budget for the whole invocation; do not add pp512/tg128/CLI here).
#
# Item 0 run sheet (written before the card, card-free, build-free):
#   model      : models/Qwen3.8-27B-q4.gguf
#   invocation : env GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1 \
#                  ./llama-bench -m models/Qwen3.8-27B-q4.gguf \
#                    -p 32 -n 16 -ngl 99 -nkvo 0 -lm dio -r 3
#                (unchanged from h211_probe.sh:57; one load yields both cells)
#   baseline   : pp32 68.17 +/- 0.44 / tg16 9.05 +/- 0.11 at dev 5a92ea384
#                (h211, -r 3, claims on, ADD_BCAST unset). Older rows, same
#                config: 12dd84932 68.48 +/- 0.34 (pp32); adafbd985 66.53 /
#                9.14; 623cd5574 56.05-56.13 / 8.90-8.95; pre-RAWIN 53.90-54.11
#                / 8.27.
#   binary     : build_gaudi/build_rev.txt = 27c28b6d7, build_gaudi/llama-bench
#                present and from that build (00:54 stamp, same as the rev
#                file) -> 0 builds this session; no warm rebuild made.
#   bar (pre-registered, h211's banding):
#     unchanged = mean inside the run's own +/- AND within +/-0.5 % of 68.17
#                 (pp32) / 9.05 (tg16);
#     moved     = outside that band -> the row is corrected with the new rev and
#                 the log path, direction and size stated as numbers;
#     blocked   = any exit before a table row, or no `hlthunk launcher: card`
#                 attestation -> still blocked at this tip; the abort text is
#                 the deliverable.
#
# Passive graph dump (plan amendment, pre-registered with h369): GGML_SCHED_DEBUG=2
# and `-v` ride in the SAME invocation (the h205/h191 convention), no second arm,
# reps stay -r 3. It is a split census, not a timing claim. If it aborts, the
# dump is "not measured" and the bench arm is what must survive.
#
# The claims MUST be set: `-nkvo 0` makes the recurrent cache device-resident and
# the scheduler aborts at graph reserve (exit 134) unless SCALE is claimed via
# `env_on("GGML_GAUDI_CLAIM_EXTRA")` (an unset knob is an EMPTY string from
# compose, and env_on("0") is ON).
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
M27=models/Qwen3.8-27B-q4.gguf
CLAIM_ENV="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1"
DUMP_ENV="GGML_SCHED_DEBUG=2"

attest() { # $1 log -> 0 when a real Gaudi2 ran it
  if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$1"; then
    echo "  !! NO DEVICE ATTESTATION (no hlthunk launcher line)" >&2
    return 1
  fi
  if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
    echo "  !! RAN ON THE CPU MOCK -- not a Gaudi2 run" >&2
    return 1
  fi
  return 0
}

case "${1:-}" in
  pp32tg16)
    name=pp32tg16
    log="$OUT/h362_${name}.${REV}.log"
    echo "=== arm $name (rev $REV) ==="
    echo "--- model: $M27 ---"
    # shellcheck disable=SC2086
    env $DUMP_ENV $CLAIM_ENV ./llama-bench -m "$M27" -p 32 -n 16 \
      -ngl 99 -nkvo 0 -lm dio -r 3 -v 2>&1 | tee "$log"
    st=${PIPESTATUS[0]}
    attest "$log" || { echo "=== arm $name exit $st, NOT ATTESTED ==="; exit 1; }
    echo "=== arm $name exit $st, attested ==="
    echo "splits: $(grep -c '## SPLIT' "$log")  graphs: $(grep -c '^## SPLIT #0:' "$log")  bytes: $(wc -c < "$log")"
    grep -E '^## SPLIT' "$log" | head -3
    grep -E '^\|' "$log" || echo "WARN: no table rows (blocked before a row?)"
    ;;
  *)
    echo "usage: $0 pp32tg16"
    exit 1
    ;;
esac
