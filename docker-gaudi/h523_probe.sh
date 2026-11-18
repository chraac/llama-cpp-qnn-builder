#!/bin/bash
# h523 -- the anchors and the determinism hash, one card lane.
#
# WHAT THIS SETTLES
#   Do the shipped anchors (tg16, pp512) still reproduce at the 879df48fc tip
#   inside their recorded bands, and is the determinism hash stable 8/8 on the
#   shipped flags? Every percentage in §7 is a ratio against these anchors
#   measured at older revs, so this lane re-baselines the denominator.
#
# IDENTITY (verify before running)
#   binary   build_gaudi/build_rev.txt = 879df48fc (the shipped build; NO BUILD)
#   card     chraac@192.168.1.115, HL-225
#   model    27B models/Qwen3.8-27B-q4.gguf (anchors); 1B Q8_0 (determinism)
#
# ARMS (one 27B load per llama-bench invocation; budget 1-2 per invocation)
#   tg16     -p 0 -n 16 -r 3   -> the clean token (h445 anchor 112.23 ms = 8.91 t/s)
#   pp512    -p 512 -n 0 -r 2  -> h447 anchor  4921.66 ms = 104.03 t/s
#   anchors  tg16 then pp512 in ONE container (two 27B loads, the Item-1 slot)
#   det      p1_race.sh 8/8 on the shipped flags (1B, -nkvo 1, claims off)
#
# The original cells (h445 clean, h447 sweep2) both used -lm dio; the lane
# prompt's shorthand omitted it. It is a log-mode control, not a compute flag,
# and it does not print the launcher attestation away (h445 attested with it).
#
# A MOCK line or a missing [gaudi-device] attestation voids a run.
# Usage: ./h523_probe.sh tg16 | pp512 | anchors [slot] | det
set -u
cd /mnt/build_gaudi || { echo "not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
M27=models/Qwen3.8-27B-q4.gguf
M1B=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf

attest() { # $1 = log
  if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$1"; then
    echo "  !! NO DEVICE ATTESTATION -- not a Gaudi2 run ($1)" >&2; return 1; fi
  if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
    echo "  !! MOCK LAUNCHER -- nothing computed ($1)" >&2; return 1; fi
  return 0
}

row_ts() { # $1 = log, $2 = ppNNN|tgNNN ; prints the llama-bench row
  grep -E "\|\s*$2\s*\|" "$1" | sed 's/^[[:space:]]*/    /'
}

tg16_arm() {
  local log="$OUT/h523_tg16.$REV.log" rc
  [ -f "$M27" ] || { echo "  !! model missing: $M27" >&2; return 1; }
  echo "=== h523 tg16 anchor (rev $REV, -p 0 -n 16 -r 3) log: $log ==="
  echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
  ./llama-bench -m "$M27" -p 0 -n 16 -ngl 99 -nkvo 1 -r 3 -lm dio > "$log" 2>&1
  rc=$?
  echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
  attest "$log" || return 1
  echo "  launcher attestations: $(grep -c 'hlthunk launcher: card' "$log") / MOCK: $(grep -c 'MOCK launcher' "$log")"
  echo "  llama-bench rows:"
  row_ts "$log" 'tg16' || echo "    (no tg16 row)"
  grep -E '^\| (qwen|Qwen)' "$log" | sed 's/^/    full: /' || true
  echo "  build: $(grep -m1 '^build:' "$log" || echo 'build: ?')"
  # failure lines that void the cell
  grep -nE 'alloc/map failed|op not supported|failed to compute graph|llama_bench: error' "$log" | sed 's/^/  !! /' || true
  return $rc
}

pp512_arm() {
  local log="$OUT/h523_pp512.$REV.log" rc
  [ -f "$M27" ] || { echo "  !! model missing: $M27" >&2; return 1; }
  echo "=== h523 pp512 anchor (rev $REV, -p 512 -n 0 -r 2) log: $log ==="
  echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
  ./llama-bench -m "$M27" -p 512 -n 0 -ngl 99 -nkvo 1 -r 2 -lm dio > "$log" 2>&1
  rc=$?
  echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
  attest "$log" || return 1
  echo "  launcher attestations: $(grep -c 'hlthunk launcher: card' "$log") / MOCK: $(grep -c 'MOCK launcher' "$log")"
  echo "  llama-bench rows:"
  row_ts "$log" 'pp512' || echo "    (no pp512 row)"
  grep -E '^\| (qwen|Qwen)' "$log" | sed 's/^/    full: /' || true
  echo "  build: $(grep -m1 '^build:' "$log" || echo 'build: ?')"
  grep -nE 'alloc/map failed|op not supported|failed to compute graph|llama_bench: error' "$log" | sed 's/^/  !! /' || true
  return $rc
}

anchors_arm() { # tg16 then pp512, two 27B loads, one container (Item-1 slot)
  local slot="${1:-27B}"
  echo "### h523 anchors (slot: $slot, rev $REV) start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
  tg16_arm  || { echo "### tg16 arm FAILED -- stopping before a second load" >&2; return 1; }
  echo
  pp512_arm || { echo "### pp512 arm FAILED" >&2; return 1; }
  echo "### h523 anchors end $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
}

det_arm() { # determinism 8/8 on shipped flags: 1B, -nkvo 1, claims off
  local log="$OUT/h523_det.$REV.log" rc
  [ -f "$M1B" ] || { echo "  !! 1B model missing: $M1B" >&2; return 1; }
  echo "=== h523 determinism (1B Q8_0, shipped flags -nkvo 1, 8 runs) rev $REV ==="
  echo "  log: $log  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
  P1_MODEL="$M1B" P1_RUNS=8 P1_TOK=64 P1_NKVO=1 \
    bash ./p1_race.sh -c 512 2>&1 | tee "$log"
  rc=${PIPESTATUS[0]}
  echo "  end $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
  grep -E 'determinism:' "$log" | sed 's/^/  /' || true
  return $rc
}

case "${1:-}" in
  tg16)    tg16_arm ;;
  pp512)   pp512_arm ;;
  anchors) shift; anchors_arm "$@" ;;
  det)     det_arm ;;
  *) echo "usage: $0 tg16|pp512|anchors [slot]|det" >&2; exit 2 ;;
esac
